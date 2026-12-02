#include "RenderGPUScene.h"

#include "GLTFScene.h"
#include "LightTreeBuilder.h"
#include "CpuProfiler.h"
#include "PartitionedTLASInterop.h"
#include "PathTracerInterop.h"
#include "Renderer/FrameGraph.h"
#include "SceneCache.h"
#include "SceneTransformsInterop.h"
#include "Streaming/GeometryStreamer.h"
#include "Streaming/TextureStreamer.h"

#include "fmtlog.h"
#include "meshoptimizer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <execution>
#include <future>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace
{
	// Staging memory for one upload batch is held until EndUpload, so flush every so often to keep
	// large texture sets from needing all of their staging buffers alive at once.
	constexpr uint64_t kMaxPendingUploadBytes = 256ull * 1024 * 1024;
	constexpr int kOpacityMicromapStates = 4;
	constexpr int kOpacityMicromapMaxLevel = 6;
	constexpr float kOpacityMicromapTargetEdge = 3.0f;
	// BLEND_MIN_OPACITY in PathTracer/Materials.slang: the alpha below which a blended surface is cut.
	constexpr float kBlendMinOpacity = 16.0f / 255.0f;
	constexpr float kBlendShadowOpacity = 0.5f;
	constexpr bool kForceBlendAsMask = false;
	// D3D12_RAYTRACING_OPACITY_MICROMAP_STATE, two bits per micro-triangle in 4-state micromaps.
	constexpr uint8_t kMicroTriangleTransparent = 0;
	constexpr uint8_t kMicroTriangleOpaque = 1;
	constexpr uint8_t kMicroTriangleUnknownTransparent = 2;
	constexpr uint8_t kMicroTriangleUnknownOpaque = 3;

	// A blended surface's micromap from its three cuts, in place of the first: transparent where nothing of
	// it is there, opaque where all of it is (null opaque: nowhere), unknown between, for the any-hit
	// shaders to blend. An unknown one leans the way its shadow cut does (null shadow: transparent), which is
	// what 2-state shadow rays take it as. The states pair up two bits at a time, whatever order they are in.
	void CombineBlendMicromap(uint8_t *there, const uint8_t *opaque, const uint8_t *shadow, size_t size)
	{
		for (size_t i = 0; i < size; ++i)
		{
			uint8_t combined = 0;
			for (int shift = 0; shift < 8; shift += 2)
			{
				const uint8_t thereState = (there[i] >> shift) & 3;
				const uint8_t opaqueState = opaque != nullptr ? (opaque[i] >> shift) & 3 : kMicroTriangleTransparent;
				// The low bit is set for opaque and unknown-opaque alike.
				const bool shadowOpaque = shadow != nullptr && ((shadow[i] >> shift) & 1) != 0;
				const uint8_t state = thereState == kMicroTriangleTransparent ? kMicroTriangleTransparent
									  : opaqueState == kMicroTriangleOpaque	  ? kMicroTriangleOpaque
									  : shadowOpaque						  ? kMicroTriangleUnknownOpaque
																			  : kMicroTriangleUnknownTransparent;
				combined |= static_cast<uint8_t>(state << shift);
			}
			there[i] = combined;
		}
	}
	constexpr uint32_t kNoOpacityMicromaps = UINT32_MAX;
	// glTF allows an IOR down to 1, an interface that hardly reflects or bends light at all, which the
	// BSDF's Fresnel and refraction handle badly.
	constexpr float kMinIor = 1.05f;

	bool IsUsablePrimitive(const Scene::Primitive &primitive)
	{
		return primitive.IsValid() && primitive.HasIndices() && primitive.GetIndexCount() >= 3;
	}

	// Transforms a point by the scene's row-major 3x4 layout (3x3 for row vectors, translation in
	// the 4th column of each row; see Scene::ComposeTRS).
	float3 TransformPoint(const float *m, float x, float y, float z)
	{
		return { x * m[0] + y * m[4] + z * m[8] + m[3],
				 x * m[1] + y * m[5] + z * m[9] + m[7],
				 x * m[2] + y * m[6] + z * m[10] + m[11] };
	}

	// The bounds of an object-space box moved by m: its centre moved, its half size through the magnitudes of m (Arvo),
	// which are the moved corners' bounds.
	void TransformBox(const float *m, const float3 &lo, const float3 &hi, float3 &worldLo, float3 &worldHi)
	{
		const float3 c = (lo + hi) * 0.5f;
		const float3 e = (hi - lo) * 0.5f;
		const float3 centre = TransformPoint(m, c.x, c.y, c.z);
		const float3 extent = {
			fabsf(m[0]) * e.x + fabsf(m[4]) * e.y + fabsf(m[8]) * e.z,
			fabsf(m[1]) * e.x + fabsf(m[5]) * e.y + fabsf(m[9]) * e.z,
			fabsf(m[2]) * e.x + fabsf(m[6]) * e.y + fabsf(m[10]) * e.z,
		};
		worldLo = centre - extent;
		worldHi = centre + extent;
	}

	float Determinant3x3(const float *m)
	{
		return m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
			   m[2] * (m[4] * m[9] - m[5] * m[8]);
	}

	// Partitioned TLASes: a partition's most instances, below the 100 to 1000 the Raytracing2 spec suggests for most of
	// the build speed at little trace cost, unless that would give more than kPtlasMaxPartitions partitions.
	constexpr uint32_t kPtlasLeafSize = 512;
	constexpr uint32_t kPtlasMaxPartitions = 8192;
	// Still instances wider than this share of the scene's diagonal (a ground plane, a landmark) go in the global
	// partition, so their bounds bloat no partition's.
	constexpr float kPtlasGlobalExtentShare = 0.05f;
	// So few moving instances (characters, a door) go in the global partition, which costs no partition rebuild.
	constexpr uint32_t kPtlasGlobalMovers = 256;

	float Component(const float3 &v, int axis)
	{
		return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
	}

	// Splits items at the median of their centres along the widest axis of the centres until each part has at most
	// leafSize items, and numbers the parts from firstPartition in partitionOf. Returns how many parts it made.
	uint32_t SplitIntoPartitions(std::vector<uint32_t> &items,
								 std::span<const float3> centres,
								 uint32_t leafSize,
								 uint32_t firstPartition,
								 std::vector<uint32_t> &partitionOf,
								 uint32_t &largest)
	{
		uint32_t parts = 0;
		if (items.empty())
		{
			return 0;
		}
		std::vector<std::pair<size_t, size_t>> stack = { { 0, items.size() } };
		while (!stack.empty())
		{
			const auto [begin, end] = stack.back();
			stack.pop_back();
			if (end - begin <= leafSize)
			{
				for (size_t k = begin; k < end; ++k)
				{
					partitionOf[items[k]] = firstPartition + parts;
				}
				largest = std::max(largest, static_cast<uint32_t>(end - begin));
				++parts;
				continue;
			}
			float3 lo = { FLT_MAX, FLT_MAX, FLT_MAX };
			float3 hi = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
			for (size_t k = begin; k < end; ++k)
			{
				const float3 &c = centres[items[k]];
				lo = { std::min(lo.x, c.x), std::min(lo.y, c.y), std::min(lo.z, c.z) };
				hi = { std::max(hi.x, c.x), std::max(hi.y, c.y), std::max(hi.z, c.z) };
			}
			const float3 extent = { hi.x - lo.x, hi.y - lo.y, hi.z - lo.z };
			const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : (extent.y >= extent.z ? 1 : 2);
			const size_t mid = begin + (end - begin) / 2;
			std::nth_element(items.begin() + begin,
							 items.begin() + mid,
							 items.begin() + end,
							 [&](uint32_t a, uint32_t b)
							 { return Component(centres[a], axis) < Component(centres[b], axis); });
			stack.push_back({ mid, end });
			stack.push_back({ begin, mid });
		}
		return parts;
	}

	float Luminance(const float3 &c)
	{
		return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
	}

	float SrgbToLinear(uint8_t value)
	{
		static const std::array<float, 256> table = []
		{
			std::array<float, 256> t = {};
			for (int i = 0; i < 256; ++i)
			{
				const float c = static_cast<float>(i) / 255.0f;
				t[i] = c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
			}
			return t;
		}();
		return table[value];
	}

	// Linear values quantised to 16 bits, fine enough to tell the darkest sRGB codes apart.
	uint8_t LinearToSrgb(float value)
	{
		static const std::vector<uint8_t> table = []
		{
			std::vector<uint8_t> t(65536);
			for (size_t i = 0; i < t.size(); ++i)
			{
				const float c = static_cast<float>(i) / 65535.0f;
				const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
				t[i] = static_cast<uint8_t>(s * 255.0f + 0.5f);
			}
			return t;
		}();
		return table[static_cast<uint32_t>(std::clamp(value, 0.0f, 1.0f) * 65535.0f + 0.5f)];
	}

	// Calls work(begin, end) over [0, count) in parallel tasks of up to grain items (one call when that is all): the
	// per-frame loops over the moving instances, of which there may be millions.
	template <typename Work>
	void ParallelRanges(size_t count, size_t grain, const Work &work)
	{
		if (count <= grain)
		{
			work(size_t{ 0 }, count);
			return;
		}
		std::vector<size_t> tasks((count + grain - 1) / grain);
		std::iota(tasks.begin(), tasks.end(), size_t{ 0 });
		std::for_each(std::execution::par,
					  tasks.begin(),
					  tasks.end(),
					  [&](size_t task) { work(task * grain, std::min(count, (task + 1) * grain)); });
	}

	constexpr size_t kInstancesPerTask = 16384;

	// One RGBA8 mip from the level above with a 2x2 box filter, the colour of sRGB textures averaged
	// in linear space. An odd size drops its last row or column, as D3D rounds mip sizes down.
	void DownsampleRgba8(const uint8_t *src,
						 uint32_t srcWidth,
						 uint32_t srcHeight,
						 uint8_t *dst,
						 uint32_t width,
						 uint32_t height,
						 bool srgb)
	{
		std::vector<uint32_t> rows(height);
		std::iota(rows.begin(), rows.end(), 0u);
		std::for_each(std::execution::par,
					  rows.begin(),
					  rows.end(),
					  [&](uint32_t y)
					  {
						  const size_t srcPitch = static_cast<size_t>(srcWidth) * 4;
						  const uint8_t *row0 = src + std::min(2 * y, srcHeight - 1) * srcPitch;
						  const uint8_t *row1 = src + std::min(2 * y + 1, srcHeight - 1) * srcPitch;
						  uint8_t *out = dst + static_cast<size_t>(y) * width * 4;
						  for (uint32_t x = 0; x < width; ++x, out += 4)
						  {
							  const uint32_t x0 = std::min(2 * x, srcWidth - 1) * 4;
							  const uint32_t x1 = std::min(2 * x + 1, srcWidth - 1) * 4;
							  const uint8_t *t[4] = { row0 + x0, row0 + x1, row1 + x0, row1 + x1 };
							  for (int c = 0; c < 4; ++c)
							  {
								  if (srgb && c < 3)
								  {
									  const float sum = SrgbToLinear(t[0][c]) + SrgbToLinear(t[1][c]) +
														SrgbToLinear(t[2][c]) + SrgbToLinear(t[3][c]);
									  out[c] = LinearToSrgb(0.25f * sum);
								  }
								  else
								  {
									  out[c] = static_cast<uint8_t>((t[0][c] + t[1][c] + t[2][c] + t[3][c] + 2) / 4);
								  }
							  }
						  }
					  });
	}

	// The levels below the texture's own pixels, down to 1x1, each filtered from the one above.
	std::vector<std::vector<uint8_t>> BuildMipChain(const Scene::Texture &texture, bool srgb)
	{
		uint32_t width = static_cast<uint32_t>(texture.GetWidth());
		uint32_t height = static_cast<uint32_t>(texture.GetHeight());
		std::vector<std::vector<uint8_t>> levels;
		// Reserved up front so the source pointer into the previous level stays valid.
		levels.reserve(std::bit_width(std::max(width, height)) - 1);
		const uint8_t *src = texture.GetPixels();
		while (width > 1 || height > 1)
		{
			const uint32_t mipWidth = std::max(width / 2, 1u);
			const uint32_t mipHeight = std::max(height / 2, 1u);
			std::vector<uint8_t> &level = levels.emplace_back(static_cast<size_t>(mipWidth) * mipHeight * 4);
			DownsampleRgba8(src, width, height, level.data(), mipWidth, mipHeight, srgb);
			src = level.data();
			width = mipWidth;
			height = mipHeight;
		}
		return levels;
	}

	// Nearest texel of an sRGB texture with wrapping, decoded to linear RGB.
	float3 FetchSrgbTexel(const Scene::Texture &texture, float u, float v)
	{
		const int32_t w = texture.GetWidth();
		const int32_t h = texture.GetHeight();
		const int32_t x = std::min(static_cast<int32_t>((u - floorf(u)) * static_cast<float>(w)), w - 1);
		const int32_t y = std::min(static_cast<int32_t>((v - floorf(v)) * static_cast<float>(h)), h - 1);
		const uint8_t *texel = texture.GetPixels() + (static_cast<size_t>(y) * w + x) * 4;
		return { SrgbToLinear(texel[0]), SrgbToLinear(texel[1]), SrgbToLinear(texel[2]) };
	}

	// Average of an sRGB texture over a triangle in UV space, from the centroids of its 16 sub-triangles
	// after splitting each edge in four. Only sets the light tree importance, so it need not be exact.
	float3 AverageSrgbTexture(const Scene::Texture &texture, const float2 (&uv)[3])
	{
		constexpr int kSplits = 4;
		const float2 e1 = uv[1] - uv[0];
		const float2 e2 = uv[2] - uv[0];
		float3 sum = { 0.0f, 0.0f, 0.0f };
		auto add = [&](float a, float b)
		{
			a /= kSplits;
			b /= kSplits;
			sum = sum + FetchSrgbTexel(texture, uv[0].x + e1.x * a + e2.x * b, uv[0].y + e1.y * a + e2.y * b);
		};
		for (int i = 0; i < kSplits; ++i)
		{
			for (int j = 0; i + j < kSplits; ++j)
			{
				add(i + 1.0f / 3.0f, j + 1.0f / 3.0f);
				if (i + j + 1 < kSplits)
				{
					add(i + 2.0f / 3.0f, j + 2.0f / 3.0f);
				}
			}
		}
		return sum * (1.0f / (kSplits * kSplits));
	}

	// Every texture field of a GpuMaterial (const or not), by pointer.
	template<typename Material>
	auto TextureSlots(Material &material)
	{
		return std::array{ &material.albedoTexture,
						   &material.roughMetalTexture,
						   &material.normalTexture,
						   &material.transmissionTexture,
						   &material.emissiveTexture,
						   &material.subsurfaceWeightTexture,
						   &material.subsurfaceColourTexture,
						   &material.subsurfaceRadiusTexture,
						   &material.subsurfaceScaleTexture,
						   &material.anisotropyTexture,
						   &material.sheenColourTexture,
						   &material.sheenRoughnessTexture,
						   &material.coatWeightTexture,
						   &material.coatRoughnessTexture,
						   &material.coatNormalTexture,
						   &material.specularTexture,
						   &material.specularColourTexture };
	}

	// The bindless textures each material samples, for the texture streamer's feedback.
	std::vector<std::vector<uint32_t>> MaterialTextures(const std::vector<GpuMaterial> &materials)
	{
		std::vector<std::vector<uint32_t>> textures(materials.size());
		for (size_t m = 0; m < materials.size(); ++m)
		{
			for (const uint32_t *texture: TextureSlots(materials[m]))
			{
				if (*texture != INVALIDDESCRIPTORHANDLE)
				{
					textures[m].push_back(*texture);
				}
			}
		}
		return textures;
	}

	template<typename Remap>
	void RemapTextures(std::vector<GpuMaterial> &materials, std::vector<GpuLight> &lights, const Remap &remap)
	{
		auto apply = [&](uint32_t &texture)
		{
			if (texture != INVALIDDESCRIPTORHANDLE)
			{
				texture = remap(texture);
			}
		};
		for (GpuMaterial &material: materials)
		{
			for (uint32_t *texture: TextureSlots(material))
			{
				apply(*texture);
			}
		}
		// MakeAreaLight keeps the texture in radiance.w, UINT_MAX when untextured.
		for (GpuLight &light: lights)
		{
			uint32_t texture = std::bit_cast<uint32_t>(light.radiance.w);
			apply(texture);
			light.radiance.w = std::bit_cast<float>(texture);
		}
	}

	// Makes room for count elements (at least one, so the shader's bindings stay valid). Returns true
	// when the buffer was made again, which loses what it held.
	template<typename T>
	bool ReserveLightBuffer(
			RenderContext *renderContext, ResourceHandle &buffer, size_t &capacity, size_t count, const char *debugName)
	{
		if (buffer != InvalidResourceHandle && count <= capacity)
		{
			return false;
		}
		if (buffer != InvalidResourceHandle)
		{
			renderContext->DestroyResource(buffer);
		}
		capacity = std::bit_ceil(std::max<size_t>(count, 1));

		BufferDesc desc = {};
		desc.sizeInBytes = capacity * sizeof(T);
		desc.structureByteStride = sizeof(T);
		desc.debugName = debugName;
		buffer = renderContext->CreateUploadBuffer(desc, ResourceViewType::ShaderResource);
		return true;
	}

	// Writes elements from element first on.
	template<typename T>
	void WriteLightRange(RenderContext *renderContext, ResourceHandle buffer, size_t first, std::span<const T> elements)
	{
		if (!elements.empty())
		{
			renderContext->UpdateUploadBuffer(buffer, elements.data(), first * sizeof(T), elements.size_bytes());
		}
	}

	// Inverse of an affine float3x4 in TransformPoint's layout, which maps p to p A + t with
	// A[r][c] = m[4 r + c] and t = (m[3], m[7], m[11]).
	std::array<float, 12> InvertAffine(const float *m)
	{
		const float s = 1.0f / Determinant3x3(m);
		std::array<float, 12> inv;
		inv[0] = (m[5] * m[10] - m[6] * m[9]) * s;
		inv[1] = (m[2] * m[9] - m[1] * m[10]) * s;
		inv[2] = (m[1] * m[6] - m[2] * m[5]) * s;
		inv[4] = (m[6] * m[8] - m[4] * m[10]) * s;
		inv[5] = (m[0] * m[10] - m[2] * m[8]) * s;
		inv[6] = (m[2] * m[4] - m[0] * m[6]) * s;
		inv[8] = (m[4] * m[9] - m[5] * m[8]) * s;
		inv[9] = (m[1] * m[8] - m[0] * m[9]) * s;
		inv[10] = (m[0] * m[5] - m[1] * m[4]) * s;
		// p = (p' - t) A^-1, so the translation is -t A^-1.
		for (int c = 0; c < 3; ++c)
		{
			inv[4 * c + 3] = -(m[3] * inv[c] + m[7] * inv[4 + c] + m[11] * inv[8 + c]);
		}
		return inv;
	}

	float3 MinFloat3(const float3 &a, const float3 &b)
	{
		return { std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z) };
	}

	float3 MaxFloat3(const float3 &a, const float3 &b)
	{
		return { std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z) };
	}

	// Where the light tree build puts the light (MakeLightCluster): a triangle's centroid, a punctual light's position.
	float3 LightCentroid(const GpuLight &light)
	{
		GpuLight copy = light; // GetLightType is not const
		if (copy.GetLightType() != kLight_Area)
		{
			return float3(light.v1.x, light.v1.y, light.v1.z);
		}
		return float3((light.v1.x + light.v2.x + light.v3.x) * (1.0f / 3.0f),
					  (light.v1.y + light.v2.y + light.v3.y) * (1.0f / 3.0f),
					  (light.v1.z + light.v2.z + light.v3.z) * (1.0f / 3.0f));
	}

	// Bounds of the lights' centroids, empty (min above max) without lights.
	void CentroidBounds(std::span<const GpuLight> lights, float3 &boundsMin, float3 &boundsMax)
	{
		boundsMin = float3(FLT_MAX, FLT_MAX, FLT_MAX);
		boundsMax = float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
		for (const GpuLight &light: lights)
		{
			const float3 centroid = LightCentroid(light);
			boundsMin = MinFloat3(boundsMin, centroid);
			boundsMax = MaxFloat3(boundsMax, centroid);
		}
	}

	// The light's triangle moved by m, its UVs kept.
	GpuLight TransformLight(GpuLight light, const float *m)
	{
		for (float4 *v: { &light.v1, &light.v2, &light.v3 })
		{
			const float3 p = TransformPoint(m, v->x, v->y, v->z);
			*v = float4(p.x, p.y, p.z, v->w);
		}
		return light;
	}
} // namespace

RenderGPUScene::RenderGPUScene(RenderContext *renderContext) :
	renderContext_(renderContext), lightTreeBuilder_(std::make_unique<LightTreeBuilder>(renderContext)),
	textureStreamer_(std::make_unique<TextureStreamer>(renderContext)),
	geometryStreamer_(std::make_unique<GeometryStreamer>(renderContext))
{
	std::fill(std::begin(streamBuffers_), std::end(streamBuffers_), InvalidResourceHandle);
	std::fill(std::begin(streamBufferIndices), std::end(streamBufferIndices), InvalidResourceDescriptorIndex);
	dynamicLightsPipeline_ =
			renderContext->CreateComputePipeline(PATHTRACER_SHADER_DIR "DynamicLights.slang", "TransformDynamicLights");
	if (dynamicLightsPipeline_ == InvalidPipelineHandle)
	{
		throw std::runtime_error("Failed to create the dynamic lights pipeline (see the shader log above).");
	}
	swarmPipeline_ = renderContext->CreateComputePipeline(PATHTRACER_SHADER_DIR "LightSwarms.slang", "AnimateLightSwarms");
	if (swarmPipeline_ == InvalidPipelineHandle)
	{
		throw std::runtime_error("Failed to create the light swarm pipeline (see the shader log above).");
	}
	ptlasWritesPipeline_ = renderContext->CreateComputePipeline(PATHTRACER_SHADER_DIR "PartitionedTLAS.slang",
																"WritePartitionedTLASTransforms");
	if (ptlasWritesPipeline_ == InvalidPipelineHandle)
	{
		throw std::runtime_error("Failed to create the partitioned TLAS writes pipeline (see the shader log above).");
	}
	previousTransformsPipeline_ =
			renderContext->CreateComputePipeline(PATHTRACER_SHADER_DIR "SceneTransforms.slang", "CopyPreviousTransforms");
	if (previousTransformsPipeline_ == InvalidPipelineHandle)
	{
		throw std::runtime_error("Failed to create the previous transforms pipeline (see the shader log above).");
	}
	// ClusterLod.slang's kernels, in the order lodPipelines_ holds them.
	static const char *const kLodKernels[] = {
		"Clear", "ApplyResidency", "Traverse", "SelectClusters", "AllocateBlases", "ScatterReferences", "WriteInstances",
	};
	static_assert(std::size(kLodKernels) == sizeof(lodPipelines_) / sizeof(lodPipelines_[0]));
	for (size_t k = 0; k < std::size(kLodKernels); ++k)
	{
		lodPipelines_[k] = renderContext->CreateComputePipeline(PATHTRACER_SHADER_DIR "ClusterLod.slang", kLodKernels[k]);
		if (lodPipelines_[k] == InvalidPipelineHandle)
		{
			throw std::runtime_error("Failed to create the cluster LOD pipelines (see the shader log above).");
		}
	}
}

RenderGPUScene::~RenderGPUScene()
{
	DestroyInstanceStructures();
	// After the BLASes that link it.
	if (ommArray_ != InvalidAccelerationStructureHandle)
	{
		renderContext_->DestroyAccelerationStructure(ommArray_);
	}
	for (ResourceHandle texture: textures_)
	{
		renderContext_->DestroyResource(texture);
	}
	for (ResourceHandle buffer: streamBuffers_)
	{
		if (buffer != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(buffer);
		}
	}
	for (ResourceHandle buffer: { vertexBuffer_,
								  primitiveBuffer_,
								  materialBuffer_,
								  instanceBuffer_,
								  emitterBuffer_,
								  lightEmitterBuffer_,
								  ommIndexBuffer_ })
	{
		if (buffer != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(buffer);
		}
	}
	DestroyLights();
	DestroySkinUploads();
}

void RenderGPUScene::DestroySkinUploads()
{
	for (std::vector<ResourceHandle> *list: { &skinUploads_, &previousSkinnedPositions_ })
	{
		for (ResourceHandle buffer: *list)
		{
			if (buffer != InvalidResourceHandle)
			{
				renderContext_->DestroyResource(buffer);
			}
		}
		list->clear();
	}
	if (skinnedPrimitiveBases_ != InvalidResourceHandle)
	{
		renderContext_->DestroyResource(skinnedPrimitiveBases_);
		skinnedPrimitiveBases_ = InvalidResourceHandle;
	}
	skinnedLastFrameValid_ = false;
}

void RenderGPUScene::DestroyLights()
{
	for (LightFrameBuffers &frame: lightFrames_)
	{
		for (ResourceHandle buffer: { frame.transforms, frame.punctualLights, frame.emissionScales, frame.skinnedLights })
		{
			if (buffer != InvalidResourceHandle)
			{
				renderContext_->DestroyResource(buffer);
			}
		}
	}
	lightFrames_.clear();
	DestroyLightBuffers();
	lightCount_ = 0;
	lightTreeBuilt_ = false;
}

void RenderGPUScene::DestroyLightBuffers()
{
	for (ResourceHandle *buffer: { &lights_, &dynamicObjectLightBuffer_, &dynamicLightInstanceBuffer_, &allLightEmitters_ })
	{
		if (*buffer != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(*buffer);
			*buffer = InvalidResourceHandle;
		}
	}
	lightsPose_ = UINT32_MAX;
	swarmLightsWritten_ = false;
}

void RenderGPUScene::CreateLightBuffers(std::span<const GpuLight> punctualLights)
{
	DestroyLightBuffers();
	// At least one element each, so the bindings stay valid without lights. The dynamic lights start at rest,
	// and the first BuildLightTree moves them. The swarms' lights are left for their first Lights/Swarms.
	std::vector<GpuLight> lights(emissiveLights_.begin(), emissiveLights_.end());
	lights.insert(lights.end(), punctualLights.begin(), punctualLights.end());
	lights.resize(std::max<size_t>(lights.size() + swarmLightCount_, 1), GpuLight{});
	// Every swarm light's emission scale is the one slot after the scene's, always 1.
	std::vector<uint32_t> allEmitters = lightEmitters_;
	allEmitters.resize(emissiveLights_.size() + punctualLights.size(), 0);
	allEmitters.resize(lights.size(), static_cast<uint32_t>(emissionScales_.size()));
	std::vector<GpuLight> objectLights = dynamicObjectLights_;
	objectLights.resize(std::max<size_t>(objectLights.size(), 1), GpuLight{});
	// Per dynamic light, its row of the transforms UpdateLights writes: one per dynamic instance with lights, not
	// per dynamic instance, of which there may be millions without any.
	std::vector<uint32_t> lightInstances(std::max<size_t>(dynamicLightInstance_.size(), 1), 0);
	for (size_t i = 0; i < dynamicLightInstance_.size(); ++i)
	{
		lightInstances[i] = static_cast<uint32_t>(
				std::lower_bound(dynamicLitInstances_.begin(), dynamicLitInstances_.end(), dynamicLightInstance_[i]) -
				dynamicLitInstances_.begin());
	}

	auto create = [&](const auto &elements, bool unorderedAccess, const char *debugName, UploadBatchHandle batch)
	{
		using T = typename std::decay_t<decltype(elements)>::value_type;
		BufferDesc desc = {};
		desc.sizeInBytes = elements.size() * sizeof(T);
		desc.structureByteStride = sizeof(T);
		if (unorderedAccess)
		{
			desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
		}
		desc.debugName = debugName;
		return renderContext_->CreateBuffer(desc,
											unorderedAccess ? ResourceViewType::UnorderedAccess
															: ResourceViewType::ShaderResource,
											elements.data(),
											batch);
	};
	const UploadBatchHandle batch = renderContext_->BeginUpload();
	lights_ = create(lights, true, "Scene_Lights", batch);
	dynamicObjectLightBuffer_ = create(objectLights, false, "Scene_DynamicObjectLights", batch);
	dynamicLightInstanceBuffer_ = create(lightInstances, false, "Scene_DynamicLightInstances", batch);
	allLightEmitters_ = create(allEmitters, false, "Scene_AllLightEmitters", batch);
	renderContext_->EndUpload(batch);
}

std::vector<LightBlasDesc> RenderGPUScene::MakeLightBlases() const
{
	// As the paper finds, a BLAS per emissive mesh balances the TLAS's work against loose BLAS bounds: here a run of
	// the light buffer's triangles of one emissive instance, all static or all dynamic. Punctual lights get one each,
	// and every swarm is one, its lights orbiting within it so that its refit topology stays good.
	std::vector<LightBlasDesc> blases;
	const uint32_t triangles = static_cast<uint32_t>(emissiveLights_.size());
	auto emitter = [&](uint32_t i) { return i < lightEmitters_.size() ? lightEmitters_[i] : 0u; };
	for (uint32_t i = 0; i < triangles;)
	{
		const bool dynamic = i >= staticLightCount_;
		uint32_t j = i + 1;
		while (j < triangles && emitter(j) == emitter(i) && (j >= staticLightCount_) == dynamic)
		{
			++j;
		}
		blases.push_back({ i, j - i, dynamic });
		i = j;
	}
	const uint32_t punctual = static_cast<uint32_t>(punctualLights_.size());
	for (uint32_t k = 0; k < punctual; ++k)
	{
		blases.push_back({ triangles + k, 1, true });
	}
	for (uint32_t s = 0; s < swarms_.swarmCount && swarms_.lightsPerSwarm > 0; ++s)
	{
		blases.push_back({ swarmFirstLight_ + s * swarms_.lightsPerSwarm, swarms_.lightsPerSwarm, true });
	}
	return blases;
}

void RenderGPUScene::UpdateLights(const LightTreeOptions &tree, const LightSwarmDesc &swarms)
{
	const std::span<const GpuLight> lights = emissiveLights_;
	const std::vector<GpuLight> punctualLights = MakePunctualLights();
	// Without geometry there is nowhere to put them.
	const uint64_t swarmLights = boundsMin_.x <= boundsMax_.x && swarms.lightsPerSwarm > 0
										 ? std::min<uint64_t>(uint64_t(swarms.swarmCount) * swarms.lightsPerSwarm, 1u << 24)
										 : 0;
	if (swarmLights != swarmLightCount_ || (swarmLights > 0 && swarms.lightsPerSwarm != swarms_.lightsPerSwarm))
	{
		lightTreeBuilt_ = false;
	}
	swarms_ = swarms;
	swarms_.swarmCount = swarmLights > 0 ? static_cast<uint32_t>(swarmLights / swarms.lightsPerSwarm) : 0;
	if (!lightTreeBuilt_)
	{
		swarmLightCount_ = swarms_.swarmCount * swarms_.lightsPerSwarm;
		swarmFirstLight_ = static_cast<uint32_t>(lights.size() + punctualLights.size());
		// The punctual and swarm lights have no texture to average, so their flux scale is 1.
		std::vector<float> fluxScales = emissiveFluxScales_;
		fluxScales.resize(lights.size() + punctualLights.size() + swarmLightCount_, 1.0f);
		// So the old light buffers can go.
		renderContext_->WaitForGPUIdle();
		CreateLightBuffers(punctualLights);
		lightTreeBuilder_->Reset(fluxScales, allLightEmitters_, MakeLightBlases());
		lightTreeBuilt_ = true;
		refitEmissionGeneration_ = 0;
		CentroidBounds(lights.first(staticLightCount_), staticLightBoundsMin_, staticLightBoundsMax_);
		// The dynamic lights where the scene loaded them, until they first move.
		CentroidBounds(lights.subspan(staticLightCount_), dynamicLightBoundsMin_, dynamicLightBoundsMax_);
		logi("Lights: {} triangle(s), {} punctual, {} in {} swarm(s)",
			 lights.size(),
			 punctualLights.size(),
			 swarmLightCount_,
			 swarms_.swarmCount);
	}
	lightTreeOptions_ = tree;
	// May upload a new two-level layout, which waits for the GPU.
	lightTreeBuilder_->Prepare(tree.twoLevel, tree.maxLeafLights);

	// The swarms' flight: the middle spread of the scene across, its lower height up, kept in by the swarm's reach (its
	// radius and its lights' orbits, a third of it).
	if (swarmLightCount_ > 0)
	{
		const float3 size = boundsMax_ - boundsMin_;
		swarmRadius_ = std::max(swarms_.radius, 0.0f) * std::max(size.x, size.z);
		const float reach = swarmRadius_ * (4.0f / 3.0f);
		const float spread = std::clamp(swarms_.spread, 0.0f, 1.0f);
		const float3 centre = (boundsMin_ + boundsMax_) * 0.5f;
		const float halfX = std::max(0.5f * size.x * spread - reach, 0.0f);
		const float halfZ = std::max(0.5f * size.z * spread - reach, 0.0f);
		const float height = std::max(std::clamp(swarms_.height, 0.0f, 1.0f) * size.y - 2.0f * reach, 0.0f);
		swarmRegionMin_ = float3(centre.x - halfX, boundsMin_.y + reach, centre.z - halfZ);
		swarmRegionSize_ = float3(2.0f * halfX, height, 2.0f * halfZ);
	}
	if (dynamicLightsMoved_)
	{
		CPU_SCOPE("Light bounds");
		UpdateDynamicLightBounds();
		++dynamicLightPose_;
		dynamicLightsMoved_ = false;
	}
	CentroidBounds(punctualLights, punctualLightBoundsMin_, punctualLightBoundsMax_);
	lightCount_ = static_cast<uint32_t>(lights.size() + punctualLights.size() + swarmLightCount_);

	// BeginFrame has waited for the frame that last read this slot, so it can be overwritten. The dynamic
	// instances' transforms are only needed while the light buffer does not hold their pose yet; the point
	// lights, which are few, go every frame.
	lightFrames_.resize(renderContext_->GetFramesInFlight());
	lightFrame_ = renderContext_->GetCurrentFrameIndex();
	LightFrameBuffers &frame = lightFrames_[lightFrame_];
	transformsWritten_ = false;
	if (!dynamicObjectLights_.empty() && lightsPose_ != dynamicLightPose_)
	{
		CPU_SCOPE("Light transforms");
		// In parallel tasks into staging kept from frame to frame, then one upload: there may be millions.
		std::vector<DynamicLightTransform> &transforms = lightTransformStaging_;
		transforms.resize(dynamicLitInstances_.size());
		ParallelRanges(transforms.size(),
					   kInstancesPerTask,
					   [&](size_t begin, size_t end)
					   {
						   for (size_t i = begin; i < end; ++i)
						   {
							   const uint32_t d = dynamicLitInstances_[i];
							   const float *m = instances[dynamicInstances_[d]].worldMatrix;
							   std::copy(m, m + 12, transforms[i].m);
							   // The object-space corners are in the order CollectEmitters gave them at rest, which
							   // already accounts for a rest transform that mirrors.
							   transforms[i].swapCorners =
									   (Determinant3x3(m) < 0.0f) != (dynamicRestMirrored_[d] != 0) ? 1u : 0u;
						   }
					   });
		ReserveLightBuffer<DynamicLightTransform>(renderContext_,
												  frame.transforms,
												  frame.transformCapacity,
												  transforms.size(),
												  "Scene_DynamicLightTransforms");
		WriteLightRange<DynamicLightTransform>(renderContext_, frame.transforms, 0, transforms);
		// The skinned lights' corners as ApplyAnimationPose last skinned them, moved with the transforms.
		const std::span<const GpuLight> skinnedLights =
				std::span<const GpuLight>(dynamicObjectLights_).subspan(skinnedLightStart_);
		if (!skinnedLights.empty())
		{
			ReserveLightBuffer<GpuLight>(renderContext_,
										 frame.skinnedLights,
										 frame.skinnedLightCapacity,
										 skinnedLights.size(),
										 "Scene_SkinnedLights");
			WriteLightRange<GpuLight>(renderContext_, frame.skinnedLights, 0, skinnedLights);
		}
		transformsWritten_ = true;
	}
	ReserveLightBuffer<GpuLight>(renderContext_,
								 frame.punctualLights,
								 frame.punctualLightCapacity,
								 punctualLights.size(),
								 "Scene_PunctualLights");
	WriteLightRange<GpuLight>(renderContext_, frame.punctualLights, 0, punctualLights);
	// With the swarms' slot, at 1, after the scene's. Only when they changed since this frame's buffer was written.
	const bool newScaleBuffer = ReserveLightBuffer<float>(renderContext_,
														  frame.emissionScales,
														  frame.emissionScaleCapacity,
														  emissionScales_.size() + 1,
														  "Scene_EmissionScales");
	if (newScaleBuffer || frame.emissionScalesGeneration != emissionScalesGeneration_)
	{
		const float swarmScale = 1.0f;
		WriteLightRange<float>(renderContext_, frame.emissionScales, 0, emissionScales_);
		WriteLightRange<float>(renderContext_,
							   frame.emissionScales,
							   emissionScales_.size(),
							   std::span<const float>(&swarmScale, 1));
		frame.emissionScalesGeneration = emissionScalesGeneration_;
	}
}

void RenderGPUScene::AddLightPasses(FrameGraph &frame)
{
	if (lightFrames_.empty())
	{
		lightTreeBuilder_->ClearOutputs();
		return;
	}
	const LightFrameBuffers &lightFrame = lightFrames_[lightFrame_];

	// Read and written through its UAV, by the move and by the tree build's keys.
	const rg::ResourceId lights = frame.ImportBuffer(lights_, "Scene_Lights");
	const uint32_t dynamicLightCount = static_cast<uint32_t>(dynamicObjectLights_.size());
	const uint32_t punctualLightCount = static_cast<uint32_t>(punctualLights_.size());
	const uint32_t firstThread = transformsWritten_ ? 0u : dynamicLightCount;
	// There in every frame of a scene with lights to write, even one with none to write now, so that the dynamic
	// lights moving or stopping does not change the graph.
	if (dynamicLightCount + punctualLightCount > 0)
	{
		DynamicLightConstants constants = {};
		constants.firstThread = firstThread;
		constants.dynamicLightCount = dynamicLightCount;
		constants.punctualLightCount = punctualLightCount;
		constants.staticLightCount = staticLightCount_;
		constants.objectLightsHandle = frame.DescriptorIndex(dynamicObjectLightBuffer_);
		constants.lightInstancesHandle = frame.DescriptorIndex(dynamicLightInstanceBuffer_);
		// Not read when only the punctual lights are written, so any valid buffer then.
		constants.transformsHandle =
				frame.DescriptorIndex(transformsWritten_ ? lightFrame.transforms : dynamicObjectLightBuffer_);
		constants.punctualLightsHandle = frame.DescriptorIndex(lightFrame.punctualLights);
		constants.lightsHandle = frame.DescriptorIndex(lights_);
		// Not read without skinned lights, or when the dynamic lights are not moved this frame.
		const bool skinned = transformsWritten_ && skinnedLightStart_ < dynamicLightCount;
		constants.skinnedLightStart = skinned ? skinnedLightStart_ : dynamicLightCount;
		constants.skinnedLightsHandle =
				frame.DescriptorIndex(skinned ? lightFrame.skinnedLights : dynamicObjectLightBuffer_);
		const uint32_t threads = dynamicLightCount + punctualLightCount - firstThread;
		const PipelineHandle pipeline = dynamicLightsPipeline_;

		frame.AddPass(rg::Pass::Compute("Lights/Dynamic lights")
									.Use(lights, rg::Access::ComputeShaderReadWrite)
									.Executes(
											[pipeline, constants, threads](rg::PassContext &ctx)
											{
												if (threads == 0)
												{
													return;
												}
												ctx.rc.SetComputePipeline(pipeline);
												ctx.rc.SetCompute32BitConstants(&constants, sizeof(constants) / sizeof(uint32_t));
												ctx.rc.Dispatch((threads + DYNAMIC_LIGHTS_GROUP_SIZE - 1) / DYNAMIC_LIGHTS_GROUP_SIZE, 1, 1);
											}));
		if (transformsWritten_)
		{
			lightsPose_ = dynamicLightPose_;
			transformsWritten_ = false;
		}
	}

	// The swarms move every frame their time does, and are written once after the light buffer is made and whenever
	// a setting changes. The pass is there every frame, so that pausing them does not change the graph.
	if (swarmLightCount_ > 0)
	{
		LightSwarmConstants constants = {};
		constants.regionMin = swarmRegionMin_;
		constants.time = swarms_.seconds;
		constants.regionSize = swarmRegionSize_;
		constants.radius = swarmRadius_;
		constants.firstLight = swarmFirstLight_;
		constants.lightsPerSwarm = swarms_.lightsPerSwarm;
		constants.lightCount = swarmLightCount_;
		constants.lightsHandle = frame.DescriptorIndex(lights_);
		constants.intensity = std::max(swarms_.intensity, 0.0f);
		constants.flashRate = std::max(swarms_.flashRate, 0.0f);
		constants.speed = swarms_.speed;
		constants.seed = swarms_.seed;
		const bool write =
				!swarmLightsWritten_ || std::memcmp(&constants, &swarmWrittenConstants_, sizeof(constants)) != 0;
		swarmLightsWritten_ = true;
		swarmWrittenConstants_ = constants;
		const PipelineHandle pipeline = swarmPipeline_;
		const uint32_t groups = (swarmLightCount_ + LIGHT_SWARM_GROUP_SIZE - 1) / LIGHT_SWARM_GROUP_SIZE;
		frame.AddPass(rg::Pass::Compute("Lights/Swarms")
									.Use(lights, rg::Access::ComputeShaderReadWrite)
									.Executes(
											[pipeline, constants, groups, write](rg::PassContext &ctx)
											{
												if (!write)
												{
													return;
												}
												ctx.rc.SetComputePipeline(pipeline);
												ctx.rc.SetCompute32BitConstants(&constants, sizeof(constants) / sizeof(uint32_t));
												ctx.rc.Dispatch(groups, 1, 1);
											}));
	}

	LightTreeBuilder::Inputs inputs;
	inputs.lights = lights_;
	inputs.emissionScales = lightFrame.emissionScales;
	// A change in the scene's emission scales reaches the static BLASes too.
	inputs.refitStatic = refitEmissionGeneration_ != emissionScalesGeneration_;
	refitEmissionGeneration_ = emissionScalesGeneration_;
	// Over the parts that have lights, as an empty part's bounds are inverted.
	struct Part
	{
		uint32_t count;
		float3 boundsMin;
		float3 boundsMax;
	};
	const uint32_t triangleLights = static_cast<uint32_t>(emissiveLights_.size());
	const float reach = swarmRadius_ * (4.0f / 3.0f);
	const Part parts[] = { { staticLightCount_, staticLightBoundsMin_, staticLightBoundsMax_ },
						   { triangleLights - staticLightCount_, dynamicLightBoundsMin_, dynamicLightBoundsMax_ },
						   { static_cast<uint32_t>(punctualLights_.size()), punctualLightBoundsMin_, punctualLightBoundsMax_ },
						   { swarmLightCount_,
							 swarmRegionMin_ - float3(reach, reach, reach),
							 swarmRegionMin_ + swarmRegionSize_ + float3(reach, reach, reach) } };
	inputs.boundsMin = float3(FLT_MAX, FLT_MAX, FLT_MAX);
	inputs.boundsMax = float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
	for (const Part &part: parts)
	{
		if (part.count > 0)
		{
			inputs.boundsMin = MinFloat3(inputs.boundsMin, part.boundsMin);
			inputs.boundsMax = MaxFloat3(inputs.boundsMax, part.boundsMax);
		}
	}
	lightTreeBuilder_->AddPasses(frame, inputs);
}

void RenderGPUScene::UseForTracing(rg::Pass &pass, FrameGraph &frame, bool opacityMicromaps, bool previousShadows) const
{
	if (frameTlases_.empty())
	{
		return;
	}
	const rg::Access structure = rg::Access::AccelerationStructureRead;
	const FrameTLASes &current = frameTlases_[tlasFrame_];
	const bool micromaps = opacityMicromaps && HasOpacityMicromaps();
	frame.UseBuffer(pass, GetTLASSRV(opacityMicromaps), micromaps ? "Scene_TLAS_OMM" : "Scene_TLAS", structure);
	if (micromaps && current.omm2StateTlasSRV != InvalidResourceHandle)
	{
		frame.UseBuffer(pass, current.omm2StateTlasSRV, "Scene_TLAS_OMM2State", structure);
	}
	if (previousShadows)
	{
		frame.UseBuffer(pass, GetPreviousShadowTLASSRV(opacityMicromaps), "Scene_PreviousShadowTLAS", structure);
	}
	UseClusterLodStructures(pass, frame, previousShadows, structure);
	const rg::Access read = rg::Access::RaytracingShaderRead;
	// For the object motion vectors; Scene/Previous transforms writes it.
	frame.UseBuffer(pass, previousTransforms_, "Scene_PreviousTransforms", read);
	// Written by the skinning copy, so in the graph; static scenes leave it out like the other scene buffers.
	if (!skinnedBlases_.empty())
	{
		frame.UseBuffer(pass, vertexBuffer_, "Scene_Vertices", read);
	}

	if (lightFrames_.empty())
	{
		return;
	}
	frame.UseBuffer(pass, lights_, "Scene_Lights", read);
	for (rg::ResourceId output: { lightTreeBuilder_->GetNodes(), lightTreeBuilder_->GetLeafLights(),
								  lightTreeBuilder_->GetLeafOfLight(), lightTreeBuilder_->GetPower() })
	{
		if (output.IsValid())
		{
			FrameGraph::Use(pass, output, read);
		}
	}
}

Animation::AnimationData RenderGPUScene::GetAnimationData() const
{
	Animation::AnimationData data;
	data.nodes = animatedNodes_;
	data.channels = animationChannels_;
	data.times = animationTimes_;
	data.values = animationValues_;
	data.skins = skins_;
	data.joints = skinJoints_;
	data.skinnedPrimitives = skinnedPrimitives_;
	data.influences = skinInfluences_;
	data.bindVertices = skinBindVertices_;
	data.morphSets = morphSets_;
	data.morphWeights = morphWeights_;
	data.morphTargets = morphTargets_;
	data.morphDeltas = morphDeltas_;
	return data;
}

void RenderGPUScene::ApplyAnimationPose(const Animation::Pose &pose)
{
	// A pose from other tables (an earlier scene's) does not fit these.
	if (animatedNodes_.empty() || pose.nodeWorlds.size() != animatedNodes_.size())
	{
		return;
	}

	CPU_SCOPE("Apply pose");
	ParallelRanges(pose.instances.size(),
				   kInstancesPerTask,
				   [&](size_t begin, size_t end)
				   {
					   for (size_t k = begin; k < end; ++k)
					   {
						   const Animation::InstancePlacement &placement = pose.instances[k];
						   if (placement.instance < instances.size())
						   {
							   const Animation::Matrix3x4 &world = pose.nodeWorlds[placement.node];
							   std::copy(world.begin(), world.end(), instances[placement.instance].worldMatrix);
						   }
					   }
				   });
	for (SceneCamera &camera: sceneCameras_)
	{
		if (camera.animatedNode != Animation::kNone)
		{
			const Animation::Matrix3x4 &world = pose.nodeWorlds[camera.animatedNode];
			std::copy(world.begin(), world.end(), camera.worldMatrix);
		}
	}
	// UpdateLights writes the punctual lights every frame.
	for (PunctualLight &light: punctualLights_)
	{
		if (light.animatedNode != Animation::kNone)
		{
			const Animation::Matrix3x4 &world = pose.nodeWorlds[light.animatedNode];
			light.position = float3(world[3], world[7], world[11]);
			light.direction = float3(-world[8], -world[9], -world[10]);
			NormaliseFloat3(light.direction);
		}
	}

	if (!dynamicInstances_.empty())
	{
		++dynamicPoseGeneration_;
	}
	dynamicLightsMoved_ = !dynamicObjectLights_.empty();

	// The vertex buffer rows of the skinned vertices, their UVs kept.
	if (!skinnedVertices_.empty() && pose.skinnedVertices.size() == skinnedVertices_.size())
	{
		for (size_t v = 0; v < skinnedVertices_.size(); ++v)
		{
			const Animation::SkinVertex &skinned = pose.skinnedVertices[v];
			GpuVertex &row = skinnedVertices_[v];
			row.position = float3(skinned.position[0], skinned.position[1], skinned.position[2]);
			row.normal = float3(skinned.normal[0], skinned.normal[1], skinned.normal[2]);
			row.tangent = float4(skinned.tangent[0], skinned.tangent[1], skinned.tangent[2], skinned.tangent[3]);
		}
		++skinPoseGeneration_;
		UpdateSkinnedLights();
	}
}

RenderGPUScene::CameraPose RenderGPUScene::PoseOf(const SceneCamera &camera)
{
	// Rows of the ComposeTRS layout are where the node's axes go, the 4th column its position.
	const float *m = camera.worldMatrix;
	CameraPose pose;
	pose.position = float3(m[3], m[7], m[11]);
	pose.front = float3(-m[8], -m[9], -m[10]);
	pose.up = float3(m[4], m[5], m[6]);
	NormaliseFloat3(pose.front);
	NormaliseFloat3(pose.up);
	pose.yFov = camera.yFov;
	return pose;
}

uint32_t RenderGPUScene::FindAnimatedCamera() const
{
	for (uint32_t i = 0; i < static_cast<uint32_t>(sceneCameras_.size()); ++i)
	{
		if (sceneCameras_[i].animatedNode != UINT32_MAX)
		{
			return i;
		}
	}
	return UINT32_MAX;
}

uint32_t RenderGPUScene::GetStillCameraCount() const
{
	uint32_t count = 0;
	for (const SceneCamera &camera: sceneCameras_)
	{
		count += camera.animatedNode == UINT32_MAX;
	}
	return count;
}

RenderGPUScene::CameraPose RenderGPUScene::GetStillCameraPose(uint32_t still) const
{
	for (const SceneCamera &camera: sceneCameras_)
	{
		if (camera.animatedNode == UINT32_MAX && still-- == 0)
		{
			return PoseOf(camera);
		}
	}
	return {};
}

std::vector<uint32_t> RenderGPUScene::FindEmissiveInstances(uint32_t materialIndex) const
{
	std::vector<uint8_t> uses(instances.size(), 0);
	for (const TLASInstanceRef &ref: EnumerateTLASInstances())
	{
		uses[ref.instance] |= primitiveDescs[ref.primitive].materialIndex == materialIndex;
	}
	std::vector<uint32_t> found;
	for (uint32_t ordinal = 0; ordinal < static_cast<uint32_t>(emissiveInstances_.size()); ++ordinal)
	{
		if (uses[emissiveInstances_[ordinal]])
		{
			found.push_back(ordinal);
		}
	}
	return found;
}

std::vector<uint32_t> RenderGPUScene::ClusterEmissiveInstances(float linkDistance, uint32_t &clusterCount) const
{
	const uint32_t count = static_cast<uint32_t>(emissiveInstances_.size());
	clusterCount = 0;
	if (count == 0 || !(linkDistance > 0.0f))
	{
		return {};
	}

	// A grid of linkDistance cells, so a pair within linkDistance is in the same or a neighbouring cell. The
	// emissive instances are sorted by cell, and each cell is a range of that order.
	std::vector<float3> positions(count);
	std::vector<std::array<int32_t, 3>> cells(count);
	auto cellKey = [](const std::array<int32_t, 3> &c)
	{
		// 21 bits a coordinate, which wraps only for scenes over 2M cells across, and then only costs time.
		return (static_cast<uint64_t>(c[0] & 0x1FFFFF) << 42) | (static_cast<uint64_t>(c[1] & 0x1FFFFF) << 21) |
			   static_cast<uint64_t>(c[2] & 0x1FFFFF);
	};
	std::vector<uint64_t> keys(count);
	for (uint32_t i = 0; i < count; ++i)
	{
		const float *m = instances[emissiveInstances_[i]].worldMatrix;
		positions[i] = float3(m[3], m[7], m[11]);
		cells[i] = { static_cast<int32_t>(floorf(m[3] / linkDistance)),
					 static_cast<int32_t>(floorf(m[7] / linkDistance)),
					 static_cast<int32_t>(floorf(m[11] / linkDistance)) };
		keys[i] = cellKey(cells[i]);
	}
	std::vector<uint32_t> order(count);
	std::iota(order.begin(), order.end(), 0u);
	std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; });
	std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> ranges; // cell -> [begin, end) into order
	ranges.reserve(count);
	for (uint32_t begin = 0; begin < count;)
	{
		uint32_t end = begin + 1;
		while (end < count && keys[order[end]] == keys[order[begin]])
		{
			++end;
		}
		ranges.emplace(keys[order[begin]], std::make_pair(begin, end));
		begin = end;
	}

	// Union-find over the emissive instances, the smaller root kept so the roots are each cluster's first.
	std::vector<uint32_t> root(count);
	std::iota(root.begin(), root.end(), 0u);
	auto find = [&](uint32_t i)
	{
		while (root[i] != i)
		{
			root[i] = root[root[i]];
			i = root[i];
		}
		return i;
	};
	const float linkSquared = linkDistance * linkDistance;
	for (uint32_t i = 0; i < count; ++i)
	{
		for (int32_t dx = -1; dx <= 1; ++dx)
		{
			for (int32_t dy = -1; dy <= 1; ++dy)
			{
				for (int32_t dz = -1; dz <= 1; ++dz)
				{
					const auto range = ranges.find(cellKey({ cells[i][0] + dx, cells[i][1] + dy, cells[i][2] + dz }));
					if (range == ranges.end())
					{
						continue;
					}
					for (uint32_t k = range->second.first; k < range->second.second; ++k)
					{
						const uint32_t j = order[k];
						// Each pair once.
						if (j <= i)
						{
							continue;
						}
						const float3 d = positions[j] - positions[i];
						if (d.x * d.x + d.y * d.y + d.z * d.z > linkSquared)
						{
							continue;
						}
						const uint32_t a = find(i);
						const uint32_t b = find(j);
						if (a != b)
						{
							root[std::max(a, b)] = std::min(a, b);
						}
					}
				}
			}
		}
	}

	std::vector<uint32_t> cluster(count);
	for (uint32_t i = 0; i < count; ++i)
	{
		const uint32_t r = find(i);
		cluster[i] = r == i ? clusterCount++ : cluster[r];
	}
	return cluster;
}

void RenderGPUScene::SetEmissionScale(uint32_t emissiveInstance, float scale)
{
	scale = std::max(scale, 0.0f);
	if (emissiveInstance >= emissionScales_.size() || emissionScales_[emissiveInstance] == scale)
	{
		return;
	}
	emissionScales_[emissiveInstance] = scale;
	++emissionScalesGeneration_;
}

void RenderGPUScene::UpdateDynamicLightBounds()
{
	// Looser than the moved centroids' own bounds, which only costs the Morton codes some precision: each instance's
	// object-space box moved as a box, its centre transformed and its half size through the matrix's magnitudes (Arvo),
	// which is the moved corners' bounds. In parallel tasks with bounds of their own: there may be millions.
	const size_t count = dynamicLitInstances_.size();
	using Bounds = std::array<float3, 2>;
	const Bounds empty = { float3(FLT_MAX, FLT_MAX, FLT_MAX), float3(-FLT_MAX, -FLT_MAX, -FLT_MAX) };
	std::vector<Bounds> taskBounds(std::max<size_t>((count + kInstancesPerTask - 1) / kInstancesPerTask, 1), empty);
	ParallelRanges(count,
				   kInstancesPerTask,
				   [&](size_t begin, size_t end)
				   {
					   Bounds bounds = empty;
					   for (size_t k = begin; k < end; ++k)
					   {
						   // Only the dynamic instances with lights have bounds.
						   const uint32_t i = dynamicLitInstances_[k];
						   const float3 lo = dynamicObjectLightBounds_[i][0];
						   const float3 hi = dynamicObjectLightBounds_[i][1];
						   if (lo.x > hi.x)
						   {
							   continue;
						   }
						   float3 worldLo, worldHi;
						   TransformBox(instances[dynamicInstances_[i]].worldMatrix, lo, hi, worldLo, worldHi);
						   bounds[0] = MinFloat3(bounds[0], worldLo);
						   bounds[1] = MaxFloat3(bounds[1], worldHi);
					   }
					   taskBounds[begin / kInstancesPerTask] = bounds;
				   });
	dynamicLightBoundsMin_ = empty[0];
	dynamicLightBoundsMax_ = empty[1];
	for (const Bounds &bounds: taskBounds)
	{
		dynamicLightBoundsMin_ = MinFloat3(dynamicLightBoundsMin_, bounds[0]);
		dynamicLightBoundsMax_ = MaxFloat3(dynamicLightBoundsMax_, bounds[1]);
	}
}

void RenderGPUScene::UpdateSkinnedLights()
{
	if (skinnedLightCorners_.empty())
	{
		return;
	}
	// A skinned instance's lights are all skinned (every primitive of its mesh is), so its bounds start afresh.
	for (uint32_t instance: skinnedLightInstances_)
	{
		dynamicObjectLightBounds_[instance] = { float3(FLT_MAX, FLT_MAX, FLT_MAX),
												float3(-FLT_MAX, -FLT_MAX, -FLT_MAX) };
	}
	const size_t count = skinnedLightCorners_.size() / 3;
	for (size_t k = 0; k < count; ++k)
	{
		GpuLight &light = dynamicObjectLights_[skinnedLightStart_ + k];
		float4 *corners[3] = { &light.v1, &light.v2, &light.v3 };
		for (size_t c = 0; c < 3; ++c)
		{
			const float3 &p = skinnedVertices_[skinnedLightCorners_[3 * k + c]].position;
			*corners[c] = float4(p.x, p.y, p.z, corners[c]->w);
		}
		const float3 centroid = LightCentroid(light);
		std::array<float3, 2> &bounds = dynamicObjectLightBounds_[dynamicLightInstance_[skinnedLightStart_ + k]];
		bounds[0] = MinFloat3(bounds[0], centroid);
		bounds[1] = MaxFloat3(bounds[1], centroid);
	}
}

void RenderGPUScene::PartitionDynamicLights(std::vector<uint32_t> &emitters)
{
	dynamicObjectLights_.clear();
	dynamicLightInstance_.clear();
	dynamicLitInstances_.clear();
	dynamicObjectLightBounds_.assign(dynamicInstances_.size(),
									 { float3(FLT_MAX, FLT_MAX, FLT_MAX), float3(-FLT_MAX, -FLT_MAX, -FLT_MAX) });
	dynamicLightsMoved_ = false;
	emissiveInstances_.clear();
	skinnedLightStart_ = 0;
	skinnedLightCorners_.clear();
	skinnedLightInstances_.clear();

	const uint32_t lightCount = static_cast<uint32_t>(emissiveLights_.size());
	staticLightCount_ = lightCount;
	const std::vector<TLASInstanceRef> refs = EnumerateTLASInstances();

	// Calls visit(TLAS instance ref, triangle, light) for each triangle light, through the emitter tables.
	auto forEachLightTriangle = [&](auto visit)
	{
		for (size_t i = 0; i < refs.size(); ++i)
		{
			const uint32_t table = emitters[i];
			if (table == INVALID_LIGHT_INDEX)
			{
				continue;
			}
			const uint32_t triangles = primitiveDescs[refs[i].primitive].indexCount / 3;
			for (uint32_t t = 0; t < triangles; ++t)
			{
				uint32_t &light = emitters[table + t];
				if (light != INVALID_LIGHT_INDEX)
				{
					visit(refs[i], t, light);
				}
			}
		}
	};
	// Calls visit(scene instance, light) for each triangle light.
	auto forEachLight = [&](auto visit)
	{
		forEachLightTriangle([&](const TLASInstanceRef &ref, uint32_t, uint32_t &light) { visit(ref.instance, light); });
	};

	std::vector<uint32_t> instanceLights(instances.size(), 0);
	std::vector<uint8_t> emissive(instances.size(), 0);
	for (size_t i = 0; i < refs.size(); ++i)
	{
		emissive[refs[i].instance] |= emitters[i] != INVALID_LIGHT_INDEX;
	}
	forEachLight([&](uint32_t instance, uint32_t &) { ++instanceLights[instance]; });

	constexpr uint32_t kLoggedEmissiveInstances = 32;
	uint32_t ordinal = 0;
	uint32_t dynamicEmitters = 0;
	std::vector<uint32_t> emissiveOfInstance(instances.size(), UINT32_MAX);
	for (uint32_t instance = 0; instance < static_cast<uint32_t>(instances.size()); ++instance)
	{
		if (!emissive[instance])
		{
			continue;
		}
		emissiveOfInstance[instance] = ordinal;
		emissiveInstances_.push_back(instance);
		const bool dynamic = dynamicOfInstance_[instance] != UINT32_MAX;
		dynamicEmitters += dynamic ? 1 : 0;
		// Only the first few: a scene with a million emitters would spend minutes logging them.
		if (ordinal < kLoggedEmissiveInstances)
		{
			const float *m = instances[instance].worldMatrix;
			logi("GPUScene: emissive instance {} (scene instance {} at {:.2f}, {:.2f}, {:.2f}): {} triangle light(s), {}",
				 ordinal,
				 instance,
				 m[3],
				 m[7],
				 m[11],
				 instanceLights[instance],
				 dynamic ? "dynamic" : "static");
		}
		++ordinal;
	}
	if (ordinal > kLoggedEmissiveInstances)
	{
		logi("GPUScene: ... and {} more emissive instance(s); {} of all {} are dynamic",
			 ordinal - kLoggedEmissiveInstances,
			 dynamicEmitters,
			 ordinal);
	}
	// Every emissive instance at its loaded emission, and each light's instance in the final order.
	emissionScales_.assign(emissiveInstances_.size(), 1.0f);
	++emissionScalesGeneration_;
	auto findLightEmitters = [&]
	{
		lightEmitters_.assign(lightCount, 0);
		forEachLight([&](uint32_t instance, uint32_t &light) { lightEmitters_[light] = emissiveOfInstance[instance]; });
	};
	if (dynamicEmitters == 0)
	{
		findLightEmitters();
		return;
	}

	// Static lights first, then the rigid dynamic ones, then the skinned ones, each in their old order. A skinned
	// light keeps the skinned vertices of its corners, in the order CollectEmitters gave them at rest.
	std::vector<uint32_t> dynamicOfLight(lightCount, UINT32_MAX);
	std::vector<std::array<uint32_t, 3>> skinnedCorners(lightCount, { UINT32_MAX, UINT32_MAX, UINT32_MAX });
	std::vector<uint32_t> skinnedFirstVertex(primitiveDescs.size(), UINT32_MAX);
	for (const Animation::SkinnedPrimitive &primitive: skinnedPrimitives_)
	{
		if (primitive.primitive < skinnedFirstVertex.size())
		{
			skinnedFirstVertex[primitive.primitive] = primitive.firstVertex;
		}
	}
	uint32_t unskinnableLights = 0;
	forEachLightTriangle(
			[&](const TLASInstanceRef &ref, uint32_t t, uint32_t &light)
			{
				const uint32_t dynamicInstance = dynamicOfInstance_[ref.instance];
				dynamicOfLight[light] = dynamicInstance;
				const uint32_t first = skinnedFirstVertex[ref.primitive];
				if (dynamicInstance == UINT32_MAX || first == UINT32_MAX)
				{
					return;
				}
				const PrimitiveGPUDesc &desc = primitiveDescs[ref.primitive];
				const uint64_t index = static_cast<uint64_t>(desc.indexOffset) + 3ull * t;
				if (index + 3 > indices_.size() ||
					static_cast<uint64_t>(first) + desc.vertexCount > skinnedVertices_.size())
				{
					++unskinnableLights;
					return;
				}
				const uint32_t *triangle = &indices_[index];
				if (triangle[0] >= desc.vertexCount || triangle[1] >= desc.vertexCount ||
					triangle[2] >= desc.vertexCount)
				{
					++unskinnableLights;
					return;
				}
				const bool mirrored = dynamicRestMirrored_[dynamicInstance] != 0;
				skinnedCorners[light] = { first + triangle[0],
										  first + triangle[mirrored ? 2 : 1],
										  first + triangle[mirrored ? 1 : 2] };
			});
	if (unskinnableLights > 0)
	{
		logw("GPUScene: {} skinned triangle light(s) without their staged indices only follow the skin's anchor",
			 unskinnableLights);
	}
	std::vector<uint32_t> newIndex(lightCount);
	uint32_t next = 0;
	for (uint32_t light = 0; light < lightCount; ++light)
	{
		if (dynamicOfLight[light] == UINT32_MAX)
		{
			newIndex[light] = next++;
		}
	}
	staticLightCount_ = next;

	// The instances are at rest while the scene loads.
	std::vector<std::array<float, 12>> objectFromWorld;
	for (uint32_t instance: dynamicInstances_)
	{
		objectFromWorld.push_back(InvertAffine(instances[instance].worldMatrix));
	}
	for (const bool skinnedPart: { false, true })
	{
		if (skinnedPart)
		{
			skinnedLightStart_ = static_cast<uint32_t>(dynamicObjectLights_.size());
		}
		for (uint32_t light = 0; light < lightCount; ++light)
		{
			const uint32_t dynamicInstance = dynamicOfLight[light];
			const bool skinned = skinnedCorners[light][0] != UINT32_MAX;
			if (dynamicInstance == UINT32_MAX || skinned != skinnedPart)
			{
				continue;
			}
			newIndex[light] = next++;
			dynamicLightInstance_.push_back(dynamicInstance);
			// At rest a skinned mesh's instance is still at its own node, which these corners are in until the
			// first pose moves both to the anchor (UpdateSkinnedLights).
			dynamicObjectLights_.push_back(
					TransformLight(emissiveLights_[light], objectFromWorld[dynamicInstance].data()));
			const float3 centroid = LightCentroid(dynamicObjectLights_.back());
			std::array<float3, 2> &bounds = dynamicObjectLightBounds_[dynamicInstance];
			bounds[0] = MinFloat3(bounds[0], centroid);
			bounds[1] = MaxFloat3(bounds[1], centroid);
			if (skinned)
			{
				skinnedLightCorners_.insert(skinnedLightCorners_.end(),
											skinnedCorners[light].begin(),
											skinnedCorners[light].end());
				skinnedLightInstances_.push_back(dynamicInstance);
			}
		}
	}
	std::sort(skinnedLightInstances_.begin(), skinnedLightInstances_.end());
	skinnedLightInstances_.erase(std::unique(skinnedLightInstances_.begin(), skinnedLightInstances_.end()),
								 skinnedLightInstances_.end());
	if (!skinnedLightCorners_.empty())
	{
		logi("GPUScene: {} skinned triangle light(s) over {} skinned instance(s) follow the pose",
			 skinnedLightCorners_.size() / 3,
			 skinnedLightInstances_.size());
	}

	std::vector<GpuLight> lights(lightCount);
	std::vector<float> fluxScales(lightCount);
	for (uint32_t light = 0; light < lightCount; ++light)
	{
		lights[newIndex[light]] = emissiveLights_[light];
		fluxScales[newIndex[light]] = emissiveFluxScales_[light];
	}
	emissiveLights_ = std::move(lights);
	emissiveFluxScales_ = std::move(fluxScales);
	forEachLight([&](uint32_t, uint32_t &light) { light = newIndex[light]; });
	findLightEmitters();
	lightTreeBuilt_ = false;

	dynamicLitInstances_.assign(dynamicLightInstance_.begin(), dynamicLightInstance_.end());
	std::sort(dynamicLitInstances_.begin(), dynamicLitInstances_.end());
	dynamicLitInstances_.erase(std::unique(dynamicLitInstances_.begin(), dynamicLitInstances_.end()),
							   dynamicLitInstances_.end());
}

void RenderGPUScene::AppendPunctualLightEmitters()
{
	const uint32_t firstSlot = static_cast<uint32_t>(emissionScales_.size());
	for (uint32_t i = 0; i < static_cast<uint32_t>(punctualLights_.size()); ++i)
	{
		lightEmitters_.push_back(firstSlot + i);
	}
	emissionScales_.resize(firstSlot + punctualLights_.size(), 1.0f);
	++emissionScalesGeneration_;
	lightTreeBuilt_ = false;
}

std::vector<GpuLight> RenderGPUScene::MakePunctualLights() const
{
	// KHR_lights_punctual intensities are photometric (candela), but emissive strengths and the sun are used as
	// radiometric values (W/m^2/sr, W/m^2), as Blender writes them. Blender's exporter in its default "Standard"
	// lighting mode multiplies only the punctual lights by 683 lm/W, so taken as is they are 683x too bright next
	// to the emissive meshes. Dividing by the same luminous efficacy brings them back to the radiometric scale.
	constexpr float kLumensPerWatt = 683.0f;
	std::vector<GpuLight> lights;
	lights.reserve(punctualLights_.size());
	for (const PunctualLight &light: punctualLights_)
	{
		const float3 radiantIntensity(light.intensity.x / kLumensPerWatt,
									  light.intensity.y / kLumensPerWatt,
									  light.intensity.z / kLumensPerWatt);
		lights.push_back(light.spot != 0 ? MakeSpotLight(radiantIntensity,
														light.position,
														light.range,
														light.direction,
														light.outerConeAngle,
														light.innerConeAngle)
										 : MakePointLight(radiantIntensity, light.position, light.range));
	}
	return lights;
}

void RenderGPUScene::BuildGPUScene(const Scene::GLTFScene &scene)
{
	BuildGPUScene(scene, {});
}

void RenderGPUScene::BuildGPUScene(const Scene::GLTFScene &scene, const std::filesystem::path &cachePath)
{
	meshDescs.clear();
	primitiveDescs.clear();
	vertices_.clear();
	indices_.clear();
	meshletData_.clear();
	meshletVertices_.clear();
	meshletTriangles_.clear();
	clusterLod_.Clear();

	// Materials are appended with one extra default entry at the end for primitives that have none.
	const uint32_t defaultMaterialIndex = static_cast<uint32_t>(scene.GetMaterialCount());

	size_t skippedPrimitives = 0;
	for (size_t m = 0; m < scene.GetMeshCount(); ++m)
	{
		const Scene::Mesh &mesh = scene.GetMesh(m);

		MeshGPUDesc meshDesc = {};
		meshDesc.primitiveOffset = static_cast<uint32_t>(primitiveDescs.size());
		meshDesc.primitiveCount = static_cast<uint32_t>(mesh.GetPrimitiveCount());
		meshDescs.push_back(meshDesc);

		for (const Scene::Primitive &primitive: mesh.GetPrimitives())
		{
			PrimitiveGPUDesc desc = {};
			const int32_t materialIndex = primitive.GetMaterialIndex();
			desc.materialIndex = (materialIndex >= 0 && static_cast<size_t>(materialIndex) < scene.GetMaterialCount())
										 ? static_cast<uint32_t>(materialIndex)
										 : defaultMaterialIndex;

			// Keep a row for every primitive so mesh/primitive indexing stays intact; unusable
			// ones simply have no geometry and get no BLAS.
			if (!IsUsablePrimitive(primitive))
			{
				++skippedPrimitives;
				primitiveDescs.push_back(desc);
				continue;
			}

			desc.vertexOffset = static_cast<uint32_t>(vertices_.size());
			desc.vertexCount = static_cast<uint32_t>(primitive.GetVertexCount());
			desc.indexOffset = static_cast<uint32_t>(indices_.size());
			desc.indexCount = static_cast<uint32_t>(primitive.GetIndexCount());

			// The attribute arrays come out of the same vertex remap, so they hold one entry per vertex.
			const float *p = primitive.GetPositions().data();
			const float *n = primitive.GetNormals().data();
			const float *uv = primitive.GetTexCoord0().data();
			const float *t = primitive.GetTangents().data();
			for (size_t v = 0; v < desc.vertexCount; ++v)
			{
				GpuVertex &vertex = vertices_.emplace_back();
				vertex.position = float3(p[3 * v], p[3 * v + 1], p[3 * v + 2]);
				vertex.normal = float3(n[3 * v], n[3 * v + 1], n[3 * v + 2]);
				vertex.texCoord = float2(uv[2 * v], uv[2 * v + 1]);
				vertex.tangent = float4(t[4 * v], t[4 * v + 1], t[4 * v + 2], t[4 * v + 3]);
			}
			// Indices stay local to the primitive; vertexOffset rebases them.
			indices_.insert(indices_.end(), primitive.GetIndices().begin(), primitive.GetIndices().end());

			static_assert(sizeof(Scene::Meshlet) % sizeof(uint32_t) == 0);
			const auto &meshlets = primitive.GetMeshlets();
			desc.meshletOffset =
					static_cast<uint32_t>(meshletData_.size() / (sizeof(Scene::Meshlet) / sizeof(uint32_t)));
			desc.meshletCount = static_cast<uint32_t>(meshlets.size());
			desc.meshletVerticesOffset = static_cast<uint32_t>(meshletVertices_.size());
			desc.meshletTrianglesOffset = static_cast<uint32_t>(meshletTriangles_.size());
			const auto *meshletWords = reinterpret_cast<const uint32_t *>(meshlets.data());
			meshletData_.insert(meshletData_.end(),
								meshletWords,
								meshletWords + meshlets.size() * (sizeof(Scene::Meshlet) / sizeof(uint32_t)));
			meshletVertices_.insert(meshletVertices_.end(),
									primitive.GetMeshletVertices().begin(),
									primitive.GetMeshletVertices().end());
			meshletTriangles_.insert(meshletTriangles_.end(),
									 primitive.GetMeshletTriangles().begin(),
									 primitive.GetMeshletTriangles().end());

			primitiveDescs.push_back(desc);
		}
	}

	if (skippedPrimitives > 0)
	{
		logw("GPUScene: skipped {} primitive(s) missing indices or a required attribute", skippedPrimitives);
	}

	BuildAnimation(scene, FillInstances(scene));
	PrepareAnimation();
	ComputeBounds(scene);
	BuildClusterLods();

	SceneCacheWriter writer;
	cacheWriter_ = !cachePath.empty() && writer.Open(cachePath) ? &writer : nullptr;

	// The material textures go to the GPU, and into the cache, as BC7.
	textureCompressor_ = renderContext_->CreateTextureCompressor();
	if (textureCompressor_ != nullptr && !textureCompressor_->Initialise())
	{
		logw("GPUScene: the BC7 encoder failed to initialise, so the textures stay uncompressed");
		textureCompressor_.reset();
	}
	compressMs_ = 0.0;
	compressedTextures_ = 0;
	uncompressedTextures_ = 0;

	UploadBatchHandle batch = renderContext_->BeginUpload();
	pendingUploadBytes_ = 0;
	mipBuildMs_ = 0.0;
	uploadedTextures_.clear();

	UploadStreams(batch);
	std::vector<GpuMaterial> materials;
	BuildMaterials(scene, batch, materials);
	UploadMaterials(materials, batch);
	std::vector<uint32_t> emitters = CollectEmitters(scene, materials);
	PartitionDynamicLights(emitters);
	AppendPunctualLightEmitters();
	UploadEmitters(emitters, batch);
	BakeOpacityMicromaps(scene, materials);
	UploadOpacityMicromapIndices(batch);

	renderContext_->EndUpload(batch);
	uploadedTextures_.clear();
	textureCompressor_.reset();

	logi("GPUScene: {} mesh(es), {} primitive(s), {} instance(s), {} vertices, {} triangles, {} texture(s)",
		 meshDescs.size(),
		 primitiveDescs.size(),
		 instances.size(),
		 vertices_.size(),
		 indices_.size() / 3,
		 textures_.size());
	logi("GPUScene: built the texture mip chains in {:.0f} ms", mipBuildMs_);
	logi("GPUScene: compressed {} texture(s) to BC7 in {:.0f} ms, {} left as RGBA8",
		 compressedTextures_,
		 compressMs_,
		 uncompressedTextures_);

	// The textures went up whole; once they are in the cache they stream from there like a loaded scene's.
	if (cacheWriter_ != nullptr)
	{
		cacheWriter_ = nullptr;
		if (WriteSceneCache(writer, materials, emitters) && writer.GetTextures().size() == textures_.size())
		{
			for (size_t i = 0; i < textures_.size(); ++i)
			{
				textureStreamer_->AdoptTexture(textures_[i], writer.GetPath(), writer.GetTextures()[i].offset);
			}
		}
	}
	textureStreamer_->SetMaterialTextures(MaterialTextures(materials));

	ReleaseStaging();
}

void RenderGPUScene::BuildClusterLods()
{
	// The large primitives that never deform. Whether an instance of one uses its LODs is decided per build of the
	// instance structures (BuildInstanceStructures), as it depends on the settings and its material.
	static_assert(offsetof(GpuVertex, position) == 0 && offsetof(GpuVertex, normal) == 3 * sizeof(float) &&
				  offsetof(GpuVertex, texCoord) == 6 * sizeof(float));
	std::vector<ClusterLod::PrimitiveSource> sources;
	for (uint32_t p = 0; p < static_cast<uint32_t>(primitiveDescs.size()); ++p)
	{
		const PrimitiveGPUDesc &desc = primitiveDescs[p];
		if (desc.indexCount / 3 < ClusterLod::kMinTriangles || (p < primitiveSkinned_.size() && primitiveSkinned_[p]))
		{
			continue;
		}
		ClusterLod::PrimitiveSource source;
		source.primitive = p;
		source.positions = &vertices_[desc.vertexOffset].position.x;
		source.stride = sizeof(GpuVertex);
		source.vertexCount = desc.vertexCount;
		source.indices = std::span<const uint32_t>(indices_.data() + desc.indexOffset, desc.indexCount);
		sources.push_back(source);
	}
	// The sources point into indices_, which the build appends to.
	std::vector<uint32_t> clusterIndices;
	ClusterLod::Build(sources, clusterLod_, clusterIndices);
	const uint32_t base = static_cast<uint32_t>(indices_.size());
	for (ClusterLod::ClusterInfo &info: clusterLod_.clusterInfos)
	{
		info.indexOffset += base;
	}
	indices_.insert(indices_.end(), clusterIndices.begin(), clusterIndices.end());
}

void RenderGPUScene::ReleaseStaging()
{
	// The caustic photons aim at primitives by their bounds, which need the vertices.
	primitiveBounds_.assign(primitiveDescs.size(), { float3{ 0.0f, 0.0f, 0.0f }, float3{ 0.0f, 0.0f, 0.0f } });
	for (size_t p = 0; p < primitiveDescs.size(); ++p)
	{
		const PrimitiveGPUDesc &desc = primitiveDescs[p];
		if (desc.vertexCount == 0 || static_cast<uint64_t>(desc.vertexOffset) + desc.vertexCount > vertices_.size())
		{
			continue;
		}
		float3 lo = vertices_[desc.vertexOffset].position;
		float3 hi = lo;
		for (uint32_t v = 1; v < desc.vertexCount; ++v)
		{
			const float3 &q = vertices_[desc.vertexOffset + v].position;
			lo = { std::min(lo.x, q.x), std::min(lo.y, q.y), std::min(lo.z, q.z) };
			hi = { std::max(hi.x, q.x), std::max(hi.y, q.y), std::max(hi.z, q.z) };
		}
		primitiveBounds_[p] = { lo, hi };
	}

	// The GPU has its own copies now.
	std::vector<GpuVertex>().swap(vertices_);
	for (std::vector<uint32_t> *stream: { &indices_, &meshletData_, &meshletVertices_, &meshletTriangles_ })
	{
		std::vector<uint32_t>().swap(*stream);
	}
	std::vector<int32_t>().swap(ommIndices_);
}

template<typename Archive>
void RenderGPUScene::SerialiseTables(Archive &archive,
									 std::vector<GpuMaterial> &materials,
									 std::vector<uint32_t> &emitters,
									 std::vector<GpuLight> &lights)
{
	archive.Table(meshDescs);
	archive.Table(primitiveDescs);
	archive.Table(instances);
	archive.Table(vertices_);
	archive.Table(indices_);
	archive.Table(meshletData_);
	archive.Table(meshletVertices_);
	archive.Table(meshletTriangles_);
	archive.Table(materials);
	archive.Table(emitters);
	archive.Table(lights);
	archive.Table(emissiveFluxScales_);
	archive.Table(ommData_);
	archive.Table(ommMicromaps_);
	archive.Table(ommIndices_);
	archive.Table(ommIndexOffsets_);
	archive.Table(animatedNodes_);
	archive.Table(animationChannels_);
	archive.Table(animationTimes_);
	archive.Table(animationValues_);
	archive.Table(skins_);
	archive.Table(skinJoints_);
	archive.Table(skinnedPrimitives_);
	archive.Table(skinInfluences_);
	archive.Table(morphSets_);
	archive.Table(morphWeights_);
	archive.Table(morphTargets_);
	archive.Table(morphDeltas_);
	archive.Table(sceneCameras_);
	archive.Table(punctualLights_);
	archive.Table(clusterLod_.geometries);
	archive.Table(clusterLod_.primitives);
	archive.Table(clusterLod_.groups);
	archive.Table(clusterLod_.groupInfos);
	archive.Table(clusterLod_.parents);
	archive.Table(clusterLod_.clusters);
	archive.Table(clusterLod_.clusterInfos);
	archive.Table(clusterLod_.nodes);
	archive.Value(boundsMin_);
	archive.Value(boundsMax_);
}

bool RenderGPUScene::WriteSceneCache(SceneCacheWriter &writer,
									 const std::vector<GpuMaterial> &materials,
									 std::vector<uint32_t> &emitters)
{
	// The file refers to textures by their order in it, which is the order of textures_.
	std::unordered_map<uint32_t, uint32_t> slotOfDescriptor;
	for (uint32_t i = 0; i < textures_.size(); ++i)
	{
		slotOfDescriptor[renderContext_->GetResourceViewInfo(textures_[i]).descriptorIndex] = i;
	}
	std::vector<GpuMaterial> cachedMaterials = materials;
	std::vector<GpuLight> cachedLights = emissiveLights_;
	RemapTextures(cachedMaterials, cachedLights, [&](uint32_t descriptor) { return slotOfDescriptor.at(descriptor); });

	SerialiseTables(writer, cachedMaterials, emitters, cachedLights);
	if (!writer.Finish())
	{
		return false;
	}
	logi("GPUScene: wrote the scene cache '{}'", writer.GetPath().string());
	return true;
}

bool RenderGPUScene::ValidateTables(const std::vector<GpuMaterial> &materials, uint32_t textureCount) const
{
	auto validTexture = [&](uint32_t texture) { return texture == INVALIDDESCRIPTORHANDLE || texture < textureCount; };
	for (const GpuMaterial &material: materials)
	{
		for (const uint32_t *texture: TextureSlots(material))
		{
			if (!validTexture(*texture))
			{
				return false;
			}
		}
	}
	for (const GpuLight &light: emissiveLights_)
	{
		if (!validTexture(std::bit_cast<uint32_t>(light.radiance.w)))
		{
			return false;
		}
	}
	for (const MeshGPUDesc &mesh: meshDescs)
	{
		if (static_cast<uint64_t>(mesh.primitiveOffset) + mesh.primitiveCount > primitiveDescs.size())
		{
			return false;
		}
	}
	for (const PrimitiveGPUDesc &primitive: primitiveDescs)
	{
		if (primitive.materialIndex >= materials.size() ||
			static_cast<uint64_t>(primitive.vertexOffset) + primitive.vertexCount > vertices_.size() ||
			static_cast<uint64_t>(primitive.indexOffset) + primitive.indexCount > indices_.size())
		{
			return false;
		}
	}
	for (const InstanceGPU &instance: instances)
	{
		if (instance.meshIndex >= meshDescs.size())
		{
			return false;
		}
	}
	if (ommIndexOffsets_.size() != primitiveDescs.size())
	{
		return false;
	}
	for (size_t i = 0; i < primitiveDescs.size(); ++i)
	{
		if (ommIndexOffsets_[i] != kNoOpacityMicromaps &&
			static_cast<uint64_t>(ommIndexOffsets_[i]) + primitiveDescs[i].indexCount / 3 > ommIndices_.size())
		{
			return false;
		}
	}
	for (const OpacityMicromap &micromap: ommMicromaps_)
	{
		if (micromap.subdivisionLevel > kOpacityMicromapMaxLevel || micromap.states != kOpacityMicromapStates ||
			micromap.byteOffset + meshopt_opacityMapEntrySize(micromap.subdivisionLevel, micromap.states) >
					ommData_.size())
		{
			return false;
		}
	}
	for (int32_t index: ommIndices_)
	{
		if (index < OpacityMicromapFullyUnknownOpaque || index >= static_cast<int64_t>(ommMicromaps_.size()))
		{
			return false;
		}
	}
	for (size_t i = 0; i < animatedNodes_.size(); ++i)
	{
		const Animation::Node &node = animatedNodes_[i];
		if ((node.parent != Animation::kNone && node.parent >= i) ||
			(node.instance != Animation::kNone && node.instance >= instances.size()))
		{
			return false;
		}
	}
	for (const SceneCamera &camera: sceneCameras_)
	{
		if (camera.animatedNode != UINT32_MAX && camera.animatedNode >= animatedNodes_.size())
		{
			return false;
		}
	}
	for (const PunctualLight &light: punctualLights_)
	{
		if (light.animatedNode != UINT32_MAX && light.animatedNode >= animatedNodes_.size())
		{
			return false;
		}
	}
	std::vector<uint32_t> morphSetOfNode(animatedNodes_.size(), UINT32_MAX);
	for (size_t m = 0; m < morphSets_.size(); ++m)
	{
		const Animation::MorphSet &set = morphSets_[m];
		if (set.node >= animatedNodes_.size() || set.weightCount == 0 ||
			static_cast<uint64_t>(set.firstWeight) + set.weightCount > morphWeights_.size())
		{
			return false;
		}
		morphSetOfNode[set.node] = static_cast<uint32_t>(m);
	}
	for (const Animation::MorphTarget &target: morphTargets_)
	{
		if (static_cast<uint64_t>(target.firstDelta) + target.deltaCount > morphDeltas_.size())
		{
			return false;
		}
	}
	for (const Animation::Channel &channel: animationChannels_)
	{
		if (channel.node >= animatedNodes_.size() || channel.path > Scene::AnimationPath::Weights ||
			channel.interpolation > Scene::AnimationInterpolation::CubicSpline || channel.keyCount == 0 ||
			static_cast<uint64_t>(channel.firstTime) + channel.keyCount > animationTimes_.size() ||
			static_cast<uint64_t>(channel.firstValue) + static_cast<uint64_t>(channel.keyCount) *
																Scene::AnimationValuesPerKey(channel.interpolation) *
																channel.components >
					animationValues_.size())
		{
			return false;
		}
		const bool weights = channel.path == Scene::AnimationPath::Weights;
		if (weights ? morphSetOfNode[channel.node] == UINT32_MAX ||
							  morphSets_[morphSetOfNode[channel.node]].weightCount != channel.components
					: channel.components != Scene::AnimationPathComponents(channel.path))
		{
			return false;
		}
	}
	for (const Animation::Skin &skin: skins_)
	{
		if (skin.anchor >= animatedNodes_.size() || skin.jointCount == 0 ||
			static_cast<uint64_t>(skin.firstJoint) + skin.jointCount > skinJoints_.size())
		{
			return false;
		}
	}
	for (const Animation::Joint &joint: skinJoints_)
	{
		if (joint.node >= animatedNodes_.size())
		{
			return false;
		}
	}
	for (const Animation::SkinnedPrimitive &primitive: skinnedPrimitives_)
	{
		const bool skinned = primitive.skin != Animation::kNone;
		const bool morphed = primitive.morphSet != Animation::kNone;
		if ((skinned && primitive.skin >= skins_.size()) || (!skinned && !morphed) || primitive.instance >= instances.size() ||
			primitive.primitive >= primitiveDescs.size() ||
			primitive.vertexCount != primitiveDescs[primitive.primitive].vertexCount ||
			static_cast<uint64_t>(primitive.firstVertex) + primitive.vertexCount > skinInfluences_.size())
		{
			return false;
		}
		if (morphed)
		{
			if (primitive.morphSet >= morphSets_.size() ||
				static_cast<uint64_t>(primitive.firstTarget) + morphSets_[primitive.morphSet].weightCount >
						morphTargets_.size())
			{
				return false;
			}
			for (uint32_t t = 0; t < morphSets_[primitive.morphSet].weightCount; ++t)
			{
				const Animation::MorphTarget &target = morphTargets_[primitive.firstTarget + t];
				for (uint32_t d = target.firstDelta; d < target.firstDelta + target.deltaCount; ++d)
				{
					if (morphDeltas_[d].vertex >= primitive.vertexCount)
					{
						return false;
					}
				}
			}
		}
		if (!skinned)
		{
			continue;
		}
		const uint32_t jointCount = skins_[primitive.skin].jointCount;
		for (uint32_t v = primitive.firstVertex; v < primitive.firstVertex + primitive.vertexCount; ++v)
		{
			for (uint32_t i = 0; i < Animation::kMaxInfluences; ++i)
			{
				if (skinInfluences_[v].weights[i] != 0.0f && skinInfluences_[v].joints[i] >= jointCount)
				{
					return false;
				}
			}
		}
	}
	return !materials.empty() && emissiveLights_.size() == emissiveFluxScales_.size();
}

bool RenderGPUScene::LoadGPUScene(const std::filesystem::path &cachePath)
{
	SceneCacheReader reader;
	if (!reader.Open(cachePath))
	{
		return false;
	}

	std::vector<GpuMaterial> materials;
	std::vector<uint32_t> emitters;
	SerialiseTables(reader, materials, emitters, emissiveLights_);
	const std::vector<SceneCacheTexture> &cachedTextures = reader.GetTextures();
	if (!reader.EndTables() || !ValidateTables(materials, static_cast<uint32_t>(cachedTextures.size())) ||
		!ClusterLod::Validate(clusterLod_, indices_.size(), primitiveDescs.size()))
	{
		logw("GPUScene: '{}' is damaged", cachePath.string());
		meshDescs.clear();
		primitiveDescs.clear();
		instances.clear();
		emissiveLights_.clear();
		emissiveFluxScales_.clear();
		ommData_.clear();
		ommMicromaps_.clear();
		ommIndexOffsets_.clear();
		animatedNodes_.clear();
		animationChannels_.clear();
		animationTimes_.clear();
		animationValues_.clear();
		skins_.clear();
		skinJoints_.clear();
		skinnedPrimitives_.clear();
		skinInfluences_.clear();
		morphSets_.clear();
		morphWeights_.clear();
		morphTargets_.clear();
		morphDeltas_.clear();
		sceneCameras_.clear();
		punctualLights_.clear();
		clusterLod_.Clear();
		ReleaseStaging();
		return false;
	}

	UploadBatchHandle batch = renderContext_->BeginUpload();
	pendingUploadBytes_ = 0;

	UploadStreams(batch);

	// Only each texture's tail is loaded now; the rest streams in as the feedback asks for it.
	std::vector<uint32_t> descriptorOfSlot;
	descriptorOfSlot.reserve(cachedTextures.size());
	for (const SceneCacheTexture &cached: cachedTextures)
	{
		const ResourceHandle texture = textureStreamer_->AddTexture(cachePath, cached.offset);
		if (texture == InvalidResourceHandle)
		{
			// The textures before this one are already on the GPU, so there is no falling back.
			throw std::runtime_error("failed to read a texture from '" + cachePath.string() +
									 "', delete it to rebuild it from the glTF");
		}
		textures_.push_back(texture);
		descriptorOfSlot.push_back(renderContext_->GetResourceViewInfo(texture).descriptorIndex);
	}

	RemapTextures(materials, emissiveLights_, [&](uint32_t slot) { return descriptorOfSlot[slot]; });
	textureStreamer_->SetMaterialTextures(MaterialTextures(materials));
	UploadMaterials(materials, batch);
	PrepareAnimation();
	PartitionDynamicLights(emitters);
	AppendPunctualLightEmitters();
	UploadEmitters(emitters, batch);
	UploadOpacityMicromapIndices(batch);
	lightTreeBuilt_ = false;

	renderContext_->EndUpload(batch);

	logi("GPUScene: loaded '{}': {} mesh(es), {} primitive(s), {} instance(s), {} vertices, {} triangles, "
		 "{} texture(s), {} emissive triangle light(s), {} punctual light(s)",
		 cachePath.string(),
		 meshDescs.size(),
		 primitiveDescs.size(),
		 instances.size(),
		 vertices_.size(),
		 indices_.size() / 3,
		 textures_.size(),
		 emissiveLights_.size(),
		 punctualLights_.size());

	ReleaseStaging();
	return true;
}

std::vector<uint32_t> RenderGPUScene::FillInstances(const Scene::GLTFScene &scene)
{
	instances.clear();
	std::vector<uint32_t> instanceOfNode(scene.GetInstanceCount(), UINT32_MAX);
	for (size_t i = 0; i < scene.GetInstanceCount(); ++i)
	{
		const Scene::Instance &node = scene.GetInstance(i);
		const int32_t meshIndex = node.GetMeshIndex();
		if (meshIndex < 0 || static_cast<size_t>(meshIndex) >= meshDescs.size())
		{
			continue; // transform-only node (camera, light, empty parent...)
		}

		InstanceGPU instance = {};
		std::memcpy(instance.worldMatrix, node.GetWorldMatrix(), sizeof(instance.worldMatrix));
		instance.meshIndex = static_cast<uint32_t>(meshIndex);
		instanceOfNode[i] = static_cast<uint32_t>(instances.size());
		instances.push_back(instance);
	}
	return instanceOfNode;
}

void RenderGPUScene::BuildAnimation(const Scene::GLTFScene &scene, const std::vector<uint32_t> &instanceOfNode)
{
	animatedNodes_.clear();
	animationChannels_.clear();
	animationTimes_.clear();
	animationValues_.clear();
	skins_.clear();
	skinJoints_.clear();
	skinnedPrimitives_.clear();
	skinInfluences_.clear();
	morphSets_.clear();
	morphWeights_.clear();
	morphTargets_.clear();
	morphDeltas_.clear();

	// The nodes the channels animate. Those given as a matrix have no parts for a channel to replace, though their
	// morph weights can still be animated.
	const size_t nodeCount = scene.GetInstanceCount();
	std::vector<uint8_t> targeted(nodeCount, 0);
	std::vector<uint8_t> weightsTargeted(nodeCount, 0);
	for (size_t a = 0; a < scene.GetAnimationCount(); ++a)
	{
		const Scene::Animation &animation = scene.GetAnimation(a);
		for (const Scene::AnimationChannel &channel: animation.GetChannels())
		{
			const Scene::Instance &node = scene.GetInstance(channel.node);
			if (channel.path == Scene::AnimationPath::Weights)
			{
				weightsTargeted[channel.node] = 1;
				continue;
			}
			if (node.HasMatrix())
			{
				logw("GPUScene: animation '{}' targets node '{}', whose transform is a matrix, so it is left out",
					 animation.GetName(),
					 node.GetName());
				continue;
			}
			targeted[channel.node] = 1;
		}
	}

	// The skinned instances: a node with a mesh and a skin, whose primitives all carry joint influences. The skin
	// deforms the mesh's vertices in place, so a mesh more than one node draws is left in its bind pose. The animation
	// system poses such a node with the skin's joints and anchor.
	std::vector<uint8_t> posed = targeted;
	std::vector<uint32_t> meshUsers(scene.GetMeshCount(), 0);
	for (size_t n = 0; n < nodeCount; ++n)
	{
		if (instanceOfNode[n] != UINT32_MAX)
		{
			++meshUsers[scene.GetInstance(n).GetMeshIndex()];
		}
	}
	auto anchorOf = [](const Scene::Skin &skin) { return skin.skeleton >= 0 ? skin.skeleton : skin.joints[0]; };
	std::vector<int32_t> skinOfNode(nodeCount, -1);
	for (size_t n = 0; n < nodeCount; ++n)
	{
		const Scene::Instance &source = scene.GetInstance(n);
		const int32_t skinIndex = source.GetSkinIndex();
		if (skinIndex < 0 || instanceOfNode[n] == UINT32_MAX)
		{
			continue;
		}
		if (static_cast<size_t>(skinIndex) >= scene.GetSkinCount())
		{
			logw("GPUScene: node '{}' has no skin {}, so it stays in its bind pose", source.GetName(), skinIndex);
			continue;
		}
		const Scene::Skin &skin = scene.GetSkin(skinIndex);
		const Scene::Mesh &mesh = scene.GetMesh(source.GetMeshIndex());
		const char *refusal = nullptr;
		if (skin.joints.empty() || skin.joints.size() > UINT16_MAX + 1 ||
			std::any_of(skin.joints.begin(), skin.joints.end(), [](int32_t joint) { return joint < 0; }))
		{
			refusal = "its skin has no joints or an invalid one";
		}
		else if (meshUsers[source.GetMeshIndex()] > 1)
		{
			refusal = "other nodes draw its mesh too";
		}
		else if (std::any_of(mesh.GetPrimitives().begin(),
							 mesh.GetPrimitives().end(),
							 [](const Scene::Primitive &primitive)
							 { return IsUsablePrimitive(primitive) && !primitive.HasSkinWeights(); }))
		{
			refusal = "a primitive of its mesh has no joint influences";
		}
		if (refusal != nullptr)
		{
			logw("GPUScene: skin '{}' on node '{}' left out, as {}, so the mesh stays in its bind pose",
				 skin.name,
				 source.GetName(),
				 refusal);
			continue;
		}
		skinOfNode[n] = skinIndex;
		posed[n] = 1;
		posed[anchorOf(skin)] = 1;
		for (int32_t joint: skin.joints)
		{
			posed[joint] = 1;
		}
	}

	// The morphed instances: a node whose mesh has morph targets, the same number on each of its primitives, and whose
	// weights an animation moves or rest away from zero (else the mesh is as staged). Like a skin, the targets move
	// the mesh's vertices in place, so a mesh more than one node draws keeps its base shape.
	std::vector<uint32_t> morphTargetsOfNode(nodeCount, 0);
	std::vector<std::vector<float>> morphRestWeights(nodeCount);
	for (size_t n = 0; n < nodeCount; ++n)
	{
		if (instanceOfNode[n] == UINT32_MAX)
		{
			continue;
		}
		const Scene::Instance &source = scene.GetInstance(n);
		const Scene::Mesh &mesh = scene.GetMesh(source.GetMeshIndex());
		uint32_t targetCount = 0;
		bool consistent = true;
		for (const Scene::Primitive &primitive: mesh.GetPrimitives())
		{
			if (!IsUsablePrimitive(primitive))
			{
				continue;
			}
			if (targetCount == 0)
			{
				targetCount = primitive.GetMorphTargetCount();
			}
			consistent &= primitive.GetMorphTargetCount() == targetCount;
		}
		if (targetCount == 0 && consistent)
		{
			if (weightsTargeted[n])
			{
				logw("GPUScene: an animation moves the morph weights of node '{}', whose mesh has no morph targets",
					 source.GetName());
			}
			continue;
		}

		// The node's weights, else the mesh's, else zero.
		std::vector<float> weights(targetCount, 0.0f);
		const std::vector<float> &nodeWeights = source.GetMorphWeights();
		const std::vector<float> &meshWeights = mesh.GetWeights();
		const std::vector<float> &given = !nodeWeights.empty() ? nodeWeights : meshWeights;
		if (given.size() == targetCount)
		{
			weights = given;
		}
		else if (!given.empty())
		{
			logw("GPUScene: node '{}' gives {} morph weight(s) for {} target(s), so they rest at zero",
				 source.GetName(),
				 given.size(),
				 targetCount);
		}
		const bool moves = weightsTargeted[n] ||
						   std::any_of(weights.begin(), weights.end(), [](float w) { return w != 0.0f; });
		if (!moves)
		{
			continue;
		}

		const char *refusal = !consistent ? "its primitives have different numbers of morph targets"
							  : meshUsers[source.GetMeshIndex()] > 1 ? "other nodes draw its mesh too"
																	 : nullptr;
		if (refusal != nullptr)
		{
			logw("GPUScene: morph targets of node '{}' left out, as {}, so the mesh keeps its base shape",
				 source.GetName(),
				 refusal);
			continue;
		}
		morphTargetsOfNode[n] = targetCount;
		morphRestWeights[n] = std::move(weights);
		posed[n] = 1;
	}

	// Depth first from the roots, so the table lists every posed node after its parent. A node is posed when it moves,
	// with its own channels or a parent's, or when a skin needs it (above). Only moving nodes take their children
	// along: a still skeleton root does not make the scene under it dynamic.
	std::vector<std::vector<uint32_t>> children(nodeCount);
	std::vector<uint32_t> stack;
	for (uint32_t n = 0; n < static_cast<uint32_t>(nodeCount); ++n)
	{
		const int32_t parent = scene.GetParentIndex(n);
		if (parent >= 0)
		{
			children[parent].push_back(n);
		}
		else
		{
			stack.push_back(n);
		}
	}
	std::vector<uint32_t> animatedOfNode(nodeCount, UINT32_MAX);
	std::vector<uint8_t> moves(nodeCount, 0);
	while (!stack.empty())
	{
		const uint32_t n = stack.back();
		stack.pop_back();
		const int32_t parent = scene.GetParentIndex(n);
		moves[n] = targeted[n] || (parent >= 0 && moves[parent]);
		// A parent left out of the table never moves, so its world at rest (the node's parentMatrix) holds.
		const uint32_t animatedParent = parent >= 0 ? animatedOfNode[parent] : Animation::kNone;
		if (moves[n] || posed[n])
		{
			const Scene::Instance &source = scene.GetInstance(n);
			Animation::Node &node = animatedNodes_.emplace_back();
			node.parent = animatedParent;
			node.instance = instanceOfNode[n];
			std::copy(source.GetTranslation(), source.GetTranslation() + 3, node.translation);
			std::copy(source.GetRotation(), source.GetRotation() + 4, node.rotation);
			std::copy(source.GetScale(), source.GetScale() + 3, node.scale);
			std::copy(source.GetLocalMatrix(), source.GetLocalMatrix() + 12, node.localMatrix);
			std::copy(source.GetParentMatrix(), source.GetParentMatrix() + 12, node.parentMatrix);
			animatedOfNode[n] = static_cast<uint32_t>(animatedNodes_.size() - 1);
		}
		stack.insert(stack.end(), children[n].begin(), children[n].end());
	}

	// The skins the skinned instances use, each once, the morph sets of the morphed ones, and their primitives'
	// influences and morph targets, in instance order.
	std::vector<uint32_t> entryOfSkin(scene.GetSkinCount(), UINT32_MAX);
	uint32_t droppedInfluences = 0;
	static const Scene::Skin noSkin = {};
	for (size_t n = 0; n < nodeCount; ++n)
	{
		const bool skinned = skinOfNode[n] >= 0;
		const uint32_t targetCount = morphTargetsOfNode[n];
		if (!skinned && targetCount == 0)
		{
			continue;
		}
		uint32_t morphSet = Animation::kNone;
		if (targetCount > 0)
		{
			morphSet = static_cast<uint32_t>(morphSets_.size());
			Animation::MorphSet &set = morphSets_.emplace_back();
			set.node = animatedOfNode[n];
			set.firstWeight = static_cast<uint32_t>(morphWeights_.size());
			set.weightCount = targetCount;
			morphWeights_.insert(morphWeights_.end(), morphRestWeights[n].begin(), morphRestWeights[n].end());
		}
		const Scene::Skin &skin = skinned ? scene.GetSkin(skinOfNode[n]) : noSkin;
		uint32_t unusedEntry = Animation::kNone;
		uint32_t &skinEntry = skinned ? entryOfSkin[skinOfNode[n]] : unusedEntry;
		if (skinned && skinEntry == UINT32_MAX)
		{
			skinEntry = static_cast<uint32_t>(skins_.size());
			Animation::Skin &entry = skins_.emplace_back();
			entry.firstJoint = static_cast<uint32_t>(skinJoints_.size());
			entry.jointCount = static_cast<uint32_t>(skin.joints.size());
			entry.anchor = animatedOfNode[anchorOf(skin)];
			for (size_t j = 0; j < skin.joints.size(); ++j)
			{
				Animation::Joint &joint = skinJoints_.emplace_back();
				joint.node = animatedOfNode[skin.joints[j]];
				std::copy_n(&skin.inverseBindMatrices[j * 12], 12, joint.inverseBind);
			}
		}

		const Scene::Instance &source = scene.GetInstance(n);
		const Scene::Mesh &mesh = scene.GetMesh(source.GetMeshIndex());
		const MeshGPUDesc &meshDesc = meshDescs[source.GetMeshIndex()];
		const uint32_t jointCount = static_cast<uint32_t>(skin.joints.size());
		uint32_t vertices = 0;
		size_t deltas = 0;
		for (uint32_t k = 0; k < meshDesc.primitiveCount; ++k)
		{
			const Scene::Primitive &primitive = mesh.GetPrimitives()[k];
			if (!IsUsablePrimitive(primitive))
			{
				continue;
			}
			Animation::SkinnedPrimitive &entry = skinnedPrimitives_.emplace_back();
			entry.skin = skinEntry;
			entry.instance = instanceOfNode[n];
			entry.primitive = meshDesc.primitiveOffset + k;
			entry.firstVertex = static_cast<uint32_t>(skinInfluences_.size());
			entry.vertexCount = primitiveDescs[entry.primitive].vertexCount;
			entry.morphSet = morphSet;
			entry.firstTarget = static_cast<uint32_t>(morphTargets_.size());
			vertices += entry.vertexCount;

			// Each target's deltas, only where it moves the vertex.
			for (uint32_t t = 0; t < targetCount; ++t)
			{
				Animation::MorphTarget &target = morphTargets_.emplace_back();
				target.firstDelta = static_cast<uint32_t>(morphDeltas_.size());
				const float *positions = primitive.GetMorphPositions().data() + static_cast<size_t>(t) * entry.vertexCount * 3;
				const float *normals = primitive.GetMorphNormals().data() + static_cast<size_t>(t) * entry.vertexCount * 3;
				for (uint32_t v = 0; v < entry.vertexCount; ++v)
				{
					const float *p = positions + static_cast<size_t>(v) * 3;
					const float *nm = normals + static_cast<size_t>(v) * 3;
					if (p[0] == 0.0f && p[1] == 0.0f && p[2] == 0.0f && nm[0] == 0.0f && nm[1] == 0.0f && nm[2] == 0.0f)
					{
						continue;
					}
					Animation::MorphDelta &delta = morphDeltas_.emplace_back();
					delta.vertex = v;
					std::copy_n(p, 3, delta.position);
					std::copy_n(nm, 3, delta.normal);
				}
				target.deltaCount = static_cast<uint32_t>(morphDeltas_.size()) - target.firstDelta;
				deltas += target.deltaCount;
			}

			if (!skinned)
			{
				// Only morphed: the influences keep the vertex tables in step, and are never read.
				skinInfluences_.resize(skinInfluences_.size() + entry.vertexCount, Animation::VertexInfluence{});
				continue;
			}

			const std::vector<uint16_t> &joints = primitive.GetJoints();
			const std::vector<float> &weights = primitive.GetWeights();
			for (uint32_t v = 0; v < entry.vertexCount; ++v)
			{
				Animation::VertexInfluence &influence = skinInfluences_.emplace_back();
				float sum = 0.0f;
				for (uint32_t i = 0; i < Animation::kMaxInfluences; ++i)
				{
					const size_t k4 = static_cast<size_t>(v) * Scene::kMaxVertexInfluences + i;
					const bool valid = i < Scene::kMaxVertexInfluences && joints[k4] < jointCount;
					droppedInfluences += !valid && i < Scene::kMaxVertexInfluences && weights[k4] > 0.0f;
					influence.joints[i] = valid ? joints[k4] : 0;
					influence.weights[i] = valid ? weights[k4] : 0.0f;
					sum += influence.weights[i];
				}
				for (uint32_t i = 0; i < Animation::kMaxInfluences; ++i)
				{
					influence.weights[i] = sum > 0.0f ? influence.weights[i] / sum : (i == 0 ? 1.0f : 0.0f);
				}
			}
		}
		if (skinned)
		{
			logi("GPUScene: skin '{}' deforms node '{}': {} joint(s), {} vertices",
				 skin.name,
				 source.GetName(),
				 jointCount,
				 vertices);
		}
		if (targetCount > 0)
		{
			logi("GPUScene: {} morph target(s) deform node '{}'{}: {} vertices, {} delta(s)",
				 targetCount,
				 source.GetName(),
				 weightsTargeted[n] ? ", animated" : "",
				 vertices,
				 deltas);
		}
	}
	if (droppedInfluences > 0)
	{
		logw("GPUScene: {} joint influence(s) name a joint their skin does not have, and were dropped", droppedInfluences);
	}

	// Every perspective camera: the first that moves is the one the view can follow, the still ones are views.
	sceneCameras_.clear();
	for (uint32_t n = 0; n < static_cast<uint32_t>(nodeCount); ++n)
	{
		const Scene::Instance &source = scene.GetInstance(n);
		const int32_t cameraIndex = source.GetCameraIndex();
		if (cameraIndex < 0 || static_cast<size_t>(cameraIndex) >= scene.GetCameraCount() ||
			!scene.GetCamera(cameraIndex).perspective)
		{
			continue;
		}
		const Scene::Camera &camera = scene.GetCamera(cameraIndex);
		SceneCamera &entry = sceneCameras_.emplace_back();
		std::copy(source.GetWorldMatrix(), source.GetWorldMatrix() + 12, entry.worldMatrix);
		entry.yFov = camera.yFov;
		entry.animatedNode = animatedOfNode[n];
		logi("GPUScene: camera '{}' on node '{}', vertical FOV {:.1f} degrees, {}",
			 camera.name,
			 source.GetName(),
			 camera.yFov * 180.0f / Pi,
			 entry.animatedNode != UINT32_MAX ? "animated" : "still");
	}

	// The KHR_lights_punctual point and spot lights at their nodes' origins. A spot light shines down its node's -Z;
	// otherwise the nodes' rotation and scale do not change them.
	punctualLights_.clear();
	uint32_t otherLights = 0;
	uint32_t spotLights = 0;
	uint32_t animatedLights = 0;
	for (uint32_t n = 0; n < static_cast<uint32_t>(nodeCount); ++n)
	{
		const Scene::Instance &source = scene.GetInstance(n);
		const int32_t lightIndex = source.GetLightIndex();
		if (lightIndex < 0 || static_cast<size_t>(lightIndex) >= scene.GetLightCount())
		{
			continue;
		}
		const Scene::PunctualLight &light = scene.GetLight(lightIndex);
		const bool spot = light.type == Scene::PunctualLightType::Spot;
		if (light.type != Scene::PunctualLightType::Point && !spot)
		{
			++otherLights;
			continue;
		}
		// The extension allows an outer angle in (0, pi/2] and an inner one in [0, outer).
		const float outerConeAngle = std::min(light.outerConeAngle, 0.5f * Pi);
		if (spot && !(outerConeAngle > 0.0f))
		{
			continue;
		}
		const float3 intensity = float3(light.colour[0] * light.intensity,
										light.colour[1] * light.intensity,
										light.colour[2] * light.intensity);
		const float luminance = Luminance(intensity);
		if (!(luminance > 0.0f) || !std::isfinite(luminance))
		{
			continue;
		}
		PunctualLight &entry = punctualLights_.emplace_back();
		entry.intensity = intensity;
		entry.range = light.range > 0.0f && std::isfinite(light.range) ? light.range : 0.0f;
		const float *m = source.GetWorldMatrix();
		entry.position = float3(m[3], m[7], m[11]);
		entry.animatedNode = animatedOfNode[n];
		entry.spot = spot ? 1u : 0u;
		entry.direction = float3(0.0f, 0.0f, -1.0f);
		if (spot)
		{
			const float3 axis(-m[8], -m[9], -m[10]);
			if (Dot(axis, axis) > 0.0f)
			{
				entry.direction = axis;
				NormaliseFloat3(entry.direction);
			}
			entry.outerConeAngle = outerConeAngle;
			entry.innerConeAngle = std::clamp(light.innerConeAngle, 0.0f, outerConeAngle);
			++spotLights;
		}
		animatedLights += entry.animatedNode != UINT32_MAX ? 1 : 0;
	}
	if (!punctualLights_.empty())
	{
		logi("GPUScene: {} punctual light(s), {} of them spot lights, {} animated",
			 punctualLights_.size(),
			 spotLights,
			 animatedLights);
	}
	if (otherLights > 0)
	{
		logw("GPUScene: {} directional light(s) left out, only point and spot lights are rendered for now", otherLights);
	}

	for (size_t a = 0; a < scene.GetAnimationCount(); ++a)
	{
		const Scene::Animation &animation = scene.GetAnimation(a);
		uint32_t channels = 0;
		for (const Scene::AnimationChannel &channel: animation.GetChannels())
		{
			if (channel.path == Scene::AnimationPath::Weights)
			{
				const uint32_t targetCount = morphTargetsOfNode[channel.node];
				if (targetCount == 0)
				{
					continue;
				}
				if (channel.components != targetCount)
				{
					logw("GPUScene: animation '{}' gives {} weight(s) per key for node '{}', which has {} morph "
						 "target(s), so the channel is left out",
						 animation.GetName(),
						 channel.components,
						 scene.GetInstance(channel.node).GetName(),
						 targetCount);
					continue;
				}
			}
			else if (!targeted[channel.node])
			{
				continue;
			}
			Animation::Channel &entry = animationChannels_.emplace_back();
			entry.node = animatedOfNode[channel.node];
			entry.path = channel.path;
			entry.interpolation = channel.interpolation;
			entry.components = channel.components;
			entry.keyCount = static_cast<uint32_t>(channel.times.size());
			entry.firstTime = static_cast<uint32_t>(animationTimes_.size());
			entry.firstValue = static_cast<uint32_t>(animationValues_.size());
			animationTimes_.insert(animationTimes_.end(), channel.times.begin(), channel.times.end());
			animationValues_.insert(animationValues_.end(), channel.values.begin(), channel.values.end());
			++channels;
		}
		logi("GPUScene: animation '{}': {} channel(s), {:.2f} s",
			 animation.GetName(),
			 channels,
			 animation.GetDuration());
	}
}

void RenderGPUScene::PrepareAnimation()
{
	dynamicInstances_.clear();
	dynamicOfInstance_.assign(instances.size(), UINT32_MAX);
	dynamicRestMirrored_.clear();
	for (const Animation::Node &node: animatedNodes_)
	{
		if (node.instance == Animation::kNone)
		{
			continue;
		}
		dynamicOfInstance_[node.instance] = static_cast<uint32_t>(dynamicInstances_.size());
		dynamicInstances_.push_back(node.instance);
		const float *m = instances[node.instance].worldMatrix;
		dynamicRestMirrored_.push_back(Determinant3x3(m) < 0.0f);
	}

	// The skinned vertices as staged: their bind pose for the animation system, and their rows to move and upload.
	primitiveSkinned_.assign(primitiveDescs.size(), 0);
	skinBindVertices_.assign(skinInfluences_.size(), {});
	skinnedVertices_.assign(skinInfluences_.size(), {});
	for (const Animation::SkinnedPrimitive &primitive: skinnedPrimitives_)
	{
		primitiveSkinned_[primitive.primitive] = 1;
		const PrimitiveGPUDesc &desc = primitiveDescs[primitive.primitive];
		for (uint32_t v = 0; v < primitive.vertexCount; ++v)
		{
			const GpuVertex &row = vertices_[desc.vertexOffset + v];
			skinnedVertices_[primitive.firstVertex + v] = row;
			Animation::SkinVertex &bind = skinBindVertices_[primitive.firstVertex + v];
			bind.position[0] = row.position.x;
			bind.position[1] = row.position.y;
			bind.position[2] = row.position.z;
			bind.normal[0] = row.normal.x;
			bind.normal[1] = row.normal.y;
			bind.normal[2] = row.normal.z;
			bind.tangent[0] = row.tangent.x;
			bind.tangent[1] = row.tangent.y;
			bind.tangent[2] = row.tangent.z;
			bind.tangent[3] = row.tangent.w;
		}
	}
	skinPoseGeneration_ = 0;
	skinUploadGeneration_ = 0;
	DestroySkinUploads();

	if (!animatedNodes_.empty())
	{
		logi("GPUScene: {} animation channel(s), {} skin(s) and {} morphed mesh(es) pose {} node(s), {} of them "
			 "instances; {} skinned or morphed primitive(s) with {} vertices",
			 animationChannels_.size(),
			 skins_.size(),
			 morphSets_.size(),
			 animatedNodes_.size(),
			 dynamicInstances_.size(),
			 skinnedPrimitives_.size(),
			 skinnedVertices_.size());
	}
}

void RenderGPUScene::ComputeBounds(const Scene::GLTFScene &scene)
{
	float3 lo = { FLT_MAX, FLT_MAX, FLT_MAX };
	float3 hi = { -FLT_MAX, -FLT_MAX, -FLT_MAX };

	for (const InstanceGPU &instance: instances)
	{
		const Scene::Mesh &mesh = scene.GetMesh(instance.meshIndex);
		for (const Scene::Primitive &primitive: mesh.GetPrimitives())
		{
			if (!IsUsablePrimitive(primitive))
			{
				continue;
			}
			const std::vector<float> &p = primitive.GetPositions();
			for (size_t v = 0; v + 2 < p.size(); v += 3)
			{
				const float3 w = TransformPoint(instance.worldMatrix, p[v], p[v + 1], p[v + 2]);
				lo = { std::min(lo.x, w.x), std::min(lo.y, w.y), std::min(lo.z, w.z) };
				hi = { std::max(hi.x, w.x), std::max(hi.y, w.y), std::max(hi.z, w.z) };
			}
		}
	}

	if (lo.x > hi.x)
	{
		lo = hi = { 0.0f, 0.0f, 0.0f };
	}
	boundsMin_ = lo;
	boundsMax_ = hi;
}

ResourceHandle RenderGPUScene::UploadStream(
		const void *data, uint64_t sizeInBytes, uint32_t stride, const char *debugName, UploadBatchHandle batch)
{
	BufferDesc desc = {};
	desc.sizeInBytes = sizeInBytes;
	desc.structureByteStride = stride;
	desc.debugName = debugName;
	pendingUploadBytes_ += sizeInBytes;
	return renderContext_->CreateBuffer(desc, ResourceViewType::ShaderResource, data, batch);
}

void RenderGPUScene::UploadStreams(UploadBatchHandle batch)
{
	struct StreamSource
	{
		GPUStream stream;
		const void *data;
		uint64_t sizeInBytes;
		uint32_t stride;
		const char *name;
	};

	// The meshlet streams stay on the CPU: nothing on the GPU reads them.
	const StreamSource sources[] = {
		{ GPUStream::Index, indices_.data(), indices_.size() * sizeof(uint32_t), sizeof(uint32_t), "Scene_Indices" },
	};

	for (const StreamSource &source: sources)
	{
		if (source.sizeInBytes == 0)
		{
			continue; // stays InvalidResourceDescriptorIndex
		}
		const ResourceHandle buffer = UploadStream(source.data, source.sizeInBytes, source.stride, source.name, batch);
		streamBuffers_[(uint32_t) source.stream] = buffer;
		streamBufferIndices[(uint32_t) source.stream] = renderContext_->GetResourceViewInfo(buffer).descriptorIndex;
	}

	if (!vertices_.empty())
	{
		vertexBuffer_ = UploadStream(vertices_.data(),
									 vertices_.size() * sizeof(GpuVertex),
									 sizeof(GpuVertex),
									 "Scene_Vertices",
									 batch);
	}

	if (!primitiveDescs.empty())
	{
		primitiveBuffer_ = UploadStream(primitiveDescs.data(),
										primitiveDescs.size() * sizeof(PrimitiveGPUDesc),
										sizeof(PrimitiveGPUDesc),
										"Scene_PrimitiveDescs",
										batch);
		primitiveBufferIndex_ = renderContext_->GetResourceViewInfo(primitiveBuffer_).descriptorIndex;
	}

	if (!instances.empty())
	{
		// Upload heap so UpdateInstances can rewrite transforms in place.
		BufferDesc desc = {};
		desc.sizeInBytes = instances.size() * sizeof(InstanceGPU);
		desc.structureByteStride = sizeof(InstanceGPU);
		desc.debugName = "Scene_Instances";
		instanceBuffer_ = renderContext_->CreateUploadBuffer(desc, ResourceViewType::ShaderResource, instances.data());
	}
}

uint32_t RenderGPUScene::UploadTexture(const Scene::Texture &texture,
									   Format format,
									   const char *debugName,
									   UploadBatchHandle &batch)
{
	if (!texture.IsValid())
	{
		return INVALIDDESCRIPTORHANDLE;
	}

	const auto [uploaded, isNew] = uploadedTextures_.try_emplace({ texture.GetPixels(), format }, 0u);
	if (!isNew)
	{
		return uploaded->second;
	}

	TextureDesc desc = {};
	desc.width = static_cast<uint>(texture.GetWidth());
	desc.height = static_cast<uint>(texture.GetHeight());
	desc.format = format;
	desc.debugName = debugName;

	// The full chain, for the ray cone filtering in PathTracer/Geometry.slang.
	const auto mipStart = std::chrono::steady_clock::now();
	const std::vector<std::vector<uint8_t>> levels = BuildMipChain(texture, format == Format::R8G8B8A8_UNORM_SRGB);
	mipBuildMs_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mipStart).count();

	std::vector<TextureMipData> mips(levels.size() + 1);
	for (uint32_t m = 0; m < mips.size(); ++m)
	{
		mips[m].pixels = m == 0 ? texture.GetPixels() : levels[m - 1].data();
		mips[m].rowPitch = std::max(desc.width >> m, 1u) * 4;
		mips[m].rowCount = std::max(desc.height >> m, 1u);
	}
	desc.mipLevels = static_cast<uint>(mips.size());

	DirectX::ScratchImage compressed;
	if (CompressBC7(desc, mips, compressed))
	{
		desc.format = format == Format::R8G8B8A8_UNORM_SRGB ? Format::BC7_UNORM_SRGB : Format::BC7_UNORM;
		for (uint32_t m = 0; m < mips.size(); ++m)
		{
			const DirectX::Image *image = compressed.GetImage(m, 0, 0);
			mips[m].pixels = image->pixels;
			mips[m].rowPitch = static_cast<uint32_t>(image->rowPitch);
			mips[m].rowCount = static_cast<uint32_t>(image->slicePitch / image->rowPitch); // rows of blocks
		}
	}

	if (cacheWriter_ != nullptr)
	{
		cacheWriter_->AddTexture(desc.width, desc.height, desc.format, mips);
	}
	uploaded->second = UploadTextureMips(desc, mips, batch);
	return uploaded->second;
}

bool RenderGPUScene::CompressBC7(const TextureDesc &desc,
								 std::span<const TextureMipData> mips,
								 DirectX::ScratchImage &compressed)
{
	if (textureCompressor_ == nullptr)
	{
		return false;
	}
	// A block-compressed texture's top mip must be whole blocks.
	if (desc.width % 4 != 0 || desc.height % 4 != 0)
	{
		++uncompressedTextures_;
		return false;
	}

	const auto start = std::chrono::steady_clock::now();
	DirectX::ScratchImage source;
	if (FAILED(source.Initialize2D(DXGI_FORMAT_R8G8B8A8_UNORM, desc.width, desc.height, 1, mips.size())))
	{
		++uncompressedTextures_;
		return false;
	}
	for (uint32_t m = 0; m < mips.size(); ++m)
	{
		const DirectX::Image *image = source.GetImage(m, 0, 0);
		const uint8_t *src = static_cast<const uint8_t *>(mips[m].pixels);
		for (uint32_t row = 0; row < mips[m].rowCount; ++row)
		{
			std::memcpy(image->pixels + row * image->rowPitch, src + row * mips[m].rowPitch, mips[m].rowPitch);
		}
	}

	// The sRGB bytes are encoded as they are; the format only changes how they are sampled.
	const DXGI_FORMAT bcFormat =
			desc.format == Format::R8G8B8A8_UNORM_SRGB ? DXGI_FORMAT_BC7_UNORM_SRGB : DXGI_FORMAT_BC7_UNORM;
	const HRESULT hr = textureCompressor_->Compress(source, bcFormat, compressed);
	compressMs_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	if (FAILED(hr))
	{
		logw("GPUScene: BC7 compression of a {}x{} texture failed ({:#x}), so it stays uncompressed",
			 desc.width,
			 desc.height,
			 static_cast<uint32_t>(hr));
		++uncompressedTextures_;
		return false;
	}
	++compressedTextures_;
	return true;
}

uint32_t RenderGPUScene::UploadTextureMips(const TextureDesc &desc,
										   std::span<const TextureMipData> mips,
										   UploadBatchHandle &batch)
{
	uint64_t sizeInBytes = 0;
	for (const TextureMipData &mip: mips)
	{
		sizeInBytes += static_cast<uint64_t>(mip.rowPitch) * mip.rowCount;
	}

	if (pendingUploadBytes_ > 0 && pendingUploadBytes_ + sizeInBytes > kMaxPendingUploadBytes)
	{
		renderContext_->EndUpload(batch);
		batch = renderContext_->BeginUpload();
		pendingUploadBytes_ = 0;
	}

	// The pixels go into a staging buffer here, so the levels can go out of scope after.
	const ResourceHandle gpuTexture =
			renderContext_->CreateTexture(desc, ResourceViewType::ShaderResource, mips, batch);
	pendingUploadBytes_ += sizeInBytes;
	textures_.push_back(gpuTexture);
	return renderContext_->GetResourceViewInfo(gpuTexture).descriptorIndex;
}

void RenderGPUScene::BuildMaterials(const Scene::GLTFScene &scene,
									UploadBatchHandle &batch,
									std::vector<GpuMaterial> &materials)
{
	materials.clear();
	materials.reserve(scene.GetMaterialCount() + 1);

	for (size_t i = 0; i < scene.GetMaterialCount(); ++i)
	{
		const Scene::Material &material = scene.GetMaterial(i);
		const float *baseColour = material.GetBaseColour();

		MaterialData gpu = {};
		gpu.baseColour = float4(baseColour[0], baseColour[1], baseColour[2], baseColour[3]);
		gpu.roughness = material.GetRoughness();
		gpu.metallic = material.GetMetal();
		gpu.normalScale = material.GetNormalScale();
		gpu.alphaCutoff = material.GetAlphaCutoff();
		gpu.alphaMode = static_cast<uint32_t>(material.GetAlphaMode());
		// TEST: every alpha-blended material as an alpha-tested one at its glTF cutoff (default 0.5).
		if (kForceBlendAsMask && gpu.alphaMode == ALPHA_MODE_BLEND)
		{
			gpu.alphaMode = ALPHA_MODE_MASK;
		}
		gpu.transmission = material.GetTransmission();
		gpu.ior = material.GetIor();
		gpu.transmissionTexture = gpu.transmission > 0.0f ? UploadTexture(material.GetTransmissionTexture(),
																		  Format::R8G8B8A8_UNORM,
																		  "Material_Transmission",
																		  batch)
														  : INVALIDDESCRIPTORHANDLE;
		// Strength along the rotation as one half2, which the texture's direction is rotated by.
		const float anisotropyStrength = std::clamp(material.GetAnisotropyStrength(), 0.0f, 1.0f);
		const float anisotropyRotation = material.GetAnisotropyRotation();
		gpu.anisotropy = float2(anisotropyStrength * std::cos(anisotropyRotation),
								anisotropyStrength * std::sin(anisotropyRotation));
		gpu.anisotropyTexture = anisotropyStrength > 0.0f ? UploadTexture(material.GetAnisotropyTexture(),
																		  Format::R8G8B8A8_UNORM,
																		  "Material_Anisotropy",
																		  batch)
														  : INVALIDDESCRIPTORHANDLE;
		// KHR_materials_clearcoat as OpenPBR coat. The weight and roughness textures are often one image
		// (R and G), which then shares its upload.
		gpu.coatWeightTexture = INVALIDDESCRIPTORHANDLE;
		gpu.coatRoughnessTexture = INVALIDDESCRIPTORHANDLE;
		gpu.coatNormalTexture = INVALIDDESCRIPTORHANDLE;
		gpu.coatNormalScale = 1.0f;
		if (material.HasClearcoat())
		{
			gpu.coatWeight = std::clamp(material.GetClearcoat(), 0.0f, 1.0f);
			gpu.coatRoughness = std::clamp(material.GetClearcoatRoughness(), 0.0f, 1.0f);
			gpu.coatNormalScale = material.GetClearcoatNormalScale();
			gpu.coatWeightTexture =
					UploadTexture(material.GetClearcoatTexture(), Format::R8G8B8A8_UNORM, "Material_Clearcoat", batch);
			gpu.coatRoughnessTexture = UploadTexture(material.GetClearcoatRoughnessTexture(),
													 Format::R8G8B8A8_UNORM,
													 "Material_ClearcoatRoughness",
													 batch);
			gpu.coatNormalTexture = UploadTexture(material.GetClearcoatNormalTexture(),
												  Format::R8G8B8A8_UNORM,
												  "Material_ClearcoatNormal",
												  batch);
		}
		// Only the file makes a material thin-walled (EXT_materials_thin_wall). A transmissive one is then a
		// pass-through surface whatever its roughness (IsPassThroughMaterial).
		if (material.IsThinWalled())
		{
			gpu.transmissionFlags |= TRANSMISSION_THIN_WALLED;
		}
		// KHR_materials_specular. The colour may exceed 1 (SetGltfSpecular moves the excess into the weight).
		const float *specularColour = material.GetSpecularColour();
		gpu.specularWeight = std::max(material.GetSpecular(), 0.0f);
		gpu.specularColour = float3(std::max(specularColour[0], 0.0f),
									std::max(specularColour[1], 0.0f),
									std::max(specularColour[2], 0.0f));
		gpu.specularTexture =
				UploadTexture(material.GetSpecularTexture(), Format::R8G8B8A8_UNORM, "Material_Specular", batch);
		gpu.specularColourTexture = UploadTexture(material.GetSpecularColourTexture(),
												  Format::R8G8B8A8_UNORM_SRGB,
												  "Material_SpecularColour",
												  batch);
		// KHR_materials_volume, which the shader uses in place of the base colour's tint on solid
		// transmission. Infinite packs as no absorption.
		const float *attenuationColour = material.GetAttenuationColour();
		gpu.attenuationColour = float3(std::clamp(attenuationColour[0], 0.0f, 1.0f),
									   std::clamp(attenuationColour[1], 0.0f, 1.0f),
									   std::clamp(attenuationColour[2], 0.0f, 1.0f));
		gpu.attenuationDistance = std::min(material.GetAttenuationDistance(), FLT_MAX);
		// The medium on the side the normals face (pbrt's medium interface), which a thin wall has no use for.
		const float *exteriorColour = material.GetExteriorAttenuationColour();
		gpu.exteriorAttenuationColour = float3(std::clamp(exteriorColour[0], 0.0f, 1.0f),
											   std::clamp(exteriorColour[1], 0.0f, 1.0f),
											   std::clamp(exteriorColour[2], 0.0f, 1.0f));
		gpu.exteriorAttenuationDistance =
				material.IsThinWalled() ? FLT_MAX : std::min(material.GetExteriorAttenuationDistance(), FLT_MAX);
		// OpenPBR subsurface from EXT_materials_subsurface. Like Blender, its colour is the base colour. On a
		// thin wall it is split between reflection and diffuse transmission to the other side by the
		// anisotropy; in a solid object it is a scattering medium whose mean free path is radius * scale.
		gpu.subsurfaceWeightTexture = INVALIDDESCRIPTORHANDLE;
		gpu.subsurfaceColourTexture = INVALIDDESCRIPTORHANDLE;
		gpu.subsurfaceRadiusTexture = INVALIDDESCRIPTORHANDLE;
		gpu.subsurfaceScaleTexture = INVALIDDESCRIPTORHANDLE;
		gpu.subsurfaceWeight = material.GetSubsurfaceWeight();
		gpu.subsurfaceColour = float3(baseColour[0], baseColour[1], baseColour[2]);
		gpu.subsurfaceWeightChannel = std::min(material.GetSubsurfaceWeightChannel(), 3u);
		if (gpu.subsurfaceWeight > 0.0f)
		{
			gpu.subsurfaceWeightTexture = UploadTexture(material.GetSubsurfaceWeightTexture(),
														Format::R8G8B8A8_UNORM,
														"Material_SubsurfaceWeight",
														batch);
			// sRGB, so it shares the albedo texture.
			gpu.subsurfaceColourTexture =
					UploadTexture(material.GetAlbedoTexture(), Format::R8G8B8A8_UNORM_SRGB, "Material_Albedo", batch);
		}
		if (material.IsThinWalled())
		{
			// -1 all reflected, 1 all transmitted.
			gpu.subsurfaceScatterAnisotropy = std::clamp(material.GetSubsurfaceScatterAnisotropy(), -1.0f, 1.0f);
		}
		else
		{
			const float *radius = material.GetSubsurfaceRadius();
			const float scale = std::max(material.GetSubsurfaceScale(), 0.0f);
			gpu.subsurfaceRadius = float3(std::max(radius[0], 0.0f) * scale,
										  std::max(radius[1], 0.0f) * scale,
										  std::max(radius[2], 0.0f) * scale);
			gpu.subsurfaceScatterAnisotropy = std::clamp(material.GetSubsurfaceScatterAnisotropy(), -0.99f, 0.99f);
			gpu.subsurfaceScaleChannel = std::min(material.GetSubsurfaceScaleChannel(), 3u);
			if (gpu.subsurfaceWeight > 0.0f)
			{
				gpu.subsurfaceRadiusTexture = UploadTexture(material.GetSubsurfaceRadiusTexture(),
															Format::R8G8B8A8_UNORM,
															"Material_SubsurfaceRadius",
															batch);
				gpu.subsurfaceScaleTexture = UploadTexture(material.GetSubsurfaceScaleTexture(),
														   Format::R8G8B8A8_UNORM,
														   "Material_SubsurfaceScale",
														   batch);
			}
		}
		// KHR_materials_sheen, which the shader turns into OpenPBR fuzz. sRGB leaves alpha linear, so a
		// roughness texture that is the colour texture's image shares its upload.
		gpu.sheenColourTexture = INVALIDDESCRIPTORHANDLE;
		gpu.sheenRoughnessTexture = INVALIDDESCRIPTORHANDLE;
		if (material.HasSheen())
		{
			const float *sheenColour = material.GetSheenColour();
			gpu.sheenColour = float3(std::clamp(sheenColour[0], 0.0f, 1.0f),
									 std::clamp(sheenColour[1], 0.0f, 1.0f),
									 std::clamp(sheenColour[2], 0.0f, 1.0f));
			gpu.sheenRoughness = std::clamp(material.GetSheenRoughness(), 0.0f, 1.0f);
			const Scene::Texture &colourTexture = material.GetSheenColourTexture();
			const Scene::Texture &roughnessTexture = material.GetSheenRoughnessTexture();
			const bool shared = colourTexture.IsValid() && roughnessTexture.IsValid() &&
								colourTexture.GetPixels() == roughnessTexture.GetPixels();
			gpu.sheenColourTexture =
					UploadTexture(colourTexture, Format::R8G8B8A8_UNORM_SRGB, "Material_SheenColour", batch);
			gpu.sheenRoughnessTexture = UploadTexture(roughnessTexture,
													  shared ? Format::R8G8B8A8_UNORM_SRGB : Format::R8G8B8A8_UNORM,
													  "Material_SheenRoughness",
													  batch);
		}
		gpu.albedoTexture =
				UploadTexture(material.GetAlbedoTexture(), Format::R8G8B8A8_UNORM_SRGB, "Material_Albedo", batch);
		gpu.roughMetalTexture =
				UploadTexture(material.GetRoughMetalTexture(), Format::R8G8B8A8_UNORM, "Material_RoughMetal", batch);
		gpu.normalTexture =
				UploadTexture(material.GetNormalTexture(), Format::R8G8B8A8_UNORM, "Material_Normal", batch);
		if (material.IsEmissive())
		{
			const float *emissive = material.GetEmissive();
			const float strength = material.GetEmissiveStrength();
			gpu.emissive = float3(emissive[0] * strength, emissive[1] * strength, emissive[2] * strength);
		}
		gpu.emissiveTexture = gpu.emissive.x > 0.0f || gpu.emissive.y > 0.0f || gpu.emissive.z > 0.0f
									  ? UploadTexture(material.GetEmissiveTexture(),
													  Format::R8G8B8A8_UNORM_SRGB,
													  "Material_Emissive",
													  batch)
									  : INVALIDDESCRIPTORHANDLE;
		materials.push_back(PackGpuMaterial(gpu));
	}

	// Default material (glTF spec defaults would be metallic 1, which reads badly on untextured
	// geometry, so use a plain grey dielectric instead).
	MaterialData fallback = {};
	fallback.baseColour = float4(0.8f, 0.8f, 0.8f, 1.0f);
	fallback.roughness = 0.5f;
	fallback.metallic = 0.0f;
	fallback.normalScale = 1.0f;
	fallback.albedoTexture = INVALIDDESCRIPTORHANDLE;
	fallback.roughMetalTexture = INVALIDDESCRIPTORHANDLE;
	fallback.normalTexture = INVALIDDESCRIPTORHANDLE;
	fallback.emissiveTexture = INVALIDDESCRIPTORHANDLE;
	fallback.alphaCutoff = 0.5f;
	fallback.alphaMode = ALPHA_MODE_OPAQUE;
	fallback.ior = 1.5f;
	fallback.transmissionTexture = INVALIDDESCRIPTORHANDLE;
	fallback.attenuationColour = float3(1.0f, 1.0f, 1.0f);
	fallback.attenuationDistance = FLT_MAX;
	fallback.exteriorAttenuationColour = float3(1.0f, 1.0f, 1.0f);
	fallback.exteriorAttenuationDistance = FLT_MAX;
	fallback.subsurfaceColour = float3(1.0f, 1.0f, 1.0f);
	fallback.subsurfaceWeightTexture = INVALIDDESCRIPTORHANDLE;
	fallback.subsurfaceColourTexture = INVALIDDESCRIPTORHANDLE;
	fallback.subsurfaceRadiusTexture = INVALIDDESCRIPTORHANDLE;
	fallback.subsurfaceScaleTexture = INVALIDDESCRIPTORHANDLE;
	fallback.anisotropyTexture = INVALIDDESCRIPTORHANDLE;
	fallback.sheenColourTexture = INVALIDDESCRIPTORHANDLE;
	fallback.sheenRoughnessTexture = INVALIDDESCRIPTORHANDLE;
	fallback.coatNormalScale = 1.0f;
	fallback.coatWeightTexture = INVALIDDESCRIPTORHANDLE;
	fallback.coatRoughnessTexture = INVALIDDESCRIPTORHANDLE;
	fallback.coatNormalTexture = INVALIDDESCRIPTORHANDLE;
	fallback.specularWeight = 1.0f;
	fallback.specularColour = float3(1.0f, 1.0f, 1.0f);
	fallback.specularTexture = INVALIDDESCRIPTORHANDLE;
	fallback.specularColourTexture = INVALIDDESCRIPTORHANDLE;
	materials.push_back(PackGpuMaterial(fallback));
}

void RenderGPUScene::UploadMaterials(const std::vector<GpuMaterial> &sourceMaterials, UploadBatchHandle batch)
{
	std::vector<GpuMaterial> materials = sourceMaterials;
	materialGeometry_.clear();
	materialGeometry_.reserve(materials.size());
	materialCasterRoughness_.clear();
	materialCasterRoughness_.reserve(materials.size());
	materialCasterMirrorRoughness_.clear();
	materialCasterMirrorRoughness_.reserve(materials.size());
	for (GpuMaterial &packed: materials)
	{
		// Clamped here rather than baked, so cached scenes get it too.
		if (UnpackGpuMaterial(packed).ior < kMinIor)
		{
			packed.transmissionIor =
					(packed.transmissionIor & 0xFFFFu) |
					(static_cast<uint32_t>(DirectX::PackedVector::XMConvertFloatToHalf(kMinIor)) << 16);
		}
		const MaterialData material = UnpackGpuMaterial(packed);
		// Derived here rather than baked, so cached scenes get it too.
		if (IsSimpleMaterial(packed))
		{
			packed.emissiveFlags.y |= GPU_MATERIAL_SIMPLE;
		}
		materialGeometry_.push_back(MaterialGeometryFlags(material));
		// Solid glass refracts and metal mirrors. Thin-walled materials cast none at all (TracePhoton stops photons at
		// their lobes): a pane lets light straight through, which is direct light, and its glints are left out.
		float casterRoughness = FLT_MAX;
		float mirrorRoughness = FLT_MAX;
		if ((material.transmissionFlags & TRANSMISSION_THIN_WALLED) == 0)
		{
			if (material.metallic >= 0.5f)
			{
				mirrorRoughness = material.roughness;
			}
			if (material.coatWeight > 0.0f)
			{
				mirrorRoughness = std::min(mirrorRoughness, material.coatRoughness);
			}
			casterRoughness = material.transmission > 0.0f ? std::min(mirrorRoughness, material.roughness) : mirrorRoughness;
		}
		materialCasterRoughness_.push_back(casterRoughness);
		materialCasterMirrorRoughness_.push_back(mirrorRoughness);
	}

	materialBuffer_ = UploadStream(materials.data(),
								   materials.size() * sizeof(GpuMaterial),
								   sizeof(GpuMaterial),
								   "Scene_Materials",
								   batch);
	materialBufferIndex_ = renderContext_->GetResourceViewInfo(materialBuffer_).descriptorIndex;
}

void RenderGPUScene::CollectPhotonCasters(float maxRoughness, std::vector<PhotonCaster> &casters) const
{
	casters.clear();
	if (primitiveBounds_.size() != primitiveDescs.size())
	{
		return;
	}
	if (!casterCandidatesValid_)
	{
		casterCandidates_.clear();
		for (const TLASInstanceRef &ref: EnumerateTLASInstances())
		{
			const uint32_t material = primitiveDescs[ref.primitive].materialIndex;
			if (material < materialCasterRoughness_.size() && materialCasterRoughness_[material] < FLT_MAX)
			{
				CasterCandidate candidate = { ref.instance, ref.primitive, material, {}, {} };
				const auto &[lo, hi] = primitiveBounds_[ref.primitive];
				TransformBox(instances[ref.instance].worldMatrix, lo, hi, candidate.lo, candidate.hi);
				casterCandidates_.push_back(candidate);
			}
		}
		casterCandidatesValid_ = true;
	}
	for (CasterCandidate &candidate: casterCandidates_)
	{
		if (!(materialCasterRoughness_[candidate.material] <= maxRoughness))
		{
			continue;
		}
		if (candidate.instance < dynamicOfInstance_.size() && dynamicOfInstance_[candidate.instance] != UINT32_MAX)
		{
			const auto &[lo, hi] = primitiveBounds_[candidate.primitive];
			TransformBox(instances[candidate.instance].worldMatrix, lo, hi, candidate.lo, candidate.hi);
		}
		casters.push_back(
				{ candidate.lo, candidate.hi, materialCasterMirrorRoughness_[candidate.material] <= maxRoughness });
	}
}

void RenderGPUScene::UpdateInstances(const Scene::GLTFScene &scene)
{
	const size_t previousCount = instances.size();
	(void) FillInstances(scene);
	casterCandidatesValid_ = false;
	if (instanceBuffer_ != InvalidResourceHandle && instances.size() == previousCount)
	{
		renderContext_->UpdateUploadBuffer(instanceBuffer_,
										   instances.data(),
										   0,
										   instances.size() * sizeof(InstanceGPU));
	}
}

std::vector<RenderGPUScene::TLASInstanceRef> RenderGPUScene::EnumerateTLASInstances() const
{
	std::vector<TLASInstanceRef> refs;
	for (uint32_t i = 0; i < static_cast<uint32_t>(instances.size()); ++i)
	{
		const MeshGPUDesc &mesh = meshDescs[instances[i].meshIndex];
		for (uint32_t p = 0; p < mesh.primitiveCount; ++p)
		{
			// Primitives without geometry get no BLAS.
			const uint32_t primitive = mesh.primitiveOffset + p;
			if (primitiveDescs[primitive].indexCount != 0)
			{
				refs.push_back({ i, p, primitive });
			}
		}
	}
	return refs;
}

std::vector<uint32_t> RenderGPUScene::CollectEmitters(const Scene::GLTFScene &scene,
													  const std::vector<GpuMaterial> &materials)
{
	emissiveLights_.clear();
	emissiveFluxScales_.clear();

	// The per-instance offsets come first, then a triangle table for each emissive instance.
	const std::vector<TLASInstanceRef> tlasInstances = EnumerateTLASInstances();
	std::vector<uint32_t> emitters(std::max<size_t>(tlasInstances.size(), 1), INVALID_LIGHT_INDEX);
	uint32_t emissiveInstances = 0;

	for (size_t i = 0; i < tlasInstances.size(); ++i)
	{
		const TLASInstanceRef &ref = tlasInstances[i];
		const uint32_t materialIndex = primitiveDescs[ref.primitive].materialIndex;
		const MaterialData material = UnpackGpuMaterial(materials[materialIndex]);
		// A blended emitter is only there by its alpha, which the light has its factor of; a texture's alpha
		// would need the albedo texture in the light, so NEE leaves that out.
		const float3 emissive = material.alphaMode == ALPHA_MODE_BLEND
										? material.emissive * std::clamp(material.baseColour.w, 0.0f, 1.0f)
										: material.emissive;
		if (!(emissive.x > 0.0f || emissive.y > 0.0f || emissive.z > 0.0f))
		{
			continue;
		}

		const InstanceGPU &instance = instances[ref.instance];
		const Scene::Primitive &primitive = scene.GetMesh(instance.meshIndex).GetPrimitives()[ref.meshPrimitive];
		const std::vector<float> &positions = primitive.GetPositions();
		const std::vector<float> &texCoords = primitive.GetTexCoord0();
		const std::vector<uint32_t> &indices = primitive.GetIndices();
		const bool textured = material.emissiveTexture != INVALIDDESCRIPTORHANDLE;
		const Scene::Texture *texture = textured ? &scene.GetMaterial(materialIndex).GetEmissiveTexture() : nullptr;
		const float emissiveLuminance = Luminance(emissive);

		// The hit shader orients Ng by the object-space winding, so a mirroring transform swaps two
		// corners to keep the area light's front face (counter-clockwise) on the same side.
		const bool mirrored = Determinant3x3(instance.worldMatrix) < 0.0f;

		emitters[i] = static_cast<uint32_t>(emitters.size());
		++emissiveInstances;
		for (size_t t = 0; t + 2 < indices.size(); t += 3)
		{
			const uint32_t corners[3] = { indices[t],
										  indices[t + (mirrored ? 2 : 1)],
										  indices[t + (mirrored ? 1 : 2)] };
			float3 p[3];
			float2 uv[3];
			for (int c = 0; c < 3; ++c)
			{
				const size_t v = corners[c];
				p[c] = TransformPoint(instance.worldMatrix,
									  positions[3 * v],
									  positions[3 * v + 1],
									  positions[3 * v + 2]);
				uv[c] = 2 * v + 1 < texCoords.size() ? float2(texCoords[2 * v], texCoords[2 * v + 1])
													 : float2(0.0f, 0.0f);
			}

			GpuLight light;
			float fluxScale = 1.0f;
			if (texture != nullptr)
			{
				fluxScale = Luminance(emissive * AverageSrgbTexture(*texture, uv)) / emissiveLuminance;
				// Whole texture repeats do not change what wrap sampling reads, and shifting by them
				// keeps the UVs near zero where the light's half precision copies are accurate.
				const float shiftU = floorf(std::min({ uv[0].x, uv[1].x, uv[2].x }));
				const float shiftV = floorf(std::min({ uv[0].y, uv[1].y, uv[2].y }));
				for (float2 &corner: uv)
				{
					corner = float2(corner.x - shiftU, corner.y - shiftV);
				}
				light = MakeAreaLight(emissive, p[0], p[1], p[2], material.emissiveTexture, uv[0], uv[1], uv[2]);
			}
			else
			{
				light = MakeAreaLight(emissive, p[0], p[1], p[2]);
			}

			// Degenerate and (by the texture estimate) black triangles get no light. BSDF sampling
			// still finds whatever they emit, at full weight.
			uint32_t lightIndex = INVALID_LIGHT_INDEX;
			if (LightTreeFlux(light, fluxScale) > 0.0f)
			{
				lightIndex = static_cast<uint32_t>(emissiveLights_.size());
				emissiveLights_.push_back(light);
				emissiveFluxScales_.push_back(fluxScale);
			}
			emitters.push_back(lightIndex);
		}
	}

	lightTreeBuilt_ = false;
	if (emissiveInstances > 0)
	{
		logi("GPUScene: {} emissive triangle light(s) over {} TLAS instance(s)",
			 emissiveLights_.size(),
			 emissiveInstances);
	}
	return emitters;
}

void RenderGPUScene::UploadEmitters(const std::vector<uint32_t> &emitters, UploadBatchHandle batch)
{
	emitters_ = emitters;
	emitterBuffer_ = UploadStream(emitters.data(),
								  emitters.size() * sizeof(uint32_t),
								  sizeof(uint32_t),
								  "Scene_Emitters",
								  batch);
	// At least one entry, so the shader's binding stays valid without lights.
	const uint32_t noLight = 0;
	lightEmitterBuffer_ = UploadStream(lightEmitters_.empty() ? &noLight : lightEmitters_.data(),
									   std::max<size_t>(lightEmitters_.size(), 1) * sizeof(uint32_t),
									   sizeof(uint32_t),
									   "Scene_LightEmitters",
									   batch);
}

void RenderGPUScene::BakeOpacityMicromaps(const Scene::GLTFScene &scene, const std::vector<GpuMaterial> &materials)
{
	const auto start = std::chrono::steady_clock::now();
	ommData_.clear();
	ommMicromaps_.clear();
	ommIndices_.clear();
	ommIndexOffsets_.assign(primitiveDescs.size(), kNoOpacityMicromaps);

	// meshopt_opacityMapRasterize cuts at alpha 0.5 of the plane it reads.
	struct AlphaPlane
	{
		const uint8_t *data;
		size_t stride;
		size_t pitch;
		uint32_t width;
		uint32_t height;
	};
	// The texture's own alpha where the cut is at half of it, otherwise a copy remapped to put the cut
	// there, kept per material and cut (in texture alpha, in (0, 1]).
	std::map<std::pair<uint32_t, float>, std::vector<uint8_t>> remappedAlpha;
	std::map<std::pair<uint32_t, float>, AlphaPlane> planes;
	auto planeFor = [&](uint32_t materialIndex, const Scene::Texture &texture, float threshold) -> const AlphaPlane *
	{
		auto [plane, isNew] = planes.try_emplace({ materialIndex, threshold });
		if (!isNew)
		{
			return &plane->second;
		}
		const uint32_t width = static_cast<uint32_t>(texture.GetWidth());
		const uint32_t height = static_cast<uint32_t>(texture.GetHeight());
		if (std::fabs(threshold - 0.5f) < 0.5f / 255.0f)
		{
			plane->second = { texture.GetPixels() + 3, 4, static_cast<size_t>(width) * 4, width, height };
			return &plane->second;
		}
		// Piecewise linear, threshold to 0.5, so the same texels pass.
		std::array<uint8_t, 256> remap;
		for (int v = 0; v < 256; ++v)
		{
			const float a = static_cast<float>(v) / 255.0f;
			const float mapped =
					a < threshold ? 0.5f * a / threshold
								  : (threshold < 1.0f ? 0.5f + 0.5f * (a - threshold) / (1.0f - threshold) : 1.0f);
			remap[v] = static_cast<uint8_t>(std::clamp(mapped * 255.0f + 0.5f, 0.0f, 255.0f));
		}
		std::vector<uint8_t> &alpha = remappedAlpha[{ materialIndex, threshold }];
		alpha.resize(static_cast<size_t>(width) * height);
		const uint8_t *pixels = texture.GetPixels();
		for (size_t i = 0; i < alpha.size(); ++i)
		{
			alpha[i] = remap[pixels[4 * i + 3]];
		}
		plane->second = { alpha.data(), 1, width, width, height };
		return &plane->second;
	};

	// Each micromap before compaction: its level and offset, and the triangle and plane it comes from.
	// A blended surface's is cut three times: plane where nothing of it is there, opaquePlane (null if it
	// never is) where all of it is and shadowPlane (null if it never reaches it) at kBlendShadowOpacity, see
	// CombineBlendMicromap. Only shadow rays read it in 2-state mode (MaterialGeometryFlags::opacityMicromap2State).
	struct Entry
	{
		float uv[3][2];
		const AlphaPlane *plane;
		const AlphaPlane *opaquePlane;
		const AlphaPlane *shadowPlane;
		bool blended;
	};
	std::vector<uint8_t> levels;
	std::vector<uint32_t> offsets;
	std::vector<Entry> entries;
	size_t dataSize = 0;
	uint32_t ommPrimitives = 0;
	uint32_t uniformPrimitives = 0;
	uint32_t blendedPrimitives = 0;

	for (size_t p = 0; p < primitiveDescs.size(); ++p)
	{
		const PrimitiveGPUDesc &desc = primitiveDescs[p];
		if (desc.indexCount == 0)
		{
			continue;
		}
		const MaterialData material = UnpackGpuMaterial(materials[desc.materialIndex]);
		// Pass-through surfaces always need the shadow any-hit shader for what they let through.
		const bool blended = material.alphaMode == ALPHA_MODE_BLEND;
		if ((material.alphaMode != ALPHA_MODE_MASK && !blended) ||
			IsPassThroughMaterial(material))
		{
			continue;
		}

		// The any-hit shaders cut where baseColour.w * texture alpha < the cutoff.
		const Scene::Texture *texture =
				desc.materialIndex < scene.GetMaterialCount() &&
								scene.GetMaterial(desc.materialIndex).GetAlbedoTexture().IsValid()
						? &scene.GetMaterial(desc.materialIndex).GetAlbedoTexture()
						: nullptr;
		const float factor = material.baseColour.w;
		const float cutoff = blended ? kBlendMinOpacity : material.alphaCutoff;
		const uint32_t triangleCount = desc.indexCount / 3;

		const bool neverCut = cutoff <= 0.0f;
		const bool alwaysCut = !neverCut && (texture == nullptr ? factor < cutoff : !(factor >= cutoff));
		// A blended surface of one alpha that is partly there needs the any-hit shaders everywhere.
		if (blended && texture == nullptr && !alwaysCut && factor < 1.0f)
		{
			continue;
		}
		ommIndexOffsets_[p] = static_cast<uint32_t>(ommIndices_.size());
		blendedPrimitives += blended ? 1 : 0;
		if (neverCut || alwaysCut || texture == nullptr)
		{
			// One alpha over the whole primitive.
			const bool opaque = neverCut || (texture == nullptr && !alwaysCut);
			ommIndices_.insert(ommIndices_.end(),
							   triangleCount,
							   opaque ? OpacityMicromapFullyOpaque : OpacityMicromapFullyTransparent);
			++uniformPrimitives;
			continue;
		}

		const AlphaPlane *plane = planeFor(desc.materialIndex, *texture, cutoff / factor);
		const AlphaPlane *opaquePlane =
				blended && factor >= 1.0f ? planeFor(desc.materialIndex, *texture, 1.0f / factor) : nullptr;
		const AlphaPlane *shadowPlane = blended && factor >= kBlendShadowOpacity
												? planeFor(desc.materialIndex, *texture, kBlendShadowOpacity / factor)
												: nullptr;

		// One micromap per distinct UV triangle, at a level for its texel area.
		const GpuVertex *vertices = &vertices_[desc.vertexOffset];
		const uint32_t *indices = &indices_[desc.indexOffset];
		std::vector<uint8_t> primitiveLevels(triangleCount);
		std::vector<uint32_t> sources(triangleCount);
		std::vector<int> primitiveIndices(triangleCount);
		const size_t count = meshopt_opacityMapMeasure(primitiveLevels.data(),
													   sources.data(),
													   primitiveIndices.data(),
													   indices,
													   desc.indexCount,
													   &vertices[0].texCoord.x,
													   desc.vertexCount,
													   sizeof(GpuVertex),
													   plane->width,
													   plane->height,
													   kOpacityMicromapMaxLevel,
													   kOpacityMicromapTargetEdge);

		const int32_t base = static_cast<int32_t>(levels.size());
		for (size_t e = 0; e < count; ++e)
		{
			levels.push_back(primitiveLevels[e]);
			offsets.push_back(static_cast<uint32_t>(dataSize));
			dataSize += meshopt_opacityMapEntrySize(primitiveLevels[e], kOpacityMicromapStates);
			Entry &entry = entries.emplace_back();
			for (int c = 0; c < 3; ++c)
			{
				const float2 &uv = vertices[indices[3 * sources[e] + c]].texCoord;
				entry.uv[c][0] = uv.x;
				entry.uv[c][1] = uv.y;
			}
			entry.plane = plane;
			entry.opaquePlane = opaquePlane;
			entry.shadowPlane = shadowPlane;
			entry.blended = blended;
		}
		for (int index: primitiveIndices)
		{
			ommIndices_.push_back(base + index);
		}
		++ommPrimitives;
	}

	if (ommIndices_.empty())
	{
		return;
	}

	std::vector<uint8_t> data(dataSize);
	std::vector<uint32_t> order(entries.size());
	std::iota(order.begin(), order.end(), 0u);
	std::for_each(std::execution::par,
				  order.begin(),
				  order.end(),
				  [&](uint32_t e)
				  {
					  const Entry &entry = entries[e];
					  meshopt_opacityMapRasterize(&data[offsets[e]],
												  levels[e],
												  kOpacityMicromapStates,
												  entry.uv[0],
												  entry.uv[1],
												  entry.uv[2],
												  entry.plane->data,
												  entry.plane->stride,
												  entry.plane->pitch,
												  entry.plane->width,
												  entry.plane->height);
					  if (!entry.blended)
					  {
						  return;
					  }
					  const size_t size = meshopt_opacityMapEntrySize(levels[e], kOpacityMicromapStates);
					  auto rasterise = [&](const AlphaPlane *plane, std::vector<uint8_t> &states)
					  {
						  if (plane == nullptr)
						  {
							  return;
						  }
						  states.resize(size);
						  meshopt_opacityMapRasterize(states.data(),
													  levels[e],
													  kOpacityMicromapStates,
													  entry.uv[0],
													  entry.uv[1],
													  entry.uv[2],
													  plane->data,
													  plane->stride,
													  plane->pitch,
													  plane->width,
													  plane->height);
					  };
					  std::vector<uint8_t> opaque;
					  std::vector<uint8_t> shadow;
					  rasterise(entry.opaquePlane, opaque);
					  rasterise(entry.shadowPlane, shadow);
					  CombineBlendMicromap(&data[offsets[e]],
										   opaque.empty() ? nullptr : opaque.data(),
										   shadow.empty() ? nullptr : shadow.data(),
										   size);
				  });

	// Across the whole scene: one copy of each distinct micromap, and special indices for those in one state.
	const size_t rasterised = levels.size();
	static_assert(sizeof(int) == sizeof(int32_t));
	const size_t count = meshopt_opacityMapCompact(data.data(),
												   data.size(),
												   levels.data(),
												   offsets.data(),
												   levels.size(),
												   reinterpret_cast<int *>(ommIndices_.data()),
												   ommIndices_.size(),
												   kOpacityMicromapStates);
	data.resize(count == 0
						? 0
						: offsets[count - 1] + meshopt_opacityMapEntrySize(levels[count - 1], kOpacityMicromapStates));
	ommData_ = std::move(data);
	ommMicromaps_.resize(count);
	for (size_t i = 0; i < count; ++i)
	{
		ommMicromaps_[i] = { offsets[i], levels[i], static_cast<uint16_t>(kOpacityMicromapStates) };
	}

	const size_t special = std::count_if(ommIndices_.begin(), ommIndices_.end(), [](int32_t i) { return i < 0; });
	logi("GPUScene: opacity micromaps for {} alpha-tested primitive(s) ({} of one alpha, {} blended): {} triangles, "
		 "{:.0f}% in one state, {} micromaps ({} before compaction), {:.2f} MB, in {:.0f} ms",
		 ommPrimitives + uniformPrimitives,
		 uniformPrimitives,
		 blendedPrimitives,
		 ommIndices_.size(),
		 100.0 * static_cast<double>(special) / static_cast<double>(ommIndices_.size()),
		 count,
		 rasterised,
		 ommData_.size() / (1024.0 * 1024.0),
		 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
}

void RenderGPUScene::UploadOpacityMicromapIndices(UploadBatchHandle batch)
{
	if (!ommIndices_.empty())
	{
		ommIndexBuffer_ = UploadStream(ommIndices_.data(),
									   ommIndices_.size() * sizeof(int32_t),
									   sizeof(int32_t),
									   "Scene_OpacityMicromapIndices",
									   batch);
	}
}

void RenderGPUScene::BuildAccelerationStructures()
{
	// Textures come off the copy queue in COMMON; move them to SHADER_RESOURCE for sampling.
	for (ResourceHandle texture: textures_)
	{
		renderContext_->TransitionResource(texture,
										   ResourceLayout::ShaderResource,
										   ResourceSync::AllShading,
										   ResourceAccess::ShaderResource);
	}

	// The micromaps are built first, as the BLASes that link them read them. The array stays for the BLASes
	// SetMergeInstances builds again.
	const bool micromaps = renderContext_->SupportsOpacityMicromaps() && ommIndexBuffer_ != InvalidResourceHandle;
	if (micromaps && !ommMicromaps_.empty())
	{
		ommArray_ = renderContext_->CreateOpacityMicromapArray(ommData_, ommMicromaps_);
		opacityMicromapCount_ = static_cast<uint32_t>(ommMicromaps_.size());
	}
	std::vector<uint8_t>().swap(ommData_);
	std::vector<OpacityMicromap>().swap(ommMicromaps_);

	BuildInstanceStructures();
}

void RenderGPUScene::SetMergeInstances(bool merge)
{
	if (merge == mergeInstances_)
	{
		return;
	}
	mergeInstances_ = merge;
	// Before BuildAccelerationStructures (or without geometry) there is nothing to build again yet.
	if (frameTlases_.empty())
	{
		return;
	}
	DestroyInstanceStructures();
	BuildInstanceStructures();
}

void RenderGPUScene::SetPartitionedTLAS(bool partitioned)
{
	if (partitioned == usePartitionedTlas_)
	{
		return;
	}
	usePartitionedTlas_ = partitioned;
	if (frameTlases_.empty())
	{
		return;
	}
	DestroyInstanceStructures();
	BuildInstanceStructures();
}

void RenderGPUScene::DestroyPartitionedTLASState()
{
	for (ResourceHandle *buffer: { &ptlasWrites_, &ptlasMovers_ })
	{
		if (*buffer != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(*buffer);
			*buffer = InvalidResourceHandle;
		}
	}
	partitionedTlas_ = false;
	ptlasMoverCount_ = 0;
	ptlasMoversMove_ = false;
	ptlasRegionCount_ = 0;
	std::fill(std::begin(ptlasRegionOfKind_), std::end(ptlasRegionOfKind_), 0u);
}

void RenderGPUScene::DestroyInstanceStructures()
{
	for (const FrameTLASes &frame: frameTlases_)
	{
		for (AccelerationStructureHandle tlas: { frame.tlas, frame.ommTlas, frame.omm2StateTlas })
		{
			if (tlas != InvalidAccelerationStructureHandle)
			{
				renderContext_->DestroyAccelerationStructure(tlas);
			}
		}
	}
	frameTlases_.clear();
	DestroyPartitionedTLASState();
	DestroyClusterLodState();
	geometryStreamer_->Stop();
	lodClustered_ = false;
	for (std::vector<AccelerationStructureHandle> *list:
		 { &blases_, &ommBlases_, &prototypeBlases_, &prototypeOmmBlases_ })
	{
		for (AccelerationStructureHandle blas: *list)
		{
			if (blas != InvalidAccelerationStructureHandle)
			{
				renderContext_->DestroyAccelerationStructure(blas);
			}
		}
		list->clear();
	}
	for (ResourceHandle buffer: poseUploads_)
	{
		if (buffer != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(buffer);
		}
	}
	poseUploads_.clear();
	std::vector<float>().swap(poseStaging_);
	for (ResourceHandle *buffer:
		 { &tlasPrimitiveBuffer_, &tlasEmitterBuffer_, &previousTransforms_, &previousTransformMap_, &dynamicTransforms_ })
	{
		if (*buffer != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(*buffer);
			*buffer = InvalidResourceHandle;
		}
	}
	tlasRefs_.clear();
	skinnedBlases_.clear();
	tlasInstances_.clear();
	ommTlasInstances_.clear();
	omm2StateTlasInstances_.clear();
	dynamicTlasInstances_.clear();
	tlasFrame_ = 0;
	tlasFramesUpdated_ = 0; // no last frame in the new TLASes
	previousTransformFrame_ = 0;
	casterCandidatesValid_ = false;
}

void RenderGPUScene::BuildInstanceStructures()
{
	hasBlendedInstances_ = false;
	const ResourceHandle indexBuffer = streamBuffers_[(uint32_t) GPUStream::Index];
	const bool micromaps = renderContext_->SupportsOpacityMicromaps() && ommIndexBuffer_ != InvalidResourceHandle;
	auto geometryFlags = [&](uint32_t primitive) -> const MaterialGeometryFlags &
	{ return materialGeometry_[primitiveDescs[primitive].materialIndex]; };
	// Older scene caches baked micromaps for alpha-tested thin walls that are pass-through now. A skinned primitive's
	// BLAS is rebuilt every pose, so it goes without, which keeps it to one BLAS.
	auto hasMicromaps = [&](uint32_t primitive)
	{
		return micromaps && ommIndexOffsets_[primitive] != kNoOpacityMicromaps && !geometryFlags(primitive).passThrough &&
			   !primitiveSkinned_[primitive];
	};
	auto geometryOf = [&](uint32_t primitive, bool linkMicromaps)
	{
		const PrimitiveGPUDesc &desc = primitiveDescs[primitive];
		BLASGeometry geometry = {};
		// The position is the first member of each interleaved GpuVertex.
		geometry.vertexBuffer = vertexBuffer_;
		geometry.vertexBufferOffset = static_cast<uint64_t>(desc.vertexOffset) * sizeof(GpuVertex);
		geometry.vertexCount = desc.vertexCount;
		geometry.vertexStride = sizeof(GpuVertex);
		geometry.indexBuffer = indexBuffer;
		geometry.indexBufferOffset = static_cast<uint64_t>(desc.indexOffset) * sizeof(uint32_t);
		geometry.indexCount = desc.indexCount;
		const MaterialGeometryFlags &flags = geometryFlags(primitive);
		geometry.isOpaque = flags.isOpaque;
		geometry.noDuplicateAnyHit = flags.noDuplicateAnyHit;
		if (linkMicromaps)
		{
			geometry.opacityMicromapArray = ommArray_;
			geometry.opacityMicromapIndexBuffer = ommIndexBuffer_;
			geometry.opacityMicromapIndexBufferOffset =
					static_cast<uint64_t>(ommIndexOffsets_[primitive]) * sizeof(int32_t);
		}
		return geometry;
	};

	// Per ref, the prototype it is a part of, or UINT32_MAX for a TLAS instance of its own. A merged instance
	// takes the place of its group's first ref. Only static refs without emissive triangles are merged: the
	// emitter tables and last frame's transforms stay per TLAS instance.
	const std::vector<TLASInstanceRef> refs = EnumerateTLASInstances();

	// The refs that trace their primitive's cluster LODs: of a primitive with a hierarchy that does not deform, has no
	// micromaps and emits no light (the emitter tables are per triangle of the whole primitive), placed by partitioned
	// TLASes, whose instance updates point them at each frame's BLAS.
	lodActive_ = false;
	const bool haveBounds = primitiveBounds_.size() == primitiveDescs.size();
	std::vector<uint32_t> lodGeometryOf(primitiveDescs.size(), UINT32_MAX);
	if (useClusterLod_ && usePartitionedTlas_ && haveBounds && !clusterLod_.Empty() &&
		renderContext_->SupportsPartitionedTLAS() && renderContext_->SupportsClusterAccelerationStructures())
	{
		for (uint32_t g = 0; g < static_cast<uint32_t>(clusterLod_.primitives.size()); ++g)
		{
			const uint32_t p = clusterLod_.primitives[g];
			if (p < primitiveDescs.size() && !primitiveSkinned_[p] && !hasMicromaps(p))
			{
				lodGeometryOf[p] = g;
			}
		}
	}
	std::vector<uint8_t> refLod(refs.size(), 0);
	bool anyLod = false;
	for (uint32_t r = 0; r < static_cast<uint32_t>(refs.size()); ++r)
	{
		const bool emissive = r < emitters_.size() && emitters_[r] != INVALID_LIGHT_INDEX;
		refLod[r] = !emissive && lodGeometryOf[refs[r].primitive] != UINT32_MAX;
		anyLod |= refLod[r] != 0;
	}

	std::vector<uint32_t> prototypeOfRef(refs.size(), UINT32_MAX);
	std::vector<uint8_t> leadsGroup(refs.size(), 0);
	std::vector<std::vector<uint32_t>> prototypes; // the primitives of each, in its geometry order
	uint32_t mergedRefs = 0;
	if (mergeInstances_)
	{
		std::vector<uint32_t> candidates;
		for (uint32_t r = 0; r < static_cast<uint32_t>(refs.size()); ++r)
		{
			const bool emissive = r < emitters_.size() && emitters_[r] != INVALID_LIGHT_INDEX;
			if (!emissive && !refLod[r] && dynamicOfInstance_[refs[r].instance] == UINT32_MAX)
			{
				candidates.push_back(r);
			}
		}
		// The same instance mask bit and bit for bit the same world matrix.
		auto compare = [&](uint32_t a, uint32_t b)
		{
			const uint32_t maskA = geometryFlags(refs[a].primitive).instanceMask;
			const uint32_t maskB = geometryFlags(refs[b].primitive).instanceMask;
			if (maskA != maskB)
			{
				return maskA < maskB ? -1 : 1;
			}
			return std::memcmp(instances[refs[a].instance].worldMatrix,
							   instances[refs[b].instance].worldMatrix,
							   sizeof(InstanceGPU::worldMatrix));
		};
		std::sort(candidates.begin(),
				  candidates.end(),
				  [&](uint32_t a, uint32_t b)
				  {
					  const int order = compare(a, b);
					  return order != 0 ? order < 0 : a < b;
				  });

		std::map<std::vector<uint32_t>, uint32_t> prototypeOfParts;
		for (size_t begin = 0; begin < candidates.size();)
		{
			size_t end = begin + 1;
			while (end < candidates.size() && compare(candidates[begin], candidates[end]) == 0)
			{
				++end;
			}
			if (end - begin >= 2)
			{
				std::vector<uint32_t> parts;
				for (size_t k = begin; k < end; ++k)
				{
					parts.push_back(refs[candidates[k]].primitive);
				}
				std::sort(parts.begin(), parts.end());
				const auto [it, added] =
						prototypeOfParts.try_emplace(std::move(parts), static_cast<uint32_t>(prototypes.size()));
				if (added)
				{
					prototypes.push_back(it->first);
				}
				for (size_t k = begin; k < end; ++k)
				{
					prototypeOfRef[candidates[k]] = it->second;
				}
				// The lowest ref of the group, as the sort breaks ties by ref.
				leadsGroup[candidates[begin]] = 1;
				mergedRefs += static_cast<uint32_t>(end - begin);
			}
			begin = end;
		}
	}

	// The cluster rows go after the primitive descs and the prototypes' rows, and each LOD instance's InstanceID is its
	// geometry's first cluster row, which has to fit in 24 bits.
	uint32_t prototypeRowCount = 0;
	for (const std::vector<uint32_t> &parts: prototypes)
	{
		prototypeRowCount += static_cast<uint32_t>(parts.size());
	}
	const uint32_t clusterRowBase = static_cast<uint32_t>(primitiveDescs.size()) + prototypeRowCount;
	if (anyLod)
	{
		uint32_t lastFirstCluster = 0;
		for (const ClusterLodGeometry &geometry: clusterLod_.geometries)
		{
			lastFirstCluster = std::max(lastFirstCluster, geometry.firstCluster);
		}
		if (static_cast<uint64_t>(clusterRowBase) + lastFirstCluster >= (1u << 24))
		{
			logw("GPUScene: too many primitive rows for cluster LOD instance IDs; tracing full detail");
			anyLod = false;
		}
		else if (!StartGeometryStreaming())
		{
			anyLod = false;
		}
		if (!anyLod)
		{
			std::fill(refLod.begin(), refLod.end(), 0);
		}
	}

	// A BLAS per primitive that some TLAS instance has to itself, and one per prototype, each with its micromap
	// twin if a part has micromaps.
	std::vector<uint8_t> ownBlas(primitiveDescs.size(), 0);
	for (uint32_t r = 0; r < static_cast<uint32_t>(refs.size()); ++r)
	{
		if (prototypeOfRef[r] == UINT32_MAX && !refLod[r])
		{
			ownBlas[refs[r].primitive] = 1;
		}
	}
	blases_.assign(primitiveDescs.size(), InvalidAccelerationStructureHandle);
	ommBlases_.assign(primitiveDescs.size(), InvalidAccelerationStructureHandle);
	skinnedBlases_.clear();
	for (uint32_t p = 0; p < static_cast<uint32_t>(primitiveDescs.size()); ++p)
	{
		if (!ownBlas[p])
		{
			continue;
		}
		blases_[p] = renderContext_->CreateBLAS(geometryOf(p, false));
		if (primitiveSkinned_[p])
		{
			skinnedBlases_.push_back(blases_[p]);
			continue;
		}
		if (hasMicromaps(p))
		{
			ommBlases_[p] = renderContext_->CreateBLAS(geometryOf(p, true));
		}
	}
	prototypeBlases_.assign(prototypes.size(), InvalidAccelerationStructureHandle);
	prototypeOmmBlases_.assign(prototypes.size(), InvalidAccelerationStructureHandle);
	// Per prototype, whether its micromap TLAS instance can read the micromaps in 2-state mode: some part's
	// micromaps are a mask's, and none a blended surface's.
	std::vector<uint8_t> prototypeMask2State(prototypes.size(), 0);
	std::vector<BLASGeometry> geometries;
	for (size_t j = 0; j < prototypes.size(); ++j)
	{
		geometries.clear();
		bool anyPartMicromaps = false;
		bool anyMask = false;
		bool anyBlended = false;
		for (uint32_t p: prototypes[j])
		{
			geometries.push_back(geometryOf(p, false));
			if (hasMicromaps(p))
			{
				anyPartMicromaps = true;
				if (geometryFlags(p).opacityMicromap2State)
				{
					anyMask = true;
				}
				else
				{
					anyBlended = true;
				}
			}
		}
		prototypeBlases_[j] = renderContext_->CreateBLAS(geometries);
		prototypeMask2State[j] = anyMask && !anyBlended;
		if (anyPartMicromaps)
		{
			geometries.clear();
			for (uint32_t p: prototypes[j])
			{
				geometries.push_back(geometryOf(p, hasMicromaps(p)));
			}
			prototypeOmmBlases_[j] = renderContext_->CreateBLAS(geometries);
		}
	}

	// Built and compacted in submissions of their own, which leaves them none of the build's memory. The skinned ones
	// stay their full size, as each new pose builds them again in place, here on the graphics list first.
	std::vector<AccelerationStructureHandle> builtBlases;
	for (const std::vector<AccelerationStructureHandle> *list:
		 { &blases_, &ommBlases_, &prototypeBlases_, &prototypeOmmBlases_ })
	{
		std::copy_if(list->begin(),
					 list->end(),
					 std::back_inserter(builtBlases),
					 [&](AccelerationStructureHandle h)
					 {
						 return h != InvalidAccelerationStructureHandle &&
								std::find(skinnedBlases_.begin(), skinnedBlases_.end(), h) == skinnedBlases_.end();
					 });
	}
	renderContext_->BuildCompactedBLASes(builtBlases);
	for (AccelerationStructureHandle blas: skinnedBlases_)
	{
		renderContext_->BuildAccelerationStructure(blas);
	}
	if (!skinnedBlases_.empty())
	{
		// Before the TLAS builds below read them.
		renderContext_->UAVBarrierForAccelerationStructures();
	}

	// Each prototype's rows again after the primitive descs, so that a hit's row is InstanceID() + GeometryIndex().
	std::vector<uint32_t> prototypeRow(prototypes.size());
	std::vector<PrimitiveGPUDesc> rows;
	if (!prototypes.empty() || anyLod)
	{
		rows = primitiveDescs;
		for (size_t j = 0; j < prototypes.size(); ++j)
		{
			prototypeRow[j] = static_cast<uint32_t>(rows.size());
			for (uint32_t p: prototypes[j])
			{
				rows.push_back(primitiveDescs[p]);
			}
		}
	}
	// Then one per cluster, CLUSTER_LOD_ROW, with its primitive's vertices and material and its own triangles: a CLAS's
	// geometry index is its cluster's within its geometry, so a hit's row is InstanceID() + GeometryIndex() here too.
	if (anyLod)
	{
		rows.reserve(rows.size() + clusterLod_.clusters.size());
		for (uint32_t c = 0; c < static_cast<uint32_t>(clusterLod_.clusters.size()); ++c)
		{
			const ClusterLodCluster &cluster = clusterLod_.clusters[c];
			const uint32_t geometry = clusterLod_.groupInfos[cluster.group].geometry;
			const PrimitiveGPUDesc &source = primitiveDescs[clusterLod_.primitives[geometry]];
			PrimitiveGPUDesc row = source;
			row.meshletOffset = cluster.group;
			row.meshletVerticesOffset = c;
			row.meshletTrianglesOffset = 0;
			row.meshletCount = CLUSTER_LOD_ROW;
			row.indexOffset = clusterLod_.clusterInfos[c].indexOffset;
			row.indexCount = 3u * clusterLod_.clusterInfos[c].triangleCount;
			rows.push_back(row);
		}
	}

	// One TLAS instance per ref of its own and per merged group, in ref order. InstanceID is the row of its
	// first geometry in the primitive table, which is all the hit shader needs to find its data.
	std::vector<TLASInstance> tlasInstances;
	std::vector<TLASInstance> ommTlasInstances;
	std::vector<TLASInstance> omm2StateTlasInstances;
	std::vector<TLASInstanceRef> tlasRefs;
	std::vector<uint32_t> refOfTlasInstance;
	// For partitioned TLASes: whether each TLAS instance moves (a dynamic instance, or one of a skinned BLAS, whose
	// bounds change), and its world bounds where it was built.
	std::vector<uint8_t> tlasMoving;
	std::vector<TLASInstanceBounds> tlasBounds;
	// The LOD instances, and per TLAS instance its coarsest cluster BLAS (0 for the others).
	std::vector<LodTlasInstance> lodInstances;
	std::vector<uint64_t> lodBlasAddresses;
	auto worldBounds = [&](uint32_t instance, std::span<const uint32_t> parts)
	{
		const float *m = instances[instance].worldMatrix;
		TLASInstanceBounds bounds = { { FLT_MAX, FLT_MAX, FLT_MAX }, { -FLT_MAX, -FLT_MAX, -FLT_MAX } };
		for (uint32_t p: parts)
		{
			// Without the vertices' bounds (no scene loaded them), the instance's origin stands for it.
			const auto [lo, hi] =
					haveBounds ? primitiveBounds_[p] : std::pair<float3, float3>{ float3{ 0, 0, 0 }, float3{ 0, 0, 0 } };
			for (uint32_t corner = 0; corner < 8; ++corner)
			{
				const float3 w = TransformPoint(m,
												(corner & 1) != 0 ? hi.x : lo.x,
												(corner & 2) != 0 ? hi.y : lo.y,
												(corner & 4) != 0 ? hi.z : lo.z);
				bounds.lo = { std::min(bounds.lo.x, w.x), std::min(bounds.lo.y, w.y), std::min(bounds.lo.z, w.z) };
				bounds.hi = { std::max(bounds.hi.x, w.x), std::max(bounds.hi.y, w.y), std::max(bounds.hi.z, w.z) };
			}
		}
		return bounds;
	};
	bool anyMicromaps = false;
	bool anyMaskMicromaps = false;
	for (uint32_t r = 0; r < static_cast<uint32_t>(refs.size()); ++r)
	{
		const uint32_t prototype = prototypeOfRef[r];
		if (prototype != UINT32_MAX && !leadsGroup[r])
		{
			continue;
		}
		const TLASInstanceRef &ref = refs[r];

		// The scene stores row-vector matrices; DXR wants the 3x4 for column vectors.
		float transform[12];
		Scene::RowMajorToBLASTransform(instances[ref.instance].worldMatrix, transform);

		TLASInstance tlasInstance = {};
		std::memcpy(tlasInstance.transform, transform, sizeof(tlasInstance.transform));
		// A merged group's parts all have this mask.
		tlasInstance.instanceMask = geometryFlags(ref.primitive).instanceMask;
		hasBlendedInstances_ |= tlasInstance.instanceMask == INSTANCE_MASK_BLENDED;
		tlasInstance.hitGroupIndex = 0;
		AccelerationStructureHandle ommBlas;
		bool mask2State;
		if (refLod[r])
		{
			// No BLAS of its own: its geometry's coarsest cluster BLAS by address, then each frame's.
			const uint32_t geometry = lodGeometryOf[ref.primitive];
			tlasInstance.blas = InvalidAccelerationStructureHandle;
			tlasInstance.instanceID = clusterRowBase + clusterLod_.geometries[geometry].firstCluster;
			ommBlas = InvalidAccelerationStructureHandle;
			mask2State = false;
			LodTlasInstance lod = {};
			lod.tlasInstance = static_cast<uint32_t>(tlasInstances.size());
			lod.geometry = geometry;
			lod.dynamicInstance = dynamicOfInstance_[ref.instance];
			lod.mover = UINT32_MAX; // numbered below, once every instance is known
			std::memcpy(lod.transform, tlasInstance.transform, sizeof(lod.transform));
			lod.boundsMin = primitiveBounds_[ref.primitive].first;
			lod.boundsMax = primitiveBounds_[ref.primitive].second;
			lodInstances.push_back(lod);
			lodBlasAddresses.resize(tlasInstances.size() + 1, 0);
			lodBlasAddresses.back() = geometryStreamer_->GetCoarsestBlasAddress(geometry);
		}
		else if (prototype == UINT32_MAX)
		{
			tlasInstance.blas = blases_[ref.primitive];
			tlasInstance.instanceID = ref.primitive;
			ommBlas = ommBlases_[ref.primitive];
			mask2State =
					ommBlas != InvalidAccelerationStructureHandle && geometryFlags(ref.primitive).opacityMicromap2State;
		}
		else
		{
			tlasInstance.blas = prototypeBlases_[prototype];
			tlasInstance.instanceID = prototypeRow[prototype];
			ommBlas = prototypeOmmBlases_[prototype];
			mask2State = prototypeMask2State[prototype] != 0;
		}
		tlasInstances.push_back(tlasInstance);

		if (ommBlas != InvalidAccelerationStructureHandle)
		{
			tlasInstance.blas = ommBlas;
			anyMicromaps = true;
		}
		ommTlasInstances.push_back(tlasInstance);

		if (mask2State)
		{
			tlasInstance.flags = TLASInstanceFlagForceOpacityMicromap2State;
			anyMaskMicromaps = true;
		}
		omm2StateTlasInstances.push_back(tlasInstance);
		tlasRefs.push_back(ref);
		refOfTlasInstance.push_back(r);
		const bool skinnedBlas = prototype == UINT32_MAX && !refLod[r] && primitiveSkinned_[ref.primitive];
		tlasMoving.push_back(dynamicOfInstance_[ref.instance] != UINT32_MAX || skinnedBlas ? 1 : 0);
		tlasBounds.push_back(prototype == UINT32_MAX
									 ? worldBounds(ref.instance, std::span<const uint32_t>(&ref.primitive, 1))
									 : worldBounds(ref.instance, prototypes[prototype]));
	}

	// The counts the UI shows.
	{
		GeometryStats stats;
		std::vector<uint8_t> placed(primitiveDescs.size(), 0);
		for (const TLASInstanceRef &ref: refs)
		{
			stats.instancedTriangles += primitiveDescs[ref.primitive].indexCount / 3;
			placed[ref.primitive] = 1;
		}
		for (size_t p = 0; p < primitiveDescs.size(); ++p)
		{
			if (placed[p])
			{
				++stats.uniquePrimitives;
				stats.uniqueTriangles += primitiveDescs[p].indexCount / 3;
				stats.uniqueVertices += primitiveDescs[p].vertexCount;
			}
		}
		auto built = [](const std::vector<AccelerationStructureHandle> &list)
		{
			return static_cast<uint64_t>(std::count_if(list.begin(),
													   list.end(),
													   [](AccelerationStructureHandle h)
													   { return h != InvalidAccelerationStructureHandle; }));
		};
		stats.primitiveInstances = refs.size();
		stats.tlasInstances = tlasInstances.size();
		stats.blases = built(blases_) + built(prototypeBlases_);
		stats.micromapBlases = built(ommBlases_) + built(prototypeOmmBlases_);
		stats.prototypes = prototypes.size();
		stats.mergedPrimitiveInstances = mergedRefs;
		geometryStats_ = stats;
	}

	if (tlasInstances.empty())
	{
		logw("GPUScene: no instanced geometry, skipping TLAS build");
		return;
	}

	// The tables the hit shaders index by InstanceID() and InstanceIndex(), where merging or the cluster rows changed
	// them.
	lodBlasAddresses.resize(anyLod ? tlasInstances.size() : 0, 0);
	if (!rows.empty())
	{
		const UploadBatchHandle batch = renderContext_->BeginUpload();
		BufferDesc desc = {};
		desc.sizeInBytes = rows.size() * sizeof(PrimitiveGPUDesc);
		desc.structureByteStride = sizeof(PrimitiveGPUDesc);
		desc.debugName = "Scene_TLASPrimitives";
		tlasPrimitiveBuffer_ = renderContext_->CreateBuffer(desc, ResourceViewType::ShaderResource, rows.data(), batch);
		renderContext_->EndUpload(batch);
	}
	if (!prototypes.empty())
	{
		const uint32_t shift = static_cast<uint32_t>(tlasInstances.size());
		std::vector<uint32_t> emitters(shift + emitters_.size(), INVALID_LIGHT_INDEX);
		for (uint32_t i = 0; i < shift; ++i)
		{
			const uint32_t r = refOfTlasInstance[i];
			if (prototypeOfRef[r] == UINT32_MAX && r < emitters_.size() && emitters_[r] != INVALID_LIGHT_INDEX)
			{
				emitters[i] = emitters_[r] + shift;
			}
		}
		std::copy(emitters_.begin(), emitters_.end(), emitters.begin() + shift);

		const UploadBatchHandle batch = renderContext_->BeginUpload();
		BufferDesc desc = {};
		desc.sizeInBytes = emitters.size() * sizeof(uint32_t);
		desc.structureByteStride = sizeof(uint32_t);
		desc.debugName = "Scene_TLASEmitters";
		tlasEmitterBuffer_ =
				renderContext_->CreateBuffer(desc, ResourceViewType::ShaderResource, emitters.data(), batch);
		renderContext_->EndUpload(batch);

		logi("GPUScene: merged {} of {} primitive instance(s) into {} instance(s) of {} prototype(s)",
			 mergedRefs,
			 refs.size(),
			 tlasInstances.size() - (refs.size() - mergedRefs),
			 prototypes.size());
	}

	// Without a mask's micromaps 2-state mode changes nothing, and the micromap TLAS serves for it too.
	frameTlases_.resize(renderContext_->GetFramesInFlight());
	const std::vector<TLASInstance> *kinds[3] = { &tlasInstances,
												  anyMicromaps ? &ommTlasInstances : nullptr,
												  anyMaskMicromaps ? &omm2StateTlasInstances : nullptr };
	partitionedTlas_ = usePartitionedTlas_ && renderContext_->SupportsPartitionedTLAS() &&
					   BuildPartitionedTLASes(tlasRefs, tlasMoving, tlasBounds, kinds, lodBlasAddresses);
	if (!lodInstances.empty() && !partitionedTlas_)
	{
		// Refused: the LOD instances trace their primitives whole, with BLASes made now. The streamer has recorded its
		// first builds, so it stays, idle, until the structures are destroyed.
		logw("GPUScene: cluster LOD needs the partitioned TLASes; tracing full detail");
		std::vector<AccelerationStructureHandle> made;
		for (const LodTlasInstance &lod: lodInstances)
		{
			const uint32_t p = tlasRefs[lod.tlasInstance].primitive;
			if (blases_[p] == InvalidAccelerationStructureHandle)
			{
				blases_[p] = renderContext_->CreateBLAS(geometryOf(p, false));
				made.push_back(blases_[p]);
			}
			for (std::vector<TLASInstance> *list: { &tlasInstances, &ommTlasInstances, &omm2StateTlasInstances })
			{
				(*list)[lod.tlasInstance].blas = blases_[p];
				(*list)[lod.tlasInstance].instanceID = p;
			}
		}
		renderContext_->BuildCompactedBLASes(made);
		builtBlases.insert(builtBlases.end(), made.begin(), made.end());
		lodInstances.clear();
	}
	// Each LOD instance's write among the movers', which are numbered in TLAS instance order.
	if (!lodInstances.empty())
	{
		uint32_t mover = 0;
		size_t next = 0;
		for (uint32_t i = 0; i < static_cast<uint32_t>(tlasMoving.size()) && next < lodInstances.size(); ++i)
		{
			if (lodInstances[next].tlasInstance == i)
			{
				lodInstances[next].mover = tlasMoving[i] != 0 ? mover : UINT32_MAX;
				++next;
			}
			mover += tlasMoving[i] != 0 ? 1 : 0;
		}
	}
	for (FrameTLASes &frame: frameTlases_)
	{
		if (!partitionedTlas_)
		{
			frame.tlas = renderContext_->CreateTLAS(tlasInstances);
			renderContext_->BuildAccelerationStructure(frame.tlas);
			if (anyMicromaps)
			{
				frame.ommTlas = renderContext_->CreateTLAS(ommTlasInstances);
				renderContext_->BuildAccelerationStructure(frame.ommTlas);
			}
			if (anyMaskMicromaps)
			{
				frame.omm2StateTlas = renderContext_->CreateTLAS(omm2StateTlasInstances);
				renderContext_->BuildAccelerationStructure(frame.omm2StateTlas);
			}
		}
		frame.poseGeneration = dynamicPoseGeneration_;
		// The skinned BLASes were built above from the vertex buffer, which holds the last uploaded pose (the staged
		// vertices before the first).
		frame.skinGeneration = skinUploadGeneration_;
	}
	tlasInstancesGeneration_ = dynamicPoseGeneration_;
	tlasRefs_ = std::move(tlasRefs);
	tlasInstances_ = std::move(tlasInstances);
	ommTlasInstances_ = anyMicromaps ? std::move(ommTlasInstances) : std::vector<TLASInstance>();
	omm2StateTlasInstances_ = anyMaskMicromaps ? std::move(omm2StateTlasInstances) : std::vector<TLASInstance>();
	dynamicTlasInstances_.clear();
	// Per dynamic TLAS instance, its TLAS instance and its dynamic instance.
	std::vector<uint32_t> previousTransformMap;
	for (uint32_t i = 0; i < static_cast<uint32_t>(tlasRefs_.size()); ++i)
	{
		if (dynamicOfInstance_[tlasRefs_[i].instance] != UINT32_MAX)
		{
			dynamicTlasInstances_.push_back(i);
			previousTransformMap.push_back(i);
			previousTransformMap.push_back(dynamicOfInstance_[tlasRefs_[i].instance]);
		}
	}

	// Every TLAS instance starts where it is, and the GPU's copy of the pose holds where the dynamic instances are.
	std::vector<float> transforms;
	transforms.reserve(std::max<size_t>(tlasInstances_.size(), 1) * 12);
	for (const TLASInstance &instance: tlasInstances_)
	{
		const float *transform = &instance.transform[0][0];
		transforms.insert(transforms.end(), transform, transform + 12);
	}
	transforms.resize(std::max<size_t>(transforms.size(), 12), 0.0f);
	const UploadBatchHandle transformBatch = renderContext_->BeginUpload();
	BufferDesc transformDesc = {};
	transformDesc.sizeInBytes = transforms.size() * sizeof(float);
	transformDesc.structureByteStride = 4 * sizeof(float);
	transformDesc.debugName = "Scene_PreviousTransforms";
	// CopyPreviousTransforms writes it: without the usage flag its UAV is invalid, which removes the device.
	transformDesc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	previousTransforms_ = renderContext_->CreateBuffer(
			transformDesc, ResourceViewType::UnorderedAccess, transforms.data(), transformBatch);
	if (!dynamicTlasInstances_.empty())
	{
		std::vector<float> pose(dynamicInstances_.size() * 12);
		for (size_t d = 0; d < dynamicInstances_.size(); ++d)
		{
			Scene::RowMajorToBLASTransform(instances[dynamicInstances_[d]].worldMatrix, &pose[d * 12]);
		}
		BufferDesc poseDesc = {};
		poseDesc.sizeInBytes = pose.size() * sizeof(float);
		poseDesc.structureByteStride = 4 * sizeof(float);
		poseDesc.debugName = "Scene_DynamicTransforms";
		dynamicTransforms_ =
				renderContext_->CreateBuffer(poseDesc, ResourceViewType::ShaderResource, pose.data(), transformBatch);
		BufferDesc mapDesc = {};
		mapDesc.sizeInBytes = previousTransformMap.size() * sizeof(uint32_t);
		mapDesc.structureByteStride = 2 * sizeof(uint32_t);
		mapDesc.debugName = "Scene_PreviousTransformMap";
		previousTransformMap_ = renderContext_->CreateBuffer(
				mapDesc, ResourceViewType::ShaderResource, previousTransformMap.data(), transformBatch);
	}
	renderContext_->EndUpload(transformBatch);
	gpuTransformsPose_ = dynamicPoseGeneration_;
	previousTransformsPose_ = dynamicPoseGeneration_;
	lodClustered_ = !lodInstances.empty();
	if (lodClustered_)
	{
		CreateClusterLodState(lodInstances);
	}
	renderContext_->UAVBarrierForAccelerationStructures();
	for (FrameTLASes &frame: frameTlases_)
	{
		frame.tlasSRV = renderContext_->GetAccelerationStructureSRV(frame.tlas);
		if (anyMicromaps)
		{
			frame.ommTlasSRV = renderContext_->GetAccelerationStructureSRV(frame.ommTlas);
		}

		if (anyMaskMicromaps)
		{
			frame.omm2StateTlasSRV = renderContext_->GetAccelerationStructureSRV(frame.omm2StateTlas);
		}
	}

	logi("GPUScene: built {} BLAS(es) ({} with opacity micromaps) and {} {}TLAS(es) per frame in flight with {} "
		 "instance(s)",
		 builtBlases.size(),
		 std::count_if(ommBlases_.begin(),
					   ommBlases_.end(),
					   [](AccelerationStructureHandle h) { return h != InvalidAccelerationStructureHandle; }) +
				 std::count_if(prototypeOmmBlases_.begin(),
							   prototypeOmmBlases_.end(),
							   [](AccelerationStructureHandle h) { return h != InvalidAccelerationStructureHandle; }),
		 1 + (anyMicromaps ? 1 : 0) + (anyMaskMicromaps ? 1 : 0),
		 partitionedTlas_ ? "partitioned " : "",
		 tlasInstances_.size());
}

bool RenderGPUScene::BuildPartitionedTLASes(std::span<const TLASInstanceRef> tlasRefs,
											std::span<const uint8_t> moving,
											std::span<const TLASInstanceBounds> bounds,
											const std::vector<TLASInstance> *kinds[3],
											std::span<const uint64_t> blasAddresses)
{
	const auto start = std::chrono::steady_clock::now();
	const uint32_t n = static_cast<uint32_t>(tlasRefs.size());

	// The scene's extent, for the instances too large for a partition, and each instance's centre.
	float3 sceneLo = { FLT_MAX, FLT_MAX, FLT_MAX };
	float3 sceneHi = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
	std::vector<float3> centres(n);
	for (uint32_t i = 0; i < n; ++i)
	{
		const TLASInstanceBounds &b = bounds[i];
		sceneLo = { std::min(sceneLo.x, b.lo.x), std::min(sceneLo.y, b.lo.y), std::min(sceneLo.z, b.lo.z) };
		sceneHi = { std::max(sceneHi.x, b.hi.x), std::max(sceneHi.y, b.hi.y), std::max(sceneHi.z, b.hi.z) };
		centres[i] = { 0.5f * (b.lo.x + b.hi.x), 0.5f * (b.lo.y + b.hi.y), 0.5f * (b.lo.z + b.hi.z) };
	}
	auto diagonal = [](const float3 &lo, const float3 &hi)
	{
		const float3 d = { hi.x - lo.x, hi.y - lo.y, hi.z - lo.z };
		return std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
	};
	const float largeExtent = kPtlasGlobalExtentShare * diagonal(sceneLo, sceneHi);

	// Still instances in spatial partitions; the moving ones in partitions of their own after them, so that a new
	// pose rebuilds no still partition; the few very large still ones, and the movers when there are few, global.
	std::vector<uint32_t> movers;
	for (uint32_t i = 0; i < n; ++i)
	{
		if (moving[i] != 0)
		{
			movers.push_back(i);
		}
	}
	const bool moversGlobal = movers.size() <= kPtlasGlobalMovers;
	std::vector<uint32_t> partitionOf(n, PartitionedTLASGlobalPartition);
	std::vector<uint32_t> still;
	std::vector<uint32_t> movingSplit;
	uint32_t globalCount = 0;
	for (uint32_t i = 0; i < n; ++i)
	{
		if (moving[i] != 0)
		{
			if (moversGlobal)
			{
				++globalCount;
			}
			else
			{
				movingSplit.push_back(i);
			}
		}
		else if (diagonal(bounds[i].lo, bounds[i].hi) > largeExtent)
		{
			++globalCount;
		}
		else
		{
			still.push_back(i);
		}
	}
	const uint32_t leafSize = std::max(
			kPtlasLeafSize, static_cast<uint32_t>((2ull * n + kPtlasMaxPartitions - 1) / kPtlasMaxPartitions));
	uint32_t largest = 0;
	const uint32_t stillPartitions = SplitIntoPartitions(still, centres, leafSize, 0, partitionOf, largest);
	const uint32_t movingPartitions =
			SplitIntoPartitions(movingSplit, centres, leafSize, stillPartitions, partitionOf, largest);

	PartitionedTLASDesc desc;
	desc.instanceCount = n;
	desc.partitionCount = std::max(stillPartitions + movingPartitions, 1u);
	desc.maxInstancesPerPartition = std::max(largest, 1u);
	desc.maxInstancesInGlobalPartition = std::max(globalCount, 1u);

	// Per TLAS kind, its partitioned TLAS for each frame in flight, and its movers' writes, shared with an earlier
	// kind whose writes are the same bytes (they differ only where a BLAS or the 2-state flag does).
	const uint32_t frames = static_cast<uint32_t>(frameTlases_.size());
	const uint32_t moverCount = static_cast<uint32_t>(movers.size());
	const size_t regionBytes = static_cast<size_t>(moverCount) * PartitionedTLASWriteStride;
	std::vector<std::byte> writes;
	std::vector<PartitionedTLASInstance> list(n);
	std::vector<PartitionedTLASInstance> moverList(moverCount);
	uint32_t regionCount = 0;
	bool recorded = false;
	try
	{
		for (uint32_t k = 0; k < 3; ++k)
		{
			if (kinds[k] == nullptr)
			{
				continue;
			}
			for (uint32_t i = 0; i < n; ++i)
			{
				const TLASInstance &source = (*kinds[k])[i];
				PartitionedTLASInstance &instance = list[i];
				instance.blas = source.blas;
				std::memcpy(instance.transform, source.transform, sizeof(instance.transform));
				instance.instanceID = source.instanceID;
				instance.instanceMask = source.instanceMask;
				instance.hitGroupIndex = source.hitGroupIndex;
				instance.flags = source.flags;
				instance.instanceIndex = i;
				instance.partition = partitionOf[i];
				instance.blasAddress = i < blasAddresses.size() ? blasAddresses[i] : 0;
				instance.explicitBounds = instance.blasAddress != 0;
				if (instance.explicitBounds)
				{
					// A little larger than the bounds, which the build's own transform of the vertices may round past.
					const TLASInstanceBounds &b = bounds[i];
					const float pad = 1.0e-5f * diagonal(b.lo, b.hi) + 1.0e-6f;
					const float lo[3] = { b.lo.x, b.lo.y, b.lo.z };
					const float hi[3] = { b.hi.x, b.hi.y, b.hi.z };
					for (uint32_t a = 0; a < 3; ++a)
					{
						const float slack = pad + 1.0e-6f * std::max(std::abs(lo[a]), std::abs(hi[a]));
						instance.boundsMin[a] = lo[a] - slack;
						instance.boundsMax[a] = hi[a] + slack;
					}
				}
			}
			const std::vector<AccelerationStructureHandle> handles =
					renderContext_->CreatePartitionedTLASes(desc, list, frames);
			recorded = true;
			for (uint32_t f = 0; f < frames; ++f)
			{
				FrameTLASes &frame = frameTlases_[f];
				(k == 0 ? frame.tlas : (k == 1 ? frame.ommTlas : frame.omm2StateTlas)) = handles[f];
			}

			if (moverCount == 0)
			{
				continue;
			}
			for (uint32_t m = 0; m < moverCount; ++m)
			{
				moverList[m] = list[movers[m]];
			}
			std::vector<std::byte> region(regionBytes);
			renderContext_->EncodePartitionedTLASWrites(moverList, region);
			uint32_t match = 0;
			while (match < regionCount &&
				   std::memcmp(writes.data() + match * regionBytes, region.data(), regionBytes) != 0)
			{
				++match;
			}
			if (match == regionCount)
			{
				writes.insert(writes.end(), region.begin(), region.end());
				++regionCount;
			}
			ptlasRegionOfKind_[k] = match;
		}
	}
	catch (const std::exception &e)
	{
		// Before any build was recorded, nothing is left to undo and the ordinary TLASes stand in. After, the
		// recorded builds still need what they write, so it is fatal.
		if (recorded)
		{
			throw;
		}
		logw("GPUScene: partitioned TLASes refused ({}); building ordinary TLASes", e.what());
		return false;
	}

	if (moverCount > 0)
	{
		std::vector<uint32_t> moverDynamics(moverCount);
		for (uint32_t m = 0; m < moverCount; ++m)
		{
			moverDynamics[m] = dynamicOfInstance_[tlasRefs[movers[m]].instance];
			ptlasMoversMove_ |= moverDynamics[m] != UINT32_MAX;
		}
		const UploadBatchHandle batch = renderContext_->BeginUpload();
		BufferDesc desc = {};
		desc.sizeInBytes = writes.size();
		desc.structureByteStride = sizeof(uint32_t);
		desc.debugName = "Scene_PTLASWrites";
		// WritePartitionedTLASTransforms writes it: without the usage flag its UAV is invalid, which removes the
		// device.
		desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
		ptlasWrites_ = renderContext_->CreateBuffer(desc, ResourceViewType::UnorderedAccess, writes.data(), batch);
		desc.sizeInBytes = moverDynamics.size() * sizeof(uint32_t);
		desc.usageFlags = ResourceUsageFlags::None;
		desc.debugName = "Scene_PTLASMovers";
		ptlasMovers_ = renderContext_->CreateBuffer(desc, ResourceViewType::ShaderResource, moverDynamics.data(), batch);
		renderContext_->EndUpload(batch);
	}
	ptlasMoverCount_ = moverCount;
	ptlasRegionCount_ = regionCount;

	geometryStats_.stillPartitions = stillPartitions;
	geometryStats_.movingPartitions = movingPartitions;
	geometryStats_.globalInstances = globalCount;
	geometryStats_.movingInstances = moverCount;
	geometryStats_.largestPartition = largest;
	logi("GPUScene: partitioned TLAS over {} instance(s): {} still and {} moving partition(s) of up to {} instance(s), "
		 "{} in the global partition, {} mover(s) in {} write region(s), {:.1f} ms",
		 n,
		 stillPartitions,
		 movingPartitions,
		 largest,
		 globalCount,
		 moverCount,
		 regionCount,
		 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
	return true;
}

void RenderGPUScene::AddPartitionedTLASPasses(FrameGraph &frame, bool rebuild, bool rebuildSkins, bool skinned)
{
	const FrameTLASes target = frameTlases_[tlasFrame_];
	const uint32_t moverCount = ptlasMoverCount_;

	// The dynamic movers' transforms of this pose, from the GPU's copy of it (AddPoseUploadPasses), into their writes.
	// The pass is there every frame, writing only when this set is built again.
	if (ptlasMoversMove_)
	{
		const bool writeTransforms = rebuild;
		PtlasWriteConstants constants = {};
		constants.moverCount = moverCount;
		constants.regionCount = ptlasRegionCount_;
		constants.regionWords = moverCount * PTLAS_WRITE_WORDS;
		constants.moversHandle = frame.DescriptorIndex(ptlasMovers_);
		constants.transformsHandle = frame.DescriptorIndex(dynamicTransforms_);
		constants.writesHandle = frame.DescriptorIndex(ptlasWrites_);
		const PipelineHandle pipeline = ptlasWritesPipeline_;
		rg::Pass writes = rg::Pass::Compute("Scene/PTLAS writes");
		frame.UseBuffer(writes, dynamicTransforms_, "Scene_DynamicTransforms", rg::Access::ComputeShaderRead);
		// Read-modify-write: only the transforms change, the rest of each write stays as it was made at load.
		frame.UseBuffer(writes, ptlasWrites_, "Scene_PTLASWrites", rg::Access::ComputeShaderReadWrite);
		frame.AddPass(std::move(writes.Executes(
				[pipeline, constants, writeTransforms](rg::PassContext &ctx)
				{
					if (!writeTransforms)
					{
						return;
					}
					ctx.rc.SetComputePipeline(pipeline);
					ctx.rc.SetCompute32BitConstants(&constants, sizeof(constants) / sizeof(uint32_t));
					ctx.rc.Dispatch((constants.moverCount + PTLAS_WRITES_GROUP_SIZE - 1) / PTLAS_WRITES_GROUP_SIZE, 1, 1);
				})));
	}

	// The LOD selection, after the movers' transforms, which it patches the LOD movers' writes beside.
	const bool lod = lodActive_;
	if (lod)
	{
		AddClusterLodPasses(frame);
	}

	// Each partitioned TLAS of the set rebuilds, in place, only the partitions the movers are in.
	rg::Pass pass = rg::Pass::Compute("Scene/TLAS update");
	const rg::Access build = rg::Access::AccelerationStructureBuildWrite;
	frame.UseBuffer(pass, target.tlasSRV, "Scene_TLAS", build);
	if (target.ommTlas != InvalidAccelerationStructureHandle)
	{
		frame.UseBuffer(pass, target.ommTlasSRV, "Scene_TLAS_OMM", build);
	}
	if (target.omm2StateTlas != InvalidAccelerationStructureHandle)
	{
		frame.UseBuffer(pass, target.omm2StateTlasSRV, "Scene_TLAS_OMM2State", build);
	}
	if (moverCount > 0)
	{
		frame.UseBuffer(pass, ptlasWrites_, "Scene_PTLASWrites", rg::Access::AccelerationStructureBuildInput);
	}
	if (skinned)
	{
		frame.UseBuffer(pass, vertexBuffer_, "Scene_Vertices", rg::Access::AccelerationStructureBuildInput);
	}
	if (lod)
	{
		UseClusterLodUpdate(pass, frame);
	}

	uint64_t regionOffsets[3] = {};
	for (uint32_t k = 0; k < 3; ++k)
	{
		regionOffsets[k] = static_cast<uint64_t>(ptlasRegionOfKind_[k]) * moverCount * PartitionedTLASWriteStride;
	}
	const ResourceHandle writes = ptlasWrites_;
	frame.AddPass(std::move(pass.Executes(
			[this, target, rebuild, rebuildSkins, writes, moverCount, regionOffsets, lod](rg::PassContext &ctx)
			{
				if (rebuildSkins)
				{
					// In place, over the vertices the copy pass just wrote, then done before the TLASes read them.
					for (AccelerationStructureHandle blas: skinnedBlases_)
					{
						ctx.rc.BuildAccelerationStructure(blas);
					}
					ctx.rc.UAVBarrierForAccelerationStructures();
				}
				const AccelerationStructureHandle tlases[3] = { target.tlas, target.ommTlas, target.omm2StateTlas };
				const bool write = rebuild && moverCount > 0;
				if (write)
				{
					for (uint32_t k = 0; k < 3; ++k)
					{
						if (tlases[k] != InvalidAccelerationStructureHandle)
						{
							ctx.rc.UpdatePartitionedTLAS(tlases[k], writes, regionOffsets[k], moverCount);
						}
					}
				}
				if (lod)
				{
					// The LOD instances' new BLASes, a separate operation on each TLAS after the writes.
					if (write)
					{
						ctx.rc.UAVBarrierForAccelerationStructures();
					}
					ApplyClusterLodUpdate(ctx.rc, tlases);
				}
			})));
}

void RenderGPUScene::AddPoseUploadPasses(FrameGraph &frame)
{
	// Last frame's pose, which the GPU's copy holds until this frame's replaces it, to the dynamic TLAS instances' rows
	// of the previous transforms; only while they do not hold it already, as when the animation is paused. Both passes
	// are there every frame, so that pausing does not change the graph.
	const bool copyPrevious = previousTransformsPose_ != gpuTransformsPose_;
	previousTransformsPose_ = gpuTransformsPose_;
	PreviousTransformConstants previous = {};
	previous.count = static_cast<uint32_t>(dynamicTlasInstances_.size());
	previous.mapHandle = frame.DescriptorIndex(previousTransformMap_);
	previous.transformsHandle = frame.DescriptorIndex(dynamicTransforms_);
	previous.previousHandle = frame.DescriptorIndex(previousTransforms_);
	const PipelineHandle previousPipeline = previousTransformsPipeline_;
	rg::Pass previousPass = rg::Pass::Compute("Scene/Previous transforms");
	frame.UseBuffer(previousPass, dynamicTransforms_, "Scene_DynamicTransforms", rg::Access::ComputeShaderRead);
	frame.UseBuffer(previousPass, previousTransforms_, "Scene_PreviousTransforms", rg::Access::ComputeShaderReadWrite);
	frame.AddPass(std::move(previousPass.Executes(
			[previousPipeline, previous, copyPrevious](rg::PassContext &ctx)
			{
				if (!copyPrevious)
				{
					return;
				}
				ctx.rc.SetComputePipeline(previousPipeline);
				ctx.rc.SetCompute32BitConstants(&previous, sizeof(previous) / sizeof(uint32_t));
				ctx.rc.Dispatch((previous.count + PREVIOUS_TRANSFORMS_GROUP_SIZE - 1) / PREVIOUS_TRANSFORMS_GROUP_SIZE, 1, 1);
			})));

	// A new pose into this frame's upload, which BeginFrame has waited for the last reader of, then into the GPU's
	// copy. Made in parallel tasks, as there may be millions of dynamic instances.
	const size_t count = dynamicInstances_.size();
	const uint64_t bytes = count * 12 * sizeof(float);
	poseUploads_.resize(renderContext_->GetFramesInFlight(), InvalidResourceHandle);
	ResourceHandle &upload = poseUploads_[renderContext_->GetCurrentFrameIndex()];
	if (upload == InvalidResourceHandle)
	{
		BufferDesc desc = {};
		desc.sizeInBytes = bytes;
		desc.structureByteStride = 4 * sizeof(float);
		desc.debugName = "Scene_PoseUpload";
		upload = renderContext_->CreateUploadBuffer(desc, ResourceViewType::ShaderResource);
	}
	const bool newPose = gpuTransformsPose_ != dynamicPoseGeneration_;
	if (newPose)
	{
		CPU_SCOPE("Pose upload");
		gpuTransformsPose_ = dynamicPoseGeneration_;
		poseStaging_.resize(count * 12);
		ParallelRanges(count,
					   kInstancesPerTask,
					   [&](size_t begin, size_t end)
					   {
						   for (size_t d = begin; d < end; ++d)
						   {
							   Scene::RowMajorToBLASTransform(instances[dynamicInstances_[d]].worldMatrix,
															  &poseStaging_[d * 12]);
						   }
					   });
		renderContext_->UpdateUploadBuffer(upload, poseStaging_.data(), 0, bytes);
	}
	rg::Pass copy = rg::Pass::Copy("Scene/Pose upload");
	frame.UseBuffer(copy, dynamicTransforms_, "Scene_DynamicTransforms", rg::Access::CopyDest);
	const ResourceHandle source = upload;
	const ResourceHandle target = dynamicTransforms_;
	frame.AddPass(std::move(copy.Executes(
			[source, target, bytes, newPose](rg::PassContext &ctx)
			{
				if (newPose)
				{
					ctx.rc.CopyBufferRegion(target, 0, source, 0, bytes);
				}
			})));
}

void RenderGPUScene::AddAccelerationStructurePasses(FrameGraph &frame)
{
	if (frameTlases_.empty())
	{
		return;
	}

	// The skinned vertices' last frame positions go to this frame's buffer.
	previousTransformFrame_ = renderContext_->GetCurrentFrameIndex();

	// This frame traces its own set, which only needs building again if the instances moved since it was
	// last built, possibly in a frame that traced another set.
	tlasFrame_ = renderContext_->GetCurrentFrameIndex();
	tlasFramesUpdated_ = std::min(tlasFramesUpdated_ + 1, 2u);
	FrameTLASes &tlases = frameTlases_[tlasFrame_];
	// With dynamic instances the pass is there every frame, building only when the pose changed, so that pausing or
	// moving does not change the graph. A static scene's TLASes only change for its LOD instances.
	if (dynamicTlasInstances_.empty())
	{
		if (lodActive_)
		{
			AddClusterLodPasses(frame);
			rg::Pass pass = rg::Pass::Compute("Scene/TLAS update");
			const rg::Access build = rg::Access::AccelerationStructureBuildWrite;
			frame.UseBuffer(pass, tlases.tlasSRV, "Scene_TLAS", build);
			if (tlases.ommTlas != InvalidAccelerationStructureHandle)
			{
				frame.UseBuffer(pass, tlases.ommTlasSRV, "Scene_TLAS_OMM", build);
			}
			if (tlases.omm2StateTlas != InvalidAccelerationStructureHandle)
			{
				frame.UseBuffer(pass, tlases.omm2StateTlasSRV, "Scene_TLAS_OMM2State", build);
			}
			UseClusterLodUpdate(pass, frame);
			const FrameTLASes target = tlases;
			frame.AddPass(std::move(pass.Executes(
					[this, target](rg::PassContext &ctx)
					{
						const AccelerationStructureHandle structures[3] = { target.tlas, target.ommTlas,
																			target.omm2StateTlas };
						ApplyClusterLodUpdate(ctx.rc, structures);
					})));
		}
		return;
	}
	AddPoseUploadPasses(frame);
	// A new pose of the skinned vertices goes to the vertex buffer, from this frame's upload buffer, which BeginFrame
	// has waited for the last reader of. Like the TLAS update, the copy pass is there every frame, copying only for a
	// new pose.
	const bool skinned = !skinnedBlases_.empty();
	const bool rebuildSkins = skinned && skinUploadGeneration_ != skinPoseGeneration_;
	if (skinned)
	{
		const uint64_t bytes = skinnedVertices_.size() * sizeof(GpuVertex);
		skinUploads_.resize(renderContext_->GetFramesInFlight(), InvalidResourceHandle);
		ResourceHandle &upload = skinUploads_[renderContext_->GetCurrentFrameIndex()];
		if (upload == InvalidResourceHandle)
		{
			BufferDesc desc = {};
			desc.sizeInBytes = bytes;
			desc.structureByteStride = sizeof(GpuVertex);
			desc.debugName = "Scene_SkinnedVertexUpload";
			upload = renderContext_->CreateUploadBuffer(desc, ResourceViewType::ShaderResource);
		}
		if (rebuildSkins)
		{
			renderContext_->UpdateUploadBuffer(upload, skinnedVertices_.data(), 0, bytes);
			skinUploadGeneration_ = skinPoseGeneration_;
		}

		// The motion vectors' last frame positions, like the transforms above: what the last frame traced goes to this
		// frame's buffer, then this frame's pose becomes the last frame. The first frame has no last frame, so it has
		// no motion.
		const size_t vertexCount = skinnedVertices_.size();
		if (skinnedPrimitiveBases_ == InvalidResourceHandle)
		{
			std::vector<uint32_t> bases(primitiveDescs.size(), 0);
			for (const Animation::SkinnedPrimitive &primitive: skinnedPrimitives_)
			{
				bases[primitive.primitive] = primitive.firstVertex + 1;
			}
			
			BufferDesc desc = {};
			desc.sizeInBytes = bases.size() * sizeof(uint32_t);
			desc.structureByteStride = sizeof(uint32_t);
			desc.debugName = "Scene_SkinnedPrimitiveBases";
			skinnedPrimitiveBases_ = renderContext_->CreateUploadBuffer(desc, ResourceViewType::ShaderResource, bases.data());
		}
		previousSkinnedPositions_.resize(renderContext_->GetFramesInFlight(), InvalidResourceHandle);
		ResourceHandle &previousPositions = previousSkinnedPositions_[previousTransformFrame_];
		if (previousPositions == InvalidResourceHandle)
		{
			BufferDesc desc = {};
			desc.sizeInBytes = vertexCount * sizeof(float4);
			desc.structureByteStride = sizeof(float4);
			desc.debugName = "Scene_PreviousSkinnedPositions";
			previousPositions = renderContext_->CreateUploadBuffer(desc, ResourceViewType::ShaderResource);
		}
		skinnedLastFramePositions_.resize(vertexCount);
		auto takeCurrentPositions = [&]
		{
			for (size_t v = 0; v < vertexCount; ++v)
			{
				const float3 &p = skinnedVertices_[v].position;
				skinnedLastFramePositions_[v] = float4(p.x, p.y, p.z, 1.0f);
			}
		};
		if (!skinnedLastFrameValid_)
		{
			takeCurrentPositions();
			skinnedLastFrameValid_ = true;
		}
		renderContext_->UpdateUploadBuffer(
				previousPositions, skinnedLastFramePositions_.data(), 0, vertexCount * sizeof(float4));
		takeCurrentPositions();

		rg::Pass copy = rg::Pass::Copy("Scene/Skinned vertices");
		frame.UseBuffer(copy, vertexBuffer_, "Scene_Vertices", rg::Access::CopyDest);
		const ResourceHandle source = upload;
		frame.AddPass(std::move(copy.Executes(
				[this, source, rebuildSkins](rg::PassContext &ctx)
				{
					if (!rebuildSkins)
					{
						return;
					}

					for (const Animation::SkinnedPrimitive &primitive: skinnedPrimitives_)
					{
						const PrimitiveGPUDesc &desc = primitiveDescs[primitive.primitive];
						ctx.rc.CopyBufferRegion(vertexBuffer_,
												static_cast<uint64_t>(desc.vertexOffset) * sizeof(GpuVertex),
												source,
												static_cast<uint64_t>(primitive.firstVertex) * sizeof(GpuVertex),
												static_cast<uint64_t>(primitive.vertexCount) * sizeof(GpuVertex));
					}

				})));
	}

	// The skinned BLASes are shared by every set, and a TLAS keeps their bounds, so a set built over an older pose of
	// them is built again too.
	const bool rebuild =
			tlases.poseGeneration != dynamicPoseGeneration_ || tlases.skinGeneration != skinUploadGeneration_;
	tlases.poseGeneration = dynamicPoseGeneration_;
	tlases.skinGeneration = skinUploadGeneration_;

	if (partitionedTlas_)
	{
		AddPartitionedTLASPasses(frame, rebuild, rebuildSkins, skinned);
		return;
	}

	if (rebuild && tlasInstancesGeneration_ != dynamicPoseGeneration_)
	{
		tlasInstancesGeneration_ = dynamicPoseGeneration_;
		for (uint32_t i: dynamicTlasInstances_)
		{
			const uint32_t instance = tlasRefs_[i].instance;
			float transform[12];
			Scene::RowMajorToBLASTransform(instances[instance].worldMatrix, transform);
			std::memcpy(tlasInstances_[i].transform, transform, sizeof(tlasInstances_[i].transform));
			if (!ommTlasInstances_.empty())
			{
				std::memcpy(ommTlasInstances_[i].transform, transform, sizeof(ommTlasInstances_[i].transform));
			}

			if (!omm2StateTlasInstances_.empty())
			{
				std::memcpy(omm2StateTlasInstances_[i].transform,
							transform,
							sizeof(omm2StateTlasInstances_[i].transform));
			}
		}
	}

	// The instance lists hold this pose until the callback runs: only the next frame's record changes them.
	rg::Pass pass = rg::Pass::Compute("Scene/TLAS update");
	const rg::Access build = rg::Access::AccelerationStructureBuildWrite;
	frame.UseBuffer(pass, tlases.tlasSRV, "Scene_TLAS", build);
	if (tlases.ommTlas != InvalidAccelerationStructureHandle)
	{
		frame.UseBuffer(pass, tlases.ommTlasSRV, "Scene_TLAS_OMM", build);
	}

	if (tlases.omm2StateTlas != InvalidAccelerationStructureHandle)
	{
		frame.UseBuffer(pass, tlases.omm2StateTlasSRV, "Scene_TLAS_OMM2State", build);
	}
	
	if (skinned)
	{
		frame.UseBuffer(pass, vertexBuffer_, "Scene_Vertices", rg::Access::AccelerationStructureBuildInput);
	}

	const FrameTLASes target = tlases;
	frame.AddPass(std::move(pass.Executes(
			[this, target, rebuild, rebuildSkins](rg::PassContext &ctx)
			{
				if (rebuildSkins)
				{
					// In place, over the vertices the copy pass just wrote, then done before the TLASes read them.
					for (AccelerationStructureHandle blas: skinnedBlases_)
					{
						ctx.rc.BuildAccelerationStructure(blas);
					}
					ctx.rc.UAVBarrierForAccelerationStructures();
				}
				if (!rebuild)
				{
					return;
				}
				ctx.rc.UpdateTLAS(target.tlas, tlasInstances_);
				if (target.ommTlas != InvalidAccelerationStructureHandle)
				{
					ctx.rc.UpdateTLAS(target.ommTlas, ommTlasInstances_);
				}
				if (target.omm2StateTlas != InvalidAccelerationStructureHandle)
				{
					ctx.rc.UpdateTLAS(target.omm2StateTlas, omm2StateTlasInstances_);
				}
			})));
}
