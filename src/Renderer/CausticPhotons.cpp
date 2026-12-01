#include "CausticPhotons.h"

#include "FrameGraph.h"
#include "RenderSettings.h"

#include <algorithm>
#include <cfloat>
#include <math.h>
#include <stdexcept>

#undef min
#undef max

namespace
{
	static_assert(sizeof(GpuPhotonRecord) == 48, "GpuPhotonRecord must match the HLSL structured buffer layout");
	static_assert(PHOTON_MAP_BLOCKS == PHOTON_MAP_BLOCK,
				  "ScanPhotonTotals scans the blocks in one group of a block's size");
} // namespace

CausticPhotons::CausticPhotons(RenderContext *renderContext,
							   const RenderGPUScene &scene,
							   const RenderSettings &settings) :
	renderContext_(renderContext), scene_(scene), settings_(settings)
{
	const char *entries[PassCount] = { "UpdatePhotonMap",
									   "ScanPhotonBlocks",
									   "ScanPhotonTotals",
									   "SplatPhotons",
									   "CompositeCaustics" };
	for (uint32_t pass = 0; pass < PassCount; ++pass)
	{
		pipelines_[pass] = renderContext->CreateComputePipeline(PATHTRACER_SHADER_DIR "PhotonMap.slang", entries[pass]);
		if (pipelines_[pass] == InvalidPipelineHandle)
		{
			throw std::runtime_error("Failed to create the photon map pipelines (see the shader log above).");
		}
	}
	BufferDesc rectDesc = {};
	rectDesc.sizeInBytes = PHOTON_MAX_RECTS * sizeof(GpuPhotonRect);
	rectDesc.structureByteStride = sizeof(GpuPhotonRect);
	rectDesc.debugName = "PathTracer_PhotonRects";
	rects_.resize(renderContext->GetFramesInFlight());
	for (ResourceHandle &rects: rects_)
	{
		rects = renderContext->CreateUploadBuffer(rectDesc, ResourceViewType::ShaderResource);
	}
}

CausticPhotons::~CausticPhotons()
{
	for (ResourceHandle buffer: { density_[0], density_[1], blockPrefix_, feedback_, coverage_, coverageSums_ })
	{
		if (buffer != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(buffer);
		}
	}
	for (ResourceHandle rects: rects_)
	{
		renderContext_->DestroyResource(rects);
	}
}

void CausticPhotons::Prepare(FrameConstants &constants, bool sunActive, float sunAngularRadius, uint width, uint height)
{
	width_ = width;
	height_ = height;
	PrepareMap(constants, sunActive, sunAngularRadius);
	active_ = constants.photons.enabled != 0;
	inGraph_ = settings_.photons.enabled && feedback_ != InvalidResourceHandle;
	traceRows_ = (constants.photons.photonCount + PHOTON_DISPATCH_WIDTH - 1) / PHOTON_DISPATCH_WIDTH;
	passConstants_ = active_ ? PassConstantsForFrame() : PhotonPassConstants{};
	// A map that photons skipped a frame of starts over.
	mapValid_ = active_;
}

void CausticPhotons::CreateBuffers()
{
	if (feedback_ != InvalidResourceHandle)
	{
		return;
	}
	std::vector<uint8_t> zeros(static_cast<size_t>(PHOTON_MAP_TEXELS) * 4 * sizeof(uint32_t), 0);
	const UploadBatchHandle batch = renderContext_->BeginUpload();
	auto create = [&](uint64_t count, uint32_t stride, const char *debugName, bool zeroed)
	{
		BufferDesc desc = {};
		desc.sizeInBytes = count * stride;
		desc.structureByteStride = stride;
		desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
		desc.debugName = debugName;
		return zeroed ? renderContext_->CreateBuffer(desc, ResourceViewType::UnorderedAccess, zeros.data(), batch)
					  : renderContext_->CreateBuffer(desc, ResourceViewType::UnorderedAccess);
	};
	density_[0] = create(PHOTON_MAP_TEXELS, sizeof(float), "PathTracer_PhotonDensity0", true);
	density_[1] = create(PHOTON_MAP_TEXELS, sizeof(float), "PathTracer_PhotonDensity1", true);
	blockPrefix_ = create(PHOTON_MAP_BLOCKS + 1, sizeof(float), "PathTracer_PhotonBlockPrefix", true);
	feedback_ = create(PHOTON_MAP_TEXELS, 4 * sizeof(uint32_t), "PathTracer_PhotonFeedback", true);
	coverage_ = create(PHOTON_MAP_TEXELS, 2 * sizeof(float), "PathTracer_PhotonCoverage", true);
	coverageSums_ = create(4, sizeof(uint32_t), "PathTracer_PhotonCoverageSums", true);
	renderContext_->EndUpload(batch);
	mapValid_ = false;
}

void CausticPhotons::PrepareMap(FrameConstants &constants, bool sunActive, float sunAngularRadius)
{
	const PhotonSettings &settings = settings_.photons;
	constants.photons = {};
	if (!settings.enabled)
	{
		return;
	}
	// The photon passes are in the graph whenever photons are on, so their lasting buffers are made then, even in
	// frames with no sun or casters, when the passes skip their work.
	CreateBuffers();
	if (!sunActive)
	{
		return;
	}
	const float maxRoughness = std::clamp(settings.maxRoughness, 0.0f, 1.0f);
	{
		CPU_SCOPE("Photon casters");
		scene_.CollectPhotonCasters(maxRoughness, casters_);
	}
	if (casters_.empty())
	{
		return;
	}

	// The plane perpendicular to the sun, photons starting on it above the whole scene so that nothing is skipped.
	const float3 s = constants.sunDirection;
	const float3 helper = fabsf(s.y) < 0.99f ? float3{ 0.0f, 1.0f, 0.0f } : float3{ 1.0f, 0.0f, 0.0f };
	float3 u = Cross(helper, s);
	NormaliseFloat3(u);
	const float3 v = Cross(s, u);
	const float3 sceneLo = scene_.GetBoundsMin();
	const float3 sceneHi = scene_.GetBoundsMax();
	const float3 sceneExtent = sceneHi - sceneLo;
	const float sceneDiagonal = std::max(sqrtf(Dot(sceneExtent, sceneExtent)), 1.0e-3f);
	float planeHeight = -FLT_MAX;
	for (uint32_t corner = 0; corner < 8; ++corner)
	{
		const float3 c = { (corner & 1) != 0 ? sceneHi.x : sceneLo.x,
						   (corner & 2) != 0 ? sceneHi.y : sceneLo.y,
						   (corner & 4) != 0 ? sceneHi.z : sceneLo.z };
		planeHeight = std::max(planeHeight, Dot(c, s));
	}
	planeHeight += 0.01f * sceneDiagonal;
	// Directions across the sun disc drift sideways on the way down, which the rectangles widen for.
	const float spread = tanf(std::min(sunAngularRadius, 0.5f));

	if (settings.cullToView)
	{
		float sceneLowest = FLT_MAX;
		for (uint32_t corner = 0; corner < 8; ++corner)
		{
			const float3 c = { (corner & 1) != 0 ? sceneHi.x : sceneLo.x,
							   (corner & 2) != 0 ? sceneHi.y : sceneLo.y,
							   (corner & 4) != 0 ? sceneHi.z : sceneLo.z };
			sceneLowest = std::min(sceneLowest, Dot(c, s));
		}
		const float4x4 &viewProj = constants.viewProj;
		auto mayLandInView = [&](const RenderGPUScene::PhotonCaster &caster)
		{
			const float3 margin = (caster.hi - caster.lo) * 0.25f;
			const float3 lo = caster.lo - margin;
			const float3 hi = caster.hi + margin;
			// A bit per side of the view (left, right, bottom, top, behind) that every point is outside of.
			uint32_t outside = 0x1F;
			for (uint32_t corner = 0; corner < 16 && outside != 0; ++corner)
			{
				float3 c = { (corner & 1) != 0 ? hi.x : lo.x,
							 (corner & 2) != 0 ? hi.y : lo.y,
							 (corner & 4) != 0 ? hi.z : lo.z };
				if (corner >= 8)
				{
					c = c - s * (Dot(c, s) - sceneLowest);
				}
				const float4 clip = float4{ c.x, c.y, c.z, 1.0f } * viewProj;
				const float side = 1.25f * clip.w;
				uint32_t sides = 0;
				sides |= clip.x < -side ? 1u : 0u;
				sides |= clip.x > side ? 2u : 0u;
				sides |= clip.y < -side ? 4u : 0u;
				sides |= clip.y > side ? 8u : 0u;
				sides |= clip.w <= 0.0f ? 16u : 0u;
				outside &= sides;
			}
			return outside == 0;
		};
		std::erase_if(casters_,
					  [&](const RenderGPUScene::PhotonCaster &caster)
					  { return !caster.reflects && !mayLandInView(caster); });
		if (casters_.empty())
		{
			return;
		}
	}

	// One rectangle per caster, or one around them all past PHOTON_MAX_RECTS.
	rectData_.clear();
	auto addRect = [&](const float3 &lo, const float3 &hi)
	{
		float2 a = { FLT_MAX, FLT_MAX };
		float2 b = { -FLT_MAX, -FLT_MAX };
		float lowest = FLT_MAX;
		for (uint32_t corner = 0; corner < 8; ++corner)
		{
			const float3 c = { (corner & 1) != 0 ? hi.x : lo.x,
							   (corner & 2) != 0 ? hi.y : lo.y,
							   (corner & 4) != 0 ? hi.z : lo.z };
			const float pu = Dot(c, u);
			const float pv = Dot(c, v);
			a = { std::min(a.x, pu), std::min(a.y, pv) };
			b = { std::max(b.x, pu), std::max(b.y, pv) };
			lowest = std::min(lowest, Dot(c, s));
		}
		const float margin = (planeHeight - lowest) * spread + 1.0e-4f * sceneDiagonal;
		GpuPhotonRect rect = {};
		rect.lo = { a.x - margin, a.y - margin };
		rect.hi = { b.x + margin, b.y + margin };
		rectData_.push_back(rect);
	};
	if (casters_.size() <= PHOTON_MAX_RECTS)
	{
		for (const RenderGPUScene::PhotonCaster &caster: casters_)
		{
			addRect(caster.lo, caster.hi);
		}
	}
	else
	{
		float3 lo = casters_[0].lo;
		float3 hi = casters_[0].hi;
		for (const RenderGPUScene::PhotonCaster &caster: casters_)
		{
			lo = { std::min(lo.x, caster.lo.x), std::min(lo.y, caster.lo.y), std::min(lo.z, caster.lo.z) };
			hi = { std::max(hi.x, caster.hi.x), std::max(hi.y, caster.hi.y), std::max(hi.z, caster.hi.z) };
		}
		addRect(lo, hi);
	}
	float2 lo = { FLT_MAX, FLT_MAX };
	float2 hi = { -FLT_MAX, -FLT_MAX };
	for (const GpuPhotonRect &rect: rectData_)
	{
		lo = { std::min(lo.x, rect.lo.x), std::min(lo.y, rect.lo.y) };
		hi = { std::max(hi.x, rect.hi.x), std::max(hi.y, rect.hi.y) };
	}
	if (!(hi.x > lo.x) || !(hi.y > lo.y))
	{
		return;
	}

	// The photon map: a square over the rectangles, its side a power of two and its corner on a grid of an eighth of
	// that, so that casters moving a little leave it where it is (moving it starts the map over).
	const float extent = std::max(hi.x - lo.x, hi.y - lo.y);
	float mapScale = exp2f(ceilf(log2f(extent * 1.0625f)));
	float2 mapOrigin = { 0.0f, 0.0f };
	for (int attempt = 0; attempt < 8; ++attempt)
	{
		const float step = mapScale / 8.0f;
		mapOrigin = { floorf((0.5f * (lo.x + hi.x) - 0.5f * mapScale) / step) * step,
					  floorf((0.5f * (lo.y + hi.y) - 0.5f * mapScale) / step) * step };
		if (mapOrigin.x + mapScale >= hi.x && mapOrigin.y + mapScale >= hi.y)
		{
			break;
		}
		mapScale *= 2.0f;
	}

	const ResourceHandle rects = rects_[renderContext_->GetCurrentFrameIndex()];
	renderContext_->UpdateUploadBuffer(rects, rectData_.data(), 0, rectData_.size() * sizeof(GpuPhotonRect));

	// The map starts over when its plane or square moves, when the UI asks, or after a frame without photons; without
	// adaptation every frame starts from even shares.
	const bool moved = Dot(s, sunDirection_) < 0.999999f || mapScale != mapScale_ || mapOrigin.x != mapOrigin_.x ||
					   mapOrigin.y != mapOrigin_.y;
	reset_ = !mapValid_ || moved || resetCount_ != settings.resetCount || adaptive_ != settings.adaptive ||
			 !settings.adaptive;
	sunDirection_ = s;
	mapScale_ = mapScale;
	mapOrigin_ = mapOrigin;
	resetCount_ = settings.resetCount;
	adaptive_ = settings.adaptive;
	parity_ ^= 1u;

	auto index = [&](ResourceHandle handle) { return renderContext_->GetResourceViewInfo(handle).descriptorIndex; };
	const float3 irradiance = settings_.sun.colour * settings_.sun.intensity;
	const float peak = std::max({ irradiance.x, irradiance.y, irradiance.z });
	PhotonParameters &photons = constants.photons;
	photons.basisU = u;
	photons.basisV = v;
	photons.planeHeight = planeHeight;
	photons.mapScale = mapScale;
	photons.mapOrigin = mapOrigin;
	photons.enabled = 1;
	photons.photonCount = static_cast<uint>(std::clamp(settings.photonsPerFrame, 1, 1 << 24));
	photons.rects = index(rects);
	photons.rectCount = static_cast<uint>(rectData_.size());
	photons.maxBounces = static_cast<uint>(std::clamp(settings.maxBounces, 1, 64));
	photons.maxAlpha = maxRoughness * maxRoughness;
	photons.fadeAlpha = 0.25f * photons.maxAlpha; // half the perceptual roughness
	photons.density = index(density_[parity_]);
	photons.blockPrefix = index(blockPrefix_);
	photons.feedback = index(feedback_);
	// The frame's transients, whose descriptors the first pass to run fills in.
	photons.texelPrefix = INVALIDDESCRIPTORHANDLE;
	photons.records = INVALIDDESCRIPTORHANDLE;
	photons.recordCount = INVALIDDESCRIPTORHANDLE;
	photons.receivers = INVALIDDESCRIPTORHANDLE;
	photons.caustics = INVALIDDESCRIPTORHANDLE;
	photons.width = width_;
	photons.height = height_;
	photons.footprintScale = std::max(settings.footprintScale, 0.01f);
	// A uniform disc of angular radius r spreads its directions by r / 2 each way.
	photons.sunSpread = constants.sunIsDelta != 0 ? 0.0f : 0.5f * sunAngularRadius;
	photons.irradianceUnit = std::max(peak, 1.0e-30f) / PHOTON_IRRADIANCE_SCALE;
}

PhotonPassConstants CausticPhotons::PassConstantsForFrame() const
{
	const PhotonSettings &settings = settings_.photons;
	auto index = [&](ResourceHandle handle) { return renderContext_->GetResourceViewInfo(handle).descriptorIndex; };
	PhotonPassConstants constants = {};
	constants.densityPrevious = index(density_[parity_ ^ 1u]);
	constants.coverage = index(coverage_);
	constants.coverageSums = index(coverageSums_);
	constants.parity = parity_;
	// The frame's transients, filled in when the passes run (BindPass).
	constants.caustics = INVALIDDESCRIPTORHANDLE;
	constants.output = INVALIDDESCRIPTORHANDLE;
	constants.reset = reset_ ? 1u : 0u;
	constants.targetArea = std::max(settings.targetArea, 0.01f);
	constants.temporalWeight = std::clamp(settings.temporalWeight, 0.0f, 1.0f);
	constants.frameIndex = renderContext_->GetCurrentFrame();
	return constants;
}

uint CausticPhotons::DescriptorIndex(rg::ResourceId resource) const
{
	return resource.IsValid() ? renderContext_->GetResourceViewInfo(graph_->GetHandle(resource)).descriptorIndex
							  : INVALIDDESCRIPTORHANDLE;
}

void CausticPhotons::BindPass(RenderContext &rc, Pass pass, ResourceHandle constantBuffer) const
{
	rc.SetComputePipeline(pipelines_[pass]);
	// The scans read only the frame constants, so their root signatures have no root constants.
	if (pass != PassScanBlocks && pass != PassScanTotals)
	{
		PhotonPassConstants placed = passConstants_;
		placed.caustics = DescriptorIndex(caustics_);
		placed.output = DescriptorIndex(radiance_);
		rc.SetCompute32BitConstants(&placed, sizeof(placed) / sizeof(uint32_t));
	}
	rc.SetComputeConstantBufferByName("g_Frame", constantBuffer);
}

void CausticPhotons::AddTransients(FrameGraph &frame, rg::ResourceId radiance)
{
	graph_ = &frame.graph;
	radiance_ = radiance;
	const uint64_t pixels = static_cast<uint64_t>(width_) * height_;
	auto transientBuffer = [&](uint64_t count, uint32_t stride, const char *debugName)
	{
		BufferDesc desc = {};
		desc.sizeInBytes = count * stride;
		desc.structureByteStride = stride;
		desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
		desc.debugName = debugName;
		return frame.graph.CreateBuffer(desc, ResourceViewType::UnorderedAccess);
	};
	texelPrefix_ = transientBuffer(PHOTON_MAP_TEXELS, sizeof(float), "PathTracer_PhotonTexelPrefix");
	records_ = transientBuffer(PHOTON_RECORD_CAPACITY, sizeof(GpuPhotonRecord), "PathTracer_PhotonRecords");
	recordCount_ = transientBuffer(4, sizeof(uint32_t), "PathTracer_PhotonRecordCount");
	receivers_ = transientBuffer(2 * pixels, 4 * sizeof(float), "PathTracer_PhotonReceivers");
	caustics_ = transientBuffer(pixels, 4 * sizeof(uint32_t), "PathTracer_PhotonCaustics");
}

void CausticPhotons::PlaceDescriptors(PhotonParameters &photons) const
{
	photons.texelPrefix = DescriptorIndex(texelPrefix_);
	photons.records = DescriptorIndex(records_);
	photons.recordCount = DescriptorIndex(recordCount_);
	photons.receivers = DescriptorIndex(receivers_);
	photons.caustics = DescriptorIndex(caustics_);
}

void CausticPhotons::AddMapPasses(FrameGraph &frame,
								  ResourceHandle constantBuffer,
								  const std::function<void(RenderContext &)> &writeConstants)
{
	// Imported by role rather than by buffer, so the frames declare the same graph whichever buffer is current.
	const rg::ResourceId current = frame.ImportBuffer(density_[parity_], "PathTracer_PhotonDensity");
	const rg::ResourceId previous = frame.ImportBuffer(density_[parity_ ^ 1u], "PathTracer_PhotonDensityPrevious");
	const rg::ResourceId blockPrefix = frame.ImportBuffer(blockPrefix_, "PathTracer_PhotonBlockPrefix");
	const rg::ResourceId feedback = frame.ImportBuffer(feedback_, "PathTracer_PhotonFeedback");
	const rg::ResourceId coverage = frame.ImportBuffer(coverage_, "PathTracer_PhotonCoverage");
	const rg::ResourceId coverageSums = frame.ImportBuffer(coverageSums_, "PathTracer_PhotonCoverageSums");
	const rg::Access rw = rg::Access::ComputeShaderReadWrite;
	const bool active = active_;

	// Last frame's share into this frame's, from the feedback the splat left; resets the block sums and coverage.
	frame.AddPass(rg::Pass::Compute("Photons/Map update")
						  .Use(current, rw)
						  .Use(previous, rw)
						  .Use(feedback, rw)
						  .Use(blockPrefix, rw)
						  .Use(coverage, rw)
						  .Use(coverageSums, rw)
						  .Executes(
								  [this, constantBuffer, writeConstants, active](rg::PassContext &ctx)
								  {
									  if (!active)
									  {
										  return;
									  }
									  writeConstants(ctx.rc);
									  BindPass(ctx.rc, PassUpdate, constantBuffer);
									  ctx.rc.Dispatch(PHOTON_MAP_TEXELS / PHOTON_GROUP_SIZE, 1, 1);
								  }));
	frame.AddPass(rg::Pass::Compute("Photons/Scan blocks")
						  .Use(current, rw)
						  .Use(texelPrefix_, rw)
						  .Use(blockPrefix, rw)
						  .Executes(
								  [this, constantBuffer, writeConstants, active](rg::PassContext &ctx)
								  {
									  if (!active)
									  {
										  return;
									  }
									  writeConstants(ctx.rc);
									  BindPass(ctx.rc, PassScanBlocks, constantBuffer);
									  ctx.rc.Dispatch(PHOTON_MAP_BLOCKS, 1, 1);
								  }));
	frame.AddPass(rg::Pass::Compute("Photons/Scan totals")
						  .Use(blockPrefix, rw)
						  .Use(recordCount_, rw)
						  .Executes(
								  [this, constantBuffer, writeConstants, active](rg::PassContext &ctx)
								  {
									  if (!active)
									  {
										  return;
									  }
									  writeConstants(ctx.rc);
									  BindPass(ctx.rc, PassScanTotals, constantBuffer);
									  ctx.rc.Dispatch(1, 1, 1);
								  }));
}

void CausticPhotons::UseForTrace(rg::Pass &trace, FrameGraph &frame)
{
	const rg::Access rtWrite = rg::Access::RaytracingShaderWrite;
	frame.UseBuffer(trace, density_[parity_], "PathTracer_PhotonDensity", rtWrite);
	frame.UseBuffer(trace, blockPrefix_, "PathTracer_PhotonBlockPrefix", rtWrite);
	FrameGraph::Use(trace, texelPrefix_, rtWrite);
	FrameGraph::Use(trace, recordCount_, rtWrite);
	FrameGraph::Use(trace, records_, rtWrite);
	frame.UseBuffer(trace, feedback_, "PathTracer_PhotonFeedback", rtWrite);
}

void CausticPhotons::UseForPaths(rg::Pass &paths)
{
	FrameGraph::Use(paths, receivers_, rg::Access::RaytracingShaderWrite);
	FrameGraph::Use(paths, caustics_, rg::Access::RaytracingShaderWrite);
}

void CausticPhotons::AddCompositePasses(FrameGraph &frame, ResourceHandle constantBuffer)
{
	const rg::Access csWrite = rg::Access::ComputeShaderReadWrite;
	const bool active = active_;
	frame.AddPass(rg::Pass::Compute("Photons/Splat")
						  .Use(recordCount_, csWrite)
						  .Use(records_, csWrite)
						  .Use(receivers_, csWrite)
						  .Use(caustics_, csWrite)
						  .Use(frame.ImportBuffer(feedback_, "PathTracer_PhotonFeedback"), csWrite)
						  .Executes(
								  [this, constantBuffer, active](rg::PassContext &ctx)
								  {
									  if (!active)
									  {
										  return;
									  }
									  BindPass(ctx.rc, PassSplat, constantBuffer);
									  ctx.rc.Dispatch(PHOTON_RECORD_CAPACITY / PHOTON_GROUP_SIZE, 1, 1);
								  }));
	frame.AddPass(rg::Pass::Compute("Photons/Composite")
						  .Use(frame.ImportBuffer(coverageSums_, "PathTracer_PhotonCoverageSums"), csWrite)
						  .Use(caustics_, csWrite)
						  .Use(receivers_, csWrite)
						  .Use(radiance_, csWrite)
						  .Executes(
								  [this, constantBuffer, active](rg::PassContext &ctx)
								  {
									  if (!active)
									  {
										  return;
									  }
									  BindPass(ctx.rc, PassComposite, constantBuffer);
									  ctx.rc.Dispatch(
											  (width_ + PHOTON_SCREEN_GROUP_SIZE - 1) / PHOTON_SCREEN_GROUP_SIZE,
											  (height_ + PHOTON_SCREEN_GROUP_SIZE - 1) / PHOTON_SCREEN_GROUP_SIZE,
											  1);
								  }));
}
