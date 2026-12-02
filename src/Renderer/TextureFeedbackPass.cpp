#include "TextureFeedbackPass.h"

#include "Camera.h"
#include "FrameGraph.h"
#include "RenderSettings.h"
#include "Scene/RenderGPUScene.h"
#include "Streaming/GeometryStreamer.h"
#include "Streaming/TextureStreamer.h"
#include "TextureStreamingInterop.h"

#include <math.h>
#include <stdexcept>

namespace
{
	constexpr uint32_t kGroupSize = 8; // TextureFeedback.slang's numthreads
} // namespace

TextureFeedbackPass::TextureFeedbackPass(RenderContext *renderContext,
										 const RenderGPUScene &scene,
										 TextureStreamer &streamer,
										 GeometryStreamer &geometryStreamer,
										 const Camera &camera,
										 const RenderSettings &settings) :
	scene_(scene), streamer_(streamer), geometryStreamer_(geometryStreamer), camera_(camera), settings_(settings)
{
	// Its ray queries may meet the cluster LODs' acceleration structures: the pipeline allows them for its pre-6.9 shader.
	pipeline_ = renderContext->CreateComputePipeline(
			PATHTRACER_SHADER_DIR "TextureFeedback.slang", "TextureFeedback", {}, renderContext->SupportsClusterAccelerationStructures());
	if (pipeline_ == InvalidPipelineHandle)
	{
		throw std::runtime_error("Failed to create the texture feedback pipeline (see the shader log above).");
	}
}

void TextureFeedbackPass::AddPasses(FrameGraph &frame)
{
	const bool textures = streamer_.IsActive();
	const bool geometry = scene_.IsClusterLodActive() && geometryStreamer_.IsActive();
	if ((!textures && !geometry) || !scene_.HasGeometry())
	{
		return;
	}

	// Rays through the output's pixels: DLSS reconstructs at its resolution, so the path tracer filters textures for
	// it (PathTracerPass's textureLodScale).
	const uint32_t width = frame.rc.GetWindowWidth();
	const uint32_t height = frame.rc.GetWindowHeight();
	const float tanY = tanf(0.5f * camera_.GetFovY());
	const float tanX = tanY * static_cast<float>(width) / static_cast<float>(height);
	const uint32_t tile = frame.rc.GetCurrentFrame() % (TEXTURE_FEEDBACK_STRIDE * TEXTURE_FEEDBACK_STRIDE);

	TextureFeedbackConstants constants = {};
	constants.origin = camera_.GetPosition();
	constants.pixelSpread = settings_.rayConeTextureLod
									? atanf(2.0f * tanY / static_cast<float>(height)) * exp2f(settings_.textureLodBias)
									: 0.0f;
	constants.right = camera_.GetRight() * tanX;
	constants.size = width | height << 16;
	constants.up = camera_.GetUp() * tanY;
	static_assert(TEXTURE_FEEDBACK_STRIDE <= 4, "the pattern has two bits per axis");
	constants.pattern = tile % TEXTURE_FEEDBACK_STRIDE | (tile / TEXTURE_FEEDBACK_STRIDE) << 2;
	if (geometry)
	{
		constants.pattern |= (frame.DescriptorIndex(geometryStreamer_.GetFeedbackBuffer()) + 1) << 4;
	}
	constants.front = camera_.GetFront();
	constants.feedbackHandle = textures ? frame.DescriptorIndex(streamer_.GetFeedbackBuffer()) : TEXTURE_FEEDBACK_NONE;

	const uint64_t bytes = textures ? static_cast<uint64_t>(streamer_.GetMaterialCount()) * sizeof(uint32_t) : 0;
	rg::ResourceId feedback;
	rg::ResourceId readback;
	if (textures)
	{
		feedback = frame.ImportBuffer(streamer_.GetFeedbackBuffer(), "TextureFeedback");
		const rg::ResourceId zeros = frame.ImportBuffer(streamer_.GetFeedbackZeros(), "TextureFeedback_Zeros");
		readback = frame.ImportBuffer(streamer_.BeginReadback(), "TextureFeedback_Readback");
		frame.AddPass(rg::Pass::Copy("TextureFeedback/Clear")
							  .Reads(zeros)
							  .Writes(feedback)
							  .Executes([zeros, feedback, bytes](rg::PassContext &ctx)
										{ ctx.rc.CopyBufferRegion(ctx.Get(feedback), 0, ctx.Get(zeros), 0, bytes); }));
	}
	// The LOD selection cleared and filled the geometry feedback this frame (RenderGPUScene::AddClusterLodPasses).
	rg::ResourceId geometryFeedback;
	rg::ResourceId geometryReadback;
	const uint64_t geometryBytes = geometry ? geometryStreamer_.GetFeedbackBytes() : 0;
	if (geometry)
	{
		geometryFeedback = frame.ImportBuffer(geometryStreamer_.GetFeedbackBuffer(), "ClusterLod_Feedback");
		geometryReadback = frame.ImportBuffer(geometryStreamer_.BeginReadback(), "ClusterLod_FeedbackReadback");
	}

	// The scene's other tables are uploaded once and stay out of the graph; skinning writes the vertices.
	rg::Pass trace = rg::Pass::Compute("TextureFeedback/Trace");
	frame.UseBuffer(trace, scene_.GetTLASSRV(), "Scene_TLAS", rg::Access::AccelerationStructureRead);
	if (scene_.GetSkinnedPrimitiveCount() > 0)
	{
		frame.UseBuffer(trace, scene_.GetVertexBuffer(), "Scene_Vertices", rg::Access::ComputeShaderRead);
	}
	scene_.UseClusterLodStructures(trace, frame, false, rg::Access::AccelerationStructureRead);
	if (textures)
	{
		FrameGraph::Use(trace, feedback, rg::Access::ComputeShaderReadWrite);
	}
	if (geometry)
	{
		FrameGraph::Use(trace, geometryFeedback, rg::Access::ComputeShaderReadWrite);
	}
	const uint32_t groupsX =
			(width + TEXTURE_FEEDBACK_STRIDE * kGroupSize - 1) / (TEXTURE_FEEDBACK_STRIDE * kGroupSize);
	const uint32_t groupsY =
			(height + TEXTURE_FEEDBACK_STRIDE * kGroupSize - 1) / (TEXTURE_FEEDBACK_STRIDE * kGroupSize);
	trace.Executes(
			[this, constants, groupsX, groupsY](rg::PassContext &ctx)
			{
				// Registers as PathTracer/Resources.slang declares them.
				ctx.rc.SetComputePipeline(pipeline_);
				ctx.rc.SetComputeSRV(0, scene_.GetTLASSRV());
				ctx.rc.SetComputeSRV(1, scene_.GetPrimitiveBuffer());
				ctx.rc.SetComputeSRV(2, scene_.GetStreamBuffer(GPUStream::Index));
				ctx.rc.SetComputeSRV(3, scene_.GetVertexBuffer());
				ctx.rc.SetComputeSRV(4, scene_.GetMaterialBuffer());
				ctx.rc.SetCompute32BitConstants(&constants, sizeof(constants) / sizeof(uint32_t));
				ctx.rc.Dispatch(groupsX, groupsY, 1);
			});
	frame.AddPass(std::move(trace));

	if (textures)
	{
		frame.AddPass(rg::Pass::Copy("TextureFeedback/Readback")
							  .Reads(feedback)
							  .Writes(readback)
							  .Executes([feedback, readback, bytes](rg::PassContext &ctx)
										{ ctx.rc.CopyBufferRegion(ctx.Get(readback), 0, ctx.Get(feedback), 0, bytes); }));
	}
	if (geometry)
	{
		frame.AddPass(rg::Pass::Copy("ClusterLod/Feedback readback")
							  .Reads(geometryFeedback)
							  .Writes(geometryReadback)
							  .Executes(
									  [geometryFeedback, geometryReadback, geometryBytes](rg::PassContext &ctx)
									  {
										  ctx.rc.CopyBufferRegion(
												  ctx.Get(geometryReadback), 0, ctx.Get(geometryFeedback), 0, geometryBytes);
									  }));
	}
}
