#pragma once

#include "RenderContext.h"
#include "RenderGraph.h"

#include "Maths.h"
#include "PathTracerInterop.h"
#include "Scene/RenderGPUScene.h"
#include "SkyAtmosphereInterop.h"

#include <chrono>
#include <functional>
#include <utility>
#include <vector>

class Camera;
class CausticPhotons;
class FrameGraph;
class SkyAtmospherePass;
struct RenderSettings;

struct PathTracerGuides
{
	rg::ResourceId diffuseAlbedo; // RGBA8
	rg::ResourceId specularAlbedo; // RGBA16F
	rg::ResourceId normalRoughness; // RGBA16F, world-space normal + linear roughness in .w
	rg::ResourceId motionVectors; // RG16F, render pixels
	rg::ResourceId depth; // R32F, reversed-Z hardware depth
	rg::ResourceId specularHitDistance; // R16F, imported
	rg::ResourceId specularMotionVectors; // RG16F
	// R8, 1 where a moving object's shadow changed the light since last frame: DLSS-RR's bias current colour mask.
	rg::ResourceId shadowChanges;
	// R16F, -1..1: DLSS-RR's responsivity mask (Preset F only), positive on smooth reflectors so their reflections keep
	// less history (FrameConstants::reflectionResponsivity).
	rg::ResourceId responsivity;
	// R16F, PsrOutcome per pixel: what became of its PSR chain, for GUIDE_VIEW_PSR_OUTCOME only. Imported.
	rg::ResourceId psrOutcome;
};

class PathTracerPass
{
public:
	// photons: the caustic photons to trace, or null for none. Left out in the reference, which converges to the path
	// tracer's own caustics. rayReconstruction: built for DLSS-RR, whose guides it writes outside the reference.
	PathTracerPass(RenderContext *renderContext,
				   const RenderGPUScene &scene,
				   const Camera &camera,
				   const RenderSettings &settings,
				   const SkyAtmospherePass &atmosphere,
				   CausticPhotons *photons,
				   bool rayReconstruction,
				   bool reference);
	~PathTracerPass();

	// Returns this frame's radiance (RGBA16F), a graph transient.
	rg::ResourceId AddPasses(FrameGraph &frame);

	// Follows a new RenderContext render resolution (another DLSS mode): remakes the targets read back the next frame
	// at the new size. Call with the GPU idle.
	void OnRenderResolutionChanged();

	// Switches between the reference and the real-time paths at the RenderContext's render resolution (the window's
	// for the reference), keeping the pipelines made for either: frees what only the old mode reads and makes what
	// the new one does. The reference's sum starts over. Call with the GPU idle.
	void SetReference(bool reference);

	// This frame's guides, DLSS-RR only.
	const PathTracerGuides &GetGuides() const
	{
		return guides_;
	}

	// The exposure the firefly filter follows: one copy per frame parity, so the paths read the copy the frame before
	// last wrote (AutoExposurePass::GetTracingExposure).
	void SetExposureBuffers(ResourceHandle even, ResourceHandle odd)
	{
		exposure_[0] = even;
		exposure_[1] = odd;
	}

	struct FlareVisibility
	{
		ResourceHandle candidates = InvalidResourceHandle; // GpuFlareCandidate
		ResourceHandle samples = InvalidResourceHandle; // GpuFlareSample
		ResourceHandle results = InvalidResourceHandle; // GpuFlareResult per candidate
		uint32_t candidateCount = 0;
	};

	void SetFlareVisibility(const FlareVisibility &flare)
	{
		flare_ = flare;
	}

	// The sub-pixel offset of this frame's camera rays from the pixel centre, in render pixels
	// with +y down. Zero without ray reconstruction.
	float2 GetJitter() const
	{
		return jitter_;
	}

	// GpuCameraState per render pixel, DLSS-RR only.
	ResourceHandle GetCameraState() const
	{
		return cameraState_;
	}

	// This frame's FrameConstants, once Execute has written them.
	ResourceHandle GetFrameConstants() const
	{
		return frameConstants_[renderContext_->GetCurrentFrameIndex()];
	}

	uint GetWidth() const
	{
		return width_;
	}

	uint GetHeight() const
	{
		return height_;
	}

	bool IsReference() const
	{
		return reference_;
	}

	// Whether it writes the guides (for DLSS-RR) each frame: built for DLSS-RR and not in the reference.
	bool HasGuides() const
	{
		return rayReconstruction_ && !reference_;
	}

	// The reference's paths per pixel so far, and the wall-clock seconds they took.
	uint GetAccumulatedSamples() const
	{
		return accumulatedSamples_;
	}

	float GetAccumulationSeconds() const
	{
		return accumulationSeconds_;
	}

private:
	struct Pipeline
	{
		PipelineHandle pipeline = InvalidPipelineHandle;
		ShaderTableHandle shaderTable = InvalidShaderTableHandle;
		ShaderTableHandle photonShaderTable = InvalidShaderTableHandle; // PhotonRayGen with the same hit groups
		ShaderTableHandle flareShaderTable = InvalidShaderTableHandle; // FlareRayGen, likewise
		bool opacityMicromaps = false; // traces the scene's micromap TLAS
	};

	const Pipeline *SelectPipeline();
	// Binds the root arguments every DispatchRays of the pipeline takes, from a pass that read the scene and the sky
	// (RenderGPUScene::UseForTracing, SkyAtmospherePass::UseForTracing).
	void BindRaytracing(rg::PassContext &ctx,
						const Pipeline &pipeline,
						ResourceHandle constantBuffer,
						bool atmosphere) const;
	// The real handle of one of this frame's graph resources, or none.
	ResourceHandle Handle(rg::ResourceId resource) const
	{
		return resource.IsValid() ? graph_->GetHandle(resource) : InvalidResourceHandle;
	}
	uint DescriptorIndex(rg::ResourceId resource) const;
	const Pipeline *GetPipeline(bool shaderExecutionReordering,
								bool atmosphere,
								bool inlineShadows,
								bool opacityMicromaps,
								bool psr,
								bool sgLightTree);
	Pipeline CreatePipeline(bool shaderExecutionReordering,
							bool atmosphere,
							bool inlineShadows,
							bool opacityMicromaps,
							bool psr,
							bool sgLightTree,
							bool clusteredGeometry) const;
	ResourceHandle CreateTarget(Format format, const char *debugName) const;
	// The render-resolution targets the paths read back the next frame, DLSS-RR only.
	void CreateHistoryTargets();
	void DestroyHistoryTargets();
	// A render-resolution target of this frame's graph.
	rg::ResourceId CreateTransientTarget(FrameGraph &frame, Format format, const char *debugName) const;
	RenderContext *renderContext_ = nullptr;
	const RenderGPUScene &scene_;
	const Camera &camera_;
	const RenderSettings &settings_;
	const SkyAtmospherePass &atmosphere_;
	const bool rayReconstruction_;
	bool reference_;

	// Indexed by the reference, shaderExecutionReordering, atmosphere, inline shadows, opacity micromaps, primary
	// surface replacement, then the SG light tree.
	Pipeline pipelines_[2][2][2][2][2][2][2][2]; // the last: the scene traces cluster LODs
	bool serSupported_ = false;
	bool serFailed_ = false; // the SER pipeline did not compile, so stay on the plain one
	bool ommFailed_ = false; // the opacity micromap pipeline did not compile, so trace without them
	// This frame's graph, its radiance, guides and deferred glass branches (GpuDeferredBranch per pixel).
	const rg::RenderGraph *graph_ = nullptr;
	rg::ResourceId output_;
	PathTracerGuides guides_;
	rg::ResourceId deferredBranches_;
	// The guides the paths read back the next frame, DLSS-RR outside the reference only.
	ResourceHandle specularHitDistance_ = InvalidResourceHandle;
	ResourceHandle psrOutcome_ = InvalidResourceHandle;
	ResourceHandle cameraState_ = InvalidResourceHandle; // GpuCameraState per pixel, DLSS-RR only
	ResourceHandle exposure_[2] = { InvalidResourceHandle, InvalidResourceHandle };
	FlareVisibility flare_;
	CausticPhotons *const photons_; // null without caustic photons; not traced in the reference
	std::vector<ResourceHandle> frameConstants_; // one per frame in flight, CPU-written each frame
	uint width_ = 0;
	uint height_ = 0;

	uint jitterIndex_ = 0;
	float2 jitter_ = { 0.0f, 0.0f };

	// Reference only (accumulation_ is made and freed with it). The key is the last dispatch's constants without what
	// changes every frame anyway.
	ResourceHandle accumulation_ = InvalidResourceHandle; // RGBA32F sum of the paths so far
	uint accumulatedSamples_ = 0;
	FrameConstants accumulationKey_ = {};
	AtmosphereParameters accumulationAtmosphere_ = {};
	uint accumulationRestartCount_ = 0;
	std::chrono::steady_clock::time_point accumulationStart_;
	float accumulationSeconds_ = 0.0f;
};
