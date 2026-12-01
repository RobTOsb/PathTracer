#pragma once

#include "RenderContext.h"
#include "RenderGraph.h"
#include "Streamline.h"

class Camera;
class FrameGraph;
class PathTracerPass;
struct RenderSettings;

class DLSSPass
{
public:
	DLSSPass(RenderContext *renderContext,
			 Streamline &streamline,
			 const PathTracerPass &pathTracer,
			 const Camera &camera,
			 const RenderSettings &settings);
	~DLSSPass();

	// Denoises and upscales radiance, the path tracer's output, with its guides, and returns the result: a graph
	// transient the window's size.
	rg::ResourceId AddPasses(FrameGraph &frame, rg::ResourceId radiance);

private:
	RenderContext *renderContext_ = nullptr;
	Streamline &streamline_;
	const PathTracerPass &pathTracer_;
	const Camera &camera_;
	const RenderSettings &settings_;

	// main rebuilds the pass when the mode, preset or sizes change.
	DLSSMode mode_ = DLSSMode::Off;
	DLSSRayReconstructionPreset preset_ = DLSSRayReconstructionPreset::Default;
	TextureDesc outputDesc_;
	bool reset_ = true; // no history yet
	bool reportedFailure_ = false;
};
