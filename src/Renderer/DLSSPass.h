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

	// Another mode or preset, once the path tracer is at the mode's render resolution and DLSS-RR's feature is freed.
	// Starts without history.
	void SetModeAndPreset(DLSSMode mode, DLSSRayReconstructionPreset preset)
	{
		mode_ = mode;
		preset_ = preset;
		reset_ = true;
		reportedFailure_ = false;
	}

private:
	RenderContext *renderContext_ = nullptr;
	Streamline &streamline_;
	const PathTracerPass &pathTracer_;
	const Camera &camera_;
	const RenderSettings &settings_;

	// Renderer::ApplyRayReconstructionSettings changes the mode and preset; main rebuilds the pass when DLSS-RR turns
	// on or off.
	DLSSMode mode_ = DLSSMode::Off;
	DLSSRayReconstructionPreset preset_ = DLSSRayReconstructionPreset::Default;
	TextureDesc outputDesc_;
	bool reset_ = true; // no history yet
	bool reportedFailure_ = false;
};
