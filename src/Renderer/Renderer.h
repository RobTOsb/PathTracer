#pragma once

#include "AutoExposurePass.h"
#include "BloomPass.h"
#include "CausticPhotons.h"
#include "DLSSPass.h"
#include "GuideViewPass.h"
#include "ImGuiPass.h"
#include "LensFlarePass.h"
#include "PathTracerPass.h"
#include "RenderSettings.h"
#include "SkyAtmospherePass.h"
#include "TonemapPass.h"

#include <memory>
#include <optional>

class Camera;
class FrameGraph;
class RenderGPUScene;
class Streamline;

class Renderer
{
public:
	Renderer(RenderContext *renderContext,
			 Streamline &streamline,
			 const RenderGPUScene &scene,
			 const Camera &camera,
			 RenderSettings &settings,
			 const rg::RenderGraph &graph);

	Renderer(const Renderer &) = delete;
	Renderer &operator=(const Renderer &) = delete;

	// False once the settings turn DLSS-RR on or off for the real-time paths. The render mode, another DLSS mode or
	// preset are ApplySettings's.
	bool IsBuiltFor(const RenderSettings &settings) const;

	// Takes the settings' render mode, DLSS mode and preset without rebuilding: moves to the reference (the window's
	// resolution, no DLSS-RR, whose feature is freed) or back, or to another DLSS mode's render resolution, and
	// remakes only what follows. The DLSS mode and preset wait for the reference to end. False, having changed
	// nothing, when the DLSS mode has no render size; main then rebuilds, which turns DLSS-RR off.
	bool ApplySettings(RenderContext *renderContext, Streamline &streamline, const RenderSettings &settings);

	// DLSS Frame Generation can run: DLSS-RR is on, so the path tracer writes the depth and motion vectors it reads.
	bool CanGenerateFrames() const
	{
		return frameGeneration_ && renderMode_ != RenderMode::Reference;
	}

	// Starts the ImGui frame and builds the windows, which may change the settings. Call before anything reads them.
	void BuildUI(RenderContext *renderContext)
	{
		ui_.BuildUI(renderContext);
	}

	// The sky and clouds, which the frame adds before the acceleration structures and light tree so that with async
	// compute they run alongside them.
	void AddSkyPasses(FrameGraph &frame);

	// The rest, once the acceleration structures and light tree are in the graph: the paths, DLSS-RR, exposure, bloom,
	// lens flare, tone mapping onto the back buffer, the guide view and the UI over it.
	void AddPasses(FrameGraph &frame);

private:
	// Declared first, so they are set before the passes are made.
	const bool rayReconstruction_;
	RenderMode renderMode_;
	DLSSMode dlssMode_;
	DLSSRayReconstructionPreset rrPreset_;
	const bool frameGeneration_;

	// In the order the frame runs them, so they are destroyed in the reverse.
	SkyAtmospherePass atmosphere_;
	// The path tracer's caustic photons, which PhotonSettings::enabled turns on and off. Not traced in the reference,
	// which converges to the path tracer's own caustics; leaving them out everywhere only needs a null here.
	std::unique_ptr<CausticPhotons> photons_;
	PathTracerPass pathTracer_;
	std::optional<DLSSPass> dlss_; // with DLSS-RR only, unused in the reference
	AutoExposurePass autoExposure_;
	BloomPass bloom_;
	LensFlarePass lensFlare_;
	TonemapPass tonemap_;
	std::optional<GuideViewPass> guideView_; // with DLSS-RR only, unused in the reference
	ImGuiPass ui_;
};
