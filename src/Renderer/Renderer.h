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

	// False once the settings ask for another render mode than this was built for, or turn DLSS-RR on or off. Another
	// DLSS mode or preset is ApplyRayReconstructionSettings's.
	bool IsBuiltFor(const RenderSettings &settings) const;

	// Takes the settings' DLSS mode and preset without rebuilding: frees DLSS-RR's feature, moves to the mode's render
	// resolution and remakes only what follows it. False, having changed nothing, when the mode has no render size;
	// main then rebuilds, which turns DLSS-RR off.
	bool ApplyRayReconstructionSettings(RenderContext *renderContext, Streamline &streamline, const RenderSettings &settings);

	// DLSS Frame Generation can run: DLSS-RR is on, so the path tracer writes the depth and motion vectors it reads.
	bool CanGenerateFrames() const
	{
		return frameGeneration_;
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
	const RenderMode renderMode_;
	DLSSMode dlssMode_;
	DLSSRayReconstructionPreset rrPreset_;
	const bool frameGeneration_;

	// In the order the frame runs them, so they are destroyed in the reverse.
	SkyAtmospherePass atmosphere_;
	// The path tracer's caustic photons, which PhotonSettings::enabled turns on and off. None in the reference, which
	// converges to the path tracer's own caustics; leaving them out everywhere only needs a null here.
	std::unique_ptr<CausticPhotons> photons_;
	PathTracerPass pathTracer_;
	std::optional<DLSSPass> dlss_; // with DLSS-RR only
	AutoExposurePass autoExposure_;
	BloomPass bloom_;
	LensFlarePass lensFlare_;
	TonemapPass tonemap_;
	std::optional<GuideViewPass> guideView_; // with DLSS-RR only
	ImGuiPass ui_;
};
