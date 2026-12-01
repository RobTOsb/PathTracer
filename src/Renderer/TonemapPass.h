#pragma once

#include "RenderContext.h"
#include "RenderGraph.h"

#include <chrono>
#include <vector>

class FrameGraph;
struct RenderSettings;

class TonemapPass
{
public:
	// exposure: AutoExposurePass's exposure buffer.
	TonemapPass(RenderContext *renderContext, ResourceHandle exposure, const RenderSettings &settings);
	~TonemapPass();

	// Tone maps hdr (bloom's output, the lens flare added) onto the back buffer.
	void AddPasses(FrameGraph &frame, rg::ResourceId hdr);

private:
	struct FilmLutTexture
	{
		ResourceHandle texture = InvalidResourceHandle;
		uint size = 0;
		bool failed = false; // the file did not load; logged once, then treated as no LUT
	};

	FilmLutTexture CreateFilmLutTexture(uint size, const uint16_t *texels, const char *name);
	// The texture for RenderSettings::filmLut, loaded on first use; the identity LUT when none or it failed to load.
	const FilmLutTexture &GetFilmLut(int index);

	RenderContext *renderContext_ = nullptr;
	ResourceHandle exposure_ = InvalidResourceHandle;
	const RenderSettings &settings_;

	PipelineHandle pipeline_ = InvalidPipelineHandle;
	Format format_ = Format::Unknown;
	uint width_ = 0;
	uint height_ = 0;

	FilmLutTexture identityLut_; // bound when no LUT is chosen, so the slot is always valid
	std::vector<FilmLutTexture> filmLuts_; // per GetFilmLutFiles() entry

	std::chrono::steady_clock::time_point startTime_ = std::chrono::steady_clock::now(); // animates the film grain
};
