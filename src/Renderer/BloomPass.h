#pragma once

#include <utility>
#include <vector>

#include "RenderContext.h"
#include "RenderGraph.h"
#include "RenderSettings.h"

class Camera;
class FrameGraph;
struct BloomConstants;

class BloomPass
{
public:
	// exposure: AutoExposurePass's exposure buffer.
	BloomPass(RenderContext *renderContext,
			  ResourceHandle exposure,
			  const Camera &camera,
			  const RenderSettings &settings);
	~BloomPass();

	// Blends bloom into hdrInput, this frame's HDR image (DLSS-RR's output or the path tracer's), and returns the
	// result: a graph transient, RGBA16F the window's size.
	rg::ResourceId AddPasses(FrameGraph &frame, rg::ResourceId hdrInput);

private:
	struct Level
	{
		uint width = 0;
		uint height = 0;
	};

	PipelineHandle CreatePipeline(const char *entryPoint) const;
	void SetSunMask(BloomConstants &constants) const;

	RenderContext *renderContext_ = nullptr;
	ResourceHandle exposure_ = InvalidResourceHandle;
	const Camera &camera_;
	const RenderSettings &settings_;

	PipelineHandle downsamplePipeline_ = InvalidPipelineHandle;
	PipelineHandle upsamplePipeline_ = InvalidPipelineHandle;
	PipelineHandle compositePipeline_ = InvalidPipelineHandle;

	Level levels_[kMaxBloomLevels];
	int levelCount_ = 0; // levels that fit, fewer than kMaxBloomLevels for a small window
	uint width_ = 0;
	uint height_ = 0;
};
