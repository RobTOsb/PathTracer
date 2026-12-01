#pragma once

#include "RenderContext.h"

class Camera;
class FrameGraph;
class RenderGPUScene;
class TextureStreamer;
struct RenderSettings;

class TextureFeedbackPass
{
public:
	TextureFeedbackPass(RenderContext *renderContext,
						const RenderGPUScene &scene,
						TextureStreamer &streamer,
						const Camera &camera,
						const RenderSettings &settings);

	void AddPasses(FrameGraph &frame);

private:
	const RenderGPUScene &scene_;
	TextureStreamer &streamer_;
	const Camera &camera_;
	const RenderSettings &settings_;
	PipelineHandle pipeline_ = InvalidPipelineHandle;
};
