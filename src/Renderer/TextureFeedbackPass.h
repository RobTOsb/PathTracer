#pragma once

#include "RenderPass.h"

class Camera;
class RenderGPUScene;
class TextureStreamer;
struct RenderSettings;

class TextureFeedbackPass final : public RenderPass
{
public:
	TextureFeedbackPass(RenderContext *renderContext,
						const RenderGPUScene &scene,
						TextureStreamer &streamer,
						const Camera &camera,
						const RenderSettings &settings);

	void AddPasses(FrameGraph &frame) override;

private:
	const RenderGPUScene &scene_;
	TextureStreamer &streamer_;
	const Camera &camera_;
	const RenderSettings &settings_;
	PipelineHandle pipeline_ = InvalidPipelineHandle;
};
