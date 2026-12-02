#pragma once

#include "RenderContext.h"

class Camera;
class FrameGraph;
class GeometryStreamer;
class RenderGPUScene;
class TextureStreamer;
struct RenderSettings;

class TextureFeedbackPass
{
public:
	// Traces while either streamer streams: the textures' footprints for the texture streamer, the cluster LOD groups
	// the camera sees for the geometry streamer, whose feedback buffer the LOD selection filled earlier in the frame.
	TextureFeedbackPass(RenderContext *renderContext,
						const RenderGPUScene &scene,
						TextureStreamer &streamer,
						GeometryStreamer &geometryStreamer,
						const Camera &camera,
						const RenderSettings &settings);

	void AddPasses(FrameGraph &frame);

private:
	const RenderGPUScene &scene_;
	TextureStreamer &streamer_;
	GeometryStreamer &geometryStreamer_;
	const Camera &camera_;
	const RenderSettings &settings_;
	PipelineHandle pipeline_ = InvalidPipelineHandle;
};
