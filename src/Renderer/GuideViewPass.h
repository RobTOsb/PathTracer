#pragma once

#include "RenderContext.h"

#include "Maths.h"
#include "PathTracerInterop.h"

class FrameGraph;
class PathTracerPass;
struct RenderSettings;

class GuideViewPass
{
public:
	GuideViewPass(RenderContext *renderContext, const PathTracerPass &pathTracer, const RenderSettings &settings);
	~GuideViewPass();

	void AddPasses(FrameGraph &frame);

	// Follows the path tracer to a new render resolution, dropping the history. Call with the GPU idle.
	void OnRenderResolutionChanged();

private:
	void CreateHistory();
	void DestroyHistory();

	RenderContext *renderContext_ = nullptr;
	const PathTracerPass &pathTracer_;
	const RenderSettings &settings_;

	PipelineHandle pipeline_ = InvalidPipelineHandle;
	ResourceHandle history_[2] = { InvalidResourceHandle, InvalidResourceHandle }; // RGBA16F, alternate frames
	Format outputFormat_ = Format::Unknown; // the back buffer's
	uint historyIndex_ = 0; // the one written this frame
	uint historyWidth_ = 0; // the render resolution history_ was made at
	uint historyHeight_ = 0;
	uint width_ = 0;
	uint height_ = 0;

	GuideView lastGuide_ = GUIDE_VIEW_OFF; // what last frame's history holds
	float2 lastJitter_ = { 0.0f, 0.0f };
};
