#pragma once

#include "RenderContext.h"
#include "RenderGraph.h"

#include "Maths.h"
#include "PathTracerInterop.h"
#include "Scene/RenderGPUScene.h"

#include <functional>
#include <vector>

class FrameGraph;
struct RenderSettings;

class CausticPhotons
{
public:
	CausticPhotons(RenderContext *renderContext, const RenderGPUScene &scene, const RenderSettings &settings);
	~CausticPhotons();

	CausticPhotons(const CausticPhotons &) = delete;
	CausticPhotons &operator=(const CausticPhotons &) = delete;

	void Prepare(FrameConstants &constants, bool sunActive, float sunAngularRadius, uint width, uint height);

	// This frame's passes are in the graph: photons are on.
	bool IsInGraph() const
	{
		return inGraph_;
	}

	// The photons run this frame: on, with a sun and casters in view.
	bool IsActive() const
	{
		return active_;
	}

	// Rows of PHOTON_DISPATCH_WIDTH for the trace's DispatchRays.
	uint32_t GetTraceRows() const
	{
		return traceRows_;
	}

	// This frame's scratch: the texel prefix sums, the records and their count, and per pixel the receivers and splatted
	// sums. radiance is the path tracer's output, which the composite adds to.
	void AddTransients(FrameGraph &frame, rg::ResourceId radiance);

	// The frame's transients' descriptors, once the graph has placed them, for the constants' photons.
	void PlaceDescriptors(PhotonParameters &photons) const;

	// The map adapted, then scanned, before the photons are traced. writeConstants writes the frame constants if no pass
	// has yet.
	void AddMapPasses(FrameGraph &frame,
					  ResourceHandle constantBuffer,
					  const std::function<void(RenderContext &)> &writeConstants);

	// Attaches what the trace reads and writes: the map, its sums, and the records.
	void UseForTrace(rg::Pass &trace, FrameGraph &frame);

	// Attaches the receivers and the sums the paths clear and mark.
	void UseForPaths(rg::Pass &paths);

	// The photons splatted onto the receivers the paths marked, and added to the radiance.
	void AddCompositePasses(FrameGraph &frame, ResourceHandle constantBuffer);

private:
	enum Pass
	{
		PassUpdate,
		PassScanBlocks,
		PassScanTotals,
		PassSplat,
		PassComposite,
		PassCount
	};

	// Prepare's constants, leaving constants.photons off whenever photons do not run this frame.
	void PrepareMap(FrameConstants &constants, bool sunActive, float sunAngularRadius);
	// The buffers kept from frame to frame, made zeroed on first use.
	void CreateBuffers();
	PhotonPassConstants PassConstantsForFrame() const;
	uint DescriptorIndex(rg::ResourceId resource) const;
	// Binds a photon map pass, with this frame's transients' descriptors in its constants.
	void BindPass(RenderContext &rc, Pass pass, ResourceHandle constantBuffer) const;

	RenderContext *renderContext_ = nullptr;
	const RenderGPUScene &scene_;
	const RenderSettings &settings_;

	PipelineHandle pipelines_[PassCount] = {};

	// Kept from frame to frame: the map's shares (two, last frame's and this one's), the block sums (whose total the next
	// update reads), the feedback and the coverage (and its sums, two).
	ResourceHandle density_[2] = { InvalidResourceHandle, InvalidResourceHandle };
	ResourceHandle blockPrefix_ = InvalidResourceHandle;
	ResourceHandle feedback_ = InvalidResourceHandle;
	ResourceHandle coverage_ = InvalidResourceHandle;
	ResourceHandle coverageSums_ = InvalidResourceHandle;
	// The caster rectangles, one upload buffer per frame in flight.
	std::vector<ResourceHandle> rects_;
	std::vector<RenderGPUScene::PhotonCaster> casters_;
	std::vector<GpuPhotonRect> rectData_;

	// The map's state: a change of its plane or square starts it over.
	bool mapValid_ = false; // photons ran last frame with this map
	bool reset_ = false; // this frame's map starts over
	uint parity_ = 0; // which of the two shares and coverage sums is this frame's
	uint resetCount_ = 0;
	bool adaptive_ = true; // the last frame's PhotonSettings::adaptive
	float3 sunDirection_ = { 0.0f, 0.0f, 0.0f };
	float2 mapOrigin_ = { 0.0f, 0.0f };
	float mapScale_ = 0.0f;

	// This frame.
	bool inGraph_ = false;
	bool active_ = false;
	uint32_t traceRows_ = 0;
	uint width_ = 0;
	uint height_ = 0;
	PhotonPassConstants passConstants_ = {};
	const rg::RenderGraph *graph_ = nullptr;
	rg::ResourceId radiance_;
	rg::ResourceId texelPrefix_;
	rg::ResourceId records_;
	rg::ResourceId recordCount_;
	rg::ResourceId receivers_;
	rg::ResourceId caustics_;
};
