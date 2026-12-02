#include "Renderer.h"

#include "CpuProfiler.h"
#include "FrameGenerationPass.h"
#include "Streamline.h"

#include "fmtlog.h"

#include <memory>

namespace
{
	// The reference renders at the window's resolution without DLSS, leaving the DLSS mode for when it ends. Returns
	// whether DLSS-RR is on.
	bool ChooseRenderResolution(RenderContext *renderContext, Streamline &streamline, RenderSettings &settings)
	{
		const bool reference = settings.renderMode == RenderMode::Reference;
		uint32_t renderWidth = 0;
		uint32_t renderHeight = 0;
		const bool rayReconstruction = !reference && settings.dlssMode != DLSSMode::Off &&
									   streamline.IsRayReconstructionSupported() &&
									   streamline.GetOptimalRenderSize(settings.dlssMode,
																	   renderContext->GetWindowWidth(),
																	   renderContext->GetWindowHeight(),
																	   renderWidth,
																	   renderHeight);
		if (rayReconstruction)
		{
			renderContext->SetRenderResolution(renderWidth, renderHeight);
		}
		else
		{
			if (!reference)
			{
				settings.dlssMode = DLSSMode::Off;
			}
			renderContext->SetRenderResolution(0, 0);
		}
		logi("Render resolution {}x{}, output {}x{}, {}",
			 renderContext->GetRenderWidth(),
			 renderContext->GetRenderHeight(),
			 renderContext->GetWindowWidth(),
			 renderContext->GetWindowHeight(),
			 reference			 ? "reference"
			 : rayReconstruction ? "DLSS-RR on"
								 : "DLSS-RR off");
		return rayReconstruction;
	}
} // namespace

Renderer::Renderer(RenderContext *renderContext,
				   Streamline &streamline,
				   const RenderGPUScene &scene,
				   const Camera &camera,
				   RenderSettings &settings,
				   const rg::RenderGraph &graph) :
	rayReconstruction_(ChooseRenderResolution(renderContext, streamline, settings)), renderMode_(settings.renderMode),
	dlssMode_(settings.dlssMode), rrPreset_(settings.rrPreset),
	frameGeneration_(rayReconstruction_ && streamline.IsFrameGenerationSupported()),
	atmosphere_(renderContext, scene, camera, settings),
	photons_(std::make_unique<CausticPhotons>(renderContext, scene, settings)),
	pathTracer_(renderContext,
				scene,
				camera,
				settings,
				atmosphere_,
				photons_.get(),
				rayReconstruction_,
				renderMode_ == RenderMode::Reference),
	autoExposure_(renderContext, settings), bloom_(renderContext, autoExposure_.GetExposure(), camera, settings),
	lensFlare_(renderContext, scene, autoExposure_.GetExposure(), camera, settings),
	tonemap_(renderContext, autoExposure_.GetExposure(), settings),
	// The UI draws through frame generation while it is on.
	ui_(settings,
		camera,
		streamline,
		frameGeneration_ ? std::make_unique<FrameGenerationPass>(renderContext, streamline, pathTracer_) : nullptr,
		scene,
		pathTracer_,
		graph)
{
	if (rayReconstruction_)
	{
		dlss_.emplace(renderContext, streamline, pathTracer_, camera, settings);
		guideView_.emplace(renderContext, pathTracer_, settings);
	}
	// The firefly filter's threshold follows the exposure of the frame before last.
	pathTracer_.SetExposureBuffers(autoExposure_.GetTracingExposure(0), autoExposure_.GetTracingExposure(1));
	// The path tracer measures the flare's lights after the paths.
	pathTracer_.SetFlareVisibility(lensFlare_.GetVisibility());
}

bool Renderer::IsBuiltFor(const RenderSettings &settings) const
{
	// Only DLSS-RR on or off changes the pipelines (DLSS_RR) and which passes there are. Any renderer can switch to
	// the reference; leaving it, the real-time paths need DLSS-RR exactly when it was built with it. (Built in the
	// reference, it was built without, so the first switch to real-time with DLSS-RR on rebuilds.)
	return settings.renderMode == RenderMode::Reference || (settings.dlssMode != DLSSMode::Off) == rayReconstruction_;
}

bool Renderer::ApplySettings(RenderContext *renderContext, Streamline &streamline, const RenderSettings &settings)
{
	const bool reference = settings.renderMode == RenderMode::Reference;
	const bool wasReference = renderMode_ == RenderMode::Reference;
	const bool dlssChanged = settings.dlssMode != dlssMode_ || settings.rrPreset != rrPreset_;

	if (!rayReconstruction_)
	{
		// Nothing follows the DLSS mode or preset without DLSS-RR; both modes trace at the window's resolution.
		dlssMode_ = settings.dlssMode;
		rrPreset_ = settings.rrPreset;
		if (reference != wasReference)
		{
			CPU_SCOPE("Switch render mode");
			renderContext->WaitForGPUIdle();
			renderMode_ = settings.renderMode;
			pathTracer_.SetReference(reference);
			logi("Render mode: {}", reference ? "reference" : "real-time");
		}
		return true;
	}

	// The reference leaves the DLSS mode and preset for when it ends, which applies them.
	if (reference ? wasReference : (!wasReference && !dlssChanged))
	{
		return true;
	}

	// The reference traces at the window's resolution (0 x 0), the real-time paths at the DLSS mode's.
	uint32_t renderWidth = 0;
	uint32_t renderHeight = 0;
	if (!reference && !streamline.GetOptimalRenderSize(settings.dlssMode,
													   renderContext->GetWindowWidth(),
													   renderContext->GetWindowHeight(),
													   renderWidth,
													   renderHeight))
	{
		return false;
	}

	CPU_SCOPE("Apply render mode / DLSS settings");
	renderContext->WaitForGPUIdle();
	// Freed before Streamline makes it again for the new mode, size or preset, so two are never held at once, and
	// not held at all through the reference.
	streamline.FreeRayReconstruction();
	renderContext->SetRenderResolution(renderWidth, renderHeight);
	renderMode_ = settings.renderMode;
	pathTracer_.SetReference(reference);
	pathTracer_.OnRenderResolutionChanged();
	guideView_->OnRenderResolutionChanged();
	if (!reference)
	{
		// Also after the reference, so DLSS-RR starts without the history from before it.
		dlss_->SetModeAndPreset(settings.dlssMode, settings.rrPreset);
		dlssMode_ = settings.dlssMode;
		rrPreset_ = settings.rrPreset;
	}
	logi("Render resolution {}x{}, output {}x{}, {}",
		 renderContext->GetRenderWidth(),
		 renderContext->GetRenderHeight(),
		 renderContext->GetWindowWidth(),
		 renderContext->GetWindowHeight(),
		 reference ? "reference" : "DLSS-RR on");
	return true;
}

void Renderer::AddSkyPasses(FrameGraph &frame)
{
	atmosphere_.AddPasses(frame);
}

void Renderer::AddPasses(FrameGraph &frame)
{
	// DLSS-RR's output when it is on, the path tracer's radiance otherwise.
	rg::ResourceId hdr = pathTracer_.AddPasses(frame);
	const bool reference = renderMode_ == RenderMode::Reference;
	if (dlss_ && !reference)
	{
		hdr = dlss_->AddPasses(frame, hdr);
	}
	autoExposure_.AddPasses(frame, hdr);
	// The lens flare adds onto bloom's output, which is what tone mapping reads.
	const rg::ResourceId bloomed = bloom_.AddPasses(frame, hdr);
	lensFlare_.AddPasses(frame, bloomed);
	tonemap_.AddPasses(frame, bloomed);
	if (guideView_ && !reference)
	{
		guideView_->AddPasses(frame);
	}
	ui_.AddPasses(frame);
}
