#include "PathTracerPass.h"

#include "Camera.h"
#include "CausticPhotons.h"
#include "FrameGraph.h"
#include "RenderSettings.h"
#include "Scene/RenderGPUScene.h"
#include "SkyAtmospherePass.h"

#include "DLSSUtil.h"

#include "fmtlog.h"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <math.h>
#include <stdexcept>

#undef min
#undef max

namespace
{
	// HitPayload in PathTracer/RayTracing.slang, which carries the hit's motion under DLSS_RR.
	constexpr uint32_t kMaxPayloadSizeInBytes = 48;
	constexpr uint32_t kMaxPayloadSizeInBytesRR = 56;

	// Halton phases before the jitter repeats. The DLSS guide asks for 8 * (output / render)^2, so
	// 72 at Ultra Performance, and the RR guide for at least 32 with no reason to limit it.
	constexpr uint32_t kJitterPhaseCount = 128;
} // namespace

PathTracerPass::PathTracerPass(RenderContext *renderContext,
							   const RenderGPUScene &scene,
							   const Camera &camera,
							   const RenderSettings &settings,
							   const SkyAtmospherePass &atmosphere,
							   CausticPhotons *photons,
							   bool rayReconstruction,
							   bool reference) :
	renderContext_(renderContext), scene_(scene), camera_(camera), settings_(settings), atmosphere_(atmosphere),
	rayReconstruction_(rayReconstruction), reference_(reference), photons_(photons)
{
	serSupported_ = renderContext->GetShaderExecutionReorderingSupport().supported;

	// Build the pipeline the settings start with now rather than on the first frame.
	SelectPipeline();

	width_ = renderContext->GetRenderWidth();
	height_ = renderContext->GetRenderHeight();

	if (reference_)
	{
		accumulation_ = CreateTarget(Format::R32G32B32A32_FLOAT, "PathTracer_Accumulation");
	}

	CreateHistoryTargets();

	frameConstants_.resize(renderContext->GetFramesInFlight());
	for (ResourceHandle &constants: frameConstants_)
	{
		constants = renderContext->CreateConstantBuffer(sizeof(FrameConstants), "PathTracer_FrameConstants");
	}
}

PathTracerPass::~PathTracerPass()
{
	DestroyHistoryTargets();
	if (accumulation_ != InvalidResourceHandle)
	{
		renderContext_->DestroyResource(accumulation_);
	}
	for (ResourceHandle constants: frameConstants_)
	{
		renderContext_->DestroyResource(constants);
	}
}

void PathTracerPass::CreateHistoryTargets()
{
	if (!HasGuides())
	{
		return;
	}
	// The guides the paths read back the next frame; the rest are the frame graph's.
	specularHitDistance_ = CreateTarget(Format::R16_FLOAT, "PathTracer_SpecularHitDistance");
	psrOutcome_ = CreateTarget(Format::R16_FLOAT, "PathTracer_PsrOutcome");

	BufferDesc cameraStateDesc = {};
	cameraStateDesc.sizeInBytes = static_cast<uint64_t>(width_) * height_ * sizeof(GpuCameraState);
	cameraStateDesc.structureByteStride = sizeof(GpuCameraState);
	cameraStateDesc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	cameraStateDesc.debugName = "PathTracer_CameraState";
	cameraState_ = renderContext_->CreateBuffer(cameraStateDesc, ResourceViewType::UnorderedAccess);
}

void PathTracerPass::DestroyHistoryTargets()
{
	for (ResourceHandle *target: { &specularHitDistance_, &psrOutcome_, &cameraState_ })
	{
		if (*target != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(*target);
			*target = InvalidResourceHandle;
		}
	}
}

void PathTracerPass::SetReference(bool reference)
{
	if (reference == reference_)
	{
		return;
	}
	// The caller has waited for the GPU. What only one mode reads goes before the other's is made, so the two are
	// never held at once: the guides read back the next frame for DLSS-RR, the reference's sum.
	DestroyHistoryTargets();
	if (accumulation_ != InvalidResourceHandle)
	{
		renderContext_->DestroyResource(accumulation_);
		accumulation_ = InvalidResourceHandle;
	}
	reference_ = reference;
	width_ = renderContext_->GetRenderWidth();
	height_ = renderContext_->GetRenderHeight();
	if (reference_)
	{
		accumulation_ = CreateTarget(Format::R32G32B32A32_FLOAT, "PathTracer_Accumulation");
		accumulatedSamples_ = 0; // starts the sum over
	}
	CreateHistoryTargets();
	// Its pipeline now, rather than in the first frame's recording.
	SelectPipeline();
}

void PathTracerPass::OnRenderResolutionChanged()
{
	const uint width = renderContext_->GetRenderWidth();
	const uint height = renderContext_->GetRenderHeight();
	if (width == width_ && height == height_)
	{
		return;
	}
	// The old ones go first, so the two sizes are never held at once. The caller has waited for the GPU.
	DestroyHistoryTargets();
	width_ = width;
	height_ = height;
	CreateHistoryTargets();
}

const PathTracerPass::Pipeline *PathTracerPass::SelectPipeline()
{
	const bool atmosphere = atmosphere_.IsEnabled();
	const bool inlineShadows = settings_.inlineShadowRays;
	// The guides are only traced for ray reconstruction.
	const bool psr = HasGuides() && settings_.primarySurfaceReplacement;
	const bool sgLightTree = settings_.lights.sgImportance;

	// A failed opacity micromap or SER compile is logged once, and the pipeline without them takes over.
	if (settings_.opacityMicromaps && scene_.HasOpacityMicromaps() && !ommFailed_)
	{
		const bool ser = settings_.shaderExecutionReordering && serSupported_ && !serFailed_;
		if (const Pipeline *pipeline = GetPipeline(ser, atmosphere, inlineShadows, true, psr, sgLightTree))
		{
			return pipeline;
		}
		loge("Failed to create the opacity micromap pipeline, tracing without them");
		ommFailed_ = true;
	}

	if (settings_.shaderExecutionReordering && serSupported_ && !serFailed_)
	{
		if (const Pipeline *pipeline = GetPipeline(true, atmosphere, inlineShadows, false, psr, sgLightTree))
		{
			return pipeline;
		}
		loge("Failed to create the shader execution reordering pipeline, falling back to TraceRay");
		serFailed_ = true;
	}

	const Pipeline *pipeline = GetPipeline(false, atmosphere, inlineShadows, false, psr, sgLightTree);
	if (pipeline == nullptr)
	{
		throw std::runtime_error("Failed to create the path tracing pipeline (see the shader log above).");
	}
	return pipeline;
}

const PathTracerPass::Pipeline *PathTracerPass::GetPipeline(bool shaderExecutionReordering,
															bool atmosphere,
															bool inlineShadows,
															bool opacityMicromaps,
															bool psr,
															bool sgLightTree)
{
	// The reference and the real-time pipelines both stay once made, so switching between them only compiles the first
	// time.
	// Clustered geometry costs traversal a little, so only scenes tracing cluster LODs have it.
	const bool clustered = scene_.HasClusteredGeometry();
	Pipeline &pipeline =
			pipelines_[reference_ ? 1 : 0][shaderExecutionReordering ? 1 : 0][atmosphere ? 1 : 0][inlineShadows ? 1 : 0]
					  [opacityMicromaps ? 1 : 0][psr ? 1 : 0][sgLightTree ? 1 : 0][clustered ? 1 : 0];
	if (pipeline.pipeline == InvalidPipelineHandle)
	{
		pipeline = CreatePipeline(shaderExecutionReordering,
								  atmosphere,
								  inlineShadows,
								  opacityMicromaps,
								  psr,
								  sgLightTree,
								  clustered);
	}
	return pipeline.pipeline != InvalidPipelineHandle ? &pipeline : nullptr;
}

PathTracerPass::Pipeline PathTracerPass::CreatePipeline(bool shaderExecutionReordering,
														bool atmosphere,
														bool inlineShadows,
														bool opacityMicromaps,
														bool psr,
														bool sgLightTree,
														bool clusteredGeometry) const
{
	RaytracingPipelineDesc desc = {};
	desc.exports = { "RayGen", "PhotonRayGen", "FlareRayGen", "Miss", "ClosestHit", "AnyHit" };
	desc.hitGroups = { RaytracingHitGroup{ "HitGroup", "ClosestHit", "AnyHit", "" } };
	// Inline shadow rays are ray queries, so that permutation has no shadow shaders.
	if (!inlineShadows)
	{
		desc.exports.insert(desc.exports.end(), { "ShadowMiss", "ShadowClosestHit", "ShadowAnyHit" });
		desc.hitGroups.push_back(RaytracingHitGroup{ "ShadowHitGroup", "ShadowClosestHit", "ShadowAnyHit", "" });
	}
	desc.maxPayloadSizeInBytes = HasGuides() ? kMaxPayloadSizeInBytesRR : kMaxPayloadSizeInBytes;
	desc.maxAttributeSizeInBytes = 8; // triangle barycentrics
	desc.maxTraceRecursionDepth = 1; // primary and shadow rays are both traced from raygen
	if (HasGuides())
	{
		desc.defines.push_back("DLSS_RR");
	}
	if (psr)
	{
		desc.defines.push_back("PSR");
	}
	if (reference_)
	{
		desc.defines.push_back("REFERENCE");
	}
	if (atmosphere)
	{
		desc.defines.push_back("ATMOSPHERE");
	}
	if (inlineShadows)
	{
		desc.defines.push_back("INLINE_SHADOWS");
	}
	if (sgLightTree)
	{
		desc.defines.push_back("SG_LIGHT_TREE");
	}
	if (shaderExecutionReordering)
	{
		// HitObject and MaybeReorderThread are Shader Model 6.9.
		desc.defines.push_back("SER");
		desc.profile = "lib_6_9";
	}
	if (opacityMicromaps)
	{
		// So are the ray query flags that let the inline rays meet micromaps.
		desc.defines.push_back("OPACITY_MICROMAPS");
		desc.profile = "lib_6_9";
		desc.allowOpacityMicromaps = true;
	}
	if (clusteredGeometry)
	{
		// The ray query flag for the cluster acceleration structures is Shader Model 6.9 too.
		desc.defines.push_back("CLUSTERED_GEOMETRY");
		desc.profile = "lib_6_9";
		desc.allowClusteredGeometry = true;
	}

	Pipeline result;
	result.opacityMicromaps = opacityMicromaps;
	result.pipeline = renderContext_->CreateRaytracingPipeline(PATHTRACER_SHADER_DIR "PathTracer.slang", desc);
	if (result.pipeline == InvalidPipelineHandle)
	{
		return result;
	}

	// The paths' table, the photons' and the lens flare's, which differ only in their ray generation shader.
	auto createTable = [&](const char *rayGen)
	{
		ShaderTableHandle table = renderContext_->CreateShaderTable(result.pipeline);
		renderContext_->AddRayGenShaderRecord(table, rayGen);
		// Record order matches STANDARD_RAY_INDEX and SHADOW_RAY_INDEX in PathTracer/RayTracing.slang.
		renderContext_->AddMissShaderRecord(table, "Miss");
		renderContext_->AddHitGroupShaderRecord(table, "HitGroup");
		if (!inlineShadows)
		{
			renderContext_->AddMissShaderRecord(table, "ShadowMiss");
			renderContext_->AddHitGroupShaderRecord(table, "ShadowHitGroup");
		}
		renderContext_->BuildShaderTable(table);
		return table;
	};
	result.shaderTable = createTable("RayGen");
	result.photonShaderTable = createTable("PhotonRayGen");
	result.flareShaderTable = createTable("FlareRayGen");
	return result;
}

uint PathTracerPass::DescriptorIndex(rg::ResourceId resource) const
{
	return resource.IsValid() ? renderContext_->GetResourceViewInfo(graph_->GetHandle(resource)).descriptorIndex
							  : INVALIDDESCRIPTORHANDLE;
}

void PathTracerPass::BindRaytracing(rg::PassContext &ctx,
									const Pipeline &pipeline,
									ResourceHandle constantBuffer,
									bool atmosphere) const
{
	RenderContext &rc = ctx.rc;
	rc.SetRaytracingPipeline(pipeline.pipeline);
	rc.SetRaytracingConstantBuffer(0, constantBuffer);
	rc.SetRaytracingSRV(0, scene_.GetTLASSRV(pipeline.opacityMicromaps));
	// Scene buffers are root SRVs, registers must match PathTracer/Resources.slang.
	rc.SetRaytracingSRV(1, scene_.GetPrimitiveBuffer());
	rc.SetRaytracingSRV(2, scene_.GetStreamBuffer(GPUStream::Index));
	rc.SetRaytracingSRV(3, scene_.GetVertexBuffer());
	rc.SetRaytracingSRV(4, scene_.GetMaterialBuffer());
	rc.SetRaytracingSRV(5, scene_.GetLightBuffer());
	rc.SetRaytracingSRV(6, Handle(scene_.GetLightTreeNodeBuffer()));
	rc.SetRaytracingSRV(7, Handle(scene_.GetLightLeafBuffer()));
	rc.SetRaytracingSRV(8, scene_.GetEmitterBuffer());
	rc.SetRaytracingSRV(10, Handle(scene_.GetLightTreeLeafLightBuffer()));
	rc.SetRaytracingSRV(13, Handle(scene_.GetLightPowerBuffer()));
	rc.SetRaytracingSRV(14, scene_.GetLightEmitterBuffer());
	rc.SetRaytracingSRV(15, scene_.GetEmissionScaleBuffer());
	if (HasGuides())
	{
		rc.SetRaytracingSRV(16, scene_.GetPreviousTransformBuffer());
	}

	if (atmosphere)
	{
		// The pass read it, so it comes as its SRV.
		rc.SetRaytracingSRV(11, ctx.Get(atmosphere_.GetSkyViewLUT()));
		rc.SetRaytracingSRV(12, Handle(atmosphere_.GetSceneLighting()));
	}

	// The output, the guides and the camera state, in their u0..u8 register order. The photon trace binds them too,
	// though only the paths write them.
	const ResourceHandle targets[] = { Handle(output_),
									   Handle(guides_.diffuseAlbedo),
									   Handle(guides_.specularAlbedo),
									   Handle(guides_.normalRoughness),
									   Handle(guides_.motionVectors),
									   Handle(guides_.depth),
									   specularHitDistance_,
									   Handle(guides_.specularMotionVectors),
									   cameraState_ };
	const uint32_t targetCount = HasGuides() ? 9 : 1;
	for (uint32_t i = 0; i < targetCount; ++i)
	{
		rc.SetRaytracingUAV(i, targets[i]);
	}
	rc.SetRaytracingUAV(9, Handle(deferredBranches_));
	if (HasGuides())
	{
		rc.SetRaytracingUAV(10, Handle(guides_.shadowChanges));
		rc.SetRaytracingUAV(11, Handle(guides_.responsivity));
		rc.SetRaytracingUAV(12, psrOutcome_);
	}
	if (reference_)
	{
		rc.SetRaytracingUAV(1, accumulation_);
	}
}

ResourceHandle PathTracerPass::CreateTarget(Format format, const char *debugName) const
{
	TextureDesc desc = {};
	desc.width = width_;
	desc.height = height_;
	desc.format = format;
	desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	desc.debugName = debugName;
	return renderContext_->CreateTexture(desc, ResourceViewType::UnorderedAccess);
}

rg::ResourceId PathTracerPass::CreateTransientTarget(FrameGraph &frame, Format format, const char *debugName) const
{
	TextureDesc desc = {};
	desc.width = width_;
	desc.height = height_;
	desc.format = format;
	desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	desc.debugName = debugName;
	return frame.graph.CreateTexture(desc, ResourceViewType::UnorderedAccess);
}

rg::ResourceId PathTracerPass::AddPasses(FrameGraph &frame)
{
	graph_ = &frame.graph;
	output_ = {};
	guides_ = {};
	deferredBranches_ = {};
	RenderContext *renderContext = &frame.rc;
	if (!scene_.HasGeometry())
	{
		return {};
	}

	// The exposure copy two frames old (the graph waits for the frame that wrote it), never last frame's, which its
	// graphics work may still be writing.
	const ResourceHandle exposure = exposure_[renderContext->GetCurrentFrame() & 1u];

	// Index 0 of the Halton sequence is the pixel corner, so start at 1.
	jitter_ = HasGuides() ? dlssJitter(jitterIndex_ % kJitterPhaseCount + 1) : float2(0.0f, 0.0f);
	++jitterIndex_;

	FrameConstants constants = {};
	constants.invView = InvertMatrix(camera_.GetViewMatrix());
	constants.invProj = InvertMatrix(camera_.GetProjectionMatrix());
	constants.viewProj = camera_.GetViewMatrix() * camera_.GetProjectionMatrix();
	constants.prevViewProj = camera_.GetPreviousViewMatrix() * camera_.GetPreviousProjectionMatrix();
	const float4x4 prevInvView = InvertMatrix(camera_.GetPreviousViewMatrix());
	constants.prevCameraPosition = { prevInvView._41, prevInvView._42, prevInvView._43 };
	constants.jitter = jitter_;

	// Sun disc of angular radius r. 1 - cos(r) = 2 sin^2(r / 2) stays accurate for the tiny
	// physical sun; the disc's radiance is its irradiance spread over the solid angle.
	const SunSettings &sun = settings_.sun;
	const float3 irradiance = sun.colour * sun.intensity;
	const float halfRadius = 0.5f * DegreesToRadians(sun.angularRadiusDegrees);
	const float oneMinusCosMax = 2.0f * sinf(halfRadius) * sinf(halfRadius);
	const bool sunIsDelta = oneMinusCosMax < 1.0e-12f;
	const float solidAngle = 2.0f * Pi * oneMinusCosMax;

	constants.sunDirection = NormaliseFloat3Copy(sun.GetDirection());
	constants.sunIsDelta = sunIsDelta ? 1u : 0u;
	constants.sunOneMinusCosMax = sunIsDelta ? 0.0f : oneMinusCosMax;
	constants.sunRadiance = sunIsDelta ? irradiance : irradiance * (1.0f / solidAngle);
	constants.sunPdf = sunIsDelta ? 1.0f : 1.0f / solidAngle;

	// Split next event estimation evenly between the environment (the sun and the sky) and the light buffer when both
	// emit, otherwise give it all to whichever does. The sky's share of the environment's is its minimum, which each
	// vertex raises by the sky's and the sun's irradiance there (EnvironmentProbabilities), all of it once the sun has
	// set.
	const LightSettings &lights = settings_.lights;
	const bool atmosphere = atmosphere_.IsEnabled();
	const bool sunActive = std::max({ irradiance.x, irradiance.y, irradiance.z }) > 0.0f &&
						   (!atmosphere || atmosphere_.IsSunAboveHorizon());
	const bool lightsActive = lights.enabled && scene_.GetLightCount() > 0;
	constants.lightCount = lightsActive ? scene_.GetLightCount() : 0u;
	constants.lightSampling = static_cast<uint>(lights.sampling);
	constants.lightTreeBounces = static_cast<uint>(std::max(lights.treeBounces, 0));
	constants.lightTreePowerMix = std::clamp(lights.treePowerMix, 0.0f, 1.0f);
	constants.lightTreeLeafLevel = std::max(scene_.GetLightTreeDepth(), 1u) - 1;
	constants.lightTreeLightCount = scene_.GetLightTreeLightCount();
	constants.lightTreeLeafSize = scene_.GetLightTreeLeafSize();
	constants.lightTreeOrigin = scene_.GetLightTreeOrigin();
	// The two-level hierarchy's tables, bindless; the stand-ins keep the descriptors valid for the single-level tree.
	constants.lightTreeBlasLeafSize = scene_.GetLightTreeBlasLeafSize();
	constants.lightTreeTlasEntryOffset = scene_.GetLightTreeTlasEntryOffset();
	{
		const ResourceHandle blases = scene_.GetLightTreeBlasBuffer();
		const ResourceHandle lightBlas = scene_.GetLightTreeLightBlasBuffer();
		constants.lightTreeBlases = blases != InvalidResourceHandle
											? renderContext->GetResourceViewInfo(blases).descriptorIndex
											: INVALIDDESCRIPTORHANDLE;
		constants.lightTreeLightBlas = lightBlas != InvalidResourceHandle
											   ? renderContext->GetResourceViewInfo(lightBlas).descriptorIndex
											   : INVALIDDESCRIPTORHANDLE;
	}
	constants.lightTreeStep = scene_.GetLightTreeStep();
	const rg::ResourceId skyImportance = atmosphere ? atmosphere_.GetSkyImportance() : rg::ResourceId{};
	const bool skyActive = skyImportance.IsValid() && settings_.atmosphere.skySampleShare > 0.0f &&
						   std::max({ irradiance.x, irradiance.y, irradiance.z }) > 0.0f;
	const float environmentProbability = sunActive || skyActive ? (lightsActive ? 0.5f : 1.0f) : 0.0f;
	const float skyShare = !skyActive  ? 0.0f
						   : sunActive ? std::clamp(settings_.atmosphere.skySampleShare, 0.0f, 1.0f)
									   : 1.0f;
	// A transient, whose descriptor the first pass to run fills in.
	constants.skyImportance = INVALIDDESCRIPTORHANDLE;
	constants.skySelectProbability = environmentProbability * skyShare;
	constants.sunSelectProbability = sunActive ? environmentProbability - constants.skySelectProbability : 0.0f;
	const bool flare = settings_.lensFlare.enabled && flare_.candidateCount > 0;
	constants.flareCandidates =
			flare ? renderContext->GetResourceViewInfo(flare_.candidates).descriptorIndex : INVALIDDESCRIPTORHANDLE;
	constants.flareSamples =
			flare ? renderContext->GetResourceViewInfo(flare_.samples).descriptorIndex : INVALIDDESCRIPTORHANDLE;
	constants.flareResults =
			flare ? renderContext->GetResourceViewInfo(flare_.results).descriptorIndex : INVALIDDESCRIPTORHANDLE;
	constants.flareCandidateCount = flare ? flare_.candidateCount : 0;
	constants.lightTreeGlossyBounces = static_cast<uint>(std::max(lights.glossyImportanceBounces, 0));
	constants.lightTreeFarFieldSharpness = lights.farFieldImportance ? lights.farFieldSharpness : FLT_MAX;
	constants.lightTreeDiffuseOnlyAlpha =
			lights.diffuseOnlyRoughLobes ? lights.diffuseOnlyRoughness * lights.diffuseOnlyRoughness : FLT_MAX;

	// Tokuyoshi and Kaplanyan's kernel, 2 * sigma^2 of the pixel filter, and their alpha^2 cap.
	// The reference leaves it out unless asked to keep the real-time approximations.
	const bool approximations = !reference_ || settings_.reference.approximations;
	const SpecularAASettings &specularAA = settings_.specularAA;
	const bool specularAAEnabled = specularAA.enabled && approximations;
	constants.specularAAVariance = specularAAEnabled ? 2.0f * 0.15915494f * std::max(specularAA.strength, 0.0f) : 0.0f;
	constants.specularAANormalMapScale =
			specularAAEnabled && specularAA.normalMaps ? std::max(specularAA.strength, 0.0f) : 0.0f;
	constants.specularAAMaxVariance = std::max(specularAA.maxVariance, 0.0f);
	constants.specularAAGlass = specularAA.glass ? 1u : 0u;
	constants.specularAAResolvedTurn = specularAA.sharpRadiusPixels > 0.0f ? 1.0f / specularAA.sharpRadiusPixels : 0.0f;

	// Enough bits to tell every material row apart, up to the 16 that MaybeReorderThread honours.
	uint hintBits = 0;
	while (hintBits < 16 && (1u << hintBits) < scene_.GetMaterialCount())
	{
		++hintBits;
	}
	constants.serCoherenceHintBits = hintBits;
	constants.shadowInstanceMask = settings_.blendedShadows ? 0xFFu : 0xFFu & ~static_cast<uint>(INSTANCE_MASK_BLENDED);
	constants.blendGuides = settings_.blendGuides && scene_.HasBlendedInstances() ? 1u : 0u;
	constants.materialOverrides = (settings_.specularMaterials ? 0u : MATERIAL_OVERRIDE_NO_SPECULAR) |
								  (settings_.transmissiveMaterials ? 0u : MATERIAL_OVERRIDE_NO_TRANSMISSION) |
								  (settings_.specularMultiScatter ? 0u : MATERIAL_OVERRIDE_NO_MULTISCATTER);

	// One pixel's angle at the render resolution. DLSS reconstructs at the output resolution, so the
	// texture footprint shrinks by render / output width, the usual upscaler mip bias.
	constants.rayConePixelSpread = atanf(2.0f * tanf(0.5f * camera_.GetFovY()) / static_cast<float>(height_));
	constants.rayConeBsdfSpread = settings_.rayConeBsdfSpread;
	const float upscalerBias = log2f(static_cast<float>(width_) / static_cast<float>(renderContext->GetWindowWidth()));
	constants.textureLodScale = settings_.rayConeTextureLod ? exp2f(settings_.textureLodBias + upscalerBias) : 0.0f;
	constants.anisotropicSegments = static_cast<uint>(std::max(settings_.anisotropicSegments, 0));
	// TracePath counts splits in 7 bits.
	constants.glassReflectionSplits = static_cast<uint>(std::clamp(settings_.glassReflectionSplits, 0, 15));
	constants.opaqueAlphaDiffuseBounces = settings_.opaqueAlphaDiffuseBounces > 0 && approximations
												  ? static_cast<uint>(settings_.opaqueAlphaDiffuseBounces)
												  : UINT32_MAX;
	constants.reducedMaterialDiffuseBounces = settings_.reducedMaterialDiffuseBounces > 0 && approximations
													  ? static_cast<uint>(settings_.reducedMaterialDiffuseBounces)
													  : UINT32_MAX;
	constants.reflectionMinProbability = std::clamp(settings_.reflectionMinProbability, 0.0f, 0.95f);
	const float reflectionMaxRoughness = std::clamp(settings_.reflectionMinProbabilityMaxRoughness, 0.0f, 1.0f);
	constants.reflectionMinProbabilityMaxAlpha = reflectionMaxRoughness * reflectionMaxRoughness;
	constants.subsurfaceComponents = (settings_.subsurfaceZeroScattering ? SUBSURFACE_ZERO_SCATTERING : 0u) |
									 (settings_.subsurfaceSingleScattering ? SUBSURFACE_SINGLE_SCATTERING : 0u) |
									 (settings_.subsurfaceMultipleScattering ? SUBSURFACE_MULTIPLE_SCATTERING : 0u);
	constants.subsurfaceRadiusScale = std::max(settings_.subsurfaceRadiusScale, 0.0f);
	constants.diffuseRoughnessScale = std::clamp(settings_.diffuseRoughnessScale, 0.0f, 1.0f);
	constants.opacityMicromap2StateScene =
			scene_.HasOpacityMicromaps() ? scene_.GetOpacityMicromap2StateTLASIndex() : 0u;
	constants.opacityMicromap2StateBounce = settings_.opacityMicromap2StateBounce >= 0
													? static_cast<uint>(settings_.opacityMicromap2StateBounce)
													: UINT32_MAX;
	constants.guideSamples = static_cast<uint>(std::clamp(settings_.guideSamples, 0, 8));

	constants.skyRadiance = settings_.skyColour * settings_.skyIntensity;

	constants.psrMaxRoughness = settings_.psrMaxRoughness;
	constants.psrStrongerLobe = settings_.psrStrongerLobe ? 1u : 0u;
	constants.psrMaxMinification = settings_.psrCurvedSurfaces ? std::max(settings_.psrMaxMinification, 1.0f) : -1.0f;
	constants.specularHitDistanceRay = settings_.specularHitDistanceRay ? 1u : 0u;
	constants.specularHitDistanceHoldRoughness =
			settings_.holdSpecularHitDistance ? settings_.holdHitDistanceMaxRoughness : -1.0f;
	constants.specularMotionMaxRoughness = settings_.specularMotionMaxRoughness;
	constants.psrSky = settings_.psrSky ? 1u : 0u;
	// Only Preset F reads the mask, so no other preset pays for it.
	if (settings_.rrPreset == DLSSRayReconstructionPreset::PresetF)
	{
		constants.reflectionResponsivity = settings_.reflectionResponsivity;
		constants.reflectionResponsivityMaxRoughness = std::max(settings_.reflectionResponsivityMaxRoughness, 1e-3f);
	}

	if (atmosphere)
	{
		const SkyAtmospherePass::SceneAir air = atmosphere_.GetSceneAir();
		const AtmosphereSettings &atmosphereSettings = settings_.atmosphere;
		constants.atmosphereRayleighScattering = air.rayleighScattering;
		constants.atmosphereMieScattering = air.mieScattering;
		constants.atmosphereExtinction = air.extinction;
		constants.atmosphereMiePhaseG = atmosphereSettings.miePhaseG;
		constants.atmosphereViewHeight = atmosphere_.GetViewHeight();
		constants.atmosphereBottomRadius = atmosphere_.GetParameters().bottomRadius;
		// Rays that leave the scene cross about its diameter of air before reaching the sky.
		const float3 extent = scene_.GetBoundsMax() - scene_.GetBoundsMin();
		constants.atmosphereMissDistance = std::max(sqrtf(Dot(extent, extent)), 1.0e-3f);
		constants.atmosphereInScatterSegments = static_cast<uint>(std::max(atmosphereSettings.inScatterSegments, 0));
		constants.atmosphereVolumetricShadows = atmosphereSettings.volumetricShadows ? 1u : 0u;
		constants.atmosphereSkyVisibility = atmosphereSettings.skyVisibility ? 1u : 0u;
		constants.atmosphereSkyVisibilityDistance =
				atmosphereSettings.skyVisibilityDistance > 0.0f ? atmosphereSettings.skyVisibilityDistance : FLT_MAX;
		constants.atmosphereFogGuides = atmosphereSettings.fogGuides ? 1u : 0u;
		constants.clouds = atmosphere_.GetCloudParameters();
	}
	constants.frameIndex = renderContext->GetCurrentFrame();
	if (photons_ != nullptr && !reference_)
	{
		photons_->Prepare(constants, sunActive, halfRadius * 2.0f, width_, height_);
	}
	// TracePath keeps the diffuse bounces in 4 bits, up to one past the budget.
	constants.maxDiffuseBounces = static_cast<uint>(std::clamp(settings_.maxDiffuseBounces, 0, kMaxBounces));
	constants.maxSpecularBounces = static_cast<uint>(std::clamp(settings_.maxSpecularBounces, 0, kMaxBounces));
	constants.samplesPerFrame = static_cast<uint>(std::clamp(settings_.samplesPerPixel, 1, kMaxSamplesPerPixel));

	// RTXPT's threshold scale, with its middle grey's radiance from the exposure in the shader. The reference keeps it
	// only with its approximations, where auto exposure makes it follow the image (RTXPT has the same caveat).
	constants.fireflyFilterThreshold =
			settings_.fireflyFilter && approximations
					? std::max(settings_.fireflyFilterThreshold, 0.0f) * (1000.0f / sqrtf(0.18f))
					: 0.0f;
	constants.exposureBuffer = exposure != InvalidResourceHandle
									   ? renderContext->GetResourceViewInfo(exposure).descriptorIndex
									   : INVALIDDESCRIPTORHANDLE;
	// After the scene's AddAccelerationStructurePasses, which wrote this frame's last frame positions.
	const ResourceHandle skinnedBases = scene_.GetSkinnedPrimitiveBaseBuffer();
	const ResourceHandle previousSkinned = scene_.GetPreviousSkinnedPositionBuffer();
	const bool skinnedMotion = skinnedBases != InvalidResourceHandle && previousSkinned != InvalidResourceHandle;
	constants.skinnedPrimitiveBases =
			skinnedMotion ? renderContext->GetResourceViewInfo(skinnedBases).descriptorIndex : INVALIDDESCRIPTORHANDLE;
	constants.previousSkinnedPositions = skinnedMotion
												 ? renderContext->GetResourceViewInfo(previousSkinned).descriptorIndex
												 : INVALIDDESCRIPTORHANDLE;

	if (reference_)
	{
		// Anything the image depends on starts the sum over: the constants, but for those that change every frame
		// whatever else does, the atmosphere's LUTs (the sun is in the constants), and the UI's restart.
		FrameConstants key = constants;
		key.prevViewProj = {};
		key.prevCameraPosition = {};
		key.frameIndex = 0;
		key.opacityMicromap2StateScene = 0;
		key.previousScene = 0;
		key.samplesPerFrame = 0; // the reference's own, set below
		key.photons.rects = 0; // a buffer per frame in flight
		key.exposureBuffer = 0; // the exposure copy of the frame before last, by frame parity
		key.previousSkinnedPositions = 0; // a buffer per frame in flight
		const ReferenceSettings &reference = settings_.reference;
		if (accumulatedSamples_ == 0 || std::memcmp(&key, &accumulationKey_, sizeof(key)) != 0 ||
			std::memcmp(&atmosphere_.GetParameters(), &accumulationAtmosphere_, sizeof(AtmosphereParameters)) != 0 ||
			reference.restartCount != accumulationRestartCount_)
		{
			accumulationKey_ = key;
			accumulationAtmosphere_ = atmosphere_.GetParameters();
			accumulationRestartCount_ = reference.restartCount;
			accumulatedSamples_ = 0;
			accumulationStart_ = std::chrono::steady_clock::now();
			accumulationSeconds_ = 0.0f;
		}

		// Done: no more paths, but the output is a transient, so the dispatch still writes the mean.
		const uint target = static_cast<uint>(std::max(reference.samples, 0));
		uint samples = 0;
		if (target == 0 || accumulatedSamples_ < target)
		{
			samples = static_cast<uint>(std::max(reference.samplesPerFrame, 1));
			if (target > 0)
			{
				samples = std::min(samples, target - accumulatedSamples_);
			}
		}
		constants.referenceSampleCount = accumulatedSamples_;
		constants.samplesPerFrame = samples;
		if (samples > 0)
		{
			accumulatedSamples_ += samples;
			// Up to when this frame is recorded, not when the GPU finishes it.
			accumulationSeconds_ =
					std::chrono::duration<float>(std::chrono::steady_clock::now() - accumulationStart_).count();
		}
	}

	const Pipeline *pipeline = SelectPipeline();

	// Moving shadows are found against last frame's TLAS of the kind this pipeline's shadow rays trace.
	if (HasGuides() && settings_.shadowChangeMask && scene_.MovedSinceLastFrame())
	{
		constants.shadowChanges = 1;
		constants.previousScene =
				renderContext->GetResourceViewInfo(scene_.GetPreviousShadowTLASSRV(pipeline->opacityMicromaps))
						.descriptorIndex;
	}

	// The slot for this frame index was last read framesInFlight frames ago, and BeginFrame has
	// already waited on that frame's fence.
	const ResourceHandle constantBuffer = frameConstants_[renderContext->GetCurrentFrameIndex()];

	// photons: the photons run this frame. photonPasses: their passes are in the graph, whenever photons are on, so
	// that the sun setting or the casters leaving the view does not change the graph; without photons they skip.
	const bool photonPasses = photons_ != nullptr && !reference_ && photons_->IsInGraph();
	const bool photons = photonPasses && photons_->IsActive();
	const uint64_t pixels = static_cast<uint64_t>(width_) * height_;
	auto transientBuffer = [&](uint64_t count, uint32_t stride, const char *debugName)
	{
		BufferDesc desc = {};
		desc.sizeInBytes = count * stride;
		desc.structureByteStride = stride;
		desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
		desc.debugName = debugName;
		return frame.graph.CreateBuffer(desc, ResourceViewType::UnorderedAccess);
	};

	// What this frame builds for its own use: the radiance, the guides, the glass branches and the photons' scratch.
	output_ = CreateTransientTarget(frame, Format::R16G16B16A16_FLOAT, "PathTracer_Radiance");
	if (HasGuides())
	{
		guides_.diffuseAlbedo = CreateTransientTarget(frame, Format::R8G8B8A8_UNORM, "PathTracer_DiffuseAlbedo");
		guides_.specularAlbedo = CreateTransientTarget(frame, Format::R16G16B16A16_FLOAT, "PathTracer_SpecularAlbedo");
		guides_.normalRoughness =
				CreateTransientTarget(frame, Format::R16G16B16A16_FLOAT, "PathTracer_NormalRoughness");
		guides_.motionVectors = CreateTransientTarget(frame, Format::R16G16_FLOAT, "PathTracer_MotionVectors");
		guides_.depth = CreateTransientTarget(frame, Format::R32_FLOAT, "PathTracer_Depth");
		guides_.specularMotionVectors =
				CreateTransientTarget(frame, Format::R16G16_FLOAT, "PathTracer_SpecularMotionVectors");
		guides_.shadowChanges = CreateTransientTarget(frame, Format::R8_UNORM, "PathTracer_ShadowChanges");
		guides_.responsivity = CreateTransientTarget(frame, Format::R16_FLOAT, "PathTracer_Responsivity");
		guides_.specularHitDistance = frame.ImportTexture(specularHitDistance_, "PathTracer_SpecularHitDistance");
		guides_.psrOutcome = frame.ImportTexture(psrOutcome_, "PathTracer_PsrOutcome");
	}
	deferredBranches_ = transientBuffer(pixels, sizeof(GpuDeferredBranch), "PathTracer_DeferredBranches");
	if (photonPasses)
	{
		photons_->AddTransients(frame, output_);
	}

	// The constants name some transients by descriptor, which the graph only places when it runs: whichever of this
	// frame's passes runs first fills those in and writes the constants.
	struct PendingConstants
	{
		FrameConstants constants;
		bool written = false;
	};
	auto pending = std::make_shared<PendingConstants>();
	pending->constants = constants;
	auto writeConstants = [this, pending, constantBuffer, skyImportance, skyActive](RenderContext &rc)
	{
		if (pending->written)
		{
			return;
		}
		FrameConstants &c = pending->constants;
		if (skyActive)
		{
			c.skyImportance = DescriptorIndex(skyImportance);
		}
		if (c.photons.enabled != 0)
		{
			photons_->PlaceDescriptors(c.photons);
		}
		rc.UpdateConstantBuffer(constantBuffer, &c, sizeof(c));
		pending->written = true;
	};
	// Declared whenever the scene can move, not only in the frames it did, so that moving does not change the graph.
	const bool previousShadows = HasGuides() && settings_.shadowChangeMask && scene_.HasDynamicInstances();

	// What every DispatchRays of this pipeline reads: the TLASes, the lights and their tree, the sky.
	auto useScene = [&](rg::Pass &pass)
	{
		scene_.UseForTracing(pass, frame, pipeline->opacityMicromaps, previousShadows);
		atmosphere_.UseForTracing(pass, frame);
	};
	const rg::Access rtWrite = rg::Access::RaytracingShaderWrite;

	// Caustic photons: the photon map adapted and scanned, then the photons traced into their records, before the paths
	// mark the receivers.
	if (photonPasses)
	{
		photons_->AddMapPasses(frame, constantBuffer, writeConstants);

		rg::Pass trace = rg::Pass::Compute("Photons/Trace");
		useScene(trace);
		photons_->UseForTrace(trace, frame);
		const uint32_t rows = photons_->GetTraceRows();
		frame.AddPass(std::move(trace.Executes(
				[this, pipeline, constantBuffer, atmosphere, rows, writeConstants, photons](rg::PassContext &ctx)
				{
					if (!photons)
					{
						return;
					}
					writeConstants(ctx.rc);
					BindRaytracing(ctx, *pipeline, constantBuffer, atmosphere);
					ctx.rc.DispatchRays(pipeline->photonShaderTable, PHOTON_DISPATCH_WIDTH, rows, 1);
				})));
	}

	// The output, the guides and the camera state (u0..u12), what the paths read of the scene and the sky, the exposure
	// the firefly filter follows, and the receivers the photons land on.
	rg::Pass paths = rg::Pass::Compute("PathTracer/Paths");
	useScene(paths);
	FrameGraph::Use(paths, output_, rtWrite);
	if (HasGuides())
	{
		for (rg::ResourceId guide: { guides_.diffuseAlbedo,
									 guides_.specularAlbedo,
									 guides_.normalRoughness,
									 guides_.motionVectors,
									 guides_.depth,
									 guides_.specularHitDistance,
									 guides_.specularMotionVectors,
									 guides_.shadowChanges,
									 guides_.responsivity,
									 guides_.psrOutcome })
		{
			FrameGraph::Use(paths, guide, rtWrite);
		}
		frame.UseBuffer(paths, cameraState_, "PathTracer_CameraState", rtWrite);
	}
	FrameGraph::Use(paths, deferredBranches_, rtWrite);
	if (reference_)
	{
		frame.UseTexture(paths, accumulation_, "PathTracer_Accumulation", rtWrite);
	}
	if (exposure != InvalidResourceHandle)
	{
		frame.UseBuffer(paths, exposure, "AutoExposure_TracingExposure", rtWrite);
	}
	// The paths clear the receivers and the sums the splat adds to.
	if (photonPasses)
	{
		photons_->UseForPaths(paths);
	}
	frame.AddPass(std::move(paths.Executes(
			[this, pipeline, constantBuffer, atmosphere, writeConstants](rg::PassContext &ctx)
			{
				writeConstants(ctx.rc);
				BindRaytracing(ctx, *pipeline, constantBuffer, atmosphere);
				ctx.rc.DispatchRays(pipeline->shaderTable, width_, height_, 1);
			})));

	// The lens flare's candidate lights measured at the camera through the scene, for LensFlarePass. Like the photon
	// trace it binds the paths' targets without using them.
	if (flare)
	{
		rg::Pass visibility = rg::Pass::Compute("LensFlare/Visibility");
		useScene(visibility);
		frame.UseBuffer(visibility, flare_.results, "LensFlare_Results", rtWrite);
		frame.AddPass(std::move(visibility.Executes(
				[this, pipeline, constantBuffer, atmosphere, writeConstants, count = flare_.candidateCount](
						rg::PassContext &ctx)
				{
					writeConstants(ctx.rc);
					BindRaytracing(ctx, *pipeline, constantBuffer, atmosphere);
					ctx.rc.DispatchRays(pipeline->flareShaderTable, count, FLARE_RESULT_PARTS, 1);
				})));
	}

	// The photons splatted onto the receivers the paths marked, and added to the output.
	if (photonPasses)
	{
		photons_->AddCompositePasses(frame, constantBuffer);
	}
	return output_;
}
