#include "SkyAtmospherePass.h"

#include "Camera.h"
#include "FrameGraph.h"
#include "RenderSettings.h"
#include "Scene/RenderGPUScene.h"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <math.h>
#include <stdexcept>
#include <string>

#undef min
#undef max

namespace
{
	constexpr uint32_t kGroupSize = 8;

	// glTF scenes are in metres, the atmosphere in kilometres.
	constexpr float kKmPerSceneUnit = 0.001f;

	// The cloud noise kernels' groups are 4 x 4 x 4.
	constexpr uint32_t kNoiseGroupSize = 4;

	// Most of the scene's projection onto the cloud shadow map's plane along a low sun, scene units.
	constexpr float kMaxCloudShadowMapSize = 50000.0f;

	// The share of each frame's jittered march in the cloud panorama, which averages about the last 1 / share.
	constexpr float kCloudPanoramaBlend = 0.25f;

	uint32_t GroupCount(uint32_t size)
	{
		return (size + kGroupSize - 1) / kGroupSize;
	}
} // namespace

SkyAtmospherePass::SkyAtmospherePass(RenderContext *renderContext,
									 const RenderGPUScene &scene,
									 const Camera &camera,
									 const RenderSettings &settings) :
	renderContext_(renderContext), scene_(scene), camera_(camera), settings_(settings)
{
	transmittancePipeline_ = CreatePipeline("SkyAtmosphereLUTs.slang", "TransmittanceLUT");
	multiScatteringPipeline_ = CreatePipeline("SkyAtmosphereLUTs.slang", "MultiScatteringLUT");
	skyViewPipeline_ = CreatePipeline("SkyAtmosphereLUTs.slang", "SkyViewLUT");
	sceneLightingPipeline_ = CreatePipeline("SkyAtmosphereLUTs.slang", "SceneLighting");
	shapeNoisePipeline_ = CreatePipeline("CloudTextures.slang", "ShapeNoise");
	detailNoisePipeline_ = CreatePipeline("CloudTextures.slang", "DetailNoise");
	weatherMapPipeline_ = CreatePipeline("CloudTextures.slang", "WeatherMap");
	cloudShadowPipeline_ = CreatePipeline("CloudTextures.slang", "ShadowMap");
	cloudPanoramaPipeline_ = CreatePipeline("CloudTextures.slang", "CloudPanorama");
	skyImportanceTexelsPipeline_ = CreatePipeline("SkyImportance.slang", "SkyImportanceTexels");
	skyImportanceReducePipeline_ = CreatePipeline("SkyImportance.slang", "SkyImportanceReduce");

	transmittanceLUT_ = CreateLUT(TRANSMITTANCE_LUT_WIDTH,
								  TRANSMITTANCE_LUT_HEIGHT,
								  "SkyAtmosphere_Transmittance",
								  transmittanceSRV_);
	multiScatteringLUT_ = CreateLUT(MULTI_SCATTERING_LUT_SIZE,
									MULTI_SCATTERING_LUT_SIZE,
									"SkyAtmosphere_MultiScattering",
									multiScatteringSRV_);
	cloudShadowMap_ = CreateLUT(CLOUD_SHADOW_MAP_SIZE,
								CLOUD_SHADOW_MAP_SIZE,
								"Clouds_ShadowMap",
								cloudShadowMapSRV_,
								Format::R16_FLOAT);
	// Here rather than on the first frame with clouds, since views made during a frame only reach the shader
	// visible heap at the next frame's start.
	shapeNoise_ = CreateLUT(CLOUD_SHAPE_NOISE_SIZE,
							CLOUD_SHAPE_NOISE_SIZE,
							"Clouds_ShapeNoise",
							shapeNoiseSRV_,
							Format::R8_UNORM,
							CLOUD_SHAPE_NOISE_SIZE);
	detailNoise_ = CreateLUT(CLOUD_DETAIL_NOISE_SIZE,
							 CLOUD_DETAIL_NOISE_SIZE,
							 "Clouds_DetailNoise",
							 detailNoiseSRV_,
							 Format::R8G8B8A8_UNORM,
							 CLOUD_DETAIL_NOISE_SIZE);
	weatherMap_ = CreateLUT(CLOUD_WEATHER_MAP_SIZE,
							CLOUD_WEATHER_MAP_SIZE,
							"Clouds_WeatherMap",
							weatherMapSRV_,
							Format::R8G8_UNORM);
	cloudPanorama_ = CreateLUT(CLOUD_PANORAMA_SIZE, CLOUD_PANORAMA_SIZE, "Clouds_Panorama", cloudPanoramaSRV_);

	parameterBuffers_.resize(renderContext->GetFramesInFlight());
	for (ResourceHandle &buffer: parameterBuffers_)
	{
		buffer = renderContext->CreateConstantBuffer(sizeof(AtmosphereParameters), "SkyAtmosphere_Parameters");
	}
	cloudBuffers_.resize(renderContext->GetFramesInFlight());
	for (ResourceHandle &buffer: cloudBuffers_)
	{
		buffer = renderContext->CreateConstantBuffer(sizeof(CloudParameters), "Clouds_Parameters");
	}

	parameters_ = MakeParameters(settings.atmosphere);
}

SkyAtmospherePass::~SkyAtmospherePass()
{
	// Views before the textures they view.
	for (ResourceHandle resource: { transmittanceSRV_,
									multiScatteringSRV_,
									shapeNoiseSRV_,
									detailNoiseSRV_,
									weatherMapSRV_,
									cloudShadowMapSRV_,
									cloudPanoramaSRV_,
									transmittanceLUT_,
									multiScatteringLUT_,
									shapeNoise_,
									detailNoise_,
									weatherMap_,
									cloudShadowMap_,
									cloudPanorama_ })
	{
		if (resource != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(resource);
		}
	}
	for (ResourceHandle buffer: parameterBuffers_)
	{
		renderContext_->DestroyResource(buffer);
	}
	for (ResourceHandle buffer: cloudBuffers_)
	{
		renderContext_->DestroyResource(buffer);
	}
}

PipelineHandle SkyAtmospherePass::CreatePipeline(const char *shader, const char *entryPoint) const
{
	const PipelineHandle pipeline =
			renderContext_->CreateComputePipeline(std::string(PATHTRACER_SHADER_DIR) + shader, entryPoint);
	if (pipeline == InvalidPipelineHandle)
	{
		throw std::runtime_error(std::string("Failed to create the sky atmosphere pipeline ") + entryPoint +
								 " (see the shader log above).");
	}
	return pipeline;
}

ResourceHandle SkyAtmospherePass::CreateLUT(
		uint width, uint height, const char *debugName, ResourceHandle &srv, Format format, uint depth) const
{
	TextureDesc desc = {};
	desc.dimension = depth > 1 ? TextureDimension::Texture3D : TextureDimension::Texture2D;
	desc.width = width;
	desc.height = height;
	desc.depthOrArraySize = depth;
	desc.format = format;
	desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	desc.debugName = debugName;
	const ResourceHandle texture = renderContext_->CreateTexture(desc, ResourceViewType::UnorderedAccess);

	TextureViewDesc viewDesc = {};
	viewDesc.viewType = ResourceViewType::ShaderResource;
	viewDesc.dimension = desc.dimension;
	srv = renderContext_->CreateTextureView(texture, viewDesc);
	return texture;
}

AtmosphereParameters SkyAtmospherePass::MakeParameters(const AtmosphereSettings &settings)
{
	AtmosphereParameters p = {};
	p.bottomRadius = 6360.0f;
	p.topRadius = 6460.0f;
	p.groundAlbedo = settings.groundAlbedo;

	// Rayleigh scattering with a scale height of 8 km.
	p.rayleighDensityExpScale = -1.0f / 8.0f;
	p.rayleighScattering = float3(5.802e-3f, 13.558e-3f, 33.1e-3f) * settings.rayleighScale;

	// Mie scattering with a scale height of 1.2 km.
	p.mieDensityExpScale = -1.0f / 1.2f;
	p.mieScattering = float3(3.996e-3f, 3.996e-3f, 3.996e-3f) * settings.mieScale;
	p.mieExtinction = float3(4.40e-3f, 4.40e-3f, 4.40e-3f) * settings.mieScale;
	p.mieAbsorption = p.mieExtinction - p.mieScattering;
	p.miePhaseG = settings.miePhaseG;

	// Ozone: a tent of width 30 km peaking at 25 km.
	p.absorptionDensity0LayerWidth = 25.0f;
	p.absorptionDensity0ConstantTerm = -2.0f / 3.0f;
	p.absorptionDensity0LinearTerm = 1.0f / 15.0f;
	p.absorptionDensity1ConstantTerm = 8.0f / 3.0f;
	p.absorptionDensity1LinearTerm = -1.0f / 15.0f;
	p.absorptionExtinction = float3(0.650e-3f, 1.881e-3f, 0.085e-3f) * settings.ozoneScale;

	p.multipleScatteringFactor = settings.multipleScatteringFactor;
	return p;
}

CloudParameters SkyAtmospherePass::MakeCloudParameters() const
{
	const CloudSettings &settings = settings_.clouds;
	const float3 sun = sunDirection_;
	CloudParameters c = {};
	if (!settings.enabled)
	{
		return c;
	}

	c.enabled = 1;
	c.planetRadius = parameters_.bottomRadius;
	c.atmosphereTopRadius = parameters_.topRadius;
	c.bottomRadius = parameters_.bottomRadius + std::max(settings.bottomKm, 0.0f);
	c.topRadius = std::max(parameters_.bottomRadius + settings.topKm, c.bottomRadius + 0.01f);
	c.coverage = settings.coverage;
	c.extinction = std::max(settings.density, 0.0f);
	c.windOffset = settings.windOffsetKm;
	c.sceneHeight = parameters_.bottomRadius + settings_.atmosphere.altitudeKm;
	c.sunDirection = sun;
	c.viewSteps = static_cast<uint>(std::max(settings.viewSteps, 1));
	c.indirectSteps = static_cast<uint>(std::max(settings.indirectSteps, 1));
	c.shapeNoise = renderContext_->GetResourceViewInfo(shapeNoiseSRV_).descriptorIndex;
	c.detailNoise = renderContext_->GetResourceViewInfo(detailNoiseSRV_).descriptorIndex;
	c.weatherMap = renderContext_->GetResourceViewInfo(weatherMapSRV_).descriptorIndex;
	c.shadowMap = renderContext_->GetResourceViewInfo(cloudShadowMapSRV_).descriptorIndex;
	c.transmittanceLut = renderContext_->GetResourceViewInfo(transmittanceSRV_).descriptorIndex;
	c.skyPanorama = settings.indirectPanorama ? renderContext_->GetResourceViewInfo(cloudPanoramaSRV_).descriptorIndex
											  : INVALIDDESCRIPTORHANDLE;

	// The shadow map covers the square of the scene's floor that its bounds project onto along the sun (as
	// CloudShadowMapUv does), with a margin.
	float3 lo = scene_.GetBoundsMin();
	float3 hi = scene_.GetBoundsMax();
	if (!(lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z))
	{
		lo = hi = float3(0.0f, 0.0f, 0.0f);
	}
	const float slope = 1.0f / std::max(sun.y, 0.01f);
	float2 xzMin = { FLT_MAX, FLT_MAX };
	float2 xzMax = { -FLT_MAX, -FLT_MAX };
	for (int corner = 0; corner < 8; ++corner)
	{
		const float3 p = { (corner & 1) ? hi.x : lo.x, (corner & 2) ? hi.y : lo.y, (corner & 4) ? hi.z : lo.z };
		const float drop = (p.y - lo.y) * slope;
		const float2 xz = { p.x - sun.x * drop, p.z - sun.z * drop };
		xzMin = { std::min(xzMin.x, xz.x), std::min(xzMin.y, xz.y) };
		xzMax = { std::max(xzMax.x, xz.x), std::max(xzMax.y, xz.y) };
	}
	const float side = std::min(std::max(xzMax.x - xzMin.x, xzMax.y - xzMin.y) * 1.1f + 1.0f, kMaxCloudShadowMapSize);
	c.shadowMapOrigin = { 0.5f * (xzMin.x + xzMax.x - side), 0.5f * (xzMin.y + xzMax.y - side) };
	c.shadowMapInvSize = 1.0f / side;
	c.shadowMapPlane = lo.y;
	return c;
}

void SkyAtmospherePass::AddCloudNoisePass(FrameGraph &frame,
										  const char *name,
										  PipelineHandle pipeline,
										  ResourceHandle texture,
										  const char *debugName,
										  const char *output,
										  uint groupsX,
										  uint groupsY,
										  uint groupsZ,
										  bool generate)
{
	rg::Pass pass = rg::Pass::Compute(name);
	frame.UseTexture(pass, texture, debugName, rg::Access::ComputeShaderWrite);
	frame.AddPass(std::move(pass.Executes(
			[=](rg::PassContext &ctx)
			{
				if (!generate)
				{
					return;
				}
				ctx.rc.SetComputePipeline(pipeline);
				ctx.rc.SetComputeUAVByName(output, texture);
				ctx.rc.Dispatch(groupsX, groupsY, groupsZ);
			})));
}

bool SkyAtmospherePass::IsEnabled() const
{
	return settings_.atmosphere.enabled;
}

bool SkyAtmospherePass::IsSunAboveHorizon() const
{
	// The sun's ray from the camera clears the planet unless it dips below the horizon, whose zenith
	// cosine is -sqrt(1 - (R / h)^2).
	const float ratio = parameters_.bottomRadius / viewHeight_;
	return sunDirection_.y >= -sqrtf(std::max(0.0f, 1.0f - ratio * ratio));
}

SkyAtmospherePass::SceneAir SkyAtmospherePass::GetSceneAir() const
{
	// As SampleAtmosphereMedium in SkyAtmosphere.slang.
	const AtmosphereParameters &p = parameters_;
	const float height = viewHeight_ - p.bottomRadius;
	const float densityMie = expf(p.mieDensityExpScale * height);
	const float densityRay = expf(p.rayleighDensityExpScale * height);
	const float ozoneLinear = height < p.absorptionDensity0LayerWidth
									  ? p.absorptionDensity0LinearTerm * height + p.absorptionDensity0ConstantTerm
									  : p.absorptionDensity1LinearTerm * height + p.absorptionDensity1ConstantTerm;
	const float densityOzo = std::clamp(ozoneLinear, 0.0f, 1.0f);

	const float airScale = kKmPerSceneUnit * settings_.atmosphere.sceneAirScale;
	const float hazeScale = kKmPerSceneUnit * settings_.atmosphere.sceneHazeScale;
	SceneAir air;
	air.rayleighScattering = p.rayleighScattering * (densityRay * airScale);
	air.mieScattering = p.mieScattering * (densityMie * hazeScale);
	air.extinction = p.mieExtinction * (densityMie * hazeScale) +
					 (p.rayleighScattering * densityRay + p.absorptionExtinction * densityOzo) * airScale;
	return air;
}

void SkyAtmospherePass::UseForTracing(rg::Pass &pass, FrameGraph &frame) const
{
	if (!IsEnabled())
	{
		return;
	}
	const rg::Access read = rg::Access::RaytracingShaderRead;
	FrameGraph::Use(pass, skyView_, read);
	FrameGraph::Use(pass, sceneLighting_, read);
	if (cloudParameters_.enabled != 0)
	{
		frame.UseTexture(pass, transmittanceLUT_, "SkyAtmosphere_Transmittance", read);
		frame.UseTexture(pass, shapeNoise_, "Clouds_ShapeNoise", read);
		frame.UseTexture(pass, detailNoise_, "Clouds_DetailNoise", read);
		frame.UseTexture(pass, weatherMap_, "Clouds_WeatherMap", read);
		frame.UseTexture(pass, cloudShadowMap_, "Clouds_ShadowMap", read);
		if (cloudParameters_.skyPanorama != INVALIDDESCRIPTORHANDLE)
		{
			frame.UseTexture(pass, cloudPanorama_, "Clouds_Panorama", read);
		}
	}
	// Read through its UAV.
	if (skyImportance_.IsValid())
	{
		FrameGraph::Use(pass, skyImportance_, rg::Access::RaytracingShaderWrite);
	}
}

void SkyAtmospherePass::AddPasses(FrameGraph &frame)
{
	skyView_ = {};
	sceneLighting_ = {};
	skyImportance_ = {};
	if (!IsEnabled())
	{
		return;
	}

	const AtmosphereSettings &settings = settings_.atmosphere;
	parameters_ = MakeParameters(settings);
	sunDirection_ = NormaliseFloat3Copy(settings_.sun.GetDirection());

	// The camera's altitude, kept clear of the ground where the LUT parameterisations break down.
	const float altitude = settings.altitudeKm + camera_.GetPosition().y * kKmPerSceneUnit;
	viewHeight_ = parameters_.bottomRadius + std::max(altitude, PLANET_RADIUS_OFFSET);

	// The slot for this frame index was last read framesInFlight frames ago, and BeginFrame has
	// already waited on that frame's fence.
	const ResourceHandle parameterBuffer = parameterBuffers_[frame.rc.GetCurrentFrameIndex()];
	frame.rc.UpdateConstantBuffer(parameterBuffer, &parameters_, sizeof(parameters_));

	AtmosphereLUTConstants constants = {};
	constants.viewHeight = viewHeight_;
	constants.sunZenithCos = sunDirection_.y;

	const rg::ResourceId transmittance = frame.ImportTexture(transmittanceLUT_, "SkyAtmosphere_Transmittance");
	const rg::ResourceId multiScattering = frame.ImportTexture(multiScatteringLUT_, "SkyAtmosphere_MultiScattering");
	// The camera's sky and the lighting at its altitude, which every frame builds anew for its paths.
	TextureDesc skyViewDesc = {};
	skyViewDesc.width = SKY_VIEW_LUT_WIDTH;
	skyViewDesc.height = SKY_VIEW_LUT_HEIGHT;
	skyViewDesc.format = Format::R16G16B16A16_FLOAT;
	skyViewDesc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	skyViewDesc.debugName = "SkyAtmosphere_SkyView";
	const rg::ResourceId skyView = frame.graph.CreateTexture(skyViewDesc, ResourceViewType::UnorderedAccess);
	BufferDesc lightingDesc = {};
	lightingDesc.sizeInBytes = ATMOSPHERE_LIGHTING_ROWS * sizeof(float4);
	lightingDesc.structureByteStride = sizeof(float4);
	lightingDesc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	lightingDesc.debugName = "SkyAtmosphere_SceneLighting";
	const rg::ResourceId sceneLighting = frame.graph.CreateBuffer(lightingDesc, ResourceViewType::UnorderedAccess);
	skyView_ = skyView;
	sceneLighting_ = sceneLighting;

	// The LUT passes are there every frame but dispatch only when the parameters changed, so that changing them does
	// not change the graph.
	const bool rebuildLuts = !lutsValid_ || std::memcmp(&lutParameters_, &parameters_, sizeof(parameters_)) != 0;
	{
		frame.AddPass(rg::Pass::Compute("Sky/Transmittance LUT")
							  .Writes(transmittance)
							  .Executes(
									  [this, parameterBuffer, rebuildLuts](rg::PassContext &ctx)
									  {
										  if (!rebuildLuts)
										  {
											  return;
										  }
										  ctx.rc.SetComputePipeline(transmittancePipeline_);
										  ctx.rc.SetComputeConstantBufferByName("g_Atmosphere", parameterBuffer);
										  ctx.rc.SetComputeUAVByName("g_Output", transmittanceLUT_);
										  ctx.rc.Dispatch(GroupCount(TRANSMITTANCE_LUT_WIDTH),
														  GroupCount(TRANSMITTANCE_LUT_HEIGHT),
														  1);
									  }));

		// One group of MULTI_SCATTERING_SAMPLES threads per texel.
		frame.AddPass(rg::Pass::Compute("Sky/Multiple scattering LUT")
							  .Reads(transmittance)
							  .Writes(multiScattering)
							  .Executes(
									  [this, parameterBuffer, rebuildLuts](rg::PassContext &ctx)
									  {
										  if (!rebuildLuts)
										  {
											  return;
										  }
										  ctx.rc.SetComputePipeline(multiScatteringPipeline_);
										  ctx.rc.SetComputeConstantBufferByName("g_Atmosphere", parameterBuffer);
										  ctx.rc.SetComputeSRVByName("g_TransmittanceLUT", transmittanceSRV_);
										  ctx.rc.SetComputeUAVByName("g_Output", multiScatteringLUT_);
										  ctx.rc.Dispatch(MULTI_SCATTERING_LUT_SIZE, MULTI_SCATTERING_LUT_SIZE, 1);
									  }));

		lutParameters_ = parameters_;
		lutsValid_ = true;
	}

	frame.AddPass(
			rg::Pass::Compute("Sky/Sky-view LUT")
					.Reads(transmittance)
					.Reads(multiScattering)
					.Writes(skyView)
					.Executes(
							[this, parameterBuffer, constants, skyView](rg::PassContext &ctx)
							{
								ctx.rc.SetComputePipeline(skyViewPipeline_);
								ctx.rc.SetCompute32BitConstants(&constants, sizeof(constants) / sizeof(uint32_t));
								ctx.rc.SetComputeConstantBufferByName("g_Atmosphere", parameterBuffer);
								ctx.rc.SetComputeSRVByName("g_TransmittanceLUT", transmittanceSRV_);
								ctx.rc.SetComputeSRVByName("g_MultiScatteringLUT", multiScatteringSRV_);
								ctx.rc.SetComputeUAVByName("g_Output", ctx.Get(skyView));
								ctx.rc.Dispatch(GroupCount(SKY_VIEW_LUT_WIDTH), GroupCount(SKY_VIEW_LUT_HEIGHT), 1);
							}));

	frame.AddPass(rg::Pass::Compute("Sky/Scene lighting")
						  .Reads(transmittance)
						  .Reads(multiScattering)
						  .Writes(sceneLighting)
						  .Executes(
								  [this, parameterBuffer, constants, sceneLighting](rg::PassContext &ctx)
								  {
									  ctx.rc.SetComputePipeline(sceneLightingPipeline_);
									  ctx.rc.SetCompute32BitConstants(&constants, sizeof(constants) / sizeof(uint32_t));
									  ctx.rc.SetComputeConstantBufferByName("g_Atmosphere", parameterBuffer);
									  ctx.rc.SetComputeSRVByName("g_TransmittanceLUT", transmittanceSRV_);
									  ctx.rc.SetComputeSRVByName("g_MultiScatteringLUT", multiScatteringSRV_);
									  ctx.rc.SetComputeUAVByName("g_SceneLighting", ctx.Get(sceneLighting));
									  ctx.rc.Dispatch(1, 1, 1);
								  }));

	cloudParameters_ = MakeCloudParameters();
	rg::ResourceId panorama;
	if (cloudParameters_.enabled != 0)
	{
		// Generated once, by passes there every frame the clouds are on.
		const bool generateNoise = !cloudNoiseValid_;
		{
			const uint shapeGroups = CLOUD_SHAPE_NOISE_SIZE / kNoiseGroupSize;
			const uint detailGroups = CLOUD_DETAIL_NOISE_SIZE / kNoiseGroupSize;
			AddCloudNoisePass(frame,
							  "Clouds/Shape noise",
							  shapeNoisePipeline_,
							  shapeNoise_,
							  "Clouds_ShapeNoise",
							  "g_ShapeOutput",
							  shapeGroups,
							  shapeGroups,
							  shapeGroups,
							  generateNoise);
			AddCloudNoisePass(frame,
							  "Clouds/Detail noise",
							  detailNoisePipeline_,
							  detailNoise_,
							  "Clouds_DetailNoise",
							  "g_NoiseOutput",
							  detailGroups,
							  detailGroups,
							  detailGroups,
							  generateNoise);
			AddCloudNoisePass(frame,
							  "Clouds/Weather map",
							  weatherMapPipeline_,
							  weatherMap_,
							  "Clouds_WeatherMap",
							  "g_WeatherOutput",
							  GroupCount(CLOUD_WEATHER_MAP_SIZE),
							  GroupCount(CLOUD_WEATHER_MAP_SIZE),
							  1,
							  generateNoise);
			cloudNoiseValid_ = true;
		}

		// The cloud kernels march through the noise and light the clouds through the transmittance LUT.
		auto readClouds = [&](rg::Pass &pass)
		{
			pass.Reads(transmittance);
			frame.UseTexture(pass, shapeNoise_, "Clouds_ShapeNoise", rg::Access::ComputeShaderRead);
			frame.UseTexture(pass, detailNoise_, "Clouds_DetailNoise", rg::Access::ComputeShaderRead);
			frame.UseTexture(pass, weatherMap_, "Clouds_WeatherMap", rg::Access::ComputeShaderRead);
		};

		const ResourceHandle cloudBuffer = cloudBuffers_[frame.rc.GetCurrentFrameIndex()];
		frame.rc.UpdateConstantBuffer(cloudBuffer, &cloudParameters_, sizeof(cloudParameters_));
		// There every frame the clouds are on, dispatching only when they changed.
		const bool updateShadowMap =
				!shadowMapValid_ || std::memcmp(&shadowMapParameters_, &cloudParameters_, sizeof(CloudParameters)) != 0;
		{
			rg::Pass pass = rg::Pass::Compute("Clouds/Shadow map");
			readClouds(pass);
			frame.UseTexture(pass, cloudShadowMap_, "Clouds_ShadowMap", rg::Access::ComputeShaderWrite);
			frame.AddPass(std::move(pass.Executes(
					[this, cloudBuffer, updateShadowMap](rg::PassContext &ctx)
					{
						if (!updateShadowMap)
						{
							return;
						}
						ctx.rc.SetComputePipeline(cloudShadowPipeline_);
						ctx.rc.SetComputeConstantBufferByName("g_Clouds", cloudBuffer);
						ctx.rc.SetComputeUAVByName("g_ShadowMapOutput", cloudShadowMap_);
						ctx.rc.Dispatch(GroupCount(CLOUD_SHADOW_MAP_SIZE), GroupCount(CLOUD_SHADOW_MAP_SIZE), 1);
					})));
			shadowMapParameters_ = cloudParameters_;
			shadowMapValid_ = true;
		}

		if (cloudParameters_.skyPanorama != INVALIDDESCRIPTORHANDLE)
		{
			// Each frame's march blends into the last frames', unless the clouds changed other than by the wind, which
			// moves them slowly enough for the blend to follow.
			CloudParameters key = cloudParameters_;
			key.windOffset = { 0.0f, 0.0f };
			const bool restart =
					!panoramaValid_ || std::memcmp(&panoramaParameters_, &key, sizeof(CloudParameters)) != 0;
			panoramaParameters_ = key;
			panoramaValid_ = true;

			CloudPanoramaConstants panoramaConstants = {};
			panoramaConstants.origin = camera_.GetPosition();
			panoramaConstants.viewHeight = viewHeight_;
			panoramaConstants.frame = panoramaFrame_++;
			panoramaConstants.blend = restart ? 1.0f : kCloudPanoramaBlend;

			panorama = frame.ImportTexture(cloudPanorama_, "Clouds_Panorama");
			rg::Pass pass = rg::Pass::Compute("Clouds/Panorama");
			readClouds(pass);
			pass.Reads(skyView);
			pass.Use(panorama, rg::Access::ComputeShaderReadWrite);
			frame.AddPass(std::move(pass.Executes(
					[this, cloudBuffer, panoramaConstants, skyView](rg::PassContext &ctx)
					{
						ctx.rc.SetComputePipeline(cloudPanoramaPipeline_);
						ctx.rc.SetCompute32BitConstants(&panoramaConstants,
														sizeof(panoramaConstants) / sizeof(uint32_t));
						ctx.rc.SetComputeConstantBufferByName("g_Clouds", cloudBuffer);
						ctx.rc.SetComputeSRVByName("g_SkyViewLUT", ctx.Get(skyView));
						ctx.rc.SetComputeUAVByName("g_PanoramaOutput", cloudPanorama_);
						ctx.rc.Dispatch(GroupCount(CLOUD_PANORAMA_SIZE), GroupCount(CLOUD_PANORAMA_SIZE), 1);
					})));
		}
		else
		{
			panoramaValid_ = false;
		}
	}

	if (settings.skySampling)
	{
		// The sky as the path tracer's indirect rays see it: through the clouds of the panorama where there is one,
		// otherwise the clear sky (also with clouds marched per ray, which it only approximates).
		SkyImportanceConstants importance = {};
		importance.sunDirection = sunDirection_;
		importance.viewHeight = viewHeight_;
		importance.sunIlluminance = settings_.sun.colour * settings_.sun.intensity;
		importance.planetRadius = parameters_.bottomRadius;
		importance.usePanorama = panorama.IsValid() ? 1u : 0u;

		// The panorama is bound either way, but only read, so only declared, while there is one this frame.
		BufferDesc importanceDesc = {};
		importanceDesc.sizeInBytes = SKY_IMPORTANCE_COUNT * sizeof(float);
		importanceDesc.structureByteStride = sizeof(float);
		importanceDesc.usageFlags = ResourceUsageFlags::UnorderedAccess;
		importanceDesc.debugName = "SkyAtmosphere_SkyImportance";
		const rg::ResourceId pyramid = frame.graph.CreateBuffer(importanceDesc, ResourceViewType::UnorderedAccess);
		rg::Pass texels = rg::Pass::Compute("Sky/Importance texels");
		texels.Reads(skyView);
		if (panorama.IsValid())
		{
			texels.Reads(panorama);
		}
		texels.Use(pyramid, rg::Access::ComputeShaderReadWrite);
		frame.AddPass(std::move(texels.Executes(
				[this, importance, skyView, pyramid](rg::PassContext &ctx)
				{
					ctx.rc.SetComputePipeline(skyImportanceTexelsPipeline_);
					ctx.rc.SetCompute32BitConstants(&importance, sizeof(importance) / sizeof(uint32_t));
					ctx.rc.SetComputeSRVByName("g_SkyViewLUT", ctx.Get(skyView));
					ctx.rc.SetComputeSRVByName("g_Panorama", cloudPanoramaSRV_);
					ctx.rc.SetComputeUAVByName("g_ImportanceOutput", ctx.Get(pyramid));
					ctx.rc.Dispatch(SKY_IMPORTANCE_SIZE / 16, SKY_IMPORTANCE_SIZE / 16, 1);
				})));

		// The reduction reflects only the pyramid, and SetCompute32BitConstants throws on a pipeline without constants.
		frame.AddPass(rg::Pass::Compute("Sky/Importance reduce")
							  .Use(pyramid, rg::Access::ComputeShaderReadWrite)
							  .Executes(
									  [this, pyramid](rg::PassContext &ctx)
									  {
										  ctx.rc.SetComputePipeline(skyImportanceReducePipeline_);
										  ctx.rc.SetComputeUAVByName("g_ImportanceOutput", ctx.Get(pyramid));
										  ctx.rc.Dispatch(1, 1, 1);
									  }));
		skyImportance_ = pyramid;
	}
}
