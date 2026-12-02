#pragma once

#include "PathTracerInterop.h"
#include "Streamline.h"

#include <math.h>

struct SunSettings
{
	float azimuthDegrees = 30.0f; // rotation around +Y, 0 = towards +Z
	float elevationDegrees = 50.0f; // angle above the horizon
	float angularRadiusDegrees = 0.267865f / 2.0f; // physical sun (SUN_ANGULAR_RADIUS_DEFAULT radians)
	float3 colour = { 1.0f, 0.95f, 0.88f };
	float intensity = 20.0f; // irradiance scale

	// World-space direction pointing towards the sun (Y up).
	float3 GetDirection() const
	{
		const float azimuth = DegreesToRadians(azimuthDegrees);
		const float elevation = DegreesToRadians(elevationDegrees);
		return { cosf(elevation) * sinf(azimuth), sinf(elevation), cosf(elevation) * cosf(azimuth) };
	}
};

// The emissive triangles in the scene's light buffer.
struct LightSettings
{
	// Next event estimation of the light buffer. Without it emissive surfaces are only found by
	// BSDF sampling.
	bool enabled = true;
	LightSamplingMode sampling = LIGHT_SAMPLING_TREE;
	// Light tree: path vertices before this bounce (0 = primary hit) walk the tree, later ones select by
	// flux, which costs one lookup instead of a walk per light sample and per emitter hit's MIS.
	int treeBounces = 1;
	// Light tree: skip the glossy importance for lobes at least this rough (perceptual roughness).
	bool diffuseOnlyRoughLobes = true;
	float diffuseOnlyRoughness = 0.7f;
	// Light tree: vertices from this bounce on (0 = primary hit) skip the glossy importance.
	int glossyImportanceBounces = 1;
	// Light tree: rank nodes by the SG lighting integrals of Tokuyoshi et al. (the SG_LIGHT_TREE permutation) rather
	// than the cheap bound over the cone to each node, oriented by the normal. More accurate, far more code.
	bool sgImportance = true;
	// Light tree, SG importance: nodes wholly above the horizon whose SG light is at least this sharp (squared
	// distance over spatial variance) use the cheap point light form of the importance.
	bool farFieldImportance = true;
	float farFieldSharpness = 16.0f;
	// Light tree: lights per leaf, picked by flux within it, 1 to LIGHT_TREE_MAX_LEAF_LIGHTS. More
	// makes the tree shallower at the cost of ignoring where the leaf's lights are relative to each other.
	int maxLeafLights = 4;
	// Light tree: the two-level hierarchy of Moreau, Pharr and Clarberg 2019 (a BLAS per emissive mesh, punctual light
	// and swarm, refit every frame, under a TLAS rebuilt every frame) rather than one tree rebuilt from scratch.
	bool twoLevelTree = true;
	// Light tree: the share of the tree's light samples that select by power instead (defensive sampling), which
	// bounds the noise of a light the tree's importance underrates. 0 for the tree alone.
	float treePowerMix = 0.0f;
	// Intel Sponza's emissive bunnies flash on clocks of their own, one like a broken light, so that the light
	// tree's lights change every frame. The main loop finds them (the checkbox shows only if it did) and holds
	// them still in the reference.
	bool flashBunnies = true;
	uint32_t bunnyCount = 0;
	bool flashClusters = true;
	uint32_t clusterCount = 0;
};

// Swarms of point lights (RenderGPUScene::LightSwarmDesc) that wander the scene and flash, to stress the light
// tree with millions of moving lights while no geometry moves. Sizes are shares of the scene's bounds.
struct LightSwarmSettings
{
	bool enabled = false;
	int swarmCount = 1024;
	int lightsPerSwarm = 1024;
	bool animate = true; // held still in the reference
	float speed = 1.0f;
	float flashRate = 1.5f; // flashes per second, on average
	float intensity = 0.02f; // W/sr of a light at the peak of its flash
	float radius = 0.02f; // of a swarm, a share of the scene's larger horizontal extent
	float spread = 0.6f; // share of the scene across that the swarms wander, around its centre
	float height = 0.2f; // share of the scene's height, from its floor, the swarms fly through
	// Into the animation: the main loop advances it while it plays.
	float seconds = 0.0f;
};

// The scene's glTF animations and skins (Animation::AnimationSystem), which play together and loop, except in the
// reference. While they play, the TLAS is rebuilt every frame (the light tree is rebuilt every frame regardless), and
// so are the skinned primitives' BLASes.
struct AnimationSettings
{
	// What the animation system found in the scene, which main sets at load for the UI.
	bool available = false; // channels to play
	float duration = 0.0f; // seconds, the longest animation, which they loop over
	uint32_t skinCount = 0;
	uint32_t jointCount = 0;
	uint32_t skinnedVertices = 0; // skinned or morphed
	uint32_t morphedMeshes = 0;
	uint32_t morphTargets = 0; // over every morphed primitive
	// The CPU cost of the last pose, which main sets each time it poses the scene.
	float evaluateMs = 0.0f;
	float skinningMs = 0.0f;

	bool play = false;
	float speed = 1.0f;
	// Into the animations: the main loop advances it while they play, and the UI can set it.
	float seconds = 0.0f;
	// While they play (not in the reference) and the view is the user's, it follows the scene's animated glTF
	// camera, its field of view too, and ignores the mouse and keys. Paused, the free camera carries on from there.
	bool sceneCamera = true;
};

// Geometric specular antialiasing of the surfaces the camera sees past mirrors and glass (PSR's chain)
struct SpecularAASettings
{
	bool enabled = true;
	float strength = 1.0f; // scales the kernel, 1 = Tokuyoshi and Kaplanyan's
	// The normal maps' variance as their mips average it away (Toksvig).
	bool normalMaps = true;
	// Glass (not pass-through walls) widens too, which can turn its PSR off where it widens past PSR's roughness.
	bool glass = true;
	// Curvature radius in pixels above which the turn of the normals is left to the jitter (half widened there,
	// ramping as radius^-4), so mirror balls stay sharp while thin tubes and ripples are prefiltered. 0 = widen all.
	float sharpRadiusPixels = 4.0f;
	float maxVariance = 0.18f; // cap on what is added to alpha^2, per axis
};

// Sky and aerial perspective of Hillaire 2020 (SkyAtmospherePass), lit by the sun. While it is on, the
// sun's colour and intensity are taken at the top of the atmosphere and the constant sky is unused.
struct AtmosphereSettings
{
	bool enabled = true;
	float altitudeKm = 0.0f; // of the scene's y = 0 above the ground
	// The scene's air is this many times denser than real air at its altitude, so that its haze and
	// light shafts show at the scale of a building; 1 is physical, and the sky is unaffected. Molecules
	// (Rayleigh scattering and ozone) scatter almost evenly in all directions, a blue fog, while aerosols
	// (Mie scattering) are the dust and haze whose forward scattering shows light shafts.
	float sceneAirScale = 1.0f; // molecules
	float sceneHazeScale = 1.0f; // aerosols
	// Path segments (1 = camera rays only) that gather the sunlight the air scatters into them; the
	// air only dims the later ones.
	int inScatterSegments = 1;
	// In-scattering traces a shadow ray towards the sun, so geometry casts light shafts.
	bool volumetricShadows = true;
	// The multiple-scattered light of the LUT is that of an open sky. In-scattering traces a ray in a random
	// direction and keeps it only if that reaches the sky, so enclosed and shadowed spaces are not lit as if
	// they stood in the open.
	bool skyVisibility = true;
	// How far the sky visibility ray looks for occluders, metres; 0 for all the way to the sky. Most of what keeps an
	// enclosed space clear is close by, and a ray through all of a large scene costs as much as a light's shadow ray.
	float skyVisibilityDistance = 250.0f;
	// DLSS-RR's guides fade with the air's transmittance to the surface they describe, towards a white albedo (the
	// air's in-scattered light, which no surface colours) and a rough, reflectionless surface, so thick haze is
	// denoised as the smooth signal it is rather than as lighting on the surface behind it.
	bool fogGuides = true;
	// Next event estimation also samples the sky without the sun disc, in proportion to its luminance (an importance
	// map rebuilt each frame), and weighs it against BSDF sampling, rather than leaving the sky to BSDF sampling alone.
	// The sun and the sky split their samples by their estimated irradiance at each vertex (EnvironmentProbabilities),
	// the sky keeping at least skySampleShare of them (all of them once the sun has set).
	bool skySampling = true;
	float skySampleShare = 0.1f;

	// Scales of Earth's atmosphere.
	float rayleighScale = 1.0f;
	float mieScale = 1.0f; // aerosols
	float miePhaseG = 0.8f;
	float ozoneScale = 1.0f;
	float3 groundAlbedo = { 0.3f, 0.3f, 0.3f };
	float multipleScatteringFactor = 1.0f;
};

// A layer of volumetric clouds in the atmosphere (Clouds.slang), atmosphere only: rays leaving the scene see the
// sky through them and the sunlight reaching the scene is shadowed by them.
struct CloudSettings
{
	bool enabled = true;
	float bottomKm = 1.5f; // cloud base above the ground
	float topKm = 8.0f; // top of the layer, which only cumulus reach
	float coverage = 0.3f; // added to the weather map's, from patchy at 0 to overcast at 1
	float density = 1.0f; // extinction per km where the cloud is densest
	// The wind carries the clouds towards windDirectionDegrees (around +Y, 0 = towards +Z, as the sun's azimuth).
	// The reference holds them still.
	float windSpeed = 10.0f; // m/s
	float windDirectionDegrees = 60.0f;
	// Most march steps along rays that leave the scene: those the camera sees through, and the rest.
	int viewSteps = 16;
	int indirectSteps = 16;
	// Rays whose sky the camera does not see, not even in a mirror, read the cloudy sky from a panorama rendered from
	// the camera each frame instead of marching the clouds (indirectSteps then only counts in the reference).
	bool indirectPanorama = true;
	// Kept by the main loop: how far the wind has carried the clouds in x and z.
	float2 windOffsetKm = { 0.0f, 0.0f };
};

constexpr int kMaxSamplesPerPixel = 8;
constexpr int kMaxBounces = 8; // of each kind, diffuse and specular
constexpr int kMaxBloomLevels = 8; // half resolution down to 1/256

enum class RenderMode
{
	RealTime, // one path per pixel per frame, denoised and upscaled by DLSS-RR when dlssMode is on
	Reference, // paths accumulated at the window's resolution without DLSS
};

// Caustics from sun photons (PathTracer/Photons.slang): traced from the sun's photon map through smooth glass and
// mirrors, and splatted onto the diffuse surfaces the camera sees directly (PhotonMap.slang).
struct PhotonSettings
{
	bool enabled = false;
	int photonsPerFrame = 524288;
	// A photon's footprint is this many times the spacing to its neighbours on its branch across (two standard
	// deviations of its Gaussian): higher is smoother and blurrier.
	float footprintScale = 2.0f;
	// Perceptual roughness from which a lobe passes no photons (and the camera paths count the sunlight through it
	// themselves), also the roughness factor up to which a material's primitives are aimed at as casters. From half of
	// it up, the photons carry less and less of a lobe's light and the paths the rest.
	float maxRoughness = 0.10f;
	int maxBounces = 8; // smooth bounces a photon may take
	// The photon map adapts each texel's share of the photons from feedback (Yang and Ouyang's AAPS): more where its
	// photons land wide on screen, fewer where they land small or out of view. Off: even.
	bool adaptive = true;
	float targetArea = 8.0f; // pixels a photon's area should cover on screen
	float temporalWeight = 0.5f; // weight of a texel's new share against its neighbourhood's last ones
	// The photon map spans only the casters whose caustics may land in view (refractors, down the sun's way), so its
	// texels follow what the camera sees; mirrors are always kept. A change in the set starts the map over.
	bool cullToView = true;
	// The UI bumps this to start the photon map over.
	uint resetCount = 0;
};

struct ReferenceSettings
{
	int samples = 1024; // paths per pixel to stop at, 0 = never stop
	int samplesPerFrame = 1; // paths per pixel each dispatch traces in turn
	// The firefly filter and specular antialiasing, biased approximations for the real-time image. Off makes the
	// reference converge to the unbiased image; on matches what DLSS-RR is given.
	bool approximations = false;
	// The UI bumps this to start the accumulation over.
	uint restartCount = 0;
};

// Lens flare (LensFlarePass): ghosts traced through a real lens prescription and the iris's diffraction starburst,
// for the brightest lights the camera sees.
struct LensFlareSettings
{
	bool enabled = true;
	int lens = 0; // LensFlarePass::GetLensName; 0 = the double Gauss 50 mm
	// A light flares only while its irradiance at the lens, exposed as the image is, has at least this luminance; the
	// flare fades in up to twice it.
	float minIntensity = 0.001f;
	// Past minIntensity a flare grows only as (brightness / minIntensity)^compression: 1 = physical, lower evens out
	// the sun and the brightest lights against dimmer ones. It never brightens a flare.
	float compression = 1.0f;
	int maxLights = 4; // 1 to FLARE_MAX_LIGHTS, the brightest first
	float fNumber = 4.0f; // the iris: smaller ghosts and a larger starburst as it closes
	int apertureBlades = 11; // 0 = a round iris, at most 32
	float ghostIntensity = 1.1f; // 1 = the lens's own reflections, which are faint beside anything but the sun
	// How far inside its edge a ghost fades, as a share of the iris: the light's own size blurs every ghost's outline.
	float ghostSoftness = 0.08f;
	// Each ghost's size about its centre, 1 = the lens's own; smaller ghosts are brighter, so each keeps its light.
	float ghostSize = 0.2f;
	float starburstIntensity = 0.001f; // the share of the light's irradiance in the starburst
	float starburstSize = 0.01f; // half the starburst's side as a fraction of half the screen's height, at f/8
	// The ghosts' dual Kawase blur (not the starbursts'): down and up passes (0 = off, each doubles its reach) and
	// its taps' spread, in half texels of each pass's input.
	int ghostBlurPasses = 2;
	float ghostBlurOffset = 1.0f;
};

// Texture streaming (TextureStreamer): the scene's textures keep their lowest mips and stream the rest by what the
// feedback pass sees.
struct TextureStreamingSettings
{
	float budgetGB = 2.0f; // GPU memory for every streamed texture, its always-resident tail included
	int evictFrames = 120; // a texture unseen for this many frames drops back to its tail
	// Debug, to watch the loading: 0 = no limit, and every load jumps straight to the mip that is wanted.
	int maxLoadsPerFrame = 0; // handed to the loader thread
	int framesBetweenLoads = 0;
	bool oneMipPerLoad = false;
	bool dropAll = false; // the UI sets it to drop every texture to its tail once

	// What TextureStreamer::Update last did, for the UI.
	uint32_t textureCount = 0;
	uint32_t waitingCount = 0; // textures that want finer mips than they have
	uint32_t loadingCount = 0; // loads and evictions on the loader thread
	uint32_t loads = 0; // swapped in this frame
	uint32_t evictions = 0;
	float residentMB = 0.0f;
	float readMB = 0.0f; // read from disk by the loads and evictions swapped in
	float updateMs = 0.0f; // on the main thread
};

struct GeometryStreamingSettings
{
	bool clusterLod = true; // needs the partitioned TLAS; turning it off builds ordinary BLASes again
	float errorPixels = 1.0f; // a cluster is fine enough while its simplification error covers at most this many pixels
	int poolMB = 1024; // CLAS memory, the always-resident coarsest clusters included; applied by a rebuild
	int maxSelectedThousands = 1024; // clusters drawn per frame over every instance; applied by a rebuild
	int evictFrames = 120; // a group unused for this many frames gives its CLASes back
	int maxBuildsPerFrame = 4096; // CLASes built per frame
	bool freeze = false; // keep the chosen levels and loads as they are, to look around them
	bool dropAll = false; // the UI sets it to drop every group back to the coarsest once

	// What GeometryStreamer::Update and the last read back frame did, for the UI.
	uint32_t geometries = 0;
	uint32_t groups = 0;
	uint32_t clusters = 0;
	uint32_t residentGroups = 0;
	uint32_t residentClusters = 0;
	uint32_t coarsestClusters = 0;
	uint32_t waitingGroups = 0; // asked for and not yet resident
	uint32_t loads = 0; // groups made resident this frame
	uint32_t evictions = 0;
	uint32_t selectedClusters = 0; // drawn by the instances with BLASes of their own
	uint32_t pairs = 0; // (instance, group) pairs tested
	uint32_t ownBlases = 0; // instances with a BLAS of their own this frame; the rest use their geometry's coarsest
	uint32_t instances = 0;
	float poolMBUsed = 0.0f;
	float poolMBTotal = 0.0f;
	float blasMB = 0.0f; // the per frame cluster BLASes, every frame in flight
	float updateMs = 0.0f;
};

// Everything the UI can tweak; passes read it every frame.
struct RenderSettings
{
	RenderMode renderMode = RenderMode::RealTime;
	ReferenceSettings reference;

	SunSettings sun;
	LightSettings lights;
	LightSwarmSettings swarms;
	AnimationSettings animation;
	SpecularAASettings specularAA;
	PhotonSettings photons;
	AtmosphereSettings atmosphere;
	CloudSettings clouds;
	TextureStreamingSettings streaming;
	GeometryStreamingSettings geometry;

	float3 skyColour = { 0.45f, 0.65f, 1.0f };
	float skyIntensity = 1.0f;

	// Indirect bounces of each kind a path may take, 0 to kMaxBounces each: diffuse (diffuse, diffuse
	// transmission, subsurface and fuzz lobes) and specular (specular reflection and transmission, coat,
	// pass-throughs).
	int maxDiffuseBounces = 2;
	int maxSpecularBounces = 8;
	// Real-time: paths per pixel each frame, averaged, 1 to kMaxSamplesPerPixel. Under DLSS-RR they all start
	// through the frame's jitter.
	int samplesPerPixel = 1;
	// RTXPT's firefly filter
	bool fireflyFilter = true;
	float fireflyFilterThreshold = 0.050f;
	// Camera-visible opaque surfaces whose reflection is at most reflectionMinProbabilityMaxRoughness (perceptual)
	// rough pick that lobe with at least this probability, the other lobes' shares scaled down: unbiased, it moves
	// noise from small bright reflections (emitters in polished floors) to the diffuse lobe. 0 = off, at most 0.95.
	float reflectionMinProbability = 0.5f;
	float reflectionMinProbabilityMaxRoughness = 0.3f;
	// DXR 1.2 shader execution reordering: switches to the path tracing pipeline that reorders
	// threads by material before shading each hit. Ignored where the device has no SER.
	bool shaderExecutionReordering = true;
	// Shadow rays as inline ray queries (INLINE_SHADOWS) instead of TraceRay with the shadow hit group.
	bool inlineShadowRays = true;
	// The sky and cloud passes on the async compute queue, overlapping the TLAS update and light tree build on the
	// graphics queue, where the path tracer and everything after it then run. Off: everything on graphics.
	bool asyncCompute = false;
	bool opacityMicromaps = true;
	int opacityMicromap2StateBounce = 1;
	// Performance approximations past this many diffuse bounces, 0 = off (FrameConstants): rays skip blended
	// instances and alpha tests; hits load materials without normal maps, solid subsurface as Lambertian.
	int opaqueAlphaDiffuseBounces = 1;
	int reducedMaterialDiffuseBounces = 1;
	// Static primitives placed together (the same world matrix, the parts of one plant) as one TLAS instance
	// of a multi-geometry BLAS (RenderGPUScene::SetMergeInstances). Changing it rebuilds every BLAS and TLAS.
	bool mergeInstances = true;
	// Partitioned TLASes where the device has them (RenderGPUScene::SetPartitionedTLAS): a new pose rebuilds only the
	// moving instances' partitions, written on the GPU. Off, or without support: ordinary TLASes rebuilt whole.
	// Changing it rebuilds every BLAS and TLAS.
	bool partitionedTlas = true;
	bool specularMaterials = true;
	bool transmissiveMaterials = true;
	// Blended (ALPHA_MODE_BLEND) surfaces block shadow rays, by chance at their alpha. Off suits decals, which
	// would otherwise shadow the wall they lie on.
	bool blendedShadows = false;
	// DLSS-RR guides of blended surfaces: the layer mixed with what is behind it by opacity, deterministically,
	// instead of whichever layer the camera ray took by chance (FrameConstants::blendGuides).
	bool blendGuides = true;
	int glassReflectionSplits = 2;
	// Solid subsurface materials: the orders of scattering inside the object that are rendered, light
	// straight through and one scattering event path traced, the rest from a diffusion profile. All off
	// falls back to OpenPBR's Lambertian stand-in. The radius scale multiplies every material's radius.
	bool subsurfaceZeroScattering = true;
	bool subsurfaceSingleScattering = true;
	bool subsurfaceMultipleScattering = true;
	float subsurfaceRadiusScale = 1.0f;
	// glTF has no diffuse roughness: the base's EON diffuse takes this fraction of the specular roughness, 0 = Lambert.
	float diffuseRoughnessScale = 0.33f;
	// Turquin's multiple-scattering energy compensation on the GGX lobes (MATERIAL_OVERRIDE_NO_MULTISCATTER when off).
	bool specularMultiScatter = true;

	bool rayConeTextureLod = true;
	float textureLodBias = 0.0f;
	float rayConeBsdfSpread = 1.0f;
	int anisotropicSegments = 1;

	float exposureEV = 0.0f; // the exposure, or with autoExposure its compensation
	// Exposure from the luminance histogram of each frame (AutoExposurePass), adapting over time, at most
	// maxAutoExposureEV with the compensation included.
	bool autoExposure = true;
	float maxAutoExposureEV = 4.0f;
	ToneMappingOperator toneMapOperator = TONEMAP_NEUTWO;
	float whiteClip = 100.0f; // scene value the Neutwo curve maps to its peak (1.0 = paper white)

	// HDR10 output: scene 1.0 = paperWhiteNits.
	float paperWhiteNits = 203.0f; // BT.2408 reference white
	float peakNits = 1000.0f; // overwritten with the display's reported peak at startup
	bool hdrGammaCorrection = true; // match the 2.2 gamma SDR displays decode with

	// Film look LUT on the display-encoded SDR image after the tone mapper; in HDR the graded SDR image is carried up
	// to the peak. 0 = none, i = GetFilmLutFiles()[i - 1] (FilmLut.h, the .dds files in assets/luts).
	int filmLut = 0;
	float filmLutStrength = 1.0f; // blend from the tone mapper's output (0) to the LUT's (1)

	// Bloom, blended into the HDR image after upscaling: the mean of bloomLevels ever blurrier half-resolution
	// levels replaces bloomStrength of the image.
	bool bloom = true;
	float bloomStrength = 0.1f;
	int bloomLevels = 6; // 1 to kMaxBloomLevels, each doubles the radius
	bool bloomSun = false;

	LensFlareSettings lensFlare;

	// Film grain, added after tone mapping in display-encoded space.
	bool filmGrain = true;
	float filmGrainStrength = 0.008f; // standard deviation in sRGB-encoded units at mid-grey
	float filmGrainSize = 1.0f; // output pixels
	float filmGrainColour = 1.0f; // 0 = monochrome, 1 = independent per channel
	float filmGrainResponse = 1.0f; // mid-tone emphasis, 0 = the same grain at every level
	float filmGrainFps = 60.0f; // how often the grain pattern changes, 0 = static

	// Lens vignette on the exposed scene light, before tone mapping: the exponent on the corner falloff.
	bool vignette = true;
	float vignetteStrength = 0.25f;

	DLSSMode dlssMode = DLSSMode::MaxQuality;
	DLSSRayReconstructionPreset rrPreset = DLSSRayReconstructionPreset::PresetF;
	// DLSS Frame Generation, which runs only with DLSS-RR (its depth and motion vectors are RR's guides) and never for
	// the reference. framesToGenerate generated frames follow each rendered one: 1 = 2x.
	bool frameGeneration = false;
	int framesToGenerate = 1;
	// DLSS-G picks the multiplier each frame, up to framesToGenerate's, to hold the display's refresh rate.
	bool dynamicFrameGeneration = false;
	// NVIDIA Reflex, which frame generation needs; on by default as NVIDIA asks.
	ReflexMode reflexMode = ReflexMode::LowLatency;
	// Primary surface replacement: the guides of a mirror or pane of glass (at most this rough, and
	// reflecting or transmitting mostly through its specular lobe) describe the surface it reflects or
	// refracts, so RR denoises that surface's texture detail as it would on screen instead of blurring
	// it as the mirror's or glass's lighting.
	bool primarySurfaceReplacement = true;
	float psrMaxRoughness = 0.01f;
	// Curved mirrors and glass keep PSR too, with motion vectors traced through them by ray differentials,
	// unless they shrink the image of the surface they show by more than psrMaxMinification (linear).
	bool psrCurvedSurfaces = true;
	float psrMaxMinification = 64.0f;
	// A chain that leaves into the sky puts the sky in the guides' place (FrameConstants::psrSky).
	bool psrSky = true;
	// Past the camera's first surface, a chain through smooth glass always takes the lobe it follows, so its guides
	// never hold last frame's; the other lobe's light (faint internal reflections) is left out.
	bool psrStrongerLobe = true;
	// The specular hit distance of the guides' surface, which places its reflection for the specular motion
	// vectors, from a ray RayGen traces along the lobe's dominant direction rather than from the path's sampled
	// reflection, so it is the same every frame for the same view. PSR's virtual surfaces and panes of glass keep
	// the path's, and the hold below.
	bool specularHitDistanceRay = true;
	// Surfaces at most this rough keep last frame's specular hit distance in frames whose path took
	// the diffuse lobe, so the guide does not flicker between a distance and none.
	bool holdSpecularHitDistance = true;
	float holdHitDistanceMaxRoughness = 0.25f;
	// Only surfaces at most this rough get specular motion vectors that follow their reflection; rougher ones get
	// the surface's own, since one hit distance cannot place a glossy blur of things at many depths (a light's
	// streak on a shiny floor) and the field it gives jumps across the highlight. Bevy Solari's cut-off
	// (GGX alpha 0.0625). 1 = always the reflection.
	float specularMotionMaxRoughness = 0.25f;
	// While the animated instances move, the surface the guides describe also traces its light sample's shadow
	// ray in last frame's TLAS, and where the light was blocked differently DLSS-RR is told to trust the current
	// frame over its history (bias current colour mask), so moving shadows do not ghost.
	bool shadowChangeMask = true;
	// Preset F only: DLSS-RR's responsivity mask on the smooth reflectors the camera sees, so it keeps less history
	// for their reflections (an emitter's image trailing across a polished floor), this much at a mirror and falling
	// to none at reflectionResponsivityMaxRoughness (perceptual). 0 = off.
	float reflectionResponsivity = 0.5f;
	float reflectionResponsivityMaxRoughness = 0.25f;
	// DLSS-RR albedo/normal/roughness guides averaged over this many extra sub-pixel camera rays, 0 = off
	// (FrameConstants::guideSamples, at most 8).
	int guideSamples = 0;
	// Set by the main loop for a frame whose view does not follow on from the last (another view chosen, the
	// scene camera starting, stopping or looping), so DLSS drops its history.
	bool cameraCut = false;
	// Debug: one guide in place of the image (GuideViewPass), or with guideViewChange how much it changed since
	// last frame along the motion vectors, as heat scaled by guideViewGain. guideViewHeld tints the pixels that kept
	// last frame's guides because their PSR chain broke by chance.
	GuideView guideView = GUIDE_VIEW_OFF;
	bool guideViewChange = false;
	bool guideViewHeld = false;
	float guideViewGain = 1.0f;

	// The view: 0 = the user's free camera, k = the scene's k-th still glTF camera
	// (RenderGPUScene::GetStillCameraPose(k - 1)), its field of view too, ignoring the mouse and keys. Back on 0,
	// the free camera is where it was left.
	uint32_t view = 0;
	float cameraSpeed = 5.0f; // world units per second
	// Set by the Camera panel, carried out (and cleared) by the main loop: the camera bookmark beside the
	// scene, so captures for an A/B comparison can be taken from exactly the same view. Restoring goes back to
	// the user's view.
	enum class CameraBookmarkRequest
	{
		None,
		Save,
		Restore
	};
	CameraBookmarkRequest cameraBookmarkRequest = CameraBookmarkRequest::None;
	bool cameraBookmarkExists = false; // the main loop keeps it current, for the Restore button
};
