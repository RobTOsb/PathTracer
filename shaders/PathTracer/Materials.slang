// glTF material rows to OpenPBR parameters, for the integrator and the any-hit shaders.
import OpenPBRBSDF;
import PathTracer.Geometry;
import PathTracer.Math;
import PathTracer.Random;
import PathTracer.RayTracing;
import PathTracer.Resources;

// kMinIor in RenderGPUScene.cpp: an interface that hardly reflects or bends light, which the BSDF's
// Fresnel and refraction handle badly.
static const float MIN_IOR = 1.05;

// Spec default values, with an identity basis that the caller overwrites per hit.
OpenPBRBaseParams OpenPBRDefaults()
{
    OpenPBRBaseParams p;
    p.baseWeight = 1.0;
    p.baseColour = float3(0.8, 0.8, 0.8);
    p.baseMetalness = 0.0;
    p.baseDiffuseRoughness = 0.0;
    p.specularWeight = 1.0;
    p.specularColour = float3(1.0, 1.0, 1.0);
    p.specularRoughness = 0.3;
    p.specularRoughnessAnisotropy = 0.0;
    p.specularIor = 1.5;
    p.transmissionWeight = 0.0;
    p.transmissionColour = float3(1.0, 1.0, 1.0);
    p.transmissionDepth = 0.0;
    p.subsurfaceWeight = 0.0;
    p.subsurfaceColour = float3(0.8, 0.8, 0.8);
    p.subsurfaceScatterAnisotropy = 0.0;
    p.subsurfaceRadius = float3(0.0, 0.0, 0.0);
    p.coatWeight = 0.0;
    p.coatColour = float3(1.0, 1.0, 1.0);
    p.coatRoughness = 0.0;
    p.coatIor = 1.6;
    p.coatDarkening = 1.0;
    p.fuzzWeight = 0.0;
    p.fuzzColour = float3(1.0, 1.0, 1.0);
    p.fuzzRoughness = 0.5;
    p.microfacetMultiScatter = (g_Frame.materialOverrides & MATERIAL_OVERRIDE_NO_MULTISCATTER) == 0;
    p.geometryThinWalled = false;
    p.geometryTangent = float3(1.0, 0.0, 0.0);
    p.geometryBitangent = float3(0.0, 1.0, 0.0);
    p.geometryNormal = float3(0.0, 0.0, 1.0);
    p.geometryCoatNormal = float3(0.0, 0.0, 1.0);
    return p;
}

// glTF clearcoat as OpenPBR coat: white, of IOR 1.5. glTF has no darkening; this keeps OpenPBR's default
// of 1, so coated base colours come out a little darker than in glTF viewers. Set on every material, coat
// or not, so the IOR is a constant the compiler folds the coat's Fresnel terms with.
void SetGltfClearcoat(inout OpenPBRBaseParams p, float weight, float roughness, float3 normal)
{
    p.coatWeight = saturate(weight);
    p.coatRoughness = saturate(roughness);
    p.coatIor = 1.5;
    p.geometryCoatNormal = normal;
}

// glTF transmission in OpenPBR terms: the base colour tints what crosses the surface, unless a
// volume's attenuation sets the medium instead (assets rarely use both).
void SetTransmission(inout OpenPBRBaseParams p, MaterialData material, float transmission, bool thinWalled)
{
    p.transmissionWeight = saturate(transmission);
    p.specularIor = material.ior;
    p.geometryThinWalled = thinWalled;
    if (!thinWalled && material.attenuationDistance < FLT_MAX)
    {
        p.transmissionColour = material.attenuationColour;
        p.transmissionDepth = material.attenuationDistance;
    }
    else
    {
        p.transmissionColour = p.baseColour;
    }
}

// glTF specular (KHR_materials_specular) in OpenPBR terms. glTF scales the dielectric F0 by the weight and
// tints it by the colour, F0 = min(F0(ior) colour, 1) weight, and leaves metals alone. OpenPBR's
// specularWeight would scale metals too, so the weight goes into the IOR as its [modulated_ior] would
// put it, which also bends refraction a little where glTF does not. A colour above 1 moves its excess
// into the weight, and metals keep a white F82 tint. glTF's grazing reflectance (the weight, untinted)
// becomes OpenPBR's (1, tinted). Call after SetTransmission, which sets the IOR.
void SetGltfSpecular(inout OpenPBRBaseParams p, float weight, float3 colour)
{
    float excess = MaxComponent(colour);
    if (excess > 1.0)
    {
        weight *= excess;
        colour /= excess;
    }
    // Kept off 1 like the material's own IOR (kMinIor in RenderGPUScene.cpp), which a zero weight would
    // otherwise reach exactly.
    p.specularIor = max(ModulatedIORRatio(p.specularIor, max(weight, 0.0)), MIN_IOR);
    p.specularColour = lerp(saturate(colour), float3(1.0, 1.0, 1.0), p.baseMetalness);
}

// glTF anisotropic GGX in OpenPBR terms. glTF stretches alpha along the anisotropy direction to
// mix(r^2, 1, s^2) and keeps r^2 across it. OpenPBR (GGXAlpha) has alphaT = r'^2 sqrt(2 / (1 + (1 - a)^2))
// and alphaB = (1 - a) alphaT, so 1 - a = alphaB / alphaT and r'^2 is the RMS of the two alphas, which
// gives the same lobe exactly. The tangent must already point along the anisotropy direction.
void SetGltfAnisotropy(inout OpenPBRBaseParams p, float strength)
{
    float alphaB = p.specularRoughness * p.specularRoughness;
    float alphaT = lerp(alphaB, 1.0, strength * strength);
    if (alphaT <= 0.0)
        return;
    p.specularRoughnessAnisotropy = 1.0 - alphaB / alphaT;
    p.specularRoughness = sqrt(sqrt(0.5 * (alphaT * alphaT + alphaB * alphaB)));
}

// glTF has no diffuse roughness, so the base's EON diffuse takes the Rendering panel's fraction of the
// specular roughness (as widened by specular AA and made isotropic by SetGltfAnisotropy).
void SetDiffuseRoughness(inout OpenPBRBaseParams p)
{
    p.baseDiffuseRoughness = g_Frame.diffuseRoughnessScale * p.specularRoughness;
}

// glTF sheen as OpenPBR fuzz: fuzzWeight * fuzzColour is the sheen colour, which makes the lobe the
// sheen colour times the LTC and leaves 1 - max(sheen colour) E_F(wo) to the layers below, as in
// KHR_materials_sheen's albedo scaling. Only the lobe's shape differs, Zeltner's LTC in place of Charlie.
void SetGltfSheen(inout OpenPBRBaseParams p, float3 sheen, float roughness)
{
    sheen = saturate(sheen);
    p.fuzzWeight = MaxComponent(sheen);
    p.fuzzColour = p.fuzzWeight > 0.0 ? sheen / p.fuzzWeight : float3(1.0, 1.0, 1.0);
    p.fuzzRoughness = saturate(roughness);
}

// The Rendering panel's debug switches (MaterialOverrideFlags), applied to every material.
void ApplyMaterialOverrides(inout OpenPBRBaseParams p)
{
    if ((g_Frame.materialOverrides & MATERIAL_OVERRIDE_NO_SPECULAR) != 0)
    {
        p.baseMetalness = 0.0;
        p.specularColour = float3(0.0, 0.0, 0.0);
        p.coatWeight = 0.0;
    }
    if ((g_Frame.materialOverrides & MATERIAL_OVERRIDE_NO_TRANSMISSION) != 0)
    {
        p.transmissionWeight = 0.0;
        if (p.geometryThinWalled)
            p.subsurfaceWeight = 0.0;
    }
}

// A GPU_MATERIAL_SIMPLE material's layers as the constants they are, so the compiler drops every lobe
// but the base's diffuse and specular from the code that follows.
void SimplifyMaterial(inout OpenPBRBaseParams p)
{
    OpenPBRBaseParams d = OpenPBRDefaults();
    p.specularColour = d.specularColour;
    p.specularRoughnessAnisotropy = 0.0;
    p.transmissionWeight = 0.0;
    p.transmissionColour = d.transmissionColour;
    p.transmissionDepth = 0.0;
    p.subsurfaceWeight = 0.0;
    p.subsurfaceColour = d.subsurfaceColour;
    p.subsurfaceScatterAnisotropy = 0.0;
    p.subsurfaceRadius = float3(0.0, 0.0, 0.0);
    p.coatWeight = 0.0;
    p.coatRoughness = 0.0;
    p.geometryCoatNormal = d.geometryCoatNormal;
    p.fuzzWeight = 0.0;
    p.fuzzColour = d.fuzzColour;
    p.fuzzRoughness = d.fuzzRoughness;
    // Without transmission or subsurface, a thin wall shades as a solid opaque surface.
    p.geometryThinWalled = false;
}

// Geometric specular antialiasing (Tokuyoshi and Kaplanyan 2019, "Improved Geometric Specular
// Antialiasing"): the lobe widened by the variance of the normals across the pixel, added to alpha^2.
float WidenRoughness(float roughness, float variance)
{
    float r2 = roughness * roughness;
    return sqrt(sqrt(min(r2 * r2 + variance, 1.0)));
}

// What LoadMaterial widens the specular lobes by. Zero for none.
struct SpecularAA
{
    // The covariance of the vertex normals' turn across the ray cone's footprint, already times the kernel
    // (FrameConstants::specularAAVariance): xx, xy, yy in the hit's shape frame (T, cross(N, T)).
    float3 normalCovariance;
    float normalMapScale; // times the normal maps' variance from their mips (Toksvig)
    // Lobes whose own roughness is 0 (below SPECULAR_AA_SMOOTH_ROUGHNESS) stay as they are: mirrors and smooth glass
    // keep their sharp reflections and refractions, and only lobes that are already rough widen.
    bool roughOnly;
};

// Below half an 8-bit step, so a 0 in a BC7-compressed roughness map still counts as 0.
static const float SPECULAR_AA_SMOOTH_ROUGHNESS = 0.5 / 255.0;

SpecularAA NoSpecularAA()
{
    SpecularAA aa;
    aa.normalCovariance = float3(0.0, 0.0, 0.0);
    aa.normalMapScale = 0.0;
    aa.roughOnly = false;
    return aa;
}

// roughOnly: see SpecularAA::roughOnly.
SpecularAA FootprintSpecularAA(HitInfo hit, float3 wo, float coneWidth, bool roughOnly)
{
    SpecularAA aa;
    aa.normalMapScale = g_Frame.specularAANormalMapScale;
    aa.roughOnly = roughOnly;
    float3 B = cross(hit.N, hit.T);
    float cosView = max(abs(dot(hit.N, wo)), 0.1);
    float2 u = float2(dot(wo, hit.T), dot(wo, B)) / cosView;
    float w2 = g_Frame.specularAAVariance * coneWidth * coneWidth;
    float2x2 footprint = w2 * float2x2(1.0 + u.x * u.x, u.x * u.y, u.x * u.y, 1.0 + u.y * u.y);
    float2x2 S = float2x2(hit.shape.x, hit.shape.y, hit.shape.z, hit.shape.w);
    float2x2 C = mul(mul(S, footprint), transpose(S));
    aa.normalCovariance = float3(C[0][0], 0.5 * (C[0][1] + C[1][0]), C[1][1]);
    return aa;
}

float UnresolvedShare(float lambda)
{
    float t2 = lambda / max(g_Frame.specularAAVariance, 1.0e-20);
    float t02 = g_Frame.specularAAResolvedTurn * g_Frame.specularAAResolvedTurn;
    return t2 * t2 / max(t2 * t2 + t02 * t02, 1.0e-30);
}

void WidenSpecular(inout OpenPBRBaseParams p, inout HitInfo hit, bool simple, float lambda1, float lambda2, float3 major,
                   float normalVariance)
{
    float maxVariance = g_Frame.specularAAMaxVariance;
    if (simple)
    {
        // SimplifyMaterial drops anisotropy: the larger axis all round.
        p.specularRoughness = WidenRoughness(p.specularRoughness, min(lambda1 + normalVariance, maxVariance));
        return;
    }

    // GGXAlpha without its floor, so that adding nothing leaves the lobe as it was.
    float r2 = p.specularRoughness * p.specularRoughness;
    float oneMinusA = 1.0 - p.specularRoughnessAnisotropy;
    float alphaT = r2 * sqrt(2.0 / (1.0 + oneMinusA * oneMinusA));
    float alphaB = oneMinusA * alphaT;
    if (p.specularRoughnessAnisotropy <= 0.0 && lambda1 > lambda2)
        RotateTangent(hit, major);
    float c2 = saturate(dot(major, hit.T) * dot(major, hit.T));
    float alphaT2 = min(alphaT * alphaT + min(lerp(lambda2, lambda1, c2) + normalVariance, maxVariance), 1.0);
    float alphaB2 = min(alphaB * alphaB + min(lerp(lambda1, lambda2, c2) + normalVariance, maxVariance), 1.0);
    if (alphaB2 > alphaT2)
    {
        RotateTangent(hit, cross(hit.N, hit.T));
        float swap = alphaT2;
        alphaT2 = alphaB2;
        alphaB2 = swap;
    }
    // Back through SetGltfAnisotropy's mapping, which GGXAlpha inverts.
    p.specularRoughnessAnisotropy = alphaT2 > 0.0 ? 1.0 - sqrt(alphaB2 / alphaT2) : 0.0;
    p.specularRoughness = sqrt(sqrt(0.5 * (alphaT2 + alphaB2)));
}

// Toksvig: a normal map's mips average its normals, which come out the shorter the more they spread.
// Their variance as a vMF lobe of the averaged length, 2 * 0.25 / kappa for kappa = (3r - r^3) / (1 - r^2)
// as in Filament, slopes scaled by the map's scale. The few thousandths an 8-bit, BC7-encoded normal
// falls short of unit length at the top mip do not count as spread.
float NormalMapVariance(float3 averaged, float scale)
{
    float r = min(length(averaged) + 1.0 / 128.0, 1.0);
    return 0.5 * (1.0 - r * r) / max(3.0 * r - r * r * r, 1.0e-4) * scale * scale;
}

// Reads the material row once, samples all of its textures and applies the normal map to hit.Ns.
// The textures are filtered over the footprint of a ray cone coneWidth wide where it meets the surface.
// simple: the row is GPU_MATERIAL_SIMPLE, so only the base's textures are read.
// specularAA: geometric specular antialiasing (FootprintSpecularAA), NoSpecularAA() for none. Pass-through thin walls
// are left alone, and glass unless FrameConstants::specularAAGlass.
// reduced: a hit deep in a diffuse path (FrameConstants::reducedMaterialDiffuseBounces), which skips the normal maps
// and takes solid subsurface as the Lambertian stand-in.
OpenPBRBaseParams LoadMaterial(inout HitInfo hit, float coneWidth, bool anisotropic, bool simple, SpecularAA specularAA,
                               bool reduced = false)
{
    MaterialData material = LoadGpuMaterial(hit.materialId);
    float2 uv = hit.uv;
    float2 ddx = hit.uvGradients.xy * coneWidth;
    float2 ddy = hit.uvGradients.zw * coneWidth;

    // The vertex normals' covariance along its axes, lambda1 >= lambda2, the first along major (world space), taken
    // in the shape frame before anisotropy turns the tangent.
    float3 cov = specularAA.normalCovariance;
    float halfTrace = 0.5 * (cov.x + cov.z);
    float deviation = sqrt(0.25 * (cov.x - cov.z) * (cov.x - cov.z) + cov.y * cov.y);
    float lambda1 = max(halfTrace + deviation, 0.0);
    float lambda2 = max(halfTrace - deviation, 0.0);
    lambda1 *= UnresolvedShare(lambda1);
    lambda2 *= UnresolvedShare(lambda2);
    float2 axis = cov.x >= cov.z ? float2(lambda1 - cov.z, cov.y) : float2(cov.y, lambda1 - cov.x);
    float axisLengthSq = dot(axis, axis);
    axis = axisLengthSq > 1.0e-20 ? axis * rsqrt(axisLengthSq) : float2(1.0, 0.0);
    float3 major = hit.T * axis.x + cross(hit.N, hit.T) * axis.y;

    // Tangent-space normal map: +X along the tangent, +Y along the bitangent, +Z along N.
    float normalVariance = 0.0;
    if (!reduced && material.normalTexture != INVALIDDESCRIPTORHANDLE)
    {
        float3 tn = SampleTextureGrad(material.normalTexture, uv, ddx, ddy, anisotropic).xyz * 2.0 - 1.0;
        if (specularAA.normalMapScale > 0.0)
            normalVariance += specularAA.normalMapScale * NormalMapVariance(tn, material.normalScale);
        tn.y = -tn.y; // flip green channel (DirectX-style normal map convention)
        tn.xy *= material.normalScale;
        tn.z = max(tn.z, 0.0);
        hit.Ns = normalize(hit.T * tn.x + hit.B * tn.y + hit.N * tn.z);
    }

    // The coat has a normal map of its own, and without one follows the vertex normal (glTF), in the
    // tangent space before anisotropy turns it.
    float coatWeight = material.coatWeight;
    float coatRoughness = material.coatRoughness;
    float3 coatNormal = hit.N;
    float coatNormalVariance = 0.0;
    if (!simple && coatWeight > 0.0)
    {
        if (material.coatWeightTexture != INVALIDDESCRIPTORHANDLE)
            coatWeight *= SampleTextureGrad(material.coatWeightTexture, uv, ddx, ddy, anisotropic).r;
        if (material.coatRoughnessTexture != INVALIDDESCRIPTORHANDLE)
            coatRoughness *= SampleTextureGrad(material.coatRoughnessTexture, uv, ddx, ddy, anisotropic).g;
        if (!reduced && material.coatNormalTexture != INVALIDDESCRIPTORHANDLE)
        {
            float3 tn = SampleTextureGrad(material.coatNormalTexture, uv, ddx, ddy, anisotropic).xyz * 2.0 - 1.0;
            if (specularAA.normalMapScale > 0.0)
                coatNormalVariance += specularAA.normalMapScale * NormalMapVariance(tn, material.coatNormalScale);
            tn.y = -tn.y;
            tn.xy *= material.coatNormalScale;
            tn.z = max(tn.z, 0.0);
            coatNormal = normalize(hit.T * tn.x + hit.B * tn.y + hit.N * tn.z);
        }
    }

    float3 baseColour = material.baseColour.rgb;
    if (material.albedoTexture != INVALIDDESCRIPTORHANDLE)
        baseColour *= SampleTextureGrad(material.albedoTexture, uv, ddx, ddy, anisotropic).rgb;

    float roughness = material.roughness;
    float metallic = material.metallic;
    if (material.roughMetalTexture != INVALIDDESCRIPTORHANDLE)
    {
        float4 roughMetal = SampleTextureGrad(material.roughMetalTexture, uv, ddx, ddy, anisotropic);
        roughness *= roughMetal.g;
        metallic *= roughMetal.b;
    }

    float transmission = material.transmission;
    if (!simple && transmission > 0.0 && material.transmissionTexture != INVALIDDESCRIPTORHANDLE)
        transmission *= SampleTextureGrad(material.transmissionTexture, uv, ddx, ddy, anisotropic).r;
    bool thinWalled = (material.transmissionFlags & TRANSMISSION_THIN_WALLED) != 0;
    // A pass-through wall's reflection stays as it is. Glass widens only if asked: its PSR depends on its roughness.
    bool widen = (lambda1 > 0.0 || normalVariance > 0.0 || coatNormalVariance > 0.0) &&
                 (transmission <= 0.0 || (g_Frame.specularAAGlass != 0 && !IsPassThrough(material)));
    // The coat's lobe is isotropic, so it takes the covariance's larger axis.
    if (widen && !(specularAA.roughOnly && coatRoughness < SPECULAR_AA_SMOOTH_ROUGHNESS))
        coatRoughness = WidenRoughness(coatRoughness, min(lambda1 + coatNormalVariance, g_Frame.specularAAMaxVariance));

    float anisotropyStrength = 0.0;
    float2 anisotropy = material.anisotropy;
    if (!simple && any(anisotropy != 0.0))
    {
        float2 direction = anisotropy;
        anisotropyStrength = length(anisotropy);
        if (material.anisotropyTexture != INVALIDDESCRIPTORHANDLE)
        {
            float3 texel = SampleTextureGrad(material.anisotropyTexture, uv, ddx, ddy, anisotropic).rgb;
            float2 texDirection = texel.rg * 2.0 - 1.0;
            direction = float2(anisotropy.x * texDirection.x - anisotropy.y * texDirection.y,
                               anisotropy.y * texDirection.x + anisotropy.x * texDirection.y);
            anisotropyStrength *= texel.b;
        }
        // Mips average opposite directions towards zero; the rotation alone is the best guess there.
        float lengthSq = dot(direction, direction);
        direction = lengthSq > 1.0e-8 ? direction * rsqrt(lengthSq) : anisotropy * rsqrt(dot(anisotropy, anisotropy));
        // The normal map's tangent space: glTF's +Y is -hit.B. The shape turns with it, for PSR's ray differentials.
        RotateTangent(hit, hit.T * direction.x - hit.B * direction.y);
    }

    if (any(material.emissive > 0.0))
    {
        hit.emission = material.emissive;
        if (material.emissiveTexture != INVALIDDESCRIPTORHANDLE)
            hit.emission *= SampleTextureGrad(material.emissiveTexture, uv, ddx, ddy, anisotropic).rgb;
    }

    OpenPBRBaseParams p = OpenPBRDefaults();
    p.baseColour = baseColour;
    p.baseMetalness = saturate(metallic);
    p.specularRoughness = saturate(roughness);
    SetTransmission(p, material, transmission, thinWalled);
    float specularWeight = material.specularWeight;
    float3 specularColour = material.specularColour;
    if (!simple && material.specularTexture != INVALIDDESCRIPTORHANDLE)
        specularWeight *= SampleTextureGrad(material.specularTexture, uv, ddx, ddy, anisotropic).a;
    if (!simple && material.specularColourTexture != INVALIDDESCRIPTORHANDLE)
        specularColour *= SampleTextureGrad(material.specularColourTexture, uv, ddx, ddy, anisotropic).rgb;
    SetGltfSpecular(p, specularWeight, specularColour);
    if (anisotropyStrength > 0.0)
        SetGltfAnisotropy(p, saturate(anisotropyStrength));
    if (widen && !(specularAA.roughOnly && p.specularRoughness < SPECULAR_AA_SMOOTH_ROUGHNESS))
        WidenSpecular(p, hit, simple, lambda1, lambda2, major, normalVariance);
    SetDiffuseRoughness(p);
    if (!simple && any(material.sheenColour > 0.0))
    {
        float3 sheen = material.sheenColour;
        if (material.sheenColourTexture != INVALIDDESCRIPTORHANDLE)
            sheen *= SampleTextureGrad(material.sheenColourTexture, uv, ddx, ddy, anisotropic).rgb;
        float sheenRoughness = material.sheenRoughness;
        if (material.sheenRoughnessTexture != INVALIDDESCRIPTORHANDLE)
            sheenRoughness *= SampleTextureGrad(material.sheenRoughnessTexture, uv, ddx, ddy, anisotropic).a;
        SetGltfSheen(p, sheen, sheenRoughness);
    }
    SetGltfClearcoat(p, coatWeight, coatRoughness, coatNormal);

    // On a thin wall the subsurface is split between diffuse reflection and diffuse transmission by its
    // anisotropy. In a solid object it is a scattering medium instead, unless the Rendering panel
    // turned all of it off.
    if (!simple && material.subsurfaceWeight > 0.0)
    {
        float weight = material.subsurfaceWeight;
        if (material.subsurfaceWeightTexture != INVALIDDESCRIPTORHANDLE)
            weight *= SampleTextureGrad(material.subsurfaceWeightTexture, uv, ddx, ddy, anisotropic)
                          [material.subsurfaceWeightChannel];
        float3 colour = material.subsurfaceColour;
        if (material.subsurfaceColourTexture != INVALIDDESCRIPTORHANDLE)
            colour *= SampleTextureGrad(material.subsurfaceColourTexture, uv, ddx, ddy, anisotropic).rgb;
        p.subsurfaceWeight = saturate(weight);
        p.subsurfaceColour = colour;
        p.subsurfaceScatterAnisotropy = material.subsurfaceScatterAnisotropy;
        if (!thinWalled && g_Frame.subsurfaceComponents != 0 && !reduced)
        {
            float3 radius = material.subsurfaceRadius;
            if (material.subsurfaceRadiusTexture != INVALIDDESCRIPTORHANDLE)
                radius *= SampleTextureGrad(material.subsurfaceRadiusTexture, uv, ddx, ddy, anisotropic).rgb;
            if (material.subsurfaceScaleTexture != INVALIDDESCRIPTORHANDLE)
                radius *= SampleTextureGrad(material.subsurfaceScaleTexture, uv, ddx, ddy, anisotropic)
                              [material.subsurfaceScaleChannel];
            p.subsurfaceRadius = radius * g_Frame.subsurfaceRadiusScale;
        }
    }

    if (simple)
        SimplifyMaterial(p);
    ApplyMaterialOverrides(p);
    return p;
}

// How far the base's normal map (or the coat's) spreads its normals over a ray cone coneWidth wide where it meets the
// surface, the variance LoadMaterial's specular antialiasing would add (NormalMapVariance), 0 without a map.
float FootprintNormalMapVariance(HitInfo hit, float coneWidth, bool coat)
{
    MaterialData material = LoadGpuMaterial(hit.materialId);
    uint texture = coat ? material.coatNormalTexture : material.normalTexture;
    if (texture == INVALIDDESCRIPTORHANDLE)
        return 0.0;
    float3 tn = SampleTextureGrad(texture, hit.uv, hit.uvGradients.xy * coneWidth, hit.uvGradients.zw * coneWidth, false)
                    .xyz * 2.0 - 1.0;
    return NormalMapVariance(tn, coat ? material.coatNormalScale : material.normalScale);
}

// What LoadMaterial sets per hit, in fewer registers: halves, the shading frame octahedral. The rest
// keeps the constants of OpenPBRDefaults and SetGltfClearcoat, which the compiler folds into the BSDF.
struct PackedMaterial
{
    uint4 base;     // half: baseColour rgb, baseMetalness, specularRoughness, specularRoughnessAnisotropy, specularIor, transmissionWeight
    uint4 layers;   // half: transmissionColour rgb, subsurfaceWeight, subsurfaceColour rgb, subsurfaceScatterAnisotropy
    uint4 coatFuzz; // half: coatWeight, coatRoughness, fuzzWeight, fuzzRoughness; unorm8: fuzzColour, specularColour
    float4 medium;  // transmissionDepth, subsurfaceRadius
    uint3 basis;    // octahedral: geometryNormal, geometryTangent, geometryCoatNormal
    bool thinWalled;
};

// A weight too small for a half still counts as nonzero, so the lobes it switches on stay on.
float KeepNonzero(float weight)
{
    return weight > 0.0 ? max(weight, 6.0e-8) : 0.0;
}

PackedMaterial PackMaterial(OpenPBRBaseParams p)
{
    PackedMaterial m;
    m.base = uint4(PackHalf2(p.baseColour.rg), PackHalf2(float2(p.baseColour.b, p.baseMetalness)),
                   PackHalf2(float2(p.specularRoughness, p.specularRoughnessAnisotropy)),
                   PackHalf2(float2(p.specularIor, KeepNonzero(p.transmissionWeight))));
    m.layers = uint4(PackHalf2(p.transmissionColour.rg), PackHalf2(float2(p.transmissionColour.b, KeepNonzero(p.subsurfaceWeight))),
                     PackHalf2(p.subsurfaceColour.rg), PackHalf2(float2(p.subsurfaceColour.b, p.subsurfaceScatterAnisotropy)));
    m.coatFuzz = uint4(PackHalf2(float2(KeepNonzero(p.coatWeight), p.coatRoughness)),
                       PackHalf2(float2(KeepNonzero(p.fuzzWeight), p.fuzzRoughness)), PackUnorm3x8(p.fuzzColour),
                       PackUnorm3x8(p.specularColour));
    m.medium = float4(p.transmissionDepth, p.subsurfaceRadius);
    m.basis = uint3(OctEncode(p.geometryNormal), OctEncode(p.geometryTangent), OctEncode(p.geometryCoatNormal));
    m.thinWalled = p.geometryThinWalled;
    return m;
}

OpenPBRBaseParams UnpackMaterial(PackedMaterial m, bool simple)
{
    OpenPBRBaseParams p = OpenPBRDefaults();
    float2 h;
    h = UnpackHalf2(m.base.x);
    p.baseColour.rg = h;
    h = UnpackHalf2(m.base.y);
    p.baseColour.b = h.x;
    p.baseMetalness = h.y;
    h = UnpackHalf2(m.base.z);
    p.specularRoughness = h.x;
    p.specularRoughnessAnisotropy = h.y;
    SetDiffuseRoughness(p);
    h = UnpackHalf2(m.base.w);
    p.specularIor = h.x;
    p.transmissionWeight = h.y;

    h = UnpackHalf2(m.layers.x);
    p.transmissionColour.rg = h;
    h = UnpackHalf2(m.layers.y);
    p.transmissionColour.b = h.x;
    p.subsurfaceWeight = h.y;
    h = UnpackHalf2(m.layers.z);
    p.subsurfaceColour.rg = h;
    h = UnpackHalf2(m.layers.w);
    p.subsurfaceColour.b = h.x;
    p.subsurfaceScatterAnisotropy = h.y;

    h = UnpackHalf2(m.coatFuzz.y);
    p.fuzzWeight = h.x;
    p.fuzzRoughness = h.y;
    p.fuzzColour = UnpackUnorm3x8(m.coatFuzz.z);
    p.specularColour = UnpackUnorm3x8(m.coatFuzz.w);

    p.transmissionDepth = m.medium.x;
    p.subsurfaceRadius = m.medium.yzw;
    p.geometryThinWalled = m.thinWalled;

    // The tangent comes back perpendicular to the normal, which the quantization does not keep exactly.
    float3 N = OctDecode(m.basis.x);
    float3 T = OctDecode(m.basis.y);
    p.geometryNormal = N;
    p.geometryTangent = normalize(T - N * dot(N, T));
    p.geometryBitangent = cross(N, p.geometryTangent);
    h = UnpackHalf2(m.coatFuzz.x);
    SetGltfClearcoat(p, h.x, h.y, OctDecode(m.basis.z));
    if (simple)
        SimplifyMaterial(p);
    // The only override that sets a value SimplifyMaterial puts back to its default.
    if ((g_Frame.materialOverrides & MATERIAL_OVERRIDE_NO_SPECULAR) != 0)
        p.specularColour = float3(0.0, 0.0, 0.0);
    return p;
}

// Beer-Lambert extinction so that light reaching transmissionDepth has transmissionColor.
float3 MediumExtinction(OpenPBRBaseParams p)
{
    if (p.transmissionWeight <= 0.0 || p.transmissionDepth <= 0.0)
        return float3(0.0, 0.0, 0.0);
    return -log(max(p.transmissionColour, 1.0e-4)) / p.transmissionDepth;
}

float3 ExteriorExtinction(uint materialIndex)
{
    MaterialData material = LoadGpuMaterial(materialIndex);
    if (!(material.exteriorAttenuationDistance < FLT_MAX))
        return float3(0.0, 0.0, 0.0);
    return -log(max(material.exteriorAttenuationColour, 1.0e-4)) / material.exteriorAttenuationDistance;
}

// Base colour and alpha at a candidate hit, for the any-hit shaders and the inline shadow query.
float4 LoadBaseColourAlpha(MaterialData material, float2 uv)
{
    float4 albedo = material.baseColour;
    if (material.albedoTexture != INVALIDDESCRIPTORHANDLE)
        albedo *= SampleTexture(material.albedoTexture, uv);
    return albedo;
}

// Blended surfaces of less alpha than this are not there at all, so the any-hit shaders cut
// them like a mask and the path never shades them.
static const float BLEND_MIN_OPACITY = 16.0 / 255.0;

// The alpha below which a candidate hit is cut, 0 for an opaque material, which never is.
float AlphaCutoff(MaterialData material)
{
    if (material.alphaMode == ALPHA_MODE_MASK)
        return material.alphaCutoff;
    return material.alphaMode == ALPHA_MODE_BLEND ? BLEND_MIN_OPACITY : 0.0;
}

// A uniform number in [0, 1) for one ray meeting one candidate triangle t along it, hashed from the ray, the
// candidate and the frame, so traversal needs no random state. The same ray traced twice (the shadow change
// test's ray in last frame's TLAS) makes the same choices.
float CandidateRand(float3 origin, float3 dir, float t, uint primitiveIndex)
{
    uint3 h = Pcg3d(asuint(origin) ^ uint3(asuint(t), primitiveIndex, g_Frame.frameIndex));
    h = Pcg3d(h ^ asuint(dir));
    return float(h.x >> 8) * (1.0 / 16777216.0);
}

// glTF alpha blending, stochastically in traversal (as nvpro's vk_gltf_renderer): a blended candidate is there,
// and is committed or blocks a shadow ray, with probability its alpha, and is otherwise ignored as if a cut-out.
// What is behind it is then found by the same traversal, so passing costs no bounce and no shading, and in
// expectation the surface is opacity * itself + (1 - opacity) * straight through. Masks are cut at alphaCutoff.
// u: CandidateRand, read only for blended materials.
bool CandidateThere(MaterialData material, float alpha, float u)
{
    if (alpha < AlphaCutoff(material))
        return false;
    return material.alphaMode != ALPHA_MODE_BLEND || u < alpha;
}

// How much of a blended surface is there at the hit, its alpha filtered over a ray cone coneWidth wide as
// LoadMaterial's textures are; 1 for any other. Only the DLSS-RR blend guides need it: the path's own choice is
// the any-hit's (CandidateThere).
float LoadOpacity(HitInfo hit, float coneWidth, bool anisotropic)
{
    MaterialData material = LoadGpuMaterial(hit.materialId);
    if (material.alphaMode != ALPHA_MODE_BLEND)
        return 1.0;
    float alpha = material.baseColour.a;
    if (material.albedoTexture != INVALIDDESCRIPTORHANDLE)
        alpha *= SampleTextureGrad(material.albedoTexture, hit.uv, hit.uvGradients.xy * coneWidth, hit.uvGradients.zw * coneWidth,
                                   anisotropic).a;
    return saturate(alpha);
}

// What a pass-through surface lets a shadow ray through.
float3 PassThroughTransmittance(MaterialData material, float2 uv, float3 baseColour, float faceCosine)
{
    float transmission = material.transmission;
    if (material.transmissionTexture != INVALIDDESCRIPTORHANDLE)
        transmission *= SampleTexture(material.transmissionTexture, uv).r;
    float metallic = material.metallic;
    if (material.roughMetalTexture != INVALIDDESCRIPTORHANDLE)
        metallic *= SampleTexture(material.roughMetalTexture, uv).b;

    OpenPBRBaseParams p = OpenPBRDefaults();
    p.baseColour = baseColour;
    p.baseMetalness = saturate(metallic);
    p.specularRoughness = 0.0;
    SetTransmission(p, material, transmission, true);
    // The specular weight changes how much the Fresnel reflects back; its colour does not tint transmission.
    float specularWeight = material.specularWeight;
    if (material.specularTexture != INVALIDDESCRIPTORHANDLE)
        specularWeight *= SampleTexture(material.specularTexture, uv).a;
    SetGltfSpecular(p, specularWeight, material.specularColour);
    // The fuzz on top keeps some of it back too.
    if (any(material.sheenColour > 0.0))
    {
        float3 sheen = material.sheenColour;
        if (material.sheenColourTexture != INVALIDDESCRIPTORHANDLE)
            sheen *= SampleTexture(material.sheenColourTexture, uv).rgb;
        float sheenRoughness = material.sheenRoughness;
        if (material.sheenRoughnessTexture != INVALIDDESCRIPTORHANDLE)
            sheenRoughness *= SampleTexture(material.sheenRoughnessTexture, uv).a;
        SetGltfSheen(p, sheen, sheenRoughness);
    }
    // And so does the coat, by its albedo at the wall's angle, which its roughness changes.
    float coatWeight = material.coatWeight;
    float coatRoughness = material.coatRoughness;
    if (coatWeight > 0.0)
    {
        if (material.coatWeightTexture != INVALIDDESCRIPTORHANDLE)
            coatWeight *= SampleTexture(material.coatWeightTexture, uv).r;
        if (material.coatRoughnessTexture != INVALIDDESCRIPTORHANDLE)
            coatRoughness *= SampleTexture(material.coatRoughnessTexture, uv).g;
    }
    SetGltfClearcoat(p, coatWeight, coatRoughness, p.geometryNormal);
    ApplyMaterialOverrides(p);
    return ThinDeltaTransmittance(p, faceCosine);
}

// What a candidate triangle t along the shadow ray (origin, dir) lets through: pass-through surfaces some,
// anything else nothing. False for a candidate that is not there (CandidateThere), which the ray ignores.
bool ShadowCandidateTransmittance(PrimitiveDesc prim, uint primitiveIndex, float2 barycentrics, float3x3 linearToWorld,
                                  float3 origin, float3 dir, float t, out float3 transmitted)
{
    transmitted = float3(0.0, 0.0, 0.0);
    MaterialData material = LoadGpuMaterial(prim.materialIndex);
    uint3 tri = LoadTriangle(prim, primitiveIndex);
    float2 uv = InterpolateTexCoord(tri, Barycentrics(barycentrics));
    float4 albedo = LoadBaseColourAlpha(material, uv);

    float u = material.alphaMode == ALPHA_MODE_BLEND ? CandidateRand(origin, dir, t, primitiveIndex) : 0.0;
    if (!CandidateThere(material, albedo.a, u))
        return false;

    if (IsPassThrough(material))
        transmitted = PassThroughTransmittance(material, uv, albedo.rgb, FaceCosine(tri, linearToWorld, dir));
    return true;
}
