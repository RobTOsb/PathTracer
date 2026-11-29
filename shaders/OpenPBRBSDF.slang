// OpenPBR BSDF for path tracing (base substrate, coat and fuzz): evaluation, sampling and PDF.
//
// API
//   void           SetShadingBasis(p, T, B, N, Ns, Ng, wo)  fills the shading basis in the params
//   OpenPBRContext OpenPBRSetup(p, wo)                  per shading point setup, call once per hit
//   float3         OpenPBREval(p, ctx, wi)              returns f(wi, wo) * |dot(wi, geometryNormal)|
//   float          OpenPBRPdf(p, ctx, wi)               returns the solid angle PDF of sampling wi given wo
//   float3         OpenPBREvalPdf(p, ctx, wi, out pdf)  both of the above at once, sharing the common terms
//   BSDFSample     OpenPBRSample(p, ctx, u)             samples wi given wo, u holds three uniform numbers in [0, 1)
//
// Conventions
//   All directions passed in and returned are in world space.
//   wi points towards the light (the sampled direction), wo towards the viewer.
//   Both point away from the surface.
//   The shading basis comes in through the parameters. geometryTangent, geometryBitangent
//   and geometryNormal must be orthonormal, with normal mapping already applied and the
//   tangent already pointing along the anisotropy direction. Internally everything is
//   evaluated in the local frame where the normal is +Z and the tangent is +X.
//   The coat has a normal of its own, geometryCoatNormal, which SetShadingBasis faces like the base's.
//   Its lobe's cosine is the one from the coat normal.
//   The side of geometryNormal that wo lies on decides inside versus outside:
//     outside: the full surface applies.
//     inside:  the viewer is inside a transmissive object, only the dielectric interface applies.
//   If a normal map can tilt geometryNormal away from the viewer, bend it back when building
//   the basis, otherwise an outside hit can be treated as inside.
//   Thin-walled surfaces have no inside: face the basis towards the viewer, as for opaque ones.
//
// Sampling
//   One-sample mixture over lobes, selected with probabilities from approximate albedos.
//   The returned weight is Eval / Pdf using the full mixture PDF, so it is unbiased and can be
//   combined with light sampling through MIS using OpenPBRPdf (or OpenPBREvalPdf).
//   Specular and coat reflection use bounded VNDF sampling (Eto and Tokuyoshi 2023).
//   Specular transmission uses spherical cap VNDF sampling (Dupuy and Benyoub 2023), because
//   the bounded cap is only valid for reflections.
//   Diffuse and subsurface use cosine-weighted hemisphere sampling. On a thin wall the diffuse lobe's
//   sample goes to the lower hemisphere with the transmitted share of its albedo (DiffuseTransmittedShare).
//   Volumetric subsurface (solid geometry with a subsurfaceRadius) is not a BRDF: its light leaves from
//   other points of the surface than it entered, which only the integrator can find. Eval and Pdf leave it
//   out, and its sample (LOBE_SUBSURFACE) is the diffuse transmission into the medium, weighted by the
//   interface's (1 - E(wo)) and scaled by 1 / its probability, for the integrator to carry on through
//   the medium. Its pdf is that of the direction, only for ray cones.
//   Thin-walled transmission is a delta lobe straight through (LOBE_DELTA_TRANSMISSION) at any roughness,
//   which only the reflection keeps: a pane's two rough faces would blur what is behind it, left out so
//   that shadow rays can pass it straight (ShadowAnyHit) without counting its light twice. Eval and Pdf
//   leave it out; the sample's pdf is the discrete probability of picking it, and its weight
//   ThinDeltaTransmittance / pdf.
//   The u.x shares are, in order: specular reflection, specular transmission, diffuse, coat, fuzz. The
//   splits in PathTracer that aim u.x at the specular lobes rely on the first two coming first.
//   Fuzz samples its LTC exactly (SampleFuzz), see the Fuzz section.
//
// Coat
//   An isotropic dielectric GGX interface over an absorbing medium, layered on the base with weight
//   coatWeight by albedo scaling: the base under it is scaled by (1 - E_c(wo)) and tinted by coatColour
//   along the refracted path through the coat, coatColour^((1 / mu_i' + 1 / mu_o') / 2). Following the
//   spec it also changes the base: its specular roughness is roughened (CoatedSpecularRoughness), its
//   Fresnel sees the coat's IOR instead of the ambient one (SpecularIorRatio), and what it reflects is
//   darkened by the light the coat reflects back down (CoatDarkening).
//
// Simplifications
//   No thin film, ambient IOR is 1.
//   The coat is isotropic (no coat_roughness_anisotropy). Seen from inside a transmissive object it is
//   not there, and on a thin wall it is on the viewer's side, whichever that is.
//   The coat changes the base's Fresnel but not its refraction direction, which stays that of the base's
//   own IOR (as through a flat coat). Darkening applies to the base's reflection only; light the base
//   transmits is neither darkened nor brightened by the inter-reflections.
//   Under the coat, volumetric subsurface takes the coat's absorption as if it left the way it came in.
//   Fuzz sits on top of the coated base and, like the spec, scales everything under it by
//   1 - fuzzWeight * E_F(wo) only, not by the albedo towards wi as well. The coat likewise scales by
//   1 - E_c(wo) only.
//   Thin-walled specular transmission is the single-interface lobe above (as in glTF), not a slab with
//   two interfaces.
//   Subsurface without a radius is approximated by a Lambertian lobe under the dielectric interface. On a thin wall it
//   splits into Lambertian reflection, (1 - g) / 2 of it, and Lambertian transmission, (1 + g) / 2, with
//   g = subsurfaceScatterAnisotropy (spec, thin-walled mode); base_diffuse_roughness does not shape
//   the transmission. Both carry the same (1 - E(wo)) albedo scaling, for the interface on the way in.
//   transmissionColour with zero depth is applied once, on entry. With depth > 0 the renderer
//   should convert it to medium extinction instead.
//
// Multiple scattering
//   The GGX lobes (base reflection and transmission, metal, coat) get Turquin's energy compensation
//   (Turquin 2019, "Practical multiple scattering compensation for microfacet models"): each is scaled by
//   1 + F0 (1 - E_ss(wo)) / E_ss(wo), with E_ss the directional albedo of white single-scattering GGX
//   (GGXWhiteAlbedo) and F0 the lobe's Fresnel at normal incidence standing in for its average. The
//   albedos the layers under a lobe are scaled by (E and E_c) take the same factor, so what the
//   compensation adds to a reflection comes out of what reaches the base. Dielectric transmission takes
//   1 + (1 + F0) k, k = (1 - E_ss) / E_ss, which with the reflection's 1 + F0 k makes a white interface
//   lossless when its directional Fresnel is F0 (Turquin's dielectric tables, without their eta
//   dependence); above F0, as with total internal reflection, it still loses some. Off with
//   microfacetMultiScatter, which leaves every lobe single scattering.

static const float PI = 3.14159265358979;

static const uint LOBE_NONE = 0;
static const uint LOBE_DIFFUSE = 1;
static const uint LOBE_SPECULAR_REFLECTION = 2;
static const uint LOBE_SPECULAR_TRANSMISSION = 4;
static const uint LOBE_DELTA_TRANSMISSION = 8;
static const uint LOBE_DIFFUSE_TRANSMISSION = 16;
static const uint LOBE_SUBSURFACE = 32;
static const uint LOBE_FUZZ = 64;
static const uint LOBE_COAT = 128;

struct OpenPBRBaseParams
{
    float baseWeight;
    float3 baseColour;
    float baseMetalness;
    float baseDiffuseRoughness;

    float specularWeight;
    float3 specularColour;
    float specularRoughness;
    float specularRoughnessAnisotropy;
    float specularIor;

    float transmissionWeight;
    float3 transmissionColour;
    float transmissionDepth;

    float subsurfaceWeight;
    float3 subsurfaceColour;
    // Solid: the medium's Henyey-Greenstein g. Thin-walled: -1 all reflected, 1 all transmitted.
    float subsurfaceScatterAnisotropy;
    // Solid only: mean free path per channel (subsurface_radius * subsurface_radius_scale), which makes
    // the subsurface a scattering medium (LOBE_SUBSURFACE). Zero keeps the Lambertian approximation.
    float3 subsurfaceRadius;

    float coatWeight;
    float3 coatColour;
    float coatRoughness;
    float coatIor;
    float coatDarkening;

    float fuzzWeight;
    float3 fuzzColour;
    float fuzzRoughness;

    // Turquin's multiple-scattering compensation for the GGX lobes, see Multiple scattering.
    bool microfacetMultiScatter;

    bool geometryThinWalled;
    float3 geometryTangent;
    float3 geometryBitangent;
    float3 geometryNormal;
    float3 geometryCoatNormal;
};

struct BSDFSample
{
    float3 wi;
    float3 weight;
    float pdf;
    uint lobe;
};

struct OpenPBRContext
{
    bool inside;
    bool deltaTransmission; // thin-walled, see LOBE_DELTA_TRANSMISSION
    float3 wo;
    float2 alpha;
    float eta;        // IOR ratio across the interface, for the refraction direction
    float fresnelEta; // the base's IOR ratio for its Fresnel, which the coat changes (SpecularIorRatio)
    float E;
    float probSpecR;
    float probSpecT;
    float probDiffuse;
    float probCoat;
    float probFuzz;

    float fuzzE;    // white fuzz's directional albedo E_F(wo), 0 without fuzz or inside
    float fuzzAInv; // the fuzz LTC's inverse matrix at wo, see FuzzD
    float fuzzBInv;

    float lambdaO;     // GGXLambda(wo, alpha)
    float boundedB;     // lower bound of the bounded cap, b in Eto and Tokuyoshi 2023, Listing 1
    float reflPdfScale; // bounded VNDF reflection PDF divided by D(h), Listing 2
    float vndfPdfScale; // spherical cap VNDF PDF divided by D(m) * dot(wo, m), equation 7
    float msK;          // (1 - E_ss(wo)) / E_ss(wo) of the base's GGX, 0 without compensation

    // The coat, all of it unused without one or inside.
    float3 coatN;          // geometryCoatNormal in the local frame
    float coatCos;         // dot(wo, coatN)
    float coatAlpha;
    float coatE;           // the coat's directional albedo E_c(wo), 0 without a coat or inside
    float coatLambdaO;     // the coat's lambdaO, boundedB and reflPdfScale, in a frame around coatN
    float coatBoundedB;
    float coatReflPdfScale;
    float coatMsScale;     // the coat's multiple-scattering compensation at wo, 1 without it
    float coatExponentO;   // CoatAbsorptionExponent at wo
    float3 coatDarkening;  // CoatDarkening at wo, 1 without a coat
};

// Utilities

// Rec.709 luminance, only used as a heuristic for lobe selection.
float Luminance(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 ToLocal(OpenPBRBaseParams p, float3 v)
{
    return float3(dot(v, p.geometryTangent), dot(v, p.geometryBitangent), dot(v, p.geometryNormal));
}

float3 ToWorld(OpenPBRBaseParams p, float3 v)
{
    return v.x * p.geometryTangent + v.y * p.geometryBitangent + v.z * p.geometryNormal;
}

// Orthonormal tangent and bitangent around a unit normal, Duff et al. 2017.
void OrthonormalBasis(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

// A direction at cos(theta) z from the normal, for isotropic lobes that only see that angle.
float3 IsotropicDirection(float z)
{
    return float3(sqrt(saturate(1.0 - z * z)), 0.0, z);
}

float3 TransmissionTint(OpenPBRBaseParams p)
{
    return p.transmissionDepth > 0.0 ? float3(1.0, 1.0, 1.0) : p.transmissionColour;
}

// The coat's IOR, at least the ambient one.
float CoatIor(OpenPBRBaseParams p)
{
    return max(p.coatIor, 1.0);
}

// Spec equation for the coat's roughening of the base's specular lobe: r'^4 = min(1, r^4 + 2 r_c^4) under
// the coat, mixed in by its weight.
float CoatedSpecularRoughness(OpenPBRBaseParams p)
{
    if (p.coatWeight <= 0.0)
        return p.specularRoughness;
    float r2 = p.specularRoughness * p.specularRoughness;
    float c2 = p.coatRoughness * p.coatRoughness;
    float roughened = sqrt(sqrt(min(1.0, r2 * r2 + 2.0 * c2 * c2)));
    return lerp(p.specularRoughness, roughened, p.coatWeight);
}

// A thin wall that transmits, which it does as a delta lobe.
bool HasDeltaTransmission(OpenPBRBaseParams p)
{
    return p.geometryThinWalled && p.transmissionWeight > 0.0;
}

// A thin wall whose subsurface transmits diffusely to the other side.
bool HasDiffuseTransmission(OpenPBRBaseParams p)
{
    return p.geometryThinWalled && p.subsurfaceWeight > 0.0 && p.subsurfaceScatterAnisotropy > -1.0;
}

// Solid subsurface with a medium under the surface, which the integrator scatters light through.
bool HasVolumetricSubsurface(OpenPBRBaseParams p)
{
    return !p.geometryThinWalled && p.subsurfaceWeight > 0.0 && any(p.subsurfaceRadius > 0.0);
}

// The share of the diffuse lobe's albedo that is volumetric subsurface, which is also the probability
// of sampling LOBE_SUBSURFACE within it.
float SubsurfaceShare(OpenPBRBaseParams p)
{
    if (!HasVolumetricSubsurface(p))
        return 0.0;
    float S = p.subsurfaceWeight;
    float subsurface = S * Luminance(p.subsurfaceColour);
    float total = subsurface + (1.0 - S) * p.baseWeight * Luminance(p.baseColour);
    return total > 0.0 ? subsurface / total : 0.0;
}

// Thin-walled subsurface: what of S's albedo goes to each side, spec equations for f^R and f^T.
float SubsurfaceReflectedFraction(OpenPBRBaseParams p)
{
    return p.geometryThinWalled ? 0.5 * (1.0 - p.subsurfaceScatterAnisotropy) : 1.0;
}

// The share of the diffuse lobe's albedo (base diffuse and subsurface) that goes to the lower
// hemisphere, which is also the probability of sampling it there.
float DiffuseTransmittedShare(OpenPBRBaseParams p)
{
    if (!HasDiffuseTransmission(p))
        return 0.0;
    float S = p.subsurfaceWeight;
    float subsurface = S * Luminance(p.subsurfaceColour);
    float transmitted = 0.5 * (1.0 + p.subsurfaceScatterAnisotropy) * subsurface;
    float reflected = (1.0 - S) * p.baseWeight * Luminance(p.baseColour) + (subsurface - transmitted);
    float total = transmitted + reflected;
    return total > 0.0 ? transmitted / total : 0.0;
}

// GGX microfacet model

float2 GGXAlpha(float roughness, float anisotropy)
{
    float r2 = roughness * roughness;
    float oneMinusA = 1.0 - anisotropy;
    float at = r2 * sqrt(2.0 / (1.0 + oneMinusA * oneMinusA));
    float ab = oneMinusA * at;
    return max(float2(at, ab), 1.0e-4);
}

float GGXD(float3 m, float2 alpha)
{
    if (m.z <= 0.0)
        return 0.0;
    // 1 / (pi ax ay (x^2 / ax^2 + y^2 / ay^2 + z^2)^2), multiplied through by (ax ay)^4 so it
    // needs one division instead of three. alpha >= 1e-4 keeps every term in float range.
    float a = alpha.x * alpha.y;
    float q = m.x * m.x * alpha.y * alpha.y + m.y * m.y * alpha.x * alpha.x + m.z * m.z * a * a;
    return a * a * a / (PI * q * q);
}

float GGXLambda(float3 w, float2 alpha)
{
    float z2 = max(w.z * w.z, 1.0e-8);
    float a2 = (alpha.x * alpha.x * w.x * w.x + alpha.y * alpha.y * w.y * w.y) / z2;
    return 0.5 * (-1.0 + sqrt(1.0 + a2));
}

// lambdaO is GGXLambda(wo, alpha), constant per hit, so it comes from the context.
float GGXG2(float3 wi, float lambdaO, float2 alpha)
{
    return 1.0 / (1.0 + GGXLambda(wi, alpha) + lambdaO);
}

// Directional albedo E_ss of white (F = 1) single-scattering GGX with the height-correlated G2 above:
// a minimax polynomial, within 1.1% (relative) of the numerically integrated albedo for every roughness and
// for cos(theta_o) down to 0.001. It is fitted in x = sqrt(1 - G1(wo)) = sqrt(lambdaO / (1 + lambdaO)) rather
// than cos(theta_o): the albedo is smooth in x, while in the angle it drops steeply where alpha nears
// cos(theta_o), and as roughness goes to 0 at a grazing view it tends to a function of G1(wo) alone, not to 1.
// lambdaO is GGXLambda(wo, alpha), roughness the perceptual one (alpha = roughness^2, the RMS alpha when
// anisotropic).
float GGXWhiteAlbedo(float lambdaO, float roughness)
{
    float x = sqrt(lambdaO / (1.0 + lambdaO));
    float r = saturate(roughness);
    float c0 = 1.01002 + r * (-0.201449 + r * (1.72431 + r * (-4.5335 + r * (2.01969 + r * (0.339653 + r * -0.053356)))));
    float c1 = -0.213163 + r * (-0.411253 + r * (1.97101 + r * (-0.70897 + r * (-0.426531 + r * -0.053783))));
    float c2 = -1.84098 + r * (-2.24042 + r * (1.42281 + r * (4.39692 + r * -3.06038)));
    float c3 = 7.61866 + r * (5.97573 + r * (-10.6393 + r * 3.42739));
    float c4 = -10.1012 + r * (-3.48368 + r * 3.71391);
    float c5 = 5.43271 + r * 0.832348;
    float c6 = -0.935827;
    float E = c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * c6)))));
    // The fit's minimum is 0.305; the floor only guards the division in GGXMultiScatterK.
    return clamp(E, 0.25, 1.0);
}

// (1 - E_ss) / E_ss, so that a lobe with Fresnel F0 at normal incidence is compensated by 1 + F0 k.
float GGXMultiScatterK(float lambdaO, float roughness)
{
    return 1.0 / GGXWhiteAlbedo(lambdaO, roughness) - 1.0;
}

// Fresnel

// eta = transmitted side IOR / incident side IOR, cosI > 0
float FresnelDielectric(float cosI, float eta)
{
    float sin2T = (1.0 - cosI * cosI) / (eta * eta);
    if (sin2T >= 1.0)
        return 1.0;
    float cosT = sqrt(1.0 - sin2T);
    // Both ratios share one reciprocal of the product of their denominators.
    float sDenom = cosI + eta * cosT;
    float pDenom = eta * cosI + cosT;
    float invDenoms = 1.0 / (sDenom * pDenom);
    float rs = (cosI - eta * cosT) * pDenom * invDenoms;
    float rp = (eta * cosI - cosT) * sDenom * invDenoms;
    return 0.5 * (rs * rs + rp * rp);
}

// Fresnel reflectance at normal incidence.
float FresnelF0(float eta)
{
    float F0 = (1.0 - eta) / (1.0 + eta);
    return F0 * F0;
}

// Hemispherical albedo of a smooth dielectric, 2 integral of F(mu, eta) mu dmu, for eta >= 1: the spec's
// fit, within 0.2% for eta in [1, 3].
float FresnelHemisphericalAlbedo(float eta)
{
    return log((10893.0 * eta - 1438.2) / (-774.4 * eta * eta + 10212.0 * eta + 1.0));
}

// Spec equation [modulated_ior]: specularWeight scales F0 by altering the IOR ratio.
float ModulatedIORRatio(float etaS, float specularWeight)
{
    if (specularWeight == 1.0)
        return etaS;
    float Fs = FresnelF0(etaS);
    if (Fs < 1.0e-8)
        return 1.0;
    float xi = clamp(specularWeight, 0.0, 1.0 / Fs);
    float e = sign(etaS - 1.0) * sqrt(xi * Fs);
    e = clamp(e, -0.9999, 0.9999);
    return (1.0 + e) / (1.0 - e);
}

// The base's IOR ratio for its Fresnel, spec equation [specular_ior_ratio]: under the coat the base meets
// the coat instead of the ambient medium. The ratio is inverted where the coat's IOR is the higher, so it
// has no total internal reflection, then modulated by specularWeight.
float SpecularIorRatio(OpenPBRBaseParams p)
{
    float eta = p.specularIor;
    if (p.coatWeight > 0.0)
    {
        float coatIor = CoatIor(p);
        eta = lerp(eta, coatIor > eta ? coatIor / eta : eta / coatIor, p.coatWeight);
    }
    return ModulatedIORRatio(eta, p.specularWeight);
}

// F82-tint metallic Fresnel (Kutz et al. 2021).
float3 FresnelF82Tint(float mu, float3 F0, float3 tint)
{
    const float muBar = 1.0 / 7.0;
    const float invDenom = 1.0 / (muBar * pow(1.0 - muBar, 6.0));
    // Integer powers by multiplication; pow would be a log and an exp per call.
    float m1 = 1.0 - mu;
    float m2 = m1 * m1;
    float m5 = m2 * m2 * m1;
    float3 FSchlick = F0 + (1.0 - F0) * m5;
    float3 FSchlickBar = F0 + (1.0 - F0) * pow(1.0 - muBar, 5.0);
    float3 correction = (mu * m5 * m1 * invDenom) * (1.0 - tint) * FSchlickBar;
    return saturate(FSchlick - correction);
}

// Directional albedo of the dielectric specular lobe, analytic fit from Karis (2014).
float DielectricAlbedo(float NdotV, float roughness, float F0)
{
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    return saturate(F0 * ab.x + saturate(50.0 * F0) * ab.y);
}

static const float FON_C1 = 0.5 - 2.0 / (3.0 * PI);
static const float FON_C2 = 2.0 / 3.0 - 28.0 / (15.0 * PI);

float EFONApprox(float mu, float r)
{
    float mc = 1.0 - mu;
    const float g1 = 0.0571085289;
    const float g2 = 0.491881867;
    const float g3 = -0.332181442;
    const float g4 = 0.0714429953;
    float GoverPi = mc * (g1 + mc * (g2 + mc * (g3 + mc * g4)));
    return (1.0 + r * GoverPi) / (1.0 + FON_C1 * r);
}

float3 EvalEON(float3 rho, float r, float3 wi, float3 wo)
{
    float muI = wi.z;
    float muO = wo.z;
    float s = dot(wi, wo) - muI * muO;
    float sOverT = s > 0.0 ? s / max(muI, muO) : s;
    float AF = 1.0 / (1.0 + FON_C1 * r);
    float3 fSS = (rho / PI) * AF * (1.0 + r * sOverT);

    float EFo = EFONApprox(muO, r);
    float EFi = EFONApprox(muI, r);
    float avgEF = AF * (1.0 + FON_C2 * r);
    float3 rhoMS = (rho * rho) * avgEF / (1.0 - rho * (1.0 - avgEF));
    const float eps = 1.0e-7;
    float3 fMS = (rhoMS / PI) * max(eps, 1.0 - EFo) * max(eps, 1.0 - EFi) / max(eps, 1.0 - avgEF);
    return fSS + fMS;
}

// Coat: a white GGX dielectric of IOR coatIor on its own normal, over the base.

// The coat's multiple-scattering compensation 1 + F0 k (see Multiple scattering) for a view whose
// GGXLambda with the coat's alpha is lambda.
float CoatMultiScatterScale(OpenPBRBaseParams p, float lambda)
{
    if (!p.microfacetMultiScatter)
        return 1.0;
    return 1.0 + FresnelF0(CoatIor(p)) * GGXMultiScatterK(lambda, p.coatRoughness);
}

// The coat's directional albedo E_c at cos(theta) mu from its normal, msScale its CoatMultiScatterScale there.
float CoatAlbedo(OpenPBRBaseParams p, float mu, float msScale)
{
    return saturate(DielectricAlbedo(mu, p.coatRoughness, FresnelF0(CoatIor(p))) * msScale);
}

float CoatAlbedo(OpenPBRBaseParams p, float mu)
{
    float a = GGXAlpha(p.coatRoughness, 0.0).x;
    return CoatAlbedo(p, mu, CoatMultiScatterScale(p, GGXLambda(IsotropicDirection(mu), a.xx)));
}

// Half the coat colour's exponent for one crossing at cos(theta) mu from the coat normal: the path length
// through the coat after refraction into it, relative to normal incidence, so two crossings at normal
// incidence tint by coatColour.
float CoatAbsorptionExponent(OpenPBRBaseParams p, float mu)
{
    float eta = CoatIor(p);
    float muT = sqrt(saturate(1.0 - (1.0 - mu * mu) / (eta * eta)));
    return 0.5 / max(muT, 1.0e-4);
}

// What the coat leaves to the base: 1 - E_c(wo) of the light, tinted by the coat colour along its path
// through the coat, mixed in by the coat weight. coatE is E_c(wo) and exponentO wo's
// CoatAbsorptionExponent. muI is wi's cosine from the coat normal when the light crosses the coat again
// towards wi, 0 when it leaves through the other side.
float3 CoatTransmittance(OpenPBRBaseParams p, float coatE, float exponentO, float muI)
{
    float3 transmitted = (1.0 - coatE).xxx;
    if (any(p.coatColour < 1.0))
        transmitted *= pow(max(p.coatColour, 1.0e-6), exponentO + (muI > 0.0 ? CoatAbsorptionExponent(p, muI) : 0.0));
    return lerp(float3(1.0, 1.0, 1.0), transmitted, p.coatWeight);
}

// The base's albedo at normal incidence, its slabs' blended by their weights, for the coat's darkening.
// fresnelEta is SpecularIorRatio(p).
float3 BaseNormalAlbedo(OpenPBRBaseParams p, float fresnelEta)
{
    float F0 = FresnelF0(fresnelEta);
    float3 diffuse = lerp(p.baseWeight * p.baseColour, p.subsurfaceColour, p.subsurfaceWeight);
    float3 dielectric = F0 * p.specularColour + (1.0 - F0) * (1.0 - p.transmissionWeight) * diffuse;
    float3 metal = p.specularWeight * p.baseWeight * p.baseColour;
    return lerp(dielectric, metal, p.baseMetalness);
}

// Spec coat darkening at cos(theta) mu from the coat normal: of the light the base reflects, the coat
// reflects K back down, so the base's albedo E_b becomes E_b (1 - K) / (1 - E_b K). K is the coat's internal
// reflectance, the diffuse one for a rough base and the mirror one for a smooth base, mixed by an estimate
// of the base's roughness. Mixed in by coatWeight * coatDarkening. fresnelEta and roughness are the
// base's SpecularIorRatio and CoatedSpecularRoughness, which the callers have at hand.
float3 CoatDarkening(OpenPBRBaseParams p, float mu, float fresnelEta, float roughness)
{
    float eta = CoatIor(p);
    float Kr = 1.0 - (1.0 - FresnelHemisphericalAlbedo(eta)) / (eta * eta);
    float Ks = FresnelDielectric(saturate(mu), eta);
    float rDielectric = lerp(1.0, roughness, saturate(p.specularWeight * FresnelF0(p.specularIor)));
    float K = lerp(Ks, Kr, lerp(rDielectric, roughness, p.baseMetalness));
    float3 Eb = BaseNormalAlbedo(p, fresnelEta);
    float3 darkening = (1.0 - K) / (1.0 - Eb * K);
    return lerp(float3(1.0, 1.0, 1.0), darkening, p.coatWeight * p.coatDarkening);
}

// What the coat leaves to the base lobes towards wi: reflected ones cross it again at cos(theta) muI from
// its normal and are darkened, transmitted ones leave through the other side.
float3 CoatBaseScale(OpenPBRBaseParams p, OpenPBRContext c, bool reflected, float muI)
{
    if (p.coatWeight <= 0.0 || c.inside)
        return float3(1.0, 1.0, 1.0);
    if (!reflected)
        return CoatTransmittance(p, c.coatE, c.coatExponentO, 0.0);
    return CoatTransmittance(p, c.coatE, c.coatExponentO, max(muI, 1.0e-4)) * c.coatDarkening;
}

// The coat's reflection, white: f cos with the coat normal's cosine, and the pdf of sampling wi with
// the coat's bounded VNDF.
float EvalPdfCoat(OpenPBRBaseParams p, OpenPBRContext c, float3 wi, out float pdf)
{
    pdf = 0.0;
    float cosI = dot(wi, c.coatN);
    if (cosI <= 0.0)
        return 0.0;
    float3 h = normalize(wi + c.wo);
    float2 alpha = c.coatAlpha.xx;
    float ndf = GGXD(IsotropicDirection(dot(h, c.coatN)), alpha);
    pdf = ndf * c.coatReflPdfScale;
    float F = FresnelDielectric(saturate(dot(c.wo, h)), CoatIor(p));
    return c.coatMsScale * F * ndf * GGXG2(IsotropicDirection(cosI), c.coatLambdaO, alpha) / (4.0 * c.coatCos);
}

// Fuzz: Zeltner, Burley and Chiang 2022, "Practical Multiple-Scattering Sheen Using Linearly Transformed
// Cosines", with the fits MaterialX uses (mx_microfacet_sheen.glsl, from tizian/ltc-sheen). Its f * cos
// is fuzzColour * E_F(wo) * D(wi), where D is a clamped cosine under the linear transform
// M = [1/aInv 0 -bInv/aInv; 0 1/aInv 0; 0 0 1] in the frame whose +X is wo's azimuth. M keeps z, so
// D stays in the upper hemisphere, and D is both the lobe's shape and the pdf of sampling it.

// The fits' range.
float FuzzRoughness(OpenPBRBaseParams p)
{
    return clamp(p.fuzzRoughness, 0.01, 1.0);
}

// Gaussian fit to the directional albedo of white fuzz, mu = cos(theta_o), r = roughness.
float FuzzAlbedo(float mu, float r)
{
    float s = r * (0.0206607 + 1.58491 * r) / (0.0379424 + r * (1.32227 + r));
    float m = r * (-0.193854 + r * (-1.14885 + r * (1.7932 - 0.95943 * r * r))) / (0.046391 + r);
    float o = r * (0.000654023 + (-0.0207818 + 0.119681 * r) * r) / (1.26264 + r * (-1.92021 + r));
    float t = (mu - m) / s;
    return saturate(exp(-0.5 * t * t) / (s * sqrt(2.0 * PI)) + o);
}

// Rational fits to the inverse LTC matrix's coefficients.
float FuzzAInv(float mu, float r)
{
    return (2.58126 * mu + 0.813703 * r) * r / (1.0 + 0.310327 * mu * mu + 2.60994 * mu * r);
}

float FuzzBInv(float mu, float r)
{
    return sqrt(1.0 - mu) * (r - 1.0) * r * r * r / (0.0000254053 + 1.71228 * mu - 1.71506 * mu * r + 1.34174 * r * r);
}

// What the fuzz lets through to the layers under it, for light leaving at cos(theta) mu.
float FuzzThroughput(OpenPBRBaseParams p, float mu)
{
    return p.fuzzWeight > 0.0 ? 1.0 - p.fuzzWeight * FuzzAlbedo(saturate(mu), FuzzRoughness(p)) : 1.0;
}

// Unit +X of the LTC frame: wo's azimuth, any when wo is the normal.
float2 FuzzAzimuth(float3 wo)
{
    float lengthSq = dot(wo.xy, wo.xy);
    return lengthSq > 1.0e-14 ? wo.xy * rsqrt(lengthSq) : float2(1.0, 0.0);
}

// D(wi) = Do(M^-1 wi / |M^-1 wi|) |M^-1| / |M^-1 wi|^3 with Do the clamped cosine and |M^-1| = aInv^2.
float FuzzD(float3 wo, float3 wi, float aInv, float bInv)
{
    float2 X = FuzzAzimuth(wo);
    float3 w = float3(dot(wi.xy, X), wi.y * X.x - wi.x * X.y, wi.z);
    float3 o = float3(aInv * w.x + bInv * w.z, aInv * w.y, w.z);
    float k = aInv / dot(o, o);
    return max(o.z, 0.0) / PI * k * k;
}

float3 SampleFuzz(float3 wo, float aInv, float bInv, float3 o)
{
    float3 w = normalize(float3((o.x - bInv * o.z) / aInv, o.y / aInv, o.z));
    float2 X = FuzzAzimuth(wo);
    return float3(w.x * X.x - w.y * X.y, w.x * X.y + w.y * X.x, w.z);
}

// Sampling routines

float BoundedCapK(float3 v, float2 alpha)
{
    float a = saturate(min(alpha.x, alpha.y));
    float s = 1.0 + length(v.xy);
    float a2 = a * a;
    float s2 = s * s;
    return (1.0 - a2) * s2 / (s2 + a2 * v.z * v.z);
}

float3 SampleGGXReflectionBounded(float3 v, float2 alpha, float b, float2 u)
{
    float3 vStd = normalize(float3(v.xy * alpha, v.z));
    float phi = 2.0 * PI * u.x;
    float z = mad(1.0 - u.y, 1.0 + b, -b);
    float sinTheta = sqrt(saturate(1.0 - z * z));
    float3 oStd = float3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    float3 mStd = vStd + oStd;
    float3 m = normalize(float3(mStd.xy * alpha, mStd.z));
    return 2.0 * dot(v, m) * m - v;
}

float3 SampleGGXVNDF(float3 v, float2 alpha, float2 u)
{
    float3 vStd = normalize(float3(v.xy * alpha, v.z));
    float phi = 2.0 * PI * u.x;
    float z = mad(1.0 - u.y, 1.0 + vStd.z, -vStd.z);
    float sinTheta = sqrt(saturate(1.0 - z * z));
    float3 oStd = float3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    float3 mStd = vStd + oStd;
    return normalize(float3(mStd.xy * alpha, mStd.z));
}

float3 SampleCosineHemisphere(float2 u)
{
    float r = sqrt(u.x);
    float phi = 2.0 * PI * u.y;
    return float3(r * cos(phi), r * sin(phi), sqrt(saturate(1.0 - u.x)));
}

bool TransmissionHalfVector(float3 wi, float3 wo, float eta, out float3 h, out float wiDotH, out float woDotH)
{
    h = -(eta * wi + wo);
    wiDotH = 0.0;
    woDotH = 0.0;
    float len = length(h);
    if (len < 1.0e-6)
        return false;
    h /= len;
    if (h.z < 0.0)
        h = -h;
    wiDotH = dot(wi, h);
    woDotH = dot(wo, h);
    return woDotH > 0.0 && wiDotH < 0.0;
}

float EvalPdfGGXTransmission(float3 wi, OpenPBRContext c, out float pdf)
{
    pdf = 0.0;
    float3 wo = c.wo;
    float eta = c.eta;
    float3 h;
    float wiDotH, woDotH;
    if (!TransmissionHalfVector(wi, wo, eta, h, wiDotH, woDotH))
        return 0.0;
    float ndf = GGXD(h, c.alpha);
    float denom = eta * wiDotH + woDotH;
    float invDenom2 = 1.0 / (denom * denom);
    // Spherical cap VNDF density of h (woDotH > 0 here) times the refraction Jacobian.
    float jacobian = eta * eta * abs(wiDotH) * invDenom2;
    pdf = ndf * woDotH * c.vndfPdfScale * jacobian;
    float F = FresnelDielectric(woDotH, c.fresnelEta);
    return abs(wiDotH * woDotH) / abs(wi.z * wo.z) * (1.0 - F) * GGXG2(wi, c.lambdaO, c.alpha) * ndf * invDenom2;
}

// What a thin wall lets through straight along -wo, cosTheta from its normal: the delta
// lobe's integral, so its sample weight times the probability of picking it. The coat is taken at
// the same angle.
float3 ThinDeltaTransmittance(OpenPBRBaseParams p, float cosTheta)
{
    float mu = saturate(cosTheta);
    float F = FresnelDielectric(mu, SpecularIorRatio(p));
    float3 transmittance = FuzzThroughput(p, cosTheta) * (1.0 - p.baseMetalness) * p.transmissionWeight * (1.0 - F) *
                           TransmissionTint(p);
    if (p.coatWeight > 0.0)
        transmittance *= CoatTransmittance(p, CoatAlbedo(p, mu), CoatAbsorptionExponent(p, mu), 0.0);
    return transmittance;
}

// The base's multiple-scattering compensation (see Multiple scattering), all 1 without it. The dielectric
// interface's F0 is that of its Fresnel, fresnelEta, the same seen from either side.
float DielectricMultiScatter(OpenPBRContext c)
{
    return 1.0 + FresnelF0(c.fresnelEta) * c.msK;
}

float TransmissionMultiScatter(OpenPBRContext c)
{
    return 1.0 + (1.0 + FresnelF0(c.fresnelEta)) * c.msK;
}

// The metal's F0 is F82-tint's at normal incidence, the base colour; specularWeight scales the lobe after.
float3 MetalMultiScatter(OpenPBRBaseParams p, OpenPBRContext c)
{
    return 1.0 + saturate(p.baseWeight * p.baseColour) * c.msK;
}

OpenPBRContext OpenPBRSetup(OpenPBRBaseParams p, float3 woWorld)
{
    float3 wo = ToLocal(p, woWorld);
    float roughness = CoatedSpecularRoughness(p);
    OpenPBRContext c;
    c.inside = wo.z < 0.0 && !p.geometryThinWalled;
    c.deltaTransmission = p.geometryThinWalled;
    c.wo = c.inside ? -wo : wo;
    c.alpha = GGXAlpha(roughness, p.specularRoughnessAnisotropy);

    float etaS = ModulatedIORRatio(p.specularIor, p.specularWeight);
    c.eta = c.inside ? 1.0 / etaS : etaS;
    c.fresnelEta = c.inside ? c.eta : SpecularIorRatio(p);

    float t = length(float3(c.alpha * c.wo.xy, c.wo.z)); // length of the stretched view vector
    float k = BoundedCapK(c.wo, c.alpha);
    c.lambdaO = GGXLambda(c.wo, c.alpha);
    c.boundedB = k * c.wo.z / t;
    c.reflPdfScale = 1.0 / (2.0 * (k * c.wo.z + t));
    c.vndfPdfScale = 2.0 / (c.wo.z + t);
    c.msK = p.microfacetMultiScatter ? GGXMultiScatterK(c.lambdaO, roughness) : 0.0;

    c.fuzzE = 0.0;
    c.fuzzAInv = 1.0;
    c.fuzzBInv = 0.0;
    c.probFuzz = 0.0;
    c.probCoat = 0.0;
    c.coatN = float3(0.0, 0.0, 1.0);
    c.coatCos = c.wo.z;
    c.coatAlpha = 1.0;
    c.coatE = 0.0;
    c.coatLambdaO = 0.0;
    c.coatBoundedB = 0.0;
    c.coatReflPdfScale = 0.0;
    c.coatMsScale = 1.0;
    c.coatExponentO = 0.0;
    c.coatDarkening = float3(1.0, 1.0, 1.0);
    if (c.inside)
    {
        c.E = 0.0;
        c.probSpecR = clamp(FresnelDielectric(c.wo.z, c.eta), 0.05, 0.95);
        c.probSpecT = 1.0 - c.probSpecR;
        c.probDiffuse = 0.0;
        return c;
    }

    if (p.fuzzWeight > 0.0)
    {
        float r = FuzzRoughness(p);
        float mu = saturate(c.wo.z);
        c.fuzzE = FuzzAlbedo(mu, r);
        c.fuzzAInv = FuzzAInv(mu, r);
        c.fuzzBInv = FuzzBInv(mu, r);
    }

    // What the coat leaves to the base's reflected and transmitted lobes, as wo sees it.
    float3 coatReflected = float3(1.0, 1.0, 1.0);
    float3 coatTransmitted = float3(1.0, 1.0, 1.0);
    if (p.coatWeight > 0.0)
    {
        c.coatN = ToLocal(p, p.geometryCoatNormal);
        c.coatCos = max(dot(c.wo, c.coatN), 1.0e-4);
        float a = GGXAlpha(p.coatRoughness, 0.0).x;
        float3 v = IsotropicDirection(c.coatCos);
        float coatT = length(float3(a * v.xy, v.z));
        float coatK = BoundedCapK(v, a.xx);
        c.coatAlpha = a;
        c.coatLambdaO = GGXLambda(v, a.xx);
        c.coatBoundedB = coatK * v.z / coatT;
        c.coatReflPdfScale = 1.0 / (2.0 * (coatK * v.z + coatT));
        c.coatMsScale = CoatMultiScatterScale(p, c.coatLambdaO);
        c.coatE = CoatAlbedo(p, c.coatCos, c.coatMsScale);
        c.coatExponentO = CoatAbsorptionExponent(p, c.coatCos);
        c.coatDarkening = CoatDarkening(p, c.coatCos, c.fresnelEta, roughness);
        coatReflected = CoatTransmittance(p, c.coatE, c.coatExponentO, c.coatCos) * c.coatDarkening;
        coatTransmitted = CoatTransmittance(p, c.coatE, c.coatExponentO, 0.0);
    }

    // Compensated, so the base's albedo scaling leaves the diffuse what the multiply scattered reflection doesn't take.
    c.E = saturate(DielectricAlbedo(c.wo.z, roughness, FresnelF0(c.fresnelEta)) * DielectricMultiScatter(c));

    float M = p.baseMetalness;
    float T = p.transmissionWeight;
    float S = p.subsurfaceWeight;

    float3 metalF = p.specularWeight * FresnelF82Tint(c.wo.z, p.baseWeight * p.baseColour, p.specularColour) * MetalMultiScatter(p, c);
    float3 diffuseAlbedo = lerp(p.baseWeight * p.baseColour, p.subsurfaceColour, S);

    float coatReflectedLuminance = Luminance(coatReflected);
    float wSpecR = ((1.0 - M) * c.E * Luminance(p.specularColour) + M * Luminance(metalF)) * coatReflectedLuminance;
    float wSpecT = (1.0 - M) * T * (1.0 - c.E) * Luminance(TransmissionTint(p) * coatTransmitted);
    float wDiffuse = (1.0 - M) * (1.0 - T) * (1.0 - c.E) * Luminance(diffuseAlbedo) * coatReflectedLuminance;
    float wCoat = p.coatWeight * c.coatE;

    // The fuzz on top, with what it lets through to the rest.
    float wFuzz = p.fuzzWeight * c.fuzzE * Luminance(p.fuzzColour);
    float fuzzThroughput = 1.0 - p.fuzzWeight * c.fuzzE;

    float total = fuzzThroughput * (wSpecR + wSpecT + wDiffuse + wCoat) + wFuzz;
    float invTotal = total > 0.0 ? 1.0 / total : 0.0;
    float baseScale = fuzzThroughput * invTotal;
    c.probSpecR = wSpecR * baseScale;
    c.probSpecT = wSpecT * baseScale;
    c.probDiffuse = wDiffuse * baseScale;
    c.probCoat = wCoat * baseScale;
    c.probFuzz = wFuzz * invTotal;
    return c;
}

float3 OpenPBREvalPdfLocal(OpenPBRBaseParams p, OpenPBRContext c, float3 wi, out float pdf)
{
    pdf = 0.0;
    float3 wo = c.wo;
    if (c.inside)
        wi = -wi;
    if (wo.z <= 0.0 || wi.z == 0.0)
        return float3(0.0, 0.0, 0.0);

    float M = p.baseMetalness;
    float T = p.transmissionWeight;
    float S = p.subsurfaceWeight;
    // 1 inside, where there is no fuzz.
    float fuzzThroughput = 1.0 - p.fuzzWeight * c.fuzzE;

    // The coat reflects about its own normal, which can see wi above it where the base sees it below.
    // Never inside, where probCoat is 0.
    float3 fCoat = float3(0.0, 0.0, 0.0);
    if (c.probCoat > 0.0)
    {
        float coatPdf;
        fCoat = (fuzzThroughput * p.coatWeight * EvalPdfCoat(p, c, wi, coatPdf)).xxx;
        pdf = c.probCoat * coatPdf;
    }

    if (wi.z < 0.0)
    {
        // Thin-walled subsurface seen from the other side, never inside.
        float3 fDiffuseT = float3(0.0, 0.0, 0.0);
        if (HasDiffuseTransmission(p))
        {
            float cosI = -wi.z;
            fDiffuseT = (1.0 - M) * (1.0 - T) * S * 0.5 * (1.0 + p.subsurfaceScatterAnisotropy) * (1.0 - c.E) *
                        p.subsurfaceColour * (cosI / PI);
            pdf += c.probDiffuse * DiffuseTransmittedShare(p) * cosI / PI;
        }
        float3 coatScale = CoatBaseScale(p, c, false, 0.0);
        if (c.deltaTransmission)
            return fuzzThroughput * coatScale * fDiffuseT + fCoat;
        float transmissionPdf;
        float fT = EvalPdfGGXTransmission(wi, c, transmissionPdf) * abs(wi.z) * TransmissionMultiScatter(c);
        pdf += c.probSpecT * transmissionPdf;
        if (c.inside)
            return fT.xxx;
        return fuzzThroughput * coatScale * ((1.0 - M) * T * TransmissionTint(p) * fT + fDiffuseT) + fCoat;
    }

    float3 h = normalize(wi + wo);
    float ndf = GGXD(h, c.alpha);

    // At most one of the shares is nonzero, the first only on thin walls, the second only on solid ones.
    pdf += c.probSpecR * ndf * c.reflPdfScale + c.probDiffuse * (1.0 - DiffuseTransmittedShare(p) - SubsurfaceShare(p)) * wi.z / PI;

    float cosH = saturate(dot(wo, h));
    float microfacet = ndf * GGXG2(wi, c.lambdaO, c.alpha) / (4.0 * wi.z * wo.z);
    float Fd = FresnelDielectric(cosH, c.fresnelEta) * DielectricMultiScatter(c);

    if (c.inside)
        return (Fd * microfacet * wi.z).xxx;

    float3 fMetal = p.specularWeight * FresnelF82Tint(cosH, p.baseWeight * p.baseColour, p.specularColour) *
                    MetalMultiScatter(p, c) * microfacet;
    float3 fSpecR = p.specularColour * Fd * microfacet;

    // Albedo scaling with the untinted albedo, since specularColour does not affect transmission.
    float transmitted = 1.0 - c.E;
    float3 fDiffuse = transmitted * p.baseWeight * EvalEON(p.baseColour, p.baseDiffuseRoughness, wi, wo);
    float3 fSubsurface = HasVolumetricSubsurface(p) ? float3(0.0, 0.0, 0.0)
                                                    : (transmitted * SubsurfaceReflectedFraction(p)) * p.subsurfaceColour / PI;

    // Spec mix tree. The translucent slab only contributes fSpecR in the upper hemisphere.
    float3 fOpaqueBase = fSpecR + lerp(fDiffuse, fSubsurface, S);
    float3 fDielectricBase = lerp(fOpaqueBase, fSpecR, T);
    float3 coatScale = CoatBaseScale(p, c, true, dot(wi, c.coatN));
    float3 fCos = fuzzThroughput * coatScale * lerp(fDielectricBase, fMetal, M) * wi.z + fCoat;

    // The fuzz lobe already includes the cosine.
    if (c.probFuzz > 0.0)
    {
        float fuzzD = FuzzD(wo, wi, c.fuzzAInv, c.fuzzBInv);
        pdf += c.probFuzz * fuzzD;
        fCos += (p.fuzzWeight * c.fuzzE * fuzzD) * p.fuzzColour;
    }
    return fCos;
}

// The share of the mixture a BSDF sample's lobe was picked with.
float SampledLobeProbability(OpenPBRContext ctx, uint lobe)
{
    if (lobe == LOBE_SPECULAR_REFLECTION)
        return ctx.probSpecR;
    if (lobe == LOBE_SPECULAR_TRANSMISSION || lobe == LOBE_DELTA_TRANSMISSION)
        return ctx.probSpecT;
    if (lobe == LOBE_COAT)
        return ctx.probCoat;
    if (lobe == LOBE_FUZZ)
        return ctx.probFuzz;
    return ctx.probDiffuse; // diffuse, diffuse transmission and subsurface share it
}

BSDFSample OpenPBRSample(OpenPBRBaseParams p, OpenPBRContext c, float3 u)
{
    BSDFSample s;
    s.wi = float3(0.0, 0.0, 0.0);
    s.weight = float3(0.0, 0.0, 0.0);
    s.pdf = 0.0;
    s.lobe = LOBE_NONE;

    float3 wo = c.wo;
    if (wo.z <= 0.0)
        return s;

    float3 wi;
    uint lobe;

    if (u.x < c.probSpecR)
    {
        wi = SampleGGXReflectionBounded(wo, c.alpha, c.boundedB, u.yz);
        if (wi.z <= 0.0)
            return s;
        lobe = LOBE_SPECULAR_REFLECTION;
    }
    else if (u.x < c.probSpecR + c.probSpecT && c.deltaTransmission)
    {
        // Straight on, which leaves the local frame alone. Never inside, being thin-walled.
        s.wi = ToWorld(p, -wo);
        s.pdf = c.probSpecT;
        s.weight = ThinDeltaTransmittance(p, wo.z) / c.probSpecT;
        s.lobe = LOBE_DELTA_TRANSMISSION;
        return s;
    }
    else if (u.x < c.probSpecR + c.probSpecT)
    {
        float3 m = SampleGGXVNDF(wo, c.alpha, u.yz);
        wi = refract(-wo, m, 1.0 / c.eta);
        if (dot(wi, wi) == 0.0 || wi.z >= 0.0)
            return s;
        wi = normalize(wi);
        lobe = LOBE_SPECULAR_TRANSMISSION;
    }
    else if (u.x >= 1.0 - c.probFuzz)
    {
        // The last share, so the splits in PathTracer that aim u.x at the specular lobes never land here.
        wi = SampleFuzz(wo, c.fuzzAInv, c.fuzzBInv, SampleCosineHemisphere(u.yz));
        lobe = LOBE_FUZZ;
    }
    else if (u.x >= 1.0 - c.probFuzz - c.probCoat)
    {
        // In a frame around the coat normal, where wo is at coatCos.
        float3 t, b;
        OrthonormalBasis(c.coatN, t, b);
        float3 v = float3(dot(wo, t), dot(wo, b), c.coatCos);
        float3 w = SampleGGXReflectionBounded(v, c.coatAlpha.xx, c.coatBoundedB, u.yz);
        if (w.z <= 0.0)
            return s;
        wi = w.x * t + w.y * b + w.z * c.coatN;
        lobe = LOBE_COAT;
    }
    else if (c.probDiffuse > 0.0)
    {
        wi = SampleCosineHemisphere(u.yz);
        lobe = LOBE_DIFFUSE;
        // Where u.x falls in the diffuse lobe's share picks the side.
        float shareU = (u.x - (c.probSpecR + c.probSpecT)) / c.probDiffuse;
        if (shareU < DiffuseTransmittedShare(p))
        {
            wi.z = -wi.z;
            lobe = LOBE_DIFFUSE_TRANSMISSION;
        }
        else if (shareU >= 1.0 - SubsurfaceShare(p))
        {
            // Into the medium, never inside (probDiffuse is 0 there).
            float probability = c.probDiffuse * SubsurfaceShare(p);
            float S = (1.0 - p.baseMetalness) * (1.0 - p.transmissionWeight) * p.subsurfaceWeight;
            s.wi = ToWorld(p, float3(wi.xy, -wi.z));
            s.pdf = probability * wi.z / PI;
            s.weight = (1.0 - p.fuzzWeight * c.fuzzE) * S * (1.0 - c.E) / probability * CoatBaseScale(p, c, true, c.coatCos);
            s.lobe = LOBE_SUBSURFACE;
            return s;
        }
    }
    else
    {
        return s;
    }

    // Back to the caller's frame, then weight with the full mixture.
    if (c.inside)
        wi = -wi;

    float pdf;
    float3 fCos = OpenPBREvalPdfLocal(p, c, wi, pdf);
    if (!(pdf > 0.0))
        return s;

    s.wi = ToWorld(p, wi);
    s.pdf = pdf;
    s.weight = fCos / pdf;
    s.lobe = lobe;
    return s;
}

// World-space entry points. Eval and Pdf alone are wrappers; the unused half is removed when inlined.

float3 OpenPBREvalPdf(OpenPBRBaseParams p, OpenPBRContext c, float3 wi, out float pdf)
{
    return OpenPBREvalPdfLocal(p, c, ToLocal(p, wi), pdf);
}

float3 OpenPBREval(OpenPBRBaseParams p, OpenPBRContext c, float3 wi)
{
    float pdf;
    return OpenPBREvalPdf(p, c, wi, pdf);
}

float OpenPBRPdf(OpenPBRBaseParams p, OpenPBRContext c, float3 wi)
{
    float pdf;
    OpenPBREvalPdf(p, c, wi, pdf);
    return pdf;
}

// Optional leak check. Ng is the geometric normal of the triangle, oriented outwards.
// True when the shading basis and the geometry agree on reflection versus transmission.
// Use it on sampled directions and on light samples before evaluating.
bool GeometricallyConsistent(OpenPBRBaseParams p, float3 Ng, float3 wi, float3 wo)
{
    float gi = dot(Ng, wi);
    float go = dot(Ng, wo);
    float si = dot(p.geometryNormal, wi);
    float so = dot(p.geometryNormal, wo);
    return gi != 0.0 && ((gi * go > 0.0) == (si * so > 0.0));
}

// A normal-mapped normal n bent so the viewer along wo stays on the same side of it as of the triangle,
// side being that side's sign.
float3 FaceViewer(float3 n, float3 wo, float side)
{
    const float eps = 0.01;
    n = normalize(n);
    float d = dot(n, wo) * side;
    return d < eps ? normalize(n - side * wo * (d - eps)) : n;
}

// Builds the shading basis in the params from the interpolated vertex frame and the
// normal-mapped shading normal. Call once per hit, before OpenPBRSetup. The coat normal already in the
// params is turned to N's side and faced the same way.
//
// T, B, N  interpolated vertex tangent, bitangent and normal (world space)
// Ns       shading normal from the normal map (world space), pass N if there is no map
// Ng       triangle normal (world space)
// wo       direction towards the viewer, normally -rayDir
void SetShadingBasis(inout OpenPBRBaseParams p, float3 T, float3 B, float3 N, float3 Ns, float3 Ng, float3 wo)
{
    // Keep the viewer on the same side of Ns as of the triangle. Vertex normals smoothed round a corner
    // lean far from it, and a grazing viewer can be below them while above the surface, which would
    // otherwise read as inside it.
    float side = dot(Ng, wo) >= 0.0 ? 1.0 : -1.0;
    Ns = FaceViewer(Ns, wo, side);

    // Make the tangent perpendicular to Ns, falling back to the bitangent if they are parallel.
    float3 t = T - Ns * dot(Ns, T);
    if (dot(t, t) < 1.0e-12)
        t = cross(B, Ns);

    p.geometryNormal = Ns;
    p.geometryTangent = normalize(t);
    p.geometryBitangent = cross(Ns, p.geometryTangent);

    if (p.coatWeight > 0.0)
    {
        float3 Nc = p.geometryCoatNormal;
        p.geometryCoatNormal = FaceViewer(dot(Nc, N) < 0.0 ? -Nc : Nc, wo, side);
    }
}
