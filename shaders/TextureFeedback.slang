import PathTracer.Resources;
import PathTracer.Math;
import PathTracer.Geometry;
import PathTracer.Materials;
#include "TextureStreamingInterop.h"
#include "ClusterLodInterop.h"

ConstantBuffer<TextureFeedbackConstants> g_PushConstants : register(b1);

static const uint kMaxSegments = 3; // the camera's surface and two more seen through mirrors or glass
static const float kMaxAnisotropy = 16.0; // the anisotropic sampler's
static const float kSmoothRoughness = 0.2; // smoother surfaces reflect sharply enough to follow

[shader("compute")]
[numthreads(8, 8, 1)]
void TextureFeedback(uint3 id: SV_DispatchThreadID)
{
    TextureFeedbackConstants c = g_PushConstants;
    uint2 size = uint2(c.size & 0xFFFF, c.size >> 16);
    uint2 pixel = id.xy * TEXTURE_FEEDBACK_STRIDE + uint2(c.pattern & 3, (c.pattern >> 2) & 3);
    uint geometryFeedbackHandle = c.pattern >> 4; // plus 1, 0 for none
    if (any(pixel >= size))
        return;

    float2 ndc = (float2(pixel) + 0.5) / float2(size) * 2.0 - 1.0;
    RayDesc ray;
    ray.Origin = c.origin;
    ray.Direction = normalize(c.front + ndc.x * c.right - ndc.y * c.up);
    ray.TMin = 0.0;
    ray.TMax = FLT_MAX;

    float distance = 0.0; // along the chain so far, over which the pixel's cone grows
    for (uint segment = 0; segment < kMaxSegments; ++segment)
    {
        // Alpha tested as the path tracer's guide rays are: blended surfaces count from half.
        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
        query.TraceRayInline(g_Scene, RAY_FLAG_NONE, 0xFF, ray);
        while (query.Proceed())
        {
            PrimitiveDesc prim = LoadPrimitive(query.CandidateInstanceID() + query.CandidateGeometryIndex());
            MaterialData material = LoadGpuMaterial(prim.materialIndex);
            float2 uv = InterpolateTexCoord(LoadTriangle(prim, query.CandidatePrimitiveIndex()),
                                            Barycentrics(query.CandidateTriangleBarycentrics()));
            float cutoff = material.alphaMode == ALPHA_MODE_BLEND ? 0.5 : AlphaCutoff(material);
            if (material.alphaMode == ALPHA_MODE_OPAQUE || LoadBaseColourAlpha(material, uv).a >= cutoff)
                query.CommitNonOpaqueTriangleHit();
        }
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
            return;

        // The footprint the path tracer's ray cone filters over (LoadMaterial), read anisotropically.
        PrimitiveDesc prim = LoadPrimitive(query.CommittedInstanceID() + query.CommittedGeometryIndex());
        uint3 tri = LoadTriangle(prim, query.CommittedPrimitiveIndex());
        float3x3 toWorld = (float3x3)query.CommittedObjectToWorld3x4();
        float3 e1 = mul(toWorld, g_Vertices[tri.y].position - g_Vertices[tri.x].position);
        float3 e2 = mul(toWorld, g_Vertices[tri.z].position - g_Vertices[tri.x].position);
        float3 n = cross(e1, e2);
        float4 gradients = RayConeUvGradients(e1, e2, n, g_Vertices[tri.x].texCoord, g_Vertices[tri.y].texCoord,
                                              g_Vertices[tri.z].texCoord, ray.Direction);
        distance += query.CommittedRayT();
        if (c.feedbackHandle != TEXTURE_FEEDBACK_NONE)
        {
            RWStructuredBuffer<uint> feedback = ResourceDescriptorHeap[c.feedbackHandle];
            float2 axes = float2(length(gradients.xy), length(gradients.zw)) * (c.pixelSpread * distance);
            float uvLod = log2(max(min(axes.x, axes.y), max(axes.x, axes.y) / kMaxAnisotropy));
            uint value = uint(clamp((TEXTURE_FEEDBACK_LOD_OFFSET - uvLod) * TEXTURE_FEEDBACK_LOD_SCALE, 0.0, 65535.0)) + 1;
            if (value > feedback[prim.materialIndex]) // most rays on a large surface then skip the contended atomic
                InterlockedMax(feedback[prim.materialIndex], value);
        }
        // A cluster LOD's row names its group (CLUSTER_LOD_ROW), which the camera sees.
        if (geometryFeedbackHandle != 0 && prim.meshletCount == CLUSTER_LOD_ROW)
        {
            RWStructuredBuffer<uint> geometryFeedback = ResourceDescriptorHeap[geometryFeedbackHandle - 1];
            uint flags = CLUSTER_LOD_COUNTER_COUNT + 2 * prim.meshletOffset;
            if ((geometryFeedback[flags] & CLUSTER_LOD_FEEDBACK_SEEN) == 0)
                InterlockedOr(geometryFeedback[flags], CLUSTER_LOD_FEEDBACK_SEEN);
        }

        // Smooth surfaces and glass show what is past them sharply, so the ray goes on: reflected, or straight through.
        MaterialData material = LoadGpuMaterial(prim.materialIndex);
        float roughness = material.roughness;
        if (material.roughMetalTexture != INVALIDDESCRIPTORHANDLE)
            roughness *= SampleTexture(material.roughMetalTexture,
                                       InterpolateTexCoord(tri, Barycentrics(query.CommittedTriangleBarycentrics()))).g;
        bool glass = material.transmission > 0.0;
        if (!glass && roughness > kSmoothRoughness)
            return;
        float3 Ng = normalize(n);
        float3 position = ray.Origin + ray.Direction * query.CommittedRayT();
        ray.Direction = glass ? ray.Direction : reflect(ray.Direction, Ng);
        ray.Origin = OffsetRay(position, Ng, ray.Direction);
    }
}
