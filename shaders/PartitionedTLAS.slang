#include "PartitionedTLASInterop.h"

ConstantBuffer<PtlasWriteConstants> g_PushConstants : register(b0);

// Moves the moving instances of the partitioned TLASes to this frame's pose, by rewriting the transforms of their
// instance writes, which keep every other field from the load.
[shader("compute")]
[numthreads(PTLAS_WRITES_GROUP_SIZE, 1, 1)]
void WritePartitionedTLASTransforms(uint3 dispatchThread : SV_DispatchThreadID)
{
    uint i = dispatchThread.x;
    if (i >= g_PushConstants.moverCount)
        return;

    StructuredBuffer<uint> movers = ResourceDescriptorHeap[g_PushConstants.moversHandle];
    uint dynamicInstance = movers[i];
    // A still instance of a skinned BLAS: written again for its BLAS's new bounds, where it already is.
    if (dynamicInstance == 0xFFFFFFFFu)
        return;

    StructuredBuffer<float4> transforms = ResourceDescriptorHeap[g_PushConstants.transformsHandle];
    uint4 row0 = asuint(transforms[3 * dynamicInstance + 0]);
    uint4 row1 = asuint(transforms[3 * dynamicInstance + 1]);
    uint4 row2 = asuint(transforms[3 * dynamicInstance + 2]);

    RWStructuredBuffer<uint> writes = ResourceDescriptorHeap[g_PushConstants.writesHandle];
    for (uint region = 0; region < g_PushConstants.regionCount; ++region)
    {
        uint base = region * g_PushConstants.regionWords + i * PTLAS_WRITE_WORDS;
        [unroll]
        for (uint c = 0; c < 4; ++c)
        {
            writes[base + c] = row0[c];
            writes[base + 4 + c] = row1[c];
            writes[base + 8 + c] = row2[c];
        }
    }
}
