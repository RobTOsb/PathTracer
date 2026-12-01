#include "SceneTransformsInterop.h"

ConstantBuffer<PreviousTransformConstants> g_PushConstants : register(b0);

// Last frame's pose of the moving TLAS instances into the previous transforms (the object motion vectors'
// g_PreviousTransforms), from the GPU's copy of the pose before this frame's upload replaces it. The other rows never
// change.
[shader("compute")]
[numthreads(PREVIOUS_TRANSFORMS_GROUP_SIZE, 1, 1)]
void CopyPreviousTransforms(uint3 dispatchThread : SV_DispatchThreadID)
{
    uint k = dispatchThread.x;
    if (k >= g_PushConstants.count)
        return;

    StructuredBuffer<uint2> map = ResourceDescriptorHeap[g_PushConstants.mapHandle];
    StructuredBuffer<float4> transforms = ResourceDescriptorHeap[g_PushConstants.transformsHandle];
    RWStructuredBuffer<float4> previous = ResourceDescriptorHeap[g_PushConstants.previousHandle];
    uint2 rows = map[k] * 3;
    [unroll]
    for (uint r = 0; r < 3; ++r)
        previous[rows.x + r] = transforms[rows.y + r];
}
