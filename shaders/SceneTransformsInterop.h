#ifndef SCENE_TRANSFORMS_INTEROP_H
#define SCENE_TRANSFORMS_INTEROP_H

#ifdef __cplusplus
#include "Maths.h"
#endif

#define PREVIOUS_TRANSFORMS_GROUP_SIZE 256u

// Root constants of CopyPreviousTransforms. Thread k copies the k-th dynamic TLAS instance's transform, as the GPU's
// copy of the pose holds it before this frame's replaces it (last frame's), into its row of the previous transforms.
struct PreviousTransformConstants
{
	uint count; // dynamic TLAS instances
	uint mapHandle; // StructuredBuffer<uint2>, per dynamic TLAS instance: its TLAS instance, its dynamic instance
	uint transformsHandle; // StructuredBuffer<float4>, per dynamic instance three rows of its 3x4 instance transform
	uint previousHandle; // RWStructuredBuffer<float4>, per TLAS instance three rows, last frame's
};

#ifdef __cplusplus
static_assert(sizeof(PreviousTransformConstants) <= 16 * 4, "PreviousTransformConstants must fit the root constants");
#endif

#endif // SCENE_TRANSFORMS_INTEROP_H
