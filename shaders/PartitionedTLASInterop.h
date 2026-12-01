#ifndef PARTITIONED_TLAS_INTEROP_H
#define PARTITIONED_TLAS_INTEROP_H

#ifdef __cplusplus
#include "Maths.h"
#endif

#define PTLAS_WRITES_GROUP_SIZE 256u

// One instance write of a partitioned TLAS build in 32-bit words (PartitionedTLASWriteStride bytes), its row-major
// 3x4 transform in the first 12.
#define PTLAS_WRITE_WORDS 26u

// Root constants of WritePartitionedTLASTransforms. Thread i moves the scene's i-th moving TLAS instance: it copies its
// dynamic instance's transform into the instance's write in each region of the writes buffer, one region per distinct
// set of writes (the plain, micromap and 2-state TLASes share one where their BLASes and flags agree).
struct PtlasWriteConstants
{
	uint moverCount;
	uint regionCount;
	uint regionWords; // moverCount * PTLAS_WRITE_WORDS
	uint moversHandle; // StructuredBuffer<uint>, per mover, its dynamic instance, or ~0u for one that never moves
	uint transformsHandle; // StructuredBuffer<float4>, per dynamic instance, three rows of its 3x4 instance transform
	uint writesHandle; // RWStructuredBuffer<uint>, the writes
};

#ifdef __cplusplus
static_assert(sizeof(PtlasWriteConstants) <= 16 * 4, "PtlasWriteConstants must fit the root constants");
#endif

#endif // PARTITIONED_TLAS_INTEROP_H
