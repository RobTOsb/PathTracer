#ifndef CLUSTER_LOD_INTEROP_H
#define CLUSTER_LOD_INTEROP_H

#ifdef __cplusplus
#include "Maths.h"
#endif

// Continuous LOD from cluster hierarchies (meshoptimizer's clusterlod, as in nvpro-samples' vk_lod_clusters), traced
// through cluster acceleration structures: every frame each LOD instance's clusters are chosen by their projected
// error, a cluster BLAS is built from their CLASes, and the partitioned TLAS instance is pointed at it.

#define CLUSTER_LOD_MAX_TRIANGLES 128u // per cluster
#define CLUSTER_LOD_MAX_VERTICES 256u // unique vertex indices per cluster
#define CLUSTER_LOD_GROUP_SIZE 64u // threads per group of every kernel
#define CLUSTER_LOD_STACK 16u // the hierarchy walk's stack, of runs of siblings: as deep as the tree
// A walk's stack entry: a node, and in the top bits how many of its next siblings are still to visit after it.
#define CLUSTER_LOD_RUN_SHIFT 28u
#define CLUSTER_LOD_RUN_ONE (1u << CLUSTER_LOD_RUN_SHIFT)
#define CLUSTER_LOD_RUN_INDEX_MASK (CLUSTER_LOD_RUN_ONE - 1u)
#define CLUSTER_LOD_MAX_CHILDREN 16u // what a run's count can hold
#define CLUSTER_LOD_SELECT_GROUPS 1024u // thread groups of the kernels that loop over the pairs and the chosen clusters

// A primitive row (PrimitiveGPUDesc) of a cluster, whose meshlet fields nothing else reads: meshletCount is this,
// meshletOffset the cluster's group and meshletVerticesOffset the cluster.
#define CLUSTER_LOD_ROW 0xFFFFFFFFu

// Per group, two uints of feedback: flags, and the largest projected error (asuint of a positive float, so
// InterlockedMax keeps the largest) of any ask to load it.
#define CLUSTER_LOD_FEEDBACK_USED 1u // its clusters were tested for some instance this frame
#define CLUSTER_LOD_FEEDBACK_SEEN 2u // a camera ray of the feedback pass hit one of its clusters

// Per instance state flags.
#define CLUSTER_LOD_INSTANCE_REFINED 1u // some group finer than the coarsest was chosen, so it needs a BLAS of its own
#define CLUSTER_LOD_INSTANCE_OVERFLOW 2u // a list ran out of room, so it falls back to the coarsest BLAS

// The counters buffer's uints.
#define CLUSTER_LOD_COUNTER_PAIRS 0u // (instance, group) pairs
#define CLUSTER_LOD_COUNTER_SELECTED 1u // (instance, cluster) pairs
#define CLUSTER_LOD_COUNTER_BLASES 2u // cluster BLASes to build, the build's argument count
#define CLUSTER_LOD_COUNTER_REFERENCES 3u // CLAS references of those BLASes
#define CLUSTER_LOD_COUNTER_COUNT 4u

// Indices into the handle table (a StructuredBuffer<uint> of bindless indices) every kernel reads.
#define CLUSTER_LOD_HANDLE_GEOMETRIES 0u // StructuredBuffer<ClusterLodGeometry>
#define CLUSTER_LOD_HANDLE_GROUPS 1u // StructuredBuffer<ClusterLodGroup>
#define CLUSTER_LOD_HANDLE_CLUSTERS 2u // StructuredBuffer<ClusterLodCluster>
#define CLUSTER_LOD_HANDLE_NODES 3u // StructuredBuffer<ClusterLodNode>
#define CLUSTER_LOD_HANDLE_INSTANCES 4u // StructuredBuffer<ClusterLodInstance>
#define CLUSTER_LOD_HANDLE_TASKS 5u // StructuredBuffer<uint2>, (instance, node it starts from) per walk
#define CLUSTER_LOD_HANDLE_CLAS 6u // RWStructuredBuffer<uint2>, per cluster its CLAS's address, 0 if not resident
#define CLUSTER_LOD_HANDLE_COUNTERS 7u // RWStructuredBuffer<uint>
#define CLUSTER_LOD_HANDLE_PAIRS 8u // RWStructuredBuffer<uint2>, (instance, group)
#define CLUSTER_LOD_HANDLE_SELECTED                                                                                    \
	9u // RWStructuredBuffer<uint4>, (instance, cluster, its place in the instance's run, 0)
#define CLUSTER_LOD_HANDLE_STATES 10u // RWStructuredBuffer<uint>, per instance 4: count, flags, first reference, BLAS
#define CLUSTER_LOD_HANDLE_REFERENCES 11u // RWStructuredBuffer<uint2>, the CLAS addresses the BLAS builds read
#define CLUSTER_LOD_HANDLE_BLAS_ARGS 12u // RWStructuredBuffer<uint4>, BUILD_BLAS_FROM_CLAS arguments
#define CLUSTER_LOD_HANDLE_PTLAS_ARGS 13u // RWStructuredBuffer<uint4>, per instance its UPDATE_INSTANCE arguments
#define CLUSTER_LOD_HANDLE_FEEDBACK 14u // RWStructuredBuffer<uint>, per group 2: flags, ask
#define CLUSTER_LOD_HANDLE_TRANSFORMS 15u // StructuredBuffer<float4>, per dynamic instance 3 rows, or CLUSTER_LOD_NONE
#define CLUSTER_LOD_HANDLE_WRITES 16u // RWStructuredBuffer<uint>, the PTLAS movers' writes, or CLUSTER_LOD_NONE
// Values rather than handles, after them.
#define CLUSTER_LOD_VALUE_MAX_PAIRS 17u
#define CLUSTER_LOD_VALUE_MAX_SELECTED 18u
#define CLUSTER_LOD_VALUE_MOVER_COUNT 19u // the PTLAS movers, so each region of the writes is this many writes
#define CLUSTER_LOD_VALUE_MOVER_REGIONS 20u
#define CLUSTER_LOD_VALUE_REFERENCES_LOW 21u // the GPU address of the references buffer
#define CLUSTER_LOD_VALUE_REFERENCES_HIGH 22u
#define CLUSTER_LOD_VALUE_MAX_PER_BLAS 23u // the most CLASes one BLAS is built from
#define CLUSTER_LOD_HANDLE_COUNT 24u

#define CLUSTER_LOD_NONE 0xFFFFFFFFu

// Per LOD primitive.
struct ClusterLodGeometry
{
	uint firstNode; // its hierarchy: nodes firstNode .. firstNode + levelCount - 1 are each level's root
	uint levelCount;
	uint firstGroup;
	uint groupCount;
	uint firstCluster;
	uint clusterCount;
	uint2 coarsestBlas; // the address of its BLAS of the always resident coarsest clusters
};

// A group of clusters, which simplify together into the clusters of coarser groups (its parents).
struct ClusterLodGroup
{
	float4 sphere; // its simplified bounds, in the primitive's space
	float error; // the error of its simplification, FLT_MAX for a coarsest (terminal) group, which never simplifies
	uint firstCluster; // global
	uint clusterCount;
	uint depth; // the DAG level it was made at, 0 for the original triangles
};

struct ClusterLodCluster
{
	float4 refinedSphere; // the simplified bounds of the finer group it was made from
	float refinedError; // that group's simplification error, unused for original triangles
	uint refinedGroup; // that group (global), or CLUSTER_LOD_NONE for original triangles
	uint group; // the group it is in (global)
	uint triangleCount;
};

// A node of a level's hierarchy over its groups: a leaf is one group, an inner node bounds its children.
struct ClusterLodNode
{
	float4 sphere;
	float error; // the largest of its subtree
	uint group; // a leaf's group (global), or CLUSTER_LOD_NONE
	uint firstChild; // global
	uint childCount;
};

// Per LOD instance of the partitioned TLAS.
struct ClusterLodInstance
{
	float4 transform[3]; // its 3x4 instance transform, while it does not move
	uint geometry;
	uint dynamicInstance; // the dynamic instance whose transform it takes, or CLUSTER_LOD_NONE
	uint ptlasInstance; // its slot in the partitioned TLAS
	uint mover; // its index among the partitioned TLAS's movers, whose writes it patches, or CLUSTER_LOD_NONE
	float4 boundsMin; // xyz: its primitive's bounds, for the explicit AABB of a mover's writes
	float4 boundsMax;
};

// Root constants of ClusterLod.slang.
struct ClusterLodConstants
{
	float3 cameraPosition;
	float errorScale; // a cluster is fine enough when error * errorScale <= distance
	float minDistance; // the near plane: closer than this counts as this close
	uint instanceCount;
	uint taskCount;
	uint handlesHandle; // StructuredBuffer<uint>, the CLUSTER_LOD_HANDLE_* bindless indices and CLUSTER_LOD_VALUE_*s
	uint blasAddressesHandle; // RWStructuredBuffer<uint2>, this frame's BLAS addresses, per BLAS argument
	uint residencyHandle; // StructuredBuffer<uint4>, (cluster, address low, address high, 0) per change
	uint residencyCount;
	uint groupCount; // of every LOD primitive, for the feedback's clear
};

#ifdef __cplusplus
static_assert(sizeof(ClusterLodGeometry) == 32, "ClusterLodGeometry layout");
static_assert(sizeof(ClusterLodGroup) == 32, "ClusterLodGroup layout");
static_assert(sizeof(ClusterLodCluster) == 32, "ClusterLodCluster layout");
static_assert(sizeof(ClusterLodNode) == 32, "ClusterLodNode layout");
static_assert(sizeof(ClusterLodInstance) == 96, "ClusterLodInstance layout");
static_assert(sizeof(ClusterLodConstants) <= 16 * 4, "ClusterLodConstants must fit the root constants");
#endif

#endif // CLUSTER_LOD_INTEROP_H
