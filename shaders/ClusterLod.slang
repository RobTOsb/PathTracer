#include "ClusterLodInterop.h"
#include "PartitionedTLASInterop.h"

ConstantBuffer<ClusterLodConstants> g_PushConstants : register(b0);

static const float kTerminalError = 3.0e38; // a coarsest group's error is FLT_MAX

uint TableValue(uint index)
{
    StructuredBuffer<uint> table = ResourceDescriptorHeap[g_PushConstants.handlesHandle];
    return table[index];
}

// An instance's object to world transform, rows of a 3x4, and the largest scale along its axes.
struct Placement
{
    float4 rows[3];
    float scale;
};

Placement LoadPlacement(ClusterLodInstance instance)
{
    Placement placement;
    if (instance.dynamicInstance != CLUSTER_LOD_NONE)
    {
        StructuredBuffer<float4> transforms = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_TRANSFORMS)];
        [unroll]
        for (uint r = 0; r < 3; ++r)
            placement.rows[r] = transforms[3 * instance.dynamicInstance + r];
    }
    else
    {
        placement.rows = instance.transform;
    }
    float3 x = float3(placement.rows[0].x, placement.rows[1].x, placement.rows[2].x);
    float3 y = float3(placement.rows[0].y, placement.rows[1].y, placement.rows[2].y);
    float3 z = float3(placement.rows[0].z, placement.rows[1].z, placement.rows[2].z);
    placement.scale = sqrt(max(dot(x, x), max(dot(y, y), dot(z, z))));
    return placement;
}

float3 TransformPoint(Placement placement, float3 p)
{
    return float3(dot(placement.rows[0].xyz, p) + placement.rows[0].w,
                  dot(placement.rows[1].xyz, p) + placement.rows[1].w,
                  dot(placement.rows[2].xyz, p) + placement.rows[2].w);
}

// The projected error of a simplification over the threshold: it is too coarse, so the finer clusters it was made from
// are wanted (clusterlod's rule). The same sphere and error give the same answer in every kernel, which keeps the cut
// through the DAG closed: a group is walked into exactly when the clusters made from it are not drawn.
bool TooCoarse(float4 sphere, float error, Placement placement, out float ratio)
{
    precise float3 centre = TransformPoint(placement, sphere.xyz);
    precise float radius = sphere.w * placement.scale;
    precise float distance = max(length(centre - g_PushConstants.cameraPosition) - radius, g_PushConstants.minDistance);
    precise float projected = error * placement.scale * g_PushConstants.errorScale;
    ratio = projected / distance;
    return projected > distance;
}

bool Resident(RWStructuredBuffer<uint2> clas, ClusterLodGroup group)
{
    return any(clas[group.firstCluster] != 0);
}

// The counters, this frame's feedback (after the counters, in the same buffer) and the instances' states, before
// anything adds to them.
[shader("compute")]
[numthreads(CLUSTER_LOD_GROUP_SIZE, 1, 1)]
void Clear(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i < CLUSTER_LOD_COUNTER_COUNT)
    {
        RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_COUNTERS)];
        counters[i] = 0;
    }
    if (i < g_PushConstants.groupCount)
    {
        RWStructuredBuffer<uint> feedback = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_FEEDBACK)];
        feedback[CLUSTER_LOD_COUNTER_COUNT + 2 * i] = 0;
        feedback[CLUSTER_LOD_COUNTER_COUNT + 2 * i + 1] = 0;
    }
    if (i < g_PushConstants.instanceCount)
    {
        RWStructuredBuffer<uint> states = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_STATES)];
        states[4 * i] = 0;
        states[4 * i + 1] = 0;
        states[4 * i + 2] = 0;
        states[4 * i + 3] = CLUSTER_LOD_NONE;
    }
}

// The streamer's loads and evictions: each changed cluster's CLAS address, 0 for one evicted.
[shader("compute")]
[numthreads(CLUSTER_LOD_GROUP_SIZE, 1, 1)]
void ApplyResidency(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= g_PushConstants.residencyCount)
        return;
    StructuredBuffer<uint4> changes = ResourceDescriptorHeap[g_PushConstants.residencyHandle];
    RWStructuredBuffer<uint2> clas = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_CLAS)];
    uint4 change = changes[id.x];
    clas[change.x] = change.yz;
}

void MarkOverflow(uint instance)
{
    RWStructuredBuffer<uint> states = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_STATES)];
    InterlockedOr(states[4 * instance + 1], CLUSTER_LOD_INSTANCE_OVERFLOW);
}

// One instance's walk of one DAG level's hierarchy, from one of its nodes (its root, or one a little below it, so that
// a large tree is walked by several threads): the resident groups too coarse there become (instance, group) pairs.
[shader("compute")]
[numthreads(CLUSTER_LOD_GROUP_SIZE, 1, 1)]
void Traverse(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= g_PushConstants.taskCount)
        return;
    StructuredBuffer<uint2> tasks = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_TASKS)];
    StructuredBuffer<ClusterLodInstance> instances = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_INSTANCES)];
    StructuredBuffer<ClusterLodNode> nodes = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_NODES)];
    StructuredBuffer<ClusterLodGroup> groups = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_GROUPS)];
    RWStructuredBuffer<uint2> clas = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_CLAS)];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_COUNTERS)];
    RWStructuredBuffer<uint2> pairs = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_PAIRS)];
    RWStructuredBuffer<uint> feedback = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_FEEDBACK)];
    RWStructuredBuffer<uint> states = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_STATES)];
    uint maxPairs = TableValue(CLUSTER_LOD_VALUE_MAX_PAIRS);

    uint2 task = tasks[id.x];
    Placement placement = LoadPlacement(instances[task.x]);

    // A node's children are contiguous, so an entry is a run of siblings (CLUSTER_LOD_RUN_SHIFT), and the stack is only
    // as deep as the tree rather than its depth times its branching.
    uint stack[CLUSTER_LOD_STACK];
    uint top = 0;
    stack[top++] = task.y;
    uint flags = 0;
    while (top > 0)
    {
        uint entry = stack[top - 1];
        if (entry >= CLUSTER_LOD_RUN_ONE)
            stack[top - 1] = entry - CLUSTER_LOD_RUN_ONE + 1; // its next sibling, with one fewer after it
        else
            --top;
        ClusterLodNode node = nodes[entry & CLUSTER_LOD_RUN_INDEX_MASK];
        float ratio;
        if (!TooCoarse(node.sphere, node.error, placement, ratio))
            continue;
        if (node.group == CLUSTER_LOD_NONE)
        {
            if (node.childCount == 0)
                continue;
            if (top < CLUSTER_LOD_STACK)
                stack[top++] = node.firstChild | ((node.childCount - 1) << CLUSTER_LOD_RUN_SHIFT);
            else
                flags |= CLUSTER_LOD_INSTANCE_OVERFLOW;
            continue;
        }

        // A leaf's sphere and error are its group's, so the test above was the group's.
        ClusterLodGroup group = groups[node.group];
        if (!Resident(clas, group))
            continue;
        if ((feedback[CLUSTER_LOD_COUNTER_COUNT + 2 * node.group] & CLUSTER_LOD_FEEDBACK_USED) == 0) // most walks then skip the atomic
            InterlockedOr(feedback[CLUSTER_LOD_COUNTER_COUNT + 2 * node.group], CLUSTER_LOD_FEEDBACK_USED);
        // One atomic for every lane here that adds a pair.
        uint count = WaveActiveCountBits(true);
        uint offset = WavePrefixCountBits(true);
        uint first = 0;
        if (WaveIsFirstLane())
            InterlockedAdd(counters[CLUSTER_LOD_COUNTER_PAIRS], count, first);
        uint pair = WaveReadLaneFirst(first) + offset;
        if (pair < maxPairs)
            pairs[pair] = uint2(task.x, node.group);
        else
            flags |= CLUSTER_LOD_INSTANCE_OVERFLOW;
        if (group.error < kTerminalError)
            flags |= CLUSTER_LOD_INSTANCE_REFINED;
    }
    if (flags != 0)
        InterlockedOr(states[4 * task.x + 1], flags);
}

// The clusters of each pair's group: drawn unless the finer group they were made from is resident and wanted, in which
// case that group's own pair draws its clusters. A wanted group that is not resident is asked for, by how coarse its
// stand-ins are. Only instances that need a BLAS of their own keep what they draw. A wave takes one pair at a time, so
// what its lanes keep goes out with one atomic for the list and one for the instance's count, which also gives each
// kept cluster its place in the instance's run of references.
[shader("compute")]
[numthreads(CLUSTER_LOD_GROUP_SIZE, 1, 1)]
void SelectClusters(uint3 id: SV_DispatchThreadID)
{
    StructuredBuffer<ClusterLodInstance> instances = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_INSTANCES)];
    StructuredBuffer<ClusterLodGroup> groups = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_GROUPS)];
    StructuredBuffer<ClusterLodCluster> clusters = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_CLUSTERS)];
    RWStructuredBuffer<uint2> clas = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_CLAS)];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_COUNTERS)];
    RWStructuredBuffer<uint2> pairs = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_PAIRS)];
    RWStructuredBuffer<uint4> selected = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_SELECTED)];
    RWStructuredBuffer<uint> feedback = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_FEEDBACK)];
    RWStructuredBuffer<uint> states = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_STATES)];
    uint maxSelected = TableValue(CLUSTER_LOD_VALUE_MAX_SELECTED);
    uint pairCount = min(counters[CLUSTER_LOD_COUNTER_PAIRS], TableValue(CLUSTER_LOD_VALUE_MAX_PAIRS));

    uint lanes = WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();
    uint waves = CLUSTER_LOD_SELECT_GROUPS * CLUSTER_LOD_GROUP_SIZE / lanes;
    for (uint p = WaveReadLaneFirst(id.x) / lanes; p < pairCount; p += waves) // the same pair over the wave
    {
        uint2 pair = pairs[p];
        uint flags = states[4 * pair.x + 1];
        bool keep = (flags & CLUSTER_LOD_INSTANCE_REFINED) != 0 && (flags & CLUSTER_LOD_INSTANCE_OVERFLOW) == 0;
        ClusterLodGroup group = groups[pair.y];
        Placement placement = LoadPlacement(instances[pair.x]);
        for (uint k0 = 0; k0 < group.clusterCount; k0 += lanes)
        {
            uint k = k0 + lane;
            uint c = group.firstCluster + k;
            bool draw = k < group.clusterCount;
            if (draw)
            {
                ClusterLodCluster cluster = clusters[c];
                float ratio;
                if (cluster.refinedGroup != CLUSTER_LOD_NONE &&
                    TooCoarse(cluster.refinedSphere, cluster.refinedError, placement, ratio))
                {
                    if (Resident(clas, groups[cluster.refinedGroup]))
                    {
                        draw = false;
                    }
                    else
                    {
                        uint asked = asuint(ratio);
                        if (asked > feedback[CLUSTER_LOD_COUNTER_COUNT + 2 * cluster.refinedGroup + 1])
                            InterlockedMax(feedback[CLUSTER_LOD_COUNTER_COUNT + 2 * cluster.refinedGroup + 1], asked);
                    }
                }
            }
            bool want = draw && keep;
            uint count = WaveActiveCountBits(want);
            if (count == 0)
                continue;
            uint offset = WavePrefixCountBits(want);
            uint first = 0;
            uint rank = 0;
            if (WaveIsFirstLane())
            {
                InterlockedAdd(counters[CLUSTER_LOD_COUNTER_SELECTED], count, first);
                uint fitting = first < maxSelected ? min(count, maxSelected - first) : 0;
                if (fitting > 0)
                    InterlockedAdd(states[4 * pair.x], fitting, rank);
                if (fitting < count)
                    InterlockedOr(states[4 * pair.x + 1], CLUSTER_LOD_INSTANCE_OVERFLOW);
            }
            // Read by every lane, outside the branch: there the first lane could be another than the one that added.
            uint index = WaveReadLaneFirst(first) + offset;
            uint place = WaveReadLaneFirst(rank) + offset;
            if (want && index < maxSelected)
                selected[index] = uint4(pair.x, c, place, 0);
        }
    }
}

// A BLAS build per instance that drew finer than its coarsest clusters, with a run of the references for its CLASes.
[shader("compute")]
[numthreads(CLUSTER_LOD_GROUP_SIZE, 1, 1)]
void AllocateBlases(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= g_PushConstants.instanceCount)
        return;
    RWStructuredBuffer<uint> states = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_STATES)];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_COUNTERS)];
    RWStructuredBuffer<uint4> blasArgs = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_BLAS_ARGS)];

    uint2 state = uint2(states[4 * i], states[4 * i + 1]);
    uint count = state.x;
    bool own = (state.y & CLUSTER_LOD_INSTANCE_REFINED) != 0 && (state.y & CLUSTER_LOD_INSTANCE_OVERFLOW) == 0 &&
               count > 0 && count <= TableValue(CLUSTER_LOD_VALUE_MAX_PER_BLAS);
    if (!own)
    {
        states[4 * i + 3] = CLUSTER_LOD_NONE;
        return;
    }
    uint argument;
    uint first;
    InterlockedAdd(counters[CLUSTER_LOD_COUNTER_BLASES], 1, argument);
    InterlockedAdd(counters[CLUSTER_LOD_COUNTER_REFERENCES], count, first);

    // D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS: the count, the stride, and the address of the first reference.
    uint low = TableValue(CLUSTER_LOD_VALUE_REFERENCES_LOW);
    uint high = TableValue(CLUSTER_LOD_VALUE_REFERENCES_HIGH);
    uint offset = first * 8;
    uint addressLow = low + offset;
    uint addressHigh = high + (addressLow < low ? 1 : 0);
    blasArgs[argument] = uint4(count, 8, addressLow, addressHigh);
    states[4 * i + 2] = first;
    states[4 * i + 3] = argument;
}

// Each drawn cluster's CLAS address into its place in its instance's run of references.
[shader("compute")]
[numthreads(CLUSTER_LOD_GROUP_SIZE, 1, 1)]
void ScatterReferences(uint3 id: SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_COUNTERS)];
    RWStructuredBuffer<uint4> selected = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_SELECTED)];
    RWStructuredBuffer<uint> states = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_STATES)];
    RWStructuredBuffer<uint2> clas = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_CLAS)];
    RWStructuredBuffer<uint2> references = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_REFERENCES)];
    uint count = min(counters[CLUSTER_LOD_COUNTER_SELECTED], TableValue(CLUSTER_LOD_VALUE_MAX_SELECTED));
    uint stride = CLUSTER_LOD_SELECT_GROUPS * CLUSTER_LOD_GROUP_SIZE;
    for (uint s = id.x; s < count; s += stride)
    {
        uint4 entry = selected[s];
        if (states[4 * entry.x + 3] == CLUSTER_LOD_NONE)
            continue;
        references[states[4 * entry.x + 2] + entry.z] = clas[entry.y];
    }
}

// Per instance, its partitioned TLAS instance update to this frame's BLAS (its own, or its geometry's coarsest), and
// for a mover the same BLAS and its explicit bounds where it now is in its writes, which may be applied this frame.
[shader("compute")]
[numthreads(CLUSTER_LOD_GROUP_SIZE, 1, 1)]
void WriteInstances(uint3 id: SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= g_PushConstants.instanceCount)
        return;
    StructuredBuffer<ClusterLodInstance> instances = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_INSTANCES)];
    StructuredBuffer<ClusterLodGeometry> geometries = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_GEOMETRIES)];
    RWStructuredBuffer<uint> states = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_STATES)];
    RWStructuredBuffer<uint4> ptlasArgs = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_PTLAS_ARGS)];
    RWStructuredBuffer<uint2> blasAddresses = ResourceDescriptorHeap[g_PushConstants.blasAddressesHandle];

    ClusterLodInstance instance = instances[i];
    uint argument = states[4 * i + 3];
    uint2 blas = argument != CLUSTER_LOD_NONE ? blasAddresses[argument] : geometries[instance.geometry].coarsestBlas;
    // D3D12_RTAS_PARTITIONED_TLAS_OPERATION_UPDATE_INSTANCE_ARGS: the slot, the hit group contribution and the BLAS.
    ptlasArgs[i] = uint4(instance.ptlasInstance, 0, blas.x, blas.y);

    if (instance.mover == CLUSTER_LOD_NONE)
        return;
    // D3D12_RTAS_PARTITIONED_TLAS_OPERATION_WRITE_INSTANCE_ARGS in words: the transform (0-11), the BLAS (16-17) and
    // the explicit AABB (20-25). The transform is this frame's, written by WritePartitionedTLASTransforms.
    RWStructuredBuffer<uint> writes = ResourceDescriptorHeap[TableValue(CLUSTER_LOD_HANDLE_WRITES)];
    uint regionWords = TableValue(CLUSTER_LOD_VALUE_MOVER_COUNT) * PTLAS_WRITE_WORDS;
    uint regions = TableValue(CLUSTER_LOD_VALUE_MOVER_REGIONS);
    uint first = instance.mover * PTLAS_WRITE_WORDS;
    Placement placement;
    [unroll]
    for (uint r = 0; r < 3; ++r)
        placement.rows[r] = asfloat(uint4(writes[first + 4 * r], writes[first + 4 * r + 1], writes[first + 4 * r + 2],
                                          writes[first + 4 * r + 3]));
    placement.scale = 1.0;
    float3 lo = float3(3.0e38, 3.0e38, 3.0e38);
    float3 hi = -lo;
    [unroll]
    for (uint corner = 0; corner < 8; ++corner)
    {
        float3 p = float3((corner & 1) != 0 ? instance.boundsMax.x : instance.boundsMin.x,
                          (corner & 2) != 0 ? instance.boundsMax.y : instance.boundsMin.y,
                          (corner & 4) != 0 ? instance.boundsMax.z : instance.boundsMin.z);
        float3 w = TransformPoint(placement, p);
        lo = min(lo, w);
        hi = max(hi, w);
    }
    // A little larger, as RenderGPUScene::BuildPartitionedTLASes makes the still ones': the build's own transform of
    // the vertices may round past the exact bounds.
    float3 slack = 1.0e-5 * length(hi - lo) + 1.0e-6 + 1.0e-6 * max(abs(lo), abs(hi));
    lo -= slack;
    hi += slack;
    for (uint region = 0; region < regions; ++region)
    {
        uint base = region * regionWords + first;
        writes[base + 16] = blas.x;
        writes[base + 17] = blas.y;
        writes[base + 20] = asuint(lo.x);
        writes[base + 21] = asuint(lo.y);
        writes[base + 22] = asuint(lo.z);
        writes[base + 23] = asuint(hi.x);
        writes[base + 24] = asuint(hi.y);
        writes[base + 25] = asuint(hi.z);
    }
}
