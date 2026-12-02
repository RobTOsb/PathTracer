
#include "RenderGPUScene.h"

#include "ClusterLodInterop.h"
#include "Renderer/FrameGraph.h"
#include "Renderer/RenderSettings.h"
#include "Streaming/GeometryStreamer.h"

#include "fmtlog.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace
{
	constexpr double kMegabyte = 1024.0 * 1024.0;

	// lodPipelines_, in ClusterLod.slang's kernel order (RenderGPUScene's constructor).
	enum LodKernel : uint32_t
	{
		kLodClear,
		kLodApplyResidency,
		kLodTraverse,
		kLodSelectClusters,
		kLodAllocateBlases,
		kLodScatterReferences,
		kLodWriteInstances,
	};

	// D3D12_RTAS_PARTITIONED_TLAS_OPERATION, then the operation count UpdatePartitionedTLASFromGPU reads.
	struct PtlasOperation
	{
		uint32_t type; // D3D12_RTAS_PARTITIONED_TLAS_OPERATION_TYPE_UPDATE_INSTANCE
		uint32_t argCount;
		uint64_t argAddress;
		uint64_t argStride;
	};
	static_assert(sizeof(PtlasOperation) == 24);
	constexpr uint32_t kPtlasUpdateInstance = 1;
	constexpr uint32_t kPtlasUpdateArgsSize = 16; // D3D12_RTAS_PARTITIONED_TLAS_OPERATION_UPDATE_INSTANCE_ARGS

	uint32_t GroupsFor(uint64_t count)
	{
		return static_cast<uint32_t>((count + CLUSTER_LOD_GROUP_SIZE - 1) / CLUSTER_LOD_GROUP_SIZE);
	}

	uint64_t AlignUp(uint64_t value, uint64_t alignment)
	{
		return (value + alignment - 1) / alignment * alignment;
	}
} // namespace

bool RenderGPUScene::ClusterLodSettingsChanged(const GeometryStreamingSettings &settings) const
{
	return settings.clusterLod != useClusterLod_ || settings.poolMB != lodPoolMB_ ||
		   settings.maxSelectedThousands != lodMaxSelectedThousands_ ||
		   settings.maxBuildsPerFrame != lodMaxBuildsPerFrame_;
}

void RenderGPUScene::SetClusterLod(const GeometryStreamingSettings &settings)
{
	if (!ClusterLodSettingsChanged(settings))
	{
		return;
	}
	useClusterLod_ = settings.clusterLod;
	lodPoolMB_ = settings.poolMB;
	lodMaxSelectedThousands_ = settings.maxSelectedThousands;
	lodMaxBuildsPerFrame_ = settings.maxBuildsPerFrame;
	// Before BuildAccelerationStructures, or without hierarchies, there is nothing to build again.
	if (frameTlases_.empty() || clusterLod_.Empty())
	{
		return;
	}
	DestroyInstanceStructures();
	BuildInstanceStructures();
}

void RenderGPUScene::UpdateGeometryStreaming(GeometryStreamingSettings &settings)
{
	if (!lodActive_)
	{
		settings.instances = 0;
		settings.geometries = static_cast<uint32_t>(clusterLod_.geometries.size());
		settings.groups = static_cast<uint32_t>(clusterLod_.groups.size());
		settings.clusters = static_cast<uint32_t>(clusterLod_.clusters.size());
		settings.residentGroups = 0;
		settings.residentClusters = 0;
		settings.loads = 0;
		settings.evictions = 0;
		settings.blasMB = 0.0f;
		return;
	}
	geometryStreamer_->Update(settings);
	settings.instances = lodInstanceCount_;
	settings.blasMB = static_cast<float>(lodBlasBytes_ / kMegabyte);
}

void RenderGPUScene::SetClusterLodView(
		const float3 &position, float fovY, uint32_t heightPixels, float nearZ, float errorPixels)
{
	lodCamera_ = position;
	// Pixels covered by one unit of error at distance 1, per pixel of error allowed.
	const float pixelsPerUnit = 0.5f * static_cast<float>(std::max(heightPixels, 1u)) / std::tan(0.5f * fovY);
	lodErrorScale_ = pixelsPerUnit / std::max(errorPixels, 0.05f);
	lodMinDistance_ = std::max(nearZ, 1.0e-4f);
}

bool RenderGPUScene::StartGeometryStreaming()
{
	std::vector<GeometryStreamer::Geometry> geometries(clusterLod_.geometries.size());
	for (size_t g = 0; g < geometries.size(); ++g)
	{
		const PrimitiveGPUDesc &desc = primitiveDescs[clusterLod_.primitives[g]];
		const MaterialGeometryFlags &flags = materialGeometry_[desc.materialIndex];
		geometries[g].vertexOffset = desc.vertexOffset;
		geometries[g].opaque = flags.isOpaque;
		geometries[g].noDuplicateAnyHit = flags.noDuplicateAnyHit;
	}
	GeometryStreamingSettings settings;
	settings.poolMB = lodPoolMB_;
	settings.maxBuildsPerFrame = lodMaxBuildsPerFrame_;
	try
	{
		geometryStreamer_->Start(clusterLod_,
								 geometries,
								 vertexBuffer_,
								 sizeof(GpuVertex),
								 streamBuffers_[(uint32_t) GPUStream::Index],
								 settings);
		return true;
	}
	catch (const std::exception &e)
	{
		logw("GPUScene: cluster LOD streaming refused ({}); tracing full detail", e.what());
		return false;
	}
}

void RenderGPUScene::CreateClusterLodState(std::span<const LodTlasInstance> instances)
{
	const GeometryStreamer &streamer = *geometryStreamer_;
	const uint32_t n = static_cast<uint32_t>(instances.size());

	// The geometries with their coarsest BLASes, and per geometry its coarsest groups, which every instance's walk
	// reaches whatever its distance.
	std::vector<ClusterLodGeometry> geometries = clusterLod_.geometries;
	for (uint32_t g = 0; g < geometries.size(); ++g)
	{
		const uint64_t address = streamer.GetCoarsestBlasAddress(g);
		geometries[g].coarsestBlas.x = static_cast<uint32_t>(address);
		geometries[g].coarsestBlas.y = static_cast<uint32_t>(address >> 32);
	}
	std::vector<uint32_t> terminalGroups(geometries.size(), 0);
	for (size_t g = 0; g < clusterLod_.groups.size(); ++g)
	{
		if (ClusterLod::IsTerminal(clusterLod_.groups[g]))
		{
			++terminalGroups[clusterLod_.groupInfos[g].geometry];
		}
	}

	// Per geometry and level, the nodes its walks start from. One thread walking a large level tree alone from its root
	// leaves most of the GPU idle while it does, so while the walks are too few to fill it they start from the nodes a
	// branching or two below the root instead. A node's sphere and error bound its subtree's, so skipping the tests
	// above the starts only walks into what they would have cut off, which the starts' own tests then cut.
	constexpr uint64_t kTraverseThreads = 1u << 17;
	constexpr uint32_t kMaxStartsPerLevel = 64;
	uint64_t walks = 0;
	for (const LodTlasInstance &lod: instances)
	{
		walks += clusterLod_.geometries[lod.geometry].levelCount;
	}
	const uint32_t startLimit = static_cast<uint32_t>(
			std::clamp<uint64_t>(kTraverseThreads / std::max<uint64_t>(walks, 1), 1, kMaxStartsPerLevel));
	std::vector<std::vector<uint32_t>> starts(geometries.size());
	auto startsOf = [&](uint32_t g) -> const std::vector<uint32_t> &
	{
		std::vector<uint32_t> &list = starts[g];
		if (!list.empty())
		{
			return list;
		}
		const ClusterLodGeometry &geometry = clusterLod_.geometries[g];
		std::vector<uint32_t> frontier;
		std::vector<uint32_t> next;
		for (uint32_t level = 0; level < geometry.levelCount; ++level)
		{
			frontier.assign(1, geometry.firstNode + level);
			for (;;)
			{
				size_t expanded = 0;
				for (uint32_t index: frontier)
				{
					const ClusterLodNode &node = clusterLod_.nodes[index];
					expanded += node.group == CLUSTER_LOD_NONE ? node.childCount : 1;
				}
				if (expanded > startLimit || expanded <= frontier.size())
				{
					break; // too many, or nothing (more) to open
				}
				next.clear();
				for (uint32_t index: frontier)
				{
					const ClusterLodNode &node = clusterLod_.nodes[index];
					if (node.group != CLUSTER_LOD_NONE)
					{
						next.push_back(index);
						continue;
					}
					for (uint32_t k = 0; k < node.childCount; ++k)
					{
						next.push_back(node.firstChild + k);
					}
				}
				frontier.swap(next);
			}
			list.insert(list.end(), frontier.begin(), frontier.end());
		}
		return list;
	};

	std::vector<ClusterLodInstance> gpuInstances(n);
	std::vector<uint32_t> tasks;
	uint32_t maxClusters = 1;
	uint64_t terminalPairs = 0;
	uint32_t movers = 0;
	for (uint32_t i = 0; i < n; ++i)
	{
		const LodTlasInstance &lod = instances[i];
		const ClusterLodGeometry &geometry = clusterLod_.geometries[lod.geometry];
		ClusterLodInstance &out = gpuInstances[i];
		for (uint32_t r = 0; r < 3; ++r)
		{
			out.transform[r] = float4(lod.transform[4 * r],
									  lod.transform[4 * r + 1],
									  lod.transform[4 * r + 2],
									  lod.transform[4 * r + 3]);
		}
		out.geometry = lod.geometry;
		out.dynamicInstance = lod.dynamicInstance;
		out.ptlasInstance = lod.tlasInstance;
		out.mover = lod.mover;
		out.boundsMin = float4(lod.boundsMin.x, lod.boundsMin.y, lod.boundsMin.z, 0.0f);
		out.boundsMax = float4(lod.boundsMax.x, lod.boundsMax.y, lod.boundsMax.z, 0.0f);
		for (uint32_t start: startsOf(lod.geometry))
		{
			tasks.push_back(i);
			tasks.push_back(start);
		}
		maxClusters = std::max(maxClusters, geometry.clusterCount);
		terminalPairs += terminalGroups[lod.geometry];
		movers += lod.mover != UINT32_MAX ? 1 : 0;
	}
	lodInstanceCount_ = n;
	lodTaskCount_ = static_cast<uint32_t>(tasks.size() / 2);

	// The selection's room: the clusters drawn over every instance with a BLAS of its own, and the (instance, group)
	// pairs, which are those plus at least each instance's coarsest groups.
	lodMaxSelected_ = static_cast<uint32_t>(
			std::clamp<int64_t>(static_cast<int64_t>(lodMaxSelectedThousands_) * 1000, 1024, 64 * 1024 * 1024));
	const uint32_t maxPairs =
			static_cast<uint32_t>(std::min<uint64_t>(terminalPairs + lodMaxSelected_, 128ull * 1024 * 1024));
	lodMaxPerBlas_ = std::min(maxClusters, lodMaxSelected_);
	lodBlasLimits_.maxArgCount = n;
	lodBlasLimits_.maxTotalClusters = lodMaxSelected_;
	lodBlasLimits_.maxClustersPerArg = lodMaxPerBlas_;
	const ClusterOperationSizes blasSizes =
			renderContext_->GetClusterBLASSizes(lodBlasLimits_, ClusterOperationMode::ImplicitDestinations);

	try
	{
		const UploadBatchHandle batch = renderContext_->BeginUpload();
		auto table = [&](const void *data, uint64_t bytes, uint32_t stride, const char *name)
		{
			BufferDesc desc = {};
			desc.sizeInBytes = std::max<uint64_t>(bytes, stride);
			desc.structureByteStride = stride;
			desc.debugName = name;
			return renderContext_->CreateBuffer(desc, ResourceViewType::ShaderResource, data, batch);
		};
		lodGeometries_ = table(geometries.data(),
							   geometries.size() * sizeof(ClusterLodGeometry),
							   sizeof(ClusterLodGeometry),
							   "ClusterLod_Geometries");
		lodGroups_ = table(clusterLod_.groups.data(),
						   clusterLod_.groups.size() * sizeof(ClusterLodGroup),
						   sizeof(ClusterLodGroup),
						   "ClusterLod_Groups");
		lodClusters_ = table(clusterLod_.clusters.data(),
							 clusterLod_.clusters.size() * sizeof(ClusterLodCluster),
							 sizeof(ClusterLodCluster),
							 "ClusterLod_Clusters");
		lodNodes_ = table(clusterLod_.nodes.data(),
						  clusterLod_.nodes.size() * sizeof(ClusterLodNode),
						  sizeof(ClusterLodNode),
						  "ClusterLod_Nodes");
		lodInstances_ = table(gpuInstances.data(),
							  gpuInstances.size() * sizeof(ClusterLodInstance),
							  sizeof(ClusterLodInstance),
							  "ClusterLod_Instances");
		lodTasks_ = table(tasks.data(), tasks.size() * sizeof(uint32_t), 2 * sizeof(uint32_t), "ClusterLod_Tasks");

		auto work = [&](uint64_t count, uint32_t stride, const char *name)
		{
			BufferDesc desc = {};
			desc.sizeInBytes = std::max<uint64_t>(count, 1) * stride;
			desc.structureByteStride = stride;
			desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
			desc.debugName = name;
			return renderContext_->CreateBuffer(desc, ResourceViewType::UnorderedAccess);
		};
		lodPairs_ = work(maxPairs, 2 * sizeof(uint32_t), "ClusterLod_Pairs");
		lodSelected_ = work(lodMaxSelected_, 4 * sizeof(uint32_t), "ClusterLod_Selected");
		lodStates_ = work(4ull * n, sizeof(uint32_t), "ClusterLod_States");
		lodReferences_ = work(lodMaxSelected_, sizeof(uint64_t), "ClusterLod_References");
		lodBlasArgs_ = work(n, ClusterBLASArgsSize, "ClusterLod_BlasArgs");
		lodPtlasArgs_ = work(n, kPtlasUpdateArgsSize, "ClusterLod_PtlasArgs");
		lodScratch_ = work(AlignUp(std::max<uint64_t>(blasSizes.scratchBytes, 256), 256) / sizeof(uint32_t),
						   sizeof(uint32_t),
						   "ClusterLod_Scratch");

		// Per TLAS set, the cluster BLASes its frames build, and their addresses, which the build writes.
		const uint32_t sets = static_cast<uint32_t>(frameTlases_.size());
		lodBlasBytes_ = 0;
		for (uint32_t s = 0; s < sets; ++s)
		{
			BufferDesc desc = {};
			desc.sizeInBytes = AlignUp(std::max<uint64_t>(blasSizes.resultBytes, ClusterBLASAlignment), 256);
			lodBlasBytes_ += desc.sizeInBytes;
			desc.usageFlags = ResourceUsageFlags::AccelerationStructure;
			desc.debugName = "ClusterLod_Blases";
			lodBlases_.push_back(renderContext_->CreateBuffer(desc, ResourceViewType::ShaderResource));
			lodBlasAddresses_.push_back(work(n, sizeof(uint64_t), "ClusterLod_BlasAddresses"));
		}

		// The one UPDATE_INSTANCE operation, over every LOD instance's arguments, then its count.
		std::vector<std::byte> ops(sizeof(PtlasOperation) + sizeof(uint32_t));
		PtlasOperation op = {};
		op.type = kPtlasUpdateInstance;
		op.argCount = n;
		op.argAddress = renderContext_->GetBufferGPUAddress(lodPtlasArgs_);
		op.argStride = kPtlasUpdateArgsSize;
		const uint32_t opCount = 1;
		std::memcpy(ops.data(), &op, sizeof(op));
		std::memcpy(ops.data() + sizeof(op), &opCount, sizeof(opCount));
		lodPtlasOps_ = table(ops.data(), ops.size(), sizeof(uint32_t), "ClusterLod_PtlasOps");

		// The handle table every kernel reads.
		auto index = [&](ResourceHandle handle)
		{
			return handle != InvalidResourceHandle ? renderContext_->GetResourceViewInfo(handle).descriptorIndex
												   : CLUSTER_LOD_NONE;
		};
		uint32_t handles[CLUSTER_LOD_HANDLE_COUNT] = {};
		handles[CLUSTER_LOD_HANDLE_GEOMETRIES] = index(lodGeometries_);
		handles[CLUSTER_LOD_HANDLE_GROUPS] = index(lodGroups_);
		handles[CLUSTER_LOD_HANDLE_CLUSTERS] = index(lodClusters_);
		handles[CLUSTER_LOD_HANDLE_NODES] = index(lodNodes_);
		handles[CLUSTER_LOD_HANDLE_INSTANCES] = index(lodInstances_);
		handles[CLUSTER_LOD_HANDLE_TASKS] = index(lodTasks_);
		handles[CLUSTER_LOD_HANDLE_CLAS] = index(streamer.GetClasTable());
		handles[CLUSTER_LOD_HANDLE_COUNTERS] = index(streamer.GetFeedbackBuffer());
		handles[CLUSTER_LOD_HANDLE_PAIRS] = index(lodPairs_);
		handles[CLUSTER_LOD_HANDLE_SELECTED] = index(lodSelected_);
		handles[CLUSTER_LOD_HANDLE_STATES] = index(lodStates_);
		handles[CLUSTER_LOD_HANDLE_REFERENCES] = index(lodReferences_);
		handles[CLUSTER_LOD_HANDLE_BLAS_ARGS] = index(lodBlasArgs_);
		handles[CLUSTER_LOD_HANDLE_PTLAS_ARGS] = index(lodPtlasArgs_);
		handles[CLUSTER_LOD_HANDLE_FEEDBACK] = index(streamer.GetFeedbackBuffer());
		handles[CLUSTER_LOD_HANDLE_TRANSFORMS] = index(dynamicTransforms_);
		handles[CLUSTER_LOD_HANDLE_WRITES] = movers > 0 ? index(ptlasWrites_) : CLUSTER_LOD_NONE;
		handles[CLUSTER_LOD_VALUE_MAX_PAIRS] = maxPairs;
		handles[CLUSTER_LOD_VALUE_MAX_SELECTED] = lodMaxSelected_;
		handles[CLUSTER_LOD_VALUE_MOVER_COUNT] = ptlasMoverCount_;
		handles[CLUSTER_LOD_VALUE_MOVER_REGIONS] = ptlasRegionCount_;
		const uint64_t references = renderContext_->GetBufferGPUAddress(lodReferences_);
		handles[CLUSTER_LOD_VALUE_REFERENCES_LOW] = static_cast<uint32_t>(references);
		handles[CLUSTER_LOD_VALUE_REFERENCES_HIGH] = static_cast<uint32_t>(references >> 32);
		handles[CLUSTER_LOD_VALUE_MAX_PER_BLAS] = lodMaxPerBlas_;
		lodHandles_ = table(handles, sizeof(handles), sizeof(uint32_t), "ClusterLod_Handles");
		renderContext_->EndUpload(batch);
	}
	catch (const std::exception &e)
	{
		// The partitioned TLASes point the LOD instances at their coarsest BLASes, which stay as they are.
		DestroyClusterLodState();
		logw("GPUScene: cluster LOD buffers refused ({}); the LOD instances stay at their coarsest", e.what());
		return;
	}

	lodActive_ = true;
	logi("GPUScene: {} cluster LOD instance(s) of {} geometries, {} walk(s), up to {} clusters a frame ({} per BLAS), "
		 "{:.1f} MB of cluster BLASes over {} frame(s) in flight",
		 n,
		 clusterLod_.geometries.size(),
		 lodTaskCount_,
		 lodMaxSelected_,
		 lodMaxPerBlas_,
		 lodBlasBytes_ / kMegabyte,
		 lodBlases_.size());
}

void RenderGPUScene::DestroyClusterLodState()
{
	for (ResourceHandle *buffer: { &lodHandles_,
								   &lodGeometries_,
								   &lodGroups_,
								   &lodClusters_,
								   &lodNodes_,
								   &lodInstances_,
								   &lodTasks_,
								   &lodPairs_,
								   &lodSelected_,
								   &lodStates_,
								   &lodReferences_,
								   &lodBlasArgs_,
								   &lodPtlasArgs_,
								   &lodPtlasOps_,
								   &lodScratch_ })
	{
		if (*buffer != InvalidResourceHandle)
		{
			renderContext_->DestroyResource(*buffer);
			*buffer = InvalidResourceHandle;
		}
	}
	for (std::vector<ResourceHandle> *list: { &lodBlases_, &lodBlasAddresses_ })
	{
		for (ResourceHandle buffer: *list)
		{
			renderContext_->DestroyResource(buffer);
		}
		list->clear();
	}
	lodActive_ = false;
	lodInstanceCount_ = 0;
	lodTaskCount_ = 0;
	lodMaxSelected_ = 0;
	lodMaxPerBlas_ = 0;
	lodBlasLimits_ = {};
	lodBlasBytes_ = 0;
}

void RenderGPUScene::AddClusterLodPasses(FrameGraph &frame)
{
	GeometryStreamer &streamer = *geometryStreamer_;
	const GeometryStreamer::FrameWork work = streamer.PrepareFrame();
	const ResourceHandle blases = lodBlases_[tlasFrame_];
	const ResourceHandle blasAddresses = lodBlasAddresses_[tlasFrame_];
	const ResourceHandle feedback = streamer.GetFeedbackBuffer(); // the counters, then the groups' feedback
	const ResourceHandle clas = streamer.GetClasTable();
	const ResourceHandle pool = streamer.GetPool();

	ClusterLodConstants constants = {};
	constants.cameraPosition = lodCamera_;
	constants.errorScale = lodErrorScale_;
	constants.minDistance = lodMinDistance_;
	constants.instanceCount = lodInstanceCount_;
	constants.taskCount = lodTaskCount_;
	constants.handlesHandle = frame.DescriptorIndex(lodHandles_);
	constants.blasAddressesHandle = frame.DescriptorIndex(blasAddresses);
	constants.residencyHandle = work.changeCount > 0 ? frame.DescriptorIndex(work.changes) : 0;
	constants.residencyCount = work.changeCount;
	constants.groupCount = static_cast<uint32_t>(clusterLod_.groups.size());

	// Every pass is there every frame, dispatching nothing when it has nothing to do, so that the graph stays the same.
	auto dispatch = [this, constants](LodKernel kernel, uint32_t groups)
	{
		return [pipeline = lodPipelines_[kernel], constants, groups](rg::PassContext &ctx)
		{
			if (groups == 0)
			{
				return;
			}
			ctx.rc.SetComputePipeline(pipeline);
			ctx.rc.SetCompute32BitConstants(&constants, sizeof(constants) / sizeof(uint32_t));
			ctx.rc.Dispatch(groups, 1, 1);
		};
	};
	const rg::Access rw = rg::Access::ComputeShaderReadWrite;
	const bool transforms = dynamicTransforms_ != InvalidResourceHandle;
	const bool writes = ptlasWrites_ != InvalidResourceHandle && ptlasMoverCount_ > 0;

	rg::Pass clear = rg::Pass::Compute("ClusterLod/Clear");
	frame.UseBuffer(clear, feedback, "ClusterLod_Feedback", rw);
	frame.UseBuffer(clear, lodStates_, "ClusterLod_States", rw);
	const uint32_t clearCount = std::max({ CLUSTER_LOD_COUNTER_COUNT, constants.groupCount, lodInstanceCount_ });
	frame.AddPass(std::move(clear.Executes(dispatch(kLodClear, GroupsFor(clearCount)))));

	// This frame's loads and evictions into the CLAS table; the loads' CLASes are built before anything reads them.
	rg::Pass residency = rg::Pass::Compute("ClusterLod/Residency");
	frame.UseBuffer(residency, clas, "ClusterLod_ClasTable", rw);
	frame.AddPass(std::move(residency.Executes(dispatch(kLodApplyResidency, GroupsFor(work.changeCount)))));

	rg::Pass buildClas = rg::Pass::Compute("ClusterLod/Build CLASes");
	frame.UseBuffer(buildClas, pool, "ClusterLod_ClasPool", rg::Access::AccelerationStructureBuildWrite);
	frame.UseBuffer(buildClas,
					streamer.GetScratch(),
					"ClusterLod_ClasScratch",
					rg::Access::AccelerationStructureScratch);
	frame.AddPass(std::move(buildClas.Executes(
			[work](rg::PassContext &ctx)
			{
				if (work.limits.maxArgCount > 0)
				{
					ctx.rc.BuildClustersFromTriangles(work.limits,
													  ClusterOperationMode::ExplicitDestinations,
													  work.batch);
				}
			})));

	rg::Pass traverse = rg::Pass::Compute("ClusterLod/Traverse");
	frame.UseBuffer(traverse, clas, "ClusterLod_ClasTable", rw);
	frame.UseBuffer(traverse, feedback, "ClusterLod_Feedback", rw);
	frame.UseBuffer(traverse, lodPairs_, "ClusterLod_Pairs", rw);
	frame.UseBuffer(traverse, lodStates_, "ClusterLod_States", rw);
	if (transforms)
	{
		frame.UseBuffer(traverse, dynamicTransforms_, "Scene_DynamicTransforms", rg::Access::ComputeShaderRead);
	}
	frame.AddPass(std::move(traverse.Executes(dispatch(kLodTraverse, GroupsFor(lodTaskCount_)))));

	rg::Pass select = rg::Pass::Compute("ClusterLod/Select");
	frame.UseBuffer(select, clas, "ClusterLod_ClasTable", rw);
	frame.UseBuffer(select, feedback, "ClusterLod_Feedback", rw);
	frame.UseBuffer(select, lodPairs_, "ClusterLod_Pairs", rw);
	frame.UseBuffer(select, lodSelected_, "ClusterLod_Selected", rw);
	frame.UseBuffer(select, lodStates_, "ClusterLod_States", rw);
	if (transforms)
	{
		frame.UseBuffer(select, dynamicTransforms_, "Scene_DynamicTransforms", rg::Access::ComputeShaderRead);
	}
	frame.AddPass(std::move(select.Executes(dispatch(kLodSelectClusters, CLUSTER_LOD_SELECT_GROUPS))));

	rg::Pass allocate = rg::Pass::Compute("ClusterLod/Allocate BLASes");
	frame.UseBuffer(allocate, feedback, "ClusterLod_Feedback", rw);
	frame.UseBuffer(allocate, lodStates_, "ClusterLod_States", rw);
	frame.UseBuffer(allocate, lodBlasArgs_, "ClusterLod_BlasArgs", rw);
	frame.AddPass(std::move(allocate.Executes(dispatch(kLodAllocateBlases, GroupsFor(lodInstanceCount_)))));

	rg::Pass scatter = rg::Pass::Compute("ClusterLod/Scatter references");
	frame.UseBuffer(scatter, clas, "ClusterLod_ClasTable", rw);
	frame.UseBuffer(scatter, feedback, "ClusterLod_Feedback", rw);
	frame.UseBuffer(scatter, lodSelected_, "ClusterLod_Selected", rw);
	frame.UseBuffer(scatter, lodStates_, "ClusterLod_States", rw);
	frame.UseBuffer(scatter, lodReferences_, "ClusterLod_References", rw);
	frame.AddPass(std::move(scatter.Executes(dispatch(kLodScatterReferences, CLUSTER_LOD_SELECT_GROUPS))));

	// The instances' BLASes, as many as AllocateBlases counted (the counters' third uint), wherever the build puts
	// them in this set's buffer; it writes their addresses.
	rg::Pass buildBlas = rg::Pass::Compute("ClusterLod/Build BLASes");
	const rg::Access input = rg::Access::AccelerationStructureBuildInput;
	frame.UseBuffer(buildBlas, lodBlasArgs_, "ClusterLod_BlasArgs", input);
	frame.UseBuffer(buildBlas, feedback, "ClusterLod_Feedback", input);
	frame.UseBuffer(buildBlas, lodReferences_, "ClusterLod_References", input);
	frame.UseBuffer(buildBlas, pool, "ClusterLod_ClasPool", rg::Access::AccelerationStructureBuildRead);
	frame.UseBuffer(buildBlas, blases, "ClusterLod_Blases", rg::Access::AccelerationStructureBuildWrite);
	frame.UseBuffer(buildBlas, blasAddresses, "ClusterLod_BlasAddresses", rg::Access::AccelerationStructureScratch);
	frame.UseBuffer(buildBlas, lodScratch_, "ClusterLod_BlasScratch", rg::Access::AccelerationStructureScratch);
	ClusterOperationBatch blasBatch;
	blasBatch.args = { lodBlasArgs_, 0, ClusterBLASArgsSize };
	blasBatch.argCount = { feedback, CLUSTER_LOD_COUNTER_BLASES * sizeof(uint32_t), sizeof(uint32_t) };
	blasBatch.resultData = { blases, 0, 0 };
	blasBatch.resultAddresses = { blasAddresses, 0, sizeof(uint64_t) };
	blasBatch.scratch = { lodScratch_, 0, 0 };
	const ClusterBLASLimits limits = lodBlasLimits_;
	frame.AddPass(std::move(buildBlas.Executes(
			[limits, blasBatch](rg::PassContext &ctx)
			{ ctx.rc.BuildClusterBLASes(limits, ClusterOperationMode::ImplicitDestinations, blasBatch); })));

	// The instance updates, and the moving LOD instances' BLAS and bounds in their writes, after this pose's
	// transforms.
	rg::Pass instances = rg::Pass::Compute("ClusterLod/Write instances");
	frame.UseBuffer(instances, lodStates_, "ClusterLod_States", rw);
	frame.UseBuffer(instances, lodPtlasArgs_, "ClusterLod_PtlasArgs", rw);
	frame.UseBuffer(instances, blasAddresses, "ClusterLod_BlasAddresses", rw);
	if (writes)
	{
		frame.UseBuffer(instances, ptlasWrites_, "Scene_PTLASWrites", rw);
	}
	frame.AddPass(std::move(instances.Executes(dispatch(kLodWriteInstances, GroupsFor(lodInstanceCount_)))));
}

void RenderGPUScene::UseClusterLodUpdate(rg::Pass &pass, FrameGraph &frame) const
{
	const rg::Access input = rg::Access::AccelerationStructureBuildInput;
	const rg::Access blas = rg::Access::AccelerationStructureBuildRead;
	frame.UseBuffer(pass, lodPtlasArgs_, "ClusterLod_PtlasArgs", input);
	frame.UseBuffer(pass, lodPtlasOps_, "ClusterLod_PtlasOps", input);
	frame.UseBuffer(pass, lodBlases_[tlasFrame_], "ClusterLod_Blases", blas);
	frame.UseBuffer(pass, geometryStreamer_->GetCoarsestBlases(), "ClusterLod_CoarsestBlases", blas);
	frame.UseBuffer(pass, geometryStreamer_->GetPool(), "ClusterLod_ClasPool", blas);
}

void RenderGPUScene::ApplyClusterLodUpdate(RenderContext &rc, const AccelerationStructureHandle (&tlases)[3]) const
{
	const BufferAddress count = { lodPtlasOps_, sizeof(PtlasOperation), sizeof(uint32_t) };
	const BufferAddress ops = { lodPtlasOps_, 0, sizeof(PtlasOperation) };
	for (AccelerationStructureHandle tlas: tlases)
	{
		if (tlas != InvalidAccelerationStructureHandle)
		{
			rc.UpdatePartitionedTLASFromGPU(tlas, count, ops);
		}
	}
}

void RenderGPUScene::UseClusterLodStructures(rg::Pass &pass, FrameGraph &frame, bool previous, rg::Access access) const
{
	if (!lodClustered_)
	{
		return;
	}
	// The cluster BLASes reference the CLASes, which the traversal reads through them.
	frame.UseBuffer(pass, geometryStreamer_->GetCoarsestBlases(), "ClusterLod_CoarsestBlases", access);
	frame.UseBuffer(pass, geometryStreamer_->GetPool(), "ClusterLod_ClasPool", access);
	if (!lodActive_)
	{
		return;
	}
	
	frame.UseBuffer(pass, lodBlases_[tlasFrame_], "ClusterLod_Blases", access);
	if (previous && PreviousTLASFrame() != tlasFrame_)
	{
		frame.UseBuffer(pass, lodBlases_[PreviousTLASFrame()], "ClusterLod_PreviousBlases", access);
	}
}
