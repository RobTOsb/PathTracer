#include "GeometryStreamer.h"

#include "ClusterLodInterop.h"
#include "Renderer/RenderSettings.h"

#include "fmtlog.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>

namespace
{
	constexpr double kMegabyte = 1024.0 * 1024.0;

	struct ClasBuildArgs
	{
		uint32_t clusterId;
		uint32_t clusterFlags;
		uint16_t triangleCount;
		uint16_t uniqueVertexIndexCount;
		uint32_t baseGeometryIndexAndFlags;
		uint32_t opacityMicromapBaseLocation;
		uint16_t vertexBufferStride;
		uint16_t indexBufferStride;
		uint16_t opacityMicromapIndexBufferStride;
		uint16_t geometryIndexAndFlagsArrayStride;
		uint16_t positionTruncateBitCount;
		uint16_t reservedPadding;
		uint64_t vertexBuffer;
		uint64_t indexBuffer;
		uint64_t geometryIndexAndFlagsArray;
		uint64_t geometryIndexAndFlagsIndexBuffer;
		uint64_t opacityMicromapArray;
		uint64_t opacityMicromapIndexBuffer;
	};
	static_assert(sizeof(ClasBuildArgs) == ClusterTrianglesArgsSize);

	// D3D12_RTAS_OPERATION_BUILD_BLAS_FROM_CLAS_ARGS.
	struct BlasBuildArgs
	{
		uint32_t clasCount;
		uint32_t clasStride;
		uint64_t clasAddresses;
	};
	static_assert(sizeof(BlasBuildArgs) == ClusterBLASArgsSize);

	// D3D12_RTAS_CLUSTERED_GEOMETRY_FLAG_OPAQUE and _NO_DUPLICATE_ANYHIT_INVOCATION, above the geometry index.
	constexpr uint32_t kGeometryOpaque = 0x80000000u;
	constexpr uint32_t kGeometryNoDuplicateAnyHit = 0x40000000u;

	uint64_t AlignUp(uint64_t value, uint64_t alignment)
	{
		return (value + alignment - 1) / alignment * alignment;
	}

	float AsFloat(uint32_t bits)
	{
		float f;
		std::memcpy(&f, &bits, sizeof(f));
		return f;
	}
} // namespace

GeometryStreamer::GeometryStreamer(RenderContext *renderContext) : rc_(renderContext) {}

GeometryStreamer::~GeometryStreamer()
{
	Stop();
}

void GeometryStreamer::Stop()
{
	auto destroy = [&](ResourceHandle &handle)
	{
		if (handle != InvalidResourceHandle)
		{
			rc_->DestroyResource(handle);
			handle = InvalidResourceHandle;
		}
	};
	destroy(pool_);
	destroy(clasTable_);
	destroy(feedback_);
	destroy(scratch_);
	destroy(coarsestBlases_);
	for (ResourceHandle &handle: startUploads_)
	{
		destroy(handle);
	}
	for (ResourceHandle &handle: uploads_)
	{
		destroy(handle);
	}
	for (Readback &readback: readbacks_)
	{
		destroy(readback.buffer);
	}
	startUploads_.clear();
	uploads_.clear();
	readbacks_.clear();
	tables_ = nullptr;
	geometries_.clear();
	groups_.clear();
	clusterSlots_.clear();
	freeSlots_.clear();
	quarantine_.clear();
	coarsestBlasAddresses_.clear();
	changes_.clear();
	buildArgs_.clear();
	buildDestinations_.clear();
	asked_.clear();
	residentGroups_ = 0;
	residentClusters_ = 0;
	coarsestClusters_ = 0;
	newestFeedback_ = 0;
}

void GeometryStreamer::Start(const ClusterLod::Tables &tables,
							 std::span<const Geometry> geometries,
							 ResourceHandle vertexBuffer,
							 uint32_t vertexStride,
							 ResourceHandle indexBuffer,
							 const GeometryStreamingSettings &settings)
{
	Stop();
	if (!rc_->SupportsClusterAccelerationStructures())
	{
		throw std::runtime_error("the device has no cluster acceleration structures");
	}
	if (tables.Empty() || geometries.size() != tables.geometries.size())
	{
		throw std::runtime_error("no cluster LOD geometry");
	}

	const auto start = std::chrono::steady_clock::now();
	tables_ = &tables;
	try
	{
		StartStreaming(geometries, vertexBuffer, vertexStride, indexBuffer, settings);
	}
	catch (...)
	{
		Stop();
		throw;
	}
	logi("Cluster LOD: streaming {} geometries ({} groups, {} clusters): {} slots of {} bytes ({:.0f} MB) with {} "
		 "coarsest clusters, {:.1f} MB of coarsest BLASes, set up in {:.1f} ms",
		 tables.geometries.size(),
		 tables.groups.size(),
		 tables.clusters.size(),
		 slotCount_,
		 slotBytes_,
		 slotCount_ * slotBytes_ / kMegabyte,
		 coarsestClusters_,
		 coarsestBytes_ / kMegabyte,
		 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
}

void GeometryStreamer::StartStreaming(std::span<const Geometry> geometries,
									  ResourceHandle vertexBuffer,
									  uint32_t vertexStride,
									  ResourceHandle indexBuffer,
									  const GeometryStreamingSettings &settings)
{
	const ClusterLod::Tables &tables = *tables_;
	geometries_.assign(geometries.begin(), geometries.end());
	vertexBuffer_ = vertexBuffer;
	indexBuffer_ = indexBuffer;
	vertexStride_ = vertexStride;
	vertexAddress_ = rc_->GetBufferGPUAddress(vertexBuffer);
	indexAddress_ = rc_->GetBufferGPUAddress(indexBuffer);
	maxGeometryIndex_ = 0;
	for (const ClusterLodGeometry &geometry: tables.geometries)
	{
		maxGeometryIndex_ = std::max(maxGeometryIndex_, geometry.clusterCount - 1);
	}
	maxBuilds_ = static_cast<uint32_t>(std::clamp(settings.maxBuildsPerFrame, 64, 65536));

	// Every slot fits the largest cluster.
	ClusterTrianglesLimits one;
	one.maxArgCount = 1;
	one.maxGeometryIndex = maxGeometryIndex_;
	one.maxTrianglesPerCluster = CLUSTER_LOD_MAX_TRIANGLES;
	one.maxVerticesPerCluster = CLUSTER_LOD_MAX_VERTICES;
	one.maxTotalTriangles = CLUSTER_LOD_MAX_TRIANGLES;
	one.maxTotalVertices = CLUSTER_LOD_MAX_VERTICES;
	slotBytes_ = AlignUp(rc_->GetClusterTrianglesSizes(one, ClusterOperationMode::ExplicitDestinations).resultBytes,
						 ClusterAccelerationStructureAlignment);
	if (slotBytes_ == 0)
	{
		throw std::runtime_error("the device gave no CLAS size");
	}

	// The coarsest groups' clusters, per geometry, which take the pool's first slots.
	groups_.assign(tables.groups.size(), Group{});
	clusterSlots_.assign(tables.clusters.size(), kNoSlot);
	std::vector<std::vector<uint32_t>> terminalClusters(tables.geometries.size());
	uint32_t terminalCount = 0;
	uint32_t maxTerminal = 0;
	for (uint32_t g = 0; g < groups_.size(); ++g)
	{
		const ClusterLodGroup &group = tables.groups[g];
		if (!ClusterLod::IsTerminal(group))
		{
			continue;
		}
		groups_[g].terminal = true;
		groups_[g].resident = true;
		std::vector<uint32_t> &list = terminalClusters[tables.groupInfos[g].geometry];
		for (uint32_t c = 0; c < group.clusterCount; ++c)
		{
			list.push_back(group.firstCluster + c);
		}
		terminalCount += group.clusterCount;
		++residentGroups_;
	}
	for (const std::vector<uint32_t> &list: terminalClusters)
	{
		maxTerminal = std::max(maxTerminal, static_cast<uint32_t>(list.size()));
	}

	const uint64_t poolBytes = static_cast<uint64_t>(std::max(settings.poolMB, 1)) * 1024 * 1024;
	slotCount_ = static_cast<uint32_t>(
			std::min<uint64_t>(std::max<uint64_t>(poolBytes / slotBytes_, terminalCount + maxBuilds_), UINT32_MAX / 2));
	if (slotCount_ * slotBytes_ > poolBytes)
	{
		logw("Cluster LOD: the coarsest clusters need {:.0f} MB of CLASes, more than the {} MB pool; it grows to fit",
			 terminalCount * slotBytes_ / kMegabyte,
			 settings.poolMB);
	}

	// The scratch fits a frame's CLAS builds, Start's chunks of them and the coarsest BLAS builds.
	ClusterTrianglesLimits batchLimits = one;
	batchLimits.maxArgCount = maxBuilds_;
	batchLimits.maxTotalTriangles = maxBuilds_ * CLUSTER_LOD_MAX_TRIANGLES;
	batchLimits.maxTotalVertices = maxBuilds_ * CLUSTER_LOD_MAX_VERTICES;
	const uint64_t clasScratch =
			rc_->GetClusterTrianglesSizes(batchLimits, ClusterOperationMode::ExplicitDestinations).scratchBytes;
	ClusterBLASLimits coarsestLimits;
	coarsestLimits.maxArgCount = static_cast<uint32_t>(tables.geometries.size());
	coarsestLimits.maxTotalClusters = terminalCount;
	coarsestLimits.maxClustersPerArg = maxTerminal;
	const uint64_t blasScratch =
			rc_->GetClusterBLASSizes(coarsestLimits, ClusterOperationMode::ExplicitDestinations).scratchBytes;
	coarsestBlasAddresses_.resize(tables.geometries.size());
	std::vector<uint64_t> coarsestOffsets(tables.geometries.size());
	uint64_t coarsestBytes = 0;
	for (size_t i = 0; i < tables.geometries.size(); ++i)
	{
		ClusterBLASLimits limits;
		limits.maxArgCount = 1;
		limits.maxTotalClusters = static_cast<uint32_t>(terminalClusters[i].size());
		limits.maxClustersPerArg = limits.maxTotalClusters;
		coarsestOffsets[i] = coarsestBytes;
		coarsestBytes +=
				AlignUp(rc_->GetClusterBLASSizes(limits, ClusterOperationMode::ExplicitDestinations).resultBytes,
						ClusterBLASAlignment);
	}

	BufferDesc desc;
	desc.sizeInBytes = static_cast<uint64_t>(slotCount_) * slotBytes_;
	desc.usageFlags = ResourceUsageFlags::AccelerationStructure;
	desc.debugName = "ClusterLod_ClasPool";
	pool_ = rc_->CreateBuffer(desc, ResourceViewType::ShaderResource);
	poolAddress_ = rc_->GetBufferGPUAddress(pool_);

	desc = {};
	desc.sizeInBytes = std::max<uint64_t>(coarsestBytes, ClusterBLASAlignment);
	desc.usageFlags = ResourceUsageFlags::AccelerationStructure;
	desc.debugName = "ClusterLod_CoarsestBlases";
	coarsestBlases_ = rc_->CreateBuffer(desc, ResourceViewType::ShaderResource);
	const uint64_t coarsestAddress = rc_->GetBufferGPUAddress(coarsestBlases_);
	for (size_t i = 0; i < coarsestOffsets.size(); ++i)
	{
		coarsestBlasAddresses_[i] = coarsestAddress + coarsestOffsets[i];
	}

	desc = {};
	desc.sizeInBytes = AlignUp(std::max<uint64_t>({ clasScratch, blasScratch, 256 }), 256);
	desc.structureByteStride = sizeof(uint32_t); // a stride of 0 would ask for a typed view, which has no format
	desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	desc.debugName = "ClusterLod_Scratch";
	scratch_ = rc_->CreateBuffer(desc, ResourceViewType::UnorderedAccess);

	feedbackBytes_ = (CLUSTER_LOD_COUNTER_COUNT + 2ull * tables.groups.size()) * sizeof(uint32_t);
	desc = {};
	desc.sizeInBytes = feedbackBytes_;
	desc.structureByteStride = sizeof(uint32_t);
	desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	desc.debugName = "ClusterLod_Feedback";
	feedback_ = rc_->CreateBuffer(desc, ResourceViewType::UnorderedAccess);
	const uint32_t readbackCount = rc_->GetFramesInFlight() + 1;
	readbacks_.resize(readbackCount);
	for (Readback &readback: readbacks_)
	{
		BufferDesc readbackDesc;
		readbackDesc.sizeInBytes = feedbackBytes_;
		readbackDesc.debugName = "ClusterLod_FeedbackReadback";
		readback.buffer = rc_->CreateReadbackBuffer(readbackDesc);
	}

	// Every frame's changes and builds, in its own upload buffer.
	const uint64_t changeBytes = AlignUp((maxBuilds_ + kMaxEvictedClustersPerFrame) * 16ull, 256);
	uploadBytes_ = changeBytes + AlignUp(maxBuilds_ * static_cast<uint64_t>(ClusterTrianglesArgsSize), 256) +
				   maxBuilds_ * sizeof(uint64_t);
	uploads_.resize(rc_->GetFramesInFlight(), InvalidResourceHandle);
	for (ResourceHandle &upload: uploads_)
	{
		BufferDesc uploadDesc;
		uploadDesc.sizeInBytes = uploadBytes_;
		uploadDesc.structureByteStride = 16;
		uploadDesc.debugName = "ClusterLod_Upload";
		upload = rc_->CreateUploadBuffer(uploadDesc, ResourceViewType::ShaderResource);
	}

	// The coarsest clusters into the first slots, and so into the CLAS table from the start.
	std::vector<uint32_t> terminalOrder;
	terminalOrder.reserve(terminalCount);
	for (const std::vector<uint32_t> &list: terminalClusters)
	{
		terminalOrder.insert(terminalOrder.end(), list.begin(), list.end());
	}
	std::vector<uint64_t> clasAddresses(tables.clusters.size(), 0);
	for (uint32_t s = 0; s < terminalOrder.size(); ++s)
	{
		clusterSlots_[terminalOrder[s]] = s;
		clasAddresses[terminalOrder[s]] = SlotAddress(s);
	}
	residentClusters_ = terminalCount;
	coarsestClusters_ = terminalCount;
	freeSlots_.clear();
	for (uint32_t s = slotCount_; s-- > terminalCount;)
	{
		freeSlots_.push_back(s); // taken from the back, lowest first
	}
	{
		const UploadBatchHandle batch = rc_->BeginUpload();
		desc = {};
		desc.sizeInBytes = clasAddresses.size() * sizeof(uint64_t);
		desc.structureByteStride = sizeof(uint64_t);
		desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
		desc.debugName = "ClusterLod_ClasTable";
		clasTable_ = rc_->CreateBuffer(desc, ResourceViewType::UnorderedAccess, clasAddresses.data(), batch);
		rc_->EndUpload(batch);
	}

	// Their CLASes, in chunks a frame's scratch fits.
	auto makeUpload = [&](const void *data, uint64_t bytes, const char *name)
	{
		BufferDesc uploadDesc;
		uploadDesc.sizeInBytes = std::max<uint64_t>(bytes, 16);
		uploadDesc.structureByteStride = sizeof(uint32_t); // every upload here is whole uints
		uploadDesc.debugName = name;
		const ResourceHandle upload = rc_->CreateUploadBuffer(uploadDesc, ResourceViewType::ShaderResource);
		rc_->UpdateUploadBuffer(upload, data, 0, bytes);
		startUploads_.push_back(upload);
		return upload;
	};
	// Everything the builds read is made first, so that a refusal leaves nothing recorded.
	struct Chunk
	{
		ClusterTrianglesLimits limits;
		ClusterOperationBatch batch;
	};

	std::vector<Chunk> chunks;
	for (uint32_t first = 0; first < terminalOrder.size(); first += maxBuilds_)
	{
		const uint32_t count = std::min<uint32_t>(maxBuilds_, static_cast<uint32_t>(terminalOrder.size()) - first);
		std::vector<std::byte> args;
		std::vector<uint64_t> destinations;
		buildTriangles_ = 0;
		buildVertices_ = 0;
		for (uint32_t k = 0; k < count; ++k)
		{
			AddBuild(terminalOrder[first + k], first + k, args, destinations);
		}
		Chunk chunk;
		const ResourceHandle argsUpload = makeUpload(args.data(), args.size(), "ClusterLod_StartClasArgs");
		const ResourceHandle destinationUpload = makeUpload(destinations.data(),
															destinations.size() * sizeof(uint64_t),
															"ClusterLod_StartClasDestinations");
		chunk.limits = one;
		chunk.limits.maxArgCount = count;
		chunk.limits.maxTotalTriangles = buildTriangles_;
		chunk.limits.maxTotalVertices = buildVertices_;
		chunk.batch.args = { argsUpload, 0, ClusterTrianglesArgsSize };
		chunk.batch.resultAddresses = { destinationUpload, 0, sizeof(uint64_t) };
		chunk.batch.scratch = { scratch_, 0, 0 };
		chunks.push_back(chunk);
	}
	buildTriangles_ = 0;
	buildVertices_ = 0;

	// Each geometry's coarsest BLAS, from its coarsest clusters, which together cover it.
	ClusterOperationBatch coarsestBatch;
	{
		std::vector<uint64_t> references(terminalOrder.size());
		for (uint32_t s = 0; s < terminalOrder.size(); ++s)
		{
			references[s] = SlotAddress(s);
		}
		const ResourceHandle referencesUpload =
				makeUpload(references.data(), references.size() * sizeof(uint64_t), "ClusterLod_StartBlasReferences");
		const uint64_t referencesAddress = rc_->GetBufferGPUAddress(referencesUpload);
		std::vector<BlasBuildArgs> args(tables.geometries.size());
		uint64_t first = 0;
		for (size_t i = 0; i < args.size(); ++i)
		{
			args[i].clasCount = static_cast<uint32_t>(terminalClusters[i].size());
			args[i].clasStride = sizeof(uint64_t);
			args[i].clasAddresses = referencesAddress + first * sizeof(uint64_t);
			first += terminalClusters[i].size();
		}
		const ResourceHandle argsUpload =
				makeUpload(args.data(), args.size() * sizeof(BlasBuildArgs), "ClusterLod_StartBlasArgs");
		const ResourceHandle destinationUpload = makeUpload(coarsestBlasAddresses_.data(),
															coarsestBlasAddresses_.size() * sizeof(uint64_t),
															"ClusterLod_StartBlasDestinations");
		coarsestBatch.args = { argsUpload, 0, ClusterBLASArgsSize };
		coarsestBatch.resultAddresses = { destinationUpload, 0, sizeof(uint64_t) };
		coarsestBatch.scratch = { scratch_, 0, 0 };
	}

	for (const Chunk &chunk: chunks)
	{
		rc_->BuildClustersFromTriangles(chunk.limits, ClusterOperationMode::ExplicitDestinations, chunk.batch);
		// Orders the next chunk's use of the scratch, and the BLAS builds' reads, after it.
		rc_->UAVBarrierForAccelerationStructures();
	}
	rc_->BuildClusterBLASes(coarsestLimits, ClusterOperationMode::ExplicitDestinations, coarsestBatch);
	rc_->UAVBarrierForAccelerationStructures();
	coarsestBytes_ = coarsestBytes;
	frame_ = rc_->GetCurrentFrame();
}

void GeometryStreamer::AddBuild(uint32_t cluster,
								uint32_t slot,
								std::vector<std::byte> &args,
								std::vector<uint64_t> &destinations)
{
	const ClusterLod::Tables &tables = *tables_;
	const ClusterLod::ClusterInfo &info = tables.clusterInfos[cluster];
	const uint32_t geometryIndex = tables.groupInfos[tables.clusters[cluster].group].geometry;
	const Geometry &geometry = geometries_[geometryIndex];

	ClasBuildArgs build = {};
	build.clusterId = cluster;
	build.triangleCount = info.triangleCount;
	build.uniqueVertexIndexCount = info.vertexCount;
	// The cluster's index within its geometry, which the hit shaders add to the instance's first cluster row.
	build.baseGeometryIndexAndFlags = (cluster - tables.geometries[geometryIndex].firstCluster) |
									  (geometry.opaque ? kGeometryOpaque : 0u) |
									  (geometry.noDuplicateAnyHit ? kGeometryNoDuplicateAnyHit : 0u);
	build.vertexBufferStride = static_cast<uint16_t>(vertexStride_);
	build.indexBufferStride = sizeof(uint32_t);
	// The position is the first member of each vertex; the indices are the primitive's own, from its first vertex.
	build.vertexBuffer = vertexAddress_ + static_cast<uint64_t>(geometry.vertexOffset) * vertexStride_;
	build.indexBuffer = indexAddress_ + static_cast<uint64_t>(info.indexOffset) * sizeof(uint32_t);

	const size_t at = args.size();
	args.resize(at + sizeof(build));
	std::memcpy(args.data() + at, &build, sizeof(build));
	destinations.push_back(SlotAddress(slot));
	buildTriangles_ += info.triangleCount;
	buildVertices_ += info.vertexCount;
}

ResourceHandle GeometryStreamer::BeginReadback()
{
	const uint64_t frame = rc_->GetCurrentFrame();
	Readback &readback = readbacks_[frame % readbacks_.size()];
	readback.state = Readback::Recorded;
	readback.frame = frame;
	return readback.buffer;
}

void GeometryStreamer::ReleaseQuarantine()
{
	std::erase_if(quarantine_,
				  [&](const Quarantined &q)
				  {
					  if (q.frame > frame_)
					  {
						  return false;
					  }
					  freeSlots_.push_back(q.slot);
					  return true;
				  });
}

void GeometryStreamer::ReadFeedback(GeometryStreamingSettings &settings)
{
	for (Readback &readback: readbacks_)
	{
		if (readback.state == Readback::Recorded)
		{
			readback.done = rc_->GetLastSyncPoint(QueueType::Graphics);
			readback.state = Readback::Submitted;
		}
	}

	std::vector<Readback *> ready;
	for (Readback &readback: readbacks_)
	{
		if (readback.state == Readback::Submitted && rc_->IsSyncPointComplete(readback.done))
		{
			ready.push_back(&readback);
		}
	}

	std::sort(ready.begin(), ready.end(), [](const Readback *a, const Readback *b) { return a->frame < b->frame; });
	std::vector<uint32_t> values(feedbackBytes_ / sizeof(uint32_t));
	for (Readback *readback: ready)
	{
		rc_->ReadReadbackBuffer(readback->buffer, values.data(), 0, feedbackBytes_);
		ApplyFeedback(values, readback->frame, settings);
		readback->state = Readback::Free;
	}
}

void GeometryStreamer::ApplyFeedback(const std::vector<uint32_t> &values,
									 uint64_t frame,
									 GeometryStreamingSettings &settings)
{
	const ClusterLod::Tables &tables = *tables_;
	settings.pairs = values[CLUSTER_LOD_COUNTER_PAIRS];
	settings.selectedClusters = values[CLUSTER_LOD_COUNTER_SELECTED];
	settings.ownBlases = values[CLUSTER_LOD_COUNTER_BLASES];

	// Only the newest feedback's asks count: the older ones were made with less resident.
	asked_.clear();
	const uint32_t *perGroup = values.data() + CLUSTER_LOD_COUNTER_COUNT;
	for (uint32_t g = 0; g < groups_.size(); ++g)
	{
		Group &group = groups_[g];
		const uint32_t flags = perGroup[2 * g];
		if ((flags & CLUSTER_LOD_FEEDBACK_USED) != 0)
		{
			group.lastUsed = std::max(group.lastUsed, frame);
		}

		if ((flags & CLUSTER_LOD_FEEDBACK_SEEN) != 0)
		{
			group.lastSeen = std::max(group.lastSeen, frame);
		}

		const uint32_t asked = perGroup[2 * g + 1];
		group.asked = asked != 0 ? AsFloat(asked) : 0.0f;
		if (asked != 0 && !group.resident)
		{
			asked_.push_back(g);
		}
	}
	// A group in use keeps its parents in use: they are what stands in for it once it goes. A geometry's groups come
	// finest level first, so a parent comes after its children.
	for (uint32_t g = 0; g < groups_.size(); ++g)
	{
		const Group &group = groups_[g];
		if (!group.resident || group.lastUsed < frame)
		{
			continue;
		}

		const ClusterLod::GroupInfo &info = tables.groupInfos[g];
		for (uint32_t k = 0; k < info.parentCount; ++k)
		{
			Group &parent = groups_[tables.parents[info.firstParent + k]];
			parent.lastUsed = std::max(parent.lastUsed, group.lastUsed);
		}
	}
	newestFeedback_ = std::max(newestFeedback_, frame);
}

bool GeometryStreamer::Load(uint32_t g)
{
	const ClusterLod::Tables &tables = *tables_;
	const ClusterLodGroup &group = tables.groups[g];
	if (FreeSlots() < group.clusterCount)
	{
		return false;
	}

	for (uint32_t k = 0; k < group.clusterCount; ++k)
	{
		const uint32_t c = group.firstCluster + k;
		const uint32_t slot = freeSlots_.back();
		freeSlots_.pop_back();
		clusterSlots_[c] = slot;
		AddBuild(c, slot, buildArgs_, buildDestinations_);
		const uint64_t address = SlotAddress(slot);
		changes_.insert(changes_.end(),
						{ c, static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32), 0u });
	}

	Group &state = groups_[g];
	state.resident = true;
	state.lastUsed = frame_; // a grace period until the feedback of a frame that drew it comes back
	const ClusterLod::GroupInfo &info = tables.groupInfos[g];
	for (uint32_t k = 0; k < info.parentCount; ++k)
	{
		++groups_[tables.parents[info.firstParent + k]].residentChildren;
	}

	++residentGroups_;
	residentClusters_ += group.clusterCount;
	++loads_;
	return true;
}

void GeometryStreamer::Evict(uint32_t g)
{
	const ClusterLod::Tables &tables = *tables_;
	const ClusterLodGroup &group = tables.groups[g];
	// Frames still in flight, and the next, which traces the last frame's TLAS, may still use the CLASes.
	const uint64_t reusable = frame_ + rc_->GetFramesInFlight() + 1;
	for (uint32_t k = 0; k < group.clusterCount; ++k)
	{
		const uint32_t c = group.firstCluster + k;
		quarantine_.push_back({ clusterSlots_[c], reusable });
		clusterSlots_[c] = kNoSlot;
		changes_.insert(changes_.end(), { c, 0u, 0u, 0u });
	}

	Group &state = groups_[g];
	state.resident = false;
	state.evictedFrame = frame_;
	const ClusterLod::GroupInfo &info = tables.groupInfos[g];
	for (uint32_t k = 0; k < info.parentCount; ++k)
	{
		--groups_[tables.parents[info.firstParent + k]].residentChildren;
	}
	--residentGroups_;
	residentClusters_ -= group.clusterCount;
	evictedClusters_ += group.clusterCount;
	++evictions_;
}

bool GeometryStreamer::MakeRoom(uint32_t count)
{
	if (FreeSlots() >= count)
	{
		return true;
	}

	const ClusterLod::Tables &tables = *tables_;
	// Once a frame: the groups the newest feedback did not use, least recently used first, and of those the finest
	// first, so that children go before their parents.
	if (roomFrame_ != frame_)
	{
		roomFrame_ = frame_;
		roomCandidates_.clear();
		roomNext_ = 0;
		for (uint32_t g = 0; g < groups_.size(); ++g)
		{
			const Group &group = groups_[g];
			if (group.resident && !group.terminal && group.lastUsed < newestFeedback_)
			{
				roomCandidates_.push_back(g);
			}
		}

		std::sort(roomCandidates_.begin(),
				  roomCandidates_.end(),
				  [&](uint32_t a, uint32_t b)
				  {
					  if (groups_[a].lastUsed != groups_[b].lastUsed)
					  {
						  return groups_[a].lastUsed < groups_[b].lastUsed;
					  }
					  return tables.groups[a].depth < tables.groups[b].depth;
				  });
	}
	// The quarantined slots count as free: they are coming back.
	while (FreeSlots() + quarantine_.size() < count && roomNext_ < roomCandidates_.size())
	{
		const uint32_t g = roomCandidates_[roomNext_];
		if (evictedClusters_ + tables.groups[g].clusterCount > kMaxEvictedClustersPerFrame)
		{
			break;
		}

		++roomNext_;
		if (groups_[g].resident && groups_[g].residentChildren == 0)
		{
			Evict(g);
		}
	}
	// Evicted slots only come back after the quarantine, so a full pool loads again a few frames later.
	return FreeSlots() >= count;
}

void GeometryStreamer::Update(GeometryStreamingSettings &settings)
{
	if (!IsActive())
	{
		return;
	}

	const auto start = std::chrono::steady_clock::now();
	const ClusterLod::Tables &tables = *tables_;
	frame_ = rc_->GetCurrentFrame();
	loads_ = 0;
	evictions_ = 0;
	evictedClusters_ = 0;
	ReleaseQuarantine();
	ReadFeedback(settings);

	// Changes still waiting for a PrepareFrame (a frame that was not recorded) keep this frame's out of its upload.
	if (!settings.freeze && changes_.empty())
	{
		// Unused for evictFrames, or every group on request: back to the coarser groups. Children go first, so a group
		// whose children stay keeps its place too.
		const uint64_t evictFrames = static_cast<uint64_t>(std::max(settings.evictFrames, 0));
		std::vector<uint32_t> stale;
		for (uint32_t g = 0; g < groups_.size(); ++g)
		{
			const Group &group = groups_[g];
			if (group.resident && !group.terminal && (settings.dropAll || frame_ > group.lastUsed + evictFrames))
			{
				stale.push_back(g);
			}
		}

		std::sort(stale.begin(),
				  stale.end(),
				  [&](uint32_t a, uint32_t b)
				  {
					  if (groups_[a].lastUsed != groups_[b].lastUsed)
					  {
						  return groups_[a].lastUsed < groups_[b].lastUsed;
					  }
					  return tables.groups[a].depth < tables.groups[b].depth;
				  });
		bool capped = false;
		for (uint32_t g: stale)
		{
			if (evictedClusters_ + tables.groups[g].clusterCount > kMaxEvictedClustersPerFrame)
			{
				capped = true;
				break;
			}
			if (groups_[g].residentChildren == 0)
			{
				Evict(g);
			}
		}
		// A drop goes on until every group it could take is gone; its loads wait for it.
		settings.dropAll = settings.dropAll && capped;

		// The asks, as groups that can load now: one whose parents are not all resident asks for them instead. Those
		// whose stand-ins the camera saw first, then the most over the threshold.
		struct Candidate
		{
			uint32_t group;
			float asked;
			bool seen;
		};

		std::vector<Candidate> candidates;
		++candidateStamp_;
		candidateMarks_.resize(groups_.size(), 0);
		std::function<void(uint32_t, float, bool)> want = [&](uint32_t g, float asked, bool seen)
		{
			if (groups_[g].resident || groups_[g].evictedFrame == frame_)
			{
				return;
			}
			const ClusterLod::GroupInfo &info = tables.groupInfos[g];
			bool ready = true;
			for (uint32_t k = 0; k < info.parentCount; ++k)
			{
				const uint32_t parent = tables.parents[info.firstParent + k];
				if (!groups_[parent].resident)
				{
					ready = false;
					want(parent, asked, seen);
				}
			}
			if (ready && candidateMarks_[g] != candidateStamp_)
			{
				candidateMarks_[g] = candidateStamp_;
				candidates.push_back({ g, asked, seen });
			}
		};

		const uint64_t seenSince = newestFeedback_ > 2 ? newestFeedback_ - 2 : 0;
		if (!settings.dropAll)
		{
			for (uint32_t g: asked_)
			{
				const ClusterLod::GroupInfo &info = tables.groupInfos[g];
				bool seen = false;
				for (uint32_t k = 0; k < info.parentCount && !seen; ++k)
				{
					seen = groups_[tables.parents[info.firstParent + k]].lastSeen >= seenSince;
				}
				want(g, groups_[g].asked, seen);
			}
		}

		std::sort(candidates.begin(),
				  candidates.end(),
				  [](const Candidate &a, const Candidate &b)
				  {
					  if (a.seen != b.seen)
					  {
						  return a.seen;
					  }
					  return a.asked > b.asked;
				  });

		// Room for this frame's share of them at once, then as many loads as the free slots take. Evicted slots only
		// come back after the quarantine, so a full pool loads what it made room for a few frames later.
		const uint32_t maxBuilds =
				std::min<uint32_t>(maxBuilds_, static_cast<uint32_t>(std::max(settings.maxBuildsPerFrame, 1)));
		uint32_t wanted = 0;
		for (const Candidate &candidate: candidates)
		{
			const uint32_t clusters = tables.groups[candidate.group].clusterCount;
			if (wanted + clusters > maxBuilds)
			{
				break;
			}
			wanted += clusters;
		}

		if (wanted > 0)
		{
			MakeRoom(wanted);
		}

		uint32_t builds = 0;
		for (const Candidate &candidate: candidates)
		{
			const uint32_t clusters = tables.groups[candidate.group].clusterCount;
			if (builds + clusters > maxBuilds || FreeSlots() < clusters || !Load(candidate.group))
			{
				break;
			}
			builds += clusters;
		}
		settings.waitingGroups = static_cast<uint32_t>(candidates.size()) - loads_;
	}

	settings.geometries = static_cast<uint32_t>(tables.geometries.size());
	settings.groups = static_cast<uint32_t>(tables.groups.size());
	settings.clusters = static_cast<uint32_t>(tables.clusters.size());
	settings.residentGroups = residentGroups_;
	settings.residentClusters = residentClusters_;
	settings.coarsestClusters = coarsestClusters_;
	settings.loads = loads_;
	settings.evictions = evictions_;
	settings.poolMBUsed = static_cast<float>(residentClusters_ * slotBytes_ / kMegabyte);
	settings.poolMBTotal = static_cast<float>(slotCount_ * slotBytes_ / kMegabyte);
	settings.updateMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
}

GeometryStreamer::FrameWork GeometryStreamer::PrepareFrame()
{
	FrameWork work;
	if (!IsActive())
	{
		return work;
	}
	const ResourceHandle upload = uploads_[rc_->GetCurrentFrameIndex()];
	const uint64_t changeBytes = AlignUp((maxBuilds_ + kMaxEvictedClustersPerFrame) * 16ull, 256);
	const uint64_t argsOffset = changeBytes;
	const uint64_t destinationsOffset =
			argsOffset + AlignUp(maxBuilds_ * static_cast<uint64_t>(ClusterTrianglesArgsSize), 256);

	work.changes = upload;
	work.changeCount = static_cast<uint32_t>(changes_.size() / 4);
	if (!changes_.empty())
	{
		rc_->UpdateUploadBuffer(upload, changes_.data(), 0, changes_.size() * sizeof(uint32_t));
	}

	const uint32_t builds = static_cast<uint32_t>(buildDestinations_.size());
	if (builds > 0)
	{
		rc_->UpdateUploadBuffer(upload, buildArgs_.data(), argsOffset, buildArgs_.size());
		rc_->UpdateUploadBuffer(upload,
								buildDestinations_.data(),
								destinationsOffset,
								buildDestinations_.size() * sizeof(uint64_t));
		work.limits.maxArgCount = builds;
		work.limits.maxGeometryIndex = maxGeometryIndex_;
		work.limits.maxTrianglesPerCluster = CLUSTER_LOD_MAX_TRIANGLES;
		work.limits.maxVerticesPerCluster = CLUSTER_LOD_MAX_VERTICES;
		work.limits.maxTotalTriangles = buildTriangles_;
		work.limits.maxTotalVertices = buildVertices_;
		work.batch.args = { upload, argsOffset, ClusterTrianglesArgsSize };
		work.batch.resultAddresses = { upload, destinationsOffset, sizeof(uint64_t) };
		work.batch.scratch = { scratch_, 0, 0 };
	}
	
	changes_.clear();
	buildArgs_.clear();
	buildDestinations_.clear();
	buildTriangles_ = 0;
	buildVertices_ = 0;
	return work;
}
