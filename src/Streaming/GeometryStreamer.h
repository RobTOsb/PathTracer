#pragma once

#include "RenderContext.h"
#include "Scene/ClusterLod.h"

#include <cstdint>
#include <span>
#include <vector>

struct GeometryStreamingSettings;

class GeometryStreamer
{
public:
	struct Geometry
	{
		uint32_t vertexOffset = 0; // of its primitive in the vertex buffer
		bool opaque = true;
		bool noDuplicateAnyHit = false;
	};

	// One frame's residency changes and CLAS builds, in this frame's upload buffer.
	struct FrameWork
	{
		ResourceHandle changes = InvalidResourceHandle; // StructuredBuffer<uint4>: cluster, CLAS address (0 = gone)
		uint32_t changeCount = 0;
		ClusterTrianglesLimits limits; // maxArgCount 0 when nothing is built
		ClusterOperationBatch batch;
	};

	explicit GeometryStreamer(RenderContext *renderContext);
	~GeometryStreamer();

	GeometryStreamer(const GeometryStreamer &) = delete;
	GeometryStreamer &operator=(const GeometryStreamer &) = delete;

	// Streams the clusters of tables, which must stay as they are until Stop. Makes the pool and the feedback, and
	// records on the recording list the CLAS builds of every coarsest group and the builds of each geometry's coarsest
	// BLAS, which a barrier must follow before anything reads them. Throws if the device has no cluster acceleration
	// structures, or the memory is refused, before recording anything.
	void Start(const ClusterLod::Tables &tables,
			   std::span<const Geometry> geometries,
			   ResourceHandle vertexBuffer,
			   uint32_t vertexStride,
			   ResourceHandle indexBuffer,
			   const GeometryStreamingSettings &settings);
	// Destroys everything Start made. The GPU must be done with it.
	void Stop();

	bool IsActive() const
	{
		return tables_ != nullptr;
	}

	// The pre-render step: reads the feedback the GPU has finished, then evicts and chooses this frame's loads. Never
	// waits. Call before BeginFrame.
	void Update(GeometryStreamingSettings &settings);
	// This frame's changes into its upload buffer, which BeginFrame has waited for. Call while recording.
	FrameWork PrepareFrame();

	// The CLAS slots, an acceleration structure buffer.
	ResourceHandle GetPool() const
	{
		return pool_;
	}
	// Per cluster its CLAS address, 0 while not resident (RWStructuredBuffer<uint2>).
	ResourceHandle GetClasTable() const
	{
		return clasTable_;
	}
	// The selection's counters, then two uints of feedback per group (ClusterLodInterop.h).
	ResourceHandle GetFeedbackBuffer() const
	{
		return feedback_;
	}
	uint64_t GetFeedbackBytes() const
	{
		return feedbackBytes_;
	}
	// The buffer this frame's feedback is copied to, which an Update reads once the GPU is done with it.
	ResourceHandle BeginReadback();
	// Each geometry's BLAS of its coarsest clusters, an acceleration structure buffer.
	ResourceHandle GetCoarsestBlases() const
	{
		return coarsestBlases_;
	}
	uint64_t GetCoarsestBlasAddress(uint32_t geometry) const
	{
		return coarsestBlasAddresses_[geometry];
	}
	ResourceHandle GetScratch() const
	{
		return scratch_;
	}
	uint32_t GetMaxGeometryIndex() const
	{
		return maxGeometryIndex_;
	}

private:
	static constexpr uint32_t kNoSlot = UINT32_MAX;
	static constexpr uint32_t kMaxEvictedClustersPerFrame = 65536;

	struct Group
	{
		bool resident = false;
		bool terminal = false;
		uint32_t residentChildren = 0; // resident groups it is a parent of
		uint64_t lastUsed = 0; // the frame of the last feedback that used it or a resident child
		uint64_t lastSeen = 0; // the frame of the last feedback whose camera rays hit it
		uint64_t evictedFrame = UINT64_MAX; // not loaded again in the frame it went, whose changes would race
		float asked = 0.0f; // the last feedback's ask to load it: how far over the threshold its stand-ins are
	};

	struct Readback
	{
		enum State
		{
			Free,
			Recorded,
			Submitted,
		};
		ResourceHandle buffer = InvalidResourceHandle;
		State state = Free;
		uint64_t frame = 0;
		QueueSyncPoint done;
	};

	void StartStreaming(std::span<const Geometry> geometries,
						ResourceHandle vertexBuffer,
						uint32_t vertexStride,
						ResourceHandle indexBuffer,
						const GeometryStreamingSettings &settings);
	// The CLAS build arguments for a cluster, at a slot of the pool
	// (D3D12_RTAS_OPERATION_BUILD_CLAS_FROM_TRIANGLES_ARGS).
	void AddBuild(uint32_t cluster, uint32_t slot, std::vector<std::byte> &args, std::vector<uint64_t> &destinations);
	uint64_t SlotAddress(uint32_t slot) const
	{
		return poolAddress_ + static_cast<uint64_t>(slot) * slotBytes_;
	}
	void ReadFeedback(GeometryStreamingSettings &settings);
	void ApplyFeedback(const std::vector<uint32_t> &values, uint64_t frame, GeometryStreamingSettings &settings);
	bool Load(uint32_t group);
	void Evict(uint32_t group);
	// Evicts groups unused in the newest feedback, least recently used and finest first, until count slots are free or
	// coming back from the quarantine. Whether count are free now.
	bool MakeRoom(uint32_t count);
	void ReleaseQuarantine();
	uint32_t FreeSlots() const
	{
		return static_cast<uint32_t>(freeSlots_.size());
	}

	RenderContext *rc_ = nullptr;
	const ClusterLod::Tables *tables_ = nullptr;
	std::vector<Geometry> geometries_;
	ResourceHandle vertexBuffer_ = InvalidResourceHandle;
	ResourceHandle indexBuffer_ = InvalidResourceHandle;
	uint64_t vertexAddress_ = 0;
	uint64_t indexAddress_ = 0;
	uint32_t vertexStride_ = 0;
	uint32_t maxGeometryIndex_ = 0;

	std::vector<Group> groups_;
	std::vector<uint32_t> clusterSlots_; // per cluster, kNoSlot while not resident
	std::vector<uint32_t> freeSlots_;
	struct Quarantined
	{
		uint32_t slot;
		uint64_t frame; // reusable from this frame on
	};
	std::vector<Quarantined> quarantine_;

	ResourceHandle pool_ = InvalidResourceHandle;
	uint64_t poolAddress_ = 0;
	uint64_t slotBytes_ = 0;
	uint32_t slotCount_ = 0;
	ResourceHandle clasTable_ = InvalidResourceHandle;
	ResourceHandle feedback_ = InvalidResourceHandle;
	uint64_t feedbackBytes_ = 0;
	ResourceHandle scratch_ = InvalidResourceHandle;
	ResourceHandle coarsestBlases_ = InvalidResourceHandle;
	std::vector<uint64_t> coarsestBlasAddresses_;
	std::vector<ResourceHandle> startUploads_; // what Start's builds read, kept until Stop
	std::vector<Readback> readbacks_;

	// This frame's work, from Update to PrepareFrame.
	uint32_t maxBuilds_ = 0;
	std::vector<uint32_t> changes_; // 4 per change
	std::vector<std::byte> buildArgs_;
	std::vector<uint64_t> buildDestinations_;
	uint32_t buildTriangles_ = 0;
	uint32_t buildVertices_ = 0;
	std::vector<ResourceHandle> uploads_; // per frame in flight
	uint64_t uploadBytes_ = 0;

	uint64_t frame_ = 0;
	uint64_t newestFeedback_ = 0; // the frame of the newest feedback read
	uint32_t residentGroups_ = 0;
	uint32_t residentClusters_ = 0;
	uint32_t coarsestClusters_ = 0;
	uint32_t loads_ = 0;
	uint32_t evictions_ = 0;
	uint32_t evictedClusters_ = 0;
	std::vector<uint32_t> asked_; // the groups the newest feedback asked for
	uint64_t coarsestBytes_ = 0;
	std::vector<uint64_t> candidateMarks_;
	uint64_t candidateStamp_ = 0;
	std::vector<uint32_t> roomCandidates_;
	size_t roomNext_ = 0;
	uint64_t roomFrame_ = UINT64_MAX;
};
