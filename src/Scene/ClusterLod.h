#pragma once

#include "ClusterLodInterop.h"

#include <cstdint>
#include <span>
#include <vector>

// Cluster LOD hierarchies for continuous LOD (shaders/ClusterLodInterop.h), built with meshoptimizer's clusterlod as
// nvpro-samples' vk_lod_clusters builds them. Clusters keep the primitive's own vertices, as clusterlod's
// simplification only drops vertices, so every level indexes the primitive's vertex range like its original triangles
// do.
namespace ClusterLod
{
	// Primitives with fewer triangles than this keep an ordinary BLAS: they gain little from levels of detail.
	inline constexpr uint32_t kMinTriangles = 4096;

	// What the CPU keeps per cluster to build its CLAS: its triangles in the scene's index stream, which hold indices
	// local to the primitive's vertices as the original triangles do.
	struct ClusterInfo
	{
		uint32_t indexOffset = 0;
		uint16_t triangleCount = 0;
		uint16_t vertexCount = 0; // distinct vertex indices
	};

	// What the CPU keeps per group: its primitive's geometry, and its parents (the coarser groups holding clusters made
	// from it), which are resident whenever it is.
	struct GroupInfo
	{
		uint32_t geometry = 0;
		uint32_t firstParent = 0; // into Tables::parents
		uint32_t parentCount = 0;
		uint32_t triangleCount = 0;
	};

	// Every LOD primitive's hierarchy, with global indices, as the GPU and the scene cache hold them.
	struct Tables
	{
		std::vector<ClusterLodGeometry> geometries;
		std::vector<uint32_t> primitives; // per geometry, its primitive
		std::vector<ClusterLodGroup> groups;
		std::vector<GroupInfo> groupInfos;
		std::vector<uint32_t> parents;
		std::vector<ClusterLodCluster> clusters;
		std::vector<ClusterInfo> clusterInfos;
		std::vector<ClusterLodNode> nodes;

		bool Empty() const
		{
			return geometries.empty();
		}
		void Clear();
	};

	struct PrimitiveSource
	{
		uint32_t primitive = 0;
		const float *positions = nullptr; // vertex v at positions + v * stride / 4; normal and UV follow each position
		uint32_t stride = 0;
		uint32_t vertexCount = 0;
		std::span<const uint32_t> indices;
	};

	// Builds the hierarchies of the primitives, in parallel, appending them to tables and their cluster triangles to
	// indices (each cluster's indexOffset is into it). Returns the number built.
	uint32_t Build(std::span<const PrimitiveSource> primitives, Tables &tables, std::vector<uint32_t> &indices);

	// The always resident clusters of a geometry: those of its coarsest (terminal) groups, which together cover it.
	bool IsTerminal(const ClusterLodGroup &group);
	// Whether tables read from a file hang together, over an index stream of indexCount and primitiveCount primitives.
	bool Validate(const Tables &tables, size_t indexCount, size_t primitiveCount);
} // namespace ClusterLod
