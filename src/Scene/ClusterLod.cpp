#include "ClusterLod.h"

#include "fmtlog.h"

#include <meshoptimizer.h>

#include <assert.h>
#define CLUSTERLOD_IMPLEMENTATION
#include <clusterlod.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <mutex>
#include <thread>

namespace ClusterLod
{
	namespace
	{
		// One primitive's hierarchy with local indices.
		struct Local
		{
			std::vector<clodGroup> groups;
			std::vector<uint32_t> groupFirstCluster;
			std::vector<uint32_t> groupClusterCount;
			struct Cluster
			{
				int refined = -1;
				uint32_t group = 0;
				uint32_t indexOffset = 0; // into indices
				uint32_t triangleCount = 0;
				uint32_t vertexCount = 0;
			};
			std::vector<Cluster> clusters;
			std::vector<uint32_t> indices;
			std::vector<clodNode> nodes;
			uint32_t levelCount = 0;
			bool valid = false;
		};

		Local BuildOne(const PrimitiveSource &source)
		{
			Local local;
			// Clusters as large as a CLAS takes well, groups of about 16 of them (clusterlod's ray tracing setup).
			clodConfig config = clodDefaultConfigRT(CLUSTER_LOD_MAX_TRIANGLES);
			config.max_vertices = std::min<size_t>(config.max_vertices, CLUSTER_LOD_MAX_VERTICES);

			// The normal and UV follow the position in each vertex: simplification keeps their seams (permissive mode
			// needs the protect mask) and weighs their error.
			static const float kWeights[5] = { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
			clodMesh mesh = {};
			mesh.indices = source.indices.data();
			mesh.index_count = source.indices.size();
			mesh.vertex_count = source.vertexCount;
			mesh.vertex_positions = source.positions;
			mesh.vertex_positions_stride = source.stride;
			mesh.vertex_attributes = source.positions + 3;
			mesh.vertex_attributes_stride = source.stride;
			mesh.attribute_weights = kWeights;
			mesh.attribute_count = 5;
			mesh.attribute_protect_mask = 0x1F;

			clodBuild(config,
					  mesh,
					  [&](clodGroup group, const clodCluster *clusters, size_t clusterCount) -> int
					  {
						  const uint32_t id = static_cast<uint32_t>(local.groups.size());
						  local.groups.push_back(group);
						  local.groupFirstCluster.push_back(static_cast<uint32_t>(local.clusters.size()));
						  local.groupClusterCount.push_back(static_cast<uint32_t>(clusterCount));
						  for (size_t c = 0; c < clusterCount; ++c)
						  {
							  const clodCluster &cluster = clusters[c];
							  Local::Cluster out;
							  out.refined = cluster.refined;
							  out.group = id;
							  out.indexOffset = static_cast<uint32_t>(local.indices.size());
							  out.triangleCount = static_cast<uint32_t>(cluster.index_count / 3);
							  out.vertexCount = static_cast<uint32_t>(cluster.vertex_count);
							  local.indices.insert(local.indices.end(),
												   cluster.indices,
												   cluster.indices + cluster.index_count);
							  local.clusters.push_back(out);
						  }
						  return static_cast<int>(id);
					  });
			if (local.groups.empty())
			{
				return local;
			}

			for (const clodGroup &group: local.groups)
			{
				local.levelCount = std::max(local.levelCount, static_cast<uint32_t>(group.depth) + 1);
			}
			local.nodes.resize(clodBuildHierarchyBound(local.groups.size(), 8, local.levelCount));
			const size_t nodeCount = clodBuildHierarchy(local.nodes.data(),
														local.groups.data(),
														local.groups.size(),
														8,
														local.levelCount);
			local.nodes.resize(nodeCount);
			local.valid = true;
			return local;
		}

		ClusterLodGroup MakeGroup(const clodGroup &group, uint32_t firstCluster, uint32_t clusterCount)
		{
			ClusterLodGroup out = {};
			out.sphere = { group.simplified.center[0],
						   group.simplified.center[1],
						   group.simplified.center[2],
						   group.simplified.radius };
			out.error = group.simplified.error;
			out.firstCluster = firstCluster;
			out.clusterCount = clusterCount;
			out.depth = static_cast<uint32_t>(group.depth);
			return out;
		}
	} // namespace

	void Tables::Clear()
	{
		geometries.clear();
		primitives.clear();
		groups.clear();
		groupInfos.clear();
		parents.clear();
		clusters.clear();
		clusterInfos.clear();
		nodes.clear();
	}

	bool IsTerminal(const ClusterLodGroup &group)
	{
		return group.error >= FLT_MAX;
	}

	bool Validate(const Tables &tables, size_t indexCount, size_t primitiveCount)
	{
		if (tables.geometries.size() != tables.primitives.size() || tables.groups.size() != tables.groupInfos.size() ||
			tables.clusters.size() != tables.clusterInfos.size())
		{
			return false;
		}
		for (size_t i = 0; i < tables.geometries.size(); ++i)
		{
			const ClusterLodGeometry &g = tables.geometries[i];
			if (tables.primitives[i] >= primitiveCount || g.levelCount == 0 ||
				static_cast<uint64_t>(g.firstNode) + g.levelCount > tables.nodes.size() ||
				static_cast<uint64_t>(g.firstGroup) + g.groupCount > tables.groups.size() ||
				static_cast<uint64_t>(g.firstCluster) + g.clusterCount > tables.clusters.size())
			{
				return false;
			}
		}
		for (size_t i = 0; i < tables.groups.size(); ++i)
		{
			const ClusterLodGroup &g = tables.groups[i];
			const GroupInfo &info = tables.groupInfos[i];
			if (static_cast<uint64_t>(g.firstCluster) + g.clusterCount > tables.clusters.size() ||
				g.clusterCount == 0 || info.geometry >= tables.geometries.size() ||
				static_cast<uint64_t>(info.firstParent) + info.parentCount > tables.parents.size())
			{
				return false;
			}
		}
		for (uint32_t parent: tables.parents)
		{
			if (parent >= tables.groups.size())
			{
				return false;
			}
		}
		for (size_t i = 0; i < tables.clusters.size(); ++i)
		{
			const ClusterLodCluster &c = tables.clusters[i];
			const ClusterInfo &info = tables.clusterInfos[i];
			if (c.group >= tables.groups.size() ||
				(c.refinedGroup != CLUSTER_LOD_NONE && c.refinedGroup >= tables.groups.size()) ||
				info.triangleCount > CLUSTER_LOD_MAX_TRIANGLES || info.vertexCount > CLUSTER_LOD_MAX_VERTICES ||
				static_cast<uint64_t>(info.indexOffset) + 3ull * info.triangleCount > indexCount)
			{
				return false;
			}
		}
		// The walk's stack packs a run of siblings into a node index and a count (CLUSTER_LOD_RUN_SHIFT).
		if (tables.nodes.size() > CLUSTER_LOD_RUN_ONE)
		{
			return false;
		}
		for (const ClusterLodNode &node: tables.nodes)
		{
			if (node.group != CLUSTER_LOD_NONE
						? node.group >= tables.groups.size()
						: static_cast<uint64_t>(node.firstChild) + node.childCount > tables.nodes.size() ||
								  node.childCount > CLUSTER_LOD_MAX_CHILDREN)
			{
				return false;
			}
		}
		return true;
	}

	uint32_t Build(std::span<const PrimitiveSource> primitives, Tables &tables, std::vector<uint32_t> &indices)
	{
		if (primitives.empty())
		{
			return 0;
		}
		const auto start = std::chrono::steady_clock::now();

		// In parallel, the largest first so that one large primitive does not finish last alone.
		std::vector<uint32_t> order(primitives.size());
		for (uint32_t i = 0; i < order.size(); ++i)
		{
			order[i] = i;
		}
		std::sort(order.begin(),
				  order.end(),
				  [&](uint32_t a, uint32_t b) { return primitives[a].indices.size() > primitives[b].indices.size(); });
		std::vector<Local> locals(primitives.size());
		std::atomic<size_t> next = 0;
		const uint32_t workers = std::max(
				1u,
				std::min<uint32_t>(std::thread::hardware_concurrency(), static_cast<uint32_t>(primitives.size())));
		std::vector<std::thread> threads;
		for (uint32_t w = 0; w < workers; ++w)
		{
			threads.emplace_back(
					[&]
					{
						for (size_t k = next++; k < order.size(); k = next++)
						{
							locals[order[k]] = BuildOne(primitives[order[k]]);
						}
					});
		}
		for (std::thread &thread: threads)
		{
			thread.join();
		}

		// In the primitives' order, with global indices.
		uint32_t built = 0;
		uint64_t clusterTotal = 0;
		for (size_t i = 0; i < primitives.size(); ++i)
		{
			const Local &local = locals[i];
			if (!local.valid)
			{
				continue;
			}
			const uint32_t geometryIndex = static_cast<uint32_t>(tables.geometries.size());
			const uint32_t groupBase = static_cast<uint32_t>(tables.groups.size());
			const uint32_t clusterBase = static_cast<uint32_t>(tables.clusters.size());
			const uint32_t nodeBase = static_cast<uint32_t>(tables.nodes.size());
			const uint32_t indexBase = static_cast<uint32_t>(indices.size());

			ClusterLodGeometry geometry = {};
			geometry.firstNode = nodeBase;
			geometry.levelCount = local.levelCount;
			geometry.firstGroup = groupBase;
			geometry.groupCount = static_cast<uint32_t>(local.groups.size());
			geometry.firstCluster = clusterBase;
			geometry.clusterCount = static_cast<uint32_t>(local.clusters.size());
			tables.geometries.push_back(geometry);
			tables.primitives.push_back(primitives[i].primitive);

			// Each group's parents: the groups holding clusters made from it.
			std::vector<std::vector<uint32_t>> parentsOf(local.groups.size());
			for (const Local::Cluster &cluster: local.clusters)
			{
				if (cluster.refined >= 0)
				{
					std::vector<uint32_t> &parents = parentsOf[cluster.refined];
					if (std::find(parents.begin(), parents.end(), groupBase + cluster.group) == parents.end())
					{
						parents.push_back(groupBase + cluster.group);
					}
				}
			}
			for (size_t g = 0; g < local.groups.size(); ++g)
			{
				tables.groups.push_back(MakeGroup(local.groups[g],
												  clusterBase + local.groupFirstCluster[g],
												  local.groupClusterCount[g]));
				GroupInfo info;
				info.geometry = geometryIndex;
				info.firstParent = static_cast<uint32_t>(tables.parents.size());
				info.parentCount = static_cast<uint32_t>(parentsOf[g].size());
				for (uint32_t c = 0; c < local.groupClusterCount[g]; ++c)
				{
					info.triangleCount += local.clusters[local.groupFirstCluster[g] + c].triangleCount;
				}
				tables.parents.insert(tables.parents.end(), parentsOf[g].begin(), parentsOf[g].end());
				tables.groupInfos.push_back(info);
			}

			for (const Local::Cluster &cluster: local.clusters)
			{
				ClusterLodCluster out = {};
				out.group = groupBase + cluster.group;
				out.triangleCount = cluster.triangleCount;
				if (cluster.refined >= 0)
				{
					// The finer group's own simplified bounds, so that the cut tests both sides with the same numbers.
					const clodGroup &refined = local.groups[cluster.refined];
					out.refinedSphere = { refined.simplified.center[0],
										  refined.simplified.center[1],
										  refined.simplified.center[2],
										  refined.simplified.radius };
					out.refinedError = refined.simplified.error;
					out.refinedGroup = groupBase + static_cast<uint32_t>(cluster.refined);
				}
				else
				{
					out.refinedSphere = { 0.0f, 0.0f, 0.0f, 0.0f };
					out.refinedError = 0.0f;
					out.refinedGroup = CLUSTER_LOD_NONE;
				}
				tables.clusters.push_back(out);

				ClusterInfo info;
				info.indexOffset = indexBase + cluster.indexOffset;
				info.triangleCount = static_cast<uint16_t>(cluster.triangleCount);
				info.vertexCount = static_cast<uint16_t>(cluster.vertexCount);
				tables.clusterInfos.push_back(info);
			}

			for (const clodNode &node: local.nodes)
			{
				ClusterLodNode out = {};
				out.sphere = { node.bounds.center[0],
							   node.bounds.center[1],
							   node.bounds.center[2],
							   node.bounds.radius };
				out.error = node.bounds.error;
				out.group = node.group >= 0 ? groupBase + static_cast<uint32_t>(node.group) : CLUSTER_LOD_NONE;
				out.firstChild = nodeBase + node.child_offset;
				out.childCount = node.group >= 0 ? 0 : node.child_count;
				tables.nodes.push_back(out);
			}

			indices.insert(indices.end(), local.indices.begin(), local.indices.end());
			clusterTotal += local.clusters.size();
			++built;
		}

		logi("Cluster LOD: built the hierarchies of {} primitive(s): {} groups, {} clusters, {} nodes, {:.1f} M "
			 "indices "
			 "in {:.2f} s",
			 built,
			 tables.groups.size(),
			 clusterTotal,
			 tables.nodes.size(),
			 static_cast<double>(indices.size()) / 1.0e6,
			 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
		return built;
	}
} // namespace ClusterLod
