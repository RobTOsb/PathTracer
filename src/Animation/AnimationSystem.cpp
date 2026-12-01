#include "AnimationSystem.h"

#include "Morphing.h"
#include "Skinning.h"

#include "CpuProfiler.h"
#include "Instance.h" // GLTFScene's: Scene::ComposeTRS, Scene::ComposeAffine

#include <algorithm>
#include <chrono>
#include <cmath>
#include <execution>
#include <numeric>

namespace Animation
{
	namespace
	{
		// Inverse of an affine float3x4 in the scene layout, which maps p to p A + t with A[r][c] = m[4 r + c] and
		// t = (m[3], m[7], m[11]).
		Matrix3x4 InvertAffine(const Matrix3x4 &m)
		{
			const float det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) +
							  m[2] * (m[4] * m[9] - m[5] * m[8]);
			if (det == 0.0f || !std::isfinite(det))
			{
				return kIdentity;
			}
			const float s = 1.0f / det;
			Matrix3x4 inv;
			inv[0] = (m[5] * m[10] - m[6] * m[9]) * s;
			inv[1] = (m[2] * m[9] - m[1] * m[10]) * s;
			inv[2] = (m[1] * m[6] - m[2] * m[5]) * s;
			inv[4] = (m[6] * m[8] - m[4] * m[10]) * s;
			inv[5] = (m[0] * m[10] - m[2] * m[8]) * s;
			inv[6] = (m[2] * m[4] - m[0] * m[6]) * s;
			inv[8] = (m[4] * m[9] - m[5] * m[8]) * s;
			inv[9] = (m[1] * m[8] - m[0] * m[9]) * s;
			inv[10] = (m[0] * m[5] - m[1] * m[4]) * s;
			// p = (p' - t) A^-1, so the translation is -t A^-1.
			for (int c = 0; c < 3; ++c)
			{
				inv[4 * c + 3] = -(m[3] * inv[c] + m[7] * inv[4 + c] + m[11] * inv[8 + c]);
			}
			return inv;
		}

		double MillisecondsSince(std::chrono::steady_clock::time_point start)
		{
			return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		}

		// Calls work(begin, end) over [0, count) in tasks of up to grain items, in parallel when there is more than
		// one task: a scene may animate millions of nodes.
		template <typename Work>
		void ParallelRanges(size_t count, size_t grain, const Work &work)
		{
			if (count <= grain)
			{
				work(size_t{ 0 }, count);
				return;
			}
			std::vector<size_t> tasks((count + grain - 1) / grain);
			std::iota(tasks.begin(), tasks.end(), size_t{ 0 });
			std::for_each(std::execution::par,
						  tasks.begin(),
						  tasks.end(),
						  [&](size_t task) { work(task * grain, std::min(count, (task + 1) * grain)); });
		}

		constexpr size_t kNodesPerTask = 16384;
		// Sampling a channel costs a key search, more than composing a node.
		constexpr size_t kChannelsPerTask = 2048;
	} // namespace

	void AnimationSystem::Reset(const AnimationData &data)
	{
		data_ = data;
		pose_ = {};
		localPoses_.assign(data_.nodes.size(), {});
		jointMatrices_.assign(data_.joints.size(), kIdentity);

		duration_ = 0.0f;
		for (const Channel &channel: data_.channels)
		{
			duration_ = std::max(duration_, data_.times[channel.firstTime + channel.keyCount - 1]);
		}

		std::vector<uint8_t> skinnedInstance;
		for (const SkinnedPrimitive &primitive: data_.skinnedPrimitives)
		{
			// Only a skin places its instance; a morphed mesh's node does.
			if (primitive.skin == kNone)
			{
				continue;
			}
			if (primitive.instance >= skinnedInstance.size())
			{
				skinnedInstance.resize(primitive.instance + 1, 0);
			}
			skinnedInstance[primitive.instance] = 1;
		}
		placesSkinnedInstance_.assign(data_.nodes.size(), 0);
		for (size_t i = 0; i < data_.nodes.size(); ++i)
		{
			const uint32_t instance = data_.nodes[i].instance;
			placesSkinnedInstance_[i] = instance < skinnedInstance.size() && skinnedInstance[instance];
			if (instance != kNone && !placesSkinnedInstance_[i])
			{
				pose_.instances.push_back({ instance, static_cast<uint32_t>(i) });
			}
		}
		// A skinned mesh ignores its node's transform: its vertices are in the anchor's space, so the anchor places it.
		uint32_t placed = kNone;
		for (const SkinnedPrimitive &primitive: data_.skinnedPrimitives)
		{
			if (primitive.skin != kNone && primitive.instance != placed)
			{
				pose_.instances.push_back({ primitive.instance, data_.skins[primitive.skin].anchor });
				placed = primitive.instance;
			}
		}

		// The nodes the channels animate, whose local transforms are composed from their parts at each pose.
		nodeAnimated_.assign(data_.nodes.size(), 0);
		animatedNodes_.clear();
		for (const Channel &channel: data_.channels)
		{
			if (channel.path != Scene::AnimationPath::Weights && !nodeAnimated_[channel.node])
			{
				nodeAnimated_[channel.node] = 1;
				animatedNodes_.push_back(channel.node);
			}
		}

		morphSetOfNode_.assign(data_.nodes.size(), kNone);
		for (size_t m = 0; m < data_.morphSets.size(); ++m)
		{
			morphSetOfNode_[data_.morphSets[m].node] = static_cast<uint32_t>(m);
		}
		morphedVertices_.clear();
		for (const SkinnedPrimitive &primitive: data_.skinnedPrimitives)
		{
			if (primitive.morphSet != kNone && primitive.skin != kNone)
			{
				morphedVertices_.resize(data_.bindVertices.size());
				break;
			}
		}

		// The nodes by depth, so that each depth can be posed in parallel once the one above is. Parents come first
		// in the table, so a node's depth is known before its children's.
		std::vector<uint32_t> depth(data_.nodes.size(), 0);
		uint32_t deepest = 0;
		for (size_t i = 0; i < data_.nodes.size(); ++i)
		{
			const uint32_t parent = data_.nodes[i].parent;
			depth[i] = parent == kNone ? 0 : depth[parent] + 1;
			deepest = std::max(deepest, depth[i]);
		}
		depthStarts_.assign(data_.nodes.empty() ? 1 : deepest + 2, 0);
		for (uint32_t d: depth)
		{
			++depthStarts_[d + 1];
		}
		std::partial_sum(depthStarts_.begin(), depthStarts_.end(), depthStarts_.begin());
		nodesByDepth_.resize(data_.nodes.size());
		std::vector<uint32_t> next(depthStarts_.begin(), depthStarts_.end() - 1);
		for (size_t i = 0; i < data_.nodes.size(); ++i)
		{
			nodesByDepth_[next[depth[i]]++] = static_cast<uint32_t>(i);
		}
	}

	const Pose &AnimationSystem::Evaluate(float seconds)
	{
		const auto start = std::chrono::steady_clock::now();
		pose_.seconds = duration_ > 0.0f ? seconds - std::floor(seconds / duration_) * duration_ : 0.0f;
		{
			CPU_SCOPE("Pose nodes");
			PoseNodes(pose_.seconds);
		}
		PoseMorphWeights(pose_.seconds);
		const auto skinStart = std::chrono::steady_clock::now();
		if (!data_.skinnedPrimitives.empty())
		{
			CPU_SCOPE("Skinning");
			SkinMeshes();
		}
		else
		{
			pose_.skinnedVertices.clear();
		}
		skinningMs_ = MillisecondsSince(skinStart);
		evaluateMs_ = MillisecondsSince(start);
		return pose_;
	}

	void AnimationSystem::PoseNodes(float time)
	{
		// Only the animated nodes' parts are read, and each channel replaces only some of them. In parallel: a node's
		// channels write different parts of its pose (glTF allows one channel per node and path).
		ParallelRanges(animatedNodes_.size(),
					   kNodesPerTask,
					   [&](size_t begin, size_t end)
					   {
						   for (size_t k = begin; k < end; ++k)
						   {
							   const uint32_t i = animatedNodes_[k];
							   const Node &node = data_.nodes[i];
							   LocalPose &pose = localPoses_[i];
							   std::copy(std::begin(node.translation), std::end(node.translation), pose.translation);
							   std::copy(std::begin(node.rotation), std::end(node.rotation), pose.rotation);
							   std::copy(std::begin(node.scale), std::end(node.scale), pose.scale);
						   }
					   });
		ParallelRanges(data_.channels.size(),
					   kChannelsPerTask,
					   [&](size_t begin, size_t end)
					   {
						   for (size_t c = begin; c < end; ++c)
						   {
							   const Channel &channel = data_.channels[c];
							   if (channel.path == Scene::AnimationPath::Weights)
							   {
								   continue;
							   }
							   LocalPose &pose = localPoses_[channel.node];
							   float *target = channel.path == Scene::AnimationPath::Translation ? pose.translation
											   : channel.path == Scene::AnimationPath::Rotation  ? pose.rotation
																								 : pose.scale;
							   Scene::SampleAnimation(channel.path,
													  channel.interpolation,
													  data_.times.data() + channel.firstTime,
													  data_.values.data() + channel.firstValue,
													  channel.keyCount,
													  Scene::AnimationPathComponents(channel.path),
													  time,
													  target);
						   }
					   });

		// Depth by depth, so that the parents' world matrices are ready for their children.
		pose_.nodeWorlds.resize(data_.nodes.size());
		for (size_t d = 0; d + 1 < depthStarts_.size(); ++d)
		{
			const uint32_t *level = nodesByDepth_.data() + depthStarts_[d];
			ParallelRanges(depthStarts_[d + 1] - depthStarts_[d],
						   kNodesPerTask,
						   [&](size_t begin, size_t end)
						   {
							   for (size_t k = begin; k < end; ++k)
							   {
								   const uint32_t i = level[k];
								   const Node &node = data_.nodes[i];
								   float composed[12];
								   const bool animated = nodeAnimated_[i] != 0;
								   if (animated)
								   {
									   const LocalPose &pose = localPoses_[i];
									   Scene::ComposeTRS(pose.translation, pose.rotation, pose.scale, composed);
								   }
								   const float *local = animated ? composed : node.localMatrix;
								   const float *parent = node.parent == kNone ? node.parentMatrix
																			  : pose_.nodeWorlds[node.parent].data();
								   Scene::ComposeAffine(local, parent, pose_.nodeWorlds[i].data());
							   }
						   });
		}
	}

	void AnimationSystem::PoseMorphWeights(float time)
	{
		// The weights at rest, with what the channels animate replaced.
		pose_.morphWeights.assign(data_.morphWeights.begin(), data_.morphWeights.end());
		for (const Channel &channel: data_.channels)
		{
			if (channel.path != Scene::AnimationPath::Weights)
			{
				continue;
			}
			const uint32_t set = morphSetOfNode_[channel.node];
			if (set == kNone || channel.components != data_.morphSets[set].weightCount)
			{
				continue;
			}
			Scene::SampleAnimation(channel.path,
								   channel.interpolation,
								   data_.times.data() + channel.firstTime,
								   data_.values.data() + channel.firstValue,
								   channel.keyCount,
								   channel.components,
								   time,
								   pose_.morphWeights.data() + data_.morphSets[set].firstWeight);
		}
	}

	void AnimationSystem::SkinMeshes()
	{
		// v_anchor = v_bind * inverseBind * jointWorld * anchorWorld^-1, the three composed once per joint.
		for (const Skin &skin: data_.skins)
		{
			const Matrix3x4 toAnchor = InvertAffine(pose_.nodeWorlds[skin.anchor]);
			for (uint32_t j = skin.firstJoint; j < skin.firstJoint + skin.jointCount; ++j)
			{
				const Joint &joint = data_.joints[j];
				float toWorld[12];
				Scene::ComposeAffine(joint.inverseBind, pose_.nodeWorlds[joint.node].data(), toWorld);
				Scene::ComposeAffine(toWorld, toAnchor.data(), jointMatrices_[j].data());
			}
		}

		pose_.skinnedVertices.resize(data_.bindVertices.size());
		for (const SkinnedPrimitive &primitive: data_.skinnedPrimitives)
		{
			std::span<const SkinVertex> source = data_.bindVertices.subspan(primitive.firstVertex, primitive.vertexCount);
			const std::span<SkinVertex> out =
					std::span<SkinVertex>(pose_.skinnedVertices).subspan(primitive.firstVertex, primitive.vertexCount);

			// Morph targets first, in the mesh's space: straight to the output without a skin, else for it to read.
			if (primitive.morphSet != kNone)
			{
				const MorphSet &set = data_.morphSets[primitive.morphSet];
				const std::span<SkinVertex> morphed =
						primitive.skin == kNone
								? out
								: std::span<SkinVertex>(morphedVertices_).subspan(primitive.firstVertex, primitive.vertexCount);
				MorphVertices(std::span<const float>(pose_.morphWeights).subspan(set.firstWeight, set.weightCount),
							  data_.morphTargets.subspan(primitive.firstTarget, set.weightCount),
							  data_.morphDeltas,
							  source,
							  morphed);
				source = morphed;
			}

			if (primitive.skin != kNone)
			{
				const Skin &skin = data_.skins[primitive.skin];
				SkinVertices(std::span<const Matrix3x4>(jointMatrices_).subspan(skin.firstJoint, skin.jointCount),
							 data_.influences.subspan(primitive.firstVertex, primitive.vertexCount),
							 source,
							 out);
			}
			else if (primitive.morphSet == kNone)
			{
				std::copy(source.begin(), source.end(), out.begin());
			}
		}
	}
} // namespace Animation
