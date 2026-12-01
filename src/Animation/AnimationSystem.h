#pragma once

#include "AnimationData.h"

namespace Animation
{
	class AnimationSystem
	{
	public:
		AnimationSystem() = default;
		explicit AnimationSystem(const AnimationData &data)
		{
			Reset(data);
		}

		// Takes new tables (a scene load), which must outlive this. The pose is empty until the next Evaluate.
		void Reset(const AnimationData &data);

		// Nothing to pose: no channels, joints, skinned or morphed meshes.
		bool IsEmpty() const
		{
			return data_.nodes.empty();
		}

		bool HasAnimation() const
		{
			return !data_.channels.empty();
		}

		// Skinned or morphed primitives, whose vertices every pose moves.
		bool HasSkins() const
		{
			return !data_.skinnedPrimitives.empty();
		}

		// The time of the last key of any channel, which the animations loop over.
		float GetDuration() const
		{
			return duration_;
		}

		uint32_t GetSkinCount() const
		{
			return static_cast<uint32_t>(data_.skins.size());
		}

		uint32_t GetJointCount() const
		{
			return static_cast<uint32_t>(data_.joints.size());
		}

		// Skinned or morphed.
		uint32_t GetSkinnedVertexCount() const
		{
			return static_cast<uint32_t>(data_.bindVertices.size());
		}

		// Meshes with morph targets, and their targets over all their primitives.
		uint32_t GetMorphSetCount() const
		{
			return static_cast<uint32_t>(data_.morphSets.size());
		}

		uint32_t GetMorphTargetCount() const
		{
			return static_cast<uint32_t>(data_.morphTargets.size());
		}

		// Poses every node at this many seconds into the animations, and morphs and skins the meshes to match.
		const Pose &Evaluate(float seconds);

		// As the last Evaluate left it.
		const Pose &GetPose() const
		{
			return pose_;
		}

		// CPU time of the last Evaluate, and the part of it spent morphing and skinning.
		double GetEvaluateMs() const
		{
			return evaluateMs_;
		}

		double GetSkinningMs() const
		{
			return skinningMs_;
		}

	private:
		// A node's local transform in parts, the rest pose with what the channels animate replaced.
		struct LocalPose
		{
			float translation[3];
			float rotation[4];
			float scale[3];
			bool animated;
		};

		void PoseNodes(float time);
		void PoseMorphWeights(float time);
		void PlaceInstances();
		void SkinMeshes();

		AnimationData data_;
		float duration_ = 0.0f;
		// Per node, whether the instance it places is drawn skinned, so the skin places it instead.
		std::vector<uint8_t> placesSkinnedInstance_;
		std::vector<uint32_t> placingNodes_; // the nodes that place an instance themselves, in node order
		std::vector<uint8_t> nodeAnimated_; // per node, whether a channel animates it
		std::vector<uint32_t> animatedNodes_; // the nodes channels animate
		std::vector<uint32_t> morphSetOfNode_; // per node, its morph set or kNone
		// The nodes grouped by depth in the hierarchy, depth d at [depthStarts_[d], depthStarts_[d + 1]).
		std::vector<uint32_t> nodesByDepth_;
		std::vector<uint32_t> depthStarts_;

		Pose pose_;
		std::vector<LocalPose> localPoses_;
		std::vector<Matrix3x4> jointMatrices_; // per joint of every skin, from the bind pose to the anchor's space
		std::vector<SkinVertex> morphedVertices_; // per skinned vertex, morphed before skinning
		double evaluateMs_ = 0.0;
		double skinningMs_ = 0.0;
	};
} // namespace Animation
