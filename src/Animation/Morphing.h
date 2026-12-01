#pragma once

#include "AnimationData.h"

namespace Animation
{
	// Morph targets on the CPU: each vertex moved by its targets' deltas by weight, in the mesh's space. The normals
	// are renormalised and the tangents made perpendicular to them again (tangents have no deltas of their own, as
	// they are generated). Large runs are split over threads.
	//
	// weights: per target of the primitive; targets: the primitive's, with deltas indexing the whole delta table and
	// each vertex at most once per target.
	void MorphVertices(std::span<const float> weights,
					   std::span<const MorphTarget> targets,
					   std::span<const MorphDelta> deltas,
					   std::span<const SkinVertex> bindVertices,
					   std::span<SkinVertex> out);
} // namespace Animation
