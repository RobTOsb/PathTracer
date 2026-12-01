#include "Morphing.h"

#include <algorithm>
#include <cmath>
#include <execution>
#include <numeric>
#include <vector>

namespace Animation
{
	namespace
	{
		// Items per task: below this a run is done on the calling thread.
		constexpr size_t kItemsPerTask = 4096;

		template <typename Work>
		void ParallelRanges(size_t count, const Work &work)
		{
			if (count <= kItemsPerTask)
			{
				work(size_t{ 0 }, count);
				return;
			}
			std::vector<size_t> tasks((count + kItemsPerTask - 1) / kItemsPerTask);
			std::iota(tasks.begin(), tasks.end(), size_t{ 0 });
			std::for_each(std::execution::par,
						  tasks.begin(),
						  tasks.end(),
						  [&](size_t task)
						  { work(task * kItemsPerTask, std::min(count, (task + 1) * kItemsPerTask)); });
		}
	} // namespace

	void MorphVertices(std::span<const float> weights,
					   std::span<const MorphTarget> targets,
					   std::span<const MorphDelta> deltas,
					   std::span<const SkinVertex> bindVertices,
					   std::span<SkinVertex> out)
	{
		const size_t count = std::min(bindVertices.size(), out.size());
		std::copy_n(bindVertices.begin(), count, out.begin());

		bool moved = false;
		const size_t targetCount = std::min(weights.size(), targets.size());
		for (size_t t = 0; t < targetCount; ++t)
		{
			const float weight = weights[t];
			if (weight == 0.0f || !std::isfinite(weight))
			{
				continue;
			}
			moved = true;
			// A target moves each vertex once, so its deltas can be added in parallel.
			const std::span<const MorphDelta> targetDeltas = deltas.subspan(targets[t].firstDelta, targets[t].deltaCount);
			ParallelRanges(targetDeltas.size(),
						   [&](size_t begin, size_t end)
						   {
							   for (size_t d = begin; d < end; ++d)
							   {
								   const MorphDelta &delta = targetDeltas[d];
								   if (delta.vertex >= count)
								   {
									   continue;
								   }
								   SkinVertex &vertex = out[delta.vertex];
								   for (int c = 0; c < 3; ++c)
								   {
									   vertex.position[c] += weight * delta.position[c];
									   vertex.normal[c] += weight * delta.normal[c];
								   }
							   }
						   });
		}
		if (!moved)
		{
			return;
		}

		ParallelRanges(count,
					   [&](size_t begin, size_t end)
					   {
						   for (size_t v = begin; v < end; ++v)
						   {
							   SkinVertex &vertex = out[v];
							   float *n = vertex.normal;
							   const float nLength = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
							   if (!(nLength > 0.0f))
							   {
								   // Deltas that cancel the normal leave the bind one.
								   std::copy_n(bindVertices[v].normal, 3, n);
								   continue;
							   }
							   for (int c = 0; c < 3; ++c)
							   {
								   n[c] /= nLength;
							   }
							   // Gram-Schmidt: the tangent less its part along the new normal.
							   float *t = vertex.tangent;
							   const float along = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
							   float projected[3] = { t[0] - along * n[0], t[1] - along * n[1], t[2] - along * n[2] };
							   const float tLength = std::sqrt(projected[0] * projected[0] + projected[1] * projected[1] +
															   projected[2] * projected[2]);
							   if (tLength > 1e-6f)
							   {
								   for (int c = 0; c < 3; ++c)
								   {
									   t[c] = projected[c] / tLength;
								   }
							   }
						   }
					   });
	}
} // namespace Animation
