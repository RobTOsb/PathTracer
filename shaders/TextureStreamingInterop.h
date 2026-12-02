#ifndef TEXTURE_STREAMING_INTEROP_H
#define TEXTURE_STREAMING_INTEROP_H

// Shaders have the shared types from PathTracer.Resources, which includes ShaderInterop.h once for every module.
#ifdef __cplusplus
#include "ShaderInterop.h"
#endif

// The feedback pass traces one pixel of each tile this wide per frame, so it covers the screen every stride^2 frames.
#define TEXTURE_FEEDBACK_STRIDE 4u // at most 4: the pattern has two bits per axis

// A material's finest texture footprint (log2 of its width in UV units) as a feedback value: 1 + (OFFSET - lod) * SCALE,
// so larger is finer and 0 is unseen, and the shader keeps the finest with InterlockedMax.
#define TEXTURE_FEEDBACK_LOD_OFFSET 32.0f
#define TEXTURE_FEEDBACK_LOD_SCALE 16.0f

// Root constants of TextureFeedback.slang, 16 dwords at most.
struct TextureFeedbackConstants
{
	float3 origin; // the camera
	float pixelSpread; // one output pixel's angle times the texture LOD scale (0 = every texture at mip 0)
	float3 right; // the camera's right times tan(fovX / 2)
	uint size; // the output in pixels, width | height << 16
	float3 up; // the camera's up times tan(fovY / 2)
	// This frame's pixel in each tile, x | y << 2, and from bit 4 the geometry streamer's feedback buffer (RWStructuredBuffer
	// <uint>, ClusterLodInterop.h's counters then two uints per group) plus 1, or 0 without cluster LODs.
	uint pattern;
	float3 front;
	uint feedbackHandle; // RWStructuredBuffer<uint>, one value per material, or TEXTURE_FEEDBACK_NONE
};

#define TEXTURE_FEEDBACK_NONE 0xFFFFFFFFu

#ifdef __cplusplus
static_assert(sizeof(TextureFeedbackConstants) == 16 * 4, "TextureFeedbackConstants must fit the root constants");
#endif

#endif
