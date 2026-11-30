#pragma once

#include "DDSFile.h"
#include "RenderContext.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <utility>
#include <vector>

struct TextureStreamingSettings;

class TextureStreamer
{
public:
	static constexpr uint32_t kTailSize = 64;

	explicit TextureStreamer(RenderContext *renderContext);
	~TextureStreamer();

	TextureStreamer(const TextureStreamer &) = delete;
	TextureStreamer &operator=(const TextureStreamer &) = delete;

	// A texture with only its tail resident, from the DDS image offset bytes into file, or InvalidResourceHandle if
	// that can't be read. The caller owns the handle, whose bindless index stays the same while it streams.
	ResourceHandle AddTexture(const std::filesystem::path &file, uint64_t offset);
	// Streams a texture that was uploaded with every mip, from the DDS image it was also written to.
	void AdoptTexture(ResourceHandle texture, const std::filesystem::path &file, uint64_t offset);
	// The bindless indices each material samples, as the feedback comes back per material. Call once, after the
	// textures are added: it finishes their uploads.
	void SetMaterialTextures(const std::vector<std::vector<uint32_t>> &materialTextures);

	// The pre-render step: reads the feedback the GPU has finished, then evicts and loads. Call before BeginFrame.
	void Update(TextureStreamingSettings &settings);

	bool IsActive() const
	{
		return feedback_ != InvalidResourceHandle;
	}

	uint32_t GetMaterialCount() const
	{
		return static_cast<uint32_t>(materials_.size());
	}

	// One uint per material, which the feedback pass clears by copying the zeros over it, then fills.
	ResourceHandle GetFeedbackBuffer() const
	{
		return feedback_;
	}

	ResourceHandle GetFeedbackZeros() const
	{
		return zeros_;
	}

	// The buffer this frame's feedback is copied to, which an Update reads once the GPU is done with it.
	ResourceHandle BeginReadback();

private:
	static constexpr uint32_t kUnseen = UINT32_MAX;

	struct Texture
	{
		ResourceHandle handle = InvalidResourceHandle;
		uint32_t file = 0; // into files_
		uint64_t offset = 0; // of the DDS image in its file
		DDSImage image;
		uint32_t tailMip = 0; // always resident
		uint32_t residentMip = 0; // the finest mip resident
		uint32_t finest[2] = { kUnseen, kUnseen }; // the finest mip the feedback asked for, this pattern cycle and last
		uint64_t lastSeen = 0; // the frame of the last feedback that saw it
		uint64_t bytes = 0; // GPU memory now
		std::vector<uint64_t> gpuBytes; // GPU memory with each mip down to the tail as the finest
	};

	struct Readback
	{
		enum State
		{
			Free,
			Recorded, // the frame being recorded copies into it
			Submitted, // done once the GPU reaches done
		};
		ResourceHandle buffer = InvalidResourceHandle;
		State state = Free;
		uint64_t frame = 0;
		QueueSyncPoint done;
	};

	// A swapped-out texture, destroyed once the frames that may still read it are done.
	struct Retired
	{
		ResourceHandle handle;
		QueueSyncPoint graphics;
		QueueSyncPoint compute;
	};

	bool Register(Texture &texture, const std::filesystem::path &file, uint64_t offset);
	void ReadFeedback();
	void ApplyFeedback(const std::vector<uint32_t> &values, uint64_t frame);
	void Load(const TextureStreamingSettings &settings);
	// Frees the least recently used textures' mips until bytes more fit the budget. In use, a texture gives up only the
	// mips finer than it wants, and keep gives up none.
	bool MakeRoom(uint64_t bytes, uint32_t keep, bool partial = false);
	void Stream(uint32_t index, uint32_t mip);
	void FlushUploads();
	uint32_t Wanted(const Texture &texture) const;
	uint32_t EvictMip(const Texture &texture) const;

	RenderContext *rc_ = nullptr;
	std::vector<Texture> textures_;
	std::vector<std::filesystem::path> filePaths_;
	std::vector<FILE *> files_;
	std::vector<std::vector<uint32_t>> materials_; // each material's streamed textures, into textures_

	ResourceHandle feedback_ = InvalidResourceHandle;
	ResourceHandle zeros_ = InvalidResourceHandle;
	std::vector<Readback> readbacks_; // one more than the frames in flight
	std::vector<Retired> retired_;

	// This Update's uploads, swapped in together once the batch is on the GPU.
	UploadBatchHandle batch_ = InvalidUploadBatchHandle;
	uint64_t batchBytes_ = 0;
	std::vector<std::pair<uint32_t, ResourceHandle>> swaps_;

	uint64_t frame_ = 0;
	uint64_t cycle_ = 0; // of the feedback's pixel pattern
	uint64_t lastLoadFrame_ = 0;
	uint64_t budget_ = 0;
	uint64_t residentBytes_ = 0;
	uint32_t loads_ = 0;
	uint32_t evictions_ = 0;
	uint64_t readBytes_ = 0;
};
