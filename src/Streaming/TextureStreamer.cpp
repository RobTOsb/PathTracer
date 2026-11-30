#include "TextureStreamer.h"

#include "Renderer/RenderSettings.h"
#include "TextureStreamingInterop.h"

#include "fmtlog.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace
{
	constexpr uint64_t kMaxBatchBytes = 256ull << 20; // staging memory a load-time upload batch may hold
	constexpr uint64_t kMaxBytesInFlight = 64ull << 20; // queued for the loader: more would leave its order stale
	constexpr double kMegabyte = 1024.0 * 1024.0;

	// The texture holding mips [mip, last] of an image.
	TextureDesc MipChainDesc(const DDSImage &image, uint32_t mip)
	{
		TextureDesc desc = {};
		desc.width = std::max(image.width >> mip, 1u);
		desc.height = std::max(image.height >> mip, 1u);
		desc.mipLevels = image.MipCount() - mip;
		desc.format = image.format;
		desc.debugName = "Material_Texture";
		return desc;
	}

	// Reads mips [mip, last] of the image offset bytes into file, which lie together, and points mips at them.
	bool ReadMips(FILE *file,
				  uint64_t offset,
				  const DDSImage &image,
				  uint32_t mip,
				  std::vector<uint8_t> &pixels,
				  std::vector<TextureMipData> &mips)
	{
		pixels.resize(image.mipOffsets.back() - image.mipOffsets[mip]);
		if (_fseeki64(file, static_cast<int64_t>(offset + image.mipOffsets[mip]), SEEK_SET) != 0 ||
			fread(pixels.data(), 1, pixels.size(), file) != pixels.size())
		{
			return false;
		}
		mips.assign(image.mips.begin() + mip, image.mips.end());
		for (uint32_t m = 0; m < mips.size(); ++m)
		{
			mips[m].pixels = pixels.data() + (image.mipOffsets[mip + m] - image.mipOffsets[mip]);
		}
		return true;
	}
} // namespace

TextureStreamer::TextureStreamer(RenderContext *renderContext) : rc_(renderContext) {}

TextureStreamer::~TextureStreamer()
{
	if (loader_.joinable())
	{
		{
			std::lock_guard lock(mutex_);
			quit_ = true;
		}
		wake_.notify_one();
		loader_.join();
	}
	FlushUploads();
	for (const Retired &retired: retired_)
	{
		rc_->DestroyResource(retired.handle);
	}
	for (ResourceHandle buffer: { feedback_, zeros_ })
	{
		if (buffer != InvalidResourceHandle)
		{
			rc_->DestroyResource(buffer);
		}
	}
	for (const Readback &readback: readbacks_)
	{
		rc_->DestroyResource(readback.buffer);
	}
	for (FILE *file: files_)
	{
		fclose(file);
	}
}

bool TextureStreamer::Register(Texture &texture, const std::filesystem::path &file, uint64_t offset)
{
	auto known = std::find(filePaths_.begin(), filePaths_.end(), file);
	if (known == filePaths_.end())
	{
		FILE *handle = nullptr;
		if (_wfopen_s(&handle, file.c_str(), L"rb") != 0)
		{
			logw("TextureStreamer: could not open '{}'", file.string());
			return false;
		}
		files_.push_back(handle);
		known = filePaths_.insert(filePaths_.end(), file);
	}
	texture.file = static_cast<uint32_t>(known - filePaths_.begin());
	texture.offset = offset;
	if (!ReadDDSHeader(files_[texture.file], offset, texture.image))
	{
		logw("TextureStreamer: no DDS image {} bytes into '{}'", offset, file.string());
		return false;
	}

	// The tail starts at the first mip of kTailSize or less, but a block-compressed texture's first mip must be whole
	// blocks.
	const DDSImage &image = texture.image;
	const bool blocks = DirectX::IsCompressed(static_cast<DXGI_FORMAT>(image.format));
	for (uint32_t m = 0; m < image.MipCount(); ++m)
	{
		const uint32_t width = std::max(image.width >> m, 1u);
		const uint32_t height = std::max(image.height >> m, 1u);
		if (blocks && (width % 4 != 0 || height % 4 != 0))
		{
			break;
		}
		texture.tailMip = m;
		if (std::max(width, height) <= kTailSize)
		{
			break;
		}
	}
	for (uint32_t m = 0; m <= texture.tailMip; ++m)
	{
		texture.gpuBytes.push_back(rc_->GetTextureAllocationInfo(MipChainDesc(image, m)).sizeInBytes);
	}
	// Never less for more mips, whatever the alignment, so the differences below stay positive.
	for (uint32_t m = texture.tailMip; m > 0; --m)
	{
		texture.gpuBytes[m - 1] = std::max(texture.gpuBytes[m - 1], texture.gpuBytes[m]);
	}
	return true;
}

ResourceHandle TextureStreamer::AddTexture(const std::filesystem::path &file, uint64_t offset)
{
	Texture texture;
	if (!Register(texture, file, offset))
	{
		return InvalidResourceHandle;
	}
	std::vector<uint8_t> pixels;
	std::vector<TextureMipData> mips;
	if (!ReadMips(files_[texture.file], offset, texture.image, texture.tailMip, pixels, mips))
	{
		logw("TextureStreamer: failed to read mips from '{}'", file.string());
		return InvalidResourceHandle;
	}

	// The tails upload in batches as the scene loads, ahead of the loader thread.
	if (batch_ == InvalidUploadBatchHandle)
	{
		batch_ = rc_->BeginUpload();
	}
	texture.handle = rc_->CreateTexture(MipChainDesc(texture.image, texture.tailMip),
										ResourceViewType::ShaderResource,
										mips,
										batch_);
	SetResident(texture, texture.tailMip);
	textures_.push_back(std::move(texture));
	batchBytes_ += pixels.size();
	if (batchBytes_ >= kMaxBatchBytes)
	{
		FlushUploads();
	}
	return textures_.back().handle;
}

void TextureStreamer::AdoptTexture(ResourceHandle handle, const std::filesystem::path &file, uint64_t offset)
{
	Texture texture;
	if (!Register(texture, file, offset))
	{
		return;
	}
	texture.handle = handle;
	SetResident(texture, 0);
	textures_.push_back(std::move(texture));
}

void TextureStreamer::SetMaterialTextures(const std::vector<std::vector<uint32_t>> &materialTextures)
{
	FlushUploads();
	if (textures_.empty())
	{
		return;
	}
	std::unordered_map<uint32_t, uint32_t> textureOfDescriptor;
	for (uint32_t i = 0; i < textures_.size(); ++i)
	{
		textureOfDescriptor[rc_->GetResourceViewInfo(textures_[i].handle).descriptorIndex] = i;
	}
	materials_.assign(materialTextures.size(), {});
	for (size_t m = 0; m < materialTextures.size(); ++m)
	{
		for (uint32_t descriptor: materialTextures[m])
		{
			if (auto it = textureOfDescriptor.find(descriptor); it != textureOfDescriptor.end())
			{
				materials_[m].push_back(it->second);
			}
		}
	}

	// One uint per material: the feedback, the zeros that clear it and its copies back to the CPU.
	const std::vector<uint32_t> zeros(materials_.size(), 0u);
	BufferDesc desc = {};
	desc.sizeInBytes = zeros.size() * sizeof(uint32_t);
	desc.structureByteStride = sizeof(uint32_t);
	desc.usageFlags = ResourceUsageFlags::UnorderedAccess;
	desc.debugName = "TextureFeedback";
	const UploadBatchHandle batch = rc_->BeginUpload();
	feedback_ = rc_->CreateBuffer(desc, ResourceViewType::UnorderedAccess, zeros.data(), batch);
	desc.usageFlags = ResourceUsageFlags::None;
	desc.debugName = "TextureFeedback_Zeros";
	zeros_ = rc_->CreateBuffer(desc, ResourceViewType::ShaderResource, zeros.data(), batch);
	rc_->EndUpload(batch);

	desc.debugName = "TextureFeedback_Readback";
	readbacks_.resize(rc_->GetFramesInFlight() + 1);
	for (Readback &readback: readbacks_)
	{
		readback.buffer = rc_->CreateReadbackBuffer(desc);
	}

	loader_ = std::thread(&TextureStreamer::LoaderMain, this);
}

ResourceHandle TextureStreamer::BeginReadback()
{
	const uint64_t frame = rc_->GetCurrentFrame();
	Readback &readback = readbacks_[frame % readbacks_.size()];
	readback.state = Readback::Recorded;
	readback.frame = frame;
	return readback.buffer;
}

void TextureStreamer::Update(TextureStreamingSettings &settings)
{
	const auto start = std::chrono::steady_clock::now();
	frame_ = rc_->GetCurrentFrame();
	budget_ = static_cast<uint64_t>(std::max(settings.budgetGB, 0.0f) * 1024.0 * kMegabyte);
	loads_ = 0;
	evictions_ = 0;
	readBytes_ = 0;

	// Swapped-out textures go once the frames that might still read them are done.
	std::erase_if(retired_,
				  [&](const Retired &retired)
				  {
					  const bool done = rc_->IsSyncPointComplete(retired.graphics) &&
										rc_->IsSyncPointComplete(retired.compute);
					  if (done)
					  {
						  rc_->DestroyResource(retired.handle);
					  }
					  return done;
				  });

	SwapFinished();
	ReadFeedback();

	// Unseen for evictFrames, or all of them on request: forgotten, and back to the tail. A drop lasts until no job is
	// left to finish, so the loads it overtook are dropped too.
	const uint64_t evictFrames = static_cast<uint64_t>(std::max(settings.evictFrames, 0));
	for (uint32_t i = 0; i < textures_.size(); ++i)
	{
		Texture &texture = textures_[i];
		if (!settings.dropAll && frame_ <= texture.lastSeen + evictFrames)
		{
			continue;
		}
		texture.finest[0] = texture.finest[1] = kUnseen;
		if (!texture.busy && texture.residentMip < texture.tailMip)
		{
			Queue(i, texture.tailMip);
		}
	}
	settings.dropAll = settings.dropAll && jobsInFlight_ > 0;

	// Back under the budget if it shrank, or the textures started out whole, as far as they can give.
	MakeRoom(0, UINT32_MAX, true);
	Load(settings);

	settings.textureCount = static_cast<uint32_t>(textures_.size());
	settings.waitingCount = static_cast<uint32_t>(
			std::count_if(textures_.begin(), textures_.end(), [&](const Texture &t) { return Wanted(t) < t.residentMip; }));
	settings.loadingCount = jobsInFlight_;
	settings.loads = loads_;
	settings.evictions = evictions_;
	settings.residentMB = static_cast<float>(residentBytes_ / kMegabyte);
	settings.readMB = static_cast<float>(readBytes_ / kMegabyte);
	settings.updateMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void TextureStreamer::ReadFeedback()
{
	// The copy the last frame recorded has been submitted since.
	for (Readback &readback: readbacks_)
	{
		if (readback.state == Readback::Recorded)
		{
			readback.done = rc_->GetLastSyncPoint(QueueType::Graphics);
			readback.state = Readback::Submitted;
		}
	}

	// Oldest first, as each frame's pattern saw different pixels. Never waits: one not done yet is read next time.
	std::vector<Readback *> ready;
	for (Readback &readback: readbacks_)
	{
		if (readback.state == Readback::Submitted && rc_->IsSyncPointComplete(readback.done))
		{
			ready.push_back(&readback);
		}
	}
	std::sort(ready.begin(), ready.end(), [](const Readback *a, const Readback *b) { return a->frame < b->frame; });
	std::vector<uint32_t> values(materials_.size());
	for (Readback *readback: ready)
	{
		rc_->ReadReadbackBuffer(readback->buffer, values.data(), 0, values.size() * sizeof(uint32_t));
		ApplyFeedback(values, readback->frame);
		readback->state = Readback::Free;
	}
}

void TextureStreamer::ApplyFeedback(const std::vector<uint32_t> &values, uint64_t frame)
{
	// A new cycle of the pixel pattern starts its asks over, keeping the last cycle's beside them.
	const uint64_t cycle = frame / (TEXTURE_FEEDBACK_STRIDE * TEXTURE_FEEDBACK_STRIDE);
	if (cycle != cycle_)
	{
		cycle_ = cycle;
		for (Texture &texture: textures_)
		{
			texture.finest[1] = texture.finest[0];
			texture.finest[0] = kUnseen;
		}
	}

	for (size_t m = 0; m < values.size(); ++m)
	{
		if (values[m] == 0)
		{
			continue;
		}
		const float uvLod =
				TEXTURE_FEEDBACK_LOD_OFFSET - static_cast<float>(values[m] - 1) / TEXTURE_FEEDBACK_LOD_SCALE;
		for (uint32_t i: materials_[m])
		{
			// The footprint in texels along the texture's longer side, which needs the finer mip.
			Texture &texture = textures_[i];
			const float size = static_cast<float>(std::max(texture.image.width, texture.image.height));
			const float mip = std::clamp(floorf(uvLod + log2f(size)), 0.0f, static_cast<float>(texture.tailMip));
			texture.finest[0] = std::min(texture.finest[0], static_cast<uint32_t>(mip));
			texture.lastSeen = frame;
		}
	}
}

uint32_t TextureStreamer::Wanted(const Texture &texture) const
{
	return std::min(texture.finest[0], texture.finest[1]);
}

uint32_t TextureStreamer::EvictMip(const Texture &texture) const
{
	// Unseen lately: down to the tail. In use: only the mips finer than it wants.
	const uint32_t wanted = Wanted(texture);
	return wanted == kUnseen ? texture.tailMip : std::max(wanted, texture.residentMip);
}

void TextureStreamer::Load(const TextureStreamingSettings &settings)
{
	if (settings.framesBetweenLoads > 0 && frame_ - lastLoadFrame_ <= static_cast<uint64_t>(settings.framesBetweenLoads))
	{
		return;
	}

	// The textures that want finer mips than they have: the most mips short first, then the most recently seen.
	std::vector<uint32_t> order;
	for (uint32_t i = 0; i < textures_.size(); ++i)
	{
		if (!textures_[i].busy && Wanted(textures_[i]) < textures_[i].residentMip)
		{
			order.push_back(i);
		}
	}
	std::sort(order.begin(),
			  order.end(),
			  [&](uint32_t a, uint32_t b)
			  {
				  const Texture &ta = textures_[a];
				  const Texture &tb = textures_[b];
				  const uint32_t shortA = ta.residentMip - Wanted(ta);
				  const uint32_t shortB = tb.residentMip - Wanted(tb);
				  return shortA != shortB ? shortA > shortB : ta.lastSeen > tb.lastSeen;
			  });

	const uint32_t maxLoads = settings.maxLoadsPerFrame > 0 ? static_cast<uint32_t>(settings.maxLoadsPerFrame) : UINT32_MAX;
	uint32_t queued = 0;
	for (uint32_t i: order)
	{
		// A short queue keeps up with the feedback as the view moves.
		if (queued >= maxLoads || bytesInFlight_ >= kMaxBytesInFlight)
		{
			break;
		}
		const Texture &texture = textures_[i];
		// The finest mip down from the one wanted that the budget has room for.
		uint32_t mip = settings.oneMipPerLoad ? texture.residentMip - 1 : Wanted(texture);
		while (mip < texture.residentMip && !MakeRoom(texture.gpuBytes[mip] - texture.bytes, i))
		{
			++mip;
		}
		if (mip == texture.residentMip)
		{
			break; // out of budget: the rest wait until something is evicted
		}
		Queue(i, mip);
		++queued;
	}
	if (queued > 0)
	{
		lastLoadFrame_ = frame_;
	}
}

bool TextureStreamer::MakeRoom(uint64_t bytes, uint32_t keep, bool partial)
{
	if (residentBytes_ + bytes <= budget_)
	{
		return true;
	}
	// Unless partial, frees nothing when what the others can give is not enough.
	std::vector<uint32_t> victims;
	uint64_t freeable = 0;
	for (uint32_t i = 0; i < textures_.size(); ++i)
	{
		const Texture &texture = textures_[i];
		const uint32_t mip = EvictMip(texture);
		if (i != keep && !texture.busy && mip > texture.residentMip)
		{
			victims.push_back(i);
			freeable += texture.bytes - texture.gpuBytes[mip];
		}
	}
	if (!partial && residentBytes_ + bytes > budget_ + freeable)
	{
		return false;
	}

	// Least recently used first.
	std::sort(victims.begin(),
			  victims.end(),
			  [&](uint32_t a, uint32_t b) { return textures_[a].lastSeen < textures_[b].lastSeen; });
	for (uint32_t i: victims)
	{
		if (residentBytes_ + bytes <= budget_)
		{
			break;
		}
		Queue(i, EvictMip(textures_[i]));
	}
	return residentBytes_ + bytes <= budget_;
}

void TextureStreamer::SetResident(Texture &texture, uint32_t mip)
{
	residentBytes_ = residentBytes_ - texture.bytes + texture.gpuBytes[mip];
	texture.bytes = texture.gpuBytes[mip];
	texture.residentMip = mip;
}

void TextureStreamer::Queue(uint32_t index, uint32_t mip)
{
	Texture &texture = textures_[index];
	const Job job = { index, mip, texture.residentMip, texture.image.mipOffsets.back() - texture.image.mipOffsets[mip] };
	texture.busy = true;
	SetResident(texture, mip); // the budget counts it as done from now on
	++jobsInFlight_;
	bytesInFlight_ += job.readBytes;
	{
		std::lock_guard lock(mutex_);
		jobs_.push_back(job);
	}
	wake_.notify_one();
}

void TextureStreamer::SwapFinished()
{
	std::vector<Finished> finished;
	{
		std::lock_guard lock(mutex_);
		finished.swap(finished_);
	}

	// Frames already submitted still read the old textures through their own copies of the descriptors.
	const QueueSyncPoint graphics = rc_->GetLastSyncPoint(QueueType::Graphics);
	const QueueSyncPoint compute = rc_->GetLastSyncPoint(QueueType::Compute);
	for (Finished &done: finished)
	{
		const Job &job = done.job;
		Texture &texture = textures_[job.texture];
		texture.busy = false;
		--jobsInFlight_;
		bytesInFlight_ -= job.readBytes;
		if (!done.texture)
		{
			SetResident(texture, job.previousMip); // it still has what it had
			continue;
		}
		const ResourceHandle fresh = rc_->AttachTexture(std::move(done.texture), ResourceViewType::ShaderResource);
		rc_->SwapTextures(texture.handle, fresh);
		retired_.push_back({ fresh, graphics, compute });
		++(job.mip < job.previousMip ? loads_ : evictions_);
		readBytes_ += job.readBytes;
	}
}

void TextureStreamer::LoaderMain()
{
	std::vector<uint8_t> pixels;
	std::vector<TextureMipData> mips;
	std::unique_lock lock(mutex_);
	while (true)
	{
		wake_.wait(lock, [&] { return quit_ || !jobs_.empty(); });
		if (quit_)
		{
			return;
		}
		const Job job = jobs_.front();
		jobs_.pop_front();
		lock.unlock();

		// The read, the texture and its upload all happen here; the main thread only swaps it in.
		Finished done = { job, nullptr };
		const Texture &texture = textures_[job.texture];
		if (!ReadMips(files_[texture.file], texture.offset, texture.image, job.mip, pixels, mips))
		{
			logw("TextureStreamer: failed to read mips from '{}'", filePaths_[texture.file].string());
		}
		else
		{
			try
			{
				done.texture = rc_->CreateDetachedTexture(MipChainDesc(texture.image, job.mip), mips);
			}
			catch (const std::exception &e)
			{
				logw("TextureStreamer: failed to make a texture: {}", e.what());
			}
		}

		lock.lock();
		finished_.push_back(std::move(done));
	}
}

void TextureStreamer::FlushUploads()
{
	if (batch_ != InvalidUploadBatchHandle)
	{
		rc_->EndUpload(batch_); // waits for the copy queue
		batch_ = InvalidUploadBatchHandle;
		batchBytes_ = 0;
	}
}
