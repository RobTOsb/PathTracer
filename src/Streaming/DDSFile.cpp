#include "DDSFile.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace
{
	constexpr uint32_t kMagic = 0x20534444; // "DDS "
	constexpr uint32_t kFourCCFlag = 0x4; // DDPF_FOURCC
	constexpr uint32_t kRGBFlag = 0x40; // DDPF_RGB
	constexpr uint32_t kCubeOrVolume = 0x200 | 0x200000; // DDSCAPS2_CUBEMAP, DDSCAPS2_VOLUME
	constexpr uint32_t kTexture2D = 3; // D3D10_RESOURCE_DIMENSION_TEXTURE2D
	constexpr uint32_t kTextureCube = 0x4; // DDS_RESOURCE_MISC_TEXTURECUBE

	struct PixelFormat
	{
		uint32_t size, flags, fourCC, rgbBitCount, rMask, gMask, bMask, aMask;
	};

	struct Header
	{
		uint32_t magic;
		uint32_t size, flags, height, width, pitchOrLinearSize, depth, mipMapCount;
		uint32_t reserved1[11];
		PixelFormat pixelFormat;
		uint32_t caps, caps2, caps3, caps4, reserved2;
	};

	struct HeaderDX10
	{
		uint32_t dxgiFormat, resourceDimension, miscFlag, arraySize, miscFlags2;
	};

	static_assert(sizeof(Header) + sizeof(HeaderDX10) == kDDSHeaderBytes);

	constexpr uint32_t FourCC(const char (&code)[5])
	{
		return uint32_t(uint8_t(code[0])) | uint32_t(uint8_t(code[1])) << 8 | uint32_t(uint8_t(code[2])) << 16 |
			   uint32_t(uint8_t(code[3])) << 24;
	}

	// The format of a header without the DX10 extension, or unknown.
	DXGI_FORMAT LegacyFormat(const PixelFormat &format)
	{
		if (format.flags & kFourCCFlag)
		{
			switch (format.fourCC)
			{
				case FourCC("DXT1"): return DXGI_FORMAT_BC1_UNORM;
				case FourCC("DXT2"):
				case FourCC("DXT3"): return DXGI_FORMAT_BC2_UNORM;
				case FourCC("DXT4"):
				case FourCC("DXT5"): return DXGI_FORMAT_BC3_UNORM;
				case FourCC("ATI1"):
				case FourCC("BC4U"): return DXGI_FORMAT_BC4_UNORM;
				case FourCC("ATI2"):
				case FourCC("BC5U"): return DXGI_FORMAT_BC5_UNORM;
				default: return DXGI_FORMAT_UNKNOWN;
			}
		}
		if ((format.flags & kRGBFlag) && format.rgbBitCount == 32 && format.gMask == 0xFF00)
		{
			if (format.rMask == 0xFF && format.bMask == 0xFF0000)
				return DXGI_FORMAT_R8G8B8A8_UNORM;
			if (format.rMask == 0xFF0000 && format.bMask == 0xFF)
				return DXGI_FORMAT_B8G8R8A8_UNORM;
		}
		return DXGI_FORMAT_UNKNOWN;
	}
} // namespace

bool ReadDDSHeader(FILE *file, uint64_t offset, DDSImage &image)
{
	Header header = {};
	if (_fseeki64(file, static_cast<int64_t>(offset), SEEK_SET) != 0 || fread(&header, sizeof(header), 1, file) != 1 ||
		header.magic != kMagic || header.size != 124 || (header.caps2 & kCubeOrVolume) != 0)
	{
		return false;
	}

	DXGI_FORMAT format = LegacyFormat(header.pixelFormat);
	uint64_t position = sizeof(Header);
	if ((header.pixelFormat.flags & kFourCCFlag) && header.pixelFormat.fourCC == FourCC("DX10"))
	{
		HeaderDX10 dx10 = {};
		if (fread(&dx10, sizeof(dx10), 1, file) != 1 || dx10.resourceDimension != kTexture2D || dx10.arraySize > 1 ||
			(dx10.miscFlag & kTextureCube) != 0)
		{
			return false;
		}
		format = static_cast<DXGI_FORMAT>(dx10.dxgiFormat);
		position += sizeof(dx10);
	}
	if (format == DXGI_FORMAT_UNKNOWN || DirectX::IsTypeless(format) || header.width == 0 || header.height == 0 ||
		header.width > 16384 || header.height > 16384)
	{
		return false;
	}

	image.width = header.width;
	image.height = header.height;
	image.format = static_cast<Format>(format);
	// A header without DDSD_MIPMAPCOUNT says 0, which is one mip.
	const uint32_t fullChain = std::bit_width(std::max(header.width, header.height));
	const uint32_t mipCount = std::clamp(header.mipMapCount, 1u, fullChain);
	image.mips.resize(mipCount);
	image.mipOffsets.resize(mipCount + 1);
	for (uint32_t m = 0; m < mipCount; ++m)
	{
		size_t rowPitch = 0;
		size_t slicePitch = 0;
		if (FAILED(DirectX::ComputePitch(
					format, std::max(header.width >> m, 1u), std::max(header.height >> m, 1u), rowPitch, slicePitch)))
		{
			return false;
		}
		image.mips[m].rowPitch = static_cast<uint32_t>(rowPitch);
		image.mips[m].rowCount = static_cast<uint32_t>(slicePitch / rowPitch); // rows of blocks when compressed
		image.mipOffsets[m] = position;
		position += slicePitch;
	}
	image.mipOffsets[mipCount] = position;
	return true;
}

std::vector<uint8_t> MakeDDSHeader(uint32_t width, uint32_t height, uint32_t mipCount, Format format)
{
	Header header = {};
	header.magic = kMagic;
	header.size = 124;
	header.flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000; // CAPS, HEIGHT, WIDTH, PIXELFORMAT, MIPMAPCOUNT
	header.height = height;
	header.width = width;
	header.mipMapCount = mipCount;
	header.pixelFormat.size = sizeof(PixelFormat);
	header.pixelFormat.flags = kFourCCFlag;
	header.pixelFormat.fourCC = FourCC("DX10");
	header.caps = 0x1000 | 0x400000 | 0x8; // TEXTURE, MIPMAP, COMPLEX

	HeaderDX10 dx10 = {};
	dx10.dxgiFormat = static_cast<uint32_t>(format);
	dx10.resourceDimension = kTexture2D;
	dx10.arraySize = 1;

	std::vector<uint8_t> bytes(kDDSHeaderBytes);
	std::memcpy(bytes.data(), &header, sizeof(header));
	std::memcpy(bytes.data() + sizeof(header), &dx10, sizeof(dx10));
	return bytes;
}
