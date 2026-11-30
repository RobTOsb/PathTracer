#pragma once

#include "RenderContext.h"

#include <cstdint>
#include <cstdio>
#include <vector>

inline constexpr uint32_t kDDSHeaderBytes = 4 + 124 + 20;

struct DDSImage
{
	uint32_t width = 0;
	uint32_t height = 0;
	Format format = Format::Unknown; // any DXGI format, by number
	std::vector<TextureMipData> mips; // the row pitch and row count of each, no pixels
	std::vector<uint64_t> mipOffsets; // from the image's first byte, one per mip and one past the last

	uint32_t MipCount() const
	{
		return static_cast<uint32_t>(mips.size());
	}
};

// Reads the header of the DDS image offset bytes into file. 2D images only: DX10 headers, the DXT1-5, ATI1-2 and
// BC4-5 FourCCs, and 32-bit RGBA/BGRA.
bool ReadDDSHeader(FILE *file, uint64_t offset, DDSImage &image);

// The DX10 header of a 2D DDS whose mips follow it tightly packed, kDDSHeaderBytes long.
std::vector<uint8_t> MakeDDSHeader(uint32_t width, uint32_t height, uint32_t mipCount, Format format);
