#pragma once

#include "RenderContext.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <span>
#include <type_traits>
#include <vector>


// Bump when the layout or anything baked into the tables changes, so older files are rebuilt.
// 2: textures shared by materials are stored once.
// 3: textures store their format, BC7 where they could be compressed.
// 4: rebuilds the version 3 files, whose BC7 blocks the encoder wrote as zeros.
// 5: transmissive materials thin-walled (kThinWalledTransmission in RenderGPUScene.cpp).
// 6: thin-walled from EXT_materials_thin_wall only, diffuse transmission in GpuMaterial (128 bytes).
// 7: primitives without TEXCOORD_0 or indices load instead of being skipped.
// 8: KHR_materials_anisotropy in GpuMaterial (anisotropy, anisotropyTexture in place of the pads).
// 9: EXT_materials_subsurface, GpuMaterial 144 bytes (subsurface radius and anisotropy).
// 10: EXT_materials_subsurface in the Blender exporter's schema, GpuMaterial 160 bytes (subsurface radius
//     and scale textures, weight and scale texture channels).
// 11: instance world matrices include their parent nodes' transforms.
// 12: GpuMaterial packed to 96 bytes (half factors).
// 13: opacity micromaps of the alpha-tested primitives (kOpacityMicromap* in RenderGPUScene.cpp).
// 14: thin-walled subsurface from EXT_materials_subsurface, KHR_materials_diffuse_transmission dropped.
// 15: KHR_materials_sheen, GpuMaterial 128 bytes.
// 16: KHR_texture_transform and the textures' UV set baked into the vertex UVs.
// 17: KHR_materials_clearcoat in GpuMaterial's last four dwords.
// 18: KHR_materials_volume attenuation colour and distance in GpuMaterial.
// 19: KHR_materials_specular, GpuMaterial 144 bytes.
// 20: alpha-blended primitives get no opacity micromaps (they were baked as masks at half their alpha).
// 21: alpha-blended primitives get micromaps again: transparent where alpha < 1/255, unknown where partly there.
// 22: a blended surface's unknown micro-triangles lean the way its alpha cut at 0.5 does, for 2-state shadow rays.
// 23: glTF node animations (RenderGPUScene's animation tables).
// 24: the glTF camera the view can follow (RenderGPUScene::sceneCameras_).
// 25: blended surfaces cut below alpha 16/255 instead of 1/255 (kBlendMinOpacity).
// 26: every perspective glTF camera (RenderGPUScene::sceneCameras_), the still ones as views to choose from.
// 27: the medium outside an interface (pbrt's medium_interface) in GpuMaterial, 152 bytes.
// 28: spot lights in RenderGPUScene::punctualLights_ (direction, cone angles).
// 29: glTF skins (Animation::Skin, Joint, SkinnedPrimitive, VertexInfluence tables); skin joints and anchors are posed
//     nodes.
// 30: TRANSMISSION_TEXTURED_TINT in GpuMaterial's transmission flags (the bit was the old baked pass-through flag).
//     The patterned pane guides that read it are gone; the bit is left in version 30 caches, unread.
// 31: each texture is a DDS image (header, then its mips) that TextureStreamer streams from; specular textures
// remapped. 32: morph targets (Animation::MorphSet, MorphTarget, MorphDelta tables, weights channels); SkinnedPrimitive
// may have
//     no skin, Channel has a component count.
// 33: cluster LOD hierarchies of the large static primitives (ClusterLod::Tables), their clusters' indices appended to
//     the index stream.
constexpr uint32_t kSceneCacheVersion = 33;

struct SceneCacheTexture
{
	uint64_t offset; // of its DDS image in the file (kDDSHeaderBytes, then the mips)
	uint32_t width;
	uint32_t height;
	uint32_t mipLevels;
	Format format; // R8G8B8A8_UNORM(_SRGB) or BC7_UNORM(_SRGB)
};

// The tightly packed rows of one mip (texels, or 4x4 blocks for BC7), with no pixels.
TextureMipData SceneCacheMipLayout(const SceneCacheTexture &texture, uint32_t mip);
uint64_t SceneCacheMipBytes(const SceneCacheTexture &texture, uint32_t mip);
uint64_t SceneCacheTextureBytes(const SceneCacheTexture &texture);

class SceneCacheWriter
{
public:
	SceneCacheWriter() = default;
	~SceneCacheWriter();

	SceneCacheWriter(const SceneCacheWriter &) = delete;
	SceneCacheWriter &operator=(const SceneCacheWriter &) = delete;

	bool Open(const std::filesystem::path &path);

	uint32_t AddTexture(uint32_t width, uint32_t height, Format format, std::span<const TextureMipData> mips);

	template<typename T>
	void Table(const std::vector<T> &table)
	{
		static_assert(std::is_trivially_copyable_v<T>);
		WriteTable(table.data(), table.size(), sizeof(T));
	}

	template<typename T>
	void Value(const T &value)
	{
		static_assert(std::is_trivially_copyable_v<T>);
		WriteTable(&value, 1, sizeof(T));
	}

	bool Finish();

	const std::filesystem::path &GetPath() const
	{
		return path_;
	}

	const std::vector<SceneCacheTexture> &GetTextures() const
	{
		return textures_;
	}

private:
	void Write(const void *data, uint64_t size);
	void WriteTable(const void *data, uint64_t count, uint32_t elementSize);

	std::filesystem::path path_;
	std::filesystem::path tempPath_;
	FILE *file_ = nullptr;
	uint64_t position_ = 0;
	uint64_t tableOffset_ = 0; // 0 until the first table
	std::vector<SceneCacheTexture> textures_;
	bool failed_ = false;
};

class SceneCacheReader
{
public:
	SceneCacheReader() = default;
	~SceneCacheReader();

	SceneCacheReader(const SceneCacheReader &) = delete;
	SceneCacheReader &operator=(const SceneCacheReader &) = delete;

	bool Open(const std::filesystem::path &path);

	template<typename T>
	void Table(std::vector<T> &table)
	{
		static_assert(std::is_trivially_copyable_v<T>);
		uint64_t count = 0;
		if (!ReadTableHeader(sizeof(T), count))
		{
			table.clear();
			return;
		}
		table.resize(count);
		Read(table.data(), count * sizeof(T));
	}

	template<typename T>
	void Value(T &value)
	{
		static_assert(std::is_trivially_copyable_v<T>);
		uint64_t count = 0;
		if (ReadTableHeader(sizeof(T), count) && count == 1)
		{
			Read(&value, sizeof(T));
		}
		else
		{
			failed_ = true;
		}
	}

	// True when every table was read whole and the last ended where the directory begins.
	bool EndTables();

	const std::vector<SceneCacheTexture> &GetTextures() const
	{
		return textures_;
	}

private:
	bool ReadTableHeader(uint32_t elementSize, uint64_t &count);
	void Read(void *data, uint64_t size);

	FILE *file_ = nullptr;
	uint64_t position_ = 0;
	uint64_t directoryOffset_ = 0;
	std::vector<SceneCacheTexture> textures_;
	bool failed_ = false;
};
