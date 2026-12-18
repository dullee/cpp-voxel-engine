#pragma once

#include <array>
#include <filesystem>

#include "block_material.h"

enum class BlockTextureLayer : unsigned char
{
    GrassTop, GrassSide, Dirt, Stone, Glass, Water, Light, Workstation, Count
};

struct BlockFaceTextures
{
    BlockTextureLayer top;
    BlockTextureLayer side;
    BlockTextureLayer bottom;
};

inline constexpr std::array<BlockFaceTextures, blockMaterials.size()> blockFaceTextures{{
    {BlockTextureLayer::Dirt, BlockTextureLayer::Dirt, BlockTextureLayer::Dirt},  // Air has no faces.
    {BlockTextureLayer::GrassTop, BlockTextureLayer::GrassSide, BlockTextureLayer::Dirt},
    {BlockTextureLayer::Glass, BlockTextureLayer::Glass, BlockTextureLayer::Glass},
    {BlockTextureLayer::Water, BlockTextureLayer::Water, BlockTextureLayer::Water},
    {BlockTextureLayer::Light, BlockTextureLayer::Light, BlockTextureLayer::Light},
    {BlockTextureLayer::Dirt, BlockTextureLayer::Dirt, BlockTextureLayer::Dirt},
    {BlockTextureLayer::Stone, BlockTextureLayer::Stone, BlockTextureLayer::Stone},
    {BlockTextureLayer::Workstation, BlockTextureLayer::Workstation, BlockTextureLayer::Workstation}
}};

constexpr BlockTextureLayer FaceTexture(BlockId block, int axis, int direction)
{
    const auto& faces = blockFaceTextures[static_cast<unsigned>(block)];
    return axis == 1 ? (direction > 0 ? faces.top : faces.bottom) : faces.side;
}

// raylib DrawMesh uses texture units 0–11 for its material maps.
inline constexpr int blockTextureUnit = 12;

unsigned int LoadBlockTextureArray(const std::filesystem::path& folder);
void BindBlockTextureArray(unsigned int texture);
