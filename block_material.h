#pragma once

#include <array>
#include <cstdint>

enum class BlockId : std::uint8_t { Air, Terrain, Glass, Water, Light };

enum BlockFlag : unsigned
{
    SOLID = 1u << 0,
    TRANSPARENT = 1u << 1,
    WATER = 1u << 2,
    EMISSIVE = 1u << 3
};

struct BlockMaterial
{
    std::array<float, 3> albedo;
    float roughness;
    float metallic;
    float emissiveIntensity;
    float opacity;
    float ior;
    unsigned flags;
};

// Linear-color tints. The renderer uploads the same table that collision and meshing use.
inline constexpr std::array<BlockMaterial, 5> blockMaterials{{
    {{0.0f, 0.0f, 0.0f}, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0},
    {{0.24f, 0.43f, 0.102f}, 0.83f, 0.0f, 0.0f, 1.0f, 1.0f, SOLID},
    {{0.72f, 0.92f, 0.98f}, 0.08f, 0.0f, 0.0f, 0.24f, 1.52f, SOLID | TRANSPARENT},
    {{0.025f, 0.30f, 0.44f}, 0.14f, 0.0f, 0.0f, 0.40f, 1.333f, TRANSPARENT | WATER},
    {{1.0f, 0.67f, 0.26f}, 0.49f, 0.0f, 5.5f, 1.0f, 1.0f, SOLID | EMISSIVE}
}};

constexpr const BlockMaterial& MaterialFor(BlockId block)
{
    return blockMaterials[static_cast<unsigned>(block)];
}

constexpr bool HasBlockFlag(BlockId block, BlockFlag flag)
{
    return (MaterialFor(block).flags & flag) != 0;
}
