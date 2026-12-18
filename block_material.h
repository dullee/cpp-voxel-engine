#pragma once

#include <array>
#include <cstdint>

// IDs are stored in world saves. Grass keeps the original terrain ID.
enum class BlockId : std::uint8_t { Air = 0, Grass = 1, Glass = 2, Water = 3, Light = 4, Dirt = 5, Stone = 6, Workstation = 7 };

enum BlockFlag : unsigned
{
    SOLID = 1u << 0,
    TRANSPARENT = 1u << 1,
    WATER = 1u << 2,
    EMISSIVE = 1u << 3
};

enum class MiningTool : std::uint8_t { Hand, Pickaxe };

struct BlockMaterial
{
    std::array<float, 3> albedo;
    float roughness;
    float metallic;
    float emissiveIntensity;
    float opacity;
    float ior;
    unsigned flags;
    float hardness = 0.0f; // Seconds to break at mining speed 1.
    MiningTool requiredTool = MiningTool::Hand;
};

// Linear-color tints. The renderer uploads the same table that collision and meshing use.
inline constexpr std::array<BlockMaterial, 8> blockMaterials{{
    {{0.0f, 0.0f, 0.0f}, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0},
    {{0.24f, 0.43f, 0.102f}, 0.83f, 0.0f, 0.0f, 1.0f, 1.0f, SOLID, 0.24f},
    {{0.72f, 0.92f, 0.98f}, 0.08f, 0.0f, 0.0f, 0.24f, 1.52f, SOLID | TRANSPARENT, 0.55f},
    {{0.025f, 0.30f, 0.44f}, 0.14f, 0.0f, 0.0f, 0.40f, 1.333f, TRANSPARENT | WATER},
    {{1.0f, 0.67f, 0.26f}, 0.49f, 0.0f, 5.5f, 1.0f, 1.0f, SOLID | EMISSIVE, 1.5f, MiningTool::Pickaxe},
    {{0.29f, 0.135f, 0.062f}, 0.94f, 0.0f, 0.0f, 1.0f, 1.0f, SOLID, 0.28f},
    {{0.27f, 0.29f, 0.32f}, 0.87f, 0.0f, 0.0f, 1.0f, 1.0f, SOLID, 1.2f, MiningTool::Pickaxe},
    {{0.53f, 0.30f, 0.12f}, 0.85f, 0.0f, 0.0f, 1.0f, 1.0f, SOLID, 0.8f}
}};

constexpr const BlockMaterial& MaterialFor(BlockId block)
{
    return blockMaterials[static_cast<unsigned>(block)];
}

constexpr bool HasBlockFlag(BlockId block, BlockFlag flag)
{
    return (MaterialFor(block).flags & flag) != 0;
}
