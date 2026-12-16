#pragma once

#include <array>
#include <cstdint>

#include "block_material.h"

namespace terrain
{
constexpr std::uint32_t defaultSeed = 1337;
constexpr int waterLevel = 24;
constexpr int topsoilDepth = 4;

// Called for solid cells. The surface height is the first block above the ground.
constexpr BlockId SurfaceMaterial(int y, int surface)
{
    if (y == surface - 1 && surface >= waterLevel)
        return BlockId::Grass;
    return y >= surface - topsoilDepth ? BlockId::Dirt : BlockId::Stone;
}

struct CaveSpan
{
    int bottom = 0;
    int top = 0;  // Exclusive.
};

struct ColumnProfile
{
    int height;
    std::array<CaveSpan, 3> caves{};

    bool IsSolid(int y) const;
    int SurfaceHeight() const;
};

ColumnProfile SampleColumn(int x, int z, int worldHeight, std::uint32_t seed);
int SurfaceHeightAt(int x, int z, int worldHeight, std::uint32_t seed);
}
