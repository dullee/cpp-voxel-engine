#pragma once

#include <array>
#include <cstdint>

namespace terrain
{
constexpr std::uint32_t defaultSeed = 1337;
constexpr int waterLevel = 24;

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
