#pragma once

#include <cstdint>

namespace terrain
{
constexpr std::uint32_t defaultSeed = 1337;

int HeightAt(int x, int z, int worldHeight, std::uint32_t seed);
}
