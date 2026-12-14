#include "terrain.h"

#include <algorithm>
#include <cmath>

namespace terrain
{
namespace
{
std::uint32_t LatticeHash(int x, int z, std::uint32_t seed)
{
    auto hash = seed ^ (static_cast<std::uint32_t>(x) * 0x9e3779b1u) ^
                (static_cast<std::uint32_t>(z) * 0x85ebca77u);
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    hash *= 0x846ca68bu;
    return hash ^ (hash >> 16);
}

float GradientDot(int x, int z, float dx, float dz, std::uint32_t seed)
{
    constexpr float diagonal = 0.70710678f;
    constexpr float gradients[8][2] = {
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
        {diagonal, diagonal}, {-diagonal, diagonal}, {diagonal, -diagonal}, {-diagonal, -diagonal},
    };
    const auto& gradient = gradients[LatticeHash(x, z, seed) & 7u];
    return dx * gradient[0] + dz * gradient[1];
}

float Fade(float t)
{
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

float Lerp(float a, float b, float t)
{
    return a + (b - a) * t;
}

float Perlin(float x, float z, std::uint32_t seed)
{
    const int x0 = static_cast<int>(std::floor(x));
    const int z0 = static_cast<int>(std::floor(z));
    const float dx = x - x0;
    const float dz = z - z0;
    const float u = Fade(dx);
    const float v = Fade(dz);

    const float low = Lerp(GradientDot(x0, z0, dx, dz, seed),
                           GradientDot(x0 + 1, z0, dx - 1.0f, dz, seed), u);
    const float high = Lerp(GradientDot(x0, z0 + 1, dx, dz - 1.0f, seed),
                            GradientDot(x0 + 1, z0 + 1, dx - 1.0f, dz - 1.0f, seed), u);
    return Lerp(low, high, v);
}

int MountainHeight(float x, float z, int worldHeight, std::uint32_t seed)
{
    const float hills = 9.0f * Perlin(x * 0.022f, z * 0.022f, seed) +
                        4.0f * Perlin(x * 0.053f, z * 0.053f, seed) +
                        2.0f * Perlin(x * 0.110f, z * 0.110f, seed);
    const float belt = Perlin(x * 0.0045f, z * 0.0045f, seed ^ 0x368a9db5u);
    const float strength = Fade(std::clamp((belt + 0.07f) / 0.35f, 0.0f, 1.0f));
    const float ridge = 1.0f - std::abs(Perlin(x * 0.016f, z * 0.016f, seed ^ 0xb75183e3u));
    const float roughness = 10.0f * Perlin(x * 0.047f, z * 0.047f, seed ^ 0x692be725u);
    const float height = 25.0f + hills + strength * (14.0f + 60.0f * ridge * ridge + roughness);
    return std::clamp(static_cast<int>(std::round(height)), 1, worldHeight);
}

CaveSpan Tunnel(float x, float z, std::uint32_t seed, float frequency, float baseHeight, float radius)
{
    // The zero contours of Perlin noise trace the tunnels. Slice an oval cross-section by distance
    // from the contour and use independent noise to bend the tunnel up and down.
    const float across = std::abs(Perlin(x * frequency, z * frequency, seed));
    constexpr float width = 0.14f;
    if (across >= width)
        return {};

    const float offset = across / width;
    const float halfHeight = radius * std::sqrt(1.0f - offset * offset);
    const float center = baseHeight + 13.0f * Perlin(x * 0.018f, z * 0.018f, seed ^ 0x5185ecb3u);
    const int bottom = static_cast<int>(std::ceil(center - halfHeight - 0.5f));
    const int top = static_cast<int>(std::ceil(center + halfHeight - 0.5f));
    return {std::max(2, bottom), top};
}

bool IsEntranceSite(int x, int z, std::uint32_t seed)
{
    constexpr int spacing = 64;
    constexpr int radius = 3;
    const int cellX = x / spacing - (x % spacing < 0);
    const int cellZ = z / spacing - (z % spacing < 0);
    const auto hash = LatticeHash(cellX, cellZ, seed ^ 0x7e05bd21u);
    if ((hash & 1u) == 0)
        return false;
    const int dx = x - cellX * spacing - (8 + static_cast<int>((hash >> 8) % 48u));
    const int dz = z - cellZ * spacing - (8 + static_cast<int>((hash >> 16) % 48u));
    return dx * dx + dz * dz <= radius * radius;
}
}

bool ColumnProfile::IsSolid(int y) const
{
    if (y < 0 || y >= height)
        return false;
    for (const CaveSpan& cave : caves)
        if (y >= cave.bottom && y < cave.top)
            return false;
    return true;
}

int ColumnProfile::SurfaceHeight() const
{
    int surface = height;
    while (surface > 0 && !IsSolid(surface - 1))
        --surface;
    return surface;
}

ColumnProfile SampleColumn(int x, int z, int worldHeight, std::uint32_t seed)
{
    const float worldX = static_cast<float>(x);
    const float worldZ = static_cast<float>(z);
    ColumnProfile profile{
        MountainHeight(worldX, worldZ, worldHeight, seed),
        {Tunnel(worldX, worldZ, seed ^ 0xc914ad53u, 0.044f, 9.0f, 4.0f),
         Tunnel(worldX, worldZ, seed ^ 0x97ef026bu, 0.030f, 20.0f, 6.0f),
         Tunnel(worldX, worldZ, seed ^ 0xe1c63547u, 0.027f, 74.0f, 6.0f)}
    };
    if (std::none_of(profile.caves.begin(), profile.caves.end(), [&](const CaveSpan& cave) {
        return cave.bottom < std::min(cave.top, profile.height);
    }))
        return profile;

    // The roof follows the lowest nearby ground, so tunnels stay enclosed even at steep cliff faces.
    constexpr int roofThickness = 3;
    const int roof = std::min({profile.height,
        MountainHeight(worldX - 1, worldZ, worldHeight, seed), MountainHeight(worldX + 1, worldZ, worldHeight, seed),
        MountainHeight(worldX, worldZ - 1, worldHeight, seed), MountainHeight(worldX, worldZ + 1, worldHeight, seed)
    }) - roofThickness;
    CaveSpan* entrance = nullptr;
    for (CaveSpan& cave : profile.caves)
    {
        cave.top = std::min(cave.top, roof);
        // Choose the highest walkable nearby tunnel, and only cut through a short stretch of roof.
        if (cave.top >= cave.bottom + 3 && profile.height - cave.top <= 12 &&
            (!entrance || cave.top > entrance->top))
            entrance = &cave;
    }
    if (entrance && IsEntranceSite(x, z, seed))
        entrance->top = profile.height;
    return profile;
}

int SurfaceHeightAt(int x, int z, int worldHeight, std::uint32_t seed)
{
    if (IsEntranceSite(x, z, seed))
        return SampleColumn(x, z, worldHeight, seed).SurfaceHeight();
    return MountainHeight(static_cast<float>(x), static_cast<float>(z), worldHeight, seed);
}
}
