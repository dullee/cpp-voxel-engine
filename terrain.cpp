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
}

int HeightAt(int x, int z, int worldHeight, std::uint32_t seed)
{
    float frequency = 0.035f;
    float amplitude = 1.0f;
    float totalAmplitude = 0.0f;
    float noise = 0.0f;
    for (int octave = 0; octave < 4; ++octave)
    {
        noise += Perlin(x * frequency, z * frequency, seed) * amplitude;
        totalAmplitude += amplitude;
        frequency *= 2.0f;
        amplitude *= 0.5f;
    }

    const float height = worldHeight * (0.5f + 0.7f * noise / totalAmplitude);
    return std::clamp(static_cast<int>(std::round(height)), 1, worldHeight);
}
}
