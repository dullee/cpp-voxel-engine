#include "block_textures.h"

#include <algorithm>
#include <cmath>

#include "raylib.h"
#include "rlgl.h"

namespace
{
constexpr int tileSize = 16;
constexpr auto layerCount = static_cast<std::size_t>(BlockTextureLayer::Count);
constexpr unsigned int texture2DArray = 0x8C1A;     // GL_TEXTURE_2D_ARRAY
constexpr unsigned int rgba = 0x1908;               // GL_RGBA
constexpr int srgb8Alpha8 = 0x8C43;                  // GL_SRGB8_ALPHA8
constexpr unsigned int textureDepth = 0x8071;       // GL_TEXTURE_DEPTH
constexpr unsigned int textureMinFilter = 0x2801;   // GL_TEXTURE_MIN_FILTER
constexpr unsigned int textureMagFilter = 0x2800;   // GL_TEXTURE_MAG_FILTER
constexpr unsigned int textureWrapS = 0x2802;       // GL_TEXTURE_WRAP_S
constexpr unsigned int textureWrapT = 0x2803;       // GL_TEXTURE_WRAP_T
constexpr int nearest = 0x2600;                     // GL_NEAREST
constexpr int nearestMipmapLinear = 0x2702;         // GL_NEAREST_MIPMAP_LINEAR
constexpr int repeat = 0x2901;                      // GL_REPEAT

#ifdef _WIN32
#define BLOCK_GL_CALL __stdcall
#else
#define BLOCK_GL_CALL
#endif

struct TextureArrayApi
{
    using Generate = void (BLOCK_GL_CALL*)(int, unsigned int*);
    using Bind = void (BLOCK_GL_CALL*)(unsigned int, unsigned int);
    using Upload = void (BLOCK_GL_CALL*)(unsigned int, int, int, int, int, int, int,
                                        unsigned int, unsigned int, const void*);
    using Parameter = void (BLOCK_GL_CALL*)(unsigned int, unsigned int, int);
    using Mipmaps = void (BLOCK_GL_CALL*)(unsigned int);
    using GetLevel = void (BLOCK_GL_CALL*)(unsigned int, int, unsigned int, int*);

    Generate generate = reinterpret_cast<Generate>(rlGetProcAddress("glGenTextures"));
    Bind bind = reinterpret_cast<Bind>(rlGetProcAddress("glBindTexture"));
    Upload upload = reinterpret_cast<Upload>(rlGetProcAddress("glTexImage3D"));
    Parameter parameter = reinterpret_cast<Parameter>(rlGetProcAddress("glTexParameteri"));
    Mipmaps mipmaps = reinterpret_cast<Mipmaps>(rlGetProcAddress("glGenerateMipmap"));
    GetLevel getLevel = reinterpret_cast<GetLevel>(rlGetProcAddress("glGetTexLevelParameteriv"));
};

const TextureArrayApi& TextureApi()
{
    static const TextureArrayApi api;
    return api;
}

struct TextureSource
{
    const char* filename;
    BlockId base;
    float variation;
};

constexpr std::array<TextureSource, layerCount> sources{{
    {"grass_top.png", BlockId::Grass, 0.39f},
    {"grass_side.png", BlockId::Dirt, 0.40f},
    {"dirt.png", BlockId::Dirt, 0.42f},
    {"stone.png", BlockId::Stone, 0.35f},
    {"glass.png", BlockId::Glass, 0.07f},
    {"water.png", BlockId::Water, 0.08f},
    {"light.png", BlockId::Light, 0.32f},
    {"workstation.png", BlockId::Workstation, 0.20f}
}};

float Noise(unsigned int x, unsigned int y, unsigned int seed)
{
    auto value = x * 0x9E3779B9u ^ y * 0x85EBCA6Bu ^ seed * 0xC2B2AE35u;
    value = (value ^ (value >> 16)) * 0x7FEB352Du;
    return static_cast<float>((value ^ (value >> 15)) & 255u) / 255.0f;
}

unsigned char ToSrgbByte(float linear)
{
    linear = std::clamp(linear, 0.0f, 1.0f);
    const float srgb = linear <= 0.0031308f ? linear * 12.92f : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
    return static_cast<unsigned char>(std::lround(srgb * 255.0f));
}

Image DefaultTile(std::size_t layer)
{
    auto image = GenImageColor(tileSize, tileSize, WHITE);
    auto* pixels = static_cast<Color*>(image.data);
    if (!pixels)
        return image;
    const auto& source = sources[layer];
    for (int y = 0; y < tileSize; ++y)
        for (int x = 0; x < tileSize; ++x)
        {
            const auto seed = static_cast<unsigned int>(layer + 1);
            const float grain = Noise(x, y, seed) * 0.52f + Noise(x / 2, y / 2, seed + 11u) * 0.48f;
            auto base = source.base;
            if (layer == static_cast<std::size_t>(BlockTextureLayer::GrassSide) &&
                y < 3 + static_cast<int>(Noise(x / 2, 0, 7) * 3))
                base = BlockId::Grass;

            float shade = 1.0f + (grain * 2.0f - 1.0f) * source.variation;
            if (base == BlockId::Light && (x == 0 || x == tileSize - 1 || y == 0 || y == tileSize - 1))
                shade *= 0.40f;
            if (base == BlockId::Workstation)
            {
                if (x == 1 || x == 14 || y == 1 || y == 14)
                    shade *= 0.38f;
                else if (x > 2 && x < 13 && y > 2 && y < 13 && (x % 4 == 3 || y % 4 == 3))
                    shade *= 0.62f;
            }
            const auto& tint = MaterialFor(base).albedo;
            pixels[y * tileSize + x] = {ToSrgbByte(tint[0] * shade), ToSrgbByte(tint[1] * shade),
                                        ToSrgbByte(tint[2] * shade), 255};
        }
    return image;
}

Image LoadTile(const std::filesystem::path& folder, std::size_t layer)
{
    const auto path = (folder / sources[layer].filename).u8string();
    if (FileExists(path.c_str()))
    {
        auto image = LoadImage(path.c_str());
        if (IsImageValid(image))
        {
            ImageFormat(&image, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
            if (IsImageValid(image) && image.format == PIXELFORMAT_UNCOMPRESSED_R8G8B8A8)
                return image;
        }
        if (image.data)
            UnloadImage(image);
        TraceLog(LOG_WARNING, "Using the built-in block texture for %s", path.c_str());
    }
    return DefaultTile(layer);
}
}

unsigned int LoadBlockTextureArray(const std::filesystem::path& folder)
{
    const auto& gl = TextureApi();
    if (!gl.generate || !gl.bind || !gl.upload || !gl.parameter || !gl.mipmaps || !gl.getLevel)
        return 0;

    static_assert(sizeof(Color) == 4);
    std::array<Color, layerCount * tileSize * tileSize> pixels{};
    for (std::size_t layer = 0; layer < layerCount; ++layer)
    {
        const Image tile = LoadTile(folder, layer);
        if (!tile.data)
            return 0;
        const auto* source = static_cast<const Color*>(tile.data);
        auto* target = pixels.data() + layer * tileSize * tileSize;
        // Resample directly into the array. Image rows start at the top, so flip Y for vertical faces.
        for (std::size_t y = 0; y < tileSize; ++y)
        {
            const std::size_t sourceY = y * tile.height / tileSize;
            for (std::size_t x = 0; x < tileSize; ++x)
            {
                const std::size_t sourceX = x * tile.width / tileSize;
                target[(tileSize - 1 - y) * tileSize + x] = source[sourceY * tile.width + sourceX];
            }
        }
        UnloadImage(tile);
    }

    unsigned int texture = 0;
    gl.generate(1, &texture);
    if (!texture)
        return 0;
    rlActiveTextureSlot(0);
    gl.bind(texture2DArray, texture);
    gl.upload(texture2DArray, 0, srgb8Alpha8, tileSize, tileSize, static_cast<int>(layerCount), 0,
              rgba, RL_UNSIGNED_BYTE, pixels.data());
    int depth = 0;
    gl.getLevel(texture2DArray, 0, textureDepth, &depth);
    if (depth != static_cast<int>(layerCount))
    {
        gl.bind(texture2DArray, 0);
        rlUnloadTexture(texture);
        return 0;
    }
    gl.parameter(texture2DArray, textureMagFilter, nearest);
    gl.parameter(texture2DArray, textureMinFilter, nearestMipmapLinear);
    gl.parameter(texture2DArray, textureWrapS, repeat);
    gl.parameter(texture2DArray, textureWrapT, repeat);
    gl.mipmaps(texture2DArray);
    gl.bind(texture2DArray, 0);
    return texture;
}

void BindBlockTextureArray(unsigned int texture)
{
    rlActiveTextureSlot(blockTextureUnit);
    TextureApi().bind(texture2DArray, texture);
    rlActiveTextureSlot(0);
}
