#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <memory>

#include "block_material.h"
#include "raylib.h"

inline constexpr int chunkSize = 16;
inline constexpr int chunkVolume = chunkSize * chunkSize * chunkSize;
inline constexpr int chunksY = 8;
inline constexpr int maxDivisions = 256;

using EditKey = std::array<int, 4>;  // Column X/Z, vertical layer, local standard cell.

struct Octants;

struct VoxelCell
{
    BlockId block = BlockId::Air;
    std::shared_ptr<const Octants> children;
};

struct Octants
{
    std::array<VoxelCell, 8> cells;
};

using EditJournal = std::map<EditKey, VoxelCell>;

struct SavedPlayer
{
    Vector3 eye{};
    Vector3 forward{};
    bool flying = false;
};

struct WorldSave
{
    int divisions = 0;
    std::uint32_t seed = 0;
    SavedPlayer player;
    EditJournal edits;
};

enum class LoadWorldResult { Loaded, Missing, Invalid, IoError };

LoadWorldResult ReadWorldSave(const std::filesystem::path& path, WorldSave& save);
bool WriteWorldSave(const std::filesystem::path& path, int divisions, std::uint32_t seed,
                    const SavedPlayer& player, const EditJournal& edits);
