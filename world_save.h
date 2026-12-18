#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>

#include "block_material.h"
#include "raylib.h"
#include "voxel_items.h"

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
    std::optional<WorldItems> items;  // Version 1 saves predate the item system.
    bool needsStarterPickaxe = true;
    bool needsStarterWorkstation = true;
    bool flatTerrain = false;
    bool needsStarterPistol = true;
    bool needsPracticeCover = true;
};

enum class LoadWorldResult { Loaded, Missing, Invalid, IoError };

LoadWorldResult ReadWorldSave(const std::filesystem::path& path, const ItemRegistry& registry, WorldSave& save);
bool WriteWorldSave(const std::filesystem::path& path, int divisions, std::uint32_t seed,
                    const SavedPlayer& player, const EditJournal& edits, const ItemRegistry& registry,
                    const WorldItems& items, bool flatTerrain = false);
