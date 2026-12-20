#include <algorithm>
#include <array>
#include <bitset>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "block_material.h"
#include "block_textures.h"
#include "debug_hud.h"
#include "pause_menu.h"
#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include "raster_render_backend.h"
#include "terrain.h"
#include "terrain_gpu_upload.h"
#include "visibility.h"
#include "voxel_items.h"
#include "world_save.h"

namespace
{
constexpr int defaultDivisions = 8;
constexpr int defaultRenderDistance = 128;
constexpr int maxRenderDistance = 256;

constexpr int ColumnsInRadius(int radius)
{
    int count = 2 * radius + 1;
    int x = radius;
    for (int z = 1; z <= radius; ++z)
    {
        while (x * x + z * z > radius * radius)
            --x;
        count += 2 * (2 * x + 1);
    }
    return count;
}

constexpr int renderRegionSize = 4;
constexpr int columnsPerRenderRegion = renderRegionSize * renderRegionSize;
constexpr int renderRegionSide = renderRegionSize * chunkSize;
struct LodBand
{
    int firstChunk;
    int cellSize;  // In standard blocks.
};
constexpr std::array<LodBand, 5> lodBands{{{16, 2}, {28, 4}, {44, 8}, {80, 16}, {160, 32}}};
static_assert(renderRegionSide % lodBands.back().cellSize == 0);
// Include the far corners of regions in the detailed band and give the worker a short lead.
constexpr int maxDetailDistance = lodBands.front().firstChunk + 2 * renderRegionSize;
constexpr int maxDetailColumns = ColumnsInRadius(maxDetailDistance);
constexpr int maxLodRegionsPerAxis = 2 * maxRenderDistance / renderRegionSize + 2;
constexpr int lodReturnMargin = 2;  // Move closer by this many chunks before restoring detail.
constexpr int lodGroupHandoffDistance = lodBands.front().firstChunk + renderRegionSize;
constexpr int lodGroupSide = 4;  // In render regions.
constexpr int lodGroupCount = lodGroupSide * lodGroupSide;
using LodCellSizes = std::array<int, lodGroupCount>;
using LodMask = std::uint16_t;
constexpr LodMask fullLodMask = std::numeric_limits<LodMask>::max();
static_assert(columnsPerRenderRegion == std::numeric_limits<LodMask>::digits);
constexpr float editReach = 12.0f;
constexpr float playerRadius = 0.30f;
constexpr float playerHeight = 1.80f;
constexpr float eyeHeight = 1.62f;
constexpr float playerWalkSpeed = 5.0f;
constexpr float playerRunSpeed = 7.5f;
constexpr int playerMaxHealth = 100;
constexpr float contactTolerance = 0.0001f;
constexpr Vector3 eyeOffset{0.0f, eyeHeight, 0.0f};
using GridPosition = std::array<int, 3>;
using ColumnPosition = std::array<int, 2>;  // chunk X and Z

struct ChunkGeometry
{
    std::vector<Mesh> meshes;
    std::size_t opaqueCount = 0;
    BoundingBox bounds{};
    BoundingBox transparentBounds{};
    std::array<visibility::Occluder, 32> occluders{};
    std::size_t occluderCount = 0;
};

struct Chunk
{
    GridPosition origin{};
    std::bitset<chunkVolume> generatedSolid;
    std::bitset<chunkVolume> generatedGrass;
    std::bitset<chunkVolume> generatedDirt;
    std::bitset<chunkVolume> generatedWater;
    std::map<int, VoxelCell> editedCells;
    ChunkGeometry geometry;
    std::uint64_t pendingMeshRevision = 0;
};

using Column = std::array<Chunk, chunksY>;

struct RenderRegion
{
    std::array<const Column*, columnsPerRenderRegion> columns{};
    int loadedColumns = 0;
    int batchedChunks = 0;
    std::uint64_t revision = 0;
    std::uint64_t failedRevision = 0;
    bool ready = false;
    ChunkGeometry geometry;
    bool useLod = false;
};

struct LodTile
{
    LodMask wanted = 0;
    LodMask uploaded = 0;
    int wantedCellSize = 0;
    int uploadedCellSize = 0;
    int representedChunks = 0;
    bool failed = false;
    bool inGroup = false;
    bool batched = false;
    ChunkGeometry geometry;
};

struct LodGroup
{
    LodCellSizes wantedCellSizes{};
    LodCellSizes uploadedCellSizes{};
    bool failed = false;
    bool retiring = false;
    ChunkGeometry geometry;
};

struct PendingColumn
{
    ColumnPosition position;
    int rank = 0;
};

struct World
{
    const int divisions;
    const std::uint32_t seed;
    const bool flatTerrain = false;
    const int chunkVoxels = chunkSize * divisions;
    const float voxelSize = 1.0f / divisions;
    std::map<ColumnPosition, std::unique_ptr<Column>> columns;
    std::map<ColumnPosition, RenderRegion> renderRegions;
    std::map<ColumnPosition, LodTile> lodTiles;
    std::map<ColumnPosition, LodGroup> lodGroups;
    std::vector<ColumnPosition> lodPromotions;
    std::vector<ColumnPosition> lodGroupHandoffs;
    std::deque<std::vector<Mesh>> retiredRegionMeshes;
    std::uint64_t renderRevision = 0;
    EditJournal edits;
    std::uint64_t editRevision = 0;
    std::uint64_t terrainEditRevision = 0;
    std::vector<GridPosition> dirtyEditChunks;
    std::optional<ColumnPosition> streamCenter;
    int streamDistance = 0;
    std::set<ColumnPosition> detailOverrides;
    std::uint64_t detailEditRevision = 0;
    std::vector<PendingColumn> pendingColumns;
    double retryStreamingAt = 0.0;
};

struct MeshData
{
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<unsigned short> indices;
    std::vector<unsigned char> colors;
    bool transparent = false;
};

struct BlockHit
{
    GridPosition block;
    std::optional<GridPosition> placement;
    float distance = 0.0f;
};

struct BuildRegion
{
    GridPosition origin;
    int span;
};

struct AffectedChunks
{
    // Corner AO can reach all eight chunks that meet at a corner.
    static constexpr int capacity = 8;
    std::array<Chunk*, capacity> chunks{};
    int count = 0;
};

struct Player
{
    Vector3 feet{};
    float verticalVelocity = 0.0f;
    bool flying = false;
    bool swimming = false;
    bool grounded = false;
    bool running = false;
    int health = playerMaxHealth;
    float hurtFlash = 0.0f;
};

struct PlayerBounds
{
    std::array<float, 3> min;
    std::array<float, 3> max;
};

struct VoxelRange
{
    GridPosition first;
    GridPosition last;
};

std::optional<int> ParseVoxelDivisions(std::string_view size)
{
    if (size.substr(0, 2) == "1/")
        size.remove_prefix(2);
    if (size.empty())
        return std::nullopt;

    int divisions = 0;
    const auto [end, error] = std::from_chars(size.data(), size.data() + size.size(), divisions);
    if (error != std::errc{} || end != size.data() + size.size() || divisions < 1 ||
        divisions > maxDivisions || (divisions & (divisions - 1)) != 0)
    {
        return std::nullopt;
    }
    return divisions;
}

std::optional<std::uint32_t> ParseSeed(std::string_view text)
{
    if (text.empty())
        return std::nullopt;

    std::uint32_t seed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), seed);
    if (error != std::errc{} || end != text.data() + text.size())
        return std::nullopt;
    return seed;
}

int CellIndex(int x, int y, int z)
{
    return x + chunkSize * (y + chunkSize * z);
}

const VoxelCell& UniformCell(BlockId block)
{
    static const std::array<VoxelCell, blockMaterials.size()> cells{{
        {BlockId::Air}, {BlockId::Grass}, {BlockId::Glass}, {BlockId::Water}, {BlockId::Light},
        {BlockId::Dirt}, {BlockId::Stone}, {BlockId::Workstation}
    }};
    return cells[static_cast<unsigned>(block)];
}

BlockId GeneratedBlock(const Chunk& chunk, int index)
{
    if (!chunk.generatedSolid[index])
        return chunk.generatedWater[index] ? BlockId::Water : BlockId::Air;
    if (chunk.generatedGrass[index])
        return BlockId::Grass;
    return chunk.generatedDirt[index] ? BlockId::Dirt : BlockId::Stone;
}

const VoxelCell& ResidentCell(const Chunk& chunk, int index)
{
    if (!chunk.editedCells.empty())
    {
        if (const auto edit = chunk.editedCells.find(index); edit != chunk.editedCells.end())
            return edit->second;
    }
    return UniformCell(GeneratedBlock(chunk, index));
}

int FloorDivide(int value, int divisor)
{
    return value / divisor - (value % divisor < 0 ? 1 : 0);
}

int LocalCoordinate(int value, int size)
{
    const int remainder = value % size;
    return remainder < 0 ? remainder + size : remainder;
}

bool IsInsideWorld(const World& world, const GridPosition& position)
{
    return position[1] >= 0 && position[1] < chunksY * world.chunkVoxels;
}

ColumnPosition ColumnAt(const World& world, const GridPosition& position)
{
    return {FloorDivide(position[0], world.chunkVoxels), FloorDivide(position[2], world.chunkVoxels)};
}

int LocalCellIndex(const World& world, const GridPosition& position)
{
    return CellIndex(LocalCoordinate(position[0], world.chunkVoxels) / world.divisions,
                     LocalCoordinate(position[1], world.chunkVoxels) / world.divisions,
                     LocalCoordinate(position[2], world.chunkVoxels) / world.divisions);
}

EditKey MakeEditKey(const World& world, const GridPosition& position)
{
    const auto [x, z] = ColumnAt(world, position);
    return {x, z, position[1] / world.chunkVoxels, LocalCellIndex(world, position)};
}

Chunk* LoadedChunkAt(World& world, const GridPosition& position)
{
    if (!IsInsideWorld(world, position))
        return nullptr;

    const auto column = world.columns.find(ColumnAt(world, position));
    return column == world.columns.end() ? nullptr : &(*column->second)[position[1] / world.chunkVoxels];
}

BlockId GeneratedBlock(const World& world, const GridPosition& position)
{
    const int x = FloorDivide(position[0], world.divisions);
    const int z = FloorDivide(position[2], world.divisions);
    const auto profile = world.flatTerrain ? terrain::ColumnProfile{terrain::waterLevel} :
                         terrain::SampleColumn(x, z, chunksY * chunkSize, world.seed);
    const int y = position[1] / world.divisions;
    const int surface = profile.SurfaceHeight();
    if (profile.IsSolid(y))
        return terrain::SurfaceMaterial(y, surface);
    if (y < terrain::waterLevel && y >= surface)
        return BlockId::Water;
    return BlockId::Air;
}

int OctantIndex(const GridPosition& position, int half)
{
    const auto bit = static_cast<unsigned int>(half);
    return ((static_cast<unsigned int>(position[0]) & bit) != 0) |
           (((static_cast<unsigned int>(position[1]) & bit) != 0) << 1) |
           (((static_cast<unsigned int>(position[2]) & bit) != 0) << 2);
}

GridPosition OctantOrigin(GridPosition origin, int half, int octant)
{
    for (int axis = 0; axis < 3; ++axis)
        if (octant & (1 << axis))
            origin[axis] += half;
    return origin;
}

const VoxelCell* CellAtSpan(const VoxelCell* cell, const GridPosition& position, int divisions, int span)
{
    for (int half = divisions / 2; half >= span && cell->children; half /= 2)
        cell = &cell->children->cells[OctantIndex(position, half)];
    return cell;
}

const VoxelCell* CellAt(const World& world, const GridPosition& position, int span)
{
    if (!IsInsideWorld(world, position))
        return nullptr;

    const auto column = world.columns.find(ColumnAt(world, position));
    const VoxelCell* cell;
    if (column != world.columns.end())
    {
        const Chunk& chunk = (*column->second)[position[1] / world.chunkVoxels];
        cell = &ResidentCell(chunk, LocalCellIndex(world, position));
    }
    else
    {
        // Mesh seams and collision use the same logical blocks even when the neighbor is unloaded.
        const auto edit = world.edits.find(MakeEditKey(world, position));
        cell = edit != world.edits.end() ? &edit->second : &UniformCell(GeneratedBlock(world, position));
    }
    return CellAtSpan(cell, position, world.divisions, span);
}

bool HasVoxelFlag(const World& world, const GridPosition& position, BlockFlag flag)
{
    const VoxelCell* cell = CellAt(world, position, 1);
    return cell && HasBlockFlag(cell->block, flag);
}

VoxelCell ReplaceRegion(const VoxelCell& cell, int span, const BuildRegion& region, BlockId block)
{
    if (span == region.span)
        return {block, {}};

    // Copy only the edited path so the previous voxel tree can be restored if a mesh fails.
    auto children = cell.children ? std::make_shared<Octants>(*cell.children) : std::make_shared<Octants>();
    if (!cell.children && cell.block != BlockId::Air)
        children->cells.fill({cell.block, {}});

    const int half = span / 2;
    VoxelCell& octant = children->cells[OctantIndex(region.origin, half)];
    octant = ReplaceRegion(octant, half, region, block);

    const BlockId first = children->cells.front().block;
    if (std::all_of(children->cells.begin(), children->cells.end(), [first](const VoxelCell& child) {
        return !child.children && child.block == first;
    }))
    {
        return {first, {}};
    }
    return {BlockId::Air, std::move(children)};
}

BuildRegion RegionAt(GridPosition position, int span)
{
    for (int& coordinate : position)
        coordinate -= LocalCoordinate(coordinate, span);

    return {position, span};
}

GridPosition VoxelContaining(const World& world, Vector3 point)
{
    return {static_cast<int>(std::floor(point.x / world.voxelSize)),
            static_cast<int>(std::floor(point.y / world.voxelSize)),
            static_cast<int>(std::floor(point.z / world.voxelSize))};
}

std::optional<BlockHit> RaycastBlocks(const World& world, Ray ray, float reach)
{
    const Vector3 unitDirection = Vector3Normalize(ray.direction);
    // Trace in minimum-size voxel coordinates while measuring reach in world units.
    const std::array<double, 3> direction{unitDirection.x * world.divisions, unitDirection.y * world.divisions,
                                          unitDirection.z * world.divisions};
    const std::array<double, 3> origin{ray.position.x * world.divisions, ray.position.y * world.divisions,
                                       ray.position.z * world.divisions};
    GridPosition cell = VoxelContaining(world, ray.position);
    GridPosition step{};
    std::array<bool, 3> crossed{};
    std::array<double, 3> nextBoundary{};
    std::array<double, 3> stepDistance{};
    for (int axis = 0; axis < 3; ++axis)
    {
        if (direction[axis] == 0.0)
        {
            nextBoundary[axis] = std::numeric_limits<double>::infinity();
            continue;
        }

        step[axis] = direction[axis] > 0.0 ? 1 : -1;
        // On a grid plane, start in the voxel the ray actually enters.
        if (step[axis] < 0 && origin[axis] == cell[axis])
            --cell[axis];

        const int boundary = cell[axis] + (step[axis] > 0 ? 1 : 0);
        nextBoundary[axis] = (boundary - origin[axis]) / direction[axis];
        stepDistance[axis] = 1.0 / std::abs(direction[axis]);
    }

    float entry = 0.0f;
    for (;;)
    {
        if (HasVoxelFlag(world, cell, SOLID))
        {
            BlockHit hit{cell, std::nullopt, entry};
            for (int axis = 0; axis < 3; ++axis)
            {
                if (!crossed[axis])
                    continue;

                auto neighbor = cell;
                neighbor[axis] -= step[axis];
                if (IsInsideWorld(world, neighbor) && !HasVoxelFlag(world, neighbor, SOLID))
                {
                    hit.placement = neighbor;
                    break;
                }
            }
            return hit;
        }

        const double distance = *std::min_element(nextBoundary.begin(), nextBoundary.end());
        if (distance > reach)
            return std::nullopt;
        entry = static_cast<float>(distance);

        // Cross tied axes together so edge and corner grazes skip zero-length visits.
        for (int axis = 0; axis < 3; ++axis)
        {
            crossed[axis] = std::abs(nextBoundary[axis] - distance) < 1e-9;
            if (crossed[axis])
            {
                cell[axis] += step[axis];
                nextBoundary[axis] += stepDistance[axis];
            }
        }
    }
}

AffectedChunks GetAffectedChunks(World& world, const BuildRegion& region)
{
    std::array<GridPosition, AffectedChunks::capacity> positions{region.origin};
    int count = 1;
    for (int axis = 0; axis < 3; ++axis)
    {
        const int local = LocalCoordinate(region.origin[axis], world.chunkVoxels);
        const int offset = local == 0 ? -1 : local + region.span == world.chunkVoxels ? region.span : 0;
        if (offset == 0)
            continue;
        for (int i = 0; i < count; ++i)
        {
            positions[count + i] = positions[i];
            positions[count + i][axis] += offset;
        }
        count *= 2;
    }
    AffectedChunks affected;
    for (int i = 0; i < count; ++i)
        if (Chunk* chunk = LoadedChunkAt(world, positions[i]))
            affected.chunks[affected.count++] = chunk;
    return affected;
}

void GenerateColumn(const World& world, const ColumnPosition& position, Column& column)
{
    const int originX = position[0] * chunkSize;
    const int originZ = position[1] * chunkSize;
    for (int layer = 0; layer < chunksY; ++layer)
        column[layer].origin = {originX, layer * chunkSize, originZ};

    for (int z = 0; z < chunkSize; ++z)
    {
        for (int x = 0; x < chunkSize; ++x)
        {
            const auto profile = world.flatTerrain ? terrain::ColumnProfile{terrain::waterLevel} :
                                 terrain::SampleColumn(originX + x, originZ + z, chunksY * chunkSize, world.seed);
            const int surface = profile.SurfaceHeight();
            for (int y = 0; y < profile.height; ++y)
                if (profile.IsSolid(y))
                {
                    auto& chunk = column[y / chunkSize];
                    const int index = CellIndex(x, y % chunkSize, z);
                    const auto material = terrain::SurfaceMaterial(y, surface);
                    chunk.generatedSolid.set(index);
                    if (material == BlockId::Grass)
                        chunk.generatedGrass.set(index);
                    else if (material == BlockId::Dirt)
                        chunk.generatedDirt.set(index);
                }
            for (int y = surface; y < terrain::waterLevel; ++y)
                column[y / chunkSize].generatedWater.set(CellIndex(x, y % chunkSize, z));
        }
    }

    // The journal is sorted by column, so only visit edits belonging to this column.
    for (auto edit = world.edits.lower_bound({position[0], position[1], 0, 0}); edit != world.edits.end(); ++edit)
    {
        const auto& [x, z, layer, cell] = edit->first;
        if (x != position[0] || z != position[1])
            break;
        column[layer].editedCells.insert_or_assign(cell, edit->second);
    }
}

using FacePlane = std::array<int, 3>;  // axis, direction, plane
using CornerLight = std::array<unsigned char, 4>;
constexpr CornerLight fullLight{3, 3, 3, 3};

struct AmbientSamples
{
    const World& world;
    const Chunk& chunk;
    GridPosition origin;
    static constexpr int side = chunkSize + 2;
    // Cache the standard cells in this chunk and its one-cell halo, including edited octree roots.
    std::array<const VoxelCell*, side * side * side> cells{};

    const VoxelCell* Cell(const GridPosition& local, int span)
    {
        const int divisions = world.divisions;
        const int x = FloorDivide(local[0], divisions);
        const int y = FloorDivide(local[1], divisions);
        const int z = FloorDivide(local[2], divisions);
        auto& cell = cells[(x + 1) + side * ((y + 1) + side * (z + 1))];
        if (!cell)
        {
            if (x >= 0 && x < chunkSize && y >= 0 && y < chunkSize && z >= 0 && z < chunkSize)
                cell = &ResidentCell(chunk, CellIndex(x, y, z));
            else
            {
                cell = CellAt(world, {origin[0] + local[0], origin[1] + local[1], origin[2] + local[2]}, divisions);
                if (!cell)
                    cell = &UniformCell(BlockId::Air);
            }
        }
        return CellAtSpan(cell, local, divisions, span);
    }
};

unsigned char VertexLight(bool sideU, bool sideV, bool diagonal)
{
    return static_cast<unsigned char>(sideU && sideV ? 0 : 3 - sideU - sideV - diagonal);
}

template <typename SolidAt>
CornerLight FaceLight(const FacePlane& key, int u, int v, int width, int height, SolidAt solidAt)
{
    const auto [axis, direction, plane] = key;
    const int uAxis = (axis + 1) % 3;
    const int vAxis = (axis + 2) % 3;
    constexpr int highU[] = {0, 1, 1, 0};
    constexpr int highV[] = {0, 0, 1, 1};
    CornerLight light{};
    for (int corner = 0; corner < 4; ++corner)
    {
        GridPosition inside{};
        inside[axis] = plane - (direction < 0);
        inside[uAxis] = u + highU[corner] * (width - 1);
        inside[vAxis] = v + highV[corner] * (height - 1);
        const int outsideU = u - 1 + highU[corner] * (width + 1);
        const int outsideV = v - 1 + highV[corner] * (height + 1);
        GridPosition sample = inside;
        sample[uAxis] = outsideU;
        const bool sideU = solidAt(sample, inside);
        sample[uAxis] = inside[uAxis];
        sample[vAxis] = outsideV;
        const bool sideV = solidAt(sample, inside);
        sample[uAxis] = outsideU;
        light[corner] = VertexLight(sideU, sideV, !(sideU && sideV) && solidAt(sample, inside));
    }
    return light;
}

struct FacePatch
{
    int u, v, span;
    CornerLight light;
};
using FacePlanes = std::map<std::pair<FacePlane, BlockId>, std::vector<FacePatch>>;

void AddExposedFace(FacePlanes& planes, AmbientSamples& samples, const FacePlane& key, int u, int v, int span,
                    BlockId block, const VoxelCell* neighbor)
{
    if (neighbor && neighbor->children)
    {
        const int axis = key[0];
        const int direction = key[1];
        const int uAxis = (axis + 1) % 3;
        const int vAxis = (axis + 2) % 3;
        const int nearSide = direction < 0 ? 1 << axis : 0;
        const int half = span / 2;
        // Only the four octants touching this plane can cover this face.
        for (int subV = 0; subV < 2; ++subV)
            for (int subU = 0; subU < 2; ++subU)
            {
                const int octant = nearSide | (subU << uAxis) | (subV << vAxis);
                AddExposedFace(planes, samples, key, u + subU * half, v + subV * half, half, block,
                               &neighbor->children->cells[octant]);
            }
    }
    else
    {
        const BlockId other = neighbor ? neighbor->block : BlockId::Air;
        const bool transparent = HasBlockFlag(block, TRANSPARENT);
        const bool otherTransparent = HasBlockFlag(other, TRANSPARENT);
        // At a water/glass interface the glass emits the shared face; the shader handles both sides.
        if (other != BlockId::Air && (!otherTransparent || (transparent && block >= other)))
            return;
        const auto light = transparent ? fullLight : FaceLight(key, u, v, span, span, [&](const GridPosition& point, const GridPosition&) {
            const BlockId sample = samples.Cell(point, 1)->block;
            return HasBlockFlag(sample, SOLID) && !HasBlockFlag(sample, TRANSPARENT);
        });
        planes[{key, block}].push_back({u, v, span, light});
    }
}

void CollectFaces(const World& world, const Chunk& chunk, const VoxelCell& cell,
                  const GridPosition& origin, int span, FacePlanes& planes, AmbientSamples& samples)
{
    if (cell.children)
    {
        const int half = span / 2;
        for (int octant = 0; octant < 8; ++octant)
            CollectFaces(world, chunk, cell.children->cells[octant], OctantOrigin(origin, half, octant),
                         half, planes, samples);
        return;
    }
    if (cell.block == BlockId::Air)
        return;

    for (int axis = 0; axis < 3; ++axis)
    {
        for (int direction : {-1, 1})
        {
            GridPosition adjacent = origin;
            adjacent[axis] += direction * span;
            const VoxelCell* neighbor;
            if (adjacent[axis] >= 0 && adjacent[axis] < world.chunkVoxels)
            {
                const int index = CellIndex(adjacent[0] / world.divisions, adjacent[1] / world.divisions,
                                            adjacent[2] / world.divisions);
                neighbor = CellAtSpan(&ResidentCell(chunk, index), adjacent, world.divisions, span);
            }
            else
                neighbor = samples.Cell(adjacent, span);
            const int plane = origin[axis] + (direction > 0 ? span : 0);
            AddExposedFace(planes, samples, {axis, direction, plane}, origin[(axis + 1) % 3], origin[(axis + 2) % 3],
                           span, cell.block, neighbor);
        }
    }
}

void AppendQuad(std::vector<MeshData>& batches, std::array<float, 3> origin, int axis, int direction,
                float width, float height, CornerLight light = fullLight, BlockId block = BlockId::Grass,
                std::uint8_t itemShade = 0)
{
    const int uAxis = (axis + 1) % 3;
    const int vAxis = (axis + 2) % 3;
    std::array<float, 3> corners[] = {origin, origin, origin, origin};
    corners[1][uAxis] += width;
    corners[2][uAxis] += width;
    corners[2][vAxis] += height;
    corners[3][vAxis] += height;

    // The in-plane axes wind toward the positive axis. Reverse the negative faces.
    if (direction < 0)
    {
        std::swap(corners[1], corners[3]);
        std::swap(light[1], light[3]);
    }

    std::array<float, 3> normal{};
    normal[axis] = static_cast<float>(direction);

    // raylib mesh indices are 16-bit, so dense chunks can need several batches.
    constexpr std::size_t maxVertices = std::numeric_limits<unsigned short>::max() + std::size_t{1};
    const bool transparent = HasBlockFlag(block, TRANSPARENT);
    if (batches.empty() || batches.back().transparent != transparent ||
        batches.back().positions.size() / 3 + 4 > maxVertices)
    {
        batches.emplace_back();
        batches.back().transparent = transparent;
    }

    MeshData& data = batches.back();
    const auto baseVertex = data.positions.size() / 3;
    const auto layer = static_cast<unsigned char>(FaceTexture(block, axis, direction));
    constexpr int brightness[] = {140, 178, 216, 255};
    for (int i = 0; i < 4; ++i)
    {
        const auto& corner = corners[i];
        data.positions.insert(data.positions.end(), corner.begin(), corner.end());
        data.normals.insert(data.normals.end(), normal.begin(), normal.end());
        // Mesh attributes pack material, texture layer, item paint, and corner AO.
        data.colors.insert(data.colors.end(), {static_cast<unsigned char>(block), layer, itemShade,
                                              static_cast<unsigned char>(brightness[light[i]])});
    }

    constexpr unsigned short faceIndices[] = {0, 1, 2, 0, 2, 3};
    constexpr unsigned short flippedIndices[] = {0, 1, 3, 1, 2, 3};
    // Choose the diagonal from the corner brightness sums so the shading interpolates evenly.
    const auto& indices = light[0] + light[2] > light[1] + light[3] ? flippedIndices : faceIndices;
    for (unsigned short index : indices)
        data.indices.push_back(static_cast<unsigned short>(baseVertex + index));
}

bool FlatLight(const CornerLight& light)
{
    return light[0] == light[1] && light[0] == light[2] && light[0] == light[3];
}

void AppendGreedyPlane(std::vector<MeshData>& batches, const FacePlane& key,
                       const std::vector<FacePatch>& patches, float voxelSize, BlockId block)
{
    std::vector<int> uEdges;
    std::vector<int> vEdges;
    const auto [axis, direction, plane] = key;
    const auto append = [&](int u, int v, int width, int height, CornerLight light) {
        std::array<float, 3> origin{};
        origin[axis] = plane * voxelSize;
        origin[(axis + 1) % 3] = u * voxelSize;
        origin[(axis + 2) % 3] = v * voxelSize;
        AppendQuad(batches, origin, axis, direction, width * voxelSize, height * voxelSize, light, block);
    };
    for (const FacePatch& patch : patches)
    {
        // Keep each corner gradient intact, even if other octree patches introduce extra grid edges.
        if (!FlatLight(patch.light))
        {
            append(patch.u, patch.v, patch.span, patch.span, patch.light);
            continue;
        }
        uEdges.insert(uEdges.end(), {patch.u, patch.u + patch.span});
        vEdges.insert(vEdges.end(), {patch.v, patch.v + patch.span});
    }
    if (uEdges.empty())
        return;
    std::sort(uEdges.begin(), uEdges.end());
    uEdges.erase(std::unique(uEdges.begin(), uEdges.end()), uEdges.end());
    std::sort(vEdges.begin(), vEdges.end());
    vEdges.erase(std::unique(vEdges.begin(), vEdges.end()), vEdges.end());

    // A mask cell spans consecutive face edges, which may be many minimum-size voxels apart.
    const int columns = static_cast<int>(uEdges.size()) - 1;
    const int rows = static_cast<int>(vEdges.size()) - 1;
    std::vector<unsigned char> mask(static_cast<std::size_t>(columns) * rows);
    for (const FacePatch& patch : patches)
    {
        if (!FlatLight(patch.light))
            continue;
        const auto u = std::lower_bound(uEdges.begin(), uEdges.end(), patch.u) - uEdges.begin();
        const auto uEnd = std::lower_bound(uEdges.begin() + u, uEdges.end(), patch.u + patch.span) - uEdges.begin();
        const auto v = std::lower_bound(vEdges.begin(), vEdges.end(), patch.v) - vEdges.begin();
        const auto vEnd = std::lower_bound(vEdges.begin() + v, vEdges.end(), patch.v + patch.span) - vEdges.begin();
        for (auto row = v; row < vEnd; ++row)
            std::fill_n(mask.data() + row * columns + u, uEnd - u, patch.light[0] + 1);
    }

    for (int v = 0; v < rows; ++v)
    {
        for (int u = 0; u < columns; ++u)
        {
            const unsigned char light = mask[v * columns + u];
            if (light == 0)
                continue;

            int width = 1;
            while (u + width < columns && mask[v * columns + u + width] == light)
                ++width;

            int height = 1;
            while (v + height < rows)
            {
                const auto row = mask.data() + (v + height) * columns + u;
                if (!std::all_of(row, row + width, [light](unsigned char shade) { return shade == light; }))
                    break;
                ++height;
            }

            const auto shade = static_cast<unsigned char>(light - 1);
            append(uEdges[u], vEdges[v], uEdges[u + width] - uEdges[u], vEdges[v + height] - vEdges[v],
                   {shade, shade, shade, shade});

            for (int row = v; row < v + height; ++row)
                std::fill_n(mask.data() + row * columns + u, width, 0);
            u += width - 1;
        }
    }
}

std::vector<MeshData> BuildMeshData(const World& world, const Chunk& chunk)
{
    if (chunk.generatedSolid.none() && chunk.generatedWater.none() && chunk.editedCells.empty())
        return {};

    const GridPosition chunkOrigin{chunk.origin[0] * world.divisions, chunk.origin[1] * world.divisions,
                                   chunk.origin[2] * world.divisions};
    AmbientSamples samples{world, chunk, chunkOrigin};
    FacePlanes planes;
    for (int z = 0; z < chunkSize; ++z)
        for (int y = 0; y < chunkSize; ++y)
            for (int x = 0; x < chunkSize; ++x)
                CollectFaces(world, chunk, ResidentCell(chunk, CellIndex(x, y, z)),
                             {x * world.divisions, y * world.divisions, z * world.divisions},
                             world.divisions, planes, samples);

    std::vector<MeshData> batches;
    for (bool transparent : {false, true})
        for (const auto& [key, patches] : planes)
            // The plane fixes the face orientation. Together with the block ID it fixes the texture layer.
            if (HasBlockFlag(key.second, TRANSPARENT) == transparent)
                AppendGreedyPlane(batches, key.first, patches, world.voxelSize, key.second);
    return batches;
}

PlayerBounds BoundsAt(Vector3 feet)
{
    return {{feet.x - playerRadius, feet.y, feet.z - playerRadius},
            {feet.x + playerRadius, feet.y + playerHeight, feet.z + playerRadius}};
}

VoxelRange OccupiedVoxels(const World& world, const PlayerBounds& bounds)
{
    VoxelRange range{};
    for (int axis = 0; axis < 3; ++axis)
    {
        // A block touching the outside of the box is not inside it.
        range.first[axis] = static_cast<int>(std::floor((bounds.min[axis] + contactTolerance) * world.divisions));
        range.last[axis] = static_cast<int>(std::ceil((bounds.max[axis] - contactTolerance) * world.divisions)) - 1;
    }
    return range;
}

bool RegionOverlapsVoxels(const BuildRegion& region, const VoxelRange& range)
{
    for (int axis = 0; axis < 3; ++axis)
        if (region.origin[axis] > range.last[axis] || region.origin[axis] + region.span <= range.first[axis])
            return false;

    return true;
}

bool SolidInRegion(const VoxelCell& cell, const BuildRegion& region, const VoxelRange& range, BlockId* material)
{
    if (!RegionOverlapsVoxels(region, range))
        return false;
    if (!cell.children)
    {
        if (!HasBlockFlag(cell.block, SOLID))
            return false;
        if (material)
            *material = cell.block;
        return true;
    }

    const int half = region.span / 2;
    for (int octant = 0; octant < 8; ++octant)
        if (SolidInRegion(cell.children->cells[octant], {OctantOrigin(region.origin, half, octant), half}, range, material))
            return true;
    return false;
}

bool SolidInRange(const World& world, const VoxelRange& range, BlockId* material = nullptr)
{
    if (range.last[1] < 0 || range.first[1] >= chunksY * world.chunkVoxels)
        return false;

    const GridPosition first{FloorDivide(range.first[0], world.divisions),
                             std::max(range.first[1], 0) / world.divisions,
                             FloorDivide(range.first[2], world.divisions)};
    const GridPosition last{FloorDivide(range.last[0], world.divisions),
                            std::min(range.last[1] / world.divisions, chunksY * chunkSize - 1),
                            FloorDivide(range.last[2], world.divisions)};

    for (int z = first[2]; z <= last[2]; ++z)
        for (int y = first[1]; y <= last[1]; ++y)
            for (int x = first[0]; x <= last[0]; ++x)
            {
                const GridPosition origin{x * world.divisions, y * world.divisions, z * world.divisions};
                if (SolidInRegion(*CellAt(world, origin, world.divisions), {origin, world.divisions}, range, material))
                    return true;
            }

    return false;
}

struct MiningRequirements
{
    float hardness = 0.0f;
    MiningTool tool = MiningTool::Hand;
};

MiningRequirements MiningRequirementsFor(const VoxelCell& cell)
{
    if (!cell.children)
    {
        const auto& material = MaterialFor(cell.block);
        return {material.hardness, material.requiredTool};
    }
    MiningRequirements result;
    for (const auto& child : cell.children->cells)
    {
        const auto requirement = MiningRequirementsFor(child);
        result.hardness = std::max(result.hardness, requirement.hardness);
        result.tool = std::max(result.tool, requirement.tool);
    }
    return result;
}

struct MiningProgress
{
    BuildRegion target{};
    MiningTool tool = MiningTool::Hand;
    float work = 0.0f;
};

const char* AdvanceMining(const World& world, const ItemContext& context, ItemInstance* item, const ItemDef* def,
                          MiningProgress& progress)
{
    if (!context.hit || !context.input.primaryDown)
    {
        progress = {};
        return nullptr;
    }

    const BuildRegion target = RegionAt(context.hit->block, context.buildSpan);
    const auto requirements = MiningRequirementsFor(*CellAt(world, target.origin, target.span));
    const MiningTool tool = def ? def->stats.miningTool : MiningTool::Hand;
    if (tool < requirements.tool || (item && item->durability == 0))
    {
        progress = {};
        return tool < requirements.tool ? "Pickaxe required" : "Pickaxe worn out";
    }
    if (progress.target.origin != target.origin || progress.target.span != target.span || progress.tool != tool)
        progress = {target, tool, 0.0f};
    progress.work += context.dt * (def ? def->stats.miningSpeed : 1.0f);
    if (progress.work < requirements.hardness)
        return TextFormat("Mining %d%%", static_cast<int>(100.0f * progress.work / requirements.hardness));

    if (item)
        context.EditBlock(*item, *def, BlockId::Air, target.span);
    else
        context.editVoxel(target.origin, target.span, BlockId::Air);
    progress = {};
    return nullptr;
}

bool PlayerOverlapsTerrain(const World& world, Vector3 feet)
{
    return SolidInRange(world, OccupiedVoxels(world, BoundsAt(feet)));
}

float SweepBoundsAxis(const World& world, const PlayerBounds& bounds, int axis, float distance)
{
    if (distance == 0.0f)
        return 0.0f;

    VoxelRange range = OccupiedVoxels(world, bounds);
    const int step = distance > 0.0f ? 1 : -1;
    const float leadingFace = step > 0 ? bounds.max[axis] : bounds.min[axis];
    const float first = step > 0 ? std::ceil((leadingFace - contactTolerance) * world.divisions)
                                 : std::floor((leadingFace + contactTolerance) * world.divisions);

    // Check each voxel plane crossed by the leading side of the player box.
    for (int plane = static_cast<int>(first);
         (plane * world.voxelSize - leadingFace) * step <= std::abs(distance) + contactTolerance;
         plane += step)
    {
        range.first[axis] = range.last[axis] = step > 0 ? plane : plane - 1;
        if (SolidInRange(world, range))
            return std::clamp(plane * world.voxelSize - leadingFace, std::min(0.0f, distance),
                              std::max(0.0f, distance));
    }

    return distance;
}

float SweepPlayerAxis(const World& world, Vector3 feet, int axis, float distance)
{
    return SweepBoundsAxis(world, BoundsAt(feet), axis, distance);
}

BlockId GroundContactMaterial(const World& world, Vector3 point, const PlayerBounds& bounds)
{
    const auto sample = VoxelContaining(world, Vector3Add(point, {0, -0.002f, 0}));
    if (const auto* cell = CellAt(world, sample, 1); cell && HasBlockFlag(cell->block, SOLID))
        return cell->block;
    auto range = OccupiedVoxels(world, bounds);
    range.first[1] = range.last[1] = sample[1];
    BlockId material = BlockId::Air;
    SolidInRange(world, range, &material);
    return material;
}

BlockId PlayerFootSurface(const World& world, Vector3 feet, Vector3 offset = {})
{
    return GroundContactMaterial(world, Vector3Add(feet, offset), BoundsAt(feet));
}

struct PlayerMovementEvents
{
    bool jumped = false;
    BlockId takeoff = BlockId::Air;
    float landingSpeed = 0.0f;
};

PlayerMovementEvents StepWalkingPlayer(Player& player, const World& world, Vector3 direction,
                                       bool jumpPressed, bool run, float dt)
{
    constexpr float gravity = 22.0f;
    constexpr float jumpSpeed = 7.4f;
    constexpr float floorProbe = 0.015f;

    PlayerMovementEvents events;
    const bool wasGrounded = player.grounded;
    player.running = run && Vector3LengthSqr(direction) > 0.0f;
    const float speed = player.running ? playerRunSpeed : playerWalkSpeed;
    if (jumpPressed && player.verticalVelocity <= 0.0f)
    {
        const float support = SweepPlayerAxis(world, player.feet, 1, -floorProbe);
        if (support > -floorProbe)
        {
            events.jumped = true;
            events.takeoff = PlayerFootSurface(world, Vector3Add(player.feet, {0, support, 0}));
            player.verticalVelocity = jumpSpeed;
        }
    }

    player.feet.x += SweepPlayerAxis(world, player.feet, 0, direction.x * speed * dt);
    player.feet.z += SweepPlayerAxis(world, player.feet, 2, direction.z * speed * dt);

    const float rise = (player.verticalVelocity - 0.5f * gravity * dt) * dt;
    player.verticalVelocity -= gravity * dt;
    const float allowedRise = SweepPlayerAxis(world, player.feet, 1, rise);
    player.feet.y += allowedRise;
    player.grounded = rise < 0.0f && allowedRise > rise;
    if (player.grounded && !wasGrounded && player.verticalVelocity < -2.4f)
        events.landingSpeed = -player.verticalVelocity;
    if (allowedRise != rise)
        player.verticalVelocity = 0.0f;
    return events;
}

bool InWater(const World& world, Vector3 point)
{
    return point.y >= 0.0f && point.y < terrain::waterLevel &&
           HasVoxelFlag(world, VoxelContaining(world, point), WATER);
}

void StepSwimmingPlayer(Player& player, const World& world, Vector3 direction, float verticalInput, float dt)
{
    constexpr float swimSpeed = 3.4f;
    constexpr float diveSpeed = 2.9f;
    constexpr float floatDepth = 0.95f;
    const float floatVelocity = std::clamp((terrain::waterLevel - floatDepth - player.feet.y) * 2.0f, -1.2f, 1.2f);
    const float velocity = verticalInput == 0.0f ? floatVelocity : verticalInput * diveSpeed;
    player.verticalVelocity = Lerp(player.verticalVelocity, velocity, 1.0f - std::exp(-7.0f * dt));
    player.feet.x += SweepPlayerAxis(world, player.feet, 0, direction.x * swimSpeed * dt);
    player.feet.z += SweepPlayerAxis(world, player.feet, 2, direction.z * swimSpeed * dt);
    const float rise = player.verticalVelocity * dt;
    const float allowed = SweepPlayerAxis(world, player.feet, 1, rise);
    player.feet.y += allowed;
    if (allowed != rise)
        player.verticalVelocity = 0.0f;
}

Vector3 FindClearFeet(const World& world, Vector3 feet)
{
    while (PlayerOverlapsTerrain(world, feet))
        feet.y = (std::floor(feet.y * world.divisions) + 1.0f) * world.voxelSize;

    return feet;
}

Vector3 SpawnFeet(const World& world)
{
    Vector3 feet{56.5f, static_cast<float>(chunksY * chunkSize), 56.5f};
    feet.y += SweepPlayerAxis(world, feet, 1, -feet.y);
    return feet;
}

void MoveCameraToEye(Camera3D& camera, Vector3 eye)
{
    const Vector3 direction = Vector3Subtract(camera.target, camera.position);
    camera.position = eye;
    camera.target = Vector3Add(eye, direction);
}

PlayerMovementEvents UpdatePlayer(const World& world, Player& player, Camera3D& camera,
                                  bool captureRequested, bool& mouseCaptured)
{
    constexpr float flySpeed = 15.0f;
    constexpr float lookSensitivity = 0.17f;

    const bool focused = IsWindowFocused();
    const bool wantsMouseLook = focused && captureRequested;
    Vector2 mouseDelta{};
    if (wantsMouseLook != mouseCaptured)
    {
        if (wantsMouseLook)
            DisableCursor();
        else
            EnableCursor();

        mouseCaptured = wantsMouseLook;
    }
    else if (mouseCaptured)
    {
        mouseDelta = GetMouseDelta();
    }

    if (!focused)
        return {};

    if (IsKeyPressed(KEY_V))
    {
        player.flying = !player.flying;
        player.verticalVelocity = 0.0f;
        player.grounded = false;
        if (!player.flying)
            player.feet = FindClearFeet(world, Vector3Subtract(camera.position, eyeOffset));
    }

    const float dt = std::min(GetFrameTime(), 0.05f);
    const Vector3 rotation{
        mouseDelta.x * lookSensitivity,
        mouseDelta.y * lookSensitivity,
        0.0f
    };
    const bool turned = mouseDelta.x != 0.0f || mouseDelta.y != 0.0f;
    const float forwardInput = static_cast<float>(IsKeyDown(KEY_W) - IsKeyDown(KEY_S));
    const float rightInput = static_cast<float>(IsKeyDown(KEY_D) - IsKeyDown(KEY_A));
    const float upInput = static_cast<float>(IsKeyDown(KEY_SPACE) - IsKeyDown(KEY_LEFT_CONTROL));
    if (player.flying)
    {
        player.swimming = false;
        player.running = false;
        player.grounded = false;
        // UpdateCameraPro takes movement in forward, right, and up order.
        const Vector3 movement = Vector3Normalize({forwardInput, rightInput, upInput});
        if (turned || Vector3LengthSqr(movement) > 0.0f)
            UpdateCameraPro(&camera, Vector3Scale(movement, flySpeed * dt), rotation, 0.0f);
        return {};
    }

    if (turned)
        UpdateCameraPro(&camera, {}, rotation, 0.0f);

    const Vector3 view = Vector3Subtract(camera.target, camera.position);
    const Vector3 forward = Vector3Normalize({view.x, 0.0f, view.z});
    const Vector3 right{-forward.z, 0.0f, forward.x};
    const Vector3 direction = Vector3Normalize(Vector3Add(Vector3Scale(forward, forwardInput),
                                                        Vector3Scale(right, rightInput)));
    player.swimming = InWater(world, Vector3Add(player.feet, {0.0f, 0.55f, 0.0f}));
    PlayerMovementEvents events;
    if (player.swimming)
    {
        player.running = false;
        player.grounded = false;
        StepSwimmingPlayer(player, world, direction, upInput, dt);
    }
    else
        events = StepWalkingPlayer(player, world, direction, IsKeyPressed(KEY_SPACE),
                                   IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT), dt);
    if (player.feet.y < -12.0f)
    {
        player.feet = SpawnFeet(world);
        player.verticalVelocity = 0.0f;
        player.grounded = false;
        events = {};
    }
    MoveCameraToEye(camera, Vector3Add(player.feet, eyeOffset));
    return events;
}

void FreeMeshArrays(Mesh& mesh)
{
    MemFree(mesh.vertices);
    MemFree(mesh.normals);
    MemFree(mesh.indices);
    MemFree(mesh.colors);
    mesh = {};
}

bool CopyMeshArrays(Mesh& mesh, const MeshData& data)
{
    const auto positionBytes = static_cast<unsigned int>(data.positions.size() * sizeof(float));
    const auto indexBytes = static_cast<unsigned int>(data.indices.size() * sizeof(unsigned short));
    const auto colorBytes = static_cast<unsigned int>(data.colors.size());

    mesh.vertices = static_cast<float*>(MemAlloc(positionBytes));
    mesh.normals = static_cast<float*>(MemAlloc(positionBytes));
    mesh.indices = static_cast<unsigned short*>(MemAlloc(indexBytes));
    mesh.colors = static_cast<unsigned char*>(MemAlloc(colorBytes));
    if (mesh.vertices == nullptr || mesh.normals == nullptr || mesh.indices == nullptr || mesh.colors == nullptr)
    {
        FreeMeshArrays(mesh);
        return false;
    }

    mesh.triangleCount = static_cast<int>(data.indices.size() / 3);
    mesh.vertexCount = static_cast<int>(data.positions.size() / 3);
    std::memcpy(mesh.vertices, data.positions.data(), positionBytes);
    std::memcpy(mesh.normals, data.normals.data(), positionBytes);
    std::memcpy(mesh.indices, data.indices.data(), indexBytes);
    std::memcpy(mesh.colors, data.colors.data(), colorBytes);
    return true;
}

bool UploadChunkMesh(Mesh& mesh, const MeshData& data)
{
    if (!CopyMeshArrays(mesh, data))
        return false;
    UploadMesh(&mesh, false);
    return true;
}

void ReleaseChunkMeshes(ChunkGeometry& geometry)
{
    for (const Mesh& mesh : geometry.meshes)
        if (mesh.triangleCount > 0)
            UnloadMesh(mesh);
    geometry.meshes.clear();
    geometry.opaqueCount = 0;
    geometry.occluderCount = 0;
}

ColumnPosition RenderRegionAt(const ColumnPosition& column)
{
    return {FloorDivide(column[0], renderRegionSize), FloorDivide(column[1], renderRegionSize)};
}

ColumnPosition StreamCenterFor(Vector3 eye, int radius)
{
    ColumnPosition column{static_cast<int>(std::floor(eye.x / chunkSize)),
                          static_cast<int>(std::floor(eye.z / chunkSize))};
    if (radius >= lodBands.front().firstChunk)
    {
        // The fine and coarse meshes share one disk. Move its center one LOD region at a time.
        for (int& coordinate : column)
            coordinate = FloorDivide(coordinate + renderRegionSize / 2, renderRegionSize) * renderRegionSize;
    }
    return column;
}

int RenderRegionSlot(const ColumnPosition& column)
{
    return LocalCoordinate(column[0], renderRegionSize) +
           LocalCoordinate(column[1], renderRegionSize) * renderRegionSize;
}

GridPosition RenderRegionOrigin(const ColumnPosition& region)
{
    return {region[0] * renderRegionSide, 0, region[1] * renderRegionSide};
}

int RegionDistanceSquared(const ColumnPosition& position, const ColumnPosition& center)
{
    const int firstX = position[0] * renderRegionSize;
    const int firstZ = position[1] * renderRegionSize;
    const int dx = center[0] - std::clamp(center[0], firstX, firstX + renderRegionSize - 1);
    const int dz = center[1] - std::clamp(center[1], firstZ, firstZ + renderRegionSize - 1);
    return dx * dx + dz * dz;
}

void RetireRegionGeometry(World& world, ChunkGeometry& geometry)
{
    if (!geometry.meshes.empty())
    {
        try
        {
            world.retiredRegionMeshes.push_back(std::move(geometry.meshes));
            geometry.meshes.clear();
            geometry.opaqueCount = 0;
            geometry.occluderCount = 0;
        }
        catch (const std::bad_alloc&)
        {
            ReleaseChunkMeshes(geometry);
        }
    }
}

void InvalidateRegion(World& world, RenderRegion& region)
{
    region.revision = ++world.renderRevision;
    region.ready = false;
    RetireRegionGeometry(world, region.geometry);
}

void InvalidateRegion(World& world, const Chunk& chunk)
{
    const auto region = world.renderRegions.find(RenderRegionAt({chunk.origin[0] / chunkSize,
                                                                chunk.origin[2] / chunkSize}));
    if (region != world.renderRegions.end())
        InvalidateRegion(world, region->second);
}

bool PublishColumn(World& world, const ColumnPosition& position, std::unique_ptr<Column>& column)
{
    const auto [entry, inserted] = world.columns.try_emplace(position);
    if (!inserted)
        return false;

    try
    {
        const auto regionPosition = RenderRegionAt(position);
        auto& region = world.renderRegions[regionPosition];
        const auto tile = world.lodTiles.find(regionPosition);
        region.useLod = tile != world.lodTiles.end() && tile->second.wantedCellSize != 0;
        region.columns[RenderRegionSlot(position)] = column.get();
        ++region.loadedColumns;
        InvalidateRegion(world, region);
        entry->second = std::move(column);
        return true;
    }
    catch (const std::bad_alloc&)
    {
        world.columns.erase(entry);
        throw;
    }
}

void RemoveColumnFromRegion(World& world, const ColumnPosition& position)
{
    const auto entry = world.renderRegions.find(RenderRegionAt(position));
    if (entry == world.renderRegions.end())
        return;

    auto& region = entry->second;
    region.columns[RenderRegionSlot(position)] = nullptr;
    --region.loadedColumns;
    InvalidateRegion(world, region);
    if (region.loadedColumns == 0)
        world.renderRegions.erase(entry);
}

void KeepOccluder(ChunkGeometry& geometry, const visibility::Occluder& quad)
{
    const auto larger = [](const visibility::Occluder& a, const visibility::Occluder& b) {
        return a.areaSquared > b.areaSquared;
    };
    auto first = geometry.occluders.begin();
    if (geometry.occluderCount == geometry.occluders.size())
    {
        if (quad.areaSquared <= first->areaSquared)
            return;
        std::pop_heap(first, geometry.occluders.end(), larger);
        geometry.occluders.back() = quad;
    }
    else
    {
        geometry.occluders[geometry.occluderCount++] = quad;
    }
    std::push_heap(first, first + geometry.occluderCount, larger);
}

void RecordChunkGeometry(ChunkGeometry& geometry, const GridPosition& origin, const std::vector<MeshData>& batches)
{
    const float infinity = std::numeric_limits<float>::infinity();
    geometry.bounds = {{infinity, infinity, infinity}, {-infinity, -infinity, -infinity}};
    geometry.transparentBounds = geometry.bounds;
    geometry.opaqueCount = 0;
    for (const auto& batch : batches)
    {
        auto& bounds = batch.transparent ? geometry.transparentBounds : geometry.bounds;
        geometry.opaqueCount += !batch.transparent;
        for (std::size_t start = 0; start < batch.positions.size(); start += 12)
        {
            visibility::Occluder quad{};
            for (std::size_t i = 0; i < quad.corners.size(); ++i)
            {
                const std::size_t position = start + i * 3;
                const Vector3 point{batch.positions[position] + origin[0], batch.positions[position + 1] + origin[1],
                                    batch.positions[position + 2] + origin[2]};
                quad.corners[i] = point;
                bounds.min = Vector3Min(bounds.min, point);
                bounds.max = Vector3Max(bounds.max, point);
            }
            if (batch.transparent)
                continue;
            quad.normal = Vector3CrossProduct(Vector3Subtract(quad.corners[1], quad.corners[0]),
                                              Vector3Subtract(quad.corners[3], quad.corners[0]));
            quad.areaSquared = Vector3LengthSqr(quad.normal);

            // Keep only the largest actual opaque quads to bound the per-frame CPU work.
            KeepOccluder(geometry, quad);
        }
    }
}

int EditVoxels(World& world, const BuildRegion& region, BlockId block)
{
    Chunk* owner = LoadedChunkAt(world, region.origin);
    if (!owner)
        return 0;

    const VoxelCell* selected = CellAt(world, region.origin, region.span);
    if ((block != BlockId::Air && (HasBlockFlag(selected->block, SOLID) || selected->children)) ||
        (block == BlockId::Air && selected->block == BlockId::Air && !selected->children))
    {
        return 0;
    }

    const int cellIndex = LocalCellIndex(world, region.origin);
    const AffectedChunks affected = GetAffectedChunks(world, region);
    try
    {
        world.dirtyEditChunks.reserve(world.dirtyEditChunks.size() + affected.count);
        const BlockId generated = GeneratedBlock(*owner, cellIndex);
        // Removing a submerged placement restores the original water in that part of the cell.
        const BlockId replacementBlock = block == BlockId::Air && generated == BlockId::Water ? generated : block;
        VoxelCell replacement = ReplaceRegion(ResidentCell(*owner, cellIndex), world.divisions, region, replacementBlock);
        const bool restored = !replacement.children && replacement.block == generated;
        const EditKey key = MakeEditKey(world, region.origin);
        if (restored)
        {
            world.edits.erase(key);
            owner->editedCells.erase(cellIndex);
        }
        else
        {
            // Reserve an entry before touching the journal. Assigning its shared octree root cannot allocate.
            const auto [entry, inserted] = owner->editedCells.try_emplace(cellIndex);
            try
            {
                world.edits.insert_or_assign(key, replacement);
            }
            catch (const std::bad_alloc&)
            {
                if (inserted)
                    owner->editedCells.erase(entry);
                throw;
            }
            entry->second = std::move(replacement);
        }
    }
    catch (const std::bad_alloc&)
    {
        TraceLog(LOG_WARNING, "Voxel edit could not allocate voxel storage");
        return 0;
    }

    ++world.editRevision;
    // Near edits only change detailed meshes. Re-evaluate the LOD disk if an edit can touch its inner edge.
    constexpr int nearEditRadius = lodBands.front().firstChunk - lodReturnMargin - 2;
    const auto column = ColumnAt(world, region.origin);
    const auto center = world.streamCenter.value_or(column);
    const auto dx = static_cast<std::int64_t>(column[0]) - center[0];
    const auto dz = static_cast<std::int64_t>(column[1]) - center[1];
    if (!world.streamCenter || dx * dx + dz * dz >= nearEditRadius * nearEditRadius)
        world.terrainEditRevision = world.editRevision;
    for (int i = 0; i < affected.count; ++i)
    {
        Chunk& chunk = *affected.chunks[i];
        if (std::find(world.dirtyEditChunks.begin(), world.dirtyEditChunks.end(), chunk.origin) == world.dirtyEditChunks.end())
            world.dirtyEditChunks.push_back(chunk.origin);
        chunk.pendingMeshRevision = world.editRevision;
    }
    return affected.count;
}

void UnloadColumn(Column& column)
{
    for (Chunk& chunk : column)
        ReleaseChunkMeshes(chunk.geometry);
}

using StreamClock = std::chrono::steady_clock;

struct ColumnRequest
{
    ColumnPosition position;
    int divisions;
    std::uint32_t seed;
    std::uint64_t editRevision;
    EditJournal edits;
    bool flatTerrain = false;
};

struct StagedMesh
{
    Mesh arrays{};
    std::vector<unsigned char> packed;

    StagedMesh() = default;
    StagedMesh(StagedMesh&& other) noexcept
        : arrays(std::exchange(other.arrays, {})), packed(std::move(other.packed)) {}
    StagedMesh& operator=(StagedMesh&& other) noexcept
    {
        if (this != &other)
        {
            FreeMeshArrays(arrays);
            arrays = std::exchange(other.arrays, {});
            packed = std::move(other.packed);
        }
        return *this;
    }
    ~StagedMesh() { FreeMeshArrays(arrays); }
};

struct PreparedColumn
{
    ColumnPosition position{};
    std::uint64_t editRevision = 0;
    EditJournal edits;
    std::unique_ptr<Column> column;
    std::array<std::vector<StagedMesh>, chunksY> uploads;
    std::size_t nextLayer = 0;
    std::size_t nextBatch = 0;
    double generationMs = 0.0;
    double meshingMs = 0.0;
    double uploadMs = 0.0;
};

double MillisecondsSince(StreamClock::time_point start)
{
    return std::chrono::duration<double, std::milli>(StreamClock::now() - start).count();
}

PreparedColumn PrepareColumn(ColumnRequest request)
{
    PreparedColumn prepared;
    prepared.position = request.position;
    prepared.editRevision = request.editRevision;
    try
    {
        // The worker sees only its own blocks and the immutable snapshot of nearby edits.
        World snapshot{request.divisions, request.seed, request.flatTerrain};
        snapshot.edits = std::move(request.edits);
        const auto generateStart = StreamClock::now();
        auto& column = snapshot.columns[request.position];
        column = std::make_unique<Column>();
        GenerateColumn(snapshot, request.position, *column);
        prepared.generationMs = MillisecondsSince(generateStart);

        const auto meshStart = StreamClock::now();
        for (std::size_t layer = 0; layer < chunksY; ++layer)
        {
            Chunk& chunk = (*column)[layer];
            const auto batches = BuildMeshData(snapshot, chunk);
            chunk.geometry.meshes.resize(batches.size());
            RecordChunkGeometry(chunk.geometry, chunk.origin, batches);
            auto& uploads = prepared.uploads[layer];
            uploads.resize(batches.size());
            // Raylib takes ownership of these arrays on upload. Allocate and fill them on the worker.
            for (std::size_t i = 0; i < batches.size(); ++i)
            {
                if (!CopyMeshArrays(uploads[i].arrays, batches[i]))
                    return prepared;
                uploads[i].packed = PackTerrainMesh(uploads[i].arrays);
            }
        }
        prepared.meshingMs = MillisecondsSince(meshStart);
        prepared.column = std::move(column);
        prepared.edits = std::move(snapshot.edits);
    }
    catch (const std::bad_alloc&)
    {
        // A result with no column tells the render thread to retry without changing the world.
    }
    return prepared;
}

struct EditMeshTarget
{
    GridPosition origin;
    std::uint64_t revision;
};

struct EditMeshRequest
{
    int divisions;
    std::uint32_t seed;
    std::array<EditMeshTarget, AffectedChunks::capacity> targets{};
    int count = 0;
    EditJournal edits;
    bool flatTerrain = false;
};

struct EditMeshBuild
{
    EditMeshTarget target{};
    std::vector<MeshData> batches;
    ChunkGeometry geometry;
    std::size_t nextUpload = 0;
};

struct PreparedEditMeshes
{
    std::array<EditMeshBuild, AffectedChunks::capacity> chunks{};
    int count = 0;
    int nextChunk = 0;
    bool ready = false;
    double meshMs = 0.0;
};

PreparedEditMeshes PrepareEditMeshes(EditMeshRequest request)
{
    PreparedEditMeshes result;
    result.count = request.count;
    const auto start = StreamClock::now();
    try
    {
        World snapshot{request.divisions, request.seed, request.flatTerrain};
        snapshot.edits = std::move(request.edits);
        for (int i = 0; i < request.count; ++i)
        {
            auto& build = result.chunks[i];
            build.target = request.targets[i];
            const auto [x, y, z] = build.target.origin;
            const ColumnPosition position{FloorDivide(x, chunkSize), FloorDivide(z, chunkSize)};
            auto& column = snapshot.columns[position];
            if (!column)
            {
                column = std::make_unique<Column>();
                GenerateColumn(snapshot, position, *column);
            }
            build.batches = BuildMeshData(snapshot, (*column)[y / chunkSize]);
            build.geometry.meshes.resize(build.batches.size());
            RecordChunkGeometry(build.geometry, build.target.origin, build.batches);
        }
        result.ready = true;
    }
    catch (const std::bad_alloc&)
    {
        // Leave the current meshes visible and let the render thread retry.
    }
    result.meshMs = MillisecondsSince(start);
    return result;
}

struct LodRequest
{
    ColumnPosition position;  // First render region in the mesh.
    std::uint32_t seed;
    LodMask mask;
    LodCellSizes cellSizes;
    bool grouped;
    bool flatTerrain = false;
};

struct PreparedLod
{
    LodRequest request;
    std::vector<MeshData> batches;
    ChunkGeometry geometry;
    std::size_t nextUpload = 0;
};

ColumnPosition LodGroupAt(const ColumnPosition& position)
{
    return {FloorDivide(position[0], lodGroupSide) * lodGroupSide, FloorDivide(position[1], lodGroupSide) * lodGroupSide};
}

ColumnPosition LodGroupMember(const ColumnPosition& origin, int slot)
{
    return {origin[0] + slot % lodGroupSide, origin[1] + slot / lodGroupSide};
}

void AppendLodRegion(std::vector<MeshData>& batches, std::vector<MeshData>& waterBatches,
                     const ColumnPosition& position, std::uint32_t seed,
                     LodMask mask, int cellSize, const GridPosition& batchOrigin, int batchSide, bool continuousBatch,
                     bool flatTerrain)
{
    constexpr int side = renderRegionSide;
    constexpr int maxTiles = side / lodBands.front().cellSize;
    const int tiles = side / cellSize;
    const bool clipped = mask != fullLodMask;
    const auto origin = RenderRegionOrigin(position);
    const int batchX = origin[0] - batchOrigin[0];
    const int batchZ = origin[2] - batchOrigin[2];
    const auto included = [&](int x, int z) {
        return (mask & (1u << (x / chunkSize + (z / chunkSize) * renderRegionSize))) != 0;
    };
    const auto append = [&](std::array<float, 3> point, int axis, int direction, float width, float height,
                            BlockId block, CornerLight light = fullLight) {
        point[0] += static_cast<float>(batchX);
        point[2] += static_cast<float>(batchZ);
        AppendQuad(batches, point, axis, direction, width, height, light, block);
    };
    const auto edgeDistance = [&](int x, int z) {
        return continuousBatch
            ? std::min({batchX + x, batchZ + z, batchSide - 1 - batchX - x, batchSide - 1 - batchZ - z})
            : std::min({x, z, side - 1 - x, side - 1 - z});
    };
    std::array<std::array<int, side + 2>, side + 2> sourceHeights{};
    const auto sample = [&](int x, int z) {
        if (flatTerrain)
            return terrain::waterLevel;
        const auto readHeight = [&] { return terrain::SurfaceHeightAt(origin[0] + x, origin[2] + z, chunksY * chunkSize, seed); };
        if (x < -1 || x > side || z < -1 || z > side)
            return readHeight();
        int& height = sourceHeights[z + 1][x + 1];
        if (height == 0)
            height = readHeight();
        return height;
    };
    std::array<std::array<int, maxTiles>, maxTiles> coarse{};
    for (int z = 0; z < tiles; ++z)
        for (int x = 0; x < tiles; ++x)
            coarse[z][x] = sample(x * cellSize + cellSize / 2, z * cellSize + cellSize / 2);

    // Keep the boundary exact and ease into the sampled heights over the next few blocks.
    const int blendWidth = continuousBatch ? 2 : std::min(cellSize, 4);
    std::array<std::array<int, side + 2>, side + 2> heights{};
    for (int z = -1; z <= side; ++z)
        for (int x = -1; x <= side; ++x)
        {
            const int distance = edgeDistance(x, z);
            int& height = heights[z + 1][x + 1];
            if (distance <= 0)
            {
                height = sample(x, z);
                continue;
            }
            if (x >= 0 && z >= 0 && x < side && z < side)
                height = coarse[z / cellSize][x / cellSize];
            else
                height = sample(FloorDivide(x, cellSize) * cellSize + cellSize / 2,
                                FloorDivide(z, cellSize) * cellSize + cellSize / 2);
            if (distance < blendWidth)
                height = (height * distance + sample(x, z) * (blendWidth - distance) + blendWidth / 2) /
                         blendWidth;
        }

    const auto level = [&](int x, int z) { return heights[z + 1][x + 1]; };
    std::array<std::array<terrain::ColumnProfile, side + 2>, side + 2> sourceColumns{};
    const auto sourceSolid = [&](int x, int y, int z) {
        if (y < 0 || y >= sample(x, z))
            return false;
        auto& column = sourceColumns[z + 1][x + 1];
        if (column.height == 0)
            column = flatTerrain ? terrain::ColumnProfile{terrain::waterLevel} :
                     terrain::SampleColumn(origin[0] + x, origin[2] + z, chunksY * chunkSize, seed);
        return column.IsSolid(y);
    };
    const bool nearLod = cellSize == lodBands.front().cellSize;
    const auto lighting = [&](const FacePlane& face, int u, int v, int width, int height) {
        const bool projectToSurface = nearLod && face[0] == 1 && face[1] > 0;
        return FaceLight(face, u, v, width, height, [&](const GridPosition& point, const GridPosition& inside) {
            if (edgeDistance(inside[0], inside[2]) <= 0)
                return sourceSolid(point[0], point[1], point[2]);
            if (projectToSurface)
                return sourceSolid(point[0], sample(inside[0], inside[2]), point[2]);
            return point[1] >= 0 && point[1] < level(point[0], point[2]);
        });
    };

    // Preserve individual corner gradients where detailed terrain meets the LOD. Farther interiors
    // can still shade the corners of the original large rectangles.
    const auto preciseTop = [&](int x, int z) { return nearLod || edgeDistance(x, z) == 0; };
    std::array<std::array<CornerLight, side>, side> topLights{};
    for (int z = 0; z < side; ++z)
        for (int x = 0; x < side; ++x)
            if (included(x, z) && preciseTop(x, z))
                topLights[z][x] = lighting({1, 1, level(x, z)}, z, x, 1, 1);

    std::array<std::array<bool, side>, side> used{};
    for (int z = 0; z < side; ++z)
    {
        for (int x = 0; x < side; ++x)
        {
            if (used[z][x] || !included(x, z))
                continue;
            const int top = level(x, z);
            const bool precise = preciseTop(x, z);
            const auto light = topLights[z][x];
            const bool canMerge = !precise || FlatLight(light);
            const auto matches = [&](int col, int row) {
                return canMerge && included(col, row) && !used[row][col] && level(col, row) == top &&
                       preciseTop(col, row) == precise && (!precise || topLights[row][col] == light);
            };
            int endX = x + 1;
            while (endX < side && matches(endX, z))
                ++endX;
            int endZ = z + 1;
            while (endZ < side)
            {
                int col = x;
                while (col < endX && matches(col, endZ))
                    ++col;
                if (col != endX)
                    break;
                ++endZ;
            }
            for (int row = z; row < endZ; ++row)
                std::fill(used[row].begin() + x, used[row].begin() + endX, true);
            append({float(x), float(top), float(z)}, 1, 1, float(endZ - z), float(endX - x),
                   terrain::SurfaceMaterial(top - 1, top),
                   precise ? light : lighting({1, 1, top}, z, x, endZ - z, endX - x));
        }
    }

    for (int axis : {0, 2})
    {
        for (int direction : {-1, 1})
        {
            for (int slice = 0; slice < side; ++slice)
            {
                const auto height = [&](int offset, int along) {
                    return axis == 0 ? level(slice + offset, along) : level(along, slice + offset);
                };
                const auto active = [&](int across, int along) {
                    return axis == 0 ? included(across, along) : included(along, across);
                };
                const int adjacent = slice + direction;
                const int batchAdjacent = origin[axis] - batchOrigin[axis] + adjacent;
                const bool atRegionEdge = adjacent < 0 || adjacent >= side;
                const bool atBatchEdge = batchAdjacent < 0 || batchAdjacent >= batchSide;
                const auto wallBottom = [&](int along, int top) {
                    const int neighborHeight = height(direction, along);
                    // Skirt the mesh perimeter, including cuts in the disk mask. Shared edges inside a batch
                    // already meet at the same height and need only their normal voxel faces.
                    const bool skirt = atRegionEdge ? atBatchEdge : clipped && !active(adjacent, along);
                    return skirt ? std::min(neighborHeight, std::max(0, top - cellSize)) : neighborHeight;
                };
                const int plane = slice + (direction > 0);
                for (int start = 0; start < side;)
                {
                    const int top = height(0, start);
                    const int bottom = wallBottom(start, top);
                    if (top <= bottom || !active(slice, start))
                    {
                        ++start;
                        continue;
                    }
                    int end = start + 1;
                    while (end < side && active(slice, end) && height(0, end) == top && wallBottom(end, top) == bottom)
                        ++end;
                    const auto appendBand = [&](int low, int high) {
                        if (low >= high)
                            return;
                        const int rise = high - low;
                        const int run = end - start;
                        const auto material = terrain::SurfaceMaterial(low, top);
                        if (axis == 0)
                            append({float(plane), float(low), float(start)}, axis, direction, float(rise), float(run),
                                   material, lighting({axis, direction, plane}, low, start, rise, run));
                        else
                            append({float(start), float(low), float(plane)}, axis, direction, float(run), float(rise),
                                   material, lighting({axis, direction, plane}, start, low, run, rise));
                    };
                    const int soil = std::max(bottom, top - terrain::topsoilDepth);
                    const int cap = top - (top >= terrain::waterLevel);
                    appendBand(bottom, soil);
                    appendBand(soil, cap);
                    appendBand(cap, top);
                    start = end;
                }
            }
        }
    }
    if (mask == fullLodMask)
        append({}, 1, -1, float(side), float(side), BlockId::Stone);
    else
        for (int z = 0; z < side; z += chunkSize)
            for (int x = 0; x < side; x += chunkSize)
                if (included(x, z))
                    append({float(x), 0.0f, float(z)}, 1, -1, float(chunkSize), float(chunkSize), BlockId::Stone);

    // Distant water only needs its surface. Merge equal open-water rows into rectangles.
    used = {};
    const auto wet = [&](int x, int z) {
        return included(x, z) && !used[z][x] && level(x, z) < terrain::waterLevel;
    };
    for (int z = 0; z < side; ++z)
        for (int x = 0; x < side; ++x)
        {
            if (!wet(x, z))
                continue;
            int endX = x + 1;
            while (endX < side && wet(endX, z))
                ++endX;
            int endZ = z + 1;
            for (; endZ < side; ++endZ)
            {
                int col = x;
                while (col < endX && wet(col, endZ))
                    ++col;
                if (col != endX)
                    break;
            }
            for (int row = z; row < endZ; ++row)
                std::fill(used[row].begin() + x, used[row].begin() + endX, true);
            AppendQuad(waterBatches, {float(batchX + x), float(terrain::waterLevel), float(batchZ + z)},
                       1, 1, float(endZ - z), float(endX - x), fullLight, BlockId::Water);
        }
}

PreparedLod PrepareLod(LodRequest request)
{
    PreparedLod result{request};
    const auto origin = RenderRegionOrigin(request.position);
    try
    {
        const int count = request.grouped ? lodGroupCount : 1;
        const int side = request.grouped ? renderRegionSide * lodGroupSide : renderRegionSide;
        const int firstSize = request.cellSizes.front();
        // Distant, uniform batches can share the same coarsened grid across their internal region borders.
        const bool continuousBatch = request.grouped && firstSize >= chunkSize &&
            std::all_of(request.cellSizes.begin(), request.cellSizes.end(),
                        [firstSize](int size) { return size == firstSize; });
        std::vector<MeshData> waterBatches;
        for (int slot = 0; slot < count; ++slot)
            AppendLodRegion(result.batches, waterBatches, LodGroupMember(request.position, slot), request.seed, request.mask,
                            request.cellSizes[slot], origin, side, continuousBatch, request.flatTerrain);
        result.batches.insert(result.batches.end(), std::make_move_iterator(waterBatches.begin()),
                              std::make_move_iterator(waterBatches.end()));
        RecordChunkGeometry(result.geometry, origin, result.batches);
        result.geometry.meshes.resize(result.batches.size());
    }
    catch (const std::bad_alloc&)
    {
        result.batches.clear();
    }
    return result;
}

template <typename Request, typename Result, Result (*Prepare)(Request)>
class MeshWorker
{
public:
    bool Start()
    {
        try
        {
            thread = std::thread([this] { Run(); });
            return true;
        }
        catch (const std::system_error&)
        {
            return false;
        }
    }

    ~MeshWorker()
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        if (thread.joinable())
            thread.join();
    }

    void Submit(Request next)
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            request.emplace(std::move(next));
        }
        wake.notify_one();
    }

    std::optional<Result> Take()
    {
        const std::lock_guard<std::mutex> lock(mutex);
        auto prepared = std::move(result);
        result.reset();
        return prepared;
    }

private:
    void Run()
    {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;)
        {
            wake.wait(lock, [this] { return stopping || request.has_value(); });
            if (stopping)
                return;

            auto next = std::move(*request);
            request.reset();
            lock.unlock();
            auto prepared = Prepare(std::move(next));
            lock.lock();
            result.emplace(std::move(prepared));
        }
    }

    std::mutex mutex;
    std::condition_variable wake;
    std::optional<Request> request;
    std::optional<Result> result;
    bool stopping = false;
    std::thread thread;
};

using ColumnWorker = MeshWorker<ColumnRequest, PreparedColumn, PrepareColumn>;

struct EditMeshStream
{
    MeshWorker<EditMeshRequest, PreparedEditMeshes, PrepareEditMeshes> worker;
    bool building = false;
    std::optional<PreparedEditMeshes> uploading;
    double retryAt = 0.0;
    double lastMeshMs = 0.0;
};

struct LodStream
{
    MeshWorker<LodRequest, PreparedLod, PrepareLod> worker;
    bool building = false;
    std::optional<PreparedLod> uploading;
    std::optional<ColumnPosition> center;
    int distance = 0;
    std::uint64_t editRevision = 0;
    bool idle = false;
};

struct ColumnPriority
{
    ColumnPosition player;
    ColumnPosition center;
    ColumnPosition ahead;

    bool operator==(const ColumnPriority& other) const
    {
        return player == other.player && center == other.center && ahead == other.ahead;
    }
};

struct ColumnStream
{
    ColumnWorker worker;
    TerrainGpuUploads gpuUploads;
    std::optional<ColumnPosition> building;
    std::optional<PreparedColumn> uploading;
    std::deque<std::unique_ptr<Column>> retiring;
    int retiringLayer = 0;
    std::optional<ColumnPriority> priority;
    double generationMs = 0.0;
    double meshingMs = 0.0;
    double uploadMs = 0.0;
};

std::array<ColumnPosition, 9> MeshNeighborhood(const ColumnPosition& position)
{
    const auto [x, z] = position;
    return {position, ColumnPosition{x - 1, z}, ColumnPosition{x + 1, z},
            ColumnPosition{x, z - 1}, ColumnPosition{x, z + 1},
            ColumnPosition{x - 1, z - 1}, ColumnPosition{x + 1, z - 1},
            ColumnPosition{x - 1, z + 1}, ColumnPosition{x + 1, z + 1}};
}

auto ColumnEdits(const EditJournal& journal, const ColumnPosition& position)
{
    const auto [x, z] = position;
    return std::make_pair(journal.lower_bound({x, z, 0, 0}), journal.lower_bound({x, z, chunksY, 0}));
}

bool CanUseLod(const World& world, const ColumnPosition& position)
{
    if (world.edits.empty())
        return true;

    const int firstX = position[0] * renderRegionSize;
    const int firstZ = position[1] * renderRegionSize;
    const auto editedEdge = [&](ColumnPosition neighbor, int stride, int edge) {
        const auto [first, end] = ColumnEdits(world.edits, neighbor);
        return std::any_of(first, end, [&](const auto& edit) { return edit.first[3] / stride % chunkSize == edge; });
    };
    for (int i = 0; i < renderRegionSize; ++i)
    {
        auto edit = world.edits.lower_bound({firstX + i, firstZ, 0, 0});
        if (edit != world.edits.end() && edit->first[0] == firstX + i && edit->first[1] < firstZ + renderRegionSize)
            return false;
        if (editedEdge({firstX - 1, firstZ + i}, 1, chunkSize - 1) ||
            editedEdge({firstX + renderRegionSize, firstZ + i}, 1, 0) ||
            editedEdge({firstX + i, firstZ - 1}, chunkSize * chunkSize, chunkSize - 1) ||
            editedEdge({firstX + i, firstZ + renderRegionSize}, chunkSize * chunkSize, 0))
            return false;
    }
    for (int dx : {-1, 1})
        for (int dz : {-1, 1})
        {
            const ColumnPosition corner{firstX + (dx < 0 ? -1 : renderRegionSize),
                                        firstZ + (dz < 0 ? -1 : renderRegionSize)};
            const auto [first, end] = ColumnEdits(world.edits, corner);
            const int x = dx < 0 ? chunkSize - 1 : 0;
            const int z = dz < 0 ? chunkSize - 1 : 0;
            if (std::any_of(first, end, [x, z](const auto& edit) {
                return edit.first[3] % chunkSize == x && edit.first[3] / (chunkSize * chunkSize) == z;
            }))
                return false;
        }
    return true;
}

LodMask LodDiskMask(const ColumnPosition& position, const ColumnPosition& center, int radius)
{
    const int firstX = position[0] * renderRegionSize - center[0];
    const int firstZ = position[1] * renderRegionSize - center[1];
    const int farX = std::max(std::abs(firstX), std::abs(firstX + renderRegionSize - 1));
    const int farZ = std::max(std::abs(firstZ), std::abs(firstZ + renderRegionSize - 1));
    if (farX * farX + farZ * farZ <= radius * radius)
        return fullLodMask;

    LodMask mask = 0;
    for (int z = 0; z < renderRegionSize; ++z)
        for (int x = 0; x < renderRegionSize; ++x)
            if ((firstX + x) * (firstX + x) + (firstZ + z) * (firstZ + z) <= radius * radius)
                mask |= static_cast<LodMask>(1u << (x + z * renderRegionSize));
    return mask;
}

int LodCellSizeFor(int distanceSquared, int previousCellSize)
{
    int cellSize = 0;
    for (const auto& band : lodBands)
    {
        const int threshold = band.firstChunk - (previousCellSize >= band.cellSize ? lodReturnMargin : 0);
        if (distanceSquared < threshold * threshold)
            break;
        cellSize = band.cellSize;
    }
    return cellSize;
}

struct LodRowSpan
{
    int first;
    int last;
};

struct LodChangeList
{
    // The extra cells cover a two-region move and group origins just outside the changed rows.
    static constexpr int side = maxLodRegionsPerAxis + 2 * lodGroupSide;
    ColumnPosition first;
    std::array<bool, side * side> marked{};
    std::vector<ColumnPosition> positions;

    void Add(const ColumnPosition& position)
    {
        const int x = position[0] - first[0];
        const int z = position[1] - first[1];
        if (x >= 0 && x < side && z >= 0 && z < side)
        {
            auto& seen = marked[x + z * side];
            if (seen)
                return;
            seen = true;
        }
        positions.push_back(position);
    }
};

std::optional<LodRowSpan> LodRow(const ColumnPosition& center, int limitSquared, int z, bool byRegion)
{
    const int zStart = byRegion ? z * renderRegionSize : z;
    const int zEnd = byRegion ? zStart + renderRegionSize - 1 : zStart;
    const int dz = center[1] - std::clamp(center[1], zStart, zEnd);
    const int remaining = limitSquared - dz * dz;
    if (remaining < 0)
        return std::nullopt;
    const int width = static_cast<int>(std::sqrt(static_cast<double>(remaining)));
    const int first = center[0] - width;
    const int last = center[0] + width;
    if (byRegion)
        return LodRowSpan{FloorDivide(first, renderRegionSize), FloorDivide(last, renderRegionSize)};
    return LodRowSpan{first, last};
}

void AddLodDiskDelta(LodChangeList& changed, const ColumnPosition& oldCenter,
                     const ColumnPosition& center, int radius, bool byRegion, bool inclusive)
{
    const int scale = byRegion ? renderRegionSize : 1;
    const int firstZ = FloorDivide(std::min(oldCenter[1], center[1]) - radius, scale);
    const int lastZ = FloorDivide(std::max(oldCenter[1], center[1]) + radius, scale);
    const int limitSquared = radius * radius - (inclusive ? 0 : 1);
    for (int z = firstZ; z <= lastZ; ++z)
    {
        const auto before = LodRow(oldCenter, limitSquared, z, byRegion);
        const auto after = LodRow(center, limitSquared, z, byRegion);
        const auto append = [&](int first, int last) {
            if (first > last)
                return;
            const int regionZ = byRegion ? z : FloorDivide(z, renderRegionSize);
            const int firstX = byRegion ? first : FloorDivide(first, renderRegionSize);
            const int lastX = byRegion ? last : FloorDivide(last, renderRegionSize);
            for (int x = firstX; x <= lastX; ++x)
                changed.Add({x, regionZ});
        };
        if (before && after)
        {
            append(before->first, std::min(before->last, after->first - 1));
            append(std::max(before->first, after->last + 1), before->last);
            append(after->first, std::min(after->last, before->first - 1));
            append(std::max(after->first, before->last + 1), after->last);
        }
        else if (before)
            append(before->first, before->last);
        else if (after)
            append(after->first, after->last);
    }
}

void SortUniquePositions(std::vector<ColumnPosition>& positions)
{
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
}

void RefreshLodGroup(World& world, const ColumnPosition& position, const ColumnPosition& center)
{
    const auto existing = world.lodGroups.find(position);
    std::array<LodTile*, lodGroupCount> members{};
    bool covered = true, canGroup = true;
    for (int x = 0; x < lodGroupSide; ++x)
    {
        ColumnPosition member{position[0] + x, position[1]};
        auto entry = world.lodTiles.lower_bound(member);
        // The map orders X first, so members with the same X can share a single lookup.
        for (int z = 0; z < lodGroupSide; ++z, ++member[1])
        {
            if (entry == world.lodTiles.end() || entry->first != member)
            {
                covered = false;
                if (existing == world.lodGroups.end())
                    return;
                continue;
            }
            auto& tile = entry->second;
            members[z * lodGroupSide + x] = &tile;
            covered &= tile.wanted == fullLodMask;
            canGroup &= tile.wantedCellSize != 0 &&
                        RegionDistanceSquared(member, center) >= lodGroupHandoffDistance * lodGroupHandoffDistance;
            ++entry;
        }
    }
    if (covered && canGroup)
    {
        auto& group = existing == world.lodGroups.end() ? world.lodGroups[position] : existing->second;
        group.retiring = false;
        LodCellSizes cellSizes{};
        for (int i = 0; i < lodGroupCount; ++i)
            cellSizes[i] = members[i]->wantedCellSize;
        if (cellSizes != group.wantedCellSizes)
        {
            group.wantedCellSizes = cellSizes;
            group.failed = false;
        }
        for (auto* tile : members)
        {
            tile->inGroup = !group.failed || !group.geometry.meshes.empty();
            tile->batched = !group.geometry.meshes.empty();
        }
        return;
    }

    if (existing == world.lodGroups.end())
        return;
    auto& group = existing->second;
    const bool keepCoverage = covered && !group.geometry.meshes.empty();
    if (keepCoverage)
    {
        group.retiring = true;
        world.lodGroupHandoffs.push_back(position);
    }
    else
    {
        RetireRegionGeometry(world, group.geometry);
        world.lodGroups.erase(existing);
    }
    for (auto* tile : members)
        if (tile)
        {
            tile->inGroup = false;
            tile->batched = keepCoverage;
        }
}

void RetargetLod(World& world, const ColumnPosition& center, int radius,
                 const std::optional<ColumnPosition>& previous = std::nullopt)
{
    const auto oldCenter = previous.value_or(center);
    const int extent = std::max(radius + lodReturnMargin, lodGroupHandoffDistance);
    const auto first = LodGroupAt(RenderRegionAt({std::min(oldCenter[0], center[0]) - extent,
                                                 std::min(oldCenter[1], center[1]) - extent}));
    LodChangeList changed{first};
    LodChangeList groups{first};
    const bool useLod = radius >= lodBands.front().firstChunk;
    if (previous && useLod)
    {
        changed.positions.reserve(8 * maxLodRegionsPerAxis);
        // A snapped move changes coverage only at the disk edges and where a band threshold was crossed.
        AddLodDiskDelta(changed, *previous, center, radius, false, true);
        for (const auto& band : lodBands)
        {
            if (band.firstChunk - lodReturnMargin > radius)
                break;
            AddLodDiskDelta(changed, *previous, center, band.firstChunk, true, false);
            AddLodDiskDelta(changed, *previous, center, band.firstChunk - lodReturnMargin, true, false);
        }
        AddLodDiskDelta(changed, *previous, center, lodGroupHandoffDistance, true, false);
    }
    else
    {
        if (useLod || !world.lodTiles.empty())
        {
            const auto first = RenderRegionAt({center[0] - radius, center[1] - radius});
            const auto last = RenderRegionAt({center[0] + radius, center[1] + radius});
            for (int x = first[0]; x <= last[0]; ++x)
                for (int z = first[1]; z <= last[1]; ++z)
                    changed.Add({x, z});
        }
        for (const auto& [position, tile] : world.lodTiles)
            if (RegionDistanceSquared(position, center) > radius * radius)
                changed.Add(position);
    }

    bool detailChanged = false;
    const bool overridesCurrent = world.detailEditRevision == world.editRevision;
    for (const auto& position : changed.positions)
    {
        const auto existing = world.lodTiles.find(position);
        const int previousSize = existing == world.lodTiles.end() ? 0 : existing->second.wantedCellSize;
        const int distance = RegionDistanceSquared(position, center);
        const int cellSize = useLod ? LodCellSizeFor(distance, previousSize) : 0;
        const bool alreadyVisible = existing != world.lodTiles.end() &&
                                    (existing->second.batched || existing->second.uploaded != 0);
        const bool wanted = distance <= radius * radius && (cellSize != 0 || alreadyVisible) &&
                            (overridesCurrent ? world.detailOverrides.empty() || !world.detailOverrides.count(position)
                                              : CanUseLod(world, position));
        bool refreshGroup = !previous;
        if (wanted)
        {
            const LodMask mask = LodDiskMask(position, center, radius);
            auto& tile = existing == world.lodTiles.end() ? world.lodTiles[position] : existing->second;
            if (mask != tile.wanted || cellSize != tile.wantedCellSize)
            {
                refreshGroup |= cellSize != tile.wantedCellSize ||
                                (mask == fullLodMask) != (tile.wanted == fullLodMask);
                tile.wanted = mask;
                tile.wantedCellSize = cellSize;
                tile.failed = false;
                if (tile.uploaded & ~mask)
                {
                    RetireRegionGeometry(world, tile.geometry);
                    tile.uploaded = 0;
                    tile.uploadedCellSize = 0;
                }
            }
            if (cellSize == 0 && previousSize != 0)
                world.lodPromotions.push_back(position);
        }
        else if (existing != world.lodTiles.end())
        {
            RetireRegionGeometry(world, existing->second.geometry);
            world.lodTiles.erase(existing);
            refreshGroup = true;
        }
        else
            continue;

        constexpr int handoffSquared = lodGroupHandoffDistance * lodGroupHandoffDistance;
        if (refreshGroup || (previous && (distance < handoffSquared) !=
                                         (RegionDistanceSquared(position, *previous) < handoffSquared)))
            groups.Add(LodGroupAt(position));

        const bool needsLod = wanted && cellSize != 0;
        if ((previousSize != 0) != needsLod)
        {
            const auto region = world.renderRegions.find(position);
            if (region != world.renderRegions.end())
            {
                detailChanged |= region->second.useLod != needsLod;
                region->second.useLod = needsLod;
            }
        }
    }
    // A teleport can leave old groups outside the bitmap. Deduplicate those too.
    if (!previous)
        SortUniquePositions(groups.positions);
    for (const auto& position : groups.positions)
        RefreshLodGroup(world, position, center);
    SortUniquePositions(world.lodGroupHandoffs);
    auto& handoffs = world.lodGroupHandoffs;
    handoffs.erase(std::remove_if(handoffs.begin(), handoffs.end(), [&](const ColumnPosition& position) {
        const auto group = world.lodGroups.find(position);
        return group == world.lodGroups.end() || !group->second.retiring;
    }), handoffs.end());
    SortUniquePositions(world.lodPromotions);
    auto& promotions = world.lodPromotions;
    promotions.erase(std::remove_if(promotions.begin(), promotions.end(), [&](const ColumnPosition& position) {
        const auto tile = world.lodTiles.find(position);
        return tile == world.lodTiles.end() || tile->second.wantedCellSize != 0;
    }), promotions.end());
    if (detailChanged)
        ++world.renderRevision;
}

bool DetailedReplacementReady(const World& world, const ColumnPosition& position, LodMask mask)
{
    const auto entry = world.renderRegions.find(position);
    if (entry == world.renderRegions.end())
        return false;
    const auto& region = entry->second;
    if (mask == fullLodMask)
        return region.ready;
    for (int i = 0; i < columnsPerRenderRegion; ++i)
        if ((mask & (1u << i)) && !region.columns[i])
            return false;
    return true;
}

void FinishLodHandoffs(World& world)
{
    const auto finishBatch = [&](const ColumnPosition& position) {
        for (int i = 0; i < lodGroupCount; ++i)
        {
            const auto member = LodGroupMember(position, i);
            const auto& tile = world.lodTiles.at(member);
            const bool ready = tile.wantedCellSize == 0 ? DetailedReplacementReady(world, member, tile.wanted)
                                                       : tile.uploaded == fullLodMask;
            if (!ready)
                return false;
        }
        const auto group = world.lodGroups.find(position);
        RetireRegionGeometry(world, group->second.geometry);
        world.lodGroups.erase(group);
        for (int i = 0; i < lodGroupCount; ++i)
            world.lodTiles.at(LodGroupMember(position, i)).batched = false;
        return true;
    };
    auto& groups = world.lodGroupHandoffs;
    groups.erase(std::remove_if(groups.begin(), groups.end(), finishBatch), groups.end());

    const auto finishTile = [&](const ColumnPosition& position) {
        const auto entry = world.lodTiles.find(position);
        auto& tile = entry->second;
        if (tile.batched || !DetailedReplacementReady(world, position, tile.wanted))
            return false;
        RetireRegionGeometry(world, tile.geometry);
        world.lodTiles.erase(entry);
        return true;
    };
    auto& tiles = world.lodPromotions;
    tiles.erase(std::remove_if(tiles.begin(), tiles.end(), finishTile), tiles.end());
}

void DiscardLodUpload(LodStream& lod)
{
    if (lod.uploading)
        ReleaseChunkMeshes(lod.uploading->geometry);
    lod.uploading.reset();
}

bool UpdateLod(World& world, LodStream& lod)
{
    if (!world.streamCenter)
        return false;
    if (lod.center != world.streamCenter || lod.distance != world.streamDistance || lod.editRevision < world.terrainEditRevision)
    {
        const auto& center = *world.streamCenter;
        const bool localMove = lod.center && std::abs((*lod.center)[0] - center[0]) <= renderRegionSize * 2 &&
                               std::abs((*lod.center)[1] - center[1]) <= renderRegionSize * 2;
        const bool incremental = localMove && lod.distance == world.streamDistance &&
                                 lod.editRevision >= world.terrainEditRevision;
        RetargetLod(world, center, world.streamDistance, incremental ? lod.center : std::nullopt);
        lod.center = world.streamCenter;
        lod.distance = world.streamDistance;
        lod.editRevision = world.editRevision;
        lod.idle = false;
    }

    if (lod.building)
    {
        auto prepared = lod.worker.Take();
        if (!prepared)
            return true;
        lod.building = false;
        lod.uploading.emplace(std::move(*prepared));
    }

    if (lod.uploading)
    {
        auto& build = *lod.uploading;
        const auto& [position, seed, mask, cellSizes, grouped, flatTerrain] = build.request;
        const auto group = world.lodGroups.find(position);
        const auto tile = world.lodTiles.find(position);
        const bool wanted = grouped ? group != world.lodGroups.end() && !group->second.retiring &&
                                        group->second.wantedCellSizes == cellSizes
                                    : tile != world.lodTiles.end() && tile->second.wanted == mask &&
                                        tile->second.wantedCellSize == cellSizes.front();
        if (wanted)
        {
            if (build.nextUpload < build.batches.size() &&
                UploadChunkMesh(build.geometry.meshes[build.nextUpload], build.batches[build.nextUpload]))
            {
                if (++build.nextUpload < build.batches.size())
                    return true;
                if (grouped)
                {
                    RetireRegionGeometry(world, group->second.geometry);
                    group->second.geometry = std::move(build.geometry);
                    group->second.uploadedCellSizes = cellSizes;
                    for (int i = 0; i < lodGroupCount; ++i)
                        world.lodTiles.at(LodGroupMember(position, i)).batched = true;
                }
                else
                {
                    RetireRegionGeometry(world, tile->second.geometry);
                    tile->second.geometry = std::move(build.geometry);
                    tile->second.uploaded = mask;
                    tile->second.uploadedCellSize = cellSizes.front();
                    tile->second.representedChunks = static_cast<int>(std::bitset<columnsPerRenderRegion>(mask).count()) *
                                                     chunksY;
                }
            }
            else if (grouped)
            {
                group->second.failed = true;
                if (group->second.geometry.meshes.empty())
                    for (int i = 0; i < lodGroupCount; ++i)
                        world.lodTiles.at(LodGroupMember(position, i)).inGroup = false;
            }
            else
                tile->second.failed = true;
        }
        DiscardLodUpload(lod);
    }

    if (lod.idle)
        return false;
    std::optional<LodRequest> nearest;
    int nearestDistance = std::numeric_limits<int>::max();
    const auto consider = [&](const ColumnPosition& position, LodMask mask, LodCellSizes cellSizes, bool grouped,
                              bool finishingHandoff = false) {
        int distance = RegionDistanceSquared(position, *world.streamCenter);
        if (finishingHandoff)
            distance -= maxRenderDistance * maxRenderDistance;
        if (distance < nearestDistance)
        {
            nearest = LodRequest{position, world.seed, mask, cellSizes, grouped, world.flatTerrain};
            nearestDistance = distance;
        }
    };
    for (const auto& [position, group] : world.lodGroups)
        if (!group.retiring && !group.failed && group.wantedCellSizes != group.uploadedCellSizes)
            consider(position, fullLodMask, group.wantedCellSizes, true);
    for (const auto& [position, tile] : world.lodTiles)
        if (tile.wantedCellSize != 0 && !tile.inGroup && !tile.failed &&
            (tile.wanted != tile.uploaded || tile.wantedCellSize != tile.uploadedCellSize))
            consider(position, tile.wanted, {tile.wantedCellSize}, false, tile.batched);

    if (!nearest)
    {
        lod.idle = true;
        return false;
    }
    lod.worker.Submit(*nearest);
    lod.building = true;
    return true;
}

ColumnRequest MakeColumnRequest(const World& world, const ColumnPosition& position)
{
    ColumnRequest request{position, world.divisions, world.seed, world.editRevision, {}, world.flatTerrain};
    for (const auto& neighbor : MeshNeighborhood(position))
    {
        const auto [first, end] = ColumnEdits(world.edits, neighbor);
        request.edits.insert(first, end);
    }
    return request;
}

bool SnapshotMatches(const World& world, PreparedColumn& prepared)
{
    if (world.editRevision == prepared.editRevision)
        return true;

    for (const auto& neighbor : MeshNeighborhood(prepared.position))
    {
        auto [current, currentEnd] = ColumnEdits(world.edits, neighbor);
        auto [built, builtEnd] = ColumnEdits(prepared.edits, neighbor);
        while (current != currentEnd && built != builtEnd)
        {
            if (current->first != built->first || current->second.block != built->second.block ||
                current->second.children != built->second.children)
            {
                return false;
            }
            ++current;
            ++built;
        }
        if (current != currentEnd || built != builtEnd)
            return false;
    }
    prepared.editRevision = world.editRevision;
    return true;
}

enum class UploadState { Pending, Complete };

Chunk* ChunkAtOrigin(World& world, const GridPosition& origin)
{
    return LoadedChunkAt(world, {origin[0] * world.divisions, origin[1] * world.divisions, origin[2] * world.divisions});
}

void DiscardEditUpload(World& world, EditMeshStream& edits)
{
    if (edits.uploading)
        for (auto& chunk : edits.uploading->chunks)
            RetireRegionGeometry(world, chunk.geometry);
    edits.uploading.reset();
}

bool UpdateEditMeshes(World& world, EditMeshStream& edits)
{
    if (edits.building)
    {
        auto result = edits.worker.Take();
        if (!result)
            return false;
        edits.building = false;
        if (result->ready)
            edits.uploading.emplace(std::move(*result));
        else
            edits.retryAt = GetTime() + 0.25;
    }

    bool uploaded = false;
    if (edits.uploading)
    {
        auto& result = *edits.uploading;
        std::array<Chunk*, AffectedChunks::capacity> current{};
        for (int i = 0; i < result.count; ++i)
        {
            const auto& target = result.chunks[i].target;
            Chunk* chunk = ChunkAtOrigin(world, target.origin);
            if (chunk && chunk->pendingMeshRevision == target.revision)
                current[i] = chunk;
        }
        if (std::all_of(current.begin(), current.begin() + result.count, [](const Chunk* chunk) { return chunk != nullptr; }))
        {
            // Upload one GPU batch per frame. Leave the old meshes on screen until the whole edit can swap.
            while (result.nextChunk < result.count)
            {
                auto& build = result.chunks[result.nextChunk];
                if (build.nextUpload == build.batches.size())
                {
                    ++result.nextChunk;
                    continue;
                }
                if (uploaded)
                    return true;
                if (!UploadChunkMesh(build.geometry.meshes[build.nextUpload], build.batches[build.nextUpload]))
                {
                    edits.retryAt = GetTime() + 0.25;
                    break;
                }
                ++build.nextUpload;
                uploaded = true;
            }
            if (result.nextChunk == result.count)
            {
                for (int i = 0; i < result.count; ++i)
                {
                    Chunk& chunk = *current[i];
                    InvalidateRegion(world, chunk);
                    RetireRegionGeometry(world, chunk.geometry);
                    chunk.geometry = std::move(result.chunks[i].geometry);
                    chunk.pendingMeshRevision = 0;
                }
                edits.lastMeshMs = result.meshMs;
            }
        }
        DiscardEditUpload(world, edits);
    }

    auto& dirty = world.dirtyEditChunks;
    if (dirty.empty() || GetTime() < edits.retryAt)
        return uploaded;
    dirty.erase(std::remove_if(dirty.begin(), dirty.end(), [&](const GridPosition& origin) {
        const auto* chunk = ChunkAtOrigin(world, origin);
        return !chunk || chunk->pendingMeshRevision == 0;
    }), dirty.end());
    if (dirty.empty())
        return uploaded;

    try
    {
        EditMeshRequest request{world.divisions, world.seed};
        request.flatTerrain = world.flatTerrain;
        for (const auto& origin : dirty)
        {
            if (request.count == AffectedChunks::capacity)
                break;
            request.targets[request.count++] = {origin, ChunkAtOrigin(world, origin)->pendingMeshRevision};
            const ColumnPosition column{FloorDivide(origin[0], chunkSize), FloorDivide(origin[2], chunkSize)};
            for (const auto& neighbor : MeshNeighborhood(column))
            {
                const auto [first, last] = ColumnEdits(world.edits, neighbor);
                request.edits.insert(first, last);
            }
        }
        edits.worker.Submit(std::move(request));
        edits.building = true;
    }
    catch (const std::bad_alloc&)
    {
        edits.retryAt = GetTime() + 0.25;
    }
    return uploaded;
}

UploadState UploadPreparedColumn(PreparedColumn& prepared, TerrainGpuUploads* uploader = nullptr)
{
    const auto start = StreamClock::now();
    int uploads = 0;
    while (prepared.nextLayer < chunksY)
    {
        auto& staged = prepared.uploads[prepared.nextLayer];
        if (prepared.nextBatch == staged.size())
        {
            ++prepared.nextLayer;
            prepared.nextBatch = 0;
            continue;
        }

        // Never call raylib's mesh upload from the worker. Yield between mesh batches.
        if (uploads >= 2 || (uploads > 0 && MillisecondsSince(start) >= 1.5))
        {
            prepared.uploadMs += MillisecondsSince(start);
            return UploadState::Pending;
        }

        const std::size_t batch = prepared.nextBatch;
        auto& geometry = (*prepared.column)[prepared.nextLayer].geometry;
        Mesh& mesh = geometry.meshes[batch];
        mesh = std::exchange(staged[batch].arrays, {});
        if (uploader)
            uploader->Upload(mesh, staged[batch].packed);
        else
            UploadMesh(&mesh, false);

        ++uploads;
        ++prepared.nextBatch;
    }
    prepared.uploadMs += MillisecondsSince(start);
    return UploadState::Complete;
}

bool WithinRadius(const ColumnPosition& position, const ColumnPosition& center, int radius)
{
    const std::int64_t dx = static_cast<std::int64_t>(position[0]) - center[0];
    const std::int64_t dz = static_cast<std::int64_t>(position[1]) - center[1];
    return std::abs(dx) <= radius && std::abs(dz) <= radius && dx * dx + dz * dz <= radius * radius;
}

struct ColumnDisk
{
    ColumnPosition center;
    int radius;
};

struct ColumnSpan
{
    int first;
    int last;
};

std::optional<ColumnSpan> DiskRow(const ColumnDisk& disk, int z)
{
    const std::int64_t dz = static_cast<std::int64_t>(z) - disk.center[1];
    if (std::abs(dz) > disk.radius)
        return std::nullopt;

    const int width = static_cast<int>(std::sqrt(static_cast<double>(disk.radius * disk.radius - dz * dz)));
    return ColumnSpan{disk.center[0] - width, disk.center[0] + width};
}

template <typename Visitor>
void VisitDiskDifference(const ColumnDisk& disk, const std::optional<ColumnDisk>& other, Visitor visit)
{
    // Subtract two X intervals on each row. Only visit positions in the exposed borders.
    for (int z = disk.center[1] - disk.radius; z <= disk.center[1] + disk.radius; ++z)
    {
        const ColumnSpan row = *DiskRow(disk, z);
        const auto overlap = other ? DiskRow(*other, z) : std::nullopt;
        if (!overlap)
        {
            for (int x = row.first; x <= row.last; ++x)
                visit(ColumnPosition{x, z});
            continue;
        }

        for (int x = row.first, end = std::min(row.last, overlap->first - 1); x <= end; ++x)
            visit(ColumnPosition{x, z});
        for (int x = std::max(row.first, overlap->last + 1); x <= row.last; ++x)
            visit(ColumnPosition{x, z});
    }
}

int ColumnDistanceSquared(const ColumnPosition& position, const ColumnPosition& center)
{
    const int dx = position[0] - center[0];
    const int dz = position[1] - center[1];
    return dx * dx + dz * dz;
}

ColumnPriority PredictColumnPriority(Vector3 eye, Vector3 velocity, const ColumnPosition& center, int distance)
{
    constexpr float leadSeconds = 4.0f;
    constexpr float maxLead = renderRegionSize * chunkSize;
    Vector3 ahead = eye;
    const float speed = std::hypot(velocity.x, velocity.z);
    if (speed > 0.25f)
    {
        const float lead = std::min(leadSeconds, maxLead / speed);
        ahead.x += velocity.x * lead;
        ahead.z += velocity.z * lead;
    }
    return {StreamCenterFor(eye, 1), center, StreamCenterFor(ahead, distance)};
}

int ColumnRank(const ColumnPosition& position, const ColumnPriority& priority)
{
    constexpr int immediateRadius = 4;
    constexpr int detailEdge = lodBands.front().firstChunk - lodReturnMargin;
    constexpr int category = 1 << 20;
    const int playerDistance = ColumnDistanceSquared(position, priority.player);
    if (playerDistance <= immediateRadius * immediateRadius)
        return playerDistance;

    const int futureDistance = ColumnDistanceSquared(position, priority.ahead);
    const int distance = std::min(playerDistance, futureDistance);
    if (priority.ahead != priority.center)
    {
        const auto region = RenderRegionAt(position);
        const int regionDistance = std::min(RegionDistanceSquared(region, priority.ahead),
                                           RegionDistanceSquared(region, priority.center));
        // Finish neighboring columns of a transitioning region together.
        if (regionDistance < detailEdge * detailEdge)
            return category + regionDistance * 1024 + distance;
    }
    return 2 * category + distance;
}

bool PrefetchColumnFirst(const PendingColumn& a, const PendingColumn& b)
{
    return a.rank == b.rank ? a.position > b.position : a.rank > b.rank;
}

void RefreshColumnQueue(World& world, const ColumnPriority& priority)
{
    for (auto& column : world.pendingColumns)
        column.rank = ColumnRank(column.position, priority);
    std::make_heap(world.pendingColumns.begin(), world.pendingColumns.end(), PrefetchColumnFirst);
}

void RequeueColumn(World& world, ColumnStream& stream, const ColumnPosition& position)
{
    world.pendingColumns.push_back({position, ColumnRank(position, *stream.priority)});
    std::push_heap(world.pendingColumns.begin(), world.pendingColumns.end(), PrefetchColumnFirst);
}

bool WantsDetailedColumn(const ColumnPosition& position, const ColumnPosition& center, int radius,
                         const std::set<ColumnPosition>& overrides)
{
    return WithinRadius(position, center, std::min(radius, maxDetailDistance)) ||
           (!overrides.empty() && WithinRadius(position, center, radius) && overrides.count(RenderRegionAt(position)) != 0);
}

std::set<ColumnPosition> EditedDetailRegions(const EditJournal& edits)
{
    std::set<ColumnPosition> regions;
    for (const auto& [key, value] : edits)
    {
        const auto [x, z, layer, cell] = key;
        regions.insert(RenderRegionAt({x, z}));
        const int localX = cell % chunkSize;
        const int localZ = cell / (chunkSize * chunkSize);
        const int dx = localX == 0 ? -1 : (localX == chunkSize - 1 ? 1 : 0);
        const int dz = localZ == 0 ? -1 : (localZ == chunkSize - 1 ? 1 : 0);
        if (dx)
            regions.insert(RenderRegionAt({x + dx, z}));
        if (dz)
            regions.insert(RenderRegionAt({x, z + dz}));
        if (dx && dz)
            regions.insert(RenderRegionAt({x + dx, z + dz}));
    }
    return regions;
}

template <typename Visitor>
void VisitOutsideDetailDisk(const std::set<ColumnPosition>& overrides, const ColumnDisk& disk,
                            int renderDistance, Visitor visit)
{
    for (const auto& [regionX, regionZ] : overrides)
        for (int z = 0; z < renderRegionSize; ++z)
            for (int x = 0; x < renderRegionSize; ++x)
            {
                const ColumnPosition position{regionX * renderRegionSize + x, regionZ * renderRegionSize + z};
                if (!WithinRadius(position, disk.center, disk.radius) &&
                    WithinRadius(position, disk.center, renderDistance))
                    visit(position);
            }
}

void RetargetStreaming(World& world, ColumnStream& stream, const ColumnPosition& center, int distance)
{
    const ColumnDisk next{center, std::min(distance, maxDetailDistance)};
    const int previousDistance = world.streamDistance;
    const auto previous = world.streamCenter
                              ? std::optional<ColumnDisk>{{*world.streamCenter, std::min(previousDistance, maxDetailDistance)}}
                              : std::nullopt;
    std::optional<std::set<ColumnPosition>> changedOverrides;
    if (world.detailEditRevision != world.editRevision)
    {
        changedOverrides.emplace(std::exchange(world.detailOverrides, EditedDetailRegions(world.edits)));
        world.detailEditRevision = world.editRevision;
    }
    const auto& oldOverrides = changedOverrides ? *changedOverrides : world.detailOverrides;
    world.streamCenter = center;
    world.streamDistance = distance;
    const auto wantsColumn = [&](const ColumnPosition& position) {
        return WantsDetailedColumn(position, center, distance, world.detailOverrides);
    };

    if (previous)
    {
        const auto remove = [&](const ColumnPosition& position) {
            if (wantsColumn(position))
                return;
            const auto column = world.columns.find(position);
            if (column == world.columns.end())
                return;

            RemoveColumnFromRegion(world, position);
            try
            {
                stream.retiring.push_back(std::move(column->second));
            }
            catch (const std::bad_alloc&)
            {
                UnloadColumn(*column->second);
            }
            world.columns.erase(column);
        };
        VisitDiskDifference(*previous, next, remove);
        VisitOutsideDetailDisk(oldOverrides, *previous, previousDistance, remove);

        world.pendingColumns.erase(std::remove_if(world.pendingColumns.begin(), world.pendingColumns.end(),
                                                   [&](const PendingColumn& column) { return !wantsColumn(column.position); }),
                                   world.pendingColumns.end());
    }

    const auto enqueue = [&](const ColumnPosition& position) {
        if (previous && WantsDetailedColumn(position, previous->center, previousDistance, oldOverrides))
            return;
        // An in-flight column can still be ready by the time the player moves back into range.
        if (stream.building != position && (!stream.uploading || stream.uploading->position != position))
            world.pendingColumns.push_back({position});
    };
    VisitDiskDifference(next, previous, enqueue);
    VisitOutsideDetailDisk(world.detailOverrides, next, distance, enqueue);

    if (!stream.priority || stream.priority->center != center)
        stream.priority = ColumnPriority{center, center, center};
    RefreshColumnQueue(world, *stream.priority);
}

void RetryStreaming(World& world)
{
    TraceLog(LOG_WARNING, "Chunk streaming could not allocate a column; retrying shortly");
    world.retryStreamingAt = GetTime() + 1.0;
}

void DiscardUpload(ColumnStream& stream)
{
    if (stream.uploading && stream.uploading->column)
        UnloadColumn(*stream.uploading->column);
    stream.uploading.reset();
}

void ReleaseRetiredMeshes(World& world, ColumnStream& stream, bool drain = false)
{
    const auto start = StreamClock::now();
    const auto release = [&](const Mesh& mesh) {
        if (mesh.triangleCount <= 0)
            return;
        if (drain)
            UnloadMesh(mesh);
        else
            stream.gpuUploads.Retire(mesh);
    };
    while (!world.retiredRegionMeshes.empty() || !stream.retiring.empty())
    {
        if (!world.retiredRegionMeshes.empty())
        {
            auto& meshes = world.retiredRegionMeshes.front();
            release(meshes.back());
            meshes.pop_back();
            if (meshes.empty())
                world.retiredRegionMeshes.pop_front();
        }
        else
        {
            auto& column = *stream.retiring.front();
            auto& meshes = column[stream.retiringLayer].geometry.meshes;
            if (!meshes.empty())
            {
                release(meshes.back());
                meshes.pop_back();
            }
            if (meshes.empty() && ++stream.retiringLayer == chunksY)
            {
                stream.retiring.pop_front();
                stream.retiringLayer = 0;
            }
        }
        if (!drain && MillisecondsSince(start) >= 1.0)
            break;
    }
}

void UpdateStreaming(World& world, ColumnStream& stream, Vector3 eye, int distance, Vector3 velocity = {})
{
    const ColumnPosition center = StreamCenterFor(eye, distance);
    const auto priority = PredictColumnPriority(eye, velocity, center, distance);
    const bool priorityChanged = !stream.priority || !(*stream.priority == priority);
    if (priorityChanged)
        stream.priority = priority;
    const bool retarget = world.streamCenter != center || world.streamDistance != distance ||
                          world.detailEditRevision < world.terrainEditRevision;
    if (retarget)
    {
        world.retryStreamingAt = 0.0;
        RetargetStreaming(world, stream, center, distance);
    }
    else if (priorityChanged)
        RefreshColumnQueue(world, priority);
    stream.gpuUploads.BeginFrame();
    ReleaseRetiredMeshes(world, stream);
    const auto wantsColumn = [&](const ColumnPosition& position) {
        return WantsDetailedColumn(position, center, distance, world.detailOverrides);
    };

    if (stream.uploading && !wantsColumn(stream.uploading->position))
        DiscardUpload(stream);

    if (!stream.uploading && stream.building)
    {
        if (auto prepared = stream.worker.Take())
        {
            stream.building.reset();
            if (wantsColumn(prepared->position))
            {
                if (prepared->column)
                    stream.uploading.emplace(std::move(*prepared));
                else
                {
                    RequeueColumn(world, stream, prepared->position);
                    RetryStreaming(world);
                }
            }
        }
    }

    if (stream.uploading)
    {
        auto& prepared = *stream.uploading;
        if (!SnapshotMatches(world, prepared))
        {
            RequeueColumn(world, stream, prepared.position);
            DiscardUpload(stream);
        }
        else
        {
            const UploadState status = UploadPreparedColumn(prepared, &stream.gpuUploads);
            if (status == UploadState::Complete)
            {
                try
                {
                    // The column becomes visible only when all its GPU meshes are ready.
                    if (PublishColumn(world, prepared.position, prepared.column))
                    {
                        stream.generationMs = prepared.generationMs;
                        stream.meshingMs = prepared.meshingMs;
                        stream.uploadMs = prepared.uploadMs;
                        stream.uploading.reset();
                    }
                    else
                    {
                        DiscardUpload(stream);
                    }
                }
                catch (const std::bad_alloc&)
                {
                    RequeueColumn(world, stream, prepared.position);
                    DiscardUpload(stream);
                    RetryStreaming(world);
                }
            }
        }
    }

    if (!stream.building && !world.pendingColumns.empty() && GetTime() >= world.retryStreamingAt)
    {
        try
        {
            const ColumnPosition position = world.pendingColumns.front().position;
            stream.worker.Submit(MakeColumnRequest(world, position));
            stream.building = position;
            std::pop_heap(world.pendingColumns.begin(), world.pendingColumns.end(), PrefetchColumnFirst);
            world.pendingColumns.pop_back();
        }
        catch (const std::bad_alloc&)
        {
            RetryStreaming(world);
        }
    }
}

void UnloadWorld(World& world)
{
    for (auto& [position, region] : world.renderRegions)
        ReleaseChunkMeshes(region.geometry);
    world.renderRegions.clear();
    for (auto& [position, tile] : world.lodTiles)
        ReleaseChunkMeshes(tile.geometry);
    world.lodTiles.clear();
    for (auto& [position, group] : world.lodGroups)
        ReleaseChunkMeshes(group.geometry);
    world.lodGroups.clear();
    for (auto& [position, column] : world.columns)
        UnloadColumn(*column);
    world.columns.clear();
}

struct RegionSource
{
    const Mesh* mesh;
    Vector3 offset;
};

struct RegionBuild
{
    ColumnPosition position{};
    std::uint64_t revision = 0;
    int chunkCount = 0;
    std::vector<RegionSource> sources;
    std::size_t nextSource = 0;
    std::vector<MeshData> batches;
    ChunkGeometry geometry;
    std::size_t nextUpload = 0;
};

struct RenderBatcher
{
    std::optional<RegionBuild> pending;
    std::uint64_t idleRevision = 0;
};

RegionBuild StartRegionBuild(const ColumnPosition& position, const RenderRegion& region)
{
    RegionBuild build;
    build.position = position;
    build.revision = region.revision;
    const auto [regionX, regionY, regionZ] = RenderRegionOrigin(position);
    const float infinity = std::numeric_limits<float>::infinity();
    build.geometry.bounds = {{infinity, infinity, infinity}, {-infinity, -infinity, -infinity}};
    for (const Column* column : region.columns)
    {
        for (const Chunk& chunk : *column)
        {
            if (chunk.geometry.opaqueCount == 0)
                continue;

            ++build.chunkCount;
            const auto [x, y, z] = chunk.origin;
            const Vector3 offset{static_cast<float>(x - regionX), static_cast<float>(y - regionY),
                                 static_cast<float>(z - regionZ)};
            for (std::size_t i = 0; i < chunk.geometry.opaqueCount; ++i)
                build.sources.push_back({&chunk.geometry.meshes[i], offset});

            build.geometry.bounds.min = Vector3Min(build.geometry.bounds.min, chunk.geometry.bounds.min);
            build.geometry.bounds.max = Vector3Max(build.geometry.bounds.max, chunk.geometry.bounds.max);
            for (std::size_t i = 0; i < chunk.geometry.occluderCount; ++i)
                KeepOccluder(build.geometry, chunk.geometry.occluders[i]);
        }
    }
    return build;
}

void AppendRegionMesh(std::vector<MeshData>& batches, const RegionSource& source)
{
    const Mesh& mesh = *source.mesh;
    constexpr std::size_t maxVertices = std::numeric_limits<unsigned short>::max() + std::size_t{1};
    if (batches.empty() || batches.back().positions.size() / 3 + mesh.vertexCount > maxVertices)
        batches.emplace_back();

    MeshData& batch = batches.back();
    const std::size_t baseVertex = batch.positions.size() / 3;
    batch.positions.resize((baseVertex + mesh.vertexCount) * 3);
    auto vertex = batch.positions.data() + baseVertex * 3;
    for (int i = 0; i < mesh.vertexCount; ++i)
    {
        *vertex++ = mesh.vertices[3 * i] + source.offset.x;
        *vertex++ = mesh.vertices[3 * i + 1] + source.offset.y;
        *vertex++ = mesh.vertices[3 * i + 2] + source.offset.z;
    }
    const auto oldIndexCount = batch.indices.size();
    batch.indices.resize(oldIndexCount + mesh.triangleCount * 3);
    std::transform(mesh.indices, mesh.indices + mesh.triangleCount * 3, batch.indices.data() + oldIndexCount,
                   [baseVertex](unsigned short index) { return static_cast<unsigned short>(baseVertex + index); });
    batch.colors.insert(batch.colors.end(), mesh.colors, mesh.colors + mesh.vertexCount * 4);
    batch.normals.insert(batch.normals.end(), mesh.normals, mesh.normals + mesh.vertexCount * 3);
}

void DiscardRegionBuild(RenderBatcher& batcher)
{
    if (batcher.pending)
        ReleaseChunkMeshes(batcher.pending->geometry);
    batcher.pending.reset();
}

void UpdateRenderBatches(World& world, RenderBatcher& batcher, double budgetMs = 1.5, int uploadLimit = 1)
{
    const auto start = StreamClock::now();
    int uploads = 0;
    do
    {
        if (!batcher.pending)
        {
            if (batcher.idleRevision == world.renderRevision)
                return;

            auto next = world.renderRegions.end();
            int nearest = std::numeric_limits<int>::max();
            const ColumnPosition center = RenderRegionAt(world.streamCenter.value_or(ColumnPosition{}));
            for (auto entry = world.renderRegions.begin(); entry != world.renderRegions.end(); ++entry)
            {
                const auto& [position, region] = *entry;
                if (region.useLod || region.loadedColumns != columnsPerRenderRegion || region.ready ||
                    region.failedRevision == region.revision)
                    continue;

                int distance = std::max(std::abs(position[0] - center[0]), std::abs(position[1] - center[1]));
                const auto tile = world.lodTiles.find(position);
                if (tile != world.lodTiles.end() && tile->second.wantedCellSize == 0)
                    distance -= maxRenderDistance;
                if (distance < nearest)
                {
                    nearest = distance;
                    next = entry;
                }
            }
            if (next == world.renderRegions.end())
            {
                batcher.idleRevision = world.renderRevision;
                return;
            }

            try
            {
                batcher.pending.emplace(StartRegionBuild(next->first, next->second));
            }
            catch (const std::bad_alloc&)
            {
                next->second.failedRevision = next->second.revision;
                return;
            }
        }

        RegionBuild& build = *batcher.pending;
        const auto entry = world.renderRegions.find(build.position);
        if (entry == world.renderRegions.end() || entry->second.revision != build.revision || entry->second.useLod)
        {
            DiscardRegionBuild(batcher);
            continue;
        }

        RenderRegion& region = entry->second;
        try
        {
            if (build.nextSource < build.sources.size())
            {
                AppendRegionMesh(build.batches, build.sources[build.nextSource++]);
            }
            else if (build.nextUpload < build.batches.size())
            {
                if (uploads >= uploadLimit)
                    return;
                if (build.nextUpload == 0)
                {
                    build.geometry.meshes.resize(build.batches.size());
                    build.geometry.opaqueCount = build.batches.size();
                }
                if (!UploadChunkMesh(build.geometry.meshes[build.nextUpload], build.batches[build.nextUpload]))
                {
                    region.failedRevision = region.revision;
                    DiscardRegionBuild(batcher);
                    return;
                }
                ++build.nextUpload;
                ++uploads;
            }
            else
            {
                region.geometry = std::move(build.geometry);
                region.batchedChunks = build.chunkCount;
                region.ready = true;
                batcher.pending.reset();
            }
        }
        catch (const std::bad_alloc&)
        {
            region.failedRevision = region.revision;
            DiscardRegionBuild(batcher);
            return;
        }
    }
    while (MillisecondsSince(start) < budgetMs);
}

struct TerrainDrawStats
{
    int drawn = 0;
    int drawCalls = 0;
    int frustumCulled = 0;
    int occlusionCulled = 0;
    int triangles = 0;
    int vertices = 0;
    int lodRegions = 0;
};

struct TerrainCandidate
{
    const ChunkGeometry* geometry;
    GridPosition origin;
    int chunkCount;
    visibility::ProjectedBounds projection;
    int lodRegions;
    bool visible = false;
};

struct TransparentCandidate
{
    const ChunkGeometry* geometry;
    GridPosition origin;
    float depth;
    visibility::ProjectedBounds projection;
};

void DrawTerrainShadowCasters(const void* context, const Material& material, const Matrix& viewProjection,
                              BoundingBox bounds)
{
    const auto& world = *static_cast<const World*>(context);
    const visibility::Frustum frustum(viewProjection);
    const auto drawGeometry = [&](const ChunkGeometry& geometry, const GridPosition& origin) {
        if (geometry.opaqueCount == 0 || !frustum.ProjectBounds(geometry.bounds, false))
            return;
        const auto [x, y, z] = origin;
        const Matrix transform = MatrixTranslate(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
        for (std::size_t i = 0; i < geometry.opaqueCount; ++i)
            DrawMesh(geometry.meshes[i], material, transform);
    };
    const auto regionAt = [](Vector3 point) {
        return ColumnPosition{static_cast<int>(std::floor(point.x / renderRegionSide)),
                              static_cast<int>(std::floor(point.z / renderRegionSide))};
    };
    const auto first = regionAt(bounds.min);
    const auto last = regionAt(bounds.max);
    for (int x = first[0]; x <= last[0]; ++x)
        for (int z = first[1]; z <= last[1]; ++z)
        {
            const ColumnPosition position{x, z};
            const auto tile = world.lodTiles.find(position);
            if (tile != world.lodTiles.end() && (tile->second.batched || tile->second.uploaded))
            {
                if (!tile->second.batched)
                    drawGeometry(tile->second.geometry, RenderRegionOrigin(position));
                continue;
            }
            const auto entry = world.renderRegions.find(position);
            if (entry == world.renderRegions.end())
                continue;
            const auto& region = entry->second;
            if (region.ready)
                drawGeometry(region.geometry, RenderRegionOrigin(position));
            else if (!region.useLod)
                for (const Column* column : region.columns)
                    if (column)
                        for (const Chunk& chunk : *column)
                            drawGeometry(chunk.geometry, chunk.origin);
        }
    const auto firstGroup = LodGroupAt(first);
    const auto lastGroup = LodGroupAt(last);
    for (int x = firstGroup[0]; x <= lastGroup[0]; x += lodGroupSide)
        for (int z = firstGroup[1]; z <= lastGroup[1]; z += lodGroupSide)
        {
            const ColumnPosition position{x, z};
            const auto group = world.lodGroups.find(position);
            if (group != world.lodGroups.end())
                drawGeometry(group->second.geometry, RenderRegionOrigin(position));
        }
}

TerrainDrawStats DrawTerrain(const World& world, const Material& material, bool useOcclusion, Vector3 eye,
                             std::vector<TerrainCandidate>& candidates, const RasterRenderBackend* wireframe,
                             std::vector<TransparentCandidate>& transparent, Vector3 forward)
{
    TerrainDrawStats stats;
    const Matrix viewProjection = MatrixMultiply(rlGetMatrixModelview(), rlGetMatrixProjection());
    const visibility::Frustum frustum(viewProjection);
    candidates.clear();
    transparent.clear();
    const auto addTransparent = [&](const ChunkGeometry& geometry, const GridPosition& origin) {
        if (wireframe || geometry.meshes.size() == geometry.opaqueCount)
            return;
        if (const auto projection = frustum.ProjectBounds(geometry.transparentBounds, useOcclusion))
        {
            const Vector3 center = Vector3Scale(Vector3Add(geometry.transparentBounds.min, geometry.transparentBounds.max), 0.5f);
            transparent.push_back({&geometry, origin, Vector3DotProduct(Vector3Subtract(center, eye), forward), *projection});
        }
    };
    const auto addCandidate = [&](const ChunkGeometry& geometry, const GridPosition& origin, int chunkCount,
                                  int lodRegions = 0) {
        if (lodRegions)
            addTransparent(geometry, origin);
        if (geometry.opaqueCount == 0)
            return;

        const auto projection = frustum.ProjectBounds(geometry.bounds, useOcclusion);
        if (projection)
            candidates.push_back({&geometry, origin, chunkCount, *projection, lodRegions});
        else
            stats.frustumCulled += chunkCount;
    };
    for (const auto& [position, region] : world.renderRegions)
    {
        const auto tile = world.lodTiles.find(position);
        if ((region.useLod && !region.ready) ||
            (tile != world.lodTiles.end() && (tile->second.batched || tile->second.uploaded)))
            continue;
        if (region.ready)
        {
            addCandidate(region.geometry, RenderRegionOrigin(position), region.batchedChunks);
            if (wireframe)
                continue;
        }

        for (const Column* column : region.columns)
        {
            if (!column)
                continue;
            for (const Chunk& chunk : *column)
            {
                if (!region.ready)
                    addCandidate(chunk.geometry, chunk.origin, 1);
                addTransparent(chunk.geometry, chunk.origin);
            }
        }
    }
    for (const auto& [position, group] : world.lodGroups)
        addCandidate(group.geometry, RenderRegionOrigin(position), lodGroupCount * columnsPerRenderRegion * chunksY,
                     lodGroupCount);
    for (const auto& [position, tile] : world.lodTiles)
        if (!tile.batched && tile.uploaded)
            addCandidate(tile.geometry, RenderRegionOrigin(position), tile.representedChunks, 1);

    if (useOcclusion)
        std::sort(candidates.begin(), candidates.end(), [](const TerrainCandidate& a, const TerrainCandidate& b) {
            return a.projection.nearestDepth < b.projection.nearestDepth;
        });
    std::optional<visibility::OcclusionBuffer> occlusion;
    if (useOcclusion)
        occlusion.emplace(viewProjection, eye);

    if (wireframe)
        wireframe->SetWireDepthPass(true);
    const Material& firstPass = wireframe ? wireframe->DepthMaterial() : material;
    for (auto& [geometry, origin, chunkCount, projection, lodRegions, visible] : candidates)
    {
        if (occlusion && occlusion->IsOccluded(projection))
        {
            stats.occlusionCulled += chunkCount;
            continue;
        }

        visible = true;
        stats.drawn += chunkCount;
        stats.lodRegions += lodRegions;
        const auto [x, y, z] = origin;
        const Matrix transform = MatrixTranslate(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
        for (std::size_t i = 0; i < geometry->opaqueCount; ++i)
        {
            const Mesh& mesh = geometry->meshes[i];
            ++stats.drawCalls;
            stats.triangles += mesh.triangleCount;
            stats.vertices += mesh.vertexCount;
            DrawMesh(mesh, firstPass, transform);
        }

        if (occlusion && occlusion->CanCoverTile(projection))
            for (std::size_t i = 0; i < geometry->occluderCount; ++i)
                occlusion->Add(geometry->occluders[i]);
    }
    if (occlusion)
    {
        // The opaque pass has filled its depth grid. Reject covered transparent meshes before sorting.
        const auto covered = [&](const TransparentCandidate& candidate) { return occlusion->IsOccluded(candidate.projection); };
        transparent.erase(std::remove_if(transparent.begin(), transparent.end(), covered), transparent.end());
    }
    if (wireframe)
    {
        wireframe->SetWireDepthPass(false);
        rlEnableWireMode();
        rlDisableDepthMask();
        for (const auto& candidate : candidates)
        {
            if (!candidate.visible)
                continue;
            const auto [x, y, z] = candidate.origin;
            const Matrix transform = MatrixTranslate(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
            for (std::size_t i = 0; i < candidate.geometry->opaqueCount; ++i)
            {
                ++stats.drawCalls;
                DrawMesh(candidate.geometry->meshes[i], material, transform);
            }
        }
        rlEnableDepthMask();
        rlDisableWireMode();
    }
    return stats;
}

void DrawTransparentTerrain(std::vector<TransparentCandidate>& candidates, const Material& material, TerrainDrawStats& stats)
{
    std::sort(candidates.begin(), candidates.end(), [](const TransparentCandidate& a, const TransparentCandidate& b) {
        return a.depth > b.depth;
    });
    rlDisableDepthMask();
    rlDisableBackfaceCulling();
    for (const auto& candidate : candidates)
    {
        const auto [x, y, z] = candidate.origin;
        const auto* geometry = candidate.geometry;
        const Matrix transform = MatrixTranslate(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
        for (std::size_t i = geometry->opaqueCount; i < geometry->meshes.size(); ++i)
        {
            const Mesh& mesh = geometry->meshes[i];
            ++stats.drawCalls;
            stats.triangles += mesh.triangleCount;
            stats.vertices += mesh.vertexCount;
            DrawMesh(mesh, material, transform);
        }
    }
    rlEnableBackfaceCulling();
    rlEnableDepthMask();
}

constexpr float droppedItemSize = 0.56f;

struct HeldItemPose
{
    Vector3 position;
    float yaw;
    float size;
    float pitch = 0.0f;
    float roll = 0.0f;
    Vector3 viewRight{};
    float viewPitch = 0.0f;
    float magazineTurn = 0.0f;
};

struct PlayerAnimation
{
    ItemId equipped;
    float time = 0.0f;
    float stride = 0.0f;
    float movement = 0.0f;
    float run = 0.0f;
    float pistolReady = 1.0f;
    float air = 0.0f;
    float swim = 0.0f;
    float fly = 0.0f;
    float equip = 1.0f;
    float swing = 0.0f;
    Vector2 sway{};
    std::array<std::size_t, blockMaterials.size()> nextFootstep{};
    std::array<std::size_t, blockMaterials.size()> nextLandingFootstep{};
};

float AnimationEase(float amount)
{
    amount = std::clamp(amount, 0.0f, 1.0f);
    return amount * amount * (3.0f - 2.0f * amount);
}

std::optional<int> UpdatePlayerAnimation(PlayerAnimation& animation, const Player& player, Camera3D before,
                                         Camera3D camera, float dt)
{
    if (dt <= 0.0f)
        return std::nullopt;
    const auto offset = Vector3Subtract(camera.position, before.position);
    const float distance = std::hypot(offset.x, offset.z);
    const float moved = distance < 1.25f ? distance : 0.0f;
    const auto blend = [dt](float a, float b, float rate) { return Lerp(a, b, 1.0f - std::exp(-dt * rate)); };
    animation.time += dt;
    animation.run = blend(animation.run, player.running && moved > 0.0f ? 1.0f : 0.0f, 10.0f);
    const float previousPhase = animation.stride;
    const float strideLength = Lerp(1.50f, 1.82f, animation.run);
    const float phase = previousPhase + (player.grounded ? moved * PI / strideLength : 0.0f);
    animation.stride = std::fmod(phase, PI * 2.0f);
    const float speed = player.running ? playerRunSpeed : playerWalkSpeed;
    animation.movement = blend(animation.movement, std::min(1.0f, moved / (speed * dt)), 12.0f);
    const bool steady = player.grounded && !player.flying && !player.swimming && moved <= 0.18f * dt;
    animation.pistolReady = std::clamp(animation.pistolReady + (steady ? dt / 0.30f : -dt / 0.42f), 0.0f, 1.0f);
    animation.swim = blend(animation.swim, player.swimming ? 1.0f : 0.0f, 8.0f);
    animation.fly = blend(animation.fly, player.flying ? 1.0f : 0.0f, 8.0f);
    const bool inAir = !player.swimming && !player.flying && !player.grounded;
    animation.air = blend(animation.air, inAir ? 1.0f : 0.0f, 14.0f);
    animation.equip = std::min(1.0f, animation.equip + dt * 5.6f);
    animation.swing = std::max(0.0f, animation.swing - dt * 4.2f);

    const auto look = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    const auto right = Vector3Normalize(Vector3CrossProduct(look, camera.up));
    const auto up = Vector3CrossProduct(right, look);
    const auto previousLook = Vector3Normalize(Vector3Subtract(before.target, before.position));
    const float alignment = Vector3DotProduct(look, previousLook);
    constexpr float fullSwayRate = 5.0f; // Radians per second.
    const auto turnSway = [&](Vector3 axis) {
        const float turn = std::atan2(-Vector3DotProduct(previousLook, axis), alignment);
        return std::clamp(turn / (fullSwayRate * dt), -1.0f, 1.0f);
    };
    animation.sway.x = blend(animation.sway.x, turnSway(right), 15.0f);
    animation.sway.y = blend(animation.sway.y, turnSway(up), 15.0f);
    const int contact = static_cast<int>(phase / PI);
    if (contact != static_cast<int>(previousPhase / PI))
        return contact % 2 == 1 ? -1 : 1;
    return std::nullopt;
}

void ObservePlayerItem(PlayerAnimation& animation, const ItemInstance* equipped)
{
    const std::string_view id = equipped ? std::string_view(equipped->id) : std::string_view{};
    if (animation.equipped != id)
    {
        animation.equipped = id;
        animation.equip = 0.0f;
        animation.swing = 0.0f;
    }
}

float UpdatePistolAim(float aim, bool aiming, float dt)
{
    const float step = (aiming ? 6.5f : 3.4f) * dt;
    return aiming ? std::min(aim + step, 1.0f) : std::max(aim - step, 0.0f);
}

float PistolSupportAmount(const PlayerAnimation& animation, float aim)
{
    return std::max(AnimationEase(animation.pistolReady), AnimationEase(aim));
}

constexpr float playerWaistHeight = 0.79f;

float PlayerTorsoPitch(float lookPitch)
{
    return std::clamp(lookPitch * 0.46f, -32.0f * DEG2RAD, 32.0f * DEG2RAD);
}

struct PlayerArmsFrame
{
    Vector3 origin, right, up, forward;
    float lookPitch;
};

PlayerArmsFrame GetPlayerArmsFrame(Camera3D eye, bool thirdPerson)
{
    const auto look = Vector3Normalize(Vector3Subtract(eye.target, eye.position));
    const auto right = Vector3Normalize(Vector3CrossProduct(look, eye.up));
    const float pitch = std::asin(std::clamp(look.y, -1.0f, 1.0f));
    if (!thirdPerson)
        return {eye.position, right, Vector3CrossProduct(right, look), look, pitch};

    const Vector3 upright{0, 1, 0};
    const auto up = Vector3RotateByAxisAngle(upright, right, PlayerTorsoPitch(pitch));
    const auto forward = Vector3CrossProduct(up, right);
    constexpr float eyeAboveWaist = eyeHeight - playerWaistHeight;
    const auto origin = Vector3Add(eye.position, Vector3Scale(Vector3Subtract(up, upright), eyeAboveWaist));
    return {origin, right, up, forward, pitch};
}

HeldItemPose GetHeldItemPose(Camera3D camera, const ItemDef& item, bool thirdPerson, float kick, float aim,
                             const PlayerAnimation& animation, std::optional<float> reload = std::nullopt,
                             float jamReaction = 0.0f, std::optional<float> cycle = std::nullopt,
                             std::optional<float> clearing = std::nullopt)
{
    const auto [origin, right, up, forward, lookPitch] = GetPlayerArmsFrame(camera, thirdPerson);
    const float heading = std::atan2(-forward.x, -forward.z);
    const bool pistol = item.muzzle.has_value();
    const float hipYaw = 0.80f + item.heldYawDegrees * DEG2RAD + (pistol ? 0.20f : 0.0f);
    const float support = pistol ? PistolSupportAmount(animation, aim) : 0.0f;
    aim = AnimationEase(aim);
    const float gait = animation.movement * (1.0f - animation.air) * (1.0f - animation.fly) * (1.0f - aim * 0.78f);
    const float bob = std::cos(animation.stride * 2.0f) * Lerp(0.015f, 0.036f, animation.run) * gait +
                      std::sin(animation.time * 2.65f) * 0.006f;
    const auto handling = reload ? reload : clearing ? clearing : cycle;
    const float lift = handling ? AnimationEase(std::min(*handling / 0.18f, (1.0f - *handling) / 0.24f)) : 0.0f;
    const float magazinePhase = reload && item.magazine ?
        1.0f - AnimationEase((*reload - magazineSeatProgress) / (reloadSlidePullProgress - magazineSeatProgress)) : 0.0f;
    const float magazineTilt = reload ? AnimationEase(*reload / 0.14f) * magazinePhase : 0.0f;
    const float rack = cycle ? AnimationEase(std::min(*cycle / 0.25f, (1.0f - *cycle) / 0.19f)) : 0.0f;
    const float equipLower = (1.0f - AnimationEase(animation.equip)) * (thirdPerson ? 0.18f : 0.30f);
    const float swing = std::sin(animation.swing * PI);
    const float ready = support * (1.0f - aim);
    const float lowCarry = pistol ? AnimationEase(animation.run) * (1.0f - support) : 0.0f;
    const float pump = -std::cos(animation.stride) * gait * lowCarry;
    const float handlingLift = pistol ? 0.0f : lift;
    const float side = thirdPerson ? (pistol ? Lerp(0.31f, 0.085f, aim) : 0.44f) : Lerp(0.39f, 0.0f, aim);
    const float height = thirdPerson ? Lerp(-0.60f, -0.27f, aim) : Lerp(-0.28f, -0.21f, aim);
    const float depth = thirdPerson ? (pistol ? Lerp(0.53f, 0.63f, aim) : 0.33f) : Lerp(0.99f, 0.94f, aim);
    const float swayAmount = (pistol ? Lerp(1.0f, 0.16f, aim) : 1.0f) * (thirdPerson ? 0.55f : 1.0f);
    const auto sway = Vector2Scale(animation.sway, swayAmount);
    const float handlingSide = magazineTilt * (thirdPerson ? 0.08f : 0.095f) -
                               lift * (1.0f - magazinePhase) * (thirdPerson ? 0.08f : 0.21f);
    const auto offset = Vector3Add(Vector3Scale(forward, depth + ready * 0.04f - lowCarry * (thirdPerson ? 0.14f : 0.10f) + pump * (1.0f - lift) * 0.10f +
                                               swing * 0.09f - kick * 0.12f - lift * 0.12f - jamReaction * 0.045f),
        Vector3Add(Vector3Scale(right, side - ready * 0.15f - lowCarry * 0.025f + handlingSide -
                                sway.x * 0.038f - rack * 0.045f + std::sin(animation.stride) * gait * 0.024f),
                   Vector3Scale(up, height + bob + pump * (thirdPerson ? 0.12f : 0.085f) + kick * 0.036f + handlingLift * (thirdPerson ? 0.18f : 0.22f) -
                                swing * 0.17f - equipLower + ready * 0.052f - lowCarry * (thirdPerson ? 0.14f : 0.065f) +
                                jamReaction * 0.024f - sway.y * 0.026f)));
    const float handlingYaw = pistol ? lift * 0.27f + rack * 0.36f - magazineTilt * 0.66f : -lift * 0.27f;
    return {Vector3Add(origin, offset),
            heading + Lerp(hipYaw, PI * 0.5f, aim) + handlingYaw - ready * 0.16f + sway.x * 0.045f,
            item.physicalSize.value_or(thirdPerson ? 0.48f : 0.44f),
            kick * 0.18f + handlingLift * 0.21f - swing * 0.67f - lowCarry * 0.22f +
            pump * (1.0f - lift) * 0.15f + jamReaction * 0.12f,
            handlingLift * 0.40f + lowCarry * 0.09f + sway.x * 0.065f + jamReaction * 0.09f + magazineTilt * 0.50f,
            right, lookPitch - sway.y * 0.040f, magazineTilt};
}

constexpr float magazineEjectEnd = 0.33f;
constexpr float magazineInsertStart = 0.45f;

Vector3 MagazineOffset(float progress)
{
    const float separation = progress < magazineEjectEnd ? progress / magazineEjectEnd :
        1.0f - std::clamp((progress - magazineInsertStart) / (magazineSeatProgress - magazineInsertStart), 0.0f, 1.0f);
    return Vector3Scale({-1.6f, -3.7f, 0.5f}, AnimationEase(separation));
}

struct VoxelItemModel
{
    std::vector<Mesh> meshes;
    std::size_t opaqueCount = 0;
    Vector3 center{};
    float size = 1.0f;
    Vector3 extent{};
    float dropSize = droppedItemSize;
    RenderTexture2D preview{};
    Mesh magazine{};
    Mesh slide{};
    Mesh trigger{};
    Vector3 triggerPivot{};
};

using MinedCounts = std::array<std::array<int, maxDivisions + 1>, blockMaterials.size()>;

void CountMinedBlocks(const VoxelCell& cell, int span, MinedCounts& counts)
{
    if (cell.children)
    {
        for (const auto& child : cell.children->cells)
            CountMinedBlocks(child, span / 2, counts);
    }
    else if (HasBlockFlag(cell.block, SOLID))
        ++counts[static_cast<unsigned>(cell.block)][span];
}

bool BreakBlockIntoDrops(World& world, const BuildRegion& region, const VoxelCell& cell,
                        const ItemRegistry& registry, WorldItems& items, std::list<ItemDrop>& pending)
{
    MinedCounts counts{};
    CountMinedBlocks(cell, region.span, counts);
    std::list<ItemDrop> drops;
    auto nextId = items.nextDropId;
    const auto [x, y, z] = region.origin;
    const float half = region.span * 0.5f;
    const Vector3 center{(x + half) * world.voxelSize, (y + half) * world.voxelSize, (z + half) * world.voxelSize};
    try
    {
        for (unsigned material = 0; material < counts.size(); ++material)
            for (int span = region.span; span > 0; span /= 2)
            {
                int remaining = counts[material][span];
                if (remaining == 0)
                    continue;
                const auto* def = registry.FindBlock(static_cast<BlockId>(material));
                if (!def)
                    return false;
                while (remaining > 0)
                {
                    if (nextId == std::numeric_limits<std::uint64_t>::max())
                        return false;
                    auto item = registry.Create(def->id, remaining);
                    item.blockDivisions = world.divisions / span;
                    remaining -= item.count;
                    drops.push_back({nextId++, std::move(item), center});
                }
            }
    }
    catch (const std::bad_alloc&)
    {
        return false;
    }
    // Allocate the drops first, so a failed edit or allocation cannot duplicate or lose blocks.
    if (drops.empty() || EditVoxels(world, region, BlockId::Air) == 0)
        return false;
    pending.splice(pending.end(), drops);
    items.nextDropId = nextId;
    return true;
}

class VoxelItemModels
{
public:
    VoxelItemModels() = default;
    VoxelItemModels(const VoxelItemModels&) = delete;
    VoxelItemModels& operator=(const VoxelItemModels&) = delete;

    ~VoxelItemModels()
    {
        if (casingMesh.vertexCount > 0)
            UnloadMesh(casingMesh);
        for (auto& [id, model] : models)
        {
            for (const auto& mesh : model.meshes)
                if (mesh.vertexCount > 0)
                    UnloadMesh(mesh);
            if (model.preview.id)
                UnloadRenderTexture(model.preview);
            if (model.magazine.vertexCount > 0)
                UnloadMesh(model.magazine);
            if (model.slide.vertexCount > 0)
                UnloadMesh(model.slide);
            if (model.trigger.vertexCount > 0)
                UnloadMesh(model.trigger);
        }
    }

    bool Load(const ItemRegistry& registry, const RasterRenderBackend& raster)
    {
        constexpr int side = ItemVoxelGrid::side;
        for (const auto& [id, definition] : registry.Definitions())
        {
            auto& model = models[id];
            Vector3 minimum{side, side, side}, maximum{};
            const auto batches = MeshItemGrid(definition.model, minimum, maximum);
            if (batches.empty())
                continue;
            const auto uploadPart = [&](const ItemVoxelGrid& grid, Mesh& mesh) {
                const auto part = MeshItemGrid(grid, minimum, maximum);
                return part.size() == 1 && !part.front().transparent && UploadChunkMesh(mesh, part.front());
            };
            if ((definition.magazine && !uploadPart(*definition.magazine, model.magazine)) ||
                (definition.slide && !uploadPart(*definition.slide, model.slide)))
                return false;
            if (definition.trigger)
            {
                if (!uploadPart(definition.trigger->grid, model.trigger))
                    return false;
                model.triggerPivot = definition.trigger->pivot;
            }
            model.center = Vector3Scale(Vector3Add(minimum, maximum), 0.5f);
            model.extent = Vector3Subtract(maximum, minimum);
            model.size = std::max({model.extent.x, model.extent.y, model.extent.z});
            model.dropSize = definition.physicalSize.value_or(droppedItemSize);
            model.meshes.resize(batches.size());
            for (std::size_t i = 0; i < batches.size(); ++i)
            {
                if (!UploadChunkMesh(model.meshes[i], batches[i]))
                    return false;
                model.opaqueCount += !batches[i].transparent;
            }
            model.preview = LoadRenderTexture(80, 80);
            if (!model.preview.id)
                return false;
            BeginTextureMode(model.preview);
            ClearBackground(BLANK);
            const Camera3D previewCamera{{1.6f, 1.5f, 2.6f}, {}, {0, 1, 0}, 1.65f, CAMERA_ORTHOGRAPHIC};
            BeginMode3D(previewCamera);
            raster.BindItemTextures(true);
            Draw(id, raster.ItemMaterial(true), {{}, 0.0f, 1.0f});
            raster.BindItemTextures(false);
            EndMode3D();
            EndTextureMode();
        }
        Vector3 casingMin{side, side, side}, casingMax{};
        const auto casing = MeshItemGrid(MakePistolCartridge(false), casingMin, casingMax);
        casingCenter = Vector3Scale(Vector3Add(casingMin, casingMax), 0.5f);
        casingExtent = casingMax.y - casingMin.y;
        return casing.size() == 1 && UploadChunkMesh(casingMesh, casing.front());
    }

    void Draw(const ItemId& id, const Material& material, const HeldItemPose& pose,
              bool laidFlat = false, std::optional<float> reload = std::nullopt, float slideTravel = 0.0f,
              float triggerPull = 0.0f) const
    {
        const auto& model = models.at(id);
        const Matrix transform = ModelTransform(model.center, model.size, pose, laidFlat);
        for (std::size_t i = 0; i < model.opaqueCount; ++i)
            DrawMesh(model.meshes[i], material, transform);
        if (model.slide.vertexCount > 0)
            DrawMesh(model.slide, material, MatrixMultiply(MatrixTranslate(-slideTravel, 0.0f, 0.0f), transform));
        if (model.trigger.vertexCount > 0)
        {
            const auto pivot = model.triggerPivot;
            auto hinge = MatrixMultiply(MatrixTranslate(-pivot.x, -pivot.y, -pivot.z),
                                        MatrixRotateZ(-0.27f * triggerPull));
            hinge = MatrixMultiply(hinge, MatrixTranslate(pivot.x, pivot.y, pivot.z));
            DrawMesh(model.trigger, material, MatrixMultiply(hinge, transform));
        }
        if (model.magazine.vertexCount > 0)
        {
            const float progress = reload.value_or(1.0f);
            if (progress < magazineEjectEnd || progress >= magazineInsertStart)
            {
                const auto offset = MagazineOffset(progress);
                const auto detached = MatrixMultiply(MatrixTranslate(offset.x, offset.y, offset.z), transform);
                DrawMesh(model.magazine, material, detached);
            }
        }
        if (model.opaqueCount < model.meshes.size())
        {
            rlDisableDepthMask();
            for (std::size_t i = model.opaqueCount; i < model.meshes.size(); ++i)
                DrawMesh(model.meshes[i], material, transform);
            rlEnableDepthMask();
        }
    }

    Texture2D Preview(const ItemId& id) const { return models.at(id).preview.texture; }
    float DropSize(const ItemId& id) const { return models.at(id).dropSize; }

    void DrawCasing(const Material& material, const HeldItemPose& pose) const
    {
        DrawMesh(casingMesh, material, ModelTransform(casingCenter, casingExtent, pose, false));
    }

    Vector3 Attachment(const ItemId& id, const HeldItemPose& pose, Vector3 point) const
    {
        const auto& model = models.at(id);
        return Vector3Transform(point, ModelTransform(model.center, model.size, pose, false));
    }

    Vector3 PlayerGrip(const ItemDef& item, const HeldItemPose& pose) const
    {
        const auto& model = models.at(item.id);
        const auto fallback = Vector3Add(model.center, {0.0f, -model.extent.y * 0.36f, model.extent.z * 0.20f});
        return Attachment(item.id, pose, item.handGrip.value_or(fallback));
    }

    Vector3 DropHalfExtents(const ItemId& id) const
    {
        const auto& model = models.at(id);
        return Vector3Scale({model.extent.x, model.extent.z, model.extent.y}, model.dropSize * 0.5f / model.size);
    }

private:
    static std::vector<MeshData> MeshItemGrid(const ItemVoxelGrid& grid, Vector3& minimum, Vector3& maximum)
    {
        constexpr int side = ItemVoxelGrid::side;
        std::vector<MeshData> batches;
        for (bool transparent : {false, true})
            for (int z = 0; z < side; ++z)
                for (int y = 0; y < side; ++y)
                    for (int x = 0; x < side; ++x)
                    {
                        const auto [block, shade] = grid.At(x, y, z);
                        if (block == BlockId::Air || HasBlockFlag(block, TRANSPARENT) != transparent)
                            continue;
                        minimum = Vector3Min(minimum, {float(x), float(y), float(z)});
                        maximum = Vector3Max(maximum, {float(x + 1), float(y + 1), float(z + 1)});
                        for (int axis = 0; axis < 3; ++axis)
                            for (int direction : {-1, 1})
                            {
                                GridPosition adjacent{x, y, z};
                                adjacent[axis] += direction;
                                const auto neighbor = grid.At(adjacent[0], adjacent[1], adjacent[2]).block;
                                if (neighbor != BlockId::Air &&
                                    (!HasBlockFlag(neighbor, TRANSPARENT) || (transparent && block >= neighbor)))
                                    continue;
                                std::array<float, 3> face{float(x), float(y), float(z)};
                                face[axis] += direction > 0 ? 1.0f : 0.0f;
                                AppendQuad(batches, face, axis, direction, 1.0f, 1.0f, fullLight, block, shade);
                            }
                    }
        return batches;
    }

    static Matrix ModelTransform(Vector3 center, float extent, const HeldItemPose& pose, bool laidFlat)
    {
        const float scale = pose.size / extent;
        Matrix transform = MatrixTranslate(-center.x, -center.y, -center.z);
        transform = MatrixMultiply(transform, MatrixScale(scale, scale, scale));
        if (laidFlat)
            transform = MatrixMultiply(transform, MatrixRotateX(PI * 0.5f));
        if (pose.roll != 0.0f)
            transform = MatrixMultiply(transform, MatrixRotateX(pose.roll));
        if (pose.pitch != 0.0f)
            transform = MatrixMultiply(transform, MatrixRotateZ(pose.pitch));
        transform = MatrixMultiply(transform, MatrixRotateY(pose.yaw));
        if (pose.viewPitch != 0.0f)
            transform = MatrixMultiply(transform, MatrixRotate(pose.viewRight, pose.viewPitch));
        return MatrixMultiply(transform, MatrixTranslate(pose.position.x, pose.position.y, pose.position.z));
    }

    std::map<ItemId, VoxelItemModel> models;
    Mesh casingMesh{};
    Vector3 casingCenter{};
    float casingExtent = 1.0f;
};

constexpr int itemSlotSize = 50;
constexpr int itemSlotGap = 5;
constexpr int slotKeys[] = {KEY_ONE, KEY_TWO, KEY_THREE, KEY_FOUR, KEY_FIVE, KEY_SIX};
static_assert(std::size(slotKeys) == ItemInventory::hotbarSlots);

void DrawInventorySlot(Rectangle bounds, const ItemInstance& item, int count, const ItemRegistry& registry,
                       const VoxelItemModels& models, bool highlighted, const char* label)
{
    constexpr int size = itemSlotSize;
    const int top = static_cast<int>(bounds.y);
    DrawRectangleRounded(bounds, 0.18f, 6, {19, 29, 32, 232});
    if (highlighted)
        DrawRectangleRoundedLines(bounds, 0.18f, 6, {161, 224, 174, 255});
    if (label)
        DrawText(label, int(bounds.x) + 4, top + 4, 10, RAYWHITE);
    if (count > 0)
    {
        const auto icon = models.Preview(item.id);
        const auto* definition = registry.Find(item.id);
        const bool hasDurability = definition && definition->maxDurability > 0;
        const float iconSize = hasDurability ? 34.0f : 38.0f;
        if (icon.id)
            DrawTexturePro(icon, {0, 0, float(icon.width), -float(icon.height)},
                           {bounds.x + (size - iconSize) / 2.0f, bounds.y + 6, iconSize, iconSize}, {}, 0.0f, WHITE);
        if (count > 1)
        {
            const char* countText = TextFormat("%d", count);
            DrawText(countText, int(bounds.x) + size - 5 - MeasureText(countText, 12), top + (hasDurability ? 30 : 36),
                     12, RAYWHITE);
        }
        if (item.blockDivisions > 1)
            DrawText(TextFormat("1/%d", item.blockDivisions), int(bounds.x) + 4, top + 36, 10, LIGHTGRAY);
        if (hasDurability)
        {
            const float remaining = std::clamp(float(item.durability) / definition->maxDurability, 0.0f, 1.0f);
            constexpr int barWidth = size - 12;
            const int fill = static_cast<int>(std::lround(barWidth * remaining));
            const Color color = remaining > 0.5f ? Color{119, 214, 144, 255} :
                                remaining > 0.2f ? Color{247, 188, 78, 255} : Color{235, 99, 87, 255};
            DrawRectangle(int(bounds.x) + 6, top + 43, barWidth, 3, {86, 65, 67, 255});
            DrawRectangle(int(bounds.x) + 6, top + 43, fill, 3, color);
        }
    }
}

void DrawItemHotbar(const ItemInventory& inventory, const ItemRegistry& registry,
                    const VoxelItemModels& models, int width, int height)
{
    constexpr int pitch = itemSlotSize + itemSlotGap;
    const int left = (width - ItemInventory::hotbarSlots * pitch + itemSlotGap) / 2;
    const int top = height - itemSlotSize - 12;
    for (int i = 0; i < ItemInventory::hotbarSlots; ++i)
    {
        const Rectangle bounds{float(left + i * pitch), float(top), itemSlotSize, itemSlotSize};
        const auto& item = inventory.slots[i];
        DrawInventorySlot(bounds, item, item.count, registry, models, inventory.selected == i, TextFormat("%d", i + 1));
    }
}

struct InventoryMenu
{
    bool open = false;
    int source = -1;
    bool split = false;
};

Rectangle InventoryPanel(int width, int height)
{
    constexpr float panelWidth = 477;
    constexpr float panelHeight = 318;
    return {(width - panelWidth) * 0.5f, (height - panelHeight) * 0.5f, panelWidth, panelHeight};
}

Rectangle InventorySlot(Rectangle panel, int slot)
{
    constexpr int pitch = itemSlotSize + itemSlotGap;
    if (slot < ItemInventory::hotbarSlots)
        return {panel.x + 21 + slot * pitch, panel.y + 241, itemSlotSize, itemSlotSize};
    const int backpack = slot - ItemInventory::hotbarSlots;
    return {panel.x + 21 + backpack % ItemInventory::backpackColumns * pitch,
            panel.y + 53 + backpack / ItemInventory::backpackColumns * pitch, itemSlotSize, itemSlotSize};
}

int InventoryHover(Rectangle panel)
{
    const Vector2 mouse = GetMousePosition();
    for (int slot = 0; slot < ItemInventory::slotCount; ++slot)
        if (CheckCollisionPointRec(mouse, InventorySlot(panel, slot)))
            return slot;
    return -1;
}

void UpdateInventoryMenu(InventoryMenu& menu, ItemInventory& inventory, const ItemRegistry& registry,
                         const ItemContext& context, int width, int height,
                         const std::function<bool(int, bool)>& dropSlot)
{
    if (!IsWindowFocused())
    {
        menu.source = -1;
        return;
    }
    const int hover = InventoryHover(InventoryPanel(width, height));
    if (IsKeyPressed(KEY_Q))
    {
        const int slot = menu.source >= 0 ? menu.source : hover;
        if (slot >= 0 && dropSlot(slot, menu.source >= 0 && menu.split))
            menu.source = -1;
        return;
    }
    if (menu.source >= 0)
    {
        if (!IsMouseButtonDown(menu.split ? MOUSE_BUTTON_RIGHT : MOUSE_BUTTON_LEFT))
        {
            inventory.Move(menu.source, hover, menu.split ? ItemTransfer::Split : ItemTransfer::Move,
                           registry, context);
            menu.source = -1;
        }
        return;
    }
    if (hover < 0)
        return;
    for (int slot = 0; slot < ItemInventory::hotbarSlots; ++slot)
        if (IsKeyPressed(slotKeys[slot]))
        {
            inventory.Move(hover, slot, ItemTransfer::Swap, registry, context);
            return;
        }
    const auto& item = inventory.slots[hover];
    const bool split = IsMouseButtonPressed(MOUSE_BUTTON_RIGHT);
    if ((split && item.count > 1 && !item.state.has_value()) ||
        (!split && item.count > 0 && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)))
    {
        menu.source = hover;
        menu.split = split;
    }
}

void DrawInventoryMenu(const InventoryMenu& menu, const ItemInventory& inventory, const ItemRegistry& registry,
                       const VoxelItemModels& models, int width, int height)
{
    const Rectangle panel = InventoryPanel(width, height);
    const int hover = InventoryHover(panel);
    DrawRectangle(0, 0, width, height, Fade(BLACK, 0.58f));
    DrawRectangleRounded(panel, 0.07f, 8, {27, 39, 42, 255});
    DrawText("Inventory", int(panel.x) + 21, int(panel.y) + 17, 23, RAYWHITE);
    DrawText("E / Esc to close", int(panel.x) + 354, int(panel.y) + 24, 13, LIGHTGRAY);
    DrawText("Hotbar", int(panel.x) + 21, int(panel.y) + 224, 13, LIGHTGRAY);
    DrawText("Drag to move   |   Right drag splits   |   1-6 swaps   |   Q drops", int(panel.x) + 21, int(panel.y) + 300, 13, LIGHTGRAY);
    for (int slot = 0; slot < ItemInventory::slotCount; ++slot)
    {
        const auto bounds = InventorySlot(panel, slot);
        const auto& item = inventory.slots[slot];
        const int count = slot == menu.source ? (menu.split ? item.count / 2 : 0) : item.count;
        const char* label = slot < ItemInventory::hotbarSlots ? TextFormat("%d", slot + 1) : nullptr;
        DrawInventorySlot(bounds, item, count, registry, models, slot == hover || slot == inventory.selected, label);
    }
    if (menu.source >= 0)
    {
        const auto& item = inventory.slots[menu.source];
        const auto mouse = GetMousePosition();
        DrawInventorySlot({mouse.x + 12, mouse.y + 12, itemSlotSize, itemSlotSize}, item,
                          menu.split ? item.count / 2 + item.count % 2 : item.count, registry, models, false, nullptr);
    }
    else if (hover >= 0)
    {
        const auto& item = inventory.slots[hover];
        if (item.count > 0)
        {
            const auto& name = registry.Find(item.id)->name;
            DrawText(name.c_str(), int(panel.x + panel.width) - 20 - MeasureText(name.c_str(), 15),
                     int(panel.y) + 224, 15, RAYWHITE);
        }
    }
}

PlayerBounds ItemDropBounds(Vector3 center, Vector3 half)
{
    return {{center.x - half.x, center.y - half.y, center.z - half.z},
            {center.x + half.x, center.y + half.y, center.z + half.z}};
}

void LiftItemDrop(const World& world, ItemDrop& drop, Vector3 half)
{
    while (SolidInRange(world, OccupiedVoxels(world, ItemDropBounds(drop.position, half))))
        drop.position.y += world.voxelSize;
    drop.fallSpeed = 0.0f;
}

void PushItemDrops(const World& world, const BuildRegion& region, std::list<ItemDrop>& drops,
                   const VoxelItemModels& models)
{
    const auto [x, y, z] = region.origin;
    const float span = region.span * world.voxelSize;
    for (auto& drop : drops)
    {
        const Vector3 half = models.DropHalfExtents(drop.item.id);
        if (!RegionOverlapsVoxels(region, OccupiedVoxels(world, ItemDropBounds(drop.position, half))))
            continue;
        const float left = x * world.voxelSize - half.x;
        const float near = z * world.voxelSize - half.z;
        const Vector3 sides[] = {{left, drop.position.y, drop.position.z},
                                 {left + span + 2 * half.x, drop.position.y, drop.position.z},
                                 {drop.position.x, drop.position.y, near},
                                 {drop.position.x, drop.position.y, near + span + 2 * half.z}};
        const Vector3* best = nullptr;
        float distance = std::numeric_limits<float>::infinity();
        for (const auto& side : sides)
        {
            const float candidate = Vector3DistanceSqr(drop.position, side);
            if (candidate < distance && !SolidInRange(world, OccupiedVoxels(world, ItemDropBounds(side, half))))
            {
                best = &side;
                distance = candidate;
            }
        }
        if (best)
            drop.position = *best;
        else
        {
            drop.position.y = y * world.voxelSize + span + half.y;
            LiftItemDrop(world, drop, half);
        }
        drop.fallSpeed = 0.0f;
    }
}

void AdvanceItemDrops(const World& world, std::list<ItemDrop>& drops, const VoxelItemModels& models,
                      Vector3 eye, float dt)
{
    for (auto& drop : drops)
    {
        // Distant drops stay in the journal without forcing voxel queries outside the active area.
        if (Vector3DistanceSqr(eye, drop.position) > 64.0f * 64.0f)
            continue;
        const auto half = models.DropHalfExtents(drop.item.id);
        if (SolidInRange(world, OccupiedVoxels(world, ItemDropBounds(drop.position, half))))
            LiftItemDrop(world, drop, half);
        drop.fallSpeed = std::min(drop.fallSpeed + 18.0f * dt, 24.0f);
        const float distance = drop.fallSpeed * dt;
        const float travel = SweepBoundsAxis(world, ItemDropBounds(drop.position, half), 1, -distance);
        drop.position.y += travel;
        if (travel > -distance)
            drop.fallSpeed = 0.0f;
    }
    drops.remove_if([](const ItemDrop& drop) {
        return drop.position.y < -16.0f;
    });
}

void CollectItemDrops(const World& world, std::list<ItemDrop>& drops, ItemInventory& inventory,
                      const ItemRegistry& registry, const ItemContext& context)
{
    constexpr float pickupRange = 1.35f;
    const Vector3 center = Vector3Subtract(context.aim.position, {0.0f, 0.77f, 0.0f});
    for (auto& drop : drops)
    {
        const Vector3 offset = Vector3Subtract(drop.position, center);
        const float distance = Vector3Length(offset);
        if (distance > pickupRange)
        {
            drop.waitForPickupExit = false;
            continue;
        }
        if (drop.waitForPickupExit ||
            (distance > 0.001f && RaycastBlocks(world, {center, Vector3Scale(offset, 1.0f / distance)}, distance)))
            continue;
        const bool hadItem = inventory.Equipped() != nullptr;
        inventory.PickUp(drop.item, *registry.Find(drop.item.id));
        if (auto* equipped = inventory.Equipped(); equipped && !hadItem)
        {
            const auto& def = *registry.Find(equipped->id);
            def.behavior->OnEquip(*equipped, def, context);
        }
    }
    drops.remove_if([](const ItemDrop& drop) { return drop.item.count == 0; });
}

std::optional<ItemEntityHit> AimAtItemDrop(const World& world, const ItemContext& context,
                                         const std::list<ItemDrop>& drops)
{
    float reach = editReach;
    if (context.hit)
    {
        const auto [x, y, z] = context.hit->block;
        const Vector3 minimum{x * world.voxelSize, y * world.voxelSize, z * world.voxelSize};
        const auto voxel = GetRayCollisionBox(context.aim, {minimum, Vector3AddValue(minimum, world.voxelSize)});
        if (voxel.hit)
            reach = voxel.distance;
    }
    std::optional<ItemEntityHit> result;
    for (const auto& drop : drops)
    {
        const auto hit = GetRayCollisionSphere(context.aim, drop.position, 0.31f);
        if (hit.hit && hit.distance < reach)
        {
            reach = hit.distance;
            result = ItemEntityHit{drop.id, hit.point};
        }
    }
    return result;
}

Camera3D ThirdPersonCamera(const World& world, Camera3D eye, Vector3 forward, float lookDistance)
{
    const Vector3 offset = Vector3Add(Vector3Scale(forward, -3.4f), {0, 0.9f, 0});
    const float length = Vector3Length(offset);
    const Vector3 direction = Vector3Scale(offset, 1.0f / length);
    float distance = length;
    if (const auto hit = RaycastBlocks(world, {eye.position, direction}, length))
    {
        const auto [x, y, z] = hit->block;
        const Vector3 minimum{x * world.voxelSize, y * world.voxelSize, z * world.voxelSize};
        const auto collision = GetRayCollisionBox({eye.position, direction},
                                                  {minimum, Vector3AddValue(minimum, world.voxelSize)});
        distance = collision.hit ? std::clamp(collision.distance - 0.18f, 0.0f, length) : 0.0f;
    }
    const Vector3 target = Vector3Add(eye.position, Vector3Scale(forward, lookDistance));
    eye.position = Vector3Add(eye.position, Vector3Scale(direction, distance));
    eye.target = target;
    return eye;
}

enum class SessionResult { Exit, Reload, Failed };

const char* RepairHeldItem(ItemInstance* item, const ItemRegistry& registry)
{
    const auto* def = item ? registry.Find(item->id) : nullptr;
    if (!def || def->maxDurability == 0)
        return "Equip a tool to repair";
    if (item->durability == def->maxDurability)
        return "Tool is already repaired";
    item->durability = def->maxDurability;
    return "Tool repaired";
}

EditKey PracticeBlockKey(int x, int y, int z)
{
    return {FloorDivide(x, chunkSize), FloorDivide(z, chunkSize), y / chunkSize,
            CellIndex(LocalCoordinate(x, chunkSize), y % chunkSize, LocalCoordinate(z, chunkSize))};
}

void AddPracticeCover(EditJournal& edits)
{
    const auto wall = [&](int x0, int z0, int x1, int z1) {
        for (int z = z0; z <= z1; ++z)
            for (int x = x0; x <= x1; ++x)
                for (int y = terrain::waterLevel; y < terrain::waterLevel + 2; ++y)
                    edits.try_emplace(PracticeBlockKey(x, y, z), VoxelCell{BlockId::Stone});
    };
    wall(58, 59, 58, 62);
    wall(59, 64, 61, 64);
    wall(74, 62, 74, 65);
    wall(75, 70, 75, 72);
    wall(79, 65, 79, 68);
}

void PrepareTestWorld(WorldSave& state, const ItemRegistry& registry)
{
    state.flatTerrain = true;
    const auto set = [&](int x, int y, int z, BlockId block) {
        state.edits.insert_or_assign(PracticeBlockKey(x, y, z), VoxelCell{block});
    };
    for (int z = 44; z < 68; ++z)
        for (int x = 46; x < 72; ++x)
        {
            const bool pool = x >= 62 && x <= 69 && z >= 54 && z <= 63;
            if (pool)
            {
                set(x, 19, z, BlockId::Stone);
                for (int y = 20; y < terrain::waterLevel; ++y)
                    set(x, y, z, BlockId::Water);
            }
            else
                set(x, terrain::waterLevel - 1, z, BlockId::Stone);
        }

    // A ledge inside the pool lets the player walk back onto the main floor.
    for (int z = 55; z <= 57; ++z)
        for (int step = 0; step < 3; ++step)
            for (int y = 20; y <= 22 - step; ++y)
                set(62 + step, y, z, BlockId::Stone);
    const int floor = terrain::waterLevel;
    set(56, floor, 53, BlockId::Workstation);
    for (int z = 67; z < 70; ++z)
        for (int y = floor; y < floor + 2; ++y)
            set(75, y, z, BlockId::Stone);
    constexpr BlockId samples[] = {BlockId::Grass, BlockId::Dirt, BlockId::Stone, BlockId::Glass, BlockId::Light};
    for (int i = 0; i < static_cast<int>(std::size(samples)); ++i)
        for (int x = 49 + 2 * i; x < 51 + 2 * i; ++x)
            set(x, floor, 49, samples[i]);

    auto& items = state.items.emplace();
    auto& slots = items.inventory.slots;
    slots[0] = registry.Create("stone_pickaxe");
    slots[0].durability = 24;
    slots[1] = registry.Create("voxel_shaper");
    slots[1].durability = 38;
    slots[2] = registry.Create("dirt_bundle", 32);
    slots[3] = registry.Create("glass_block", 16);
    slots[4] = registry.Create("pistol");
    slots[4].charges = 4;
    slots[5] = registry.Create("bandage", 3);
    slots[6] = registry.Create("stone_block", 16);
    slots[6].blockDivisions = std::min(2, state.divisions);
    slots[7] = registry.Create("pistol_ammo", 48);
    slots[8] = registry.Create("light_block", 16);
    slots[9] = registry.Create("workstation", 2);
    items.drops.push_back({items.nextDropId++, registry.Create("grass_block", 6), {59.5f, 24.4f, 55.5f}});
    state.player = {{56.5f, floor + eyeHeight, 56.5f}, Vector3Normalize({0.0f, -0.27f, -1.0f}), false};
    state.needsStarterPickaxe = false;
    state.needsStarterWorkstation = false;
    state.needsStarterPistol = false;
}

constexpr int practiceDummyMaxHealth = 100;
constexpr float practiceDummyResetSeconds = 3.0f;
constexpr float damageNumberSeconds = 0.95f;

constexpr float zombieAttackRange = 1.2f;
constexpr float zombieShotStun = 0.36f;

enum class ZombieKind { Shambler, Runner };
enum class ZombieCue { Spotted, Footstep, Attack, Hurt, Idle, Count };
constexpr std::size_t zombieCueCount = static_cast<std::size_t>(ZombieCue::Count);
constexpr std::array zombieKinds{ZombieKind::Shambler, ZombieKind::Runner};

struct ZombieTraits
{
    int health, damage;
    float speed, aggroRange, windup, recovery, stepLength, voicePitch;
};

constexpr ZombieTraits TraitsFor(ZombieKind kind)
{
    if (kind == ZombieKind::Runner)
        return {50, 9, 3.9f, 15.0f, 0.24f, 0.64f, 0.81f, 1.19f};
    return {75, 12, 2.15f, 12.0f, 0.34f, 0.95f, 0.67f, 0.95f};
}

enum ZombieJoint
{
    leftHip, rightHip, leftShoulder, rightShoulder, head,
    leftElbow, rightElbow, leftHand, rightHand, leftKnee, rightKnee, leftFoot, rightFoot, zombieJointCount
};

using HumanoidPose = std::array<Vector3, zombieJointCount>;
constexpr std::array<std::array<ZombieJoint, 2>, 18> zombieBones{{
    {leftHip, rightHip}, {leftShoulder, rightShoulder}, {leftHip, leftShoulder}, {rightHip, rightShoulder},
    {leftHip, rightShoulder}, {rightHip, leftShoulder}, {head, leftShoulder}, {head, rightShoulder},
    {head, leftHip}, {head, rightHip},
    {leftShoulder, leftElbow}, {rightShoulder, rightElbow}, {leftElbow, leftHand}, {rightElbow, rightHand},
    {leftHip, leftKnee}, {rightHip, rightKnee}, {leftKnee, leftFoot}, {rightKnee, rightFoot}
}};
constexpr std::array<float, zombieJointCount> zombieJointRadius{
    0.15f, 0.15f, 0.15f, 0.15f, 0.24f, 0.11f, 0.11f, 0.105f, 0.105f, 0.15f, 0.15f, 0.115f, 0.115f
};
struct ZombieJointLimit
{
    ZombieJoint a, b;
    float minimum;
};
constexpr ZombieJointLimit zombieJointLimits[] = {
    {leftShoulder, leftHand, 0.35f}, {rightShoulder, rightHand, 0.35f},
    {leftHip, leftFoot, 0.48f}, {rightHip, rightFoot, 0.48f},
    {head, leftFoot, 0.93f}, {head, rightFoot, 0.93f}
};
constexpr float ragdollStep = 1.0f / 120.0f;

struct BodyFall
{
    Vector3 position;
    float speed;
    BlockId material;
};

struct HumanoidRagdoll
{
    HumanoidPose joints{}, previous{};
    std::array<float, zombieBones.size()> lengths{};
    float accumulator = 0.0f;
    float stillTime = 0.0f;
    std::uint64_t editRevision = 0;
    bool hasLanded = false;
    std::optional<BodyFall> landing;
};

struct Zombie
{
    ZombieKind kind = ZombieKind::Shambler;
    Vector3 feet{};
    float verticalVelocity = 0.0f;
    float yaw = 0.0f;
    float stride = 0.0f;
    float gait = 0.0f;
    float alert = 0.0f;
    float stun = 0.0f;
    float windup = 0.0f;
    float recovery = 0.0f;
    float stepTravel = 0.0f;
    float idleVoiceIn = 2.2f;
    int health = TraitsFor(ZombieKind::Shambler).health;
    bool tracking = false;
    bool bandageDropped = false;
    std::optional<std::size_t> targetHuman;
    std::bitset<zombieCueCount> cues;
    std::optional<ZombieCue> activeVoice;
    std::optional<HumanoidRagdoll> ragdoll;
};

constexpr std::size_t waveZombieCount = 3;
constexpr std::size_t maxZombies = zombieKinds.size() + waveZombieCount;
using ZombieGroup = std::array<Zombie, maxZombies>;

enum class HumanDisposition { Friendly, Hostile };
constexpr int humanMaxHealth = 75;
constexpr int humanShotDamage = 10;
constexpr float humanSightRange = 18.0f;
constexpr float humanFireDelay = 0.55f;
constexpr float humanShotInterval = 1.25f;

struct HumanNpc
{
    HumanDisposition disposition = HumanDisposition::Friendly;
    Vector3 feet{};
    Vector3 home{};
    Vector3 facing{0, 0, -1};
    int health = humanMaxHealth;
    int rounds = 0;
    int reserveRounds = 0;
    float verticalVelocity = 0.0f;
    float cooldown = 0.0f;
    float hurt = 0.0f;
    float stride = 0.0f;
    float gait = 0.0f;
    float run = 0.0f;
    float coverTime = 0.0f;
    float coverRetry = 0.0f;
    int patrolSide = 1;
    Vector3 threat{};
    std::optional<Vector3> coverGoal;
    std::optional<Vector3> returnFromCover;
    std::optional<float> reloadProgress;
    bool aiming = false;
    std::optional<std::size_t> targetZombie;
    double firedAt = -1.0;
    Vector3 shotStart{}, shotEnd{};
    std::optional<HumanoidRagdoll> ragdoll;
};

constexpr std::size_t humanCount = 2;
using HumanGroup = std::array<HumanNpc, humanCount>;
struct ShotSounds
{
    Sound open{}, echo{};
};
using HumanShotSounds = std::array<ShotSounds, humanCount>;
using BodyFallSounds = std::array<Sound, maxZombies + humanCount>;

void HitZombie(const World& world, Zombie& zombie, int damage, Vector3 direction);
void StepHumanoidRagdoll(const World& world, HumanoidRagdoll& ragdoll, float dt);
HumanoidPose AnimatedHumanPose(const HumanNpc& human, const HeldItemPose& pistolPose);

HumanGroup SpawnHumans(const World& world, int magazineSize)
{
    HumanGroup humans{};
    humans[0].feet = {60.5f, float(chunksY * chunkSize), 58.5f};
    humans[1].feet = {76.5f, float(chunksY * chunkSize), 66.5f};
    humans[1].disposition = HumanDisposition::Hostile;
    humans[1].facing = Vector3Normalize({-1, 0, -0.5f});
    for (auto& human : humans)
    {
        human.rounds = magazineSize;
        human.reserveRounds = 2 * magazineSize;
        human.feet.y += SweepPlayerAxis(world, human.feet, 1, -human.feet.y);
        human.home = human.feet;
    }
    return humans;
}

HeldItemPose HumanPistolPose(const HumanNpc& human)
{
    const auto forward = Vector3Normalize({human.facing.x, 0, human.facing.z});
    const Vector3 right{forward.z, 0, -forward.x};
    const float kick = human.firedAt < 0.0 ? 0.0f :
        std::max(0.0f, 1.0f - static_cast<float>(GetTime() - human.firedAt) / 0.12f);
    const float swing = human.aiming ? 0.0f : std::cos(human.stride) * human.gait;
    const Vector3 offset = Vector3Add(Vector3Scale(right, 0.19f + 0.055f * human.run),
        Vector3Add({0, human.aiming ? 1.26f : 1.04f + swing * Lerp(0.03f, 0.12f, human.run), 0},
                   Vector3Scale(forward, (human.aiming ? 0.47f : 0.28f) - kick * 0.09f + swing * 0.065f)));
    const float reloadLift = human.reloadProgress
        ? AnimationEase(std::min(*human.reloadProgress / 0.17f, (1.0f - *human.reloadProgress) / 0.12f)) : 0.0f;
    const float pitch = human.aiming ? std::asin(std::clamp(human.facing.y, -1.0f, 1.0f)) + kick * 0.13f : -0.43f;
    return {Vector3Add(Vector3Add(human.feet, offset), {0, reloadLift * 0.12f, 0}),
            std::atan2(forward.x, forward.z) - PI * 0.5f, 0.37f, pitch + reloadLift * 0.34f};
}

bool HumanSightClear(const World& world, Vector3 start, Vector3 end)
{
    const Vector3 offset = Vector3Subtract(end, start);
    const float distance = Vector3Length(offset);
    return distance <= contactTolerance || !RaycastBlocks(world, {start, Vector3Scale(offset, 1.0f / distance)}, distance);
}

float HumanGroundDistance(Vector3 a, Vector3 b)
{
    return std::hypot(a.x - b.x, a.z - b.z);
}

std::optional<Vector3> HumanNavPoint(const World& world, Vector3 point)
{
    point.y += 0.8f;
    if (PlayerOverlapsTerrain(world, point))
        return std::nullopt;
    constexpr float probe = -1.65f;
    const float floor = SweepPlayerAxis(world, point, 1, probe);
    if (floor == probe)
        return std::nullopt;
    point.y += floor;
    return point;
}

bool HumanHasCover(const World& world, Vector3 feet, Vector3 threat)
{
    return !HumanSightClear(world, threat, Vector3Add(feet, {0, 1.55f, 0})) &&
           !HumanSightClear(world, threat, Vector3Add(feet, {0, 1.0f, 0}));
}

std::optional<Vector3> FindHumanCover(const World& world, const HumanNpc& human)
{
    const auto offset = Vector3Subtract(human.feet, human.threat);
    const auto away = HumanGroundDistance(human.feet, human.threat) > contactTolerance
        ? Vector3Normalize({offset.x, 0, offset.z}) : Vector3{0, 0, 1};
    constexpr float angles[] = {0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180};
    std::optional<Vector3> retreat;
    for (float radius : {1.8f, 3.5f, 5.5f, 7.0f})
    {
        bool foundRetreatAtRadius = false;
        for (float angle : angles)
        {
            const auto direction = Vector3RotateByAxisAngle(away, {0, 1, 0}, angle * DEG2RAD);
            const auto candidate = HumanNavPoint(world, Vector3Add(human.feet, Vector3Scale(direction, radius)));
            if (!candidate)
                continue;
            const bool covered = HumanHasCover(world, *candidate, human.threat);
            if (!covered && (foundRetreatAtRadius || std::abs(angle) > 60.0f ||
                             HumanGroundDistance(*candidate, human.home) > 12.0f))
                continue;
            bool clear = true;
            for (float step = 0.32f; step < radius; step += 0.32f)
                if (!HumanNavPoint(world, Vector3Lerp(human.feet, *candidate, step / radius)))
                {
                    clear = false;
                    break;
                }
            if (!clear)
                continue;
            if (covered)
                return candidate;
            retreat = candidate;
            foundRetreatAtRadius = true;
        }
    }
    return retreat;
}

void MoveHumanNpc(const World& world, HumanNpc& human, const std::optional<Vector3>& goal, bool running, float dt)
{
    const auto before = human.feet;
    const float speed = running ? 4.05f : 1.8f;
    if (goal)
    {
        const auto delta = Vector3Subtract(*goal, before);
        const float distance = HumanGroundDistance(*goal, before);
        if (distance > 0.12f)
        {
            const auto direction = Vector3Scale({delta.x, 0, delta.z}, 1.0f / distance);
            human.facing = direction;
            const auto motion = Vector3Scale(direction, std::min(speed * dt, distance));
            const auto sweep = [&](Vector3 feet) {
                feet.x += SweepPlayerAxis(world, feet, 0, motion.x);
                feet.z += SweepPlayerAxis(world, feet, 2, motion.z);
                return feet;
            };
            human.feet = sweep(before);
            const float moved = HumanGroundDistance(human.feet, before);
            if (moved + 0.005f < Vector3Length(motion) && human.verticalVelocity == 0.0f)
            {
                const float rise = SweepPlayerAxis(world, before, 1, 1.0f);
                const auto raised = Vector3Add(before, {0, rise, 0});
                const auto step = sweep(raised);
                if (rise > 0.02f && HumanGroundDistance(step, raised) > moved + 0.005f)
                {
                    human.feet = step;
                    human.feet.y += SweepPlayerAxis(world, step, 1, -rise);
                }
            }
        }
    }
    const float distance = HumanGroundDistance(human.feet, before);
    human.stride = std::fmod(human.stride + distance * (running ? 4.2f : 5.5f), PI * 2.0f);
    const float blend = 1.0f - std::exp(-dt * 10.0f);
    human.gait = Lerp(human.gait, std::min(1.0f, distance / (speed * dt)), blend);
    human.run = Lerp(human.run, running && distance > 0.0f ? 1.0f : 0.0f, blend);
}

bool HumanInShotPath(Vector3 start, Vector3 end, Vector3 feet)
{
    const auto offset = Vector3Subtract(end, start);
    const float distance = Vector3Length(offset);
    if (distance <= contactTolerance)
        return false;
    const auto bounds = BoundsAt(feet);
    const auto [x0, y0, z0] = bounds.min;
    const auto [x1, y1, z1] = bounds.max;
    const auto hit = GetRayCollisionBox({start, Vector3Scale(offset, 1.0f / distance)}, {{x0, y0, z0}, {x1, y1, z1}});
    return hit.hit && hit.distance < distance;
}

bool UpdateHumanNpc(const World& world, HumanGroup& humans, std::size_t index, ZombieGroup& zombies,
                    Player& player, Vector3 playerEye, float dt,
                    const VoxelItemModels& models, const ItemDef& pistol)
{
    auto& human = humans[index];
    if (dt <= 0.0f)
        return false;
    if (human.health == 0)
    {
        if (human.ragdoll)
            StepHumanoidRagdoll(world, *human.ragdoll, dt);
        return false;
    }
    const float drop = (human.verticalVelocity - 10.0f * dt) * dt;
    human.verticalVelocity -= 20.0f * dt;
    const float fall = SweepPlayerAxis(world, human.feet, 1, drop);
    human.feet.y += fall;
    if (fall != drop)
        human.verticalVelocity = 0.0f;
    human.hurt = std::max(0.0f, human.hurt - dt);
    human.cooldown = std::max(0.0f, human.cooldown - dt);
    human.coverTime = std::max(0.0f, human.coverTime - dt);
    const bool empty = human.rounds == 0;
    const bool friendly = human.disposition == HumanDisposition::Friendly;
    if (empty || human.coverTime > 0.0f)
    {
        human.aiming = false;
        if (empty && human.targetZombie && zombies[*human.targetZombie].health > 0)
            human.threat = Vector3Add(zombies[*human.targetZombie].feet, {0, 1.18f, 0});
        else if (empty && !friendly && player.health > 0 && HumanGroundDistance(human.feet, playerEye) < humanSightRange)
            human.threat = playerEye;

        human.coverRetry = std::max(0.0f, human.coverRetry - dt);
        const bool sheltered = (human.coverRetry == 0.0f || human.reloadProgress) &&
                               HumanHasCover(world, human.feet, human.threat);
        if (empty && human.reserveRounds > 0 && sheltered)
        {
            human.coverGoal.reset();
            MoveHumanNpc(world, human, std::nullopt, false, dt);
            const float progress = human.reloadProgress.value_or(0.0f) + dt / pistol.stats.reloadSeconds;
            if (progress < 1.0f)
                human.reloadProgress = progress;
            else
            {
                human.rounds = std::min(human.reserveRounds, pistol.stats.magazineSize);
                human.reserveRounds -= human.rounds;
                human.reloadProgress.reset();
                human.coverTime = 0.0f;
            }
            return false;
        }
        human.reloadProgress.reset();
        if (human.coverRetry == 0.0f)
        {
            if (sheltered)
                human.coverGoal.reset();
            else if (!human.coverGoal || HumanGroundDistance(human.feet, *human.coverGoal) < 0.22f ||
                     !HumanHasCover(world, *human.coverGoal, human.threat))
                human.coverGoal = FindHumanCover(world, human);
            human.coverRetry = 0.55f;
        }
        const auto before = human.feet;
        MoveHumanNpc(world, human, human.coverGoal, true, dt);
        if (human.coverGoal && HumanGroundDistance(before, human.feet) < 0.001f &&
            HumanGroundDistance(human.feet, *human.coverGoal) > 0.22f)
            human.coverGoal.reset();
        return false;
    }
    human.coverGoal.reset();
    if (human.returnFromCover)
    {
        const auto before = human.feet;
        MoveHumanNpc(world, human, human.returnFromCover, false, dt);
        if (HumanGroundDistance(human.feet, *human.returnFromCover) < 0.18f ||
            HumanGroundDistance(before, human.feet) < dt * 0.25f)
            human.returnFromCover.reset();
        return false;
    }
    const auto eye = Vector3Add(human.feet, {0, 1.59f, 0});
    const auto playerTarget = Vector3Subtract(playerEye, {0, 0.35f, 0});
    float bestDistance = humanSightRange * humanSightRange;
    std::optional<Vector3> target;
    std::optional<std::size_t> targetZombie;
    if (!friendly && player.health > 0 && Vector3DistanceSqr(playerTarget, eye) <= bestDistance &&
        HumanSightClear(world, eye, playerTarget))
    {
        target = playerTarget;
        bestDistance = Vector3DistanceSqr(playerTarget, eye);
    }
    for (std::size_t i = 0; i < zombies.size(); ++i)
    {
        if (zombies[i].health == 0)
            continue;
        const auto chest = Vector3Add(zombies[i].feet, {0, 1.18f, 0});
        const float distance = Vector3DistanceSqr(chest, eye);
        if (distance <= bestDistance && HumanSightClear(world, eye, chest))
        {
            target = chest;
            targetZombie = i;
            bestDistance = distance;
        }
    }
    if (!target)
    {
        human.aiming = false;
        human.targetZombie.reset();
        const float distance = HumanGroundDistance(human.feet, playerEye);
        if (friendly && distance > 4.0f && distance < 18.0f && HumanSightClear(world, eye, playerTarget))
            MoveHumanNpc(world, human, playerEye, distance > 9.0f, dt);
        else if (!friendly)
        {
            const auto post = Vector3Add(human.home, {0, 0, human.patrolSide * 2.35f});
            const auto before = human.feet;
            MoveHumanNpc(world, human, post, false, dt);
            if (HumanGroundDistance(human.feet, post) < 0.18f ||
                (HumanGroundDistance(before, human.feet) < 0.001f && dt > 0.002f))
                human.patrolSide *= -1;
        }
        else
        {
            MoveHumanNpc(world, human, std::nullopt, false, dt);
            const auto offset = Vector3Subtract(playerTarget, eye);
            if (distance < 6.0f && std::abs(offset.x) + std::abs(offset.z) > contactTolerance)
                human.facing = Vector3Normalize({offset.x, 0, offset.z});
        }
        return false;
    }
    MoveHumanNpc(world, human, std::nullopt, false, dt);
    const auto offset = Vector3Subtract(*target, Vector3Add(human.feet, {0, 1.26f, 0}));
    if (std::abs(offset.x) + std::abs(offset.z) > contactTolerance)
        human.facing = Vector3Normalize(offset);
    if (!human.aiming || human.targetZombie != targetZombie)
    {
        human.aiming = true;
        human.targetZombie = targetZombie;
        human.cooldown = std::max(human.cooldown, humanFireDelay);
    }
    if (human.cooldown > 0.0f)
        return false;

    const auto muzzle = models.Attachment(pistol.id, HumanPistolPose(human), *pistol.muzzle);
    if (!HumanSightClear(world, eye, muzzle) || !HumanSightClear(world, muzzle, *target))
        return false;
    if (targetZombie && HumanInShotPath(muzzle, *target, Vector3Subtract(playerEye, eyeOffset)))
        return false;
    for (std::size_t i = 0; i < humans.size(); ++i)
        if (i != index && humans[i].health > 0 && HumanInShotPath(muzzle, *target, humans[i].feet))
            return false;

    human.shotStart = muzzle;
    human.shotEnd = *target;
    human.firedAt = GetTime();
    human.cooldown = humanShotInterval;
    if (--human.rounds == 0)
    {
        human.threat = targetZombie ? *target : playerEye;
        human.coverRetry = 0.0f;
        if (human.reserveRounds > 0)
            human.returnFromCover = human.feet;
    }
    if (targetZombie)
    {
        auto& zombie = zombies[*targetZombie];
        HitZombie(world, zombie, humanShotDamage, Vector3Normalize(Vector3Subtract(*target, muzzle)));
        if (zombie.health > 0)
        {
            zombie.targetHuman = index;
            zombie.tracking = true;
        }
    }
    else
    {
        player.health = std::max(0, player.health - humanShotDamage);
        player.hurtFlash = 0.28f;
    }
    return true;
}

void QueueZombieCue(Zombie& zombie, ZombieCue cue)
{
    zombie.cues.set(static_cast<std::size_t>(cue));
}

HumanoidPose AnimatedZombiePose(const Zombie& zombie)
{
    const float yaw = zombie.yaw * DEG2RAD;
    const Vector3 forward{std::sin(yaw), 0.0f, std::cos(yaw)};
    const Vector3 right{forward.z, 0.0f, -forward.x};
    const auto at = [&](float x, float y, float z) {
        return Vector3Add(Vector3Add(zombie.feet, {0, y, 0}),
                          Vector3Add(Vector3Scale(right, x), Vector3Scale(forward, z)));
    };
    const auto limb = [&](Vector3 joint, float angle, float length) {
        const float radians = angle * DEG2RAD;
        const auto offset = Vector3Add({0, -std::cos(radians) * length, 0},
                                       Vector3Scale(forward, std::sin(radians) * length));
        return Vector3Add(joint, offset);
    };
    const float step = std::sin(zombie.stride) * zombie.gait;
    const float running = zombie.kind == ZombieKind::Runner ? zombie.gait * zombie.alert : 0.0f;
    const float hipHeight = 0.77f - (1.0f - std::abs(std::cos(zombie.stride))) *
        Lerp(0.045f, 0.080f, running) * zombie.gait;
    const float swing = zombie.windup > 0 ? 1.0f - zombie.windup / TraitsFor(zombie.kind).windup : 0.0f;
    const float lean = zombie.alert * 0.12f + running * 0.18f + swing * 0.13f - zombie.stun * 0.24f;
    const float arms = Lerp(16.0f, 77.0f, zombie.alert) - running * 47.0f + swing * 20.0f - zombie.stun * 45.0f;
    const float armPump = step * (8.0f + running * 27.0f);
    const float kneeSwing = step * (33.0f + running * 12.0f);

    HumanoidPose pose{};
    pose[leftHip] = at(-0.13f, hipHeight, 0);
    pose[rightHip] = at(0.13f, hipHeight, 0);
    pose[leftShoulder] = at(-0.29f, hipHeight + 0.50f + step * 0.025f, lean + step * 0.045f);
    pose[rightShoulder] = at(0.29f, hipHeight + 0.50f - step * 0.025f, lean - step * 0.045f);
    pose[head] = at(step * 0.047f, hipHeight + 0.78f, lean * 1.25f);
    pose[leftElbow] = limb(pose[leftShoulder], arms + armPump - 5.0f, 0.24f);
    pose[rightElbow] = limb(pose[rightShoulder], arms - armPump * 0.8f + 4.0f, 0.24f);
    pose[leftHand] = limb(pose[leftElbow], arms + armPump + 8.0f + running * 28.0f, 0.29f);
    pose[rightHand] = limb(pose[rightElbow], arms - armPump * 0.8f + 13.0f + running * 28.0f, 0.29f);
    pose[leftKnee] = limb(pose[leftHip], kneeSwing, 0.34f);
    pose[rightKnee] = limb(pose[rightHip], -kneeSwing * 0.85f, 0.34f);
    pose[leftFoot] = limb(pose[leftKnee], step * 26.0f - std::max(0.0f, step) * 29.0f, 0.32f);
    pose[rightFoot] = limb(pose[rightKnee], -step * 23.0f - std::max(0.0f, -step) * 24.0f, 0.32f);
    return pose;
}

Vector3 SweepRagdollJoint(const World& world, Vector3 position, float radius, Vector3 motion)
{
    const Vector3 half{radius, radius, radius};
    position.x += SweepBoundsAxis(world, ItemDropBounds(position, half), 0, motion.x);
    position.z += SweepBoundsAxis(world, ItemDropBounds(position, half), 2, motion.z);
    position.y += SweepBoundsAxis(world, ItemDropBounds(position, half), 1, motion.y);
    return position;
}

void StartHumanoidRagdoll(const World& world, HumanoidRagdoll& ragdoll, HumanoidPose pose,
                          Vector3 feet, float verticalVelocity, Vector3 hitDirection)
{
    ragdoll.joints = pose;
    const auto horizontal = Vector3Normalize({hitDirection.x, 0, hitDirection.z});
    const auto across = Vector3Subtract(pose[rightShoulder], pose[leftShoulder]);
    const auto shove = Vector3LengthSqr(horizontal) > 0 ? horizontal :
        Vector3Normalize(Vector3CrossProduct({0, 1, 0}, across));
    for (std::size_t i = 0; i < ragdoll.joints.size(); ++i)
    {
        auto& joint = ragdoll.joints[i];
        const float radius = zombieJointRadius[i];
        const Vector3 half{radius, radius, radius};
        if (SolidInRange(world, OccupiedVoxels(world, ItemDropBounds(joint, half))))
        {
            const Vector3 inside{feet.x, std::clamp(joint.y, feet.y + radius, feet.y + playerHeight - radius), feet.z};
            joint = SweepRagdollJoint(world, inside, radius, Vector3Subtract(joint, inside));
        }
        const float height = joint.y - feet.y;
        const auto velocity = Vector3Add(Vector3Scale(shove, 0.18f + height * 2.9f),
                                         {0, verticalVelocity + height * 0.21f, 0});
        ragdoll.previous[i] = Vector3Subtract(joint, Vector3Scale(velocity, ragdollStep));
    }
    for (std::size_t i = 0; i < zombieBones.size(); ++i)
    {
        const auto [a, b] = zombieBones[i];
        ragdoll.lengths[i] = Vector3Distance(ragdoll.joints[a], ragdoll.joints[b]);
    }
}

void StepHumanoidRagdoll(const World& world, HumanoidRagdoll& ragdoll, float dt)
{
    if (ragdoll.editRevision != world.editRevision)
    {
        ragdoll.editRevision = world.editRevision;
        ragdoll.stillTime = 0.0f;
    }
    constexpr float sleepAfter = 0.7f;
    if (ragdoll.stillTime >= sleepAfter)
        return;

    ragdoll.accumulator += dt;
    while (ragdoll.accumulator >= ragdollStep)
    {
        ragdoll.accumulator -= ragdollStep;
        const auto before = ragdoll.joints;
        bool grounded = false;
        for (std::size_t i = 0; i < before.size(); ++i)
        {
            const auto motion = Vector3Add(Vector3Scale(Vector3Subtract(before[i], ragdoll.previous[i]), 0.985f),
                                           {0, -20.0f * ragdollStep * ragdollStep, 0});
            ragdoll.joints[i] = SweepRagdollJoint(world, before[i], zombieJointRadius[i], motion);
            ragdoll.previous[i] = before[i];
            if (motion.y < 0.0f && ragdoll.joints[i].y > before[i].y + motion.y + 0.00001f)
            {
                grounded = true;
                const bool torso = i == leftHip || i == rightHip || i == leftShoulder || i == rightShoulder;
                const float speed = -motion.y / ragdollStep;
                if (!ragdoll.hasLanded && torso && speed >= 0.60f)
                {
                    ragdoll.hasLanded = true;
                    const float radius = zombieJointRadius[i];
                    const auto contact = Vector3Subtract(ragdoll.joints[i], {0, radius, 0});
                    const auto bounds = ItemDropBounds(ragdoll.joints[i], {radius, radius, radius});
                    ragdoll.landing = BodyFall{contact, speed, GroundContactMaterial(world, contact, bounds)};
                }
                ragdoll.previous[i].x = Lerp(before[i].x, ragdoll.joints[i].x, 0.68f);
                ragdoll.previous[i].z = Lerp(before[i].z, ragdoll.joints[i].z, 0.68f);
            }
        }
        // Length constraints keep the limbs attached while each joint can hit the terrain.
        const auto constrain = [&](ZombieJoint a, ZombieJoint b, float length, bool minimumOnly) {
            const auto delta = Vector3Subtract(ragdoll.joints[b], ragdoll.joints[a]);
            const float distance = Vector3Length(delta);
            if (distance < 0.00001f || (minimumOnly && distance >= length))
                return;
            const auto correction = Vector3Scale(delta, 0.5f * (distance - length) / distance);
            ragdoll.joints[a] = SweepRagdollJoint(world, ragdoll.joints[a], zombieJointRadius[a], correction);
            ragdoll.joints[b] = SweepRagdollJoint(world, ragdoll.joints[b], zombieJointRadius[b], Vector3Negate(correction));
        };
        for (int pass = 0; pass < 4; ++pass)
        {
            for (std::size_t i = 0; i < zombieBones.size(); ++i)
            {
                const auto [a, b] = zombieBones[i];
                constrain(a, b, ragdoll.lengths[i], false);
            }
            for (const auto& [a, b, minimum] : zombieJointLimits)
                constrain(a, b, minimum, true);
        }
        float movement = 0.0f;
        for (std::size_t i = 0; i < before.size(); ++i)
            movement = std::max(movement, Vector3DistanceSqr(before[i], ragdoll.joints[i]));
        ragdoll.stillTime = grounded && movement < 0.000003f ? ragdoll.stillTime + ragdollStep : 0.0f;
        if (ragdoll.stillTime >= sleepAfter)
        {
            ragdoll.previous = ragdoll.joints;
            ragdoll.accumulator = 0.0f;
            break;
        }
    }
}

Zombie MakeZombie(ZombieKind kind, Vector3 feet)
{
    Zombie zombie;
    zombie.kind = kind;
    zombie.health = TraitsFor(kind).health;
    zombie.idleVoiceIn = kind == ZombieKind::Runner ? 4.8f : 2.2f;
    zombie.feet = feet;
    zombie.yaw = kind == ZombieKind::Runner ? -75.0f : 75.0f;
    return zombie;
}

Zombie SpawnZombie(const World& world, ZombieKind kind)
{
    auto feet = kind == ZombieKind::Runner ? Vector3{72.5f, float(chunksY * chunkSize), 48.5f} :
        Vector3{world.flatTerrain ? 42.5f : 43.5f, float(chunksY * chunkSize), 52.5f};
    feet.y += SweepPlayerAxis(world, feet, 1, -feet.y);
    return MakeZombie(kind, feet);
}

constexpr Vector3 zombieSpawnerCenter{56.5f, terrain::waterLevel, 31.5f};
constexpr float zombieWaveDelay = 3.0f;

struct ZombieSpawner
{
    int wave = 0;
    float nextWaveIn = 0.0f;
};

int LivingWaveZombies(const ZombieGroup& zombies)
{
    return static_cast<int>(std::count_if(zombies.begin() + zombieKinds.size(), zombies.end(),
                                        [](const Zombie& zombie) { return zombie.health > 0; }));
}

void UpdateZombieSpawner(const World& world, ZombieGroup& zombies, ZombieSpawner& spawner,
                         const HumanGroup& humans, Vector3 playerFeet, float dt)
{
    constexpr float activationRange = 14.0f;
    if (spawner.wave == 0 && Vector3DistanceSqr(playerFeet, zombieSpawnerCenter) > activationRange * activationRange)
        return;
    if (LivingWaveZombies(zombies) > 0)
    {
        spawner.nextWaveIn = zombieWaveDelay;
        return;
    }
    spawner.nextWaveIn = std::max(0.0f, spawner.nextWaveIn - dt);
    if (spawner.nextWaveIn > 0.0f)
        return;

    constexpr Vector3 offsets[] = {
        {-3, 0, -2}, {0, 0, -4}, {3, 0, -2}, {-4, 0, 1}, {4, 0, 1}, {-3, 0, 4}, {0, 0, 4}, {3, 0, 4}
    };
    std::array<Vector3, waveZombieCount> spawnPoints{};
    std::size_t found = 0;
    const auto occupied = [](const auto& actors, Vector3 feet) {
        return std::any_of(actors.begin(), actors.end(), [feet](const auto& actor) {
            return actor.health > 0 && Vector3DistanceSqr(actor.feet, feet) < 1.0f;
        });
    };
    for (const auto offset : offsets)
    {
        const auto feet = HumanNavPoint(world, Vector3Add(zombieSpawnerCenter, offset));
        if (!feet || Vector3DistanceSqr(playerFeet, *feet) < 4.0f || occupied(humans, *feet) || occupied(zombies, *feet))
            continue;
        spawnPoints[found++] = *feet;
        if (found == spawnPoints.size())
            break;
    }
    if (found < spawnPoints.size())
    {
        spawner.nextWaveIn = 0.5f;
        return;
    }
    constexpr std::array kinds{ZombieKind::Shambler, ZombieKind::Runner, ZombieKind::Shambler};
    for (std::size_t i = 0; i < spawnPoints.size(); ++i)
        zombies[zombieKinds.size() + i] = MakeZombie(kinds[i], spawnPoints[i]);
    ++spawner.wave;
    spawner.nextWaveIn = zombieWaveDelay;
}

bool ZombieCanHit(const World& world, const Zombie& zombie, Vector3 playerFeet)
{
    const Vector3 offset = Vector3Subtract(playerFeet, zombie.feet);
    if (std::abs(offset.y) > 0.86f || offset.x * offset.x + offset.z * offset.z > zombieAttackRange * zombieAttackRange)
        return false;
    const Vector3 chest = Vector3Add(zombie.feet, {0.0f, 1.14f, 0.0f});
    const float distance = Vector3Length(offset);
    return distance < 0.001f || !RaycastBlocks(world, {chest, Vector3Scale(offset, 1.0f / distance)}, distance);
}

void StepZombie(const World& world, Zombie& zombie, Vector3 motion, float dt)
{
    const Vector3 before = zombie.feet;
    const auto walk = [&](Vector3 feet) {
        feet.x += SweepPlayerAxis(world, feet, 0, motion.x);
        feet.z += SweepPlayerAxis(world, feet, 2, motion.z);
        return feet;
    };
    zombie.feet = walk(before);
    const float wanted = motion.x * motion.x + motion.z * motion.z;
    const float moved = Vector3DistanceSqr(zombie.feet, before);
    constexpr float floorProbe = 0.02f;
    if (moved + 0.00001f < wanted && zombie.verticalVelocity == 0.0f &&
        SweepPlayerAxis(world, before, 1, -floorProbe) > -floorProbe)
    {
        const float rise = SweepPlayerAxis(world, before, 1, 1.0f);
        const auto raised = Vector3Add(before, {0, rise, 0});
        const auto step = walk(raised);
        if (rise > floorProbe && Vector3DistanceSqr(step, raised) > moved + 0.00001f)
        {
            zombie.feet = step;
            zombie.feet.y += SweepPlayerAxis(world, step, 1, -rise);
        }
    }

    constexpr float gravity = 20.0f;
    const float drop = (zombie.verticalVelocity - 0.5f * gravity * dt) * dt;
    zombie.verticalVelocity -= gravity * dt;
    const float fall = SweepPlayerAxis(world, zombie.feet, 1, drop);
    zombie.feet.y += fall;
    if (fall != drop)
        zombie.verticalVelocity = 0.0f;

    const float distance = std::hypot(zombie.feet.x - before.x, zombie.feet.z - before.z);
    const auto traits = TraitsFor(zombie.kind);
    zombie.stride = std::fmod(zombie.stride + distance * PI / traits.stepLength, PI * 2.0f);
    if (zombie.tracking && distance > 0.0f && fall != drop)
    {
        zombie.stepTravel += distance;
        if (zombie.stepTravel >= traits.stepLength)
        {
            zombie.stepTravel -= traits.stepLength;
            QueueZombieCue(zombie, ZombieCue::Footstep);
        }
    }
    const float strideWeight = std::min(1.0f, distance / (traits.speed * dt));
    zombie.gait = Lerp(zombie.gait, strideWeight, std::min(1.0f, dt * 12.0f));
}

void HitHuman(const World& world, HumanNpc& human, int damage, Vector3 direction)
{
    if (damage <= 0 || human.health == 0)
        return;
    human.health = std::max(0, human.health - damage);
    human.hurt = 0.17f;
    if (human.health == 0)
        StartHumanoidRagdoll(world, human.ragdoll.emplace(), AnimatedHumanPose(human, HumanPistolPose(human)),
                             human.feet, human.verticalVelocity, direction);
}

void UpdateZombie(const World& world, Zombie& zombie, Player& player, Vector3 playerFeet, HumanGroup& humans, float dt)
{
    if (dt <= 0.0f)
        return;
    if (zombie.health == 0)
    {
        if (zombie.ragdoll)
            StepHumanoidRagdoll(world, *zombie.ragdoll, dt);
        return;
    }

    const auto traits = TraitsFor(zombie.kind);
    const auto victimFeet = [&] { return zombie.targetHuman ? humans[*zombie.targetHuman].feet : playerFeet; };
    if (zombie.tracking)
    {
        const bool alive = zombie.targetHuman ? humans[*zombie.targetHuman].health > 0 : player.health > 0;
        const float chaseRange = traits.aggroRange + 1.75f;
        zombie.tracking = alive && Vector3DistanceSqr(victimFeet(), zombie.feet) <= chaseRange * chaseRange;
        if (!zombie.tracking)
        {
            zombie.targetHuman.reset();
            zombie.windup = 0.0f;
        }
    }
    if (!zombie.tracking)
    {
        float bestDistance = traits.aggroRange * traits.aggroRange;
        const auto eye = Vector3Add(zombie.feet, {0, 1.42f, 0});
        const auto spot = [&](Vector3 feet, std::optional<std::size_t> human) {
            const float distance = Vector3DistanceSqr(feet, zombie.feet);
            if (distance <= bestDistance && HumanSightClear(world, eye, Vector3Add(feet, {0, 1.1f, 0})))
            {
                zombie.tracking = true;
                zombie.targetHuman = human;
                bestDistance = distance;
            }
        };
        if (player.health > 0)
            spot(playerFeet, std::nullopt);
        for (std::size_t i = 0; i < humans.size(); ++i)
            if (humans[i].health > 0)
                spot(humans[i].feet, i);
        if (zombie.tracking)
            QueueZombieCue(zombie, ZombieCue::Spotted);
    }
    if (!zombie.tracking && zombie.stun <= 0.0f)
    {
        zombie.idleVoiceIn -= dt;
        if (zombie.idleVoiceIn <= 0.0f)
        {
            QueueZombieCue(zombie, ZombieCue::Idle);
            zombie.idleVoiceIn = zombie.kind == ZombieKind::Runner ? 8.5f : 10.5f;
        }
    }
    const auto targetFeet = victimFeet();
    const auto offset = Vector3Subtract(targetFeet, zombie.feet);
    zombie.alert = Lerp(zombie.alert, zombie.tracking ? 1.0f : 0.0f, std::min(1.0f, dt * 7.0f));
    zombie.stun = std::max(0.0f, zombie.stun - dt);
    zombie.recovery = std::max(0.0f, zombie.recovery - dt);
    Vector3 motion{};
    if (zombie.windup > 0.0f)
    {
        zombie.windup = std::max(0.0f, zombie.windup - dt);
        if (zombie.windup == 0.0f)
        {
            zombie.recovery = traits.recovery;
            if (ZombieCanHit(world, zombie, targetFeet))
            {
                if (zombie.targetHuman)
                {
                    auto& human = humans[*zombie.targetHuman];
                    HitHuman(world, human, traits.damage, offset);
                }
                else
                {
                    player.health = std::max(0, player.health - traits.damage);
                    player.hurtFlash = 0.28f;
                }
            }
        }
    }
    else if (zombie.stun == 0.0f && zombie.tracking)
    {
        const float horizontal = std::hypot(offset.x, offset.z);
        if (horizontal > 0.001f)
            zombie.yaw = std::atan2(offset.x, offset.z) * RAD2DEG;
        if (ZombieCanHit(world, zombie, targetFeet))
        {
            if (zombie.recovery == 0.0f)
            {
                zombie.windup = traits.windup;
                QueueZombieCue(zombie, ZombieCue::Attack);
            }
        }
        else if (horizontal > 0.68f)
        {
            const float travel = std::min(traits.speed * dt, horizontal - 0.68f);
            motion = {offset.x / horizontal * travel, 0.0f, offset.z / horizontal * travel};
        }
    }
    StepZombie(world, zombie, motion, dt);
}

void HitZombie(const World& world, Zombie& zombie, int damage, Vector3 direction)
{
    if (damage <= 0 || zombie.health == 0)
        return;
    zombie.health = std::max(0, zombie.health - damage);
    if (zombie.health == 0)
    {
        StartHumanoidRagdoll(world, zombie.ragdoll.emplace(), AnimatedZombiePose(zombie),
                             zombie.feet, zombie.verticalVelocity, direction);
        zombie.cues.reset();
        return;
    }
    zombie.stun = zombieShotStun;
    zombie.windup = 0.0f;
    QueueZombieCue(zombie, ZombieCue::Hurt);
}

struct DummyDamageNumber
{
    Vector3 point{};
    int damage = 0;
    float life = 0.0f;
    bool headshot = false;
};

struct PracticeRange
{
    int hits = 0;
    int dummyHealth = practiceDummyMaxHealth;
    float dummyResetIn = 0.0f;
    std::array<DummyDamageNumber, 6> damageNumbers{};
    std::size_t nextDamageNumber = 0;
    double firedAt = -1.0;
    double shotAt = -1.0;
    double hitAt = -1.0;
    Vector3 start{}, end{};
};

struct ShellCasing
{
    Vector3 position{}, velocity{};
    float life = 0.0f;
    float yaw = 0.0f;
    float roll = 0.0f;
    float spin = 0.0f;
    bool resting = false;
};

struct ImpactParticle
{
    Vector3 position{}, velocity{};
    Color color{};
    float life = 0.0f;
    float duration = 0.0f;
    float size = 0.0f;
};

struct BulletDecal
{
    Vector3 center{}, tangent{}, bitangent{};
    Vector2 low{}, high{};
    Color rim{};
    std::optional<GridPosition> block;
    BlockId material = BlockId::Air;
    bool active = false;
};

struct PistolEffects
{
    std::array<ShellCasing, 16> casings{};
    std::array<ImpactParticle, 96> particles{};
    std::array<BulletDecal, 128> decals{};
    std::size_t nextCasing = 0;
    std::size_t nextParticle = 0;
    std::size_t nextDecal = 0;
    std::uint64_t decalEditRevision = 0;
    std::uint32_t random = 0x43c1a69bu;

    float RandomUnit()
    {
        random = random * 1664525u + 1013904223u;
        return float(random >> 8) / 16777216.0f;
    }
};

constexpr Vector3 casingHalfSize{0.047f, 0.035f, 0.047f};

BoundingBox DecalBlockBounds(const World& world, const GridPosition& voxel)
{
    int span = world.divisions;
    while (span > 1 && CellAt(world, voxel, span)->children)
        span /= 2;
    const auto [x, y, z] = RegionAt(voxel, span).origin;
    const Vector3 minimum{x * world.voxelSize, y * world.voxelSize, z * world.voxelSize};
    return {minimum, Vector3AddValue(minimum, span * world.voxelSize)};
}

void ClipBulletDecal(BulletDecal& decal, const BoundingBox& bounds)
{
    const Vector3 nearCorner = Vector3Subtract(bounds.min, decal.center);
    const Vector3 farCorner = Vector3Subtract(bounds.max, decal.center);
    const Vector2 a{Vector3DotProduct(nearCorner, decal.tangent), Vector3DotProduct(nearCorner, decal.bitangent)};
    const Vector2 b{Vector3DotProduct(farCorner, decal.tangent), Vector3DotProduct(farCorner, decal.bitangent)};
    decal.low = {std::min(a.x, b.x), std::min(a.y, b.y)};
    decal.high = {std::max(a.x, b.x), std::max(a.y, b.y)};
}

void EjectPistolCasing(const World& world, PistolEffects& effects, Vector3 origin, Vector3 port, Vector3 side)
{
    // Keep the case on the player's side of any wall intersecting the held model.
    const Vector3 offset = Vector3Subtract(port, origin);
    const float distance = Vector3Length(offset);
    if (distance > 0.0f)
    {
        const Vector3 direction = Vector3Scale(offset, 1.0f / distance);
        if (const auto wall = RaycastBlocks(world, {origin, direction}, distance))
            port = Vector3Add(origin, Vector3Scale(direction, std::max(0.0f, wall->distance - 0.085f)));
    }
    if (SolidInRange(world, OccupiedVoxels(world, ItemDropBounds(port, casingHalfSize))))
        return;

    const Vector3 velocity = Vector3Add(Vector3Scale(side, 2.3f + effects.RandomUnit()),
                                       {0.0f, 2.1f + effects.RandomUnit() * 0.6f, 0.0f});
    effects.casings[effects.nextCasing] = {port, velocity, 3.0f, effects.RandomUnit() * 360.0f,
                                         20.0f, 660.0f + effects.RandomUnit() * 300.0f};
    effects.nextCasing = (effects.nextCasing + 1) % effects.casings.size();
}

struct SpatialMix
{
    float volume, pan;
};

SpatialMix MixWorldSound(Vector3 offset, Vector3 right, float volume, float reference, float range)
{
    const float distance = Vector3Length(offset);
    const float relative = distance / reference;
    const float edge = std::clamp((range - distance) / (range * 0.25f), 0.0f, 1.0f);
    const float pan = 0.84f * Vector3DotProduct(Vector3Normalize(offset), right);
    return {volume * edge / (1.0f + relative * relative), pan};
}

class SpatialAudio
{
public:
    ~SpatialAudio()
    {
        for (const auto& source : sources)
            StopSound(source.sound);
    }

    void SetListener(Camera3D listener)
    {
        position = listener.position;
        right = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(listener.target, listener.position), listener.up));
    }

    void Play(Sound sound, Vector3 origin, float volume, float pitch, float reference, float range,
              const Vector3* anchor = nullptr)
    {
        if (!IsSoundValid(sound))
            return;
        const Source source{sound, origin, volume, reference, range, anchor};
        const auto mix = MixWorldSound(Vector3Subtract(source.Position(), position), right, volume, reference, range);
        if (mix.volume <= 0.0f)
            return;
        const auto active = std::find_if(sources.begin(), sources.end(), [sound](const Source& previous) {
            return previous.sound.stream.buffer == sound.stream.buffer;
        });
        if (active == sources.end())
            sources.push_back(source);
        else
            *active = source;
        SetSoundVolume(sound, mix.volume);
        SetSoundPan(sound, mix.pan);
        SetSoundPitch(sound, pitch);
        PlaySound(sound);
    }

    void Update(float dt)
    {
        timeUntilUpdate -= dt;
        if (timeUntilUpdate > 0.0f)
            return;
        timeUntilUpdate = 1.0f / 60.0f;
        sources.erase(std::remove_if(sources.begin(), sources.end(), [](const Source& source) {
            return !IsSoundPlaying(source.sound);
        }), sources.end());
        for (const auto& source : sources)
        {
            const auto mix = MixWorldSound(Vector3Subtract(source.Position(), position), right,
                                           source.volume, source.reference, source.range);
            SetSoundVolume(source.sound, mix.volume);
            SetSoundPan(source.sound, mix.pan);
        }
    }

private:
    struct Source
    {
        Sound sound;
        Vector3 origin;
        float volume, reference, range;
        const Vector3* anchor;

        Vector3 Position() const { return anchor ? Vector3Add(*anchor, origin) : origin; }
    };
    std::vector<Source> sources;
    Vector3 position{}, right{1, 0, 0};
    float timeUntilUpdate = 0.0f;
};

void UpdatePistolEffects(const World& world, PistolEffects& effects, float dt, SpatialAudio& audio, Sound casingClink)
{
    if (effects.decalEditRevision != world.editRevision)
    {
        effects.decalEditRevision = world.editRevision;
        for (auto& decal : effects.decals)
            if (decal.active && decal.block)
            {
                decal.active = CellAt(world, *decal.block, 1)->block == decal.material;
                if (decal.active)
                    ClipBulletDecal(decal, DecalBlockBounds(world, *decal.block));
            }
    }

    for (auto& casing : effects.casings)
    {
        if (casing.life <= 0.0f)
            continue;
        casing.life -= dt;
        if (casing.resting)
        {
            const float probe = -0.014f;
            if (SweepBoundsAxis(world, ItemDropBounds(casing.position, casingHalfSize), 1, probe) > probe)
                continue;
            casing.resting = false;
        }
        casing.velocity.y -= 16.0f * dt;
        const auto move = [&](int axis, float& coordinate, float& speed) {
            const float motion = speed * dt;
            const float travel = SweepBoundsAxis(world, ItemDropBounds(casing.position, casingHalfSize), axis, motion);
            coordinate += travel;
            if (std::abs(motion - travel) <= contactTolerance)
                return false;
            speed *= -0.42f;
            return true;
        };
        move(0, casing.position.x, casing.velocity.x);
        move(2, casing.position.z, casing.velocity.z);
        const float landingSpeed = -casing.velocity.y;
        if (move(1, casing.position.y, casing.velocity.y) && landingSpeed > 0.0f)
        {
            if (landingSpeed >= 0.85f && IsSoundValid(casingClink))
            {
                const auto contact = Vector3Subtract(casing.position, {0, casingHalfSize.y, 0});
                const auto surface = GroundContactMaterial(world, contact, ItemDropBounds(casing.position, casingHalfSize));
                const auto above = VoxelContaining(world, Vector3Add(contact, {0, 0.002f, 0}));
                const bool hard = surface == BlockId::Stone || surface == BlockId::Glass || surface == BlockId::Light;
                if (hard && !HasVoxelFlag(world, above, WATER))
                {
                    const float volume = std::min(0.48f, 0.09f * landingSpeed);
                    audio.Play(casingClink, casing.position, volume, 0.91f + 0.18f * effects.RandomUnit(), 3.5f, 14.0f);
                }
            }
            casing.velocity.x *= 0.54f;
            casing.velocity.z *= 0.54f;
            casing.spin *= 0.65f;
            if (casing.velocity.y < 0.42f)
            {
                casing.velocity = {};
                casing.roll = 0.0f;
                casing.resting = true;
            }
        }
        casing.yaw += casing.spin * 0.36f * dt;
        casing.roll += casing.spin * dt;
    }
    for (auto& particle : effects.particles)
    {
        if (particle.life <= 0.0f)
            continue;
        particle.life -= dt;
        particle.velocity.y -= 8.0f * dt;
        particle.position = Vector3Add(particle.position, Vector3Scale(particle.velocity, dt));
    }
}

void DrawBulletDecals(const PistolEffects& effects, Vector3 eye)
{
    constexpr std::array<std::string_view, 5> footprint{
        " .+. ",
        ".### ",
        "+###.",
        " ###.",
        " .+. "
    };
    constexpr float pixel = 0.021f;
    constexpr Color core{13, 11, 10, 255};
    for (const auto& decal : effects.decals)
    {
        if (!decal.active || Vector3DistanceSqr(eye, decal.center) > 56.0f * 56.0f)
            continue;
        const auto vertex = [&](float x, float y) {
            const auto point = Vector3Add(decal.center,
                Vector3Add(Vector3Scale(decal.tangent, x), Vector3Scale(decal.bitangent, y)));
            rlVertex3f(point.x, point.y, point.z);
        };
        rlCheckRenderBatchLimit(4 * 25);
        rlBegin(RL_QUADS);
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 5; ++x)
            {
                const char ink = footprint[y][x];
                if (ink == ' ')
                    continue;
                const float left = std::max(decal.low.x, (x - 2.5f) * pixel);
                const float right = std::min(decal.high.x, (x - 1.5f) * pixel);
                const float bottom = std::max(decal.low.y, (y - 2.5f) * pixel);
                const float top = std::min(decal.high.y, (y - 1.5f) * pixel);
                if (left >= right || bottom >= top)
                    continue;
                const Color color = ink == '#' ? core : ink == '+' ? ColorBrightness(decal.rim, -0.16f) : decal.rim;
                rlColor4ub(color.r, color.g, color.b, color.a);
                vertex(left, bottom);
                vertex(right, bottom);
                vertex(right, top);
                vertex(left, top);
            }
        rlEnd();
    }
}

void DrawPistolEffects(const PistolEffects& effects, const VoxelItemModels& models, const RasterRenderBackend& raster)
{
    const Material* casingMaterial = nullptr;
    for (const auto& casing : effects.casings)
    {
        if (casing.life <= 0.0f)
            continue;
        if (!casingMaterial)
        {
            rlDrawRenderBatchActive();
            casingMaterial = &raster.ItemMaterial(false);
        }
        const float size = 0.09f * std::min(1.0f, casing.life / 0.28f);
        models.DrawCasing(*casingMaterial, {casing.position, casing.yaw * DEG2RAD, size, (90.0f + casing.roll) * DEG2RAD});
    }
    for (const auto& particle : effects.particles)
    {
        if (particle.life <= 0.0f)
            continue;
        const float size = particle.size * std::sqrt(particle.life / particle.duration);
        DrawCube(particle.position, size, size, size, particle.color);
    }
}

float PistolKick(double firedAt, double now)
{
    if (firedAt < 0.0)
        return 0.0f;
    const float remaining = std::clamp(1.0f - static_cast<float>(now - firedAt) / 0.18f, 0.0f, 1.0f);
    return remaining * remaining;
}

Camera3D RecoilCamera(Camera3D camera, float kick)
{
    if (kick == 0.0f)
        return camera;
    const Vector3 look = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    const Vector3 right = Vector3Normalize(Vector3CrossProduct(look, camera.up));
    const float headroom = 89.5f * DEG2RAD - std::asin(std::clamp(look.y, -1.0f, 1.0f));
    const float radians = std::clamp(headroom, 0.0f, kick * 1.6f * DEG2RAD);
    camera.target = Vector3Add(camera.position, Vector3RotateByAxisAngle(look, right, radians));
    return camera;
}

Sound LoadPistolSound()
{
    constexpr unsigned int sampleRate = 22050;
    std::array<std::int16_t, sampleRate / 6> samples{};
    unsigned int random = 0x624f70b1u;
    float low = 0.0f;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        random = random * 1664525u + 1013904223u;
        const float noise = float(random >> 16) / 32768.0f - 1.0f;
        low += 0.16f * (noise - low);
        const float time = float(i) / sampleRate;
        const float crack = (noise - low) * std::exp(-time * 110.0f);
        const float body = (low + 0.28f * std::sin(2.0f * PI * 115.0f * time)) * std::exp(-time * 43.0f);
        const float fade = std::min(1.0f, float(samples.size() - 1 - i) / 64.0f);
        samples[i] = static_cast<std::int16_t>(std::clamp((crack * 0.72f + body * 0.85f) * fade,
                                                          -1.0f, 1.0f) * 32767.0f);
    }
    const Wave wave{static_cast<unsigned int>(samples.size()), sampleRate, 16, 1, samples.data()};
    return LoadSoundFromWave(wave);
}

Sound LoadMagazineClick(bool inserting)
{
    constexpr unsigned int rate = 22050;
    std::array<std::int16_t, rate / 8> samples{};
    unsigned int random = 0x8643da76u;
    const float frequency = inserting ? 920.0f : 1420.0f;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        random = random * 1664525u + 1013904223u;
        const float noise = float(random >> 16) / 32768.0f - 1.0f;
        const float t = float(i) / rate;
        const float click = noise * std::exp(-t * 165.0f) * 0.36f;
        const float snap = std::sin(2.0f * PI * frequency * t) * std::exp(-t * 86.0f) * 0.28f;
        const float tail = std::sin(2.0f * PI * 290.0f * t) * std::exp(-t * 44.0f) * (inserting ? 0.22f : 0.09f);
        samples[i] = static_cast<std::int16_t>((click + snap + tail) * 32767.0f);
    }
    const Wave wave{static_cast<unsigned int>(samples.size()), rate, 16, 1, samples.data()};
    return LoadSoundFromWave(wave);
}

enum class ImpactSurface { Earth, Hard, Target };

Sound LoadImpactSound(ImpactSurface surface)
{
    constexpr unsigned int sampleRate = 22050;
    std::array<std::int16_t, sampleRate / 5> samples{};
    std::uint32_t random = 0x94b458fdu;
    float low = 0.0f;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        random = random * 1664525u + 1013904223u;
        const float noise = float(random >> 16) / 32768.0f - 1.0f;
        low += 0.14f * (noise - low);
        const float time = float(i) / sampleRate;
        const auto tone = [time](float frequency, float decay) {
            return std::sin(2.0f * PI * frequency * time) * std::exp(-decay * time);
        };
        float sample = 0.0f;
        switch (surface)
        {
        case ImpactSurface::Earth:
            sample = low * 0.86f * std::exp(-45.0f * time) + 0.20f * tone(155.0f, 48.0f);
            break;
        case ImpactSurface::Hard:
            sample = noise * 0.38f * std::exp(-95.0f * time) + 0.24f * tone(680.0f, 66.0f);
            break;
        case ImpactSurface::Target:
            sample = noise * 0.27f * std::exp(-145.0f * time) +
                0.32f * tone(930.0f, 30.0f) + 0.13f * tone(1480.0f, 43.0f);
            break;
        }
        const float fade = std::min({1.0f, float(i) / 12.0f, float(samples.size() - 1 - i) / 128.0f});
        samples[i] = static_cast<std::int16_t>(std::clamp(sample * fade, -1.0f, 1.0f) * 32767.0f);
    }
    const Wave wave{static_cast<unsigned int>(samples.size()), sampleRate, 16, 1, samples.data()};
    return LoadSoundFromWave(wave);
}

Sound LoadCasingClink()
{
    constexpr unsigned int sampleRate = 22050;
    std::array<std::int16_t, sampleRate / 9> samples{};
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        const float time = float(i) / sampleRate;
        const float attack = std::min(1.0f, float(i) / 10.0f);
        const float tail = std::min(1.0f, float(samples.size() - 1 - i) / 180.0f);
        const float ring = std::sin(2.0f * PI * 2120.0f * time) * std::exp(-43.0f * time) * 0.46f;
        const float strike = std::sin(2.0f * PI * 3760.0f * time) * std::exp(-93.0f * time) * 0.36f;
        const float tick = std::sin(2.0f * PI * 5280.0f * time) * std::exp(-175.0f * time) * 0.17f;
        samples[i] = static_cast<std::int16_t>((ring + strike + tick) * attack * tail * 32767.0f);
    }
    const Wave wave{static_cast<unsigned int>(samples.size()), sampleRate, 16, 1, samples.data()};
    return LoadSoundFromWave(wave);
}

struct FoleyShape
{
    float seconds, frequency, body, grit, brightness, decay;
    float bounceDelay = 0.0f;
};

Sound LoadFoleyClip(FoleyShape shape)
{
    constexpr unsigned int rate = 24000;
    std::vector<std::int16_t> samples(static_cast<std::size_t>(rate * shape.seconds));
    const auto bounceOffset = static_cast<std::size_t>(rate * shape.bounceDelay);
    std::uint32_t random = 0xe2fb7b75u;
    float low = 0.0f, mid = 0.0f, phase = 0.0f;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        const float time = float(i) / rate;
        random = random * 1664525u + 1013904223u;
        const float noise = float(random >> 16) / 32768.0f - 1.0f;
        low += (noise - low) * 0.073f;
        mid += (noise - mid) * 0.39f;
        phase += 2.0f * PI * shape.frequency * (0.62f + 0.38f * std::exp(-time * 24.0f)) / rate;
        const float attack = std::min(1.0f, time / 0.007f);
        const float tail = std::min(1.0f, (shape.seconds - time) / 0.028f);
        const float body = std::sin(phase) * shape.body * std::exp(-time * shape.decay * 1.7f);
        const float texture = Lerp(mid * 1.6f, noise - low, shape.brightness);
        const float rustle = texture * shape.grit * std::exp(-time * shape.decay) *
            (0.79f + 0.21f * std::cos(time * 117.0f));
        const float sample = std::clamp((body + rustle) * attack * tail, -1.0f, 1.0f);
        samples[i] = static_cast<std::int16_t>(sample * 32767.0f);
    }
    if (bounceOffset > 0 && bounceOffset < samples.size())
    {
        for (std::size_t i = samples.size(); i-- > bounceOffset;)
        {
            const float tail = std::min(1.0f, float(samples.size() - i) / (rate * 0.028f));
            const float mixed = samples[i] + samples[i - bounceOffset] * 0.47f * tail;
            samples[i] = static_cast<std::int16_t>(std::clamp(mixed, -32767.0f, 32767.0f));
        }
    }
    const Wave wave{static_cast<unsigned int>(samples.size()), rate, 16, 1, samples.data()};
    return LoadSoundFromWave(wave);
}

FoleyShape FootstepShape(BlockId block)
{
    switch (block)
    {
    case BlockId::Grass:       return {0.22f, 81.0f, 0.15f, 0.51f, 0.79f, 13.0f};
    case BlockId::Dirt:        return {0.18f, 74.0f, 0.27f, 0.50f, 0.28f, 17.0f};
    case BlockId::Glass:       return {0.15f, 430.0f, 0.35f, 0.22f, 0.94f, 30.0f};
    case BlockId::Light:       return {0.16f, 290.0f, 0.34f, 0.29f, 0.83f, 25.0f};
    case BlockId::Workstation: return {0.20f, 157.0f, 0.43f, 0.22f, 0.33f, 19.0f};
    default:                   return {0.15f, 116.0f, 0.46f, 0.39f, 0.61f, 28.0f};
    }
}

Sound LoadSoundFile(const std::string& path)
{
    auto sound = FileExists(path.c_str()) ? LoadSound(path.c_str()) : Sound{};
    if (!IsSoundValid(sound))
    {
        const auto bundled = std::filesystem::path(GetApplicationDirectory()) / path;
        if (std::filesystem::exists(bundled))
            sound = LoadSound(bundled.string().c_str());
    }
    return sound;
}

struct FootstepClips
{
    std::array<Sound, 3> clips{};
    std::array<Sound, 3> landingClips{};
    std::array<Sound, 3> bodyFallClips{};
    std::size_t count = 0;
};

struct PlayerSounds
{
    std::array<FootstepClips, blockMaterials.size()> footsteps{};
    Sound jump{}, landing{}, unroll{}, wrap{}, tuck{};
};

PlayerSounds LoadPlayerSounds()
{
    PlayerSounds sounds;
    if (!IsAudioDeviceReady())
        return sounds;
    for (std::size_t i = 0; i < sounds.footsteps.size(); ++i)
    {
        const auto block = static_cast<BlockId>(i);
        if (!HasBlockFlag(block, SOLID))
            continue;
        auto& surface = sounds.footsteps[i];
        const char* name = block == BlockId::Grass ? "grass" :
                           block == BlockId::Dirt ? "dirt" :
                           block == BlockId::Stone ? "stone" : nullptr;
        if (name)
        {
            for (std::size_t variant = 1; variant <= surface.clips.size(); ++variant)
            {
                const auto path = std::string("sounds/footstep_") + name + '_' + std::to_string(variant) + ".wav";
                const auto clip = LoadSoundFile(path);
                if (IsSoundValid(clip))
                    surface.clips[surface.count++] = clip;
            }
        }
        if (surface.count == 0)
        {
            const auto fallback = LoadFoleyClip(FootstepShape(block));
            if (IsSoundValid(fallback))
                surface.clips[surface.count++] = fallback;
        }
        for (std::size_t clip = 0; clip < surface.count; ++clip)
        {
            surface.landingClips[clip] = LoadSoundAlias(surface.clips[clip]);
            surface.bodyFallClips[clip] = LoadSoundAlias(surface.clips[clip]);
        }
    }
    sounds.jump = LoadFoleyClip({0.18f, 109.0f, 0.22f, 0.47f, 0.49f, 16.0f});
    sounds.landing = LoadFoleyClip({0.27f, 72.0f, 0.72f, 0.26f, 0.32f, 17.0f});
    sounds.unroll = LoadFoleyClip({0.32f, 152.0f, 0.038f, 0.62f, 0.72f, 6.0f});
    sounds.wrap = LoadFoleyClip({0.24f, 132.0f, 0.045f, 0.58f, 0.48f, 8.0f});
    sounds.tuck = LoadFoleyClip({0.18f, 195.0f, 0.10f, 0.52f, 0.71f, 13.0f});
    return sounds;
}

void PlayPlayerFoley(Sound sound, float volume, float pitch = 1.0f, float pan = 0.0f)
{
    if (!IsSoundValid(sound))
        return;
    SetSoundVolume(sound, volume);
    SetSoundPitch(sound, pitch);
    SetSoundPan(sound, pan);
    PlaySound(sound);
}

void PlayPlayerFootstep(const PlayerSounds& sounds, PlayerAnimation& animation, BlockId material,
                        float volume, float pitch, float pan = 0.0f)
{
    const auto index = static_cast<std::size_t>(material);
    const auto& surface = sounds.footsteps[index];
    if (surface.count == 0)
        return;
    auto& next = animation.nextFootstep[index];
    PlayPlayerFoley(surface.clips[next], volume, pitch, pan);
    next = (next + 1) % surface.count;
}

template <typename Play>
void PlayLandingLayers(const PlayerSounds& sounds, PlayerAnimation& animation, Sound thud, BlockId material,
                       float strength, bool bodyFall, Play play)
{
    play(thud, Lerp(0.38f, 0.88f, strength), Lerp(1.04f, 0.91f, strength));
    const auto index = static_cast<std::size_t>(material);
    const auto& surface = sounds.footsteps[index];
    if (surface.count == 0)
        return;
    auto& next = animation.nextLandingFootstep[index];
    const auto& clips = bodyFall ? surface.bodyFallClips : surface.landingClips;
    play(clips[next], Lerp(0.53f, 0.95f, strength), 0.91f);
    next = (next + 1) % surface.count;
}

void PlayPlayerMovement(const World& world, const Player& player, PlayerAnimation& animation, Camera3D camera,
                        const PlayerMovementEvents& motion, std::optional<int> foot, const PlayerSounds& sounds)
{
    if (motion.jumped)
    {
        PlayPlayerFoley(sounds.jump, 0.60f);
        PlayPlayerFootstep(sounds, animation, motion.takeoff, 0.29f, 1.12f);
    }
    else if (motion.landingSpeed > 0)
    {
        const float strength = std::clamp((motion.landingSpeed - 2.4f) / 8.0f, 0.0f, 1.0f);
        const auto material = PlayerFootSurface(world, player.feet);
        PlayLandingLayers(sounds, animation, sounds.landing, material, strength, false, [](Sound sound, float volume, float pitch) {
            PlayPlayerFoley(sound, volume, pitch);
        });
    }
    else if (foot && player.grounded)
    {
        const auto view = Vector3Subtract(camera.target, camera.position);
        const auto forward = Vector3Normalize({view.x, 0, view.z});
        const Vector3 right{-forward.z, 0, forward.x};
        const auto offset = Vector3Add(Vector3Scale(right, *foot * 0.14f), Vector3Scale(forward, 0.10f));
        const auto material = PlayerFootSurface(world, player.feet, offset);
        const float pitch = 1.0f + 0.08f * animation.run + *foot * 0.025f;
        PlayPlayerFootstep(sounds, animation, material, Lerp(0.58f, 0.84f, animation.run), pitch, *foot * 0.10f);
    }
}

struct PistolSounds
{
    ShotSounds fire;
    Sound eject{}, insert{}, earthHit{}, hardHit{}, targetHit{}, casingClink{};
    Sound slidePull{}, slideClose{}, jam{}, dryFire{};
};

PistolSounds LoadPistolSounds()
{
    if (!IsAudioDeviceReady())
        return {};
    const auto load = [](const char* path, auto fallback) {
        const auto sound = LoadSoundFile(path);
        return IsSoundValid(sound) ? sound : fallback();
    };
    return {{load("sounds/pistol_fire.wav", LoadPistolSound), LoadSoundFile("sounds/pistol_fire_echo.wav")},
            load("sounds/pistol_mag_out.wav", [] { return LoadMagazineClick(false); }),
            load("sounds/pistol_mag_in.wav", [] { return LoadMagazineClick(true); }),
            LoadImpactSound(ImpactSurface::Earth), LoadImpactSound(ImpactSurface::Hard),
            LoadImpactSound(ImpactSurface::Target), load("sounds/pistol_casing.wav", LoadCasingClink),
            load("sounds/pistol_slide_pull.wav", [] { return LoadFoleyClip({0.17f, 346.0f, 0.26f, 0.58f, 0.81f, 18.0f}); }),
            load("sounds/pistol_slide_close.wav", [] { return LoadFoleyClip({0.12f, 195.0f, 0.52f, 0.52f, 0.72f, 32.0f}); }),
            LoadFoleyClip({0.25f, 740.0f, 0.42f, 0.44f, 0.94f, 56.0f, 0.105f}),
            load("sounds/pistol_dry_fire.wav", [] { return LoadFoleyClip({0.10f, 1030.0f, 0.23f, 0.36f, 0.89f, 88.0f}); })};
}

bool ShotAreaEchoes(const World& world, Vector3 origin)
{
    if (HasVoxelFlag(world, VoxelContaining(world, origin), SOLID) ||
        !RaycastBlocks(world, {origin, {0, 1, 0}}, 10.0f))
        return false;
    constexpr Vector3 directions[] = {{1, 0, 0}, {0, 0, 1}, {-1, 0, 0}, {0, 0, -1}};
    int walls = 0;
    for (const auto direction : directions)
        if (RaycastBlocks(world, {origin, direction}, 14.0f) && ++walls >= 2)
            return true;
    return false;
}

Sound SelectShotSound(const World& world, Vector3 origin, const ShotSounds& sounds)
{
    return IsSoundValid(sounds.echo) && ShotAreaEchoes(world, origin) ? sounds.echo : sounds.open;
}

void PlayPistolShot(Sound sound, PistolEffects& effects, float volume, SpatialAudio* audio = nullptr, Vector3 origin = {})
{
    if (!IsSoundValid(sound))
        return;
    const float pitch = Lerp(0.97f, 1.03f, effects.RandomUnit());
    const float gain = Lerp(0.96f, 1.04f, effects.RandomUnit());
    if (audio)
        audio->Play(sound, origin, volume * gain, pitch, 12.0f, 70.0f);
    else
        PlayPlayerFoley(sound, volume * gain, pitch);
}

using ZombieVoice = std::array<Sound, zombieCueCount>;
using ZombieSounds = std::array<ZombieVoice, maxZombies>;

Sound LoadZombieCue(ZombieCue cue)
{
    const char* recording = cue == ZombieCue::Idle ? "sounds/zombie_idle.wav" :
                            cue == ZombieCue::Spotted ? "sounds/zombie_aggro.wav" :
                            cue == ZombieCue::Attack ? "sounds/zombie_attack.wav" :
                            cue == ZombieCue::Hurt ? "sounds/zombie_hurt.wav" : nullptr;
    if (recording)
    {
        const auto sound = LoadSoundFile(recording);
        if (IsSoundValid(sound))
            return sound;
    }
    struct VoiceShape { float duration, pitchStart, pitchEnd, roughness; };
    constexpr std::array<VoiceShape, zombieCueCount> shapes{{
        {0.94f, 81.0f, 54.0f, 0.48f}, // The alert groan sinks into a breath.
        {0.15f, 112.0f, 42.0f, 0.0f},
        {0.36f, 97.0f, 122.0f, 0.62f},
        {0.25f, 137.0f, 69.0f, 0.54f},
        {1.85f, 55.0f, 42.0f, 0.58f}
    }};
    const auto [duration, pitchStart, pitchEnd, roughness] = shapes[static_cast<std::size_t>(cue)];
    constexpr unsigned int rate = 24000;
    std::vector<std::int16_t> samples(static_cast<std::size_t>(rate * duration));
    float phase = 0.0f;
    float breath = 0.0f;
    std::uint32_t noiseState = 0x5ebf531bu;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        const float time = static_cast<float>(i) / rate;
        const float progress = time / duration;
        noiseState = noiseState * 1664525u + 1013904223u;
        const float noise = float(noiseState >> 16) / 32768.0f - 1.0f;
        breath += (noise - breath) * 0.11f;
        const float pitch = Lerp(pitchStart, pitchEnd, progress) + std::sin(time * 29.0f) * 4.0f;
        phase += 2.0f * PI * pitch / rate;

        float signal;
        if (cue == ZombieCue::Footstep)
        {
            const float body = std::sin(phase) * std::exp(-time * 41.0f);
            const float scuff = breath * std::exp(-time * 28.0f);
            signal = 0.37f * body + 0.62f * scuff + 0.16f * noise * std::exp(-time * 143.0f);
        }
        else
        {
            const float throat = 0.45f * std::sin(phase) + 0.31f * std::sin(phase * 2.0f) +
                                 0.17f * std::sin(phase * 4.0f) + 0.11f * std::sin(phase * 6.0f);
            const float rattle = 0.76f + 0.24f * std::sin(phase * 0.48f + 0.9f * std::sin(time * 26.0f));
            const float envelope = std::pow(1.0f - progress, 0.95f);
            const float grit = roughness * (breath * 0.74f + (noise - breath) * 0.18f);
            signal = envelope * (throat * rattle * 0.72f + grit);
        }
        const float edge = std::min({1.0f, time / (cue == ZombieCue::Footstep ? 0.003f : 0.029f),
                                     (duration - time) / 0.034f});
        samples[i] = static_cast<std::int16_t>(std::clamp(signal * edge, -1.0f, 1.0f) * 32767.0f);
    }
    const Wave wave{static_cast<unsigned int>(samples.size()), rate, 16, 1, samples.data()};
    return LoadSoundFromWave(wave);
}

ZombieSounds LoadZombieSounds()
{
    ZombieSounds sounds{};
    if (!IsAudioDeviceReady())
        return sounds;
    for (auto& voice : sounds)
        for (std::size_t cue = 0; cue < voice.size(); ++cue)
            voice[cue] = LoadZombieCue(static_cast<ZombieCue>(cue));
    return sounds;
}

void PlayZombieCues(Zombie& zombie, const ZombieVoice& voice, SpatialAudio& audio)
{
    constexpr auto idleCue = static_cast<std::size_t>(ZombieCue::Idle);
    const auto stopVoice = [&] {
        if (!zombie.activeVoice)
            return;
        const auto sound = voice[static_cast<std::size_t>(*zombie.activeVoice)];
        if (IsSoundValid(sound))
            StopSound(sound);
        zombie.activeVoice.reset();
    };
    if (zombie.health == 0)
    {
        stopVoice();
        zombie.cues.reset();
        return;
    }
    if (zombie.tracking || zombie.stun > 0.0f)
    {
        zombie.cues.reset(idleCue);
        if (zombie.activeVoice == ZombieCue::Idle)
            stopVoice();
    }

    constexpr auto footstep = static_cast<std::size_t>(ZombieCue::Footstep);
    const float pitch = TraitsFor(zombie.kind).voicePitch;
    if (zombie.cues.test(footstep))
        audio.Play(voice[footstep], {}, 0.45f, pitch + 0.048f * std::cos(zombie.stride), 5.0f, 28.0f, &zombie.feet);

    // If several reactions arrive in one frame, prioritize hurt and attack over alerts.
    for (const auto cue : {ZombieCue::Hurt, ZombieCue::Attack, ZombieCue::Spotted, ZombieCue::Idle})
    {
        const auto index = static_cast<std::size_t>(cue);
        if (!zombie.cues.test(index) || !IsSoundValid(voice[index]))
            continue;
        if (zombie.activeVoice != cue)
            stopVoice();
        const bool idle = cue == ZombieCue::Idle;
        audio.Play(voice[index], {0, 1.3f, 0}, idle ? 0.42f : 0.88f, pitch + 0.025f * std::sin(zombie.stride),
                   9.0f, idle ? 16.0f : 28.0f, &zombie.feet);
        zombie.activeVoice = cue;
        break;
    }
    zombie.cues.reset();
}

void DrawMuzzleFlash(Vector3 position, const Camera3D& view, double firedAt, double now)
{
    constexpr float duration = 0.055f;
    const float age = static_cast<float>(now - firedAt);
    if (firedAt < 0.0 || age >= duration)
        return;

    const Vector3 forward = Vector3Normalize(Vector3Subtract(view.target, view.position));
    const Vector3 right = Vector3Normalize(Vector3CrossProduct(forward, view.up));
    const Vector3 up = Vector3CrossProduct(right, forward);
    const float scale = 0.14f * (1.0f - 0.75f * age / duration);
    for (int i = 0; i < 8; ++i)
    {
        const auto point = [&](int index) {
            const float angle = index * PI / 4.0f;
            const float radius = scale * (index % 2 == 0 ? 0.32f : 1.0f);
            return Vector3Add(position, Vector3Add(Vector3Scale(right, std::cos(angle) * radius),
                                                  Vector3Scale(up, std::sin(angle) * radius)));
        };
        DrawTriangle3D(position, point(i), point(i + 1), ORANGE);
    }
    DrawSphere(position, scale * 0.25f, {255, 245, 188, 255});
}

constexpr BoundingBox dummyBody{{58.10f, terrain::waterLevel, 51.30f},
                                {58.90f, terrain::waterLevel + 1.30f, 51.70f}};
constexpr BoundingBox dummyHead{{58.28f, terrain::waterLevel + 1.30f, 51.28f},
                                {58.72f, terrain::waterLevel + 1.74f, 51.72f}};
constexpr BoundingBox dummyPlate{{58.34f, terrain::waterLevel + 0.77f, 51.696f},
                                 {58.66f, terrain::waterLevel + 1.09f, 51.716f}};

struct ShotImpact
{
    float distance;
    Vector3 normal{};
    BlockId block = BlockId::Air;
    bool dummy = false;
    std::optional<GridPosition> blockFace;
    const BoundingBox* dummyPart = nullptr;
    std::optional<std::size_t> zombie;
    std::optional<std::size_t> human;

    bool Hit() const { return zombie || human || dummy || block != BlockId::Air; }

    ImpactSurface Surface() const
    {
        if (dummy)
            return ImpactSurface::Target;
        return zombie || human || block == BlockId::Grass || block == BlockId::Dirt ? ImpactSurface::Earth : ImpactSurface::Hard;
    }
};

constexpr float pistolRange = 36.0f;

ShotImpact TracePracticeShot(const World& world, Ray ray, float distance, bool hasDummy,
                            const ZombieGroup& zombies, const HumanGroup& humans)
{
    ShotImpact result{distance};
    if (const auto hit = RaycastBlocks(world, ray, distance))
    {
        result.distance = hit->distance;
        result.block = CellAt(world, hit->block, 1)->block;
        result.normal = Vector3Negate(ray.direction);
        if (const auto& outside = hit->placement)
        {
            result.blockFace = hit->block;
            result.normal = {float((*outside)[0] - hit->block[0]), float((*outside)[1] - hit->block[1]),
                             float((*outside)[2] - hit->block[2])};
        }
    }
    if (hasDummy)
    {
        for (const auto* bounds : {&dummyBody, &dummyHead, &dummyPlate})
        {
            const auto impact = GetRayCollisionBox(ray, *bounds);
            if (impact.hit && impact.distance >= 0.0f && impact.distance < result.distance)
                result = {impact.distance, impact.normal, BlockId::Air, true, std::nullopt, bounds};
        }
    }
    const auto traceActors = [&](const auto& actors, bool human) {
        for (std::size_t i = 0; i < actors.size(); ++i)
        {
            const auto& actor = actors[i];
            if (actor.health == 0)
                continue;
            const auto bounds = BoundsAt(actor.feet);
            const auto& [x0, y0, z0] = bounds.min;
            const auto& [x1, y1, z1] = bounds.max;
            const auto impact = GetRayCollisionBox(ray, {{x0, y0, z0}, {x1, y1, z1}});
            if (impact.hit && impact.distance >= 0.0f && impact.distance < result.distance)
            {
                result = {impact.distance, impact.normal};
                if (human)
                    result.human = i;
                else
                    result.zombie = i;
            }
        }
    };
    traceActors(zombies, false);
    traceActors(humans, true);
    return result;
}

ShotImpact FirePracticeShot(const World& world, Ray aim, Vector3 muzzle, bool hasDummy, int damage, PracticeRange& range,
                            ZombieGroup& zombies, HumanGroup& humans)
{
    const double now = GetTime();
    const auto alertHumans = [&](Vector3 start, Vector3 end, const ShotImpact& impact) {
        const auto travel = Vector3Subtract(end, start);
        const float lengthSquared = Vector3LengthSqr(travel);
        for (std::size_t i = 0; i < humans.size(); ++i)
        {
            auto& human = humans[i];
            if (human.disposition != HumanDisposition::Hostile || human.health <= 0)
                continue;
            const auto chest = Vector3Add(human.feet, {0, 1.14f, 0});
            const float along = lengthSquared > contactTolerance ?
                std::clamp(Vector3DotProduct(Vector3Subtract(chest, start), travel) / lengthSquared, 0.0f, 1.0f) : 0.0f;
            const auto nearest = Vector3Add(start, Vector3Scale(travel, along));
            if ((!impact.human || *impact.human != i) && Vector3DistanceSqr(chest, nearest) > 1.75f * 1.75f)
                continue;
            if (human.coverTime <= 0.0f || (human.coverGoal &&
                HumanGroundDistance(human.feet, *human.coverGoal) < 0.25f && HumanSightClear(world, aim.position, chest)))
            {
                human.coverGoal.reset();
                human.coverRetry = 0.0f;
            }
            human.threat = aim.position;
            if (human.rounds == 0)
                human.targetZombie.reset();
            human.coverTime = 2.55f;
        }
    };
    const auto hitActor = [&](const ShotImpact& impact, Vector3 direction) {
        if (impact.zombie)
            HitZombie(world, zombies[*impact.zombie], damage, direction);
        if (impact.human)
        {
            auto& human = humans[*impact.human];
            if (human.disposition == HumanDisposition::Hostile)
                HitHuman(world, human, damage, direction);
        }
    };
    const Vector3 toMuzzle = Vector3Subtract(muzzle, aim.position);
    const float handReach = Vector3Length(toMuzzle);
    if (handReach > 0.001f)
    {
        const auto direction = Vector3Scale(toMuzzle, 1.0f / handReach);
        const auto obstruction = TracePracticeShot(world, {aim.position, direction}, handReach, false, zombies, humans);
        if (obstruction.Hit())
        {
            // Resolve contacts in front of a muzzle that is already inside cover or the zombie.
            range.end = Vector3Add(aim.position, Vector3Scale(direction, obstruction.distance));
            range.shotAt = -1.0;
            hitActor(obstruction, direction);
            alertHumans(aim.position, range.end, obstruction);
            return obstruction;
        }
    }

    const auto crosshair = TracePracticeShot(world, aim, pistolRange, hasDummy, zombies, humans);
    const Vector3 aimPoint = Vector3Add(aim.position, Vector3Scale(aim.direction, crosshair.distance));
    const Vector3 toAim = Vector3Subtract(aimPoint, muzzle);
    const float distance = Vector3Length(toAim);
    const Ray shot{muzzle, distance > 0.001f ? Vector3Scale(toAim, 1.0f / distance) : aim.direction};
    const auto impact = TracePracticeShot(world, shot, distance + 0.01f, hasDummy, zombies, humans);
    range.start = muzzle;
    range.end = Vector3Add(muzzle, Vector3Scale(shot.direction, impact.distance));
    range.shotAt = now;
    hitActor(impact, shot.direction);
    alertHumans(muzzle, range.end, impact);
    if (impact.dummy && range.dummyHealth > 0 && damage > 0)
    {
        const bool headshot = impact.dummyPart == &dummyHead;
        const int dealt = std::min(range.dummyHealth, damage * (headshot ? 2 : 1));
        range.dummyHealth -= dealt;
        ++range.hits;
        range.hitAt = now;
        range.damageNumbers[range.nextDamageNumber] = {range.end, dealt, damageNumberSeconds, headshot};
        range.nextDamageNumber = (range.nextDamageNumber + 1) % range.damageNumbers.size();
        if (range.dummyHealth == 0)
            range.dummyResetIn = practiceDummyResetSeconds;
    }
    return impact;
}

void UpdatePracticeDummy(PracticeRange& range, PistolEffects& effects, float dt)
{
    for (auto& number : range.damageNumbers)
        number.life = std::max(0.0f, number.life - dt);
    if (range.dummyHealth > 0)
        return;
    range.dummyResetIn = std::max(0.0f, range.dummyResetIn - dt);
    if (range.dummyResetIn > 0.0f)
        return;

    range.dummyHealth = practiceDummyMaxHealth;
    range.hitAt = -1.0;
    for (auto& decal : effects.decals)
        if (decal.active && !decal.block)
            decal.active = false;
}

void SpawnBulletDecal(const World& world, PistolEffects& effects, const ShotImpact& impact,
                      Vector3 point, Vector3 tangent, Vector3 bitangent, Color rim)
{
    BoundingBox bounds;
    if (impact.blockFace)
        bounds = DecalBlockBounds(world, *impact.blockFace);
    else if (impact.dummyPart)
        bounds = *impact.dummyPart;
    else
        return;

    const Vector3 normal = impact.normal;
    const float plane = std::max(Vector3DotProduct(bounds.min, normal), Vector3DotProduct(bounds.max, normal));
    const Vector3 center = Vector3Add(point, Vector3Scale(normal, plane - Vector3DotProduct(point, normal) + 0.0025f));
    auto& decal = effects.decals[effects.nextDecal];
    decal = {center, tangent, bitangent, {}, {}, rim, impact.blockFace, impact.block, true};
    ClipBulletDecal(decal, bounds);
    effects.nextDecal = (effects.nextDecal + 1) % effects.decals.size();
}

void SpawnPistolImpact(const World& world, PistolEffects& effects, const PistolSounds& sounds, const ShotImpact& impact,
                       Vector3 point, SpatialAudio& audio)
{
    if (!impact.Hit())
        return;

    const auto surface = impact.Surface();
    const auto& albedo = MaterialFor(impact.block).albedo;
    const Color color = impact.human ? Color{144, 134, 120, 255} :
        impact.zombie ? Color{111, 126, 76, 255} : impact.dummy ? GOLD : ColorFromNormalized(
        {std::sqrt(albedo[0]), std::sqrt(albedo[1]), std::sqrt(albedo[2]), 1.0f});
    const Vector3 normal = impact.normal;
    const Vector3 reference = std::abs(normal.y) > 0.9f ? Vector3{1, 0, 0} : Vector3{0, 1, 0};
    const Vector3 tangent = Vector3Normalize(Vector3CrossProduct(normal, reference));
    const Vector3 bitangent = Vector3CrossProduct(normal, tangent);
    const Color rim = impact.dummy ? Color{77, 38, 24, 255} : ColorBrightness(color, -0.49f);
    SpawnBulletDecal(world, effects, impact, point, tangent, bitangent, rim);
    for (int i = 0; i < 12; ++i)
    {
        const float angle = effects.RandomUnit() * 2.0f * PI;
        const Vector3 spread = Vector3Add(Vector3Scale(tangent, std::cos(angle)), Vector3Scale(bitangent, std::sin(angle)));
        const Vector3 direction = Vector3Normalize(Vector3Add(normal, Vector3Scale(spread, effects.RandomUnit() * 1.55f)));
        const float speed = (0.9f + effects.RandomUnit() * 2.7f) * (surface == ImpactSurface::Target ? 1.35f : 1.0f);
        const float duration = 0.23f + effects.RandomUnit() * 0.27f;
        effects.particles[effects.nextParticle] = {
            Vector3Add(point, Vector3Scale(normal, 0.035f)), Vector3Scale(direction, speed),
            ColorBrightness(color, effects.RandomUnit() * 0.33f - 0.10f),
            duration, duration, 0.028f + effects.RandomUnit() * 0.052f
        };
        effects.nextParticle = (effects.nextParticle + 1) % effects.particles.size();
    }

    const Sound sound = surface == ImpactSurface::Earth ? sounds.earthHit :
                        surface == ImpactSurface::Target ? sounds.targetHit : sounds.hardHit;
    audio.Play(sound, point, 0.75f, 1.0f, 10.0f, 45.0f);
}

void DrawPracticeDummy(const PracticeRange& range)
{
    const bool flash = range.hitAt >= 0.0 && GetTime() - range.hitAt < 0.18;
    const Color color = flash ? RED : range.dummyHealth == 0 ? Color{102, 79, 64, 255} : ORANGE;
    for (const auto& bounds : {dummyBody, dummyHead})
    {
        const auto extent = Vector3Subtract(bounds.max, bounds.min);
        DrawCubeV(Vector3Add(bounds.min, Vector3Scale(extent, 0.5f)), extent, color);
    }
    const auto plateExtent = Vector3Subtract(dummyPlate.max, dummyPlate.min);
    DrawCubeV(Vector3Add(dummyPlate.min, Vector3Scale(plateExtent, 0.5f)), plateExtent, DARKBROWN);
}

void BeginRigPart(Vector3 center, Vector3 up, Vector3 across)
{
    auto forward = Vector3CrossProduct(across, up);
    if (Vector3LengthSqr(forward) < 0.0001f)
        forward = Vector3Perpendicular(up);
    forward = Vector3Normalize(forward);
    const auto right = Vector3CrossProduct(up, forward);
    const Matrix transform{
        right.x, up.x, forward.x, center.x,
        right.y, up.y, forward.y, center.y,
        right.z, up.z, forward.z, center.z,
        0, 0, 0, 1
    };
    rlPushMatrix();
    rlMultMatrixf(MatrixToFloat(transform));
}

void DrawRigSegment(Vector3 start, Vector3 end, Vector3 across, float width, float depth, Color color)
{
    const auto delta = Vector3Subtract(start, end);
    const float length = Vector3Length(delta);
    if (length < 0.0001f)
        return;
    BeginRigPart(Vector3Lerp(start, end, 0.5f), Vector3Scale(delta, 1.0f / length), across);
    DrawCube({}, width, length + 0.028f, depth, color);
    rlPopMatrix();
}

enum class CharacterLook { Player, Ally, Guard, Shambler, Runner };

struct CharacterStyle
{
    CharacterLook look;
    Color skin, shirt, pants, hair, eyes, trim;
    float shoulders, waist, headWidth;
};

constexpr CharacterStyle playerLook{CharacterLook::Player, {169, 128, 102, 255}, {64, 92, 80, 255},
    {54, 62, 71, 255}, {60, 42, 33, 255}, {77, 101, 75, 255}, {142, 128, 96, 255}, 0.59f, 0.39f, 0.405f};
constexpr CharacterStyle allyLook{CharacterLook::Ally, {188, 145, 112, 255}, {54, 101, 150, 255},
    {58, 61, 68, 255}, {80, 55, 37, 255}, {82, 109, 126, 255}, {174, 173, 143, 255}, 0.56f, 0.37f, 0.39f};
constexpr CharacterStyle guardLook{CharacterLook::Guard, {157, 116, 93, 255}, {124, 63, 57, 255},
    {64, 54, 50, 255}, {55, 47, 44, 255}, {70, 64, 58, 255}, {109, 88, 72, 255}, 0.62f, 0.43f, 0.41f};
constexpr CharacterStyle shamblerLook{CharacterLook::Shambler, {105, 132, 76, 255}, {62, 103, 102, 255},
    {63, 58, 79, 255}, {48, 56, 36, 255}, {181, 199, 118, 255}, {116, 120, 84, 255}, 0.58f, 0.39f, 0.42f};
constexpr CharacterStyle runnerLook{CharacterLook::Runner, {133, 139, 97, 255}, {125, 68, 63, 255},
    {74, 58, 63, 255}, {64, 59, 42, 255}, {222, 166, 92, 255}, {174, 133, 92, 255}, 0.52f, 0.34f, 0.36f};

void DrawCharacterFace(const CharacterStyle& style, Color skin)
{
    const bool undead = style.look == CharacterLook::Shambler || style.look == CharacterLook::Runner;
    const float width = style.headWidth;
    const auto shadow = ColorBrightness(skin, -0.18f);
    const auto highlight = ColorBrightness(skin, 0.16f);
    DrawCube({0, 0.026f, -0.012f}, width, 0.31f, 0.35f, skin);
    DrawCube({0, -0.133f, 0.017f}, width * 0.82f, 0.15f, 0.29f, shadow);
    DrawCube({0, -0.146f, 0.149f}, width * 0.68f, 0.11f, 0.049f, skin);
    for (float side : {-1.0f, 1.0f})
    {
        const float x = side * width * 0.24f;
        DrawCube({side * width * 0.51f, -0.023f, -0.023f}, 0.045f, 0.088f, 0.077f, shadow);
        DrawCube({x, 0.018f, 0.169f}, 0.105f, 0.066f, 0.025f, undead ? style.hair : shadow);
        if (!undead)
            DrawCube({x, 0.018f, 0.185f}, 0.080f, 0.036f, 0.010f, {216, 210, 185, 255});
        DrawCube({x + side * 0.008f, 0.016f, 0.193f}, undead ? 0.059f : 0.030f, 0.038f, 0.012f, style.eyes);
        DrawCube({x, 0.064f + side * (undead ? 0.009f : 0.003f), 0.183f},
                 0.106f, 0.025f, 0.027f, style.hair);
        DrawCube({side * width * 0.31f, -0.067f, 0.168f}, 0.064f, 0.053f, 0.022f, shadow);
    }
    DrawCube({0, -0.023f, 0.194f}, 0.052f, 0.079f, 0.055f, highlight);
    DrawCube({0, -0.062f, 0.207f}, 0.068f, 0.032f, 0.058f, skin);
    DrawCube({0.005f, -0.119f, 0.178f}, undead ? 0.142f : 0.102f, undead ? 0.048f : 0.018f, 0.018f, style.hair);
    if (undead)
        DrawCube({-0.027f, -0.111f, 0.191f}, 0.056f, 0.016f, 0.013f, {173, 168, 124, 255});

    switch (style.look)
    {
    case CharacterLook::Guard:
        DrawCube({0, 0.169f, -0.019f}, width + 0.039f, 0.115f, 0.386f, style.hair);
        DrawCube({0, 0.126f, 0.152f}, width + 0.063f, 0.035f, 0.185f, ColorBrightness(style.hair, -0.26f));
        DrawCube({0, 0.173f, 0.179f}, 0.062f, 0.048f, 0.022f, style.trim);
        break;
    case CharacterLook::Runner:
        DrawCube({-0.027f, 0.175f, -0.057f}, width * 0.66f, 0.077f, 0.23f, style.hair);
        DrawCube({0.102f, -0.020f, 0.185f}, 0.049f, 0.083f, 0.013f, shadow);
        break;
    case CharacterLook::Shambler:
        DrawCube({0.02f, 0.177f, -0.031f}, width * 0.85f, 0.082f, 0.33f, style.hair);
        DrawCube({-0.092f, 0.119f, 0.150f}, 0.112f, 0.076f, 0.065f, shadow);
        break;
    default:
        DrawCube({0, 0.176f, -0.018f}, width + 0.018f, 0.094f, 0.374f, style.hair);
        DrawCube({0, 0.087f, -0.171f}, width + 0.015f, 0.147f, 0.083f, style.hair);
        DrawCube({0.075f, 0.121f, 0.159f}, width * 0.55f, 0.083f, 0.075f, style.hair);
        DrawCube({0.139f, 0.074f, 0.146f}, 0.069f, 0.076f, 0.065f, style.hair);
        if (style.look == CharacterLook::Ally)
            DrawCube({-0.086f, 0.151f, 0.144f}, 0.138f, 0.041f, 0.083f, ColorBrightness(style.hair, 0.16f));
        break;
    }
}

void DrawCharacterTorso(const CharacterStyle& style, Color skin)
{
    const auto seam = ColorBrightness(style.shirt, -0.27f);
    DrawCube({0, 0.075f, 0}, style.shoulders * 0.87f, 0.37f, 0.303f, style.shirt);
    DrawCube({0, 0.192f, 0}, style.shoulders, 0.124f, 0.290f, ColorBrightness(style.shirt, 0.08f));
    DrawCube({0, -0.171f, -0.006f}, style.waist, 0.24f, 0.267f, style.shirt);
    DrawCube({0, -0.244f, 0}, style.waist + 0.036f, 0.055f, 0.279f, ColorBrightness(style.pants, -0.18f));
    DrawCube({0, 0.271f, 0.014f}, 0.161f, 0.123f, 0.156f, skin);

    if (style.look == CharacterLook::Guard)
    {
        DrawCube({0, 0.05f, 0.16f}, style.waist + 0.028f, 0.335f, 0.055f, seam);
        for (float x : {-0.124f, 0.124f})
        {
            DrawCube({x, 0.121f, 0.196f}, 0.070f, 0.215f, 0.037f, style.trim);
            DrawCube({x, -0.065f, 0.207f}, 0.116f, 0.115f, 0.062f, ColorBrightness(seam, -0.12f));
        }
    }
    else if (style.look == CharacterLook::Player || style.look == CharacterLook::Ally)
    {
        DrawCube({0, 0.007f, 0.155f}, 0.031f, 0.409f, 0.023f, seam);
        DrawCube({0, 0.12f, 0.172f}, 0.028f, 0.049f, 0.021f, style.trim);
        for (float x : {-0.104f, 0.104f})
        {
            DrawCube({x, 0.066f, 0.157f}, 0.117f, 0.113f, 0.036f, ColorBrightness(style.shirt, -0.12f));
            DrawCube({x, 0.113f, 0.179f}, 0.125f, 0.035f, 0.026f, ColorBrightness(style.shirt, 0.12f));
        }
        DrawCube({0, -0.244f, 0.148f}, 0.078f, 0.052f, 0.031f, style.trim);
        if (style.look == CharacterLook::Ally)
            DrawCube({-0.107f, 0.075f, 0.182f}, 0.045f, 0.043f, 0.012f, style.trim);
    }
    else
    {
        DrawCube({-0.103f, 0.085f, 0.153f}, 0.117f, 0.155f, 0.024f, seam);
        DrawCube({0.115f, -0.034f, 0.15f}, 0.082f, 0.118f, 0.027f, style.trim);
        DrawCube({0.081f, -0.225f, 0.12f}, 0.108f, 0.128f, 0.071f, seam);
        if (style.look == CharacterLook::Runner)
            for (int i = 0; i < 4; ++i)
                DrawCube({-0.11f + i * 0.031f, 0.172f - i * 0.036f, 0.176f}, 0.041f, 0.044f, 0.019f, style.trim);
    }
}

void DrawHumanoid(const HumanoidPose& pose, const CharacterStyle& style, bool hurt = false,
                  bool drawArms = true, bool reverseHeading = false, std::optional<Vector3> headUp = std::nullopt)
{
    constexpr Color shoe{44, 46, 49, 255};
    const Color skin = hurt ? Color{179, 106, 83, 255} : style.skin;
    const auto pelvis = Vector3Lerp(pose[leftHip], pose[rightHip], 0.5f);
    const auto shoulders = Vector3Lerp(pose[leftShoulder], pose[rightShoulder], 0.5f);
    const auto up = Vector3Normalize(Vector3Subtract(shoulders, pelvis));
    const auto across = Vector3Scale(Vector3Normalize(Vector3Subtract(pose[rightShoulder], pose[leftShoulder])),
                                    reverseHeading ? -1.0f : 1.0f);
    const auto drawLimb = [&](ZombieJoint root, ZombieJoint end, float width, float depth, Color color) {
        DrawRigSegment(pose[root], pose[end], across, width, depth, color);
    };

    BeginRigPart(Vector3Lerp(pelvis, shoulders, 0.5f), up, across);
    DrawCharacterTorso(style, skin);
    rlPopMatrix();
    BeginRigPart(pose[head], headUp.value_or(up), across);
    DrawCharacterFace(style, skin);
    rlPopMatrix();

    if (drawArms)
    {
        drawLimb(leftShoulder, leftElbow, 0.17f, 0.185f, style.shirt);
        drawLimb(rightShoulder, rightElbow, 0.17f, 0.185f, style.shirt);
        drawLimb(leftElbow, leftHand, 0.135f, 0.15f, skin);
        drawLimb(rightElbow, rightHand, 0.135f, 0.15f, skin);
    }
    drawLimb(leftHip, leftKnee, style.waist * 0.56f, 0.23f, style.pants);
    drawLimb(rightHip, rightKnee, style.waist * 0.56f, 0.23f, style.pants);
    drawLimb(leftKnee, leftFoot, style.waist * 0.48f, 0.20f, ColorBrightness(style.pants, -0.08f));
    drawLimb(rightKnee, rightFoot, style.waist * 0.48f, 0.20f, ColorBrightness(style.pants, -0.08f));
    for (const auto& [knee, foot] : {std::pair{leftKnee, leftFoot}, std::pair{rightKnee, rightFoot}})
    {
        BeginRigPart(pose[foot], Vector3Normalize(Vector3Subtract(pose[knee], pose[foot])), across);
        DrawCube({0, -0.022f, 0.024f}, 0.21f, 0.122f, 0.258f, shoe);
        DrawCube({0, -0.080f, 0.043f}, 0.222f, 0.032f, 0.288f, ColorBrightness(shoe, -0.28f));
        DrawCube({0, -0.025f, 0.111f}, 0.196f, 0.082f, 0.124f, ColorBrightness(shoe, 0.10f));
        rlPopMatrix();
    }
}

void DrawZombie(const Zombie& zombie)
{
    if (zombie.health == 0 && !zombie.ragdoll)
        return;
    DrawHumanoid(zombie.ragdoll ? zombie.ragdoll->joints : AnimatedZombiePose(zombie),
                 zombie.kind == ZombieKind::Runner ? runnerLook : shamblerLook, zombie.health > 0 && zombie.stun > 0.22f);
}

HumanoidPose AnimatedHumanPose(const HumanNpc& human, const HeldItemPose& pistolPose)
{
    const Vector3 forward = Vector3Normalize({human.facing.x, 0, human.facing.z});
    const Vector3 right{forward.z, 0, -forward.x};
    const auto at = [&](float x, float y, float z) {
        return Vector3Add(Vector3Add(human.feet, {0, y, 0}),
                          Vector3Add(Vector3Scale(right, x), Vector3Scale(forward, z)));
    };
    const float step = std::cos(human.stride) * human.gait;
    const float lift = std::sin(human.stride) * human.gait;
    const float reach = Lerp(0.25f, 0.49f, human.run);
    const float kneeLift = Lerp(0.13f, 0.29f, human.run);
    const float lean = human.gait * Lerp(0.06f, 0.22f, human.run);
    const float bob = std::cos(human.stride * 2.0f) * human.gait * Lerp(0.02f, 0.043f, human.run);
    HumanoidPose pose{};
    pose[leftHip] = at(-0.13f, 0.77f + bob, 0);
    pose[rightHip] = at(0.13f, 0.77f + bob, 0);
    pose[leftShoulder] = at(-0.29f, 1.26f + bob, lean - step * 0.044f);
    pose[rightShoulder] = at(0.29f, 1.26f + bob, lean + step * 0.044f);
    pose[head] = at(0.0f, 1.55f + bob, 0.01f + lean);
    pose[leftKnee] = at(-0.14f, 0.43f + std::max(0.0f, lift) * kneeLift * 0.55f, -step * reach * 0.53f);
    pose[rightKnee] = at(0.14f, 0.43f + std::max(0.0f, -lift) * kneeLift * 0.55f, step * reach * 0.53f);
    pose[leftFoot] = at(-0.14f, 0.11f + std::max(0.0f, lift) * kneeLift, -step * reach);
    pose[rightFoot] = at(0.14f, 0.11f + std::max(0.0f, -lift) * kneeLift, step * reach);
    pose[leftElbow] = at(-0.30f, 1.02f + step * 0.06f, -step * 0.13f);
    pose[leftHand] = at(-0.31f, Lerp(0.79f, 0.97f, human.run) + step * Lerp(0.042f, 0.16f, human.run),
                        0.08f - step * Lerp(0.16f, 0.32f, human.run));
    pose[rightHand] = Vector3Add(pistolPose.position, Vector3Add(Vector3Scale(forward, -0.10f), {0, -0.09f, 0}));
    pose[rightElbow] = Vector3Add(Vector3Lerp(pose[rightShoulder], pose[rightHand], 0.52f), {0, -0.13f, 0});
    if (human.aiming)
    {
        pose[leftHand] = Vector3Subtract(pose[rightHand], Vector3Scale(right, 0.09f));
        pose[leftElbow] = Vector3Add(Vector3Lerp(pose[leftShoulder], pose[leftHand], 0.52f), {0, -0.12f, 0});
    }
    return pose;
}

void DrawHumanNpc(const HumanNpc& human, const VoxelItemModels& models, const RasterRenderBackend& raster,
                  const ItemDef& pistol, Camera3D view, double now)
{
    const auto& style = human.disposition == HumanDisposition::Hostile ? guardLook : allyLook;
    if (human.ragdoll)
    {
        DrawHumanoid(human.ragdoll->joints, style);
        return;
    }
    if (human.health == 0)
        return;
    const auto pistolPose = HumanPistolPose(human);
    auto pose = AnimatedHumanPose(human, pistolPose);
    const float slideTravel = human.reloadProgress ? PistolReloadSlideTravel(*human.reloadProgress, true) :
                              human.rounds == 0 ? pistolSlideTravel : 0.0f;
    if (human.reloadProgress && pistol.magazineGrip)
    {
        const float progress = *human.reloadProgress;
        const float reach = AnimationEase(std::min(progress / 0.15f, (1.0f - progress) / 0.09f));
        const auto magazine = Vector3Add(*pistol.magazineGrip, MagazineOffset(progress));
        const Vector3 slide{1.0f - slideTravel, 10.35f, 5.25f};
        const float handoff = AnimationEase((progress - magazineSeatProgress) / (reloadSlidePullProgress - magazineSeatProgress));
        const auto support = models.Attachment(pistol.id, pistolPose, Vector3Lerp(magazine, slide, handoff));
        pose[leftHand] = Vector3Lerp(pose[leftHand], support, reach);
        pose[leftElbow] = Vector3Add(Vector3Lerp(pose[leftShoulder], pose[leftHand], 0.52f), {0, -0.12f, 0});
    }
    DrawHumanoid(pose, style, human.hurt > 0.04f);
    rlDrawRenderBatchActive();
    models.Draw(pistol.id, raster.ItemMaterial(false), pistolPose, false, human.reloadProgress, slideTravel);
    if (human.firedAt >= 0.0 && now - human.firedAt < 0.075)
    {
        DrawLine3D(human.shotStart, human.shotEnd, ORANGE);
        DrawMuzzleFlash(models.Attachment(pistol.id, pistolPose, *pistol.muzzle), view, human.firedAt, now);
    }
}

struct BandagePose
{
    Matrix transform;
    float coverage;
    float wrapping;
    Vector3 roll;
    Vector3 rightHand;
};

BandagePose GetBandagePose(Camera3D eye, float progress, bool thirdPerson)
{
    const auto [origin, right, up, forward, lookPitch] = GetPlayerArmsFrame(eye, thirdPerson);
    const float lift = AnimationEase(std::min(progress / 0.17f, (1.0f - progress) / 0.13f));
    const float chestOffset = thirdPerson ? -0.33f : -0.19f;
    const auto center = Vector3Add(origin, Vector3Add(Vector3Scale(forward, thirdPerson ? 0.48f : 0.88f),
                                                           Vector3Scale(up, chestOffset - (1.0f - lift) * 0.27f)));
    const Matrix transform{
        right.x, up.x, -forward.x, center.x,
        right.y, up.y, -forward.y, center.y,
        right.z, up.z, -forward.z, center.z,
        0, 0, 0, 1
    };
    const float wrapping = AnimationEase((progress - 0.17f) / 0.62f);
    const float angle = wrapping * 4.0f * PI + 0.60f;
    const float edge = Lerp(0.13f, -0.15f, wrapping);
    const float tuck = AnimationEase((progress - 0.79f) / 0.12f);
    const Vector3 roll{edge, 0.115f * std::cos(angle), 0.119f * std::sin(angle)};
    const Vector3 hand = Vector3Lerp(Vector3Add(roll, {0.08f, 0.013f, 0.015f}), {-0.14f, 0.085f, 0.025f}, tuck);
    return {transform, wrapping, progress, roll, hand};
}

void DrawBandageCloth(const BandagePose& bandage)
{
    constexpr Color cloth{224, 217, 192, 255};
    constexpr Color clothEdge{188, 179, 154, 255};
    rlPushMatrix();
    rlMultMatrixf(MatrixToFloat(bandage.transform));
    if (bandage.coverage > 0.02f)
    {
        const float width = 0.27f * bandage.coverage;
        DrawCube({0.13f - width * 0.5f, 0, 0}, width, 0.135f, 0.130f, cloth);
        for (float edge = 0.13f; edge > 0.13f - width; edge -= 0.063f)
            DrawCube({edge, 0, 0}, 0.009f, 0.139f, 0.136f, clothEdge);
    }
    if (bandage.wrapping < 0.86f)
    {
        const auto stripEnd = Vector3Add(bandage.roll, {-0.026f, 0, 0});
        DrawRigSegment({bandage.roll.x, 0.04f, 0}, stripEnd, {1, 0, 0}, 0.037f, 0.012f, clothEdge);
        const float radius = Lerp(0.052f, 0.031f, bandage.coverage);
        DrawCylinderEx(stripEnd, Vector3Add(bandage.roll, {0.034f, 0, 0}), radius, radius, 8, cloth);
    }
    rlPopMatrix();
}

constexpr Color playerCuff{48, 68, 60, 255};

HumanoidPose PlayerBodyPose(const Player& player, Camera3D eye, const PlayerAnimation& animation)
{
    const auto look = Vector3Normalize(Vector3Subtract(eye.target, eye.position));
    const auto forward = Vector3Normalize({look.x, 0, look.z});
    const Vector3 right{-forward.z, 0, forward.x};
    const auto feet = player.flying ? Vector3Subtract(eye.position, eyeOffset) : player.feet;
    const auto at = [&](float x, float y, float z) {
        return Vector3Add(Vector3Add(feet, {0, y, 0}),
            Vector3Add(Vector3Scale(right, x), Vector3Scale(forward, z)));
    };
    const float walk = animation.movement * (1.0f - animation.air) * (1.0f - animation.swim);
    const float sway = -std::cos(animation.stride) * walk;
    const float leftLift = std::max(0.0f, std::sin(animation.stride)) * walk;
    const float rightLift = std::max(0.0f, -std::sin(animation.stride)) * walk;
    const float running = animation.run * walk;
    const float floatPose = std::max(animation.swim, animation.fly * 0.48f);
    const float hip = playerWaistHeight + std::cos(animation.stride * 2.0f) * walk * Lerp(0.028f, 0.055f, animation.run) -
                      running * 0.072f - floatPose * 0.24f;
    const float shoulder = hip + 0.49f - floatPose * 0.09f + std::sin(animation.time * 2.4f) * 0.013f;
    const float lean = floatPose * 0.28f + walk * 0.07f + running * 0.19f;
    const float lift = animation.air * 0.14f + floatPose * 0.20f;
    const float kick = std::sin(animation.time * 10.0f) * animation.swim * 0.19f;
    HumanoidPose pose{};
    pose[leftHip] = at(-0.14f, hip, -floatPose * 0.16f);
    pose[rightHip] = at(0.14f, hip, -floatPose * 0.16f);
    const auto pelvis = Vector3Lerp(pose[leftHip], pose[rightHip], 0.5f);
    const float torsoPitch = PlayerTorsoPitch(std::asin(std::clamp(look.y, -1.0f, 1.0f)));
    const auto upperBody = [&](Vector3 joint) {
        return Vector3Add(pelvis, Vector3RotateByAxisAngle(Vector3Subtract(joint, pelvis), right, torsoPitch));
    };
    pose[leftShoulder] = upperBody(at(-0.29f, shoulder, lean - sway * 0.046f));
    pose[rightShoulder] = upperBody(at(0.29f, shoulder, lean + sway * 0.046f));
    pose[head] = upperBody(at(0, shoulder + 0.28f, lean));
    const float stepHeight = Lerp(0.16f, 0.32f, animation.run);
    const float footReach = Lerp(0.38f, 0.54f, animation.run);
    pose[leftKnee] = at(-0.14f, 0.45f + lift + leftLift * 0.15f, sway * 0.24f - floatPose * 0.28f + animation.air * 0.16f);
    pose[rightKnee] = at(0.14f, 0.45f + lift * 0.62f + rightLift * 0.15f, -sway * 0.24f - floatPose * 0.28f + animation.air * 0.06f);
    pose[leftFoot] = at(-0.14f, 0.105f + lift + leftLift * stepHeight + kick, sway * footReach - floatPose * 0.51f);
    pose[rightFoot] = at(0.14f, 0.105f + lift * 0.70f + rightLift * stepHeight - kick, -sway * footReach - floatPose * 0.51f);
    return pose;
}

Vector3 BendPlayerElbow(Vector3 shoulder, Vector3 hand, Vector3 bend, float armLength)
{
    const auto span = Vector3Subtract(hand, shoulder);
    const float length = Vector3Length(span);
    const auto direction = Vector3Normalize(span);
    const auto normal = Vector3Normalize(Vector3Subtract(bend, Vector3Scale(direction, Vector3DotProduct(direction, bend))));
    const float reach = std::sqrt(std::max(0.0f, armLength * armLength - 0.25f * length * length));
    return Vector3Add(Vector3Lerp(shoulder, hand, 0.5f), Vector3Scale(normal, reach));
}

void PosePlayerArms(HumanoidPose& pose, Camera3D eye, const PlayerAnimation& animation, bool thirdPerson,
                    const VoxelItemModels& models, const ItemDef* item, const HeldItemPose& held,
                    float aim, std::optional<float> reload, std::optional<float> clearing,
                    std::optional<float> cycle, float slideTravel,
                    const std::optional<BandagePose>& bandage)
{
    const auto [origin, right, up, forward, lookPitch] = GetPlayerArmsFrame(eye, thirdPerson);
    const auto at = [&](float x, float y, float z) {
        return Vector3Add(origin, Vector3Add(Vector3Scale(right, x),
            Vector3Add(Vector3Scale(up, y), Vector3Scale(forward, z))));
    };
    if (!thirdPerson)
    {
        pose[leftShoulder] = at(-0.34f, -0.33f, 0.38f);
        pose[rightShoulder] = at(0.34f, -0.33f, 0.38f);
    }

    const float step = -std::cos(animation.stride) * animation.movement * (1.0f - animation.air);
    const float stroke = std::sin(animation.time * 8.0f) * animation.swim;
    const float swing = std::sin(animation.swing * PI);
    const float idleHeight = (thirdPerson ? -0.94f : -0.27f) + animation.run * (thirdPerson ? 0.20f : 0.055f);
    const float idleDepth = thirdPerson ? 0.14f : 0.76f;
    const float armSwing = thirdPerson ? Lerp(0.22f, 0.37f, animation.run) : Lerp(0.06f, 0.18f, animation.run);
    pose[leftHand] = at(-0.27f, idleHeight + step * 0.025f, idleDepth - step * armSwing + stroke * 0.16f);
    pose[rightHand] = at(0.27f - swing * 0.06f, idleHeight - step * 0.025f + swing * 0.08f,
                        idleDepth + step * armSwing + swing * 0.26f - stroke * 0.16f);
    if (bandage)
    {
        pose[leftElbow] = Vector3Transform({-0.24f, 0, 0}, bandage->transform);
        pose[leftHand] = Vector3Transform({0.18f, 0, 0}, bandage->transform);
        pose[rightHand] = Vector3Transform(bandage->rightHand, bandage->transform);
    }
    else if (item)
    {
        const auto grip = models.PlayerGrip(*item, held);
        pose[rightHand] = Vector3Add(grip, Vector3Add(Vector3Scale(up, -0.016f), Vector3Scale(right, 0.018f)));
        if (item->supportGrip)
        {
            const float run = AnimationEase(animation.run);
            const float pump = -step * run;
            const float restHeight = thirdPerson ? Lerp(-0.99f, -0.84f, run) : Lerp(-0.54f, -0.43f, run);
            const auto rest = at(-0.32f, restHeight + pump * (thirdPerson ? 0.15f : 0.14f),
                                 (thirdPerson ? 0.06f : 0.54f) - step * Lerp(0.095f, 0.21f, run));
            const auto brace = Vector3Add(models.Attachment(item->id, held, *item->supportGrip),
                                          Vector3Add(Vector3Scale(right, -0.038f), Vector3Scale(up, -0.008f)));
            pose[leftHand] = Vector3Lerp(rest, brace, PistolSupportAmount(animation, aim));
        }
        if (reload && item->magazineGrip)
        {
            const auto magazine = Vector3Add(*item->magazineGrip, MagazineOffset(*reload));
            const float swap = std::clamp((*reload - magazineEjectEnd) / (magazineInsertStart - magazineEjectEnd), 0.0f, 1.0f);
            const float dip = std::sin(swap * PI) * 0.065f;
            const auto gripTarget = Vector3Add(models.Attachment(item->id, held, magazine),
                                               Vector3Add(Vector3Scale(right, -0.041f), Vector3Scale(up, -0.013f - dip)));
            const float reach = AnimationEase(std::min(*reload / 0.15f, (1.0f - *reload) / 0.22f));
            pose[leftHand] = Vector3Lerp(pose[leftHand], gripTarget, reach);
        }
        if (reload && item->slide)
        {
            const float reach = AnimationEase((*reload - magazineSeatProgress) / (reloadSlidePullProgress - magazineSeatProgress)) *
                                AnimationEase((1.0f - *reload) / (1.0f - reloadSlideCloseProgress));
            const float push = AnimationEase((*reload - reloadSlidePushProgress) / (reloadSlideCloseProgress - reloadSlidePushProgress));
            const auto palm = models.Attachment(item->id, held, {1.0f - slideTravel + push * 0.45f, 10.35f - push * 0.30f, 5.25f});
            pose[leftHand] = Vector3Lerp(pose[leftHand], palm, reach);
        }
        if (cycle && item->slide)
        {
            const float reach = AnimationEase((*cycle - 0.04f) / (cycleSlidePullProgress - 0.04f));
            const float withdraw = AnimationEase((*cycle - cycleSlideReleaseProgress) / 0.09f);
            const float returnToGrip = AnimationEase((*cycle - cycleSlideStopProgress) / (1.0f - cycleSlideStopProgress));
            // The hand peels away from the rear position while the slide springs forward independently.
            const float handTravel = *cycle < cycleSlideReleaseProgress ? slideTravel : cycleSlideRearTravel;
            const auto grip = models.Attachment(item->id, held, {3.35f - handTravel, 10.6f, 5.5f});
            const auto release = Vector3Add(grip, Vector3Scale(Vector3Add(Vector3Scale(right, -0.11f),
                                                                          Vector3Scale(up, 0.085f)), withdraw));
            pose[leftHand] = Vector3Lerp(pose[leftHand], release, reach * (1.0f - returnToGrip));
        }
        if (clearing && item->slide)
        {
            const float reach = AnimationEase((*clearing - 0.07f) / 0.13f) *
                                AnimationEase(1.0f - (*clearing - clearSlideReleaseProgress) / 0.09f);
            const auto slideGrip = models.Attachment(item->id, held, {3.5f - slideTravel, 9.3f, 6.3f});
            pose[leftHand] = Vector3Lerp(pose[leftHand], Vector3Add(slideGrip, Vector3Scale(right, -0.037f)), reach);
        }
    }
    const float armLength = thirdPerson ? 0.32f : 0.28f;
    const auto elbowBend = thirdPerson ? Vector3Negate(up) :
        Vector3Add(Vector3Scale(up, -0.12f), Vector3Scale(forward, 0.50f));
    if (!bandage)
        pose[leftElbow] = BendPlayerElbow(pose[leftShoulder], pose[leftHand], Vector3Add(elbowBend, Vector3Scale(right, -0.55f)), armLength);
    const auto rightBend = Vector3Add(elbowBend, Vector3Scale(right, 0.60f + held.magazineTurn * 0.75f));
    pose[rightElbow] = BendPlayerElbow(pose[rightShoulder], pose[rightHand], rightBend, armLength);
}

void DrawPlayerArms(const HumanoidPose& pose, bool wrapping, float magazineTurn)
{
    const auto across = Vector3Normalize(Vector3Subtract(pose[rightShoulder], pose[leftShoulder]));
    for (const auto [shoulder, elbow, hand] :
         {std::array{leftShoulder, leftElbow, leftHand}, std::array{rightShoulder, rightElbow, rightHand}})
    {
        const auto cuff = Vector3Lerp(pose[elbow], pose[hand], wrapping && shoulder == leftShoulder ? 0.23f : 0.46f);
        const auto wrist = Vector3Lerp(cuff, pose[hand], 0.82f);
        const auto forearm = Vector3Normalize(Vector3Subtract(pose[elbow], pose[hand]));
        const auto gripAcross = shoulder == rightShoulder ?
            Vector3RotateByAxisAngle(across, forearm, -magazineTurn * 0.50f) : across;
        DrawRigSegment(pose[shoulder], Vector3Lerp(pose[shoulder], pose[elbow], 0.40f), across, 0.187f, 0.171f,
                       ColorBrightness(playerLook.shirt, 0.08f));
        DrawRigSegment(Vector3Lerp(pose[shoulder], pose[elbow], 0.39f), pose[elbow], across, 0.167f, 0.150f, playerLook.shirt);
        DrawRigSegment(pose[elbow], cuff, gripAcross, 0.144f, 0.133f, playerCuff);
        DrawRigSegment(cuff, wrist, gripAcross, 0.112f, 0.104f, playerLook.skin);
        BeginRigPart(pose[hand], forearm, gripAcross);
        DrawCube({}, 0.109f, 0.118f, 0.106f, playerLook.skin);
        DrawCube({shoulder == leftShoulder ? 0.044f : -0.044f, 0.013f, 0.012f},
                 0.045f, 0.073f, 0.065f, {155, 112, 89, 255});
        rlPopMatrix();
    }
}

void PlayHumanShot(const World& world, const ShotSounds& sounds, const HumanNpc& human, SpatialAudio& audio,
                   PistolEffects& effects)
{
    const auto sound = SelectShotSound(world, human.shotStart, sounds);
    PlayPistolShot(sound, effects, 0.70f, &audio, human.shotStart);
}

void PlayBodyFall(Sound sound, std::optional<HumanoidRagdoll>& ragdoll, SpatialAudio& audio,
                  const PlayerSounds& sounds, PlayerAnimation& animation)
{
    if (!ragdoll || !ragdoll->landing)
        return;
    const auto impact = *std::exchange(ragdoll->landing, std::nullopt);
    const float weight = std::clamp(impact.speed / 4.0f, 0.0f, 1.0f);
    PlayLandingLayers(sounds, animation, sound, impact.material, weight, true, [&](Sound clip, float volume, float pitch) {
        audio.Play(clip, impact.position, volume, pitch, 7.0f, 26.0f);
    });
}

std::optional<Vector2> ProjectVisibleHudPoint(const World& world, Camera3D camera, Vector3 point,
                                             int width, int height, float range)
{
    const Vector3 forward = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    const Vector3 offset = Vector3Subtract(point, camera.position);
    const float distance = Vector3Length(offset);
    if (distance > range || Vector3DotProduct(forward, offset) < 0.1f)
        return std::nullopt;
    const Vector2 screen = GetWorldToScreenEx(point, camera, width, height);
    if (screen.x <= 0.0f || screen.x >= width || screen.y <= 0.0f || screen.y >= height ||
        RaycastBlocks(world, {camera.position, Vector3Scale(offset, 1.0f / distance)}, distance))
        return std::nullopt;
    return screen;
}

void DrawZombieHealth(const World& world, const Zombie& zombie, Camera3D camera, int width, int height)
{
    if (zombie.health == 0)
        return;
    const auto screen = ProjectVisibleHudPoint(world, camera, Vector3Add(zombie.feet, {0, 2.0f, 0}), width, height, 28.0f);
    if (!screen)
        return;
    const int x = static_cast<int>(screen->x) - 31;
    const int y = static_cast<int>(screen->y);
    DrawRectangle(x, y, 62, 8, Fade(BLACK, 0.82f));
    DrawRectangle(x + 2, y + 2, zombie.health * 58 / TraitsFor(zombie.kind).health, 4, {179, 86, 74, 255});
}

void DrawHumanStatus(const World& world, const HumanNpc& human, Camera3D camera, int width, int height)
{
    if (human.health == 0)
        return;
    const auto screen = ProjectVisibleHudPoint(world, camera, Vector3Add(human.feet, {0, 2.12f, 0}), width, height, 22.0f);
    if (!screen)
        return;
    const bool friendly = human.disposition == HumanDisposition::Friendly;
    const char* status = human.reloadProgress ? " - reloading" :
                         human.rounds > 0 ? "" : human.reserveRounds > 0 ? " - seeking cover" : " - out of ammo";
    const char* label = TextFormat("%s%s", friendly ? "Friendly" : "Hostile", status);
    const int x = static_cast<int>(screen->x);
    const int y = static_cast<int>(screen->y);
    const int left = x - MeasureText(label, 14) / 2;
    DrawText(label, left + 1, y + 1, 14, BLACK);
    DrawText(label, left, y, 14, friendly ? Color{161, 219, 147, 255} : Color{242, 149, 126, 255});
    if (!friendly)
    {
        DrawRectangle(x - 31, y + 17, 62, 7, Fade(BLACK, 0.82f));
        DrawRectangle(x - 29, y + 19, human.health * 58 / humanMaxHealth, 3, {196, 86, 71, 255});
    }
}

void DrawZombieSpawner(const ZombieSpawner& spawner, const ZombieGroup& zombies)
{
    const auto center = Vector3Add(zombieSpawnerCenter, {0, 0.025f, 0});
    const Color color = spawner.wave > 0 && LivingWaveZombies(zombies) == 0 ? ORANGE : PURPLE;
    DrawCircle3D(center, 6.0f, {1, 0, 0}, 90.0f, color);
    DrawCircle3D(center, 0.9f, {1, 0, 0}, 90.0f, color);
    DrawCubeWires(Vector3Add(center, {0, 0.65f, 0}), 0.75f, 0.75f, 0.75f, color);
}

void DrawZombieSpawnerHud(const World& world, const ZombieSpawner& spawner, const ZombieGroup& zombies,
                         Camera3D camera, int width, int height)
{
    const auto screen = ProjectVisibleHudPoint(world, camera, Vector3Add(zombieSpawnerCenter, {0, 1.65f, 0}),
                                               width, height, 43.0f);
    if (!screen)
        return;
    const int living = LivingWaveZombies(zombies);
    const char* label = spawner.wave == 0 ? "Zombie spawner - approach to start" :
        living > 0 ? TextFormat("Wave %d - %d left", spawner.wave, living) :
        TextFormat("Next wave in %.1fs", spawner.nextWaveIn);
    const int x = static_cast<int>(screen->x) - MeasureText(label, 15) / 2;
    const int y = static_cast<int>(screen->y);
    DrawText(label, x + 1, y + 1, 15, BLACK);
    DrawText(label, x, y, 15, RAYWHITE);
}

void DrawPracticeDummyHud(const World& world, const PracticeRange& range, Camera3D camera, int width, int height)
{
    const auto project = [&](Vector3 point) { return ProjectVisibleHudPoint(world, camera, point, width, height, 42.0f); };
    const auto drawLabel = [](const char* label, int x, int y, int size, Color color) {
        const int left = x - MeasureText(label, size) / 2;
        DrawText(label, left + 1, y + 1, size, Fade(BLACK, color.a / 255.0f));
        DrawText(label, left, y, size, color);
    };
    if (const auto screen = project({58.5f, dummyHead.max.y + 0.37f, 51.5f}))
    {
        const int x = static_cast<int>(screen->x);
        const int y = static_cast<int>(screen->y);
        const int fill = range.dummyHealth * 86 / practiceDummyMaxHealth;
        DrawRectangle(x - 45, y, 90, 8, Fade(BLACK, 0.82f));
        DrawRectangle(x - 43, y + 2, fill, 4, {164, 197, 113, 255});
        const char* label = range.dummyHealth > 0 ? TextFormat("%d / %d", range.dummyHealth, practiceDummyMaxHealth) :
            TextFormat("Reset in %ds", static_cast<int>(std::ceil(range.dummyResetIn)));
        drawLabel(label, x, y - 17, 14, RAYWHITE);
    }
    for (std::size_t i = 0; i < range.damageNumbers.size(); ++i)
    {
        const auto& number = range.damageNumbers[i];
        if (number.life <= 0.0f)
            continue;
        const float rise = 1.0f - number.life / damageNumberSeconds;
        if (const auto screen = project(Vector3Add(number.point, {0, 0.16f + rise * 0.67f, 0})))
        {
            const int drift = static_cast<int>(rise * (i % 2 == 0 ? 18.0f : -18.0f));
            const auto color = Fade(number.headshot ? Color{239, 183, 100, 255} : RAYWHITE,
                                    std::min(1.0f, number.life / 0.29f));
            drawLabel(TextFormat("-%d", number.damage), static_cast<int>(screen->x) + drift,
                      static_cast<int>(screen->y), number.headshot ? 24 : 20, color);
        }
    }
}

enum class SupplyKind { Ammo, Gear, Bandages };

struct PracticeSupply
{
    Vector3 feet;
    Color color;
    const char* icon;
    const char* prompt;
    SupplyKind kind;
};

constexpr PracticeSupply practiceSupplies[] = {
    {{53.5f, terrain::waterLevel, 53.5f}, {104, 71, 25, 255}, "pistol_ammo", "R to refill ammo", SupplyKind::Ammo},
    {{60.5f, terrain::waterLevel, 53.5f}, {31, 86, 104, 255}, "pistol", "R to get gear", SupplyKind::Gear},
    {{51.5f, terrain::waterLevel, 56.5f}, {114, 61, 68, 255}, "bandage", "R for bandages", SupplyKind::Bandages}
};

const PracticeSupply* AimAtPracticeSupply(Ray aim, float reach)
{
    const PracticeSupply* target = nullptr;
    for (const auto& supply : practiceSupplies)
    {
        const BoundingBox bounds{Vector3Add(supply.feet, {-0.46f, 0.0f, -0.46f}),
                                 Vector3Add(supply.feet, {0.46f, 1.22f, 0.46f})};
        const auto hit = GetRayCollisionBox(aim, bounds);
        const float distance = std::max(0.0f, hit.distance);
        if (hit.hit && distance < reach)
        {
            target = &supply;
            reach = distance;
        }
    }
    return target;
}

const char* UsePracticeSupply(const PracticeSupply& supply, ItemInventory& inventory, const ItemRegistry& registry)
{
    if (supply.kind != SupplyKind::Gear)
    {
        const auto& item = *registry.Find(supply.icon);
        const bool medical = supply.kind == SupplyKind::Bandages;
        const int missing = item.maxStack - inventory.Count(item.id);
        if (missing <= 0)
            return medical ? "Bandages already full" : "Ammo already full";
        auto refill = registry.Create(item.id, missing);
        inventory.PickUp(refill, item);
        if (refill.count == 0)
            return medical ? "Bandages restocked" : "Ammo refilled";
        return refill.count == missing ? "Inventory full" : medical ? "Bandages partly restocked" : "Ammo partly refilled";
    }
    bool missingGear = false;
    bool givenGear = false;
    bool ranOutOfRoom = false;
    for (const char* id : {"pistol", "stone_pickaxe", "voxel_shaper"})
        if (inventory.Count(id) == 0)
        {
            missingGear = true;
            auto item = registry.Create(id);
            if (inventory.PickUp(item, *registry.Find(id)))
                givenGear = true;
            else
                ranOutOfRoom = true;
        }
    if (!missingGear)
        return "You already have all the gear";
    if (ranOutOfRoom)
        return givenGear ? "Some gear added. Inventory full." : "Inventory full";
    return "Practice gear added";
}

void DrawPracticeSupplies(const VoxelItemModels& models, const RasterRenderBackend& raster)
{
    for (const auto& supply : practiceSupplies)
    {
        DrawCubeV(Vector3Add(supply.feet, {0, 0.36f, 0}), {0.78f, 0.72f, 0.78f}, supply.color);
        DrawCubeV(Vector3Add(supply.feet, {0, 0.72f, 0}), {0.90f, 0.10f, 0.90f}, DARKGRAY);
    }
    rlDrawRenderBatchActive();
    const auto& material = raster.ItemMaterial(false);
    for (const auto& supply : practiceSupplies)
        models.Draw(supply.icon, material, {Vector3Add(supply.feet, {0, 0.99f, 0}), 0.25f, 0.43f});
}

SessionResult RunWorld(const std::filesystem::path& savePath, const std::filesystem::path& textureFolder,
                       const ItemRegistry& itemRegistry, WorldSave& state, bool loaded, bool testWorld,
                       const PistolSounds& pistolSounds, const ZombieSounds& zombieSounds,
                       const HumanShotSounds& humanShots, const PlayerSounds& playerSounds,
                       const BodyFallSounds& bodyFalls)
{
    testWorld = testWorld || state.flatTerrain;
    if (testWorld && state.needsPracticeCover)
    {
        AddPracticeCover(state.edits);
        state.needsPracticeCover = false;
    }
    World world{state.divisions, state.seed, testWorld};
    world.edits = std::move(state.edits);
    if (!world.edits.empty())
        world.editRevision = world.terrainEditRevision = 1;
    std::vector<TerrainCandidate> drawCandidates;
    std::vector<TransparentCandidate> transparentCandidates;
    try
    {
        world.pendingColumns.reserve(maxDetailColumns);
        world.dirtyEditChunks.reserve(AffectedChunks::capacity * 2);
        drawCandidates.reserve(maxDetailColumns * chunksY + maxLodRegionsPerAxis * maxLodRegionsPerAxis);
        transparentCandidates.reserve(maxDetailColumns + maxLodRegionsPerAxis * maxLodRegionsPerAxis);
    }
    catch (const std::bad_alloc&)
    {
        std::fputs("Could not allocate terrain streaming buffers.\n", stderr);
        return SessionResult::Failed;
    }
    ColumnStream stream;
    EditMeshStream editStream;
    LodStream lod;
    RenderBatcher batcher;
    if (!stream.worker.Start() || !lod.worker.Start() || !editStream.worker.Start())
    {
        std::fputs("Could not start the terrain workers.\n", stderr);
        return SessionResult::Failed;
    }

    Camera3D camera{};
    camera.up = {0.0f, 1.0f, 0.0f};
    camera.fovy = 45.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    Player player;
    if (loaded)
    {
        player.flying = state.player.flying;
        player.feet = Vector3Subtract(state.player.eye, eyeOffset);
        if (!player.flying)
            player.feet = FindClearFeet(world, player.feet);
        camera.position = Vector3Add(player.feet, eyeOffset);
        camera.target = Vector3Add(camera.position, state.player.forward);
    }
    else
    {
        player.feet = SpawnFeet(world);
        camera.position = Vector3Add(player.feet, eyeOffset);
        camera.target = Vector3Add(camera.position, {0.0f, -0.3f, -1.0f});
    }

    RasterRenderBackend raster(textureFolder);
    if (!raster.IsReady())
    {
        std::fputs("Could not initialize the raster renderer.\n", stderr);
        return SessionResult::Failed;
    }
    WorldItems items;
    if (state.items)
        items = std::move(*state.items);
    else
    {
        items.inventory.slots[1] = itemRegistry.Create("dirt_bundle", 32);
        items.inventory.slots[2] = itemRegistry.Create("voxel_shaper");
        items.inventory.slots[ItemInventory::hotbarSlots + 1] = itemRegistry.Create("bandage", 2);
    }
    auto& inventory = items.inventory;
    auto& itemDrops = items.drops;
    const auto grantStarter = [&](const char* id, int slot, int count = 1) {
        auto item = itemRegistry.Create(id, count);
        if (inventory.slots[slot].count == 0)
            inventory.slots[slot] = std::move(item);
        else
        {
            inventory.PickUp(item, *itemRegistry.Find(item.id));
            if (item.count > 0 && items.nextDropId != std::numeric_limits<std::uint64_t>::max())
                itemDrops.push_back({items.nextDropId++, std::move(item), Vector3Add(camera.position, {1.0f, -0.4f, 0.0f})});
        }
    };
    if (state.needsStarterPickaxe)
        grantStarter("stone_pickaxe", 3);
    if (state.needsStarterWorkstation)
        grantStarter("workstation", 4);
    if (state.needsStarterPistol)
    {
        grantStarter("pistol", 5);
        grantStarter("pistol_ammo", ItemInventory::hotbarSlots, 32);
    }
    bool activateSavedItem = inventory.Equipped() != nullptr;
    const auto equipSavedItem = [&](const ItemContext& context) {
        if (!std::exchange(activateSavedItem, false))
            return;
        if (auto* item = inventory.Equipped())
        {
            const auto& def = *itemRegistry.Find(item->id);
            def.behavior->OnEquip(*item, def, context);
        }
    };
    VoxelItemModels itemModels;
    if (!itemModels.Load(itemRegistry, raster))
    {
        std::fputs("Could not initialize voxel item meshes.\n", stderr);
        return SessionResult::Failed;
    }
    std::list<ItemDrop> pendingItemDrops;
    bool thirdPerson = false;
    bool itemInputActive = false;
    AtmosphereSettings atmosphere;
    AtmosphereControls atmosphereControls;
    PerformanceHud performanceHud;

    bool mouseCaptured = false;
    bool captureRequested = true;
    bool showWireframe = false;
    bool showPerformance = true;
    bool showAtmosphere = false;
    bool occlusionEnabled = true;
    PauseMenu menu{testWorld ? 24 : defaultRenderDistance, maxRenderDistance};
    InventoryMenu inventoryMenu;
    int buildSpan = world.divisions;
    SessionResult result = SessionResult::Exit;
    bool savedOnQuit = false;
    MiningProgress mining;
    PracticeRange practice;
    PlayerAnimation playerAnimation;
    ObservePlayerItem(playerAnimation, inventory.Equipped());
    playerAnimation.equip = 1.0f;
    ZombieGroup zombies{};
    for (auto& zombie : zombies)
        zombie.health = 0;
    for (std::size_t i = 0; i < zombieKinds.size(); ++i)
        zombies[i] = SpawnZombie(world, zombieKinds[i]);
    ZombieSpawner zombieSpawner;
    const auto& npcPistol = *itemRegistry.Find("pistol");
    HumanGroup humans = SpawnHumans(world, npcPistol.stats.magazineSize);
    PistolEffects pistolEffects;
    SpatialAudio spatialAudio;
    float pistolAim = 0.0f;
    const char* interactionStatus = nullptr;
    double interactionStatusUntil = 0.0;
    const auto saveWorld = [&] {
        const SavedPlayer pose{camera.position, Vector3Normalize(Vector3Subtract(camera.target, camera.position)),
                               player.flying};
        if (WriteWorldSave(savePath, world.divisions, world.seed, pose, world.edits, itemRegistry, items,
                           world.flatTerrain))
            return true;
        std::fprintf(stderr, "Could not save world to %s\n", savePath.string().c_str());
        return false;
    };
    constexpr int sizeKeys[] = {KEY_F1, KEY_F2, KEY_F3, KEY_F4, KEY_F5, KEY_F6, KEY_F7, KEY_F8, KEY_F9};
    while (!WindowShouldClose())
    {
        const bool altDown = IsKeyDown(KEY_LEFT_ALT) || IsKeyDown(KEY_RIGHT_ALT);
        const bool altEnter = altDown && (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER));
        if (IsKeyPressed(KEY_F11) || altEnter)
        {
            if (mouseCaptured)
            {
                EnableCursor();
                mouseCaptured = false;
            }
            ToggleBorderlessWindowed();
        }
        const int width = GetScreenWidth();
        const int height = GetScreenHeight();
        const Vector3 previousEye = camera.position;
        const bool wasPlaying = menu.screen == MenuScreen::Playing;
        bool inventoryTransition = false;
        if (wasPlaying && (IsKeyPressed(KEY_E) || (inventoryMenu.open && IsKeyPressed(KEY_ESCAPE))))
        {
            inventoryMenu.open = !inventoryMenu.open;
            inventoryMenu.source = -1;
            inventoryTransition = true;
        }
        if (!altEnter && !inventoryTransition && !inventoryMenu.open)
            UpdatePauseMenu(menu, width, height);
        const auto action = std::exchange(menu.worldAction, WorldMenuAction::None);
        if (action == WorldMenuAction::Save || action == WorldMenuAction::Quit)
        {
            const bool saved = saveWorld();
            menu.saveStatus = saved ? "World saved" : "Save failed. Check the save path.";
            if (saved && action == WorldMenuAction::Quit)
            {
                savedOnQuit = true;
                break;
            }
        }
        if (action == WorldMenuAction::Load)
        {
            WorldSave saved;
            const auto status = ReadWorldSave(savePath, itemRegistry, saved);
            if (status == LoadWorldResult::Loaded && saved.divisions == world.divisions && saved.seed == world.seed)
            {
                state = std::move(saved);
                result = SessionResult::Reload;
                break;
            }
            menu.saveStatus = status == LoadWorldResult::Missing ? "No saved world yet" :
                              "Could not load this world's save";
        }

        std::optional<BlockHit> hit;
        bool changed = false;
        const char* miningHint = nullptr;
        bool aimingAtWorkstation = false;
        const PracticeSupply* aimedSupply = nullptr;
        bool usedMining = false;
        MiningTool miningTool = MiningTool::Hand;
        ItemContext itemContext;
        itemContext.ownerId = 1;
        itemContext.dt = std::min(GetFrameTime(), 0.05f);
        if (testWorld && menu.screen == MenuScreen::Playing)
            UpdatePracticeDummy(practice, pistolEffects, itemContext.dt);
        itemContext.maxSpan = world.divisions;
        itemContext.buildSpan = buildSpan;
        itemContext.aim = {camera.position, Vector3Normalize(Vector3Subtract(camera.target, camera.position))};
        itemContext.spawnDrop = [&](ItemInstance item, Vector3 position) {
            if (item.count <= 0 || !itemRegistry.Find(item.id) ||
                items.nextDropId == std::numeric_limits<std::uint64_t>::max())
                return false;
            try
            {
                pendingItemDrops.push_back({items.nextDropId, std::move(item), position});
                ++items.nextDropId;
                return true;
            }
            catch (const std::bad_alloc&)
            {
                return false;
            }
        };
        const auto dropSlot = [&](int slot, bool split) {
            auto& item = inventory.slots[slot];
            const auto* def = itemRegistry.Find(item.id);
            if (!def || item.count <= 0 || (split && (item.count < 2 || item.state.has_value())))
                return false;
            auto dropped = item;
            dropped.count = split ? item.count / 2 + item.count % 2 : item.count;
            const int count = dropped.count;
            if (slot == inventory.selected && count == item.count)
                def->behavior->OnUnequip(dropped, *def, itemContext);
            def->behavior->OnDrop(dropped, *def, itemContext);

            const Vector3 look = itemContext.aim.direction;
            const Vector3 forward = Vector3Normalize({look.x, 0.0f, look.z});
            Vector3 position = Vector3Subtract(camera.position, {0.0f, 0.48f, 0.0f});
            const auto half = itemModels.DropHalfExtents(item.id);
            position.x += SweepBoundsAxis(world, ItemDropBounds(position, half), 0, forward.x * 2.2f);
            position.z += SweepBoundsAxis(world, ItemDropBounds(position, half), 2, forward.z * 2.2f);
            if (!itemContext.spawnDrop(std::move(dropped), position))
                return false;
            pendingItemDrops.back().waitForPickupExit = true;
            item.count -= count;
            if (item.count == 0)
                item = {};
            return true;
        };
        if (wasPlaying && menu.screen == MenuScreen::Playing && !inventoryMenu.open && !inventoryTransition)
        {
            if (IsKeyPressed(KEY_TAB))
                captureRequested = !captureRequested;
            const Camera3D previousCamera = camera;
            const auto movement = UpdatePlayer(world, player, camera, captureRequested, mouseCaptured);
            spatialAudio.SetListener(camera);
            const auto foot = UpdatePlayerAnimation(playerAnimation, player, previousCamera, camera, itemContext.dt);
            PlayPlayerMovement(world, player, playerAnimation, camera, movement, foot, playerSounds);
            if (IsKeyPressed(KEY_F))
                showWireframe = !showWireframe;
            if (IsKeyPressed(KEY_P))
                showPerformance = !showPerformance;
            if (IsKeyPressed(KEY_L))
                showAtmosphere = !showAtmosphere;
            if (IsKeyPressed(KEY_O))
                occlusionEnabled = !occlusionEnabled;
            if (IsKeyPressed(KEY_C))
                thirdPerson = !thirdPerson;
            int span = world.divisions;
            for (int key : sizeKeys)
            {
                if (span > 0 && IsKeyPressed(key))
                    buildSpan = span;
                span /= 2;
            }

            itemContext.buildSpan = buildSpan;
            const float inputKick = PistolKick(practice.firedAt, GetTime());
            const Camera3D aimCamera = RecoilCamera(camera, inputKick);
            itemContext.aim = {aimCamera.position, Vector3Normalize(Vector3Subtract(aimCamera.target, aimCamera.position))};
            itemContext.reserveAmmo = [&](const ItemId& id) { return inventory.Count(id); };
            itemContext.consumeAmmo = [&](const ItemId& id, int limit) { return inventory.Consume(id, limit); };
            itemContext.returnRound = [&](const ItemId& id) {
                const auto* ammo = itemRegistry.Find(id);
                if (!ammo)
                    return false;
                auto round = itemRegistry.Create(id);
                if (inventory.PickUp(round, *ammo))
                    return true;
                interactionStatus = "Inventory full. Round retained";
                interactionStatusUntil = GetTime() + 2.0;
                return false;
            };
            itemContext.playSound = [&](std::string_view event) {
                if (event == "bandage-unroll")
                    PlayPlayerFoley(playerSounds.unroll, 0.61f);
                else if (event == "bandage-wrap")
                    PlayPlayerFoley(playerSounds.wrap, 0.61f, 1.0f + std::sin(playerAnimation.time * 5.0f) * 0.09f);
                else if (event == "bandage-tuck")
                    PlayPlayerFoley(playerSounds.tuck, 0.65f);
                const Sound sound = event == "magazine-out" ? pistolSounds.eject :
                                    event == "magazine-in" ? pistolSounds.insert :
                                    event == "slide-pull" ? pistolSounds.slidePull :
                                    event == "slide-close" ? pistolSounds.slideClose :
                                    event == "pistol-jam" ? pistolSounds.jam :
                                    event == "pistol-dry-fire" ? pistolSounds.dryFire : Sound{};
                if (IsSoundValid(sound))
                    PlaySound(sound);
            };
            itemContext.rollPistolJam = [](int chancePer10000) { return GetRandomValue(0, 9999) < chancePer10000; };
            itemContext.fireShot = [&] {
                const auto* item = inventory.Equipped();
                const auto* def = item ? itemRegistry.Find(item->id) : nullptr;
                if (!def || !def->muzzle)
                    return;
                const auto pose = GetHeldItemPose(aimCamera, *def, thirdPerson, inputKick, pistolAim, playerAnimation);
                const auto muzzle = itemModels.Attachment(def->id, pose, *def->muzzle);
                if (def->casingPort)
                {
                    const auto port = itemModels.Attachment(def->id, pose, *def->casingPort);
                    const auto outside = itemModels.Attachment(def->id, pose, Vector3Add(*def->casingPort, {0, 0, 1}));
                    const auto side = Vector3Normalize(Vector3Subtract(outside, port));
                    EjectPistolCasing(world, pistolEffects, camera.position, port, side);
                }
                const auto impact = FirePracticeShot(world, itemContext.aim, muzzle, testWorld, def->stats.damage,
                                                     practice, zombies, humans);
                SpawnPistolImpact(world, pistolEffects, pistolSounds, impact, practice.end, spatialAudio);
                practice.firedAt = GetTime();
                const auto sound = SelectShotSound(world, aimCamera.position, pistolSounds.fire);
                PlayPistolShot(sound, pistolEffects, 0.96f);
            };
            itemContext.editVoxel = [&](ItemBlockPosition target, int size, BlockId block) {
                if (size < 1 || size > world.divisions || (size & (size - 1)))
                    return false;
                const BuildRegion region = RegionAt(target, size);
                if (block == BlockId::Air)
                {
                    const auto* cell = CellAt(world, region.origin, region.span);
                    if (!cell || miningTool < MiningRequirementsFor(*cell).tool)
                    {
                        miningHint = cell ? "Pickaxe required" : nullptr;
                        return false;
                    }
                    const bool edited = BreakBlockIntoDrops(world, region, *cell, itemRegistry, items, pendingItemDrops);
                    changed |= edited;
                    return edited;
                }
                if (HasBlockFlag(block, SOLID))
                {
                    const GridPosition cameraVoxel = VoxelContaining(world, camera.position);
                    const VoxelRange occupied = player.flying ? VoxelRange{cameraVoxel, cameraVoxel}
                                                            : OccupiedVoxels(world, BoundsAt(player.feet));
                    if (RegionOverlapsVoxels(region, occupied))
                        return false;
                }
                const bool edited = EditVoxels(world, region, block) > 0;
                if (edited && HasBlockFlag(block, SOLID))
                {
                    PushItemDrops(world, region, itemDrops, itemModels);
                    PushItemDrops(world, region, pendingItemDrops, itemModels);
                }
                changed |= edited;
                return edited;
            };
            ItemContext dropContext = itemContext;
            dropContext.ownerId = 0;
            dropContext.consumeAmmo = {};
            dropContext.returnRound = {};
            for (auto& drop : itemDrops)
                TickItem(drop.item, *itemRegistry.Find(drop.item.id), dropContext);
            if (mouseCaptured)
            {
                itemContext.canHeal = [&] { return player.health > 0 && player.health < playerMaxHealth; };
                itemContext.healOwner = [&](int amount) {
                    if (player.health <= 0)
                        return 0;
                    const int healed = std::min(amount, playerMaxHealth - player.health);
                    player.health += healed;
                    return healed;
                };
                hit = RaycastBlocks(world, itemContext.aim, editReach);
                if (testWorld)
                    aimedSupply = AimAtPracticeSupply(itemContext.aim, hit ? hit->distance : editReach);
                if (hit && !LoadedChunkAt(world, hit->block))
                    hit.reset();
                if (hit)
                {
                    itemContext.hit = ItemBlockHit{hit->block, hit->placement};
                    aimingAtWorkstation = CellAt(world, hit->block, 1)->block == BlockId::Workstation;
                }
                itemContext.input = {IsMouseButtonPressed(MOUSE_BUTTON_LEFT), IsMouseButtonDown(MOUSE_BUTTON_LEFT),
                                     IsMouseButtonReleased(MOUSE_BUTTON_LEFT), IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)};
                equipSavedItem(itemContext);
                for (int i = 0; i < ItemInventory::hotbarSlots; ++i)
                    if (IsKeyPressed(slotKeys[i]))
                    {
                        if (i != inventory.selected)
                            mining = {};
                        inventory.Select(i, itemRegistry, itemContext);
                    }

                const bool pressedR = IsKeyPressed(KEY_R);
                const auto* selected = inventory.Equipped();
                const bool clearingPistol = selected && itemRegistry.Find(selected->id)->behavior->IsJammed(*selected);
                itemContext.input.reloadPressed = pressedR && (clearingPistol || (!aimedSupply && !aimingAtWorkstation));
                if (pressedR && !clearingPistol && (aimedSupply || aimingAtWorkstation))
                {
                    const bool hadItem = inventory.Equipped() != nullptr;
                    interactionStatus = aimedSupply ? UsePracticeSupply(*aimedSupply, inventory, itemRegistry)
                                                    : RepairHeldItem(inventory.Equipped(), itemRegistry);
                    interactionStatusUntil = GetTime() + 2.0;
                    if (auto* item = inventory.Equipped(); item && !hadItem)
                    {
                        const auto& def = *itemRegistry.Find(item->id);
                        def.behavior->OnEquip(*item, def, itemContext);
                    }
                }
                auto* item = inventory.Equipped();
                const auto* def = item ? itemRegistry.Find(item->id) : nullptr;
                ObservePlayerItem(playerAnimation, item);
                const bool aiming = def && def->muzzle && IsMouseButtonDown(MOUSE_BUTTON_RIGHT) &&
                    !def->behavior->ReloadProgress(*item, *def) && !def->behavior->ClearJamProgress(*item, *def) &&
                    !def->behavior->CycleSlideProgress(*item) &&
                    !itemContext.input.reloadPressed && !IsKeyPressed(KEY_Q);
                pistolAim = UpdatePistolAim(pistolAim, aiming, itemContext.dt);
                if ((!def || (!def->muzzle && def->stats.healing == 0)) &&
                    (itemContext.input.primaryPressed || itemContext.input.secondaryPressed ||
                     (itemContext.input.primaryDown && hit && playerAnimation.swing == 0.0f &&
                      (!def || def->stats.miningSpeed > 0.0f))))
                    playerAnimation.swing = 1.0f;
                if (def)
                {
                    miningTool = def->stats.miningTool;
                    if (IsKeyPressed(KEY_Q))
                        dropSlot(inventory.selected, false);
                    else if (def->stats.miningSpeed > 0.0f)
                    {
                        usedMining = true;
                        miningHint = AdvanceMining(world, itemContext, item, def, mining);
                    }
                    else
                    {
                        if (itemContext.input.primaryPressed)
                            itemContext.entityHit = AimAtItemDrop(world, itemContext, itemDrops);
                        UseItem(*item, *def, itemContext);
                        if (item->count == 0)
                            def->behavior->OnUnequip(*item, *def, itemContext);
                    }
                }
                else
                {
                    usedMining = true;
                    miningHint = AdvanceMining(world, itemContext, nullptr, nullptr, mining);
                }
                if (changed)
                {
                    hit = RaycastBlocks(world, itemContext.aim, editReach);
                    if (hit && !LoadedChunkAt(world, hit->block))
                        hit.reset();
                }
            }
            const auto* active = inventory.Equipped();
            ItemContext inactiveContext = itemContext;
            inactiveContext.consumeAmmo = {};
            inactiveContext.returnRound = {};
            inactiveContext.canHeal = {};
            inactiveContext.healOwner = {};
            for (auto& item : inventory.slots)
                if (item.count > 0)
                    TickItem(item, *itemRegistry.Find(item.id), &item == active ? itemContext : inactiveContext);
        }
        else if (mouseCaptured)
        {
            EnableCursor();
            mouseCaptured = false;
        }
        if (!mouseCaptured)
            pistolAim = UpdatePistolAim(pistolAim, false, itemContext.dt);
        if (!mouseCaptured && itemInputActive)
            if (auto* item = inventory.Equipped())
            {
                const auto& def = *itemRegistry.Find(item->id);
                def.behavior->OnInputCancelled(*item, def, itemContext);
            }
        itemInputActive = mouseCaptured;
        if (!usedMining)
            mining = {};
        if (inventoryMenu.open && !inventoryTransition)
        {
            equipSavedItem(itemContext);
            UpdateInventoryMenu(inventoryMenu, inventory, itemRegistry, itemContext, width, height, dropSlot);
        }
        itemDrops.splice(itemDrops.end(), pendingItemDrops);
        bool respawned = false;
        if (menu.screen == MenuScreen::Playing)
        {
            AdvanceItemDrops(world, itemDrops, itemModels, camera.position, itemContext.dt);
            spatialAudio.SetListener(camera);
            UpdatePistolEffects(world, pistolEffects, itemContext.dt, spatialAudio, pistolSounds.casingClink);
            if (IsWindowFocused())
            {
                player.hurtFlash = std::max(0.0f, player.hurtFlash - itemContext.dt);
                const auto feet = player.flying ? Vector3Subtract(camera.position, eyeOffset) : player.feet;
                for (auto& zombie : zombies)
                {
                    if (player.health > 0)
                        UpdateZombie(world, zombie, player, feet, humans, itemContext.dt);
                }
                for (std::size_t i = 0; i < humans.size(); ++i)
                {
                    if (player.health > 0 &&
                        UpdateHumanNpc(world, humans, i, zombies, player, camera.position, itemContext.dt, itemModels, npcPistol))
                        PlayHumanShot(world, humanShots[i], humans[i], spatialAudio, pistolEffects);
                    PlayBodyFall(bodyFalls[maxZombies + i], humans[i].ragdoll, spatialAudio, playerSounds, playerAnimation);
                }
                for (std::size_t i = 0; i < zombies.size(); ++i)
                {
                    auto& zombie = zombies[i];
                    PlayZombieCues(zombie, zombieSounds[i], spatialAudio);
                    PlayBodyFall(bodyFalls[i], zombie.ragdoll, spatialAudio, playerSounds, playerAnimation);
                    if (zombie.ragdoll && !zombie.bandageDropped)
                        zombie.bandageDropped = itemContext.spawnDrop(itemRegistry.Create("bandage"),
                            Vector3Add(zombie.feet, {0, 0.35f, 0}));
                }
                itemDrops.splice(itemDrops.end(), pendingItemDrops);
                if (testWorld && player.health > 0)
                    UpdateZombieSpawner(world, zombies, zombieSpawner, humans, feet, itemContext.dt);
                if (player.health == 0)
                {
                    if (auto* equipped = inventory.Equipped())
                    {
                        const auto& def = *itemRegistry.Find(equipped->id);
                        def.behavior->OnInputCancelled(*equipped, def, itemContext);
                    }
                    player = {};
                    player.feet = SpawnFeet(world);
                    MoveCameraToEye(camera, Vector3Add(player.feet, eyeOffset));
                    respawned = true;
                }
            }
            if (!inventoryMenu.open && !inventoryTransition)
            {
                equipSavedItem(itemContext);
                CollectItemDrops(world, itemDrops, inventory, itemRegistry, itemContext);
            }
        }
        spatialAudio.SetListener(camera);
        spatialAudio.Update(itemContext.dt);
        atmosphereControls.Update(atmosphere, width, showAtmosphere && !mouseCaptured && !inventoryMenu.open &&
                                   menu.screen == MenuScreen::Playing && IsWindowFocused());

        const float frameTime = GetFrameTime();
        performanceHud.RecordFrame(frameTime);
        const auto velocity = frameTime > 0.0f && !respawned
            ? Vector3Scale(Vector3Subtract(camera.position, previousEye), 1.0f / frameTime) : Vector3{};
        UpdateStreaming(world, stream, camera.position, menu.renderDistance, velocity);
        UpdateLod(world, lod);
        if (!UpdateEditMeshes(world, editStream))
            UpdateRenderBatches(world, batcher);
        FinishLodHandoffs(world);
        const auto [streamX, streamZ] = *world.streamCenter;
        const double viewTime = GetTime();
        const float kick = PistolKick(practice.firedAt, viewTime);
        Camera3D aimCamera = RecoilCamera(camera, kick);
        aimCamera.fovy = Lerp(camera.fovy, thirdPerson ? 37.0f : 33.0f, AnimationEase(pistolAim));
        const Vector3 look = Vector3Normalize(Vector3Subtract(aimCamera.target, aimCamera.position));
        float lookDistance = 8.0f;
        if (thirdPerson && pistolAim > 0.0f)
        {
            const auto target = TracePracticeShot(world, {aimCamera.position, look}, pistolRange, testWorld, zombies, humans);
            lookDistance = Lerp(lookDistance, std::max(0.01f, target.distance), pistolAim);
        }
        const Camera3D viewCamera = thirdPerson ? ThirdPersonCamera(world, aimCamera, look, lookDistance) : aimCamera;
        const auto* equipped = inventory.Equipped();
        const auto* equippedDef = equipped ? itemRegistry.Find(equipped->id) : nullptr;
        ObservePlayerItem(playerAnimation, equipped);
        const auto reload = equippedDef ? equippedDef->behavior->ReloadProgress(*equipped, *equippedDef) : std::nullopt;
        const auto clearing = equippedDef ? equippedDef->behavior->ClearJamProgress(*equipped, *equippedDef) : std::nullopt;
        const auto cycle = equippedDef ? equippedDef->behavior->CycleSlideProgress(*equipped) : std::nullopt;
        const auto bandage = equippedDef ? equippedDef->behavior->BandageProgress(*equipped, *equippedDef) : std::nullopt;
        const float jamReaction = equippedDef ? equippedDef->behavior->JamReaction(*equipped) : 0.0f;
        const auto heldPose = equippedDef ? GetHeldItemPose(aimCamera, *equippedDef, thirdPerson,
                                                            equippedDef->muzzle ? kick : 0.0f,
                                                            equippedDef->muzzle ? pistolAim : 0.0f,
                                                            playerAnimation, reload, jamReaction, cycle, clearing) : HeldItemPose{};
        const float slideTravel = equippedDef ? equippedDef->behavior->SlideTravel(*equipped, *equippedDef) : 0.0f;
        const float triggerPull = equippedDef ? equippedDef->behavior->TriggerPull(*equipped) : 0.0f;
        const auto wrap = bandage ? std::optional{GetBandagePose(aimCamera, *bandage, thirdPerson)} : std::nullopt;
        auto avatar = thirdPerson ? PlayerBodyPose(player, aimCamera, playerAnimation) : HumanoidPose{};
        PosePlayerArms(avatar, aimCamera, playerAnimation, thirdPerson, itemModels, equippedDef, heldPose,
                       pistolAim, reload, clearing, cycle, slideTravel, wrap);
        const auto drawHeldFlash = [&] {
            if (equippedDef && equippedDef->muzzle && kick > 0.0f)
                DrawMuzzleFlash(itemModels.Attachment(equippedDef->id, heldPose, *equippedDef->muzzle),
                                viewCamera, practice.firedAt, viewTime);
        };
        raster.UpdateAtmosphere(atmosphere, viewCamera.position,
                                {(streamX + 0.5f) * chunkSize, (streamZ + 0.5f) * chunkSize,
                                 static_cast<float>(menu.renderDistance * chunkSize)});
        BeginDrawing();
        raster.UpdateShadows(atmosphere, viewCamera, static_cast<float>(GetRenderWidth()) / std::max(GetRenderHeight(), 1),
                             showWireframe, world.renderRevision, world.editRevision, DrawTerrainShadowCasters, &world);
        if (!raster.BeginScene(GetRenderWidth(), GetRenderHeight()))
        {
            EndDrawing();
            result = SessionResult::Failed;
            break;
        }

        BeginMode3D(viewCamera);
        raster.DrawSky();
        const bool underwater = InWater(world, viewCamera.position);
        const bool useOcclusion = occlusionEnabled && viewCamera.projection == CAMERA_PERSPECTIVE;
        const Vector3 forward = Vector3Normalize(Vector3Subtract(viewCamera.target, viewCamera.position));
        TerrainDrawStats stats = DrawTerrain(world, raster.TerrainMaterial(), useOcclusion, viewCamera.position,
                                             drawCandidates, showWireframe ? &raster : nullptr,
                                             transparentCandidates, forward);
        if (!showWireframe && (!itemDrops.empty() || thirdPerson))
        {
            const Material& itemMaterial = raster.ItemMaterial(false);
            for (const auto& drop : itemDrops)
            {
                const auto& def = *itemRegistry.Find(drop.item.id);
                itemModels.Draw(drop.item.id, itemMaterial, {drop.position, 0.0f, itemModels.DropSize(drop.item.id)}, true,
                                std::nullopt, def.behavior->SlideTravel(drop.item, def));
            }
            if (thirdPerson && Vector3DistanceSqr(viewCamera.position, camera.position) > 0.8f)
            {
                const auto right = Vector3Normalize(Vector3CrossProduct(look, aimCamera.up));
                const float headPitch = std::clamp(std::asin(std::clamp(look.y, -1.0f, 1.0f)),
                                                   -72.0f * DEG2RAD, 72.0f * DEG2RAD);
                const auto headUp = Vector3RotateByAxisAngle({0, 1, 0}, right, headPitch);
                DrawHumanoid(avatar, playerLook, false, false, true, headUp);
                DrawPlayerArms(avatar, wrap.has_value(), heldPose.magazineTurn);
                if (wrap)
                    DrawBandageCloth(*wrap);
                rlDrawRenderBatchActive();
                if (equipped && !wrap)
                    itemModels.Draw(equipped->id, itemMaterial, heldPose, false, reload, slideTravel, triggerPull);
                drawHeldFlash();
            }
        }
        if (testWorld)
        {
            DrawPracticeDummy(practice);
            DrawPracticeSupplies(itemModels, raster);
            if (!showWireframe)
                DrawZombieSpawner(zombieSpawner, zombies);
        }
        if (practice.shotAt >= 0.0 && viewTime - practice.shotAt < 0.075)
            DrawLine3D(practice.start, practice.end, GOLD);
        if (!showWireframe)
        {
            for (const auto& zombie : zombies)
                DrawZombie(zombie);
            for (const auto& human : humans)
                DrawHumanNpc(human, itemModels, raster, npcPistol, viewCamera, viewTime);
            DrawBulletDecals(pistolEffects, viewCamera.position);
            DrawPistolEffects(pistolEffects, itemModels, raster);
        }
        rlDrawRenderBatchActive();
        if (underwater || !transparentCandidates.empty())
            raster.CopyOpaque(underwater);
        if (!transparentCandidates.empty())
            DrawTransparentTerrain(transparentCandidates, raster.TransparentMaterial(), stats);
        if (hit)
        {
            const auto [origin, span] = RegionAt(hit->block, buildSpan);
            const float size = span * world.voxelSize;
            const float radius = size * 0.5f;
            const Vector3 center{origin[0] * world.voxelSize + radius, origin[1] * world.voxelSize + radius,
                                 origin[2] * world.voxelSize + radius};
            const float outlineSize = size * 1.01f;
            DrawCubeWires(center, outlineSize, outlineSize, outlineSize, BLACK);
        }
        EndMode3D();
        raster.Present(viewCamera, underwater);
        if (!thirdPerson && !showWireframe && menu.screen == MenuScreen::Playing)
        {
            Camera3D viewmodel = viewCamera;
            viewmodel.fovy = Lerp(camera.fovy, 40.0f, AnimationEase(pistolAim));
            BeginMode3D(viewmodel);
            raster.ClearViewmodelDepth();
            raster.BindItemTextures(true);
            DrawPlayerArms(avatar, wrap.has_value(), heldPose.magazineTurn);
            if (wrap)
                DrawBandageCloth(*wrap);
            rlDrawRenderBatchActive();
            if (equipped && !wrap)
                itemModels.Draw(equipped->id, raster.ItemMaterial(true), heldPose, false, reload, slideTravel, triggerPull);
            drawHeldFlash();
            raster.BindItemTextures(false);
            EndMode3D();
        }

        if (inventoryMenu.open)
        {
            DrawInventoryMenu(inventoryMenu, inventory, itemRegistry, itemModels, width, height);
        }
        else if (menu.screen == MenuScreen::Playing)
        {
            if (player.hurtFlash > 0.0f)
                DrawRectangle(0, 0, width, height, Fade(MAROON, player.hurtFlash * 0.54f));
            if (testWorld && !showWireframe)
            {
                DrawPracticeDummyHud(world, practice, viewCamera, width, height);
                DrawZombieSpawnerHud(world, zombieSpawner, zombies, viewCamera, width, height);
            }
            if (!showWireframe)
            {
                for (const auto& zombie : zombies)
                    DrawZombieHealth(world, zombie, viewCamera, width, height);
                for (const auto& human : humans)
                    DrawHumanStatus(world, human, viewCamera, width, height);
            }
            if (mouseCaptured && equippedDef && equippedDef->muzzle && pistolAim >= 0.95f)
                DrawCircle(width / 2, height / 2, 2.0f, WHITE);
            else if (mouseCaptured)
            {
                DrawLine(width / 2 - 6, height / 2, width / 2 + 6, height / 2, WHITE);
                DrawLine(width / 2, height / 2 - 6, width / 2, height / 2 + 6, WHITE);
            }
            if (bandage)
            {
                DrawRectangle(width / 2 - 54, height / 2 + 28, 108, 6, Fade(BLACK, 0.75f));
                DrawRectangle(width / 2 - 52, height / 2 + 30, static_cast<int>(*bandage * 104), 2, RAYWHITE);
            }

            std::string selection;
            if (equipped)
            {
                const auto& def = *itemRegistry.Find(equipped->id);
                selection = def.name;
                if (def.stats.placeBlock)
                    selection += TextFormat("   |   Places 1/%d", equipped->blockDivisions);
                if (!def.stats.ammo.empty())
                {
                    selection += TextFormat("   |   Mag %d/%d   |   Reserve %d   |   %d/%d",
                                            equipped->charges, def.stats.magazineSize, inventory.Count(def.stats.ammo),
                                            equipped->durability, def.maxDurability);
                    if (testWorld)
                        selection += TextFormat("   |   Hits %d", practice.hits);
                }
                const auto status = def.behavior->Status(*equipped, def);
                if (!status.empty())
                    selection += "   |   " + status;
            }
            else
                selection = "Bare hands";
            if (miningHint)
                selection += std::string("   |   ") + miningHint;
            else if (interactionStatus && GetTime() < interactionStatusUntil)
                selection += std::string("   |   ") + interactionStatus;
            else if (aimedSupply)
                selection += std::string("   |   ") + aimedSupply->prompt;
            else if (aimingAtWorkstation)
                selection += "   |   R to repair";
            if (!equipped || !itemRegistry.Find(equipped->id)->stats.placeBlock)
                selection += TextFormat("   |   Size 1/%d", world.divisions / buildSpan);
            DrawGameplayStatus(width, height, player.flying ? "Fly" : player.swimming ? "Swim" :
                               player.running ? "Run" : "Walk",
                               selection.c_str());
            DrawRectangleRounded({12.0f, float(height - 35), 105.0f, 27.0f}, 0.35f, 6, Fade(BLACK, 0.75f));
            DrawText(TextFormat("HP %d", player.health), 19, height - 31, 14, RAYWHITE);
            DrawRectangle(19, height - 14, player.health * 90 / playerMaxHealth, 3, {194, 98, 87, 255});
            DrawItemHotbar(inventory, itemRegistry, itemModels, width, height);
            if (showPerformance)
                performanceHud.Draw({GetFPS(), stats.drawCalls, stats.triangles, stats.drawn,
                                     stats.frustumCulled + stats.occlusionCulled,
                                     static_cast<int>(world.columns.size()), static_cast<int>(world.pendingColumns.size()),
                                     stream.meshingMs, stream.uploadMs, editStream.lastMeshMs,
                                     static_cast<int>(world.dirtyEditChunks.size())});
            if (showAtmosphere)
                atmosphereControls.Draw(atmosphere, width);
        }
        else
        {
            DrawPauseMenu(menu, width, height);
        }
        EndDrawing();
    }

    if (result == SessionResult::Exit && !savedOnQuit && !saveWorld())
        result = SessionResult::Failed;
    if (mouseCaptured)
        EnableCursor();

    raster.Unload();
    DiscardUpload(stream);
    DiscardEditUpload(world, editStream);
    DiscardLodUpload(lod);
    DiscardRegionBuild(batcher);
    ReleaseRetiredMeshes(world, stream, true);
    UnloadWorld(world);
    stream.gpuUploads.Unload();
    return result;
}
}

int main(int argc, char** argv)
{
    constexpr char usage[] = "Usage: voxel_engine [--test-world] [--min-voxel-size 1/N] [--seed SEED] [--save PATH] [--textures DIR]\n"
                             "N: 1, 2, 4, ..., %d (default %d); seed: unsigned 32-bit integer (default %u)\n";
    if (argc == 2 && std::string_view(argv[1]) == "--help")
    {
        std::fprintf(stdout, usage, maxDivisions, defaultDivisions, terrain::defaultSeed);
        return 0;
    }

    std::optional<int> divisions;
    std::optional<std::uint32_t> seed;
    std::filesystem::path savePath;
    std::filesystem::path textureFolder = "textures";
    bool testWorld = false;
    for (int i = 1; i < argc;)
    {
        const std::string_view option = argv[i++];
        if (option == "--test-world")
        {
            testWorld = true;
            continue;
        }
        const char* argument = i < argc ? argv[i++] : "";
        const std::string_view value = argument;
        if (option == "--min-voxel-size" && (divisions = ParseVoxelDivisions(value)))
            continue;
        if (option == "--seed" && (seed = ParseSeed(value)))
            continue;
        if (option == "--save" && !value.empty())
        {
            savePath = argument;
            continue;
        }
        if (option == "--textures" && !value.empty())
        {
            textureFolder = argument;
            continue;
        }
        std::fprintf(stderr, usage, maxDivisions, defaultDivisions, terrain::defaultSeed);
        return 1;
    }
    WorldSave state;
    state.divisions = divisions.value_or(defaultDivisions);
    state.seed = seed.value_or(terrain::defaultSeed);
    if (savePath.empty())
    {
        const char* appData = std::getenv("LOCALAPPDATA");
        const auto folder = appData && *appData ? std::filesystem::path(appData) / "VoxelEngine"
                                                : std::filesystem::path("voxel_saves");
        const auto filename = (testWorld ? "test-" : "") + std::to_string(state.seed) +
                              "-1_" + std::to_string(state.divisions) + ".world";
        savePath = folder / filename;
    }
    ItemRegistry itemRegistry;
    RegisterSandboxItems(itemRegistry);
    const auto load = ReadWorldSave(savePath, itemRegistry, state);
    if (load == LoadWorldResult::Invalid || load == LoadWorldResult::IoError)
    {
        std::fprintf(stderr, "Could not read world save %s\n", savePath.string().c_str());
        return 1;
    }
    if (load == LoadWorldResult::Loaded &&
        ((seed && *seed != state.seed) || (divisions && *divisions != state.divisions)))
    {
        std::fprintf(stderr, "Save %s has a different seed or minimum voxel size\n", savePath.string().c_str());
        return 1;
    }
    std::printf("World save: %s\n", savePath.string().c_str());

    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    InitWindow(800, 450, (testWorld || state.flatTerrain) ? "Voxel Terrain - Test World" : "Voxel Terrain");
    if (!IsWindowReady())
        return 1;
    SetWindowMinSize(720, 360);
    rlSetClipPlanes(rlGetCullDistanceNear(), (maxRenderDistance + renderRegionSize) * chunkSize + 512.0);
    SetTargetFPS(0);
    SetExitKey(KEY_NULL);
    InitAudioDevice();
    const auto pistolSounds = LoadPistolSounds();
    const auto zombieSounds = LoadZombieSounds();
    const auto playerSounds = LoadPlayerSounds();
    BodyFallSounds bodyFalls{};
    if (IsAudioDeviceReady())
        for (auto& sound : bodyFalls)
        {
            sound = LoadSoundFile("sounds/body_fall.wav");
            if (!IsSoundValid(sound))
                sound = LoadFoleyClip({0.33f, 62.0f, 0.65f, 0.31f, 0.22f, 13.0f});
        }
    HumanShotSounds humanShots{};
    for (auto& sound : humanShots)
    {
        if (IsSoundValid(pistolSounds.fire.open))
            sound.open = LoadSoundAlias(pistolSounds.fire.open);
        if (IsSoundValid(pistolSounds.fire.echo))
            sound.echo = LoadSoundAlias(pistolSounds.fire.echo);
    }
    if (testWorld && load == LoadWorldResult::Missing)
        PrepareTestWorld(state, itemRegistry);
    auto result = RunWorld(savePath, textureFolder, itemRegistry, state,
                           testWorld || load == LoadWorldResult::Loaded, testWorld, pistolSounds, zombieSounds,
                           humanShots, playerSounds, bodyFalls);
    while (result == SessionResult::Reload)
        result = RunWorld(savePath, textureFolder, itemRegistry, state, true, testWorld, pistolSounds,
                          zombieSounds, humanShots, playerSounds, bodyFalls);
    for (const auto sound : bodyFalls)
        if (IsSoundValid(sound))
            UnloadSound(sound);
    for (const auto& shots : humanShots)
        for (const auto sound : {shots.open, shots.echo})
            if (IsSoundValid(sound))
                UnloadSoundAlias(sound);
    for (const auto sound : {pistolSounds.fire.open, pistolSounds.fire.echo, pistolSounds.eject, pistolSounds.insert,
                             pistolSounds.earthHit, pistolSounds.hardHit, pistolSounds.targetHit, pistolSounds.casingClink,
                             pistolSounds.slidePull, pistolSounds.slideClose, pistolSounds.jam, pistolSounds.dryFire})
        if (IsSoundValid(sound))
            UnloadSound(sound);
    for (const auto& voice : zombieSounds)
        for (const auto sound : voice)
            if (IsSoundValid(sound))
                UnloadSound(sound);
    for (const auto& surface : playerSounds.footsteps)
        for (std::size_t i = 0; i < surface.count; ++i)
        {
            if (IsSoundValid(surface.landingClips[i]))
                UnloadSoundAlias(surface.landingClips[i]);
            if (IsSoundValid(surface.bodyFallClips[i]))
                UnloadSoundAlias(surface.bodyFallClips[i]);
            UnloadSound(surface.clips[i]);
        }
    for (const auto sound : {playerSounds.jump, playerSounds.landing, playerSounds.unroll, playerSounds.wrap, playerSounds.tuck})
        if (IsSoundValid(sound))
            UnloadSound(sound);
    if (IsAudioDeviceReady())
        CloseAudioDevice();
    CloseWindow();
    return result == SessionResult::Failed ? 1 : 0;
}
