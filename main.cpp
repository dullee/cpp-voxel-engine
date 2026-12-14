#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <vector>

#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"

namespace
{
constexpr int chunkSize = 16;
constexpr int chunkVolume = chunkSize * chunkSize * chunkSize;
constexpr int subdivisions = 4;
constexpr int voxelGridSize = chunkSize * subdivisions;
constexpr float voxelSize = 1.0f / subdivisions;
constexpr int chunksX = 3;
constexpr int chunksY = 2;
constexpr int chunksZ = 3;
constexpr int chunkCount = chunksX * chunksY * chunksZ;
constexpr float editReach = 12.0f;
constexpr float playerRadius = 0.30f;
constexpr float playerHeight = 1.80f;
constexpr float eyeHeight = 1.62f;
constexpr float contactTolerance = 0.0001f;
constexpr Vector3 eyeOffset{0.0f, eyeHeight, 0.0f};
using CellMask = std::uint64_t;
constexpr CellMask fullCell = std::numeric_limits<CellMask>::max();
using GridPosition = std::array<int, 3>;

using FaceMask = std::array<std::array<bool, voxelGridSize>, voxelGridSize>;

struct Chunk
{
    GridPosition origin{};
    CellMask cells[chunkVolume]{};
    std::vector<Mesh> meshes;
};

struct MeshData
{
    std::vector<float> positions;
    std::vector<unsigned short> indices;
    std::vector<unsigned char> colors;
};

struct BlockHit
{
    GridPosition block;
    std::optional<GridPosition> placement;
};

enum class BuildSize { Quarter = 1, Half = subdivisions / 2, Standard = subdivisions };

const char* BuildSizeName(BuildSize size)
{
    switch (size)
    {
        case BuildSize::Quarter: return "Quarter";
        case BuildSize::Half: return "Half";
        case BuildSize::Standard: return "Standard";
    }
    return "Standard";
}

struct BuildRegion
{
    GridPosition origin;
    int span;
};

struct AffectedChunks
{
    // A corner edit can touch the owning chunk and one neighbor per axis.
    std::array<int, 4> indices{};
    int count = 0;
};

struct Player
{
    Vector3 feet{};
    float verticalVelocity = 0.0f;
    bool flying = false;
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

int CellIndex(int x, int y, int z)
{
    return x + chunkSize * (y + chunkSize * z);
}

int ChunkIndex(int x, int y, int z)
{
    return x + chunksX * (y + chunksY * z);
}

bool IsInsideWorld(const GridPosition& position)
{
    const auto [x, y, z] = position;
    return x >= 0 && x < chunksX * voxelGridSize &&
           y >= 0 && y < chunksY * voxelGridSize &&
           z >= 0 && z < chunksZ * voxelGridSize;
}

int OwningChunkIndex(const GridPosition& position)
{
    return ChunkIndex(position[0] / voxelGridSize, position[1] / voxelGridSize, position[2] / voxelGridSize);
}

int LocalCellIndex(const GridPosition& position)
{
    return CellIndex(position[0] % voxelGridSize / subdivisions,
                     position[1] % voxelGridSize / subdivisions,
                     position[2] % voxelGridSize / subdivisions);
}

constexpr CellMask VoxelBit(const GridPosition& position)
{
    const int bit = position[0] % subdivisions + subdivisions *
                    (position[1] % subdivisions + subdivisions * (position[2] % subdivisions));
    return CellMask{1} << bit;
}

constexpr CellMask RegionMask(const BuildRegion& region)
{
    if (region.span == subdivisions)
        return fullCell;

    const auto [x, y, z] = region.origin;
    CellMask mask = 0;
    for (int dz = 0; dz < region.span; ++dz)
        for (int dy = 0; dy < region.span; ++dy)
            for (int dx = 0; dx < region.span; ++dx)
                mask |= VoxelBit({x + dx, y + dy, z + dz});

    return mask;
}

bool ChunkVoxelAt(const Chunk& chunk, const GridPosition& position)
{
    return (chunk.cells[LocalCellIndex(position)] & VoxelBit(position)) != 0;
}

bool WorldVoxelAt(const Chunk* chunks, const GridPosition& position)
{
    return IsInsideWorld(position) && ChunkVoxelAt(chunks[OwningChunkIndex(position)], position);
}

BuildRegion RegionAt(GridPosition position, BuildSize size)
{
    const int span = static_cast<int>(size);
    for (int& coordinate : position)
        coordinate -= coordinate % span;

    return {position, span};
}

GridPosition VoxelContaining(Vector3 point)
{
    return {static_cast<int>(std::floor(point.x / voxelSize)),
            static_cast<int>(std::floor(point.y / voxelSize)),
            static_cast<int>(std::floor(point.z / voxelSize))};
}

std::optional<BlockHit> RaycastBlocks(const Chunk* chunks, Ray ray, float reach)
{
    const Vector3 unitDirection = Vector3Normalize(ray.direction);
    // Trace in quarter-voxel coordinates while measuring reach in world units.
    const std::array<double, 3> direction{unitDirection.x / voxelSize, unitDirection.y / voxelSize,
                                          unitDirection.z / voxelSize};
    const std::array<double, 3> origin{ray.position.x / voxelSize, ray.position.y / voxelSize,
                                       ray.position.z / voxelSize};
    GridPosition cell = VoxelContaining(ray.position);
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

    for (;;)
    {
        if (WorldVoxelAt(chunks, cell))
        {
            BlockHit hit{cell, std::nullopt};
            for (int axis = 0; axis < 3; ++axis)
            {
                if (!crossed[axis])
                    continue;

                auto neighbor = cell;
                neighbor[axis] -= step[axis];
                if (IsInsideWorld(neighbor) && !WorldVoxelAt(chunks, neighbor))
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

AffectedChunks GetAffectedChunks(const BuildRegion& region)
{
    AffectedChunks affected;
    affected.indices[affected.count++] = OwningChunkIndex(region.origin);
    for (int axis = 0; axis < 3; ++axis)
    {
        const int local = region.origin[axis] % voxelGridSize;
        auto neighbor = region.origin;
        if (local == 0)
            --neighbor[axis];
        else if (local + region.span == voxelGridSize)
            neighbor[axis] += region.span;
        else
            continue;

        if (IsInsideWorld(neighbor))
            affected.indices[affected.count++] = OwningChunkIndex(neighbor);
    }
    return affected;
}

int TerrainHeight(int x, int z)
{
    const float height = 16.0f + 5.0f * std::sin(x * 0.14f) + 4.0f * std::cos(z * 0.16f)
                         + 2.0f * std::sin((x + z) * 0.25f);
    return std::clamp(static_cast<int>(height), 1, chunksY * chunkSize);
}

void GenerateTerrain(Chunk* chunks)
{
    for (int index = 0; index < chunkCount; ++index)
    {
        Chunk& chunk = chunks[index];
        chunk.origin = {
            (index % chunksX) * chunkSize,
            (index / chunksX % chunksY) * chunkSize,
            (index / (chunksX * chunksY)) * chunkSize,
        };
        const auto [originX, originY, originZ] = chunk.origin;

        for (int z = 0; z < chunkSize; ++z)
        {
            for (int x = 0; x < chunkSize; ++x)
            {
                const int height = TerrainHeight(originX + x, originZ + z);
                const int filled = std::clamp(height - originY, 0, chunkSize);
                for (int y = 0; y < chunkSize; ++y)
                    chunk.cells[CellIndex(x, y, z)] = y < filled ? fullCell : CellMask{0};
            }
        }
    }
}

int MeshStride(const Chunk& chunk)
{
    constexpr int half = static_cast<int>(BuildSize::Half);
    constexpr CellMask halves[] = {
        RegionMask({{0, 0, 0}, half}),       RegionMask({{half, 0, 0}, half}),
        RegionMask({{0, half, 0}, half}),    RegionMask({{half, half, 0}, half}),
        RegionMask({{0, 0, half}, half}),    RegionMask({{half, 0, half}, half}),
        RegionMask({{0, half, half}, half}), RegionMask({{half, half, half}, half}),
    };

    int stride = subdivisions;
    for (CellMask cell : chunk.cells)
    {
        if (cell == 0 || cell == fullCell)
            continue;

        stride = half;
        for (CellMask halfMask : halves)
        {
            const CellMask occupied = cell & halfMask;
            if (occupied != 0 && occupied != halfMask)
                return 1;
        }
    }
    return stride;
}

FaceMask BuildFaceMask(const Chunk* chunks, const Chunk& chunk, int axis, int slice, int neighborSlice,
                       int maskStride)
{
    FaceMask mask{};
    const int maskWidth = voxelGridSize / maskStride;
    for (int v = 0; v < maskWidth; ++v)
    {
        for (int u = 0; u < maskWidth; ++u)
        {
            GridPosition neighbor{};
            neighbor[axis] = slice;
            neighbor[(axis + 1) % 3] = u * maskStride;
            neighbor[(axis + 2) % 3] = v * maskStride;
            if (!ChunkVoxelAt(chunk, neighbor))
                continue;

            neighbor[axis] = neighborSlice;
            if (neighborSlice >= 0 && neighborSlice < voxelGridSize)
            {
                mask[v][u] = !ChunkVoxelAt(chunk, neighbor);
            }
            else
            {
                for (int coordinate = 0; coordinate < 3; ++coordinate)
                    neighbor[coordinate] += chunk.origin[coordinate] * subdivisions;
                mask[v][u] = !WorldVoxelAt(chunks, neighbor);
            }
        }
    }

    return mask;
}

void AppendQuad(std::vector<MeshData>& batches, std::array<float, 3> origin, int axis, int direction,
                float width, float height)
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
        std::swap(corners[1], corners[3]);

    constexpr Color faceColors[3][2] = {
        {{64, 99, 48, 255}, {84, 123, 54, 255}},
        {{49, 71, 40, 255}, {129, 172, 78, 255}},
        {{73, 109, 49, 255}, {102, 144, 61, 255}},
    };
    const Color color = faceColors[axis][direction > 0 ? 1 : 0];

    // raylib mesh indices are 16-bit, so dense chunks can need several batches.
    constexpr std::size_t maxVertices = std::numeric_limits<unsigned short>::max() + std::size_t{1};
    if (batches.empty() || batches.back().positions.size() / 3 + 4 > maxVertices)
        batches.emplace_back();

    MeshData& data = batches.back();
    const auto baseVertex = data.positions.size() / 3;
    for (const auto& corner : corners)
    {
        data.positions.insert(data.positions.end(), corner.begin(), corner.end());
        data.colors.insert(data.colors.end(), {color.r, color.g, color.b, color.a});
    }

    constexpr unsigned short faceIndices[] = {0, 1, 2, 0, 2, 3};
    for (unsigned short index : faceIndices)
        data.indices.push_back(static_cast<unsigned short>(baseVertex + index));
}

void AppendGreedySlice(std::vector<MeshData>& batches, FaceMask& mask, int axis, int plane, int direction,
                       int maskStride)
{
    const int maskWidth = voxelGridSize / maskStride;
    const float maskCellSize = maskStride * voxelSize;
    for (int v = 0; v < maskWidth; ++v)
    {
        for (int u = 0; u < maskWidth; ++u)
        {
            if (!mask[v][u])
                continue;

            int width = 1;
            while (u + width < maskWidth && mask[v][u + width])
                ++width;

            int height = 1;
            while (v + height < maskWidth)
            {
                const auto rowStart = mask[v + height].begin() + u;
                if (!std::all_of(rowStart, rowStart + width, [](bool exposed) { return exposed; }))
                    break;
                ++height;
            }

            std::array<float, 3> origin{};
            origin[axis] = plane * voxelSize;
            origin[(axis + 1) % 3] = u * maskCellSize;
            origin[(axis + 2) % 3] = v * maskCellSize;
            AppendQuad(batches, origin, axis, direction, width * maskCellSize, height * maskCellSize);

            // Clear the rectangle so its faces are only emitted once.
            for (int row = v; row < v + height; ++row)
                std::fill_n(mask[row].begin() + u, width, false);
            u += width - 1;
        }
    }
}

std::vector<MeshData> BuildMeshData(const Chunk* chunks, const Chunk& chunk)
{
    std::vector<MeshData> batches;
    const int stride = MeshStride(chunk);
    for (int axis = 0; axis < 3; ++axis)
    {
        for (int direction : {-1, 1})
        {
            GridPosition adjacent{chunk.origin[0] * subdivisions, chunk.origin[1] * subdivisions,
                                  chunk.origin[2] * subdivisions};
            adjacent[axis] += direction > 0 ? voxelGridSize : -1;

            // Interior planes only need this chunk's resolution. A shared plane
            // also needs enough detail to match the neighboring chunk's faces.
            int edgeStride = stride;
            if (stride > 1 && IsInsideWorld(adjacent))
                edgeStride = std::min(stride, MeshStride(chunks[OwningChunkIndex(adjacent)]));

            for (int slice = 0; slice < voxelGridSize; slice += stride)
            {
                const int plane = slice + (direction > 0 ? stride : 0);
                const int neighborSlice = direction > 0 ? plane : plane - 1;
                const int maskStride = neighborSlice < 0 || neighborSlice >= voxelGridSize ? edgeStride : stride;
                auto mask = BuildFaceMask(chunks, chunk, axis, slice, neighborSlice, maskStride);
                AppendGreedySlice(batches, mask, axis, plane, direction, maskStride);
            }
        }
    }

    return batches;
}

PlayerBounds BoundsAt(Vector3 feet)
{
    return {{feet.x - playerRadius, feet.y, feet.z - playerRadius},
            {feet.x + playerRadius, feet.y + playerHeight, feet.z + playerRadius}};
}

VoxelRange OccupiedVoxels(const PlayerBounds& bounds)
{
    VoxelRange range{};
    for (int axis = 0; axis < 3; ++axis)
    {
        // A block touching the outside of the box is not inside it.
        range.first[axis] = static_cast<int>(std::floor((bounds.min[axis] + contactTolerance) / voxelSize));
        range.last[axis] = static_cast<int>(std::ceil((bounds.max[axis] - contactTolerance) / voxelSize)) - 1;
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

bool PlayerOverlapsTerrain(const Chunk* chunks, Vector3 feet)
{
    const VoxelRange range = OccupiedVoxels(BoundsAt(feet));
    for (int z = range.first[2]; z <= range.last[2]; ++z)
        for (int y = range.first[1]; y <= range.last[1]; ++y)
            for (int x = range.first[0]; x <= range.last[0]; ++x)
                if (WorldVoxelAt(chunks, {x, y, z}))
                    return true;

    return false;
}

float SweepPlayerAxis(const Chunk* chunks, Vector3 feet, int axis, float distance)
{
    if (distance == 0.0f)
        return 0.0f;

    const PlayerBounds bounds = BoundsAt(feet);
    const VoxelRange range = OccupiedVoxels(bounds);
    const int step = distance > 0.0f ? 1 : -1;
    const float leadingFace = step > 0 ? bounds.max[axis] : bounds.min[axis];
    const float first = step > 0 ? std::ceil((leadingFace - contactTolerance) / voxelSize)
                                 : std::floor((leadingFace + contactTolerance) / voxelSize);
    const int uAxis = (axis + 1) % 3;
    const int vAxis = (axis + 2) % 3;

    // Check each voxel plane crossed by the leading side of the player box.
    for (int plane = static_cast<int>(first);
         (plane * voxelSize - leadingFace) * step <= std::abs(distance) + contactTolerance;
         plane += step)
    {
        GridPosition block{};
        block[axis] = step > 0 ? plane : plane - 1;
        for (int v = range.first[vAxis]; v <= range.last[vAxis]; ++v)
        {
            block[vAxis] = v;
            for (int u = range.first[uAxis]; u <= range.last[uAxis]; ++u)
            {
                block[uAxis] = u;
                if (WorldVoxelAt(chunks, block))
                    return std::clamp(plane * voxelSize - leadingFace, std::min(0.0f, distance),
                                      std::max(0.0f, distance));
            }
        }
    }

    return distance;
}

void StepWalkingPlayer(Player& player, const Chunk* chunks, Vector3 direction, bool jumpPressed, float dt)
{
    constexpr float walkSpeed = 5.0f;
    constexpr float gravity = 22.0f;
    constexpr float jumpSpeed = 7.4f;
    constexpr float floorProbe = 0.015f;

    if (jumpPressed && player.verticalVelocity <= 0.0f &&
        SweepPlayerAxis(chunks, player.feet, 1, -floorProbe) > -floorProbe)
    {
        player.verticalVelocity = jumpSpeed;
    }

    player.feet.x += SweepPlayerAxis(chunks, player.feet, 0, direction.x * walkSpeed * dt);
    player.feet.z += SweepPlayerAxis(chunks, player.feet, 2, direction.z * walkSpeed * dt);

    const float rise = (player.verticalVelocity - 0.5f * gravity * dt) * dt;
    player.verticalVelocity -= gravity * dt;
    const float allowedRise = SweepPlayerAxis(chunks, player.feet, 1, rise);
    player.feet.y += allowedRise;
    if (allowedRise != rise)
        player.verticalVelocity = 0.0f;
}

Vector3 FindClearFeet(const Chunk* chunks, Vector3 feet)
{
    while (PlayerOverlapsTerrain(chunks, feet))
        feet.y = (std::floor(feet.y / voxelSize) + 1.0f) * voxelSize;

    return feet;
}

Vector3 SpawnFeet(const Chunk* chunks)
{
    Vector3 feet{24.5f, static_cast<float>(chunksY * chunkSize), 25.5f};
    feet.y += SweepPlayerAxis(chunks, feet, 1, -feet.y);
    return feet;
}

void MoveCameraToEye(Camera3D& camera, Vector3 eye)
{
    const Vector3 direction = Vector3Subtract(camera.target, camera.position);
    camera.position = eye;
    camera.target = Vector3Add(eye, direction);
}

void UpdatePlayer(const Chunk* chunks, Player& player, Camera3D& camera,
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
        return;

    if (IsKeyPressed(KEY_V))
    {
        player.flying = !player.flying;
        player.verticalVelocity = 0.0f;
        if (!player.flying)
            player.feet = FindClearFeet(chunks, Vector3Subtract(camera.position, eyeOffset));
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
    if (player.flying)
    {
        // UpdateCameraPro takes movement in forward, right, and up order.
        const float upInput = static_cast<float>(IsKeyDown(KEY_SPACE) - IsKeyDown(KEY_LEFT_CONTROL));
        const Vector3 movement = Vector3Normalize({forwardInput, rightInput, upInput});
        if (turned || Vector3LengthSqr(movement) > 0.0f)
            UpdateCameraPro(&camera, Vector3Scale(movement, flySpeed * dt), rotation, 0.0f);
        return;
    }

    if (turned)
        UpdateCameraPro(&camera, {}, rotation, 0.0f);

    const Vector3 view = Vector3Subtract(camera.target, camera.position);
    const Vector3 forward = Vector3Normalize({view.x, 0.0f, view.z});
    const Vector3 right{-forward.z, 0.0f, forward.x};
    const Vector3 direction = Vector3Normalize(Vector3Add(Vector3Scale(forward, forwardInput),
                                                        Vector3Scale(right, rightInput)));
    StepWalkingPlayer(player, chunks, direction, IsKeyPressed(KEY_SPACE), dt);
    if (player.feet.y < -12.0f)
    {
        player.feet = SpawnFeet(chunks);
        player.verticalVelocity = 0.0f;
    }
    MoveCameraToEye(camera, Vector3Add(player.feet, eyeOffset));
}

bool UploadChunkMesh(Mesh& mesh, const MeshData& data)
{
    const auto positionBytes = static_cast<unsigned int>(data.positions.size() * sizeof(float));
    const auto indexBytes = static_cast<unsigned int>(data.indices.size() * sizeof(unsigned short));
    const auto colorBytes = static_cast<unsigned int>(data.colors.size());

    mesh.vertices = static_cast<float*>(MemAlloc(positionBytes));
    mesh.indices = static_cast<unsigned short*>(MemAlloc(indexBytes));
    mesh.colors = static_cast<unsigned char*>(MemAlloc(colorBytes));
    if (mesh.vertices == nullptr || mesh.indices == nullptr || mesh.colors == nullptr)
    {
        MemFree(mesh.vertices);
        MemFree(mesh.indices);
        MemFree(mesh.colors);
        mesh = {};
        return false;
    }

    mesh.triangleCount = static_cast<int>(data.indices.size() / 3);
    mesh.vertexCount = static_cast<int>(data.positions.size() / 3);
    std::memcpy(mesh.vertices, data.positions.data(), positionBytes);
    std::memcpy(mesh.indices, data.indices.data(), indexBytes);
    std::memcpy(mesh.colors, data.colors.data(), colorBytes);
    UploadMesh(&mesh, false);
    return true;
}

void ReleaseChunkMeshes(std::vector<Mesh>& meshes)
{
    for (const Mesh& mesh : meshes)
        if (mesh.triangleCount > 0)
            UnloadMesh(mesh);
    meshes.clear();
}

bool BuildChunkMeshes(const Chunk* chunks, const Chunk& chunk, std::vector<Mesh>& meshes)
{
    try
    {
        const auto batches = BuildMeshData(chunks, chunk);
        meshes.resize(batches.size());
        for (std::size_t i = 0; i < batches.size(); ++i)
        {
            if (!UploadChunkMesh(meshes[i], batches[i]))
            {
                ReleaseChunkMeshes(meshes);
                return false;
            }
        }
        return true;
    }
    catch (const std::bad_alloc&)
    {
        ReleaseChunkMeshes(meshes);
        return false;
    }
}

int EditVoxels(Chunk* chunks, const BuildRegion& region, bool solid)
{
    if (!IsInsideWorld(region.origin))
        return 0;

    CellMask& cell = chunks[OwningChunkIndex(region.origin)].cells[LocalCellIndex(region.origin)];
    const CellMask mask = RegionMask(region);
    if (solid && (cell & mask) != 0)
        return 0;

    const CellMask previous = cell;
    const auto replacement = static_cast<CellMask>(solid ? cell | mask : cell & ~mask);
    if (previous == replacement)
        return 0;

    const AffectedChunks affected = GetAffectedChunks(region);
    std::array<std::vector<Mesh>, 4> replacements;
    cell = replacement;
    for (int i = 0; i < affected.count; ++i)
    {
        const Chunk& chunk = chunks[affected.indices[i]];
        if (!BuildChunkMeshes(chunks, chunk, replacements[i]))
        {
            cell = previous;
            for (int built = 0; built < i; ++built)
                ReleaseChunkMeshes(replacements[built]);
            TraceLog(LOG_WARNING, "Block edit rolled back because a chunk mesh could not be allocated");
            return 0;
        }
    }

    // Keep the old meshes until every replacement is ready to draw.
    for (int i = 0; i < affected.count; ++i)
    {
        auto& meshes = chunks[affected.indices[i]].meshes;
        meshes.swap(replacements[i]);
        ReleaseChunkMeshes(replacements[i]);
    }
    return affected.count;
}

void UnloadWorld(Chunk* chunks)
{
    for (int index = 0; index < chunkCount; ++index)
        ReleaseChunkMeshes(chunks[index].meshes);
    delete[] chunks;
}
}

int main()
{
    const int width = 800;
    const int height = 450;
    InitWindow(width, height, "Voxel Terrain");
    SetTargetFPS(60);

    Camera3D camera{};
    camera.up = {0.0f, 1.0f, 0.0f};
    camera.fovy = 45.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    Chunk* chunks = new (std::nothrow) Chunk[chunkCount];
    if (chunks == nullptr)
    {
        CloseWindow();
        return 1;
    }
    // Populate every chunk before checking any cross-chunk neighbors.
    GenerateTerrain(chunks);
    Player player{SpawnFeet(chunks)};
    camera.position = Vector3Add(player.feet, eyeOffset);
    camera.target = Vector3Add(camera.position, {0.0f, -0.3f, -1.0f});

    const double meshStart = GetTime();
    for (int index = 0; index < chunkCount; ++index)
    {
        Chunk& chunk = chunks[index];
        if (!BuildChunkMeshes(chunks, chunk, chunk.meshes))
        {
            UnloadWorld(chunks);
            CloseWindow();
            return 1;
        }
    }
    double meshBuildMs = (GetTime() - meshStart) * 1000.0;
    int rebuiltChunks = chunkCount;

    const Material material = LoadMaterialDefault();

    bool mouseCaptured = false;
    bool captureRequested = true;
    bool showWireframe = false;
    bool showPerformance = true;
    BuildSize buildSize = BuildSize::Standard;
    while (!WindowShouldClose())
    {
        if (IsKeyPressed(KEY_TAB))
            captureRequested = !captureRequested;
        UpdatePlayer(chunks, player, camera, captureRequested, mouseCaptured);
        if (IsKeyPressed(KEY_F))
            showWireframe = !showWireframe;
        if (IsKeyPressed(KEY_P))
            showPerformance = !showPerformance;
        if (IsKeyPressed(KEY_ONE))
            buildSize = BuildSize::Standard;
        else if (IsKeyPressed(KEY_TWO))
            buildSize = BuildSize::Half;
        else if (IsKeyPressed(KEY_THREE))
            buildSize = BuildSize::Quarter;

        std::optional<BlockHit> hit;
        if (mouseCaptured)
        {
            const Ray viewRay{camera.position, Vector3Subtract(camera.target, camera.position)};
            hit = RaycastBlocks(chunks, viewRay, editReach);
            if (hit)
            {
                const double editStart = GetTime();
                int editedChunks = 0;
                if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT))
                    editedChunks = EditVoxels(chunks, RegionAt(hit->block, buildSize), false);
                else if (IsMouseButtonPressed(MOUSE_BUTTON_RIGHT) && hit->placement)
                {
                    const BuildRegion placement = RegionAt(*hit->placement, buildSize);
                    const GridPosition cameraVoxel = VoxelContaining(camera.position);
                    const VoxelRange occupied = player.flying ? VoxelRange{cameraVoxel, cameraVoxel}
                                                            : OccupiedVoxels(BoundsAt(player.feet));
                    if (!RegionOverlapsVoxels(placement, occupied))
                        editedChunks = EditVoxels(chunks, placement, true);
                }

                if (editedChunks > 0)
                {
                    rebuiltChunks = editedChunks;
                    meshBuildMs = (GetTime() - editStart) * 1000.0;
                    hit = RaycastBlocks(chunks, viewRay, editReach);
                }
            }
        }

        BeginDrawing();
        ClearBackground(RAYWHITE);

        BeginMode3D(camera);
        if (showWireframe)
            rlEnableWireMode();

        int visibleChunks = 0;
        int triangleCount = 0;
        int vertexCount = 0;
        for (int index = 0; index < chunkCount; ++index)
        {
            const Chunk& chunk = chunks[index];
            if (chunk.meshes.empty())
                continue;

            ++visibleChunks;
            const auto [x, y, z] = chunk.origin;
            const Matrix transform = MatrixTranslate(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
            for (const Mesh& mesh : chunk.meshes)
            {
                triangleCount += mesh.triangleCount;
                vertexCount += mesh.vertexCount;
                DrawMesh(mesh, material, transform);
            }
        }

        if (showWireframe)
            rlDisableWireMode();
        if (hit)
        {
            const auto [origin, span] = RegionAt(hit->block, buildSize);
            const float size = span * voxelSize;
            const float radius = size * 0.5f;
            const Vector3 center{origin[0] * voxelSize + radius, origin[1] * voxelSize + radius,
                                 origin[2] * voxelSize + radius};
            const float outlineSize = size + 0.005f;
            DrawCubeWires(center, outlineSize, outlineSize, outlineSize, BLACK);
        }
        EndMode3D();

        if (mouseCaptured)
        {
            DrawLine(width / 2 - 6, height / 2, width / 2 + 6, height / 2, WHITE);
            DrawLine(width / 2, height / 2 - 6, width / 2, height / 2 + 6, WHITE);
        }

        DrawText(TextFormat("WASD  Move    %s    V  Mode: %s    Tab  Mouse",
                            player.flying ? "Space / Left Ctrl  Up / Down" : "Space  Jump",
                            player.flying ? "Fly" : "Walk"),
                 16, 16, 18, DARKGRAY);
        DrawText(TextFormat("Left click  Break    Right click  Place    F  Wireframe: %s    P  Performance: %s",
                            showWireframe ? "On" : "Off", showPerformance ? "On" : "Off"),
                 16, 40, 18, DARKGRAY);
        DrawText(TextFormat("1 / 2 / 3  Voxel size: %s", BuildSizeName(buildSize)),
                 16, 64, 18, DARKGRAY);
        if (showPerformance)
        {
            DrawRectangle(12, 88, 420, 96, Fade(RAYWHITE, 0.92f));
            DrawText(TextFormat("FPS: %d    Frame: %.2f ms", GetFPS(), GetFrameTime() * 1000.0),
                     20, 94, 18, DARKGRAY);
            DrawText(TextFormat("Quads: %d    Triangles: %d    Vertices: %d",
                                triangleCount / 2, triangleCount, vertexCount),
                     20, 116, 18, DARKGRAY);
            DrawText(TextFormat("Chunks drawn: %d / %d", visibleChunks, chunkCount),
                     20, 138, 18, DARKGRAY);
            DrawText(TextFormat("Last rebuild: %d chunks    %.2f ms", rebuiltChunks, meshBuildMs),
                     20, 160, 18, DARKGRAY);
        }
        EndDrawing();
    }

    if (mouseCaptured)
        EnableCursor();

    UnloadMaterial(material);
    UnloadWorld(chunks);
    CloseWindow();
    return 0;
}
