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
using BlockId = std::uint8_t;
using GridPosition = std::array<int, 3>;

using FaceMask = std::array<std::array<BlockId, chunkSize>, chunkSize>;

struct Chunk
{
    GridPosition origin{};
    BlockId blocks[chunkVolume]{};
    Mesh mesh{};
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

int BlockIndex(int x, int y, int z)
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
    return x >= 0 && x < chunksX * chunkSize &&
           y >= 0 && y < chunksY * chunkSize &&
           z >= 0 && z < chunksZ * chunkSize;
}

int OwningChunkIndex(const GridPosition& position)
{
    return ChunkIndex(position[0] / chunkSize, position[1] / chunkSize, position[2] / chunkSize);
}

int LocalBlockIndex(const GridPosition& position)
{
    return BlockIndex(position[0] % chunkSize, position[1] % chunkSize, position[2] % chunkSize);
}

BlockId WorldBlockAt(const Chunk* chunks, const GridPosition& position)
{
    if (!IsInsideWorld(position))
        return 0;

    return chunks[OwningChunkIndex(position)].blocks[LocalBlockIndex(position)];
}

GridPosition VoxelContaining(Vector3 point)
{
    return {static_cast<int>(std::floor(point.x)),
            static_cast<int>(std::floor(point.y)),
            static_cast<int>(std::floor(point.z))};
}

std::optional<BlockHit> RaycastBlocks(const Chunk* chunks, Ray ray, float reach)
{
    const Vector3 unitDirection = Vector3Normalize(ray.direction);
    const std::array<double, 3> direction{unitDirection.x, unitDirection.y, unitDirection.z};
    const std::array<double, 3> origin{ray.position.x, ray.position.y, ray.position.z};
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
        if (WorldBlockAt(chunks, cell) != 0)
        {
            BlockHit hit{cell, std::nullopt};
            for (int axis = 0; axis < 3; ++axis)
            {
                if (!crossed[axis])
                    continue;

                auto neighbor = cell;
                neighbor[axis] -= step[axis];
                if (IsInsideWorld(neighbor) && WorldBlockAt(chunks, neighbor) == 0)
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

AffectedChunks GetAffectedChunks(const GridPosition& position)
{
    AffectedChunks affected;
    affected.indices[affected.count++] = OwningChunkIndex(position);
    for (int axis = 0; axis < 3; ++axis)
    {
        const int local = position[axis] % chunkSize;
        auto neighbor = position;
        if (local == 0)
            --neighbor[axis];
        else if (local == chunkSize - 1)
            ++neighbor[axis];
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
                    chunk.blocks[BlockIndex(x, y, z)] = y < filled ? BlockId{1} : BlockId{0};
            }
        }
    }
}

FaceMask BuildFaceMask(const Chunk* chunks, const Chunk& chunk, int axis, int slice, int direction)
{
    FaceMask mask{};
    for (int v = 0; v < chunkSize; ++v)
    {
        for (int u = 0; u < chunkSize; ++u)
        {
            GridPosition position{};
            position[axis] = slice;
            position[(axis + 1) % 3] = u;
            position[(axis + 2) % 3] = v;

            const auto [x, y, z] = position;
            const BlockId block = chunk.blocks[BlockIndex(x, y, z)];
            if (block == 0)
                continue;

            GridPosition neighbor{chunk.origin[0] + x, chunk.origin[1] + y, chunk.origin[2] + z};
            neighbor[axis] += direction;
            if (WorldBlockAt(chunks, neighbor) == 0)
                mask[v][u] = block;
        }
    }

    return mask;
}

void AppendQuad(MeshData& data, std::array<float, 3> origin, int axis, int direction, int width, int height)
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

void AppendGreedySlice(MeshData& data, FaceMask& mask, int axis, int plane, int direction)
{
    for (int v = 0; v < chunkSize; ++v)
    {
        for (int u = 0; u < chunkSize; ++u)
        {
            const BlockId block = mask[v][u];
            if (block == 0)
                continue;

            int width = 1;
            while (u + width < chunkSize && mask[v][u + width] == block)
                ++width;

            int height = 1;
            while (v + height < chunkSize)
            {
                const auto rowStart = mask[v + height].begin() + u;
                if (!std::all_of(rowStart, rowStart + width, [block](BlockId cell) { return cell == block; }))
                    break;
                ++height;
            }

            std::array<float, 3> origin{};
            origin[axis] = static_cast<float>(plane);
            origin[(axis + 1) % 3] = static_cast<float>(u);
            origin[(axis + 2) % 3] = static_cast<float>(v);
            AppendQuad(data, origin, axis, direction, width, height);

            // Clear the rectangle so its faces are only emitted once.
            for (int row = v; row < v + height; ++row)
                std::fill_n(mask[row].begin() + u, width, BlockId{0});
            u += width - 1;
        }
    }
}

MeshData BuildMeshData(const Chunk* chunks, const Chunk& chunk)
{
    MeshData data;
    for (int axis = 0; axis < 3; ++axis)
    {
        for (int direction : {-1, 1})
        {
            for (int slice = 0; slice < chunkSize; ++slice)
            {
                auto mask = BuildFaceMask(chunks, chunk, axis, slice, direction);
                const int plane = slice + (direction > 0 ? 1 : 0);
                AppendGreedySlice(data, mask, axis, plane, direction);
            }
        }
    }

    return data;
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
        range.first[axis] = static_cast<int>(std::floor(bounds.min[axis] + contactTolerance));
        range.last[axis] = static_cast<int>(std::ceil(bounds.max[axis] - contactTolerance)) - 1;
    }
    return range;
}

bool PlayerOverlapsBlock(Vector3 feet, const GridPosition& block)
{
    const VoxelRange range = OccupiedVoxels(BoundsAt(feet));
    return block[0] >= range.first[0] && block[0] <= range.last[0] &&
           block[1] >= range.first[1] && block[1] <= range.last[1] &&
           block[2] >= range.first[2] && block[2] <= range.last[2];
}

bool PlayerOverlapsTerrain(const Chunk* chunks, Vector3 feet)
{
    const VoxelRange range = OccupiedVoxels(BoundsAt(feet));
    for (int z = range.first[2]; z <= range.last[2]; ++z)
        for (int y = range.first[1]; y <= range.last[1]; ++y)
            for (int x = range.first[0]; x <= range.last[0]; ++x)
                if (WorldBlockAt(chunks, {x, y, z}) != 0)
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
    const float first = step > 0 ? std::ceil(leadingFace - contactTolerance)
                                 : std::floor(leadingFace + contactTolerance);
    const int uAxis = (axis + 1) % 3;
    const int vAxis = (axis + 2) % 3;

    // Check each voxel plane crossed by the leading side of the player box.
    for (int plane = static_cast<int>(first);
         (plane - leadingFace) * step <= std::abs(distance) + contactTolerance;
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
                if (WorldBlockAt(chunks, block) != 0)
                    return std::clamp(plane - leadingFace, std::min(0.0f, distance), std::max(0.0f, distance));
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
        feet.y = std::floor(feet.y) + 1.0f;

    return feet;
}

Vector3 SpawnFeet(const Chunk* chunks)
{
    constexpr int x = 24;
    constexpr int z = 25;
    for (int y = chunksY * chunkSize - 1; y >= 0; --y)
        if (WorldBlockAt(chunks, {x, y, z}) != 0)
            return {x + 0.5f, y + 1.0f, z + 0.5f};

    return {x + 0.5f, static_cast<float>(TerrainHeight(x, z)), z + 0.5f};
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
    if (data.indices.empty())
        return true;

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

bool BuildChunkMesh(const Chunk* chunks, const Chunk& chunk, Mesh& mesh)
{
    try
    {
        return UploadChunkMesh(mesh, BuildMeshData(chunks, chunk));
    }
    catch (const std::bad_alloc&)
    {
        return false;
    }
}

void ReleaseChunkMesh(const Mesh& mesh)
{
    if (mesh.triangleCount > 0)
        UnloadMesh(mesh);
}

int EditBlock(Chunk* chunks, const GridPosition& position, BlockId replacement)
{
    if (!IsInsideWorld(position))
        return 0;

    BlockId& block = chunks[OwningChunkIndex(position)].blocks[LocalBlockIndex(position)];
    const BlockId previous = block;
    if (previous == replacement)
        return 0;

    const AffectedChunks affected = GetAffectedChunks(position);
    std::array<Mesh, 4> replacements{};
    block = replacement;
    for (int i = 0; i < affected.count; ++i)
    {
        const Chunk& chunk = chunks[affected.indices[i]];
        if (!BuildChunkMesh(chunks, chunk, replacements[i]))
        {
            block = previous;
            for (int built = 0; built < i; ++built)
                ReleaseChunkMesh(replacements[built]);
            TraceLog(LOG_WARNING, "Block edit rolled back because a chunk mesh could not be allocated");
            return 0;
        }
    }

    // Keep the old meshes until every replacement is ready to draw.
    for (int i = 0; i < affected.count; ++i)
    {
        Mesh& mesh = chunks[affected.indices[i]].mesh;
        ReleaseChunkMesh(mesh);
        mesh = replacements[i];
    }
    return affected.count;
}

void UnloadWorld(Chunk* chunks)
{
    for (int index = 0; index < chunkCount; ++index)
        ReleaseChunkMesh(chunks[index].mesh);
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
        if (!BuildChunkMesh(chunks, chunk, chunk.mesh))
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
    while (!WindowShouldClose())
    {
        if (IsKeyPressed(KEY_TAB))
            captureRequested = !captureRequested;
        UpdatePlayer(chunks, player, camera, captureRequested, mouseCaptured);
        if (IsKeyPressed(KEY_F))
            showWireframe = !showWireframe;
        if (IsKeyPressed(KEY_P))
            showPerformance = !showPerformance;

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
                    editedChunks = EditBlock(chunks, hit->block, 0);
                else if (IsMouseButtonPressed(MOUSE_BUTTON_RIGHT) && hit->placement)
                {
                    const GridPosition& placement = *hit->placement;
                    const bool overlapsPlayer = player.flying ? placement == VoxelContaining(camera.position)
                                                              : PlayerOverlapsBlock(player.feet, placement);
                    if (!overlapsPlayer)
                        editedChunks = EditBlock(chunks, placement, 1);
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
            if (chunk.mesh.triangleCount == 0)
                continue;

            ++visibleChunks;
            triangleCount += chunk.mesh.triangleCount;
            vertexCount += chunk.mesh.vertexCount;
            const auto [x, y, z] = chunk.origin;
            DrawMesh(chunk.mesh, material, MatrixTranslate(static_cast<float>(x),
                                                            static_cast<float>(y),
                                                            static_cast<float>(z)));
        }

        if (showWireframe)
            rlDisableWireMode();
        if (hit)
        {
            const auto [x, y, z] = hit->block;
            DrawCubeWires({x + 0.5f, y + 0.5f, z + 0.5f}, 1.01f, 1.01f, 1.01f, BLACK);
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
        if (showPerformance)
        {
            DrawRectangle(12, 64, 420, 96, Fade(RAYWHITE, 0.92f));
            DrawText(TextFormat("FPS: %d    Frame: %.2f ms", GetFPS(), GetFrameTime() * 1000.0),
                     20, 70, 18, DARKGRAY);
            DrawText(TextFormat("Quads: %d    Triangles: %d    Vertices: %d",
                                triangleCount / 2, triangleCount, vertexCount),
                     20, 92, 18, DARKGRAY);
            DrawText(TextFormat("Chunks drawn: %d / %d", visibleChunks, chunkCount),
                     20, 114, 18, DARKGRAY);
            DrawText(TextFormat("Last rebuild: %d chunks    %.2f ms", rebuiltChunks, meshBuildMs),
                     20, 136, 18, DARKGRAY);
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
