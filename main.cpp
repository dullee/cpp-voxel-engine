#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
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

int BlockIndex(int x, int y, int z)
{
    return x + chunkSize * (y + chunkSize * z);
}

int ChunkIndex(int x, int y, int z)
{
    return x + chunksX * (y + chunksY * z);
}

BlockId WorldBlockAt(const Chunk* chunks, const GridPosition& position)
{
    const auto [x, y, z] = position;
    if (x < 0 || x >= chunksX * chunkSize ||
        y < 0 || y >= chunksY * chunkSize ||
        z < 0 || z >= chunksZ * chunkSize)
    {
        return 0;
    }

    const Chunk& chunk = chunks[ChunkIndex(x / chunkSize, y / chunkSize, z / chunkSize)];
    return chunk.blocks[BlockIndex(x % chunkSize, y % chunkSize, z % chunkSize)];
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

void UpdateFlyCamera(Camera3D& camera, bool& mouseCaptured)
{
    constexpr float moveSpeed = 15.0f;
    constexpr float lookSensitivity = 0.17f;

    const bool focused = IsWindowFocused();
    const bool wantsMouseLook = focused && IsMouseButtonDown(MOUSE_BUTTON_RIGHT);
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

    // UpdateCameraPro takes movement in forward, right, and up order.
    Vector3 movement{
        static_cast<float>(IsKeyDown(KEY_W) - IsKeyDown(KEY_S)),
        static_cast<float>(IsKeyDown(KEY_D) - IsKeyDown(KEY_A)),
        static_cast<float>(IsKeyDown(KEY_SPACE) - IsKeyDown(KEY_LEFT_CONTROL))
    };
    movement = Vector3Scale(Vector3Normalize(movement), moveSpeed * GetFrameTime());

    const Vector3 rotation{
        mouseDelta.x * lookSensitivity,
        mouseDelta.y * lookSensitivity,
        0.0f
    };
    UpdateCameraPro(&camera, movement, rotation, 0.0f);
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

void UnloadWorld(Chunk* chunks)
{
    for (int index = 0; index < chunkCount; ++index)
    {
        if (chunks[index].mesh.triangleCount > 0)
            UnloadMesh(chunks[index].mesh);
    }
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
    camera.position = {69.0f, 52.0f, 68.0f};
    camera.target = {24.0f, 10.0f, 24.0f};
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

    int visibleChunks = 0;
    int triangleCount = 0;
    int vertexCount = 0;
    const double meshStart = GetTime();
    for (int index = 0; index < chunkCount; ++index)
    {
        Chunk& chunk = chunks[index];
        const MeshData data = BuildMeshData(chunks, chunk);
        if (!UploadChunkMesh(chunk.mesh, data))
        {
            UnloadWorld(chunks);
            CloseWindow();
            return 1;
        }

        visibleChunks += chunk.mesh.triangleCount > 0;
        triangleCount += chunk.mesh.triangleCount;
        vertexCount += chunk.mesh.vertexCount;
    }
    const double meshBuildMs = (GetTime() - meshStart) * 1000.0;

    const Material material = LoadMaterialDefault();

    bool mouseCaptured = false;
    bool showWireframe = false;
    bool showPerformance = true;
    while (!WindowShouldClose())
    {
        UpdateFlyCamera(camera, mouseCaptured);
        if (IsKeyPressed(KEY_F))
            showWireframe = !showWireframe;
        if (IsKeyPressed(KEY_P))
            showPerformance = !showPerformance;

        BeginDrawing();
        ClearBackground(RAYWHITE);

        BeginMode3D(camera);
        if (showWireframe)
            rlEnableWireMode();

        for (int index = 0; index < chunkCount; ++index)
        {
            const Chunk& chunk = chunks[index];
            if (chunk.mesh.triangleCount == 0)
                continue;

            const auto [x, y, z] = chunk.origin;
            DrawMesh(chunk.mesh, material, MatrixTranslate(static_cast<float>(x),
                                                            static_cast<float>(y),
                                                            static_cast<float>(z)));
        }

        if (showWireframe)
            rlDisableWireMode();
        EndMode3D();

        DrawText("WASD  Move    Space / Left Ctrl  Up / Down    Hold Right Mouse  Look",
                 16, 16, 18, DARKGRAY);
        DrawText(TextFormat("F  Wireframe: %s    P  Performance: %s",
                            showWireframe ? "On" : "Off", showPerformance ? "On" : "Off"),
                 16, 40, 18, DARKGRAY);
        if (showPerformance)
        {
            DrawRectangle(12, 64, 420, 74, Fade(RAYWHITE, 0.92f));
            DrawText(TextFormat("FPS: %d    Frame: %.2f ms", GetFPS(), GetFrameTime() * 1000.0),
                     20, 70, 18, DARKGRAY);
            DrawText(TextFormat("Quads: %d    Triangles: %d    Vertices: %d",
                                triangleCount / 2, triangleCount, vertexCount),
                     20, 92, 18, DARKGRAY);
            DrawText(TextFormat("Chunks drawn: %d / %d    Mesh + upload: %.2f ms",
                                visibleChunks, chunkCount, meshBuildMs), 20, 114, 18, DARKGRAY);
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
