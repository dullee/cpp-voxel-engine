#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "raylib.h"

// Terrain quad indices start at byte zero. Interleaved vertices follow the reserved index range.
std::vector<unsigned char> PackTerrainMesh(const Mesh& mesh);

class TerrainGpuUploads
{
public:
    TerrainGpuUploads() = default;
    ~TerrainGpuUploads();
    TerrainGpuUploads(const TerrainGpuUploads&) = delete;
    TerrainGpuUploads& operator=(const TerrainGpuUploads&) = delete;

    void BeginFrame();
    void Upload(Mesh& mesh, const std::vector<unsigned char>& packed);
    void Retire(Mesh mesh);
    void Unload();

    int Reused() const { return reused; }
    int Allocated() const { return allocated; }

private:
    static constexpr std::size_t maxSlots = 384;
    static constexpr std::size_t maxSpareBytes = 24 * 1024 * 1024;

    struct Slot
    {
        unsigned int vao;
        unsigned int* vbos;
        std::size_t bytes;
        std::uint64_t fence;
    };

    struct Fence
    {
        void* handle;
        std::uint64_t sequence;
    };

    std::array<Slot, maxSlots> slots{};
    std::array<Fence, maxSlots> fences{};
    std::size_t slotCount = 0;
    std::size_t spareBytes = 0;
    std::size_t fenceHead = 0;
    std::size_t fenceCount = 0;
    std::uint64_t nextFence = 0;
    std::uint64_t frameFence = 0;
    std::uint64_t completedFence = 0;
    int reused = 0;
    int allocated = 0;
};
