#include "terrain_gpu_upload.h"

#include <cstring>

#include "rlgl.h"

namespace
{
struct TerrainVertex
{
    float position[3];
    float normal[3];
    unsigned char color[4];
};

int VertexCapacity(int count)
{
    int capacity = 64;
    while (capacity < count)
        capacity += (capacity / 2 + 3) & ~3;
    return capacity;
}

int IndexBytes(int capacity)
{
    return capacity * 3;
}

std::size_t BufferBytes(int capacity)
{
    return IndexBytes(capacity) + capacity * sizeof(TerrainVertex);
}

#ifdef _WIN32
#define TERRAIN_GL_CALL __stdcall
#else
#define TERRAIN_GL_CALL
#endif

struct FenceApi
{
    using Create = void* (TERRAIN_GL_CALL*)(unsigned int, unsigned int);
    using Poll = unsigned int (TERRAIN_GL_CALL*)(void*, unsigned int, std::uint64_t);
    using Delete = void (TERRAIN_GL_CALL*)(void*);

    Create create = reinterpret_cast<Create>(rlGetProcAddress("glFenceSync"));
    Poll poll = reinterpret_cast<Poll>(rlGetProcAddress("glClientWaitSync"));
    Delete remove = reinterpret_cast<Delete>(rlGetProcAddress("glDeleteSync"));
};

const FenceApi& SyncApi()
{
    static const FenceApi api;
    return api;
}
}

std::vector<unsigned char> PackTerrainMesh(const Mesh& mesh)
{
    // Terrain batches contain four vertices and six indices per quad.
    if (mesh.vertexCount == 0 || mesh.triangleCount * 2 != mesh.vertexCount)
        return {};

    const int capacity = VertexCapacity(mesh.vertexCount);
    std::vector<unsigned char> data(BufferBytes(capacity));
    std::memcpy(data.data(), mesh.indices, mesh.triangleCount * 3 * sizeof(unsigned short));
    auto* output = data.data() + IndexBytes(capacity);
    for (int i = 0; i < mesh.vertexCount; ++i)
    {
        TerrainVertex vertex;
        std::memcpy(vertex.position, mesh.vertices + 3 * i, sizeof(vertex.position));
        std::memcpy(vertex.normal, mesh.normals + 3 * i, sizeof(vertex.normal));
        std::memcpy(vertex.color, mesh.colors + 4 * i, sizeof(vertex.color));
        std::memcpy(output, &vertex, sizeof(vertex));
        output += sizeof(vertex);
    }
    return data;
}

TerrainGpuUploads::~TerrainGpuUploads()
{
    Unload();
}

void TerrainGpuUploads::BeginFrame()
{
    frameFence = 0;
    if (fenceCount == 0)
        return;

    constexpr unsigned int flushCommands = 0x00000001;
    constexpr unsigned int alreadySignaled = 0x911A;
    constexpr unsigned int conditionSatisfied = 0x911C;
    const auto& api = SyncApi();
    while (fenceCount > 0)
    {
        const auto& fence = fences[fenceHead];
        const unsigned int status = api.poll(fence.handle, flushCommands, 0);
        if (status != alreadySignaled && status != conditionSatisfied)
            break;
        completedFence = fence.sequence;
        api.remove(fence.handle);
        fenceHead = (fenceHead + 1) % maxSlots;
        --fenceCount;
    }
}

void TerrainGpuUploads::Upload(Mesh& mesh, const std::vector<unsigned char>& packed)
{
    if (!packed.empty())
    {
        for (std::size_t i = 0; i < slotCount; ++i)
        {
            const Slot slot = slots[i];
            if (slot.bytes != packed.size() || slot.fence > completedFence)
                continue;
            mesh.vaoId = slot.vao;
            mesh.vboId = slot.vbos;
            rlUpdateVertexBuffer(mesh.vboId[RL_DEFAULT_SHADER_ATTRIB_LOCATION_POSITION], packed.data(),
                                 static_cast<int>(packed.size()), 0);
            spareBytes -= slot.bytes;
            slots[i] = slots[--slotCount];
            ++reused;
            return;
        }

        const unsigned int vao = rlLoadVertexArray();
        if (vao && rlEnableVertexArray(vao))
        {
            // Raylib owns the VBO table after upload. This covers its optional skinning slots too.
            constexpr int vboSlots = RL_DEFAULT_SHADER_ATTRIB_LOCATION_BONEWEIGHTS + 1;
            auto* vbos = static_cast<unsigned int*>(MemAlloc(vboSlots * sizeof(unsigned int)));
            if (vbos)
            {
                // Published meshes are immutable. Only overwrite a buffer after its retirement fence signals.
                const auto buffer = rlLoadVertexBuffer(packed.data(), static_cast<int>(packed.size()), false);
                if (buffer)
                {
                    const int vertices = IndexBytes(VertexCapacity(mesh.vertexCount));
                    rlSetVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_POSITION, 3, RL_FLOAT, false,
                                         sizeof(TerrainVertex), vertices + offsetof(TerrainVertex, position));
                    rlEnableVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_POSITION);
                    rlSetVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_NORMAL, 3, RL_FLOAT, false,
                                         sizeof(TerrainVertex), vertices + offsetof(TerrainVertex, normal));
                    rlEnableVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_NORMAL);
                    rlSetVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_COLOR, 4, RL_UNSIGNED_BYTE, true,
                                         sizeof(TerrainVertex), vertices + offsetof(TerrainVertex, color));
                    rlEnableVertexAttribute(RL_DEFAULT_SHADER_ATTRIB_LOCATION_COLOR);
                    rlEnableVertexBufferElement(buffer);
                    rlDisableVertexArray();
                    std::memset(vbos, 0, vboSlots * sizeof(unsigned int));
                    // The VAO describes all attributes. Record the shared buffer once so raylib deletes it once.
                    vbos[RL_DEFAULT_SHADER_ATTRIB_LOCATION_POSITION] = buffer;
                    mesh.vaoId = vao;
                    mesh.vboId = vbos;
                    ++allocated;
                    return;
                }
                MemFree(vbos);
            }
            rlDisableVertexArray();
        }
        if (vao)
            rlUnloadVertexArray(vao);
    }
    UploadMesh(&mesh, false);
}

void TerrainGpuUploads::Retire(Mesh mesh)
{
    const bool packed = mesh.vaoId && mesh.vboId && mesh.indices &&
                        mesh.vboId[RL_DEFAULT_SHADER_ATTRIB_LOCATION_INDICES] == 0;
    const std::size_t bytes = BufferBytes(VertexCapacity(mesh.vertexCount));
    if (packed && bytes + spareBytes <= maxSpareBytes && slotCount < maxSlots)
    {
        const auto& api = SyncApi();
        if (frameFence == 0 && api.create && api.poll && api.remove && fenceCount < maxSlots)
        {
            constexpr unsigned int gpuCommandsComplete = 0x9117;
            if (void* handle = api.create(gpuCommandsComplete, 0))
            {
                frameFence = ++nextFence;
                fences[(fenceHead + fenceCount++) % maxSlots] = {handle, frameFence};
            }
        }
        if (frameFence != 0)
        {
            slots[slotCount++] = {mesh.vaoId, mesh.vboId, bytes, frameFence};
            spareBytes += bytes;
            mesh.vaoId = 0;
            mesh.vboId = nullptr;
        }
    }
    UnloadMesh(mesh);
}

void TerrainGpuUploads::Unload()
{
    if (IsWindowReady())
    {
        for (std::size_t i = 0; i < slotCount; ++i)
        {
            Mesh mesh{};
            mesh.vaoId = slots[i].vao;
            mesh.vboId = slots[i].vbos;
            UnloadMesh(mesh);
        }
        if (fenceCount > 0)
            for (std::size_t i = 0; i < fenceCount; ++i)
                SyncApi().remove(fences[(fenceHead + i) % maxSlots].handle);
    }
    slotCount = spareBytes = fenceHead = fenceCount = 0;
    frameFence = completedFence = nextFence = 0;
}
