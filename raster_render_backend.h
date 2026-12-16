#pragma once

#include <array>
#include <cstdint>
#include <filesystem>

#include "hdr_pipeline.h"
#include "raylib.h"

struct AtmosphereSettings
{
    float sunElevation = 27.0f;
    float sunAzimuth = 30.0f;
    float fogDensity = 0.0038f;
    float heightFalloff = 0.006f;
    float ambientIntensity = 0.85f;
    bool shadows = true;
    int shadowResolution = 1024;
};

class RasterRenderBackend
{
public:
    explicit RasterRenderBackend(const std::filesystem::path& textureFolder = "textures");
    ~RasterRenderBackend();

    RasterRenderBackend(const RasterRenderBackend&) = delete;
    RasterRenderBackend& operator=(const RasterRenderBackend&) = delete;

    bool IsReady() const;
    void UpdateAtmosphere(const AtmosphereSettings& settings, Vector3 eye, Vector3 fogDisk);
    using DrawShadowCasters = void (*)(const void*, const Material&, const Matrix&, BoundingBox);
    void UpdateShadows(const AtmosphereSettings& settings, const Camera3D& camera, float aspect,
                       bool wireframe, std::uint64_t terrainRevision, std::uint64_t editRevision,
                       DrawShadowCasters drawCasters, const void* context);
    void DrawSky() const;
    bool BeginScene(int width, int height);
    void CopyOpaque(bool underwater);
    void Present(const Camera3D& camera, bool underwater);
    const Material& TerrainMaterial() const;
    const Material& TransparentMaterial() const;
    const Material& DepthMaterial() const;
    const Material& ItemMaterial(bool preview) const;
    void BindItemTextures(bool enabled) const;
    void ClearViewmodelDepth() const;
    void SetWireDepthPass(bool enabled) const;
    void Unload();

private:
    struct SkyUniforms
    {
        int sunDir;
        int sunElevation;
    };

    struct ShadowCascade
    {
        RenderTexture2D target{};
        Matrix viewProjection{};
        Vector3 center{};
        float extent = 0.0f;
        double updatedAt = 0.0;
        std::uint64_t terrainRevision = 0;
        std::uint64_t editRevision = 0;
        bool valid = false;
    };

    void ReleaseShadowTargets();
    void ConfigureShadowTargets(int resolution);

    Mesh skyMesh{};
    Material skyMaterial{};
    Material transparentMaterial{};
    Material terrainMaterial{};
    Material depthMaterial{};
    Material itemMaterial{};
    int itemPreviewUniform = -1;
    unsigned int blockTextures = 0;
    SkyUniforms skyUniforms{};
    SkyUniforms terrainSkyUniforms{};
    int eyeUniform = -1;
    int sunColorUniform = -1;
    int skyAmbientUniform = -1;
    int groundBounceUniform = -1;
    int fogDensityUniform = -1;
    int heightFalloffUniform = -1;
    int fogDiskUniform = -1;
    SkyUniforms transparentSkyUniforms{};
    int transparentEyeUniform = -1;
    int transparentFogDensityUniform = -1;
    int transparentHeightFalloffUniform = -1;
    int transparentFogDiskUniform = -1;
    int transparentTimeUniform = -1;
    int transparentClipUniform = -1;
    int transparentUnderwaterUniform = -1;
    int shadowEnabledUniform = -1;
    int cameraForwardUniform = -1;
    int shadowTexelUniform = -1;
    int nearShadowMatrixUniform = -1;
    int farShadowMatrixUniform = -1;
    std::array<ShadowCascade, 2> cascades{};
    int allocatedShadowResolution = 0;
    Vector3 sunDirection{};
    Vector3 lastShadowSun{};
    HdrPipeline hdr;
};

class AtmosphereControls
{
public:
    void Update(AtmosphereSettings& settings, int screenWidth, bool interactive);
    void Draw(const AtmosphereSettings& settings, int screenWidth) const;

private:
    int dragging = -1;
};
