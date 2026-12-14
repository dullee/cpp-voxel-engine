#pragma once

#include "raylib.h"

struct AtmosphereSettings
{
    float sunElevation = 27.0f;
    float sunAzimuth = 30.0f;
    float fogDensity = 0.0038f;
    float heightFalloff = 0.006f;
    float ambientIntensity = 0.85f;
};

class RasterRenderBackend
{
public:
    RasterRenderBackend();
    ~RasterRenderBackend();

    RasterRenderBackend(const RasterRenderBackend&) = delete;
    RasterRenderBackend& operator=(const RasterRenderBackend&) = delete;

    bool IsReady() const;
    void UpdateAtmosphere(const AtmosphereSettings& settings, Vector3 eye, Vector3 fogDisk);
    void DrawSky() const;
    const Material& TerrainMaterial() const;
    const Material& DepthMaterial() const;
    void SetWireDepthPass(bool enabled) const;
    void Unload();

private:
    struct SkyUniforms
    {
        int sunDir;
        int sunElevation;
    };

    Mesh skyMesh{};
    Material skyMaterial{};
    Material terrainMaterial{};
    Material depthMaterial{};
    SkyUniforms skyUniforms{};
    SkyUniforms terrainSkyUniforms{};
    int eyeUniform = -1;
    int sunColorUniform = -1;
    int skyAmbientUniform = -1;
    int groundBounceUniform = -1;
    int fogDensityUniform = -1;
    int heightFalloffUniform = -1;
    int fogDiskUniform = -1;
};

class AtmosphereControls
{
public:
    void Update(AtmosphereSettings& settings, int screenWidth, bool interactive);
    void Draw(const AtmosphereSettings& settings, int screenWidth) const;

private:
    int dragging = -1;
};
