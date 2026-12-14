#pragma once

#include <array>

#include "raylib.h"

class HdrPipeline
{
public:
    HdrPipeline();
    ~HdrPipeline();
    HdrPipeline(const HdrPipeline&) = delete;
    HdrPipeline& operator=(const HdrPipeline&) = delete;

    bool IsReady() const;
    bool BeginScene(int width, int height);
    const RenderTexture2D& CopyOpaque();
    void Present(const Camera3D& camera, bool underwater);
    void Unload();

private:
    struct Filter
    {
        Shader shader{};
        int offset = -1;
    };

    bool Resize(int width, int height);
    void ReleaseTargets();
    void Draw(Shader shader, Texture2D source, Texture2D second = {}, Texture2D third = {}) const;

    RenderTexture2D scene{};
    RenderTexture2D opaque{};
    RenderTexture2D display{};
    std::array<RenderTexture2D, 4> down{};
    std::array<RenderTexture2D, 3> up{};
    unsigned int vao = 0;
    Filter threshold{};
    Filter downsample{};
    Filter upsample{};
    Shader tonemap{};
    Shader fxaa{};
    int clipUniform = -1;
    int eyeHeightUniform = -1;
    int waterLevelUniform = -1;
    int underwaterUniform = -1;
    int inverseViewProjectionUniform = -1;
    Matrix inverseViewProjection{};
};
