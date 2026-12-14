#include "hdr_pipeline.h"

#include <algorithm>

#include "raymath.h"
#include "rlgl.h"
#include "terrain.h"

namespace
{
constexpr char fullscreenVertex[] = R"glsl(#version 330
out vec2 uv;
void main()
{
    uv = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
)glsl";

constexpr char thresholdFragment[] = R"glsl(#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D source;
uniform vec2 offset;

vec3 bright(vec2 at)
{
    vec3 radiance = texture(source, at).rgb;
    float peak = max(max(radiance.r, radiance.g), radiance.b);
    return radiance * (max(peak - 1.0, 0.0) / max(peak, 0.0001));
}

void main()
{
    vec3 result = bright(uv) * 4.0;
    result += bright(uv + offset);
    result += bright(uv - offset);
    result += bright(uv + vec2(offset.x, -offset.y));
    result += bright(uv + vec2(-offset.x, offset.y));
    color = vec4(result * 0.125, 1.0);
}
)glsl";

constexpr char downFragment[] = R"glsl(#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D source;
uniform vec2 offset;

void main()
{
    vec3 result = texture(source, uv).rgb * 4.0;
    result += texture(source, uv + offset).rgb;
    result += texture(source, uv - offset).rgb;
    result += texture(source, uv + vec2(offset.x, -offset.y)).rgb;
    result += texture(source, uv + vec2(-offset.x, offset.y)).rgb;
    color = vec4(result * 0.125, 1.0);
}
)glsl";

constexpr char upFragment[] = R"glsl(#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D source;
uniform sampler2D second;
uniform vec2 offset;

void main()
{
    vec3 result = texture(source, uv + vec2(offset.x * 2.0, 0.0)).rgb;
    result += texture(source, uv - vec2(offset.x * 2.0, 0.0)).rgb;
    result += texture(source, uv + vec2(0.0, offset.y * 2.0)).rgb;
    result += texture(source, uv - vec2(0.0, offset.y * 2.0)).rgb;
    result += texture(source, uv + offset).rgb * 2.0;
    result += texture(source, uv - offset).rgb * 2.0;
    result += texture(source, uv + vec2(offset.x, -offset.y)).rgb * 2.0;
    result += texture(source, uv + vec2(-offset.x, offset.y)).rgb * 2.0;
    color = vec4(texture(second, uv).rgb + result * (0.75 / 12.0), 1.0);
}
)glsl";

constexpr char tonemapFragment[] = R"glsl(#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D source;
uniform sampler2D second;
uniform sampler2D third;
uniform bool underwater;
uniform float eyeHeight;
uniform float waterLevel;
uniform vec2 clipPlanes;
uniform mat4 inverseViewProjection;

vec3 aces(vec3 x)
{
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main()
{
    vec3 linear = texture(source, uv).rgb + texture(second, uv).rgb * 0.19;
    if (underwater)
    {
        float depth = texture(third, uv).r;
        float viewDepth = clipPlanes.x * clipPlanes.y / (clipPlanes.y - depth * (clipPlanes.y - clipPlanes.x));
        vec4 origin = inverseViewProjection * vec4(uv * 2.0 - 1.0, -1.0, 1.0);
        vec4 next = inverseViewProjection * vec4(uv * 2.0 - 1.0, 0.0, 1.0);
        vec3 ray = (next.xyz / next.w - origin.xyz / origin.w) / clipPlanes.x;
        float exitDepth = ray.y > 0.0001 ? max(waterLevel - eyeHeight, 0.0) / ray.y : clipPlanes.y;
        float distanceInWater = min(exitDepth, viewDepth) * length(ray);
        vec3 transmittance = exp(-vec3(0.32, 0.15, 0.105) * distanceInWater);
        linear = mix(vec3(0.016, 0.090, 0.134), linear, transmittance);
    }
    color = vec4(pow(aces(max(linear, vec3(0.0))), vec3(1.0 / 2.2)), 1.0);
}
)glsl";

constexpr char fxaaFragment[] = R"glsl(#version 330
in vec2 uv;
out vec4 color;
uniform sampler2D source;

float luma(vec3 value) { return dot(value, vec3(0.299, 0.587, 0.114)); }

void main()
{
    vec2 pixel = 1.0 / vec2(textureSize(source, 0));
    vec3 center = texture(source, uv).rgb;
    float nw = luma(texture(source, uv + vec2(-1.0,  1.0) * pixel).rgb);
    float ne = luma(texture(source, uv + vec2( 1.0,  1.0) * pixel).rgb);
    float sw = luma(texture(source, uv + vec2(-1.0, -1.0) * pixel).rgb);
    float se = luma(texture(source, uv + vec2( 1.0, -1.0) * pixel).rgb);
    float lo = min(luma(center), min(min(nw, ne), min(sw, se)));
    float hi = max(luma(center), max(max(nw, ne), max(sw, se)));
    if (hi - lo < max(0.0312, hi * 0.125))
    {
        color = vec4(center, 1.0);
        return;
    }
    vec2 edge = vec2(-((nw + ne) - (sw + se)), (nw + sw) - (ne + se));
    float reduce = max((nw + ne + sw + se) * (0.25 / 8.0), 1.0 / 128.0);
    edge = clamp(edge / (min(abs(edge.x), abs(edge.y)) + reduce), vec2(-8.0), vec2(8.0)) * pixel;
    vec3 inner = 0.5 * (texture(source, uv - edge / 6.0).rgb + texture(source, uv + edge / 6.0).rgb);
    vec3 outer = 0.5 * inner + 0.25 * (texture(source, uv - edge * 0.5).rgb + texture(source, uv + edge * 0.5).rgb);
    float filtered = luma(outer);
    color = vec4(filtered < lo || filtered > hi ? inner : outer, 1.0);
}
)glsl";

RenderTexture2D LoadTarget(int width, int height, int format, bool depth)
{
    RenderTexture2D target{};
    target.id = rlLoadFramebuffer();
    if (!target.id)
        return {};
    target.texture = {rlLoadTexture(nullptr, width, height, format, 1), width, height, 1, format};
    rlFramebufferAttach(target.id, target.texture.id, RL_ATTACHMENT_COLOR_CHANNEL0, RL_ATTACHMENT_TEXTURE2D, 0);
    if (depth)
    {
        target.depth = {rlLoadTextureDepth(width, height, false), width, height, 1, 0};
        rlFramebufferAttach(target.id, target.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0);
    }
    if (!target.texture.id || (depth && !target.depth.id) || !rlFramebufferComplete(target.id))
    {
        UnloadRenderTexture(target);
        return {};
    }
    SetTextureFilter(target.texture, TEXTURE_FILTER_BILINEAR);
    SetTextureWrap(target.texture, TEXTURE_WRAP_CLAMP);
    if (depth)
        SetTextureWrap(target.depth, TEXTURE_WRAP_CLAMP);
    return target;
}

Shader LoadPostShader(const char* fragment)
{
    Shader shader = LoadShaderFromMemory(fullscreenVertex, fragment);
    if (!IsShaderValid(shader) || shader.id == rlGetShaderIdDefault())
        return {};
    const char* names[] = {"source", "second", "third"};
    for (int i = 0; i < 3; ++i)
        SetShaderValue(shader, GetShaderLocation(shader, names[i]), &i, SHADER_UNIFORM_INT);
    return shader;
}
}

HdrPipeline::HdrPipeline()
{
    vao = rlLoadVertexArray();
    threshold.shader = LoadPostShader(thresholdFragment);
    downsample.shader = LoadPostShader(downFragment);
    upsample.shader = LoadPostShader(upFragment);
    tonemap = LoadPostShader(tonemapFragment);
    fxaa = LoadPostShader(fxaaFragment);
    for (Filter* filter : {&threshold, &downsample, &upsample})
        if (filter->shader.id)
            filter->offset = GetShaderLocation(filter->shader, "offset");
    if (tonemap.id)
    {
        clipUniform = GetShaderLocation(tonemap, "clipPlanes");
        eyeHeightUniform = GetShaderLocation(tonemap, "eyeHeight");
        waterLevelUniform = GetShaderLocation(tonemap, "waterLevel");
        underwaterUniform = GetShaderLocation(tonemap, "underwater");
        inverseViewProjectionUniform = GetShaderLocation(tonemap, "inverseViewProjection");
    }
}

HdrPipeline::~HdrPipeline()
{
    Unload();
}

bool HdrPipeline::IsReady() const
{
    return vao && threshold.shader.id && downsample.shader.id && upsample.shader.id && tonemap.id && fxaa.id;
}

bool HdrPipeline::Resize(int width, int height)
{
    if (scene.id && scene.texture.width == width && scene.texture.height == height)
        return true;
    ReleaseTargets();
    constexpr int hdr = PIXELFORMAT_UNCOMPRESSED_R16G16B16A16;
    scene = LoadTarget(width, height, hdr, true);
    opaque = LoadTarget(width, height, hdr, true);
    display = LoadTarget(width, height, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8, false);
    for (std::size_t i = 0; i < down.size(); ++i)
    {
        width = std::max(1, width / 2);
        height = std::max(1, height / 2);
        down[i] = LoadTarget(width, height, hdr, false);
        if (i < up.size())
            up[i] = LoadTarget(width, height, hdr, false);
    }
    const auto valid = [](const RenderTexture2D& target) { return target.id != 0; };
    if (scene.id && opaque.id && display.id &&
        std::all_of(down.begin(), down.end(), valid) && std::all_of(up.begin(), up.end(), valid))
        return true;
    ReleaseTargets();
    TraceLog(LOG_ERROR, "Could not allocate the HDR targets");
    return false;
}

bool HdrPipeline::BeginScene(int width, int height)
{
    if (!Resize(std::max(1, width), std::max(1, height)))
        return false;
    BeginTextureMode(scene);
    ClearBackground(BLACK);
    return true;
}

const RenderTexture2D& HdrPipeline::CopyOpaque()
{
    rlDrawRenderBatchActive();
    inverseViewProjection = MatrixInvert(MatrixMultiply(rlGetMatrixModelview(), rlGetMatrixProjection()));
    rlBindFramebuffer(RL_READ_FRAMEBUFFER, scene.id);
    rlBindFramebuffer(RL_DRAW_FRAMEBUFFER, opaque.id);
    const int width = scene.texture.width;
    const int height = scene.texture.height;
    constexpr int colorAndDepth = 0x4000 | 0x0100; // GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT
    rlBlitFramebuffer(0, 0, width, height, 0, 0, width, height, colorAndDepth);
    rlEnableFramebuffer(scene.id);
    return opaque;
}

void HdrPipeline::Draw(Shader shader, Texture2D source, Texture2D second, Texture2D third) const
{
    const Texture2D inputs[] = {source, second, third};
    rlEnableShader(shader.id);
    for (int i = 0; i < 3; ++i)
    {
        rlActiveTextureSlot(i);
        rlEnableTexture(inputs[i].id);
    }
    rlEnableVertexArray(vao);
    rlDrawVertexArray(0, 3);
    rlDisableVertexArray();
    for (int i = 2; i >= 0; --i)
    {
        rlActiveTextureSlot(i);
        rlDisableTexture();
    }
    rlDisableShader();
}

void HdrPipeline::Present(const Camera3D& camera, bool underwater)
{
    EndTextureMode();
    rlDisableColorBlend();
    const auto filter = [&](RenderTexture2D target, Filter stage, Texture2D source, Texture2D base = {}) {
        const Vector2 offset{1.0f / source.width, 1.0f / source.height};
        BeginTextureMode(target);
        SetShaderValue(stage.shader, stage.offset, &offset, SHADER_UNIFORM_VEC2);
        Draw(stage.shader, source, base);
        EndTextureMode();
    };
    filter(down.front(), threshold, scene.texture);
    for (std::size_t i = 1; i < down.size(); ++i)
        filter(down[i], downsample, down[i - 1].texture);
    Texture2D blurred = down.back().texture;
    for (std::size_t i = up.size(); i-- > 0;)
    {
        filter(up[i], upsample, blurred, down[i].texture);
        blurred = up[i].texture;
    }

    const int submerged = underwater;
    const float waterLevel = terrain::waterLevel;
    const Vector2 clip{static_cast<float>(rlGetCullDistanceNear()), static_cast<float>(rlGetCullDistanceFar())};
    BeginTextureMode(display);
    SetShaderValue(tonemap, underwaterUniform, &submerged, SHADER_UNIFORM_INT);
    SetShaderValue(tonemap, clipUniform, &clip, SHADER_UNIFORM_VEC2);
    SetShaderValue(tonemap, eyeHeightUniform, &camera.position.y, SHADER_UNIFORM_FLOAT);
    SetShaderValue(tonemap, waterLevelUniform, &waterLevel, SHADER_UNIFORM_FLOAT);
    SetShaderValueMatrix(tonemap, inverseViewProjectionUniform, inverseViewProjection);
    Draw(tonemap, scene.texture, blurred, opaque.depth);
    EndTextureMode();
    Draw(fxaa, display.texture);
    rlEnableColorBlend();
}

void HdrPipeline::ReleaseTargets()
{
    const auto release = [](RenderTexture2D& target) {
        if (target.id)
            UnloadRenderTexture(target);
        target = {};
    };
    release(scene);
    release(opaque);
    release(display);
    for (auto& target : down)
        release(target);
    for (auto& target : up)
        release(target);
}

void HdrPipeline::Unload()
{
    ReleaseTargets();
    for (Shader* shader : {&threshold.shader, &downsample.shader, &upsample.shader, &tonemap, &fxaa})
    {
        if (shader->id)
            UnloadShader(*shader);
        *shader = {};
    }
    if (vao)
        rlUnloadVertexArray(vao);
    vao = 0;
}
