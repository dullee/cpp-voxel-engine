#include "raster_render_backend.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "raymath.h"
#include "rlgl.h"

namespace
{
constexpr char skyVertex[] = R"glsl(#version 330
in vec3 vertexPosition;
uniform mat4 matView;
uniform mat4 matProjection;
out vec3 skyDirection;

void main()
{
    skyDirection = vertexPosition;
    vec4 clip = matProjection * vec4(mat3(matView) * vertexPosition, 1.0);
    gl_Position = clip.xyww;
}
)glsl";

constexpr char terrainVertex[] = R"glsl(#version 330
in vec3 vertexPosition;
in vec3 vertexNormal;
in vec4 vertexColor;
uniform mat4 mvp;
uniform mat4 matModel;
out vec3 worldPosition;
out vec3 worldNormal;
out vec4 colorAndAO;

void main()
{
    worldPosition = (matModel * vec4(vertexPosition, 1.0)).xyz;
    // Voxel meshes use translations only, including the region batches.
    worldNormal = vertexNormal;
    colorAndAO = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
)glsl";

constexpr char depthVertex[] = R"glsl(#version 330
in vec3 vertexPosition;
uniform mat4 mvp;
void main() { gl_Position = mvp * vec4(vertexPosition, 1.0); }
)glsl";

constexpr char depthFragment[] = R"glsl(#version 330
void main() {}
)glsl";

// Both passes evaluate the same atmosphere in linear color space.
constexpr char scattering[] = R"glsl(#version 330
uniform vec3 sunDir;
uniform float sunElevation;

vec3 atmosphere(vec3 ray)
{
    float mu = clamp(dot(ray, sunDir), -1.0, 1.0);
    float rayleigh = 0.75 * (1.0 + mu * mu);
    const float g = 0.76;
    float mie = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * mu, 1.5);
    float airMass = exp(-max(ray.y, 0.0) * 5.0);
    float daylight = smoothstep(-0.16, 0.24, sunElevation);
    float twilight = exp(-abs(sunElevation) * 5.0) * smoothstep(-0.22, 0.04, sunElevation);

    vec3 blue = mix(vec3(0.035, 0.16, 0.45), vec3(0.23, 0.43, 0.62), airMass);
    vec3 haze = vec3(0.60, 0.49, 0.36) * (0.022 * mie * airMass);
    vec3 warm = vec3(0.66, 0.23, 0.065) * twilight * airMass * pow(max(mu, 0.0), 4.0);
    vec3 sky = mix(vec3(0.006, 0.010, 0.025), blue * rayleigh + haze, daylight) + warm;
    return mix(sky, sky * vec3(0.50, 0.61, 0.71), smoothstep(0.0, 0.55, -ray.y));
}

vec3 displayColor(vec3 linearColor)
{
    return pow(max(linearColor, vec3(0.0)), vec3(1.0 / 2.2));
}
)glsl";

constexpr char skyDetails[] = R"glsl(
float hash(vec2 cell)
{
    vec3 p = fract(vec3(cell.xyx) * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float noise(vec2 position)
{
    vec2 cell = floor(position);
    vec2 f = fract(position);
    f = f * f * (3.0 - 2.0 * f);
    float low = mix(hash(cell), hash(cell + vec2(1.0, 0.0)), f.x);
    float high = mix(hash(cell + vec2(0.0, 1.0)), hash(cell + vec2(1.0)), f.x);
    return mix(low, high, f.y);
}

vec3 skyDetails(vec3 ray, vec3 sky)
{
    float disk = smoothstep(0.99982, 0.99994, dot(ray, sunDir));
    disk *= smoothstep(-0.015, 0.0, ray.y);
    vec3 diskColor = mix(vec3(1.0, 0.45, 0.14), vec3(1.0, 0.96, 0.83), smoothstep(0.0, 0.4, sunElevation));
    sky = mix(sky, diskColor, disk);

    if (ray.y > 0.04)
    {
        vec2 position = ray.xz / (ray.y + 0.20) * 3.2 + vec2(5.4, 2.8);
        float density = 0.59 * noise(position) + 0.28 * noise(position * 2.1) + 0.13 * noise(position * 4.3);
        float cloud = smoothstep(0.52, 0.73, density) * smoothstep(0.04, 0.25, ray.y);
        vec3 cloudColor = mix(sky * 1.2, vec3(0.94, 0.91, 0.84), smoothstep(-0.12, 0.32, sunElevation));
        sky = mix(sky, cloudColor, cloud * 0.88);
    }
    return sky;
}
)glsl";

constexpr char skyFragment[] = R"glsl(
in vec3 skyDirection;
out vec4 finalColor;

void main()
{
    vec3 ray = normalize(skyDirection);
    finalColor = vec4(displayColor(skyDetails(ray, atmosphere(ray))), 1.0);
}
)glsl";

constexpr char terrainFragment[] = R"glsl(
in vec3 worldPosition;
in vec3 worldNormal;
in vec4 colorAndAO;
out vec4 finalColor;

uniform vec3 eyePosition;
uniform vec3 sunColor;
uniform vec3 skyAmbientColor;
uniform vec3 groundBounceColor;
uniform float fogDensity;
uniform float heightFalloff;
// Chunk disk center (world X/Z) and radius (blocks).
uniform vec3 fogDisk;

void main()
{
    vec3 normal = normalize(worldNormal);
    vec3 sunlight = max(dot(normal, sunDir), 0.0) * sunColor;
    vec3 ambient = mix(groundBounceColor, skyAmbientColor, normal.y * 0.5 + 0.5) * colorAndAO.a;
    vec3 albedo = pow(colorAndAO.rgb, vec3(2.2));
    vec3 terrain = albedo * (sunlight + ambient);

    vec3 offset = worldPosition - eyePosition;
    float distanceToEye = max(length(offset), 0.001);
    vec3 ray = offset / distanceToEye;
    // Average the exponential density along the segment, including nearly horizontal rays.
    float eyeHeight = max(eyePosition.y, 0.0);
    float surfaceHeight = max(worldPosition.y, 0.0);
    float delta = heightFalloff * abs(eyeHeight - surfaceHeight);
    float heightDensity = exp(-heightFalloff * min(eyeHeight, surfaceHeight));
    if (delta > 0.001) heightDensity *= (1.0 - exp(-delta)) / delta;
    float fogDepth = fogDensity * distanceToEye * heightDensity;
    float transmittance = exp(-fogDepth * fogDepth);

    // At long render distances, finish the blend slightly inside the streamed disk.
    if (fogDisk.z >= 1024.0 && fogDensity > 0.0)
    {
        float radial = length(worldPosition.xz - fogDisk.xy) / fogDisk.z;
        float outerFog = smoothstep(0.72, 0.96, radial) * smoothstep(0.0, 0.0008, fogDensity);
        transmittance *= 1.0 - outerFog;
    }
    if (transmittance > 0.9999)
    {
        finalColor = vec4(displayColor(terrain), 1.0);
        return;
    }
    vec3 fogColor = atmosphere(ray);
    // At the cutoff, even the cloud and sun behind the terrain should appear continuous.
    if (transmittance < 0.025)
        fogColor = mix(fogColor, skyDetails(ray, fogColor), 1.0 - smoothstep(0.0, 0.025, transmittance));
    finalColor = vec4(displayColor(mix(fogColor, terrain, transmittance)), 1.0);
}
)glsl";

Material LoadMeshMaterial(const char* vertex, const char* fragment)
{
    Shader shader = LoadShaderFromMemory(vertex, fragment);
    if (!IsShaderValid(shader) || shader.id == rlGetShaderIdDefault())
    {
        UnloadShader(shader);
        return {};
    }
    Material material = LoadMaterialDefault();
    material.shader = shader;
    return material;
}

Material LoadRasterMaterial(const char* vertex, const char* fragment)
{
    const std::string source = std::string(scattering) + skyDetails + fragment;
    return LoadMeshMaterial(vertex, source.c_str());
}

struct Slider
{
    const char* label;
    float AtmosphereSettings::*value;
    float min;
    float max;
    const char* format;
};

constexpr Slider sliders[] = {
    {"Sun elevation", &AtmosphereSettings::sunElevation, -12.0f, 85.0f, "%.1f deg"},
    {"Fog density", &AtmosphereSettings::fogDensity, 0.0f, 0.012f, "%.4f"},
    {"Ambient intensity", &AtmosphereSettings::ambientIntensity, 0.0f, 2.0f, "%.2f"},
};

Rectangle LightingPanel(int screenWidth)
{
    return {static_cast<float>(screenWidth - 322), 12.0f, 310.0f, 118.0f};
}

Rectangle SliderTrack(int screenWidth, int row)
{
    const auto panel = LightingPanel(screenWidth);
    return {panel.x + 142.0f, panel.y + 46.0f + 24.0f * row, 94.0f, 5.0f};
}
}

RasterRenderBackend::RasterRenderBackend()
{
    skyMaterial = LoadRasterMaterial(skyVertex, skyFragment);
    terrainMaterial = LoadRasterMaterial(terrainVertex, terrainFragment);
    depthMaterial = LoadMeshMaterial(depthVertex, depthFragment);
    if (!skyMaterial.maps || !terrainMaterial.maps || !depthMaterial.maps)
        return;

    const Shader sky = skyMaterial.shader;
    const Shader terrain = terrainMaterial.shader;
    skyUniforms = {GetShaderLocation(sky, "sunDir"), GetShaderLocation(sky, "sunElevation")};
    terrainSkyUniforms = {GetShaderLocation(terrain, "sunDir"), GetShaderLocation(terrain, "sunElevation")};
    eyeUniform = GetShaderLocation(terrain, "eyePosition");
    sunColorUniform = GetShaderLocation(terrain, "sunColor");
    skyAmbientUniform = GetShaderLocation(terrain, "skyAmbientColor");
    groundBounceUniform = GetShaderLocation(terrain, "groundBounceColor");
    fogDensityUniform = GetShaderLocation(terrain, "fogDensity");
    heightFalloffUniform = GetShaderLocation(terrain, "heightFalloff");
    fogDiskUniform = GetShaderLocation(terrain, "fogDisk");
    skyMesh = GenMeshCube(2.0f, 2.0f, 2.0f);
}

RasterRenderBackend::~RasterRenderBackend()
{
    Unload();
}

bool RasterRenderBackend::IsReady() const
{
    return skyMesh.vertexCount > 0 && terrainMaterial.maps && depthMaterial.maps;
}

void RasterRenderBackend::UpdateAtmosphere(const AtmosphereSettings& settings, Vector3 eye, Vector3 fogDisk)
{
    const float elevation = settings.sunElevation * DEG2RAD;
    const float azimuth = settings.sunAzimuth * DEG2RAD;
    const float horizontal = std::cos(elevation);
    const Vector3 sunDir{std::sin(azimuth) * horizontal, std::sin(elevation), -std::cos(azimuth) * horizontal};
    const float daylight = std::clamp((sunDir.y + 0.12f) / 0.40f, 0.0f, 1.0f);
    const float sunStrength = std::clamp((sunDir.y + 0.01f) / 0.25f, 0.0f, 1.0f);
    const Vector3 sunlight = Vector3Scale(Vector3Lerp({1.0f, 0.46f, 0.19f}, {1.0f, 0.91f, 0.78f}, daylight),
                                          sunStrength * 0.92f);
    const Vector3 skyAmbient = Vector3Scale(Vector3Lerp({0.026f, 0.048f, 0.095f}, {0.49f, 0.62f, 0.83f}, daylight),
                                            settings.ambientIntensity);
    const Vector3 groundBounce = Vector3Scale(Vector3Lerp({0.012f, 0.018f, 0.030f}, {0.28f, 0.25f, 0.20f}, daylight),
                                              settings.ambientIntensity);

    const Shader terrain = terrainMaterial.shader;
    SetShaderValue(skyMaterial.shader, skyUniforms.sunDir, &sunDir, SHADER_UNIFORM_VEC3);
    SetShaderValue(skyMaterial.shader, skyUniforms.sunElevation, &elevation, SHADER_UNIFORM_FLOAT);
    SetShaderValue(terrain, terrainSkyUniforms.sunDir, &sunDir, SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain, terrainSkyUniforms.sunElevation, &elevation, SHADER_UNIFORM_FLOAT);
    SetShaderValue(terrain, eyeUniform, &eye, SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain, sunColorUniform, &sunlight, SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain, skyAmbientUniform, &skyAmbient, SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain, groundBounceUniform, &groundBounce, SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain, fogDensityUniform, &settings.fogDensity, SHADER_UNIFORM_FLOAT);
    SetShaderValue(terrain, heightFalloffUniform, &settings.heightFalloff, SHADER_UNIFORM_FLOAT);
    SetShaderValue(terrain, fogDiskUniform, &fogDisk, SHADER_UNIFORM_VEC3);
}

void RasterRenderBackend::DrawSky() const
{
    rlDisableBackfaceCulling();
    rlDisableDepthMask();
    DrawMesh(skyMesh, skyMaterial, MatrixIdentity());
    rlEnableDepthMask();
    rlEnableBackfaceCulling();
}

const Material& RasterRenderBackend::TerrainMaterial() const
{
    return terrainMaterial;
}

const Material& RasterRenderBackend::DepthMaterial() const
{
    return depthMaterial;
}

void RasterRenderBackend::SetWireDepthPass(bool enabled) const
{
#ifdef _WIN32
    using Offset = void (__stdcall*)(float, float);
    using Toggle = void (__stdcall*)(unsigned int);
#else
    using Offset = void (*)(float, float);
    using Toggle = void (*)(unsigned int);
#endif
    static const auto offset = reinterpret_cast<Offset>(rlGetProcAddress("glPolygonOffset"));
    static const auto enable = reinterpret_cast<Toggle>(rlGetProcAddress("glEnable"));
    static const auto disable = reinterpret_cast<Toggle>(rlGetProcAddress("glDisable"));
    constexpr unsigned int polygonOffsetFill = 0x8037; // GL_POLYGON_OFFSET_FILL

    rlColorMask(!enabled, !enabled, !enabled, !enabled);
    if (offset && enable && disable)
    {
        // Push the filled depth slightly back so the visible wire edges pass depth testing.
        if (enabled)
        {
            offset(1.0f, 1.0f);
            enable(polygonOffsetFill);
        }
        else
            disable(polygonOffsetFill);
    }
}

void RasterRenderBackend::Unload()
{
    if (skyMesh.vertexCount > 0)
        UnloadMesh(skyMesh);
    if (skyMaterial.maps)
        UnloadMaterial(skyMaterial);
    if (terrainMaterial.maps)
        UnloadMaterial(terrainMaterial);
    if (depthMaterial.maps)
        UnloadMaterial(depthMaterial);
    skyMesh = {};
    skyMaterial = {};
    terrainMaterial = {};
    depthMaterial = {};
}

void AtmosphereControls::Update(AtmosphereSettings& settings, int screenWidth, bool interactive)
{
    if (!interactive || !IsMouseButtonDown(MOUSE_BUTTON_LEFT))
    {
        dragging = -1;
        return;
    }
    const Vector2 mouse = GetMousePosition();
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT))
        for (int i = 0; i < 3; ++i)
        {
            const Rectangle track = SliderTrack(screenWidth, i);
            if (CheckCollisionPointRec(mouse, {track.x - 8, track.y - 7, track.width + 16, 19}))
                dragging = i;
        }
    if (dragging >= 0)
    {
        const Rectangle track = SliderTrack(screenWidth, dragging);
        const auto& slider = sliders[dragging];
        const float fraction = std::clamp((mouse.x - track.x) / track.width, 0.0f, 1.0f);
        settings.*(slider.value) = Lerp(slider.min, slider.max, fraction);
    }
}

void AtmosphereControls::Draw(const AtmosphereSettings& settings, int screenWidth) const
{
    constexpr Color panelColor{17, 27, 32, 242};
    constexpr Color text{236, 245, 244, 255};
    constexpr Color muted{156, 180, 183, 255};
    constexpr Color accent{118, 224, 195, 255};
    const auto panel = LightingPanel(screenWidth);
    const int left = static_cast<int>(panel.x) + 14;
    const int right = static_cast<int>(panel.x + panel.width) - 14;
    DrawRectangleRounded(panel, 0.12f, 6, panelColor);
    DrawText("Atmosphere", left, 23, 20, text);
    for (int i = 0; i < 3; ++i)
    {
        const auto& slider = sliders[i];
        const float value = settings.*(slider.value);
        const auto track = SliderTrack(screenWidth, i);
        const float fill = track.width * (value - slider.min) / (slider.max - slider.min);
        const int y = static_cast<int>(track.y) - 5;
        DrawText(slider.label, left, y, 14, muted);
        DrawRectangleRec(track, {53, 68, 74, 255});
        DrawRectangleRec({track.x, track.y, fill, track.height}, accent);
        DrawCircleV({track.x + fill, track.y + track.height * 0.5f}, 5.0f, accent);
        const char* label = TextFormat(slider.format, value);
        DrawText(label, right - MeasureText(label, 14), y, 14, text);
    }
}
