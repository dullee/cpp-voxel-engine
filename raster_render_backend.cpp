#include "raster_render_backend.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "raymath.h"
#include "rlgl.h"
#include "block_textures.h"
#include "voxel_items.h"

namespace
{
constexpr float shadowSplit = 32.0f;
constexpr float shadowDistance = 160.0f;
constexpr int shadowResolutions[] = {512, 1024, 2048};
constexpr int shadowMaps[] = {MATERIAL_MAP_METALNESS, MATERIAL_MAP_NORMAL};
constexpr int opaqueColorMap = MATERIAL_MAP_METALNESS;
constexpr int opaqueDepthMap = MATERIAL_MAP_NORMAL;

#ifdef _WIN32
using GlBufferMode = void (__stdcall*)(unsigned int);
using GlTextureParameter = void (__stdcall*)(unsigned int, unsigned int, int);
#else
using GlBufferMode = void (*)(unsigned int);
using GlTextureParameter = void (*)(unsigned int, unsigned int, int);
#endif

RenderTexture2D LoadShadowTarget(int resolution)
{
    static const auto drawBuffer = reinterpret_cast<GlBufferMode>(rlGetProcAddress("glDrawBuffer"));
    static const auto readBuffer = reinterpret_cast<GlBufferMode>(rlGetProcAddress("glReadBuffer"));
    static const auto textureParameter = reinterpret_cast<GlTextureParameter>(rlGetProcAddress("glTexParameteri"));
    RenderTexture2D target{};
    if (!drawBuffer || !readBuffer || !textureParameter)
        return target;

    target.id = rlLoadFramebuffer();
    if (!target.id)
        return target;
    target.texture.width = target.texture.height = resolution;
    target.depth = {rlLoadTextureDepth(resolution, resolution, false), resolution, resolution, 1, 0};
    rlFramebufferAttach(target.id, target.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0);
    rlEnableFramebuffer(target.id);
    constexpr unsigned int none = 0; // GL_NONE
    drawBuffer(none);
    readBuffer(none);
    rlDisableFramebuffer();
    if (!rlFramebufferComplete(target.id))
    {
        rlUnloadFramebuffer(target.id);
        return {};
    }
    constexpr unsigned int texture2D = 0x0DE1;
    constexpr unsigned int textureCompareMode = 0x884C;
    constexpr int compareRefToTexture = 0x884E;
    constexpr unsigned int textureMinFilter = 0x2801;
    constexpr unsigned int textureMagFilter = 0x2800;
    constexpr int linear = 0x2601;
    rlActiveTextureSlot(0);
    rlEnableTexture(target.depth.id);
    textureParameter(texture2D, textureCompareMode, compareRefToTexture);
    textureParameter(texture2D, textureMinFilter, linear);
    textureParameter(texture2D, textureMagFilter, linear);
    rlDisableTexture();
    return target;
}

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
out float vertexAO;
out vec2 tileUv;
flat out int blockId;
flat out int textureLayer;
flat out float itemShade;

void main()
{
    worldPosition = (matModel * vec4(vertexPosition, 1.0)).xyz;
    // World chunks use translations. Item models may also rotate and scale uniformly.
    worldNormal = mat3(matModel) * vertexNormal;
    vertexAO = vertexColor.a;
    blockId = int(vertexColor.r * 255.0 + 0.5);
    textureLayer = int(vertexColor.g * 255.0 + 0.5);
    itemShade = vertexColor.b;
    // Mesh origins are integer blocks. Local coordinates keep sub-block precision far from spawn.
    // Project side faces with v along world Y so grass grows at the top of either side.
    tileUv = abs(vertexNormal.y) > 0.5 ? vertexPosition.xz :
             abs(vertexNormal.x) > 0.5 ? vertexPosition.zy : vertexPosition.xy;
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
    sky = mix(sky, diskColor * 4.0, disk);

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
    finalColor = vec4(skyDetails(ray, atmosphere(ray)), 1.0);
}
)glsl";

constexpr char fog[] = R"glsl(
uniform vec3 eyePosition;
uniform float fogDensity;
uniform float heightFalloff;
uniform vec3 fogDisk;

float fogTransmittance(vec3 position, float distanceToEye)
{
    // Average the exponential density along the segment, including nearly horizontal rays.
    float eyeHeight = max(eyePosition.y, 0.0);
    float surfaceHeight = max(position.y, 0.0);
    float delta = heightFalloff * abs(eyeHeight - surfaceHeight);
    float heightDensity = exp(-heightFalloff * min(eyeHeight, surfaceHeight));
    if (delta > 0.001) heightDensity *= (1.0 - exp(-delta)) / delta;
    float fogDepth = fogDensity * distanceToEye * heightDensity;
    float transmittance = exp(-fogDepth * fogDepth);

    // At long render distances, finish the blend slightly inside the streamed disk.
    if (fogDisk.z >= 1024.0 && fogDensity > 0.0)
    {
        float radial = length(position.xz - fogDisk.xy) / fogDisk.z;
        float outerFog = smoothstep(0.72, 0.96, radial) * smoothstep(0.0, 0.0008, fogDensity);
        transmittance *= 1.0 - outerFog;
    }
    return transmittance;
}

vec3 applyFog(vec3 color, vec3 ray, float transmittance)
{
    if (transmittance > 0.9999) return color;
    vec3 fogColor = atmosphere(ray);
    // At the cutoff, even the cloud and sun behind the terrain should appear continuous.
    if (transmittance < 0.025)
        fogColor = mix(fogColor, skyDetails(ray, fogColor), 1.0 - smoothstep(0.0, 0.025, transmittance));
    return mix(fogColor, color, transmittance);
}
)glsl";

constexpr char blockMaterialShader[] = R"glsl(
uniform float materialOpacity[BLOCK_MATERIAL_COUNT];
uniform vec4 optics[BLOCK_MATERIAL_COUNT];
uniform int materialFlags[BLOCK_MATERIAL_COUNT];
uniform sampler2DArray blockTextures;

in vec3 worldPosition;
in vec3 worldNormal;
in float vertexAO;
in vec2 tileUv;
flat in int blockId;
flat in int textureLayer;
out vec4 finalColor;

struct BlockMaterial
{
    float opacity;
    float roughness;
    float metallic;
    float emission;
    float ior;
    int flags;
};

BlockMaterial blockMaterial()
{
    vec4 b = optics[blockId];
    return BlockMaterial(materialOpacity[blockId], b.x, b.y, b.z, b.w, materialFlags[blockId]);
}

vec4 sampleBlockTexture()
{
    // Derivatives of the continuous UV keep mip selection stable across each tile boundary.
    return textureGrad(blockTextures, vec3(fract(tileUv), float(textureLayer)), dFdx(tileUv), dFdy(tileUv));
}
)glsl";

constexpr char terrainFragment[] = R"glsl(
uniform vec3 sunColor;
uniform vec3 skyAmbientColor;
uniform vec3 groundBounceColor;
uniform bool shadowsEnabled;
uniform vec3 cameraForward;
uniform float shadowTexel;
uniform mat4 nearShadowMatrix;
uniform mat4 farShadowMatrix;
uniform sampler2DShadow nearShadowMap;
uniform sampler2DShadow farShadowMap;

float filterShadow(sampler2DShadow map, mat4 transform, vec3 position, float bias)
{
    vec3 coord = (transform * vec4(position, 1.0)).xyz * 0.5 + 0.5;
    if (any(lessThan(coord, vec3(shadowTexel * 1.5))) ||
        any(greaterThan(coord, vec3(1.0 - shadowTexel * 1.5)))) return 1.0;
    vec3 samplePoint = vec3(coord.xy, coord.z - bias);
    float lit = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            lit += texture(map, samplePoint + vec3(vec2(x, y) * shadowTexel, 0.0));
    return lit / 9.0;
}

float sunlightVisibility(vec3 offset, vec3 normal, float incidence, float transmittance)
{
    float depth = dot(offset, cameraForward);
    if (!shadowsEnabled || incidence <= 0.0 || depth >= 160.0 || transmittance < 0.025)
        return 1.0;

    float slope = 1.0 - incidence;
    float nearLit = 1.0;
    float farLit = 1.0;
    if (depth < 36.0)
        nearLit = filterShadow(nearShadowMap, nearShadowMatrix, worldPosition + normal * 0.025,
                               0.00008 + 0.00012 * slope);
    if (depth > 28.0)
        farLit = filterShadow(farShadowMap, farShadowMatrix, worldPosition + normal * 0.06,
                              0.00014 + 0.00030 * slope);
    float lit = mix(nearLit, farLit, smoothstep(28.0, 36.0, depth));
    float fade = 1.0 - smoothstep(135.0, 160.0, depth);
    return mix(1.0, lit, fade * smoothstep(0.025, 0.30, transmittance));
}

void main()
{
    vec3 offset = worldPosition - eyePosition;
    float distanceToEye = max(length(offset), 0.001);
    float transmittance = fogTransmittance(worldPosition, distanceToEye);
    vec3 normal = normalize(worldNormal);
    float incidence = max(dot(normal, sunDir), 0.0);
    BlockMaterial block = blockMaterial();
    float visibility = sunlightVisibility(offset, normal, incidence, transmittance);
    vec3 sunlight = incidence * sunColor * visibility;
    vec3 ambient = mix(groundBounceColor, skyAmbientColor, normal.y * 0.5 + 0.5) * vertexAO;
    vec3 albedo = sampleBlockTexture().rgb;
    vec3 halfRay = normalize(sunDir - offset / distanceToEye);
    float highlight = pow(max(dot(normal, halfRay), 0.0), mix(128.0, 4.0, block.roughness));
    vec3 specular = mix(vec3(0.025), albedo, block.metallic) * highlight * sunlight;
    vec3 emissive = (block.flags & BLOCK_EMISSIVE) != 0 ? albedo * block.emission : vec3(0.0);
    vec3 terrain = albedo * ((1.0 - block.metallic) * sunlight + ambient) + specular + emissive;
    finalColor = vec4(applyFog(terrain, offset / distanceToEye, transmittance), 1.0);
}
)glsl";

constexpr char itemFragment[] = R"glsl(
uniform bool preview;
uniform vec3 cartridgePaint[3];
uniform int cartridgePaintStart;
flat in float itemShade;

void main()
{
    BlockMaterial block = blockMaterial();
    int paint = int(itemShade * 255.0 + 0.5);
    vec4 texel;
    if (paint >= cartridgePaintStart)
        texel = vec4(cartridgePaint[paint - cartridgePaintStart], 1.0);
    else
        texel = paint > 0 ? vec4(vec3(pow(itemShade, 2.2)), 1.0) : sampleBlockTexture();
    vec3 normal = normalize(worldNormal);
    float light = 0.48 + max(dot(normal, normalize(vec3(-0.4, 1.0, 0.65))), 0.0) * 0.60;
    vec3 color = texel.rgb * (light * vertexAO + min(block.emission, 1.0) * 0.35);
    if (preview)
        color = pow(color / (0.75 + color), vec3(1.0 / 2.2));
    finalColor = vec4(color, texel.a * block.opacity);
}
)glsl";

constexpr char transparentFragment[] = R"glsl(
uniform sampler2D opaqueColor;
uniform sampler2D opaqueDepth;
uniform vec2 clipPlanes;
uniform mat4 matView;
uniform bool underwater;
uniform float time;

float viewDepth(float depth)
{
    return clipPlanes.x * clipPlanes.y / (clipPlanes.y - depth * (clipPlanes.y - clipPlanes.x));
}

void main()
{
    BlockMaterial block = blockMaterial();
    vec4 texel = sampleBlockTexture();
    bool water = (block.flags & BLOCK_WATER) != 0;
    if (!gl_FrontFacing && !underwater) discard;

    vec3 offset = worldPosition - eyePosition;
    float distanceToEye = max(length(offset), 0.001);
    vec3 ray = offset / distanceToEye;
    vec3 normal = normalize(worldNormal);
    if (water && abs(normal.y) > 0.5)
    {
        vec2 waves = worldPosition.xz;
        float detail = 1.0 - smoothstep(32.0, 150.0, distanceToEye);
        vec2 ripple = vec2(sin(dot(waves, vec2(0.82, 0.41)) + time * 1.65),
                           cos(dot(waves, vec2(-0.29, 1.18)) - time * 1.21));
        normal = normalize(normal + vec3(ripple.x, 0.0, ripple.y) * (0.075 * detail));
    }
    normal = faceforward(normal, ray, normal);
    float medium = underwater ? 1.333 : 1.0;
    float transmittedIor = gl_FrontFacing ? block.ior : 1.0;
    float eta = medium / transmittedIor;
    float f0 = pow((medium - transmittedIor) / (medium + transmittedIor), 2.0);
    float incidence = clamp(dot(-ray, normal), 0.0, 1.0);
    vec3 refracted = refract(ray, normal, eta);
    float fresnel = dot(refracted, refracted) < 0.001 ? 1.0 :
                    f0 + (1.0 - f0) * pow(1.0 - incidence, 5.0);

    vec2 size = vec2(textureSize(opaqueDepth, 0));
    vec2 uv = gl_FragCoord.xy / size;
    vec2 halfPixel = 0.5 / size;
    float surfaceDepth = viewDepth(gl_FragCoord.z);
    float thickness = max(viewDepth(texture(opaqueDepth, uv).r) - surfaceDepth, 0.0);
    vec2 distortion = (mat3(matView) * (refracted - ray)).xy;
    vec2 bent = clamp(uv + distortion * (water ? 0.05 : 0.026) * min(thickness, 2.0), halfPixel, 1.0 - halfPixel);
    float bentThickness = viewDepth(texture(opaqueDepth, bent).r) - surfaceDepth;
    if (bentThickness < 0.0) bent = uv;
    else thickness = bentThickness;
    float path = water ? (underwater ? 0.0 : min(thickness, 30.0) / max(incidence, 0.30))
                       : min(thickness, 1.0) / max(incidence, 0.35);
    vec3 transmittance = exp(-(vec3(1.0) - texel.rgb) * path * (water ? 0.24 : 0.55));
    vec3 transmitted = texture(opaqueColor, bent).rgb * transmittance;
    transmitted += texel.rgb * (1.0 - transmittance) * (water ? 0.33 : 0.68);

    vec3 reflected = reflect(ray, normal);
    vec3 reflection = atmosphere(reflected);
    float sparkle = pow(max(dot(reflected, sunDir), 0.0), mix(250.0, 40.0, block.roughness));
    reflection += vec3(3.8, 2.5, 1.4) * sparkle * smoothstep(0.0, 0.18, sunElevation);
    vec3 color = mix(transmitted, reflection, fresnel);
    float alpha = max(block.opacity, max(fresnel, 1.0 - min(min(transmittance.r, transmittance.g), transmittance.b)));
    finalColor = vec4(applyFog(color, ray, fogTransmittance(worldPosition, distanceToEye)), alpha * texel.a);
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

Material LoadRasterMaterial(const char* vertex, const char* fragment, bool usesFog = false)
{
    std::string source = std::string(scattering) + skyDetails;
    if (usesFog)
    {
        source += fog;
        source += "#define BLOCK_MATERIAL_COUNT " + std::to_string(blockMaterials.size()) + "\n";
        source += "#define BLOCK_WATER " + std::to_string(WATER) + "\n";
        source += "#define BLOCK_EMISSIVE " + std::to_string(EMISSIVE) + "\n";
        source += blockMaterialShader;
    }
    source += fragment;
    return LoadMeshMaterial(vertex, source.c_str());
}

void UploadBlockMaterials(Shader shader)
{
    std::array<float, blockMaterials.size()> opacity{};
    std::array<Vector4, blockMaterials.size()> optics{};
    std::array<int, blockMaterials.size()> flags{};
    for (std::size_t i = 0; i < blockMaterials.size(); ++i)
    {
        const auto& block = blockMaterials[i];
        opacity[i] = block.opacity;
        optics[i] = {block.roughness, block.metallic, block.emissiveIntensity, block.ior};
        flags[i] = static_cast<int>(block.flags);
    }
    const auto size = static_cast<int>(blockMaterials.size());
    SetShaderValueV(shader, GetShaderLocation(shader, "materialOpacity[0]"), opacity.data(), SHADER_UNIFORM_FLOAT, size);
    SetShaderValueV(shader, GetShaderLocation(shader, "optics[0]"), optics.data(), SHADER_UNIFORM_VEC4, size);
    SetShaderValueV(shader, GetShaderLocation(shader, "materialFlags[0]"), flags.data(), SHADER_UNIFORM_INT, size);
    SetShaderValue(shader, GetShaderLocation(shader, "blockTextures"), &blockTextureUnit, SHADER_UNIFORM_INT);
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
    return {static_cast<float>(screenWidth - 322), 12.0f, 310.0f, 185.0f};
}

Rectangle SliderTrack(int screenWidth, int row)
{
    const auto panel = LightingPanel(screenWidth);
    return {panel.x + 142.0f, panel.y + 46.0f + 24.0f * row, 94.0f, 5.0f};
}

Rectangle ShadowButton(int screenWidth, int option)
{
    const auto panel = LightingPanel(screenWidth);
    return option < 0 ? Rectangle{panel.x + 226, panel.y + 118, 70, 23}
                      : Rectangle{panel.x + 127 + 57.0f * option, panel.y + 149, 55, 23};
}
}

RasterRenderBackend::RasterRenderBackend(const std::filesystem::path& textureFolder)
{
    skyMaterial = LoadRasterMaterial(skyVertex, skyFragment);
    terrainMaterial = LoadRasterMaterial(terrainVertex, terrainFragment, true);
    transparentMaterial = LoadRasterMaterial(terrainVertex, transparentFragment, true);
    itemMaterial = LoadRasterMaterial(terrainVertex, itemFragment, true);
    depthMaterial = LoadMeshMaterial(depthVertex, depthFragment);
    if (!skyMaterial.maps || !terrainMaterial.maps || !depthMaterial.maps || !transparentMaterial.maps || !itemMaterial.maps)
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
    shadowEnabledUniform = GetShaderLocation(terrain, "shadowsEnabled");
    cameraForwardUniform = GetShaderLocation(terrain, "cameraForward");
    shadowTexelUniform = GetShaderLocation(terrain, "shadowTexel");
    nearShadowMatrixUniform = GetShaderLocation(terrain, "nearShadowMatrix");
    farShadowMatrixUniform = GetShaderLocation(terrain, "farShadowMatrix");
    terrain.locs[SHADER_LOC_MAP_DIFFUSE + shadowMaps[0]] = GetShaderLocation(terrain, "nearShadowMap");
    terrain.locs[SHADER_LOC_MAP_DIFFUSE + shadowMaps[1]] = GetShaderLocation(terrain, "farShadowMap");

    const Shader glassAndWater = transparentMaterial.shader;
    transparentSkyUniforms = {GetShaderLocation(glassAndWater, "sunDir"), GetShaderLocation(glassAndWater, "sunElevation")};
    transparentEyeUniform = GetShaderLocation(glassAndWater, "eyePosition");
    transparentFogDensityUniform = GetShaderLocation(glassAndWater, "fogDensity");
    transparentHeightFalloffUniform = GetShaderLocation(glassAndWater, "heightFalloff");
    transparentFogDiskUniform = GetShaderLocation(glassAndWater, "fogDisk");
    transparentTimeUniform = GetShaderLocation(glassAndWater, "time");
    transparentClipUniform = GetShaderLocation(glassAndWater, "clipPlanes");
    transparentUnderwaterUniform = GetShaderLocation(glassAndWater, "underwater");
    glassAndWater.locs[SHADER_LOC_MAP_DIFFUSE + opaqueColorMap] = GetShaderLocation(glassAndWater, "opaqueColor");
    glassAndWater.locs[SHADER_LOC_MAP_DIFFUSE + opaqueDepthMap] = GetShaderLocation(glassAndWater, "opaqueDepth");
    UploadBlockMaterials(terrain);
    UploadBlockMaterials(glassAndWater);
    UploadBlockMaterials(itemMaterial.shader);
    const int firstPaint = cartridgePaintStart;
    std::array<Vector3, cartridgeColors.size()> paint{};
    const auto linear = [](unsigned char channel) { return std::pow(channel / 255.0f, 2.2f); };
    for (std::size_t i = 0; i < paint.size(); ++i)
    {
        const auto& color = cartridgeColors[i];
        paint[i] = {linear(color.r), linear(color.g), linear(color.b)};
    }
    SetShaderValueV(itemMaterial.shader, GetShaderLocation(itemMaterial.shader, "cartridgePaint[0]"),
                    paint.data(), SHADER_UNIFORM_VEC3, static_cast<int>(paint.size()));
    SetShaderValue(itemMaterial.shader, GetShaderLocation(itemMaterial.shader, "cartridgePaintStart"),
                   &firstPaint, SHADER_UNIFORM_INT);
    itemPreviewUniform = GetShaderLocation(itemMaterial.shader, "preview");
    blockTextures = LoadBlockTextureArray(textureFolder);
    skyMesh = GenMeshCube(2.0f, 2.0f, 2.0f);
}

RasterRenderBackend::~RasterRenderBackend()
{
    Unload();
}

bool RasterRenderBackend::IsReady() const
{
    return skyMesh.vertexCount > 0 && blockTextures && hdr.IsReady();
}

void RasterRenderBackend::UpdateAtmosphere(const AtmosphereSettings& settings, Vector3 eye, Vector3 fogDisk)
{
    const float elevation = settings.sunElevation * DEG2RAD;
    const float azimuth = settings.sunAzimuth * DEG2RAD;
    const float horizontal = std::cos(elevation);
    const Vector3 sunDir{std::sin(azimuth) * horizontal, std::sin(elevation), -std::cos(azimuth) * horizontal};
    sunDirection = sunDir;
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
    const Shader transparent = transparentMaterial.shader;
    const float time = static_cast<float>(GetTime());
    SetShaderValue(transparent, transparentSkyUniforms.sunDir, &sunDir, SHADER_UNIFORM_VEC3);
    SetShaderValue(transparent, transparentSkyUniforms.sunElevation, &elevation, SHADER_UNIFORM_FLOAT);
    SetShaderValue(transparent, transparentEyeUniform, &eye, SHADER_UNIFORM_VEC3);
    SetShaderValue(transparent, transparentFogDensityUniform, &settings.fogDensity, SHADER_UNIFORM_FLOAT);
    SetShaderValue(transparent, transparentHeightFalloffUniform, &settings.heightFalloff, SHADER_UNIFORM_FLOAT);
    SetShaderValue(transparent, transparentFogDiskUniform, &fogDisk, SHADER_UNIFORM_VEC3);
    SetShaderValue(transparent, transparentTimeUniform, &time, SHADER_UNIFORM_FLOAT);
}

void RasterRenderBackend::ReleaseShadowTargets()
{
    for (std::size_t i = 0; i < cascades.size(); ++i)
    {
        if (terrainMaterial.maps)
            terrainMaterial.maps[shadowMaps[i]].texture = {};
        if (cascades[i].target.id)
            rlUnloadFramebuffer(cascades[i].target.id);
        cascades[i] = {};
    }
    allocatedShadowResolution = 0;
}

void RasterRenderBackend::ConfigureShadowTargets(int resolution)
{
    if (allocatedShadowResolution == resolution)
        return;
    ReleaseShadowTargets();
    for (std::size_t i = 0; i < cascades.size(); ++i)
    {
        cascades[i].target = LoadShadowTarget(resolution);
        if (!cascades[i].target.id)
        {
            ReleaseShadowTargets();
            TraceLog(LOG_WARNING, "Shadows unavailable at %d x %d", resolution, resolution);
            break;
        }
        terrainMaterial.maps[shadowMaps[i]].texture = cascades[i].target.depth;
    }
    allocatedShadowResolution = resolution;
}

void RasterRenderBackend::UpdateShadows(const AtmosphereSettings& settings, const Camera3D& camera, float aspect,
                                        bool wireframe, std::uint64_t terrainRevision, std::uint64_t editRevision,
                                        DrawShadowCasters drawCasters, const void* context)
{
    const Shader terrain = terrainMaterial.shader;
    int enabled = 0;
    if (!settings.shadows || wireframe || sunDirection.y <= 0.0f)
    {
        for (auto& cascade : cascades)
            cascade.valid = false;
        SetShaderValue(terrain, shadowEnabledUniform, &enabled, SHADER_UNIFORM_INT);
        return;
    }
    ConfigureShadowTargets(settings.shadowResolution);
    if (!cascades.back().target.id)
    {
        SetShaderValue(terrain, shadowEnabledUniform, &enabled, SHADER_UNIFORM_INT);
        return;
    }

    const Vector3 forward = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    const Vector3 right = Vector3Normalize(Vector3CrossProduct({0, 1, 0}, sunDirection));
    const Vector3 up = Vector3CrossProduct(sunDirection, right);
    const bool sunMoved = Vector3DistanceSqr(lastShadowSun, sunDirection) > 0.0000001f;
    const float tangent = std::tan(camera.fovy * DEG2RAD * 0.5f);
    const double now = GetTime();
    const double cameraNear = rlGetCullDistanceNear();
    const double cameraFar = rlGetCullDistanceFar();
    bool refreshed = false;

    // Give the far map priority when both updates are due so near streaming can't starve it.
    for (int i = 1; i >= 0; --i)
    {
        auto& cascade = cascades[i];
        const float nearDepth = i == 0 ? 0.0f : shadowSplit - 5.0f;
        const float farDepth = i == 0 ? shadowSplit + 5.0f : shadowDistance;
        const float averageDepth = (nearDepth + farDepth) * 0.5f;
        const float halfDepth = (farDepth - nearDepth) * 0.5f;
        const float halfWidth = tangent * farDepth;
        // Bound the entire slice with a sphere so camera rotation can't resize the projection.
        const float extent = std::ceil(std::sqrt(halfDepth * halfDepth +
                                      halfWidth * halfWidth * (1.0f + aspect * aspect))) + (i == 0 ? 5 : 12);
        const float texelSize = 2.0f * extent / settings.shadowResolution;
        const Vector3 midpoint = Vector3Add(camera.position, Vector3Scale(forward, averageDepth));
        const auto snap = [&](Vector3 axis, float grid) {
            return Vector3Scale(axis, std::round(Vector3DotProduct(midpoint, axis) / grid) * grid);
        };
        const Vector3 center = Vector3Add(Vector3Add(snap(right, texelSize), snap(up, texelSize)),
                                          snap(sunDirection, 4.0f));
        const float moved = Vector3DistanceSqr(center, cascade.center);
        const bool projectionChanged = !cascade.valid || sunMoved || extent != cascade.extent;
        const bool movedBeyondPadding = moved > (i == 0 ? 25.0f : 144.0f);
        const bool changed = moved > texelSize * texelSize * 0.25f || cascade.terrainRevision != terrainRevision;
        const bool editChanged = cascade.editRevision != editRevision;
        const double interval = i == 0 ? 0.04 : 0.10;
        const bool updateDue = editChanged || (changed && now - cascade.updatedAt >= interval);
        if (!projectionChanged && !movedBeyondPadding && !updateDue)
            continue;
        if (refreshed && !projectionChanged && moved < extent * extent * 0.25f)
            continue;

        // Include off-camera terrain towards the sun. The receiver sphere determines the lateral fit.
        constexpr float casterReach = 192.0f;
        const float lightOffset = extent + casterReach;
        const float lightDepth = 2.0f * extent + casterReach;
        const Vector3 lightEye = Vector3Add(center, Vector3Scale(sunDirection, lightOffset));
        const Camera3D light{lightEye, center, up, 2.0f * extent, CAMERA_ORTHOGRAPHIC};
        const Vector3 volumeCenter = Vector3Add(center, Vector3Scale(sunDirection, casterReach * 0.5f));
        const float halfLightDepth = lightDepth * 0.5f;
        const Vector3 aabbRadius{
            (std::abs(right.x) + std::abs(up.x)) * extent + std::abs(sunDirection.x) * halfLightDepth,
            (std::abs(right.y) + std::abs(up.y)) * extent + std::abs(sunDirection.y) * halfLightDepth,
            (std::abs(right.z) + std::abs(up.z)) * extent + std::abs(sunDirection.z) * halfLightDepth};
        const BoundingBox bounds{Vector3Subtract(volumeCenter, aabbRadius), Vector3Add(volumeCenter, aabbRadius)};

        BeginTextureMode(cascade.target);
        rlClearScreenBuffers();
        rlSetClipPlanes(0.1, lightDepth);
        BeginMode3D(light);
        rlSetCullFace(RL_CULL_FACE_FRONT);
        cascade.viewProjection = MatrixMultiply(rlGetMatrixModelview(), rlGetMatrixProjection());
        drawCasters(context, depthMaterial, cascade.viewProjection, bounds);
        rlSetCullFace(RL_CULL_FACE_BACK);
        EndMode3D();
        rlSetClipPlanes(cameraNear, cameraFar);
        EndTextureMode();

        cascade.center = center;
        cascade.extent = extent;
        cascade.updatedAt = now;
        cascade.terrainRevision = terrainRevision;
        cascade.editRevision = editRevision;
        cascade.valid = true;
        refreshed = true;
    }
    if (refreshed)
        lastShadowSun = sunDirection;

    enabled = 1;
    const float texel = 1.0f / settings.shadowResolution;
    SetShaderValue(terrain, shadowEnabledUniform, &enabled, SHADER_UNIFORM_INT);
    SetShaderValue(terrain, cameraForwardUniform, &forward, SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain, shadowTexelUniform, &texel, SHADER_UNIFORM_FLOAT);
    SetShaderValueMatrix(terrain, nearShadowMatrixUniform, cascades[0].viewProjection);
    SetShaderValueMatrix(terrain, farShadowMatrixUniform, cascades[1].viewProjection);
}

void RasterRenderBackend::DrawSky() const
{
    rlDisableBackfaceCulling();
    rlDisableDepthMask();
    DrawMesh(skyMesh, skyMaterial, MatrixIdentity());
    rlEnableDepthMask();
    rlEnableBackfaceCulling();
}

bool RasterRenderBackend::BeginScene(int width, int height)
{
    if (!hdr.BeginScene(width, height))
        return false;
    BindBlockTextureArray(blockTextures);
    return true;
}

const Material& RasterRenderBackend::ItemMaterial(bool preview) const
{
    const int enabled = preview;
    SetShaderValue(itemMaterial.shader, itemPreviewUniform, &enabled, SHADER_UNIFORM_INT);
    return itemMaterial;
}

void RasterRenderBackend::BindItemTextures(bool enabled) const
{
    BindBlockTextureArray(enabled ? blockTextures : 0);
}

void RasterRenderBackend::ClearViewmodelDepth() const
{
    static const auto clear = reinterpret_cast<GlBufferMode>(rlGetProcAddress("glClear"));
    rlDrawRenderBatchActive();
    if (clear)
        clear(0x0100); // GL_DEPTH_BUFFER_BIT
}

void RasterRenderBackend::CopyOpaque(bool underwater)
{
    const auto& opaque = hdr.CopyOpaque();
    transparentMaterial.maps[opaqueColorMap].texture = opaque.texture;
    transparentMaterial.maps[opaqueDepthMap].texture = opaque.depth;
    const int submerged = underwater;
    const Vector2 clips{static_cast<float>(rlGetCullDistanceNear()), static_cast<float>(rlGetCullDistanceFar())};
    SetShaderValue(transparentMaterial.shader, transparentClipUniform, &clips, SHADER_UNIFORM_VEC2);
    SetShaderValue(transparentMaterial.shader, transparentUnderwaterUniform, &submerged, SHADER_UNIFORM_INT);
}

void RasterRenderBackend::Present(const Camera3D& camera, bool underwater)
{
    BindBlockTextureArray(0);
    hdr.Present(camera, underwater);
}

const Material& RasterRenderBackend::TransparentMaterial() const
{
    return transparentMaterial;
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
    ReleaseShadowTargets();
    if (transparentMaterial.maps)
    {
        transparentMaterial.maps[opaqueColorMap].texture = {};
        transparentMaterial.maps[opaqueDepthMap].texture = {};
        UnloadMaterial(transparentMaterial);
    }
    hdr.Unload();
    if (skyMesh.vertexCount > 0)
        UnloadMesh(skyMesh);
    if (skyMaterial.maps)
        UnloadMaterial(skyMaterial);
    if (terrainMaterial.maps)
        UnloadMaterial(terrainMaterial);
    if (depthMaterial.maps)
        UnloadMaterial(depthMaterial);
    if (itemMaterial.maps)
        UnloadMaterial(itemMaterial);
    if (blockTextures)
        rlUnloadTexture(blockTextures);
    blockTextures = 0;
    skyMesh = {};
    skyMaterial = {};
    terrainMaterial = {};
    depthMaterial = {};
    itemMaterial = {};
    transparentMaterial = {};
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
    {
        if (CheckCollisionPointRec(mouse, ShadowButton(screenWidth, -1)))
            settings.shadows = !settings.shadows;
        for (int i = 0; i < 3; ++i)
        {
            if (settings.shadows && CheckCollisionPointRec(mouse, ShadowButton(screenWidth, i)))
                settings.shadowResolution = shadowResolutions[i];
            const Rectangle track = SliderTrack(screenWidth, i);
            if (CheckCollisionPointRec(mouse, {track.x - 8, track.y - 7, track.width + 16, 19}))
                dragging = i;
        }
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
    DrawText("Lighting & atmosphere", left, 23, 20, text);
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
    DrawLine(left, 120, right, 120, {53, 68, 74, 255});
    const auto drawButton = [&](int option, const char* label, bool selected, bool active) {
        const auto bounds = ShadowButton(screenWidth, option);
        const int x = static_cast<int>(bounds.x + (bounds.width - MeasureText(label, 14)) * 0.5f);
        DrawRectangleRounded(bounds, 0.30f, 5, selected ? accent : Color{43, 57, 63, 255});
        DrawText(label, x, static_cast<int>(bounds.y) + 5, 14, selected ? panelColor : (active ? text : muted));
    };
    DrawText("Sun shadows", left, 135, 14, muted);
    drawButton(-1, settings.shadows ? "On" : "Off", settings.shadows, true);
    DrawText("Cascade size", left, 166, 14, muted);
    for (int i = 0; i < 3; ++i)
        drawButton(i, TextFormat("%d", shadowResolutions[i]),
                   settings.shadows && settings.shadowResolution == shadowResolutions[i], settings.shadows);
}
