#include "skybox.h"

#include "raymath.h"
#include "rlgl.h"

namespace
{
constexpr char vertexShader[] = R"glsl(#version 330
in vec3 vertexPosition;
uniform mat4 matView;
uniform mat4 matProjection;
out vec3 skyDirection;

void main()
{
    skyDirection = vertexPosition;
    // Use camera rotation alone and place the sky on the far depth plane.
    vec4 clip = matProjection * vec4(mat3(matView) * vertexPosition, 1.0);
    gl_Position = clip.xyww;
}
)glsl";

constexpr char fragmentShader[] = R"glsl(#version 330
in vec3 skyDirection;
out vec4 finalColor;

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

void main()
{
    vec3 ray = normalize(skyDirection);
    vec3 horizon = vec3(0.77, 0.87, 0.93);
    vec3 zenith = vec3(0.20, 0.47, 0.78);
    vec3 sky = mix(horizon, zenith, pow(max(ray.y, 0.0), 0.55));
    sky = mix(sky, vec3(0.58, 0.69, 0.76), smoothstep(0.0, 0.55, -ray.y));

    float sun = max(dot(ray, normalize(vec3(0.46, 0.44, -0.78))), 0.0);
    sky += vec3(0.20, 0.14, 0.07) * pow(sun, 12.0);
    sky = mix(sky, vec3(1.0, 0.97, 0.86), smoothstep(0.9994, 0.99965, sun));

    if (ray.y > 0.01)
    {
        vec2 cloudPosition = ray.xz / (ray.y + 0.20) * 3.2 + vec2(5.4, 2.8);
        float density = 0.59 * noise(cloudPosition) + 0.28 * noise(cloudPosition * 2.1)
                      + 0.13 * noise(cloudPosition * 4.3);
        float cloud = smoothstep(0.52, 0.73, density) * smoothstep(0.01, 0.24, ray.y);
        sky = mix(sky, mix(vec3(0.80, 0.86, 0.90), vec3(1.0, 0.99, 0.96), cloud), cloud * 0.92);
    }
    finalColor = vec4(sky, 1.0);
}
)glsl";
}

Skybox::Skybox()
{
    Shader shader = LoadShaderFromMemory(vertexShader, fragmentShader);
    if (!IsShaderValid(shader) || shader.id == rlGetShaderIdDefault())
    {
        UnloadShader(shader);
        return;
    }
    material = LoadMaterialDefault();
    material.shader = shader;
    mesh = GenMeshCube(2.0f, 2.0f, 2.0f);
}

Skybox::~Skybox()
{
    Unload();
}

void Skybox::Unload()
{
    if (material.maps)
    {
        UnloadMesh(mesh);
        UnloadMaterial(material);
        mesh = {};
        material = {};
    }
}

void Skybox::Draw() const
{
    if (mesh.vertexCount == 0)
        return;
    rlDisableBackfaceCulling();
    rlDisableDepthMask();
    DrawMesh(mesh, material, MatrixIdentity());
    rlEnableDepthMask();
    rlEnableBackfaceCulling();
}
