#pragma once

#include <array>
#include <optional>

#include "raylib.h"

namespace visibility
{
struct Occluder
{
    std::array<Vector3, 4> corners;
    Vector3 normal;
    float areaSquared;
};

struct ProjectedBounds
{
    float left, bottom, right, top;
    float nearestDepth;
    bool canTestOcclusion;
};

class Frustum
{
public:
    explicit Frustum(const Matrix& viewProjection);
    std::optional<ProjectedBounds> ProjectBounds(BoundingBox bounds, bool projectScreen) const;

private:
    Matrix viewProjection;
    std::array<Vector4, 6> planes;
};

class OcclusionBuffer
{
public:
    OcclusionBuffer(const Matrix& viewProjection, Vector3 eye);
    bool CanCoverTile(const ProjectedBounds& bounds) const;
    void Add(const Occluder& occluder);
    bool IsOccluded(const ProjectedBounds& bounds) const;

private:
    static constexpr int columns = 48;
    static constexpr int rows = 27;
    Matrix viewProjection;
    Vector3 eye;
    std::array<float, columns * rows> depths;
    bool hasCoverage = false;
};
}
