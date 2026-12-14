#pragma once

#include <array>
#include <optional>

#include "raylib.h"

namespace visibility
{
struct Occluder
{
    std::array<Vector3, 4> corners;
    float areaSquared;
};

struct ProjectedBounds
{
    float left, bottom, right, top;
    float nearestDepth;
    bool canTestOcclusion;
};

std::optional<ProjectedBounds> ProjectBounds(BoundingBox bounds, const Matrix& viewProjection);

class OcclusionBuffer
{
public:
    OcclusionBuffer();
    bool CanCoverTile(const ProjectedBounds& bounds) const;
    void Add(const Occluder& occluder, const Matrix& viewProjection);
    bool IsOccluded(const ProjectedBounds& bounds) const;

private:
    static constexpr int columns = 48;
    static constexpr int rows = 27;
    std::array<float, columns * rows> depths;
};
}
