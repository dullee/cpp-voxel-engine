#include "visibility.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace visibility
{
namespace
{
constexpr float clipMargin = 0.001f;
constexpr float depthMargin = 0.01f;

Vector4 ToClip(Vector3 point, const Matrix& matrix)
{
    return {
        matrix.m0 * point.x + matrix.m4 * point.y + matrix.m8 * point.z + matrix.m12,
        matrix.m1 * point.x + matrix.m5 * point.y + matrix.m9 * point.z + matrix.m13,
        matrix.m2 * point.x + matrix.m6 * point.y + matrix.m10 * point.z + matrix.m14,
        matrix.m3 * point.x + matrix.m7 * point.y + matrix.m11 * point.z + matrix.m15,
    };
}

bool CanProjectDepth(Vector4 point)
{
    return point.w > clipMargin && point.z > -point.w + clipMargin && point.z < point.w - clipMargin;
}

struct TileRange
{
    int first;
    int end;
};

TileRange TilesOverlapping(float min, float max, int count)
{
    const float size = static_cast<float>(count);
    const float first = std::clamp((min * 0.5f + 0.5f) * size, 0.0f, size);
    const float end = std::clamp((max * 0.5f + 0.5f) * size, 0.0f, size);
    return {static_cast<int>(std::floor(first)), static_cast<int>(std::ceil(end))};
}

TileRange TilesInside(float min, float max, int count)
{
    const float size = static_cast<float>(count);
    const float first = std::clamp((min * 0.5f + 0.5f) * size, 0.0f, size);
    const float end = std::clamp((max * 0.5f + 0.5f) * size, 0.0f, size);
    return {static_cast<int>(std::ceil(first)), static_cast<int>(std::floor(end))};
}

struct Edge
{
    float a, b, c;

    bool CoversTile(float x, float y) const
    {
        return a * x + b * y + c > 0.001f;
    }
};
}

Frustum::Frustum(const Matrix& matrix) : viewProjection(matrix), planes{{
    {matrix.m3 + matrix.m0, matrix.m7 + matrix.m4, matrix.m11 + matrix.m8, matrix.m15 + matrix.m12},
    {matrix.m3 - matrix.m0, matrix.m7 - matrix.m4, matrix.m11 - matrix.m8, matrix.m15 - matrix.m12},
    {matrix.m3 + matrix.m1, matrix.m7 + matrix.m5, matrix.m11 + matrix.m9, matrix.m15 + matrix.m13},
    {matrix.m3 - matrix.m1, matrix.m7 - matrix.m5, matrix.m11 - matrix.m9, matrix.m15 - matrix.m13},
    {matrix.m3 + matrix.m2, matrix.m7 + matrix.m6, matrix.m11 + matrix.m10, matrix.m15 + matrix.m14},
    {matrix.m3 - matrix.m2, matrix.m7 - matrix.m6, matrix.m11 - matrix.m10, matrix.m15 - matrix.m14},
}} {}

std::optional<ProjectedBounds> Frustum::ProjectBounds(BoundingBox bounds, bool projectScreen) const
{
    // The most inward corner gives the largest plane value anywhere in the box.
    for (const Vector4& plane : planes)
    {
        const float x = plane.x < 0.0f ? bounds.min.x : bounds.max.x;
        const float y = plane.y < 0.0f ? bounds.min.y : bounds.max.y;
        const float z = plane.z < 0.0f ? bounds.min.z : bounds.max.z;
        if (plane.x * x + plane.y * y + plane.z * z + plane.w < -clipMargin)
            return std::nullopt;
    }

    const Matrix& matrix = viewProjection;
    const float nearestDepth = matrix.m3 * (matrix.m3 < 0.0f ? bounds.max.x : bounds.min.x) +
                               matrix.m7 * (matrix.m7 < 0.0f ? bounds.max.y : bounds.min.y) +
                               matrix.m11 * (matrix.m11 < 0.0f ? bounds.max.z : bounds.min.z) + matrix.m15;
    const float infinity = std::numeric_limits<float>::infinity();
    ProjectedBounds projection{infinity, infinity, -infinity, -infinity, nearestDepth, projectScreen};
    if (!projectScreen)
        return projection;

    for (int corner = 0; corner < 8; ++corner)
    {
        const Vector3 point{corner & 1 ? bounds.max.x : bounds.min.x,
                            corner & 2 ? bounds.max.y : bounds.min.y,
                            corner & 4 ? bounds.max.z : bounds.min.z};
        const Vector4 clip = ToClip(point, viewProjection);
        if (!CanProjectDepth(clip))
        {
            projection.canTestOcclusion = false;
            return projection;
        }

        const float inverseDepth = 1.0f / clip.w;
        const float x = clip.x * inverseDepth;
        const float y = clip.y * inverseDepth;
        projection.left = std::min(projection.left, x);
        projection.bottom = std::min(projection.bottom, y);
        projection.right = std::max(projection.right, x);
        projection.top = std::max(projection.top, y);
    }

    return projection;
}

OcclusionBuffer::OcclusionBuffer(const Matrix& viewProjection, Vector3 eye) : viewProjection(viewProjection), eye(eye)
{
    depths.fill(std::numeric_limits<float>::infinity());
}

bool OcclusionBuffer::CanCoverTile(const ProjectedBounds& bounds) const
{
    if (!bounds.canTestOcclusion)
        return true;

    const TileRange xs = TilesInside(bounds.left, bounds.right, columns);
    const TileRange ys = TilesInside(bounds.bottom, bounds.top, rows);
    return xs.first < xs.end && ys.first < ys.end;
}

void OcclusionBuffer::Add(const Occluder& occluder)
{
    const auto& normal = occluder.normal;
    const auto& origin = occluder.corners[0];
    if (normal.x * (eye.x - origin.x) + normal.y * (eye.y - origin.y) + normal.z * (eye.z - origin.z) <= 0.0f)
        return;

    const float infinity = std::numeric_limits<float>::infinity();
    float left = infinity, bottom = infinity, right = -infinity, top = -infinity;
    Vector2 points[4];
    float farthestDepth = 0.0f;
    for (int i = 0; i < 4; ++i)
    {
        const Vector4 clip = ToClip(occluder.corners[i], viewProjection);
        // Leave clipped polygons out of the depth grid instead of guessing their coverage.
        if (!CanProjectDepth(clip))
            return;

        const float inverseDepth = 1.0f / clip.w;
        const float x = (clip.x * inverseDepth * 0.5f + 0.5f) * columns;
        const float y = (clip.y * inverseDepth * 0.5f + 0.5f) * rows;
        points[i] = {x, y};
        left = std::min(left, x);
        bottom = std::min(bottom, y);
        right = std::max(right, x);
        top = std::max(top, y);
        farthestDepth = std::max(farthestDepth, clip.w);
    }

    const TileRange xs{static_cast<int>(std::ceil(std::clamp(left, 0.0f, float(columns)))),
                       static_cast<int>(std::floor(std::clamp(right, 0.0f, float(columns))))};
    const TileRange ys{static_cast<int>(std::ceil(std::clamp(bottom, 0.0f, float(rows)))),
                       static_cast<int>(std::floor(std::clamp(top, 0.0f, float(rows))))};
    if (xs.first >= xs.end || ys.first >= ys.end)
        return;

    const float winding = (points[1].x - points[0].x) * (points[2].y - points[0].y) -
                          (points[1].y - points[0].y) * (points[2].x - points[0].x);
    if (winding <= 0.0f)
        return;

    Edge edges[4];
    for (int i = 0; i < 4; ++i)
    {
        const Vector2 start = points[i];
        const Vector2 end = points[(i + 1) % 4];
        const float a = start.y - end.y;
        const float b = end.x - start.x;
        // Offset to the tile corner with the lowest edge value once per edge.
        edges[i] = {a, b, -a * start.x - b * start.y + std::min(a, 0.0f) + std::min(b, 0.0f)};
    }

    for (int y = ys.first; y < ys.end; ++y)
    {
        for (int x = xs.first; x < xs.end; ++x)
        {
            float& depth = depths[x + y * columns];
            if (depth <= farthestDepth)
                continue;

            const float tileX = static_cast<float>(x);
            const float tileY = static_cast<float>(y);
            if (edges[0].CoversTile(tileX, tileY) && edges[1].CoversTile(tileX, tileY) &&
                edges[2].CoversTile(tileX, tileY) && edges[3].CoversTile(tileX, tileY))
            {
                depth = farthestDepth;
                hasCoverage = true;
            }
        }
    }
}

bool OcclusionBuffer::IsOccluded(const ProjectedBounds& bounds) const
{
    if (!hasCoverage || !bounds.canTestOcclusion)
        return false;

    const TileRange xs = TilesOverlapping(bounds.left - clipMargin, bounds.right + clipMargin, columns);
    const TileRange ys = TilesOverlapping(bounds.bottom - clipMargin, bounds.top + clipMargin, rows);
    if (xs.first >= xs.end || ys.first >= ys.end)
        return false;

    // Every touched tile must be fully covered by geometry in front of the whole box.
    for (int y = ys.first; y < ys.end; ++y)
        for (int x = xs.first; x < xs.end; ++x)
            if (depths[x + y * columns] + depthMargin >= bounds.nearestDepth)
                return false;
    return true;
}
}
