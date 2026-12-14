#include "debug_hud.h"

#include <algorithm>
#include <cmath>

#include "raylib.h"

namespace
{
constexpr Color panel{17, 27, 32, 242};
constexpr Color plotBackground{11, 18, 23, 255};
constexpr Color divider{53, 68, 74, 255};
constexpr Color text{236, 245, 244, 255};
constexpr Color muted{156, 180, 183, 255};
constexpr Color accent{118, 224, 195, 255};

void Metric(const char* label, const char* value, int x, int right, int y)
{
    DrawText(label, x, y, 14, muted);
    DrawText(value, right - MeasureText(value, 14), y, 14, text);
}
}

void PerformanceHud::RecordFrame(float seconds)
{
    if (seconds <= 0.0f || !std::isfinite(seconds))
        return;
    frameTimes[next] = seconds * 1000.0f;
    next = (next + 1) % historySize;
    count = std::min(count + 1, historySize);
}

void PerformanceHud::Draw(const PerformanceMetrics& metrics) const
{
    DrawRectangleRounded({12, 12, 358, 326}, 0.045f, 6, panel);
    DrawText("Performance", 26, 23, 20, text);
    DrawText(TextFormat("%d FPS", metrics.fps), 26, 49, 27, accent);
    if (count > 0)
        DrawText(TextFormat("%.1f ms", frameTimes[(next + historySize - 1) % historySize]), 208, 53, 22, text);

    const float peak = *std::max_element(frameTimes.begin(), frameTimes.end());
    DrawText("Frame time", 26, 86, 14, muted);
    const char* peakLabel = TextFormat("%.1f ms peak", peak);
    DrawText(peakLabel, 354 - MeasureText(peakLabel, 14), 86, 14, muted);
    const Rectangle plot{26, 105, 328, 68};
    DrawRectangleRounded(plot, 0.085f, 5, plotBackground);
    const float scale = std::max(20.0f, peak * 1.08f);
    const auto plotY = [&](float ms) { return plot.y + plot.height - 3.0f - ms / scale * (plot.height - 6.0f); };
    const float guideY = plotY(1000.0f / 60.0f);
    DrawLineV({plot.x, guideY}, {plot.x + plot.width, guideY}, divider);
    DrawText("16.7 ms", 31, static_cast<int>(guideY) - 11, 10, muted);
    Vector2 previous{};
    for (int i = 0; i < count; ++i)
    {
        const int index = (next + historySize - count + i) % historySize;
        const Vector2 point{plot.x + 2.0f + (plot.width - 4.0f) * (historySize - count + i) / (historySize - 1),
                            plotY(frameTimes[index])};
        if (i > 0)
            DrawLineEx(previous, point, 1.5f, accent);
        previous = point;
    }

    DrawText("Rendering", 26, 184, 15, text);
    Metric("Draw calls", TextFormat("%d", metrics.drawCalls), 26, 178, 205);
    Metric("Triangles", TextFormat("%d", metrics.triangles), 194, 354, 205);
    Metric("Chunks drawn", TextFormat("%d", metrics.visibleChunks), 26, 178, 224);
    Metric("Chunks culled", TextFormat("%d", metrics.culledChunks), 194, 354, 224);
    DrawLine(26, 244, 354, 244, divider);
    DrawText("Streaming", 26, 252, 15, text);
    Metric("Columns loaded", TextFormat("%d", metrics.loadedColumns), 26, 178, 272);
    Metric("Columns queued", TextFormat("%d", metrics.queuedColumns), 194, 354, 272);
    Metric("Stream mesh", TextFormat("%.1f ms", metrics.streamMeshMs), 26, 178, 291);
    Metric("GPU upload", TextFormat("%.1f ms", metrics.streamUploadMs), 194, 354, 291);
    Metric("Edit mesh", TextFormat("%.1f ms", metrics.editMeshMs), 26, 178, 310);
    Metric("Edit chunks queued", TextFormat("%d", metrics.dirtyChunks), 194, 354, 310);
}

void DrawGameplayStatus(int screenWidth, int screenHeight, const char* movement, int buildDenominator,
                        const char* material)
{
    const char* status = TextFormat("%s   |   %s 1/%d", movement, material, buildDenominator);
    const int width = MeasureText(status, 14) + 24;
    const int x = screenWidth - width - 12;
    DrawRectangleRounded({static_cast<float>(x), static_cast<float>(screenHeight - 32), static_cast<float>(width), 24},
                         0.45f, 6, panel);
    DrawText(status, x + 12, screenHeight - 27, 14, text);
}
