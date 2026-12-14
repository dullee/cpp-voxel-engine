#pragma once

#include <array>

struct PerformanceMetrics
{
    int fps;
    int drawCalls;
    int triangles;
    int visibleChunks;
    int culledChunks;
    int loadedColumns;
    int queuedColumns;
    double streamMeshMs;
    double streamUploadMs;
    double editMeshMs;
    int dirtyChunks;
};

class PerformanceHud
{
public:
    void RecordFrame(float seconds);
    void Draw(const PerformanceMetrics& metrics) const;

private:
    static constexpr int historySize = 180;
    std::array<float, historySize> frameTimes{};
    int next = 0;
    int count = 0;
};

void DrawGameplayStatus(int screenWidth, int screenHeight, const char* movement, int buildDenominator,
                        const char* material);
