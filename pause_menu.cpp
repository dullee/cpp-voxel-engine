#include "pause_menu.h"

#include <algorithm>

#include "raylib.h"

namespace
{
constexpr Color panelColor{24, 34, 30, 255};
constexpr Color buttonColor{41, 55, 47, 255};
constexpr Color focusColor{58, 79, 65, 255};
constexpr Color accentColor{173, 218, 153, 255};
constexpr Color mutedColor{182, 196, 185, 255};
constexpr int pauseRows = 5;

Rectangle Panel(int width, int height, MenuScreen screen)
{
    constexpr float panelWidth = 370.0f;
    const float panelHeight = screen == MenuScreen::Paused ? 330.0f : 300.0f;
    return {(width - panelWidth) * 0.5f, (height - panelHeight) * 0.5f, panelWidth, panelHeight};
}

Rectangle PauseButton(Rectangle panel, int row)
{
    return {panel.x + 28.0f, panel.y + 65.0f + row * 45.0f, panel.width - 56.0f, 39.0f};
}

Rectangle DistanceTrack(Rectangle panel)
{
    return {panel.x + 38.0f, panel.y + 154.0f, panel.width - 76.0f, 6.0f};
}

Rectangle BackButton(Rectangle panel)
{
    return {panel.x + 28.0f, panel.y + 204.0f, panel.width - 56.0f, 45.0f};
}

bool Clicked(Rectangle bounds)
{
    return IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && CheckCollisionPointRec(GetMousePosition(), bounds);
}

void CenteredText(const char* text, int centerX, int y, int fontSize, Color color)
{
    DrawText(text, centerX - MeasureText(text, fontSize) / 2, y, fontSize, color);
}

void DrawButton(Rectangle bounds, const char* label, bool selected, bool enabled = true)
{
    const bool highlighted = enabled && (selected || CheckCollisionPointRec(GetMousePosition(), bounds));
    DrawRectangleRounded(bounds, 0.22f, 6, highlighted ? focusColor : buttonColor);
    if (highlighted)
        DrawRectangleRoundedLines(bounds, 0.22f, 6, accentColor);
    CenteredText(label, static_cast<int>(bounds.x + bounds.width * 0.5f),
                 static_cast<int>(bounds.y + (bounds.height - 20.0f) * 0.5f), 20,
                 enabled ? RAYWHITE : mutedColor);
}

void SetScreen(PauseMenu& menu, MenuScreen screen)
{
    menu.screen = screen;
    menu.selected = 0;
    menu.draggingDistance = false;
    menu.confirmLoad = false;
    menu.saveStatus = nullptr;
}
}

void UpdatePauseMenu(PauseMenu& menu, int width, int height)
{
    if (IsKeyPressed(KEY_ESCAPE))
    {
        if (menu.screen == MenuScreen::Options || menu.screen == MenuScreen::Playing)
            SetScreen(menu, MenuScreen::Paused);
        else
            SetScreen(menu, MenuScreen::Playing);
        return;
    }
    if (menu.screen == MenuScreen::Playing)
        return;

    const Rectangle panel = Panel(width, height, menu.screen);
    if (menu.screen == MenuScreen::Paused)
    {
        if (IsKeyPressed(KEY_UP))
            menu.selected = (menu.selected + pauseRows - 1) % pauseRows;
        if (IsKeyPressed(KEY_DOWN))
            menu.selected = (menu.selected + 1) % pauseRows;

        int action = IsKeyPressed(KEY_ENTER) ? menu.selected : -1;
        for (int row = 0; row < pauseRows; ++row)
            if (Clicked(PauseButton(panel, row)))
                action = row;

        if (action >= 0 && action != 2)
            menu.confirmLoad = false;
        if (action == 0)
            SetScreen(menu, MenuScreen::Playing);
        else if (action == 1)
            menu.worldAction = WorldMenuAction::Save;
        else if (action == 2)
        {
            if (menu.confirmLoad)
            {
                menu.worldAction = WorldMenuAction::Load;
                menu.confirmLoad = false;
            }
            else
            {
                menu.confirmLoad = true;
                menu.saveStatus = "Load again to discard unsaved changes";
            }
        }
        else if (action == 3)
            SetScreen(menu, MenuScreen::Options);
        else if (action == 4)
            menu.worldAction = WorldMenuAction::Quit;
        return;
    }

    const Rectangle track = DistanceTrack(panel);
    const Rectangle sliderHitbox{track.x - 10.0f, track.y - 13.0f, track.width + 20.0f, 32.0f};
    if (Clicked(sliderHitbox))
        menu.draggingDistance = true;

    if (menu.draggingDistance)
    {
        const float fraction = std::clamp((GetMouseX() - track.x) / track.width, 0.0f, 1.0f);
        menu.previewDistance = 1 + static_cast<int>(fraction * (menu.maxRenderDistance - 1) + 0.5f);
        // Avoid rebuilding the streaming queue for every mouse position while dragging.
        if (!IsMouseButtonDown(MOUSE_BUTTON_LEFT))
        {
            menu.renderDistance = menu.previewDistance;
            menu.draggingDistance = false;
        }
        return;
    }

    if (IsKeyPressed(KEY_LEFT))
        menu.renderDistance = std::max(1, menu.renderDistance - 1);
    if (IsKeyPressed(KEY_RIGHT))
        menu.renderDistance = std::min(menu.maxRenderDistance, menu.renderDistance + 1);
    if (IsKeyPressed(KEY_HOME))
        menu.renderDistance = 1;
    if (IsKeyPressed(KEY_END))
        menu.renderDistance = menu.maxRenderDistance;
    if (IsKeyPressed(KEY_ENTER) || Clicked(BackButton(panel)))
        SetScreen(menu, MenuScreen::Paused);
}

void DrawPauseMenu(const PauseMenu& menu, int width, int height)
{
    if (menu.screen == MenuScreen::Playing)
        return;

    DrawRectangle(0, 0, width, height, Fade(BLACK, 0.65f));
    const Rectangle panel = Panel(width, height, menu.screen);
    DrawRectangleRounded(panel, 0.07f, 8, panelColor);
    const int centerX = width / 2;

    if (menu.screen == MenuScreen::Paused)
    {
        CenteredText("Paused", centerX, static_cast<int>(panel.y) + 25, 32, RAYWHITE);
        const char* labels[pauseRows] = {"Resume", "Save world", menu.confirmLoad ? "Confirm load" : "Load saved world",
                                        "Options", "Save and quit"};
        for (int row = 0; row < pauseRows; ++row)
            DrawButton(PauseButton(panel, row), labels[row], menu.selected == row);
        if (menu.saveStatus)
            CenteredText(menu.saveStatus, centerX, static_cast<int>(panel.y) + 302, 14, mutedColor);
        return;
    }

    CenteredText("Options", centerX, static_cast<int>(panel.y) + 25, 32, RAYWHITE);
    CenteredText("Chunk render distance", centerX, static_cast<int>(panel.y) + 86, 20, RAYWHITE);
    const int distance = menu.draggingDistance ? menu.previewDistance : menu.renderDistance;
    CenteredText(TextFormat("%d %s", distance, distance == 1 ? "chunk" : "chunks"),
                 centerX, static_cast<int>(panel.y) + 116, 22, accentColor);
    const Rectangle track = DistanceTrack(panel);
    const float filled = track.width * (distance - 1) / std::max(1, menu.maxRenderDistance - 1);
    DrawRectangleRec(track, buttonColor);
    DrawRectangleRec({track.x, track.y, filled, track.height}, accentColor);
    DrawCircleV({track.x + filled, track.y + track.height * 0.5f}, 9.0f, accentColor);
    CenteredText("1", static_cast<int>(track.x), static_cast<int>(track.y + 20.0f), 14, mutedColor);
    CenteredText(TextFormat("%d", menu.maxRenderDistance), static_cast<int>(track.x + track.width),
                 static_cast<int>(track.y + 20.0f), 14, mutedColor);
    DrawButton(BackButton(panel), "Back", false);
    CenteredText("Left / Right to adjust   Home / End for limits", centerX, static_cast<int>(panel.y) + 264, 15, mutedColor);
}
