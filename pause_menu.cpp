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

Rectangle Panel(int width, int height)
{
    constexpr float panelWidth = 370.0f;
    constexpr float panelHeight = 300.0f;
    return {(width - panelWidth) * 0.5f, (height - panelHeight) * 0.5f, panelWidth, panelHeight};
}

Rectangle PauseButton(Rectangle panel, int row)
{
    return {panel.x + 28.0f, panel.y + 82.0f + row * 57.0f, panel.width - 56.0f, 45.0f};
}

Rectangle DistanceButton(Rectangle panel, int direction)
{
    return {panel.x + (direction < 0 ? 28.0f : panel.width - 80.0f), panel.y + 124.0f, 52.0f, 44.0f};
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

    const Rectangle panel = Panel(width, height);
    if (menu.screen == MenuScreen::Paused)
    {
        if (IsKeyPressed(KEY_UP))
            menu.selected = (menu.selected + 2) % 3;
        if (IsKeyPressed(KEY_DOWN))
            menu.selected = (menu.selected + 1) % 3;

        int action = IsKeyPressed(KEY_ENTER) ? menu.selected : -1;
        for (int row = 0; row < 3; ++row)
            if (Clicked(PauseButton(panel, row)))
                action = row;

        if (action == 0)
            SetScreen(menu, MenuScreen::Playing);
        else if (action == 1)
            SetScreen(menu, MenuScreen::Options);
        else if (action == 2)
            menu.quit = true;
        return;
    }

    if (IsKeyPressed(KEY_LEFT) || Clicked(DistanceButton(panel, -1)))
        menu.renderDistance = std::max(1, menu.renderDistance - 1);
    if (IsKeyPressed(KEY_RIGHT) || Clicked(DistanceButton(panel, 1)))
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
    const Rectangle panel = Panel(width, height);
    DrawRectangleRounded(panel, 0.07f, 8, panelColor);
    const int centerX = width / 2;

    if (menu.screen == MenuScreen::Paused)
    {
        CenteredText("Paused", centerX, static_cast<int>(panel.y) + 25, 32, RAYWHITE);
        constexpr const char* labels[] = {"Resume", "Options", "Quit"};
        for (int row = 0; row < 3; ++row)
            DrawButton(PauseButton(panel, row), labels[row], menu.selected == row);
        CenteredText("Esc to resume", centerX, static_cast<int>(panel.y) + 264, 16, mutedColor);
        return;
    }

    CenteredText("Options", centerX, static_cast<int>(panel.y) + 25, 32, RAYWHITE);
    CenteredText("Chunk render distance", centerX, static_cast<int>(panel.y) + 86, 20, RAYWHITE);
    DrawButton(DistanceButton(panel, -1), "-", false, menu.renderDistance > 1);
    DrawButton(DistanceButton(panel, 1), "+", false, menu.renderDistance < menu.maxRenderDistance);
    CenteredText(TextFormat("%d %s", menu.renderDistance, menu.renderDistance == 1 ? "chunk" : "chunks"),
                 centerX, static_cast<int>(panel.y) + 135, 22, accentColor);
    DrawButton(BackButton(panel), "Back", false);
    CenteredText("Left / Right to adjust   Home / End for limits", centerX, static_cast<int>(panel.y) + 264, 15, mutedColor);
}
