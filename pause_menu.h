#pragma once

enum class MenuScreen { Playing, Paused, Options };

struct PauseMenu
{
    int renderDistance;
    int maxRenderDistance;
    MenuScreen screen = MenuScreen::Playing;
    int selected = 0;
    bool quit = false;
};

void UpdatePauseMenu(PauseMenu& menu, int width, int height);
void DrawPauseMenu(const PauseMenu& menu, int width, int height);
