#pragma once

enum class MenuScreen { Playing, Paused, Options };
enum class WorldMenuAction { None, Save, Load, Quit };

struct PauseMenu
{
    int renderDistance;
    int maxRenderDistance;
    MenuScreen screen = MenuScreen::Playing;
    int selected = 0;
    WorldMenuAction worldAction = WorldMenuAction::None;
    const char* saveStatus = nullptr;
    bool confirmLoad = false;
    bool draggingDistance = false;
    int previewDistance = 0;
};

void UpdatePauseMenu(PauseMenu& menu, int width, int height);
void DrawPauseMenu(const PauseMenu& menu, int width, int height);
