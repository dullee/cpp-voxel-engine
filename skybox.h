#pragma once

#include "raylib.h"

class Skybox
{
public:
    Skybox();
    ~Skybox();

    Skybox(const Skybox&) = delete;
    Skybox& operator=(const Skybox&) = delete;

    void Draw() const;
    void Unload();

private:
    Mesh mesh{};
    Material material{};
};
