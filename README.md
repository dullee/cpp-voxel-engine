# Learn C++ by building a voxel engine

Build toward a small first-person voxel sandbox. The first playable version has a few chunks, a camera you can move, and blocks you can place and remove. Each milestone produces something you can run or check by hand.

## Run the terrain demo on Windows

Use CMake and the Visual Studio 2022 C++ toolchain. The first configure downloads raylib 6.0.

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Debug
.\build\Debug\voxel_engine.exe
```

Launch with `--test-world` for flat terrain and a practice area with mining samples, a pool, worn tools, a workstation, and a target dummy. The dummy stands ahead and slightly right of spawn. The test world uses a separate save and starts at a 24-chunk render distance. Add `--save "new-test.world"` to start a fresh copy.

The demo streams seeded Perlin terrain with lowlands, mountain ridges, and winding caves. Each column stacks eight 16 × 16 × 16 chunks for a 128-block world height. Tunnels stay under solid rock, with rare, small entrances where selected sites connect to a shallow passage. Terrain and caves continue across chunk boundaries and through negative coordinates.

Green grass caps dry terrain, with brown dirt beneath it and gray stone deeper down. Underwater ground starts with dirt. The distant terrain meshes use the same layers.

The procedural sky uses approximate Rayleigh and Mie scattering, with a warm glow near the horizon as the sun lowers. Terrain receives directional sunlight and AO-weighted sky and ground ambient light. Two sunlight shadow maps cover the first 32 blocks and the next 128 blocks, blending at the split and fading into the distance fog. Both maps snap to the light's texel grid and reuse depth between updates. Altitude-dependent distance fog blends distant meshes into the same atmosphere.

Water fills low terrain up to sea level. The detailed mesher puts water and glass in the transparent buffers, omitting faces shared by blocks of the same material. The transparent pass draws those buffers back to front over the opaque scene. The shader uses Fresnel reflection, ripples on water, and absorption based on the copied opaque depth. When your eyes go underwater, the post-process tints and fogs the submerged part of the view.

The material table in `block_material.h` supplies collision flags and GPU shading properties. The renderer keeps the scene in a half-float HDR framebuffer, blurs highlights above 1.0 in four bloom levels, then applies ACES tone mapping, gamma correction, and FXAA. Light blocks glow in bloom. The terrain lighting still comes from the sky, sun, and ambient occlusion.

- **WASD** walks and **Space** jumps. The player starts in walk mode and collides with solid blocks.
- In water, **WASD** swims, **Space** rises, and **Left Ctrl** dives. Releasing the vertical controls lets you float back toward the surface.
- **V** toggles fly mode. In flight, **Space / Left Ctrl** moves up and down, and you can pass through terrain. Switching back to walking from inside terrain moves you to the first clear space above you.
- Hold **Shift** to run. Footsteps follow the walk or run cycle and change sound with the ground material. Jumping and landing have their own sounds.
- Move the mouse to look around. **Tab** releases or captures the cursor.
- Resize or maximize the window using its borders and title bar. **Alt+Enter** or **F11** toggles borderless fullscreen at the monitor's current resolution.
- Aim the crosshair at an outlined block within 12 blocks to target it with an equipped item.
- **F1–F9** select voxel size for placing and breaking. **F1** selects standard, **F2** half, **F3** quarter, **F4** eighth, and so on down to the configured minimum.
- **F** toggles triangle wireframe. **P** toggles the performance panel and frame-time graph.
- **L** opens the separate lighting and atmosphere panel. Use **Tab** to release the mouse and tune sun elevation, fog density, and ambient intensity live. Toggle shadows here and select a per-cascade resolution of **512**, **1024** (default), or **2048**.
- **O** toggles CPU occlusion culling in both solid and wireframe views. Wireframe also depth-tests its lines against solid terrain, so covered edges stay hidden.
- **Esc** pauses or resumes gameplay. Open **Options** to change chunk render distance.

### Voxel items

- **1–6** select hotbar slots. All six hold items. The dirt bundle, voxel shaper, and stone pickaxe start in slots **2–4**.
- **E** opens or closes the 24-slot backpack. Hover a slot and press **1–6** to exchange its contents with that hotbar slot. Left-drag to move, merge compatible stacks up to their limit, or swap items. Right-drag to move half a stack, rounded up. Release outside a slot or close the inventory to cancel a drag.
- Broken blocks drop as items. Walk near them to collect them, then equip a block stack and **left click** to place one against the targeted face. A successful placement uses one from the stack.
- Mined pieces keep their material and size. Pieces of the same material and size stack together. The hotbar and inventory label sub-block stacks with their size, and **F1–F9** set the size for mining and the shaper.
- Select an empty slot and **hold left click** to break grass, dirt, or glass by hand. Stone and light blocks require the **stone pickaxe**. The pickaxe uses one durability per successful break.
- With the shaper equipped, **hold left click and release** to carve soft blocks. A full charge doubles the current build span, up to one standard block. **Right click** switches between carving and filling with stone. Successful edits spend one durability and start a short cooldown.
- Place a workstation from the inventory, equip a tool, aim at the workstation, and press **R** to restore it to full durability. Repair is free. The workstation can be mined and placed again.
- Equip the pistol and hold **right click** to aim. The pistol has 640 durability and spends one per shot. **Left click** fires one loaded round. Press **R** to reload, clear a jam, or interact with a station you are aiming at. Clearing a jam takes 1.1 seconds. The jam chance rises from 1% at full durability to 10% at one durability. A fresh test world puts a partially loaded pistol in slot **5**.
- The pistol slide cycles on each shot and locks back when empty. During a reload, the player tilts the pistol to the right for the magazine swap, then pushes the slide forward with their support hand after the new magazine seats. Pulling the trigger on an empty magazine animates the trigger and plays a dry click while the slide stays locked back. Glock 17 magazine and Glock 19 slide recordings are timed to the pistol animation. The sounds in the working directory's `sounds` folder can override the bundled WAV files. [Sound credits and licenses](sounds/CREDITS.md)
- Press **R** with no spare pistol ammo to cycle the slide by hand. A chambered round moves into your inventory if there is room. An empty pistol stays locked back after releasing the slide.
- The pistol plays a shorter shot in open spaces and uses the original echo tail when nearby walls and a roof enclose the shooter. Shots eject brass casings that clink on dry stone, glass, or light blocks and disappear after three seconds. Impacts leave bullet holes for the current session and kick up material-colored debris, with different sounds for soil, hard blocks, and the practice dummy.
- NPC gunfire, zombie voices and footsteps, bullet impacts, casing bounces, and ragdoll falls pan with direction and get quieter with distance. Their volume and panning update as the player moves, even while a sound is still playing.
- The practice dummy has 100 health. Body shots deal 25 damage and headshots deal 50. The dummy shows damage numbers and returns to full health three seconds after it goes down.
- A 75 HP shambler starts west of spawn, and a red-shirted 50 HP runner starts northeast. The runner sprints and attacks faster. Zombies breathe quietly while idle, roar when they spot a target, and grunt when attacking. They play footsteps while chasing and snarl on nonlethal hits. Both stagger when shot and collapse into ragdolls on death. If your HP reaches zero, you return to spawn with your inventory.
- Approach the purple zombie spawner north of the test-world target range to start a wave of three. The next wave spawns three seconds after the last zombie in the current wave dies. Landings and ragdoll impacts layer the surface's footstep sound with a separate thud.
- The blue ally near spawn shoots zombies and holds fire if you cross its line of fire. The red guard southeast of spawn patrols, shoots the player or zombies, and runs for cover when a shot hits or passes nearby. Both humans start with eight loaded rounds and sixteen in reserve per session. They reload behind cover before returning to the fight and stay hidden when their ammo is gone. They ragdoll when killed. The test area has stone cover walls around both positions. Zombies can attack both humans, and terrain blocks gunfire.
- Equip a bandage and left click while injured. The wrapping animation takes 1.65 seconds and restores up to 35 HP when it finishes. Switching items cancels it and keeps the bandage. Zombies drop bandages, and the test world has a red supply station west of spawn that restocks them.
- First person shows the player's arms as they swing tools, aim, reload, and wrap bandages. Held items sway as the camera turns, and the pistol sways less when aiming down sights. The pistol eases into a two-handed grip when standing still or aiming. While moving without aiming, the pistol stays in the right hand. Both arms pump with the running stride, and the left hand handles reloads. Press **C** for third person, where the player's head, torso, and arms follow the camera.
- In the test world, aim at the amber ammo station and press **R** to refill to 64 rounds. Press **R** at the blue gear station to get a missing pistol, pickaxe, or voxel shaper. The workstation still handles repairs.
- **Q** drops the equipped stack or tool. In the inventory, hover a slot and press **Q**, or press it while dragging to drop the stack you are carrying. Walk near dropped items to pick them up automatically when you have room. A drop made inside pickup range becomes eligible after you step away and return.
- **C** toggles the third-person camera. The hotbar shows item previews and a durability bar for tools.

Inventory and dropped items save with the world, including slot selection, counts, block sizes, durability, cooldowns, charges, and custom item state. Existing dirt stacks load as full blocks. The shaper keeps its mode and stored charge. Hold left click again to continue charging, then release to use it.

In `voxel_items.cpp`, `RegisterSandboxItems` defines the two examples. To add an item, fill an `ItemVoxelGrid` with block IDs, give the definition a stable string ID, set its stack and durability limits, and register it with a behavior. Reuse an existing behavior with different parameters or subclass `IItemBehavior`. Definitions own immutable behavior objects. Each `ItemInstance` owns its count, durability, cooldown, charges, and optional typed state in `std::any`. The shaper stores its mode and charge timer there.

For a behavior with custom state, implement `StateVersion`, `WriteState`, and `ReadState`. Save the fields the behavior needs, validate them on read, and handle older payload versions in the behavior. The world file stores the payload and its version alongside the item ID.

`ItemContext` carries the owner ID, aim ray, voxel hit, input edges, and delta time. The world adapter exposes voxel edits and item spawning. Entity-hit events currently target dropped items, and `playSound` is an optional hook for a future audio adapter. The item renderer culls internal voxel faces, writes the same block material and texture-layer attributes as terrain, and shares one uploaded mesh across world drops, held models, and cached render-texture previews.

Block edits update collision and the world journal immediately. A worker rebuilds the owning chunk and any loaded chunks affected across a face, edge, or corner. The old meshes stay visible while the render thread uploads their replacements in small steps. When a column reloads, it regenerates from the seed and reapplies its edits, including smaller voxels.

### Save and load a world

In the pause menu, **Save world** writes your edits, position, view direction, fly mode, inventory, and drops. **Load saved world** restores that snapshot after confirmation. **Save and quit** and closing the window save your current progress. The game opens the saved world automatically the next time you launch it.

On Windows, default worlds live in `%LOCALAPPDATA%\VoxelEngine`, with one file per seed and minimum voxel size. Use `--save` to pick another file. A new file uses the launch seed and voxel size. An existing file provides both settings.

```powershell
.\build\Debug\voxel_engine.exe --save "my-world.world"
```

### Terrain seed and render distance

The default world seed is `1337`. Launch with another seed to generate a different layout. The same seed recreates the same terrain.

```powershell
.\build\Debug\voxel_engine.exe --seed 42
```

In **Esc → Options**, drag the render-distance slider from **1 to 256 chunks**. The distance updates when you release the slider. You can also use the left and right arrows or **Home** and **End**. The default is **128**, and the game runs uncapped. Terrain streams within a horizontal circle that follows the player. At longer distances, the engine keeps detailed columns within 24 chunks of the streaming center and around edited regions. Distant terrain uses its own LOD stream.

### Replace block textures

Put PNG files in `textures` in the working directory, or select a folder with `--textures "my-pack"`. Launch the game to load the pack. Missing images use the built-in tiles, and other image sizes are resized to 16 × 16 with nearest-neighbor sampling.

| Faces | PNG file |
| --- | --- |
| Grass top and sides | `grass_top.png` and `grass_side.png` |
| Dirt and the bottom of grass | `dirt.png` |
| Stone, glass, water, and light | `stone.png`, `glass.png`, `water.png`, and `light.png` |
| Workstation | `workstation.png` |

Make each image tile across its edges. One repeat covers one standard block. Smaller edits keep that scale. PNG alpha modulates glass and water transparency. Opaque blocks use the RGB channels.

The loader reads each PNG into a raylib `Image`, converts it to RGBA8, and packs the rows into consecutive layers. It uploads them with `glTexImage3D` to a `GL_TEXTURE_2D_ARRAY` using sRGB storage. The array is bound on texture unit 12 during scene rendering alongside raylib's usual material maps. Magnification uses nearest-neighbor filtering, and minification blends between mip levels.

Each mesh vertex keeps its position, normal, and four normalized color bytes. Red stores the block material ID, green stores the face texture layer, and alpha stores corner AO. Both the packed upload path and raylib's regular `UploadMesh` path provide these attributes to the same shaders. The greedy mesher groups faces by block and orientation, which fixes the layer, and preserves AO boundaries. The vertex shader uses `mvp` and `matModel` and projects the block-space position onto the face to generate UVs. The fragment shader samples a `sampler2DArray` with `fract(uv)` and gradients from the continuous UVs, then applies the existing lighting and AO.

### Choose a minimum voxel size

The default minimum is `1/8`. Pass a different minimum when you launch the demo. This uses the same build.

```powershell
.\build\Debug\voxel_engine.exe --min-voxel-size 1/16
```

Valid settings are `1`, `1/2`, `1/4`, `1/8`, `1/16`, `1/32`, `1/64`, `1/128`, and `1/256`. With a minimum of `1/8`, keys **F1–F4** select the four available sizes. The HUD displays the active voxel size.

A cell subdivides into eight children when you edit it at a smaller size. Eight matching children collapse back into one cell. Untouched terrain stays at standard block resolution, and the greedy mesher merges exposed faces across different sizes. Placements need an empty region at the selected size. Use a smaller size to fill a partly occupied region or chip a piece out of a larger voxel.

The meshers calculate per-corner ambient occlusion using two side voxels and one diagonal voxel. That value dims ambient light in the shader. The detailed mesher merges flat regions with matching AO and keeps faces with an AO gradient separate. The closest LOD samples the original terrain for its top faces, and all LOD levels use exact terrain samples at mesh boundaries. Farther interiors shade the corners of their larger, simplified faces.

Walking applies gravity and checks the space swept by the player's collision box against voxel data, including across chunk seams. You can jump over one-block steps. If you fall below the world, you return to the spawn column.

The performance panel graphs the last 180 frame times, with a 16.7 ms reference line for 60 FPS. It also shows render and streaming counts, worker mesh and upload timings, and pending edit meshes. At full detail, complete 4 × 4 column regions combine their chunk geometry in small steps. When a detailed region changes, its individual chunk meshes draw while its batch is rebuilt.

Terrain starts at full detail and switches to progressively coarser meshes at 16, 28, 44, 80, and 160 chunks from the streaming center. The five LOD levels sample the surface in 2 × 2 through 32 × 32 block tiles. Returning toward the terrain restores the finer level two chunks inside each threshold, and an existing mesh can keep drawing while its replacement uploads. With LOD active, the streaming center moves on a 4 × 4 chunk grid.

The detailed worker gives missing columns around the player first priority, then prefetches regions expected to enter the detailed ring over the next four seconds of movement. It packs positions, normals, colors, and indices into one GPU upload per streamed mesh. The render thread reuses retired buffers of the same capacity once the GPU has finished drawing from them. As terrain enters the detailed ring, its existing LOD stays visible until the detailed meshes are uploaded. Distant batches split before they reach the transition so a region can usually switch on its own. During normal movement, the LOD streamer updates only regions that cross a detail band or the edge of the render disk.

A background worker builds distant meshes from the topmost solid terrain. Mesh boundaries keep exact surface heights and blend into the sampled heights over the next few blocks. Cave interiors appear in the detailed meshes. The engine combines 4 × 4 groups of eligible regions into shared meshes and trims partial regions to the circular render distance. Vertical skirts extend the exposed mesh edges down by one cell of that LOD level, stopping at the world floor. Regions with edits or edited neighboring edges use detailed meshes. Collision and block editing use the original voxel data.

Frustum culling tests the bounds of each drawable batch, region, or chunk. CPU occlusion culling skips geometry whose projected bounds are fully covered by nearer terrain. The pass rejects back-facing occluders before projecting them and only rasterizes quads that can cover a full screen tile. Wireframe uses a filled depth pass before drawing lines, so individual hidden triangles are also blocked within submitted chunks.

## Learning roadmap

| Milestone | What you build | What you learn | Checkpoint |
| --- | --- | --- | --- |
| 1. Hello Triangle | A blue triangle in a raylib window | Types, functions, `const`, structs, `while`, pixel coordinates, frames, and vertex order | Move one corner and predict where it will go. |
| 2. A 3D triangle and cube | A triangle mesh, then six cube faces made from two triangles each | Arrays, camera position and projection, the depth buffer, face winding, and mesh upload and cleanup | Orbit the cube and predict which faces are visible. |
| 3. One voxel chunk | A `16 × 16 × 16` grid of block IDs, first printed to the console and then drawn with cubes | Pointers, heap allocation, array bounds, ownership, and flattening 3D coordinates | Store 4,096 one-byte IDs and read back blocks at opposite corners. |
| 4. Chunk meshing | A mesh built from faces that touch air | Neighbor lookups, quad construction, counting output before allocating it, and CPU versus GPU buffers | One isolated block emits 12 triangles. Two face-adjacent blocks emit 20. |
| 5. Chunked terrain | Several chunks of height-based terrain | World coordinates, chunk coordinates, negative coordinates, and resource lifetimes | Adjacent solid blocks across a chunk boundary emit no shared face. |
| 6. Block editing | Move the camera, aim at a block, and place or remove it | Grid ray traversal, dirty flags, and replacing meshes | Editing an edge block refreshes the affected meshes on both sides of the boundary. |
| 7. Measure and refine | A debug overlay with frame time and triangle count | Profiling, buffer reuse, and using RAII to automate cleanup you already understand | Compare before and after numbers for one change in the same scene. |

## Lesson 1 · Hello Triangle

The terrain demo and this first exercise use the same outer frame loop. To try the 2D exercise on a copy of the project, use this as the copy's `main.cpp` and run the Windows build commands above.

```cpp
#include "raylib.h"

int main()
{
    const int width = 800;
    const int height = 450;
    InitWindow(width, height, "Hello Triangle");
    SetTargetFPS(60);

    const Vector2 top{400.0f, 100.0f};
    const Vector2 bottomLeft{250.0f, 330.0f};
    const Vector2 bottomRight{550.0f, 330.0f};

    while (!WindowShouldClose())
    {
        BeginDrawing();
        ClearBackground(RAYWHITE);
        DrawTriangle(top, bottomLeft, bottomRight, BLUE);
        EndDrawing();
    }

    CloseWindow();
    return 0;
}
```

### Read the C++

| Code | What it does |
| --- | --- |
| `#include "raylib.h"` | Gives the compiler the raylib declarations, including `Vector2` and `DrawTriangle`. CMake links the raylib implementation into the program. |
| `int main()` | Defines the function where execution starts. `return 0;` reports success. |
| `const int width = 800;` | Creates a named integer that cannot be reassigned. |
| `const Vector2 top{400.0f, 100.0f};` | Creates a struct value holding `x` and `y`. The braces initialize its fields, and the `f` suffix makes each number a `float`. |
| `while (!WindowShouldClose())` | Checks the condition at the start of each iteration. `!` flips the Boolean result so the loop runs while the window should stay open. |
| `DrawTriangle(top, bottomLeft, bottomRight, BLUE);` | Calls a function with four arguments. The first three are vertex positions and the last is a color. |

### Follow one frame

`InitWindow` sets up the window and graphics context once. Inside the loop, `BeginDrawing` starts a frame, `ClearBackground` paints the background, `DrawTriangle` submits the triangle, and `EndDrawing` finishes and presents the frame. `CloseWindow` releases the window and its graphics context after the loop exits.

The top-left of the drawing area is `(0, 0)`. Positive `x` goes right and positive `y` goes down. A corner is a **vertex**, and the order of the vertices is called **winding**. This triangle goes top → bottom-left → bottom-right, which is counterclockwise on screen, as `DrawTriangle` expects. Raylib handles the drawing pipeline for you here. **Rasterization** is the step that determines which pixels the triangle covers. In the next milestone, you will supply your own 3D vertex data and see how a camera projects it onto the screen. [raylib basic shapes example](https://github.com/raysan5/raylib/blob/6.0/examples/shapes/shapes_basic_shapes.c) · [raylib API reference](https://www.raylib.com/cheatsheet/raylib_cheatsheet_v6.0.pdf)

### Make it yours

1. Change `BLUE` to `ORANGE`, rebuild, and run. This verifies the build-edit-run loop.
2. Change the top vertex's `y` from `100.0f` to `60.0f`. Predict whether it moves up or down before running.
3. Swap `bottomLeft` and `bottomRight` in the function call. Observe what happens, then restore the order. Winding will matter again when you build outward-facing cube faces.
4. Translate the entire triangle 40 pixels to the right without changing its size. Then rewrite the three positions to use a `const float offsetX` so you can move them together by changing one value.

You are ready for the 3D lesson when you can describe one trip through the loop and move the triangle by editing the vertex data.

## How manual memory management enters the project

The triangle positions are local values with automatic lifetime. Window setup and cleanup are your first explicit resource pair. In the chunk lesson, allocate a zero-initialized flat array with `new[]`, observe the addresses of adjacent elements, and release it once with `delete[]`. Treat `0` as air and use the index `x + 16 * (y + 16 * z)` for chunk-local coordinates from `0` through `15`. The last valid index is `4095`. Keep one owner for the array. Functions can borrow a pointer to inspect or change the blocks while the owner remains alive.

For the renderer, track CPU arrays and GPU resources separately. When raylib owns a mesh's CPU buffers, use its allocation conventions and let `UnloadMesh` release them. Keep C++ `new[]` paired with `delete[]` for arrays you own. Release GPU-backed meshes before `CloseWindow`. After practicing the explicit lifetime, use `std::unique_ptr<T[]>` for the chunk array and a small RAII owner for the mesh so their destructors perform the same cleanup. [raylib mesh cleanup implementation](https://github.com/raysan5/raylib/blob/6.0/src/rmodels.c#L1748)
