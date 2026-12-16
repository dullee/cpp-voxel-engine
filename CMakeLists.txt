cmake_minimum_required(VERSION 3.24)
project(VoxelLessons LANGUAGES C CXX)

include(FetchContent)
set(BUILD_EXAMPLES OFF CACHE BOOL "Build raylib examples")
FetchContent_Declare(raylib
    URL https://github.com/raysan5/raylib/archive/refs/tags/6.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(raylib)
find_package(Threads REQUIRED)

add_executable(hello_triangle main.cpp debug_hud.cpp pause_menu.cpp raster_render_backend.cpp hdr_pipeline.cpp terrain.cpp terrain_gpu_upload.cpp visibility.cpp)
target_sources(hello_triangle PRIVATE block_textures.cpp voxel_items.cpp world_save.cpp)
set_target_properties(hello_triangle PROPERTIES OUTPUT_NAME voxel_engine)
target_compile_features(hello_triangle PRIVATE cxx_std_17)
target_link_libraries(hello_triangle PRIVATE raylib Threads::Threads)
