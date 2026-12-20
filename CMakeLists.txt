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

set(footstep_sounds)
foreach(surface IN ITEMS grass dirt stone)
    foreach(variant RANGE 1 3)
        list(APPEND footstep_sounds "${CMAKE_CURRENT_SOURCE_DIR}/sounds/footstep_${surface}_${variant}.wav")
    endforeach()
endforeach()

add_custom_target(voxel_sounds
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:hello_triangle>/sounds"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/pistol_fire.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/pistol_fire_echo.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/pistol_casing.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/pistol_mag_out.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/pistol_mag_in.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/pistol_slide_pull.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/pistol_slide_close.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/pistol_dry_fire.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/zombie_idle.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/zombie_aggro.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/zombie_attack.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/zombie_hurt.wav"
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/body_fall.wav"
        ${footstep_sounds}
        "${CMAKE_CURRENT_SOURCE_DIR}/sounds/CREDITS.md"
        "$<TARGET_FILE_DIR:hello_triangle>/sounds"
    VERBATIM
)
add_dependencies(hello_triangle voxel_sounds)
