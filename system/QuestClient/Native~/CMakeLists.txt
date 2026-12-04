cmake_minimum_required(VERSION 3.22)
project(vs4d_draco LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(DRACO_JS_GLUE OFF CACHE BOOL "" FORCE)
set(DRACO_UNITY_PLUGIN OFF CACHE BOOL "" FORCE)
set(DRACO_TESTS OFF CACHE BOOL "" FORCE)
set(DRACO_TRANSCODER_SUPPORTED OFF CACHE BOOL "" FORCE)
if(NOT DEFINED DRACO_SOURCE_DIR)
  message(FATAL_ERROR "Pass -DDRACO_SOURCE_DIR=/path/to/draco")
endif()
add_subdirectory("${DRACO_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/draco" EXCLUDE_FROM_ALL)

# Android 15 introduced devices whose kernel pages are 16 KB rather than 4 KB.
# A shared library whose LOAD segments are aligned to 4 KB cannot be mapped
# there, and the loader rejects the whole APK. NDK r28 links for 16 KB by
# default, but Unity ships an older NDK, so set it explicitly: the flag is
# harmless on an NDK that already defaults to it, and it costs at most a few
# KB of padding per library.
set(VS4D_PAGE_ALIGN
  -Wl,-z,max-page-size=16384
  -Wl,-z,common-page-size=16384)

# Texture chunk decoder. Only needs the NDK media APIs, so it is independent of
# the Draco source tree above and links nothing else.
add_library(vs4d_video SHARED video_unity.cpp)
target_link_libraries(vs4d_video PRIVATE mediandk log)
target_compile_options(vs4d_video PRIVATE -fvisibility=hidden)
target_link_options(vs4d_video PRIVATE ${VS4D_PAGE_ALIGN})

add_library(vs4d_draco SHARED draco_unity.cpp)
target_include_directories(vs4d_draco BEFORE PRIVATE
  "${CMAKE_BINARY_DIR}"
  "${DRACO_SOURCE_DIR}/src")
target_link_libraries(vs4d_draco PRIVATE draco_static)
target_compile_options(vs4d_draco PRIVATE -fvisibility=hidden)
target_link_options(vs4d_draco PRIVATE ${VS4D_PAGE_ALIGN})
