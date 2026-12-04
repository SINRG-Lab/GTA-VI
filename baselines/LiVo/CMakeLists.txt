# CMakeList.txt : Top-level CMake project file, do global configuration
# and include sub-projects here.
#
cmake_minimum_required (VERSION 3.8)

project ("LiVo")

# The maintained ORBIT adaptation is Python/FFmpeg based and has no capture
# build.  The upstream Kinect/WebRTC implementation remains available only for
# source comparison and explicit reproduction of the original live system.
option(LIVO_BUILD_LEGACY_LIVE "Build the upstream Kinect/WebRTC LiVo programs" OFF)
if(LIVO_BUILD_LEGACY_LIVE)
  add_subdirectory("Multiview")
else()
  message(STATUS "LiVo ORBIT on-demand uses orbitlivo; legacy live capture is disabled")
endif()
