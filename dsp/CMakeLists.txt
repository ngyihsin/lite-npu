# Optional Qualcomm Hexagon SDK DSP skeleton build.
# Enable from top-level via:
#   cmake -DLITENPU_BUILD_HEXAGON_SKEL=ON -DHEXAGON_SDK_ROOT=... -DHEXAGON_TOOLS_ROOT=...
cmake_minimum_required(VERSION 3.16)
project(litenpu_htp_skel LANGUAGES C)

if(NOT DEFINED HEXAGON_SDK_ROOT OR NOT EXISTS "${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake")
  message(FATAL_ERROR "HEXAGON_SDK_ROOT must point to a valid Qualcomm Hexagon SDK installation")
endif()

include("${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake")

add_library(litenpu_htp_skel SHARED
  htp_skel.c
)
target_include_directories(litenpu_htp_skel PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../include"
  "${HEXAGON_SDK_ROOT}/incs"
  "${HEXAGON_SDK_ROOT}/incs/stddef"
  "${CMAKE_CURRENT_BINARY_DIR}"
)
build_idl(htp_iface.idl litenpu_htp_skel)
