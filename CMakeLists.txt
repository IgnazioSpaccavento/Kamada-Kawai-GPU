cmake_minimum_required(VERSION 3.16)

project(layout_proxy LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Self-contained: Kamada-Kawai reimplemented from OGDF, no external libraries.
# The APSP step (apsp_gpu.cpp) is the GPU acceleration seam.
add_executable(layout_proxy
  src/main.cpp
  src/gfa.cpp
  src/graph.cpp
  src/kk.cpp
  src/kk_gpu.cu
  src/apsp_cpu.cpp
  src/apsp_gpu.cpp
)
target_include_directories(layout_proxy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
