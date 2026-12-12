cmake_minimum_required(VERSION 3.18)
project(myproj LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES native)  # needs CMake 3.24+; else e.g. 80 or 86

add_executable(sph main.cu)
