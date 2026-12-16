cmake_minimum_required(VERSION 3.22.1)
project(medivoice_mt C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# llama.cpp source tree (b13171), passed by app/build.gradle.kts (-DLLAMA_DIR=...).
if(NOT DEFINED LLAMA_DIR)
    message(FATAL_ERROR "LLAMA_DIR is not set")
endif()

# Library only: no tools, tests, server, network or common helpers.
set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)
# Cross-compiling for the tablet: no -march=native. Cortex-X4/A720 (Dimensity 9300+) and all
# recent Snapdragons have dot-product and int8 matmul. KleidiAI stays off (it downloads sources).
set(GGML_NATIVE          OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ARM_ARCH    "armv8.2-a+dotprod+fp16+i8mm" CACHE STRING "" FORCE)
set(GGML_OPENMP          ON  CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI    OFF CACHE BOOL "" FORCE)

# Keep the laptop responsive while compiling (tight RAM): 4 compile jobs, 1 link job.
set_property(GLOBAL PROPERTY JOB_POOLS compile_pool=4 link_pool=1)
set(CMAKE_JOB_POOL_COMPILE compile_pool)
set(CMAKE_JOB_POOL_LINK link_pool)

add_subdirectory(${LLAMA_DIR} build-llama)

add_library(mvmt SHARED mt_jni.cpp)
target_compile_options(mvmt PRIVATE -Wno-deprecated-declarations -O3)
target_include_directories(mvmt PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
target_link_libraries(mvmt llama log android)
# 16 KB page-size devices (Android 15+): align LOAD segments.
target_link_options(mvmt PRIVATE "-Wl,-z,max-page-size=16384")
