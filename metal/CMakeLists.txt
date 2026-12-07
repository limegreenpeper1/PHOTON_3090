cmake_minimum_required(VERSION 3.20)
project(ShinoEngineMetalWorker LANGUAGES C CXX OBJC OBJCXX)

set(SHINO_LLAMA_SOURCE "" CACHE PATH "Path to a compatible llama.cpp checkout")
set(SHINO_WORKER_DIR "${CMAKE_BINARY_DIR}" CACHE PATH "Directory for the worker executable")
set(SHINO_WORKER_NAME "photon-core" CACHE STRING "Worker executable name")

if(NOT EXISTS "${SHINO_LLAMA_SOURCE}/include/llama.h")
    message(FATAL_ERROR "Set SHINO_LLAMA_SOURCE to a compatible llama.cpp checkout")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "Link the llama.cpp libraries into the worker")
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "")
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "")
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "")
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "")
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "")
set(LLAMA_BUILD_APP OFF CACHE BOOL "")
set(GGML_CUDA OFF CACHE BOOL "")
set(GGML_METAL ON CACHE BOOL "Enable Apple Metal backend")
set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "Embed Metal shader library into binary")
set(GGML_BLAS ON CACHE BOOL "Enable Apple Accelerate BLAS")
set(GGML_BLAS_VENDOR "Apple" CACHE STRING "")
set(GGML_NATIVE OFF CACHE BOOL "")
set(GGML_OPENMP OFF CACHE BOOL "")

add_subdirectory("${SHINO_LLAMA_SOURCE}" llama EXCLUDE_FROM_ALL)

add_executable(photon-core src/convert_unlock.cpp)
set_target_properties(photon-core PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    OUTPUT_NAME "${SHINO_WORKER_NAME}"
    RUNTIME_OUTPUT_DIRECTORY "$<1:${SHINO_WORKER_DIR}>"
)
target_compile_options(photon-core PRIVATE -O3)
target_include_directories(photon-core PRIVATE "${SHINO_LLAMA_SOURCE}/vendor")
target_link_libraries(photon-core PRIVATE llama ggml ggml-base)

if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    target_compile_definitions(photon-core PRIVATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(photon-core PRIVATE "${ACCELERATE_FRAMEWORK}")
endif()
