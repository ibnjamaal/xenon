# xenon-engine — the open inference engine behind xenon.
#
# Builds the llama.cpp libraries (llama + common) from a source checkout and
# links them into the engine. The backend (CPU / Vulkan / HIP / CUDA) is a
# configure-time choice:
#
#   cmake -B build -DXENON_LLAMA_CPP_DIR=$HOME/workspace/xenon/llm-src \
#                     -DXENON_BACKEND=vulkan
#   cmake --build build -j
#
# scripts/build-xenon-engine.sh wraps this (clone + configure + build).

cmake_minimum_required(VERSION 3.14)
project(xenon-engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT DEFINED XENON_LLAMA_CPP_DIR OR XENON_LLAMA_CPP_DIR STREQUAL "")
    message(FATAL_ERROR "Pass -DXENON_LLAMA_CPP_DIR=/path/to/llama.cpp (source checkout)")
endif()
if(NOT DEFINED XENON_BACKEND)
    set(XENON_BACKEND "vulkan" CACHE STRING "cpu | vulkan | hip | cuda")
endif()

# --- llama.cpp build options: we need the libraries, not its tools ----------
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS_3RD_PARTY OFF CACHE BOOL "" FORCE)

if(XENON_BACKEND STREQUAL "cpu")
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    set(GGML_HIP OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
elseif(XENON_BACKEND STREQUAL "vulkan")
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    set(GGML_HIP OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
elseif(XENON_BACKEND STREQUAL "hip")
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    set(GGML_HIP ON CACHE BOOL "" FORCE)
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
    # Strix Halo (gfx1151) needs its GPU target named explicitly on some ROCm versions
    if(DEFINED ENV{HSA_OVERRIDE_GFX_VERSION})
        set(GFX_VERSION_FROM_ENV "$ENV{HSA_OVERRIDE_GFX_VERSION}")
    endif()
elseif(XENON_BACKEND STREQUAL "cuda")
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    set(GGML_HIP OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
else()
    message(FATAL_ERROR "XENON_BACKEND must be one of: cpu, vulkan, hip, cuda")
endif()

add_subdirectory(${XENON_LLAMA_CPP_DIR} ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

add_executable(xenon-engine
    src/main.cpp
    src/engine.cpp
    src/chat_api.cpp
    src/http_api.cpp
)

target_include_directories(xenon-engine PRIVATE
    ${XENON_LLAMA_CPP_DIR}/include
    ${XENON_LLAMA_CPP_DIR}/common
    ${XENON_LLAMA_CPP_DIR}/vendor            # <nlohmann/json.hpp>
    ${XENON_LLAMA_CPP_DIR}/vendor/cpp-httplib # <httplib.h>
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(xenon-engine PRIVATE llama-common llama ggml)

if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    # keep the binary lean
    target_compile_options(xenon-engine PRIVATE -O3)
endif()

install(TARGETS xenon-engine RUNTIME DESTINATION bin)
