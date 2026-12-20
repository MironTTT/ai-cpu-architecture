cmake_minimum_required(VERSION 3.16)
project(graph_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_executable(graph_evolve
    main.cpp
    bench.cpp
    graph.cpp
    evolve.cpp
    tasks.cpp
    words.cpp
    load.cpp
    query.cpp
    generate.cpp
    chat.cpp
    json.cpp
    print.cpp
    kernels.cpp
    kernels_avx2.cpp
    ../bare/hv.cpp
    ../bare/memory.cpp
    ../bare/fuzzy.cpp
    ../bare/model.cpp
    ../bare/data.cpp
    ../bare/hv_avx2.cpp
    ../bare/hv_avx512.cpp)

# Executors and table generators are header-inlined on purpose: the hot loops
# need cross-translation-unit inlining under /O2 without link-time codegen.

option(BARE_AVX512 "Compile the BARE AVX-512 VPOPCNT kernel" ON)

if(MSVC)
    target_compile_options(graph_evolve PRIVATE /W4 /utf-8 /O2)
    set_source_files_properties(kernels_avx2.cpp ../bare/hv_avx2.cpp PROPERTIES
        COMPILE_OPTIONS "/arch:AVX2;/fp:fast")
    if(BARE_AVX512)
        set_source_files_properties(../bare/hv_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "/arch:AVX512;/fp:fast")
    else()
        target_compile_definitions(graph_evolve PRIVATE BARE_NO_AVX512)
    endif()
else()
    target_compile_options(graph_evolve PRIVATE -Wall -Wextra -O3)
    set_source_files_properties(kernels_avx2.cpp ../bare/hv_avx2.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx2;-mfma;-ffast-math")
    if(BARE_AVX512)
        set_source_files_properties(../bare/hv_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512vl;-mavx512vpopcntdq")
    else()
        target_compile_definitions(graph_evolve PRIVATE BARE_NO_AVX512)
    endif()
endif()

# The binary sits next to the sources, not in build/, so run.ps1 and the Python
# tools find it at the historical path.
set_target_properties(graph_evolve PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}")
