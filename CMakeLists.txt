cmake_minimum_required(VERSION 3.22)
project(dual_ternary_linear LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_compile_options(-Wall -Wextra -Wno-unused-parameter)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-O3 -DNDEBUG)
endif()

set(METAL_SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/kernels.metal")
set(METAL_AIR_OUT "${CMAKE_CURRENT_BINARY_DIR}/kernels.air")
set(METAL_LIB_OUT "${CMAKE_CURRENT_BINARY_DIR}/kernels.metallib")

# Probe whether offline Metal compiler toolchain actually executes (not just xcrun stub)
execute_process(
    COMMAND xcrun -sdk macosx metal --version
    RESULT_VARIABLE METAL_COMPILER_RC
    OUTPUT_QUIET
    ERROR_QUIET
)

if(METAL_COMPILER_RC EQUAL 0)
    message(STATUS "Offline Metal Toolchain detected: building kernels.air -> kernels.metallib")
    add_custom_command(
        OUTPUT "${METAL_AIR_OUT}"
        COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -c "${METAL_SHADER_SRC}" -o "${METAL_AIR_OUT}"
        DEPENDS "${METAL_SHADER_SRC}"
        COMMENT "Compiling Metal shaders to AIR: kernels.air"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${METAL_LIB_OUT}"
        COMMAND xcrun -sdk macosx metallib "${METAL_AIR_OUT}" -o "${METAL_LIB_OUT}"
        DEPENDS "${METAL_AIR_OUT}"
        COMMENT "Linking Metal library: kernels.metallib"
        VERBATIM
    )
    add_custom_target(ternary_shaders DEPENDS "${METAL_LIB_OUT}")
    set(TERNARY_HAS_OFFLINE_METALLIB 1)
else()
    message(WARNING "Offline Metal Toolchain unavailable; falling back to runtime MTLDevice compilation from kernels.metal")
    add_custom_target(ternary_shaders)
    set(TERNARY_HAS_OFFLINE_METALLIB 0)
endif()

message(STATUS "Metal 4.x MPP shaders (kernels_mpp.metal, qwen35_mpp.metal) compile at runtime and require macOS 26+ (Metal 4.1 on macOS 27+) and an Apple M5-family GPU; otherwise Metal 3.1 fallback is used")

add_library(ternary_metal STATIC
    src/packer.cpp
    src/dual_linear.mm
    src/transformer_block.mm
)

target_include_directories(ternary_metal PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

set_source_files_properties(src/dual_linear.mm src/transformer_block.mm PROPERTIES
    COMPILE_FLAGS "-fobjc-arc"
)

set(METAL_MPP_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/kernels_mpp.metal")
set(METAL_BLOCK_OPS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/block_ops.metal")

target_compile_definitions(ternary_metal PUBLIC
    TERNARY_METALLIB_PATH="${METAL_LIB_OUT}"
    TERNARY_METAL_SRC_PATH="${METAL_SHADER_SRC}"
    TERNARY_METAL_MPP_SRC_PATH="${METAL_MPP_SRC}"
    TERNARY_BLOCK_OPS_SRC_PATH="${METAL_BLOCK_OPS_SRC}"
    TERNARY_HAS_OFFLINE_METALLIB=${TERNARY_HAS_OFFLINE_METALLIB}
)

add_dependencies(ternary_metal ternary_shaders)

target_link_libraries(ternary_metal PUBLIC
    "-framework Metal"
    "-framework Foundation"
    "-framework MetalPerformanceShaders"
)

add_executable(ternary_bench
    src/bench_main.cpp
)

target_link_libraries(ternary_bench PRIVATE ternary_metal)

add_executable(ternary_block_bench
    src/block_bench_main.cpp
)

target_link_libraries(ternary_block_bench PRIVATE ternary_metal)

add_executable(bonsai2_llm
    src/bonsai2_main.mm
)

target_include_directories(bonsai2_llm PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

set_source_files_properties(src/bonsai2_main.mm PROPERTIES
    COMPILE_FLAGS "-fobjc-arc"
)

target_link_libraries(bonsai2_llm PRIVATE
    "-framework Metal"
    "-framework Foundation"
)

enable_testing()

add_executable(test_virtual_kv_parity
    tests/test_virtual_kv_parity.mm
)
target_include_directories(test_virtual_kv_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
set_source_files_properties(tests/test_virtual_kv_parity.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
target_link_libraries(test_virtual_kv_parity PRIVATE "-framework Metal" "-framework Foundation")
add_test(NAME test_virtual_kv_parity
    COMMAND test_virtual_kv_parity
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(test_user_injection_parity
    tests/test_user_injection_parity.mm
)
target_include_directories(test_user_injection_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
set_source_files_properties(tests/test_user_injection_parity.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
target_link_libraries(test_user_injection_parity PRIVATE "-framework Metal" "-framework Foundation")
add_test(NAME test_user_injection_parity
    COMMAND test_user_injection_parity
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(ternary_llm
    src/llm_main.mm
)
set_source_files_properties(src/llm_main.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
target_link_libraries(ternary_llm PRIVATE ternary_metal)

add_executable(metal41_probe
    src/metal41_probe.mm
)
set_source_files_properties(src/metal41_probe.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
target_link_libraries(metal41_probe PRIVATE "-framework Metal" "-framework Foundation")

# Worktree-local H6 Base-243 decode microbench probe (run via bench daemon probe suite only)
add_executable(probe_base243
    src/probe_base243.mm
)
set_source_files_properties(src/probe_base243.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
target_link_libraries(probe_base243 PRIVATE "-framework Metal" "-framework Foundation")

# Worktree-local H6 converter: BQ350001 (2-bit g128) -> BQ350002 (Base-243 g128), CPU only
add_executable(bq35_to_v2
    src/convert_bq35_v2.cpp
)
target_link_libraries(bq35_to_v2 PRIVATE pthread)
