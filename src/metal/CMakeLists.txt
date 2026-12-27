cmake_minimum_required(VERSION 3.26)
project(gafime_metal_v1 LANGUAGES CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "gafime_metal_v1 requires Apple Metal and Objective-C++.")
endif()

find_program(XCRUN_EXECUTABLE xcrun REQUIRED)

option(GAFIME_METAL_LOCAL_RECIPE_APPLY "Enable local Metal resident recipe application" OFF)
option(GAFIME_METAL_LOCAL_RECIPE_PEARSON "Enable local Metal resident recipe Pearson" OFF)
if(GAFIME_METAL_LOCAL_RECIPE_PEARSON AND NOT GAFIME_METAL_LOCAL_RECIPE_APPLY)
    message(FATAL_ERROR "Local Metal recipe Pearson requires resident recipe application")
endif()
set(GAFIME_METAL_AIR "${CMAKE_CURRENT_BINARY_DIR}/gafime_metal_v1.air")
set(GAFIME_METAL_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/gafime_metal_v1.metallib")
set(GAFIME_METAL_RECIPE_SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../tests/gpu/experiments")
set(GAFIME_METAL_EXTRA_AIR)
if(GAFIME_METAL_LOCAL_RECIPE_APPLY)
    set(GAFIME_METAL_RECIPE_AIR "${CMAKE_CURRENT_BINARY_DIR}/gafime_metal_recipe.air")
    add_custom_command(
        OUTPUT "${GAFIME_METAL_RECIPE_AIR}"
        COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metal -fno-fast-math
            -c "${GAFIME_METAL_RECIPE_SOURCES}/metal_recipe_pointwise.metal"
            -o "${GAFIME_METAL_RECIPE_AIR}"
        DEPENDS "${GAFIME_METAL_RECIPE_SOURCES}/metal_recipe_pointwise.metal"
            "${GAFIME_METAL_RECIPE_SOURCES}/metal_recipe_descriptor.h"
        VERBATIM
    )
    list(APPEND GAFIME_METAL_EXTRA_AIR "${GAFIME_METAL_RECIPE_AIR}")
endif()

add_custom_command(
    OUTPUT "${GAFIME_METAL_LIBRARY}"
    COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metal
        -fno-fast-math
        -c "${CMAKE_CURRENT_LIST_DIR}/shader.metal"
        -o "${GAFIME_METAL_AIR}"
    COMMAND "${XCRUN_EXECUTABLE}" -sdk macosx metallib
        "${GAFIME_METAL_AIR}" ${GAFIME_METAL_EXTRA_AIR}
        -o "${GAFIME_METAL_LIBRARY}"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/shader.metal" ${GAFIME_METAL_EXTRA_AIR}
    VERBATIM
)

add_custom_target(gafime_metal_v1_metallib DEPENDS "${GAFIME_METAL_LIBRARY}")

add_library(gafime_metal_v1 SHARED
    launcher.mm
    shader.metal
)
set_target_properties(gafime_metal_v1 PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    OBJCXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

add_dependencies(gafime_metal_v1 gafime_metal_v1_metallib)

target_compile_features(gafime_metal_v1 PRIVATE cxx_std_23)
# -O3 is a performance/optimization flag that does not relax IEEE semantics, so it
# is permitted by the "Compiler Ownership" contract without changing numerical
# results. Applies to the launcher.mm host path; shader.metal is compiled by the
# Metal toolchain (HEADER_FILE_ONLY here). The offline shader compilation above
# explicitly disables fast math so fp32 histogram boundaries, non-finite
# handling, and visible scores retain the declared arithmetic contract.
target_compile_options(gafime_metal_v1 PRIVATE
    -O3
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)
target_compile_definitions(gafime_metal_v1 PRIVATE
    GAFIME_METAL_DEFAULT_LIBRARY_PATH="${GAFIME_METAL_LIBRARY}"
)
target_include_directories(gafime_metal_v1 PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_CURRENT_LIST_DIR}/../common
)
if(GAFIME_METAL_LOCAL_RECIPE_APPLY)
    target_include_directories(gafime_metal_v1 PRIVATE "${GAFIME_METAL_RECIPE_SOURCES}")
    target_compile_definitions(gafime_metal_v1 PRIVATE GAFIME_METAL_LOCAL_RECIPE_APPLY=1)
endif()
target_link_libraries(gafime_metal_v1 PRIVATE
    "-framework Foundation"
    "-framework Metal"
)
if(GAFIME_METAL_LOCAL_RECIPE_PEARSON)
    target_compile_definitions(gafime_metal_v1 PRIVATE GAFIME_METAL_LOCAL_RECIPE_PEARSON=1)
endif()
set_source_files_properties(shader.metal PROPERTIES HEADER_FILE_ONLY TRUE)

option(GAFIME_METAL_BUILD_TESTS "Build Metal ABI consumer tests" OFF)
if(GAFIME_METAL_BUILD_TESTS)
    include(CTest)
    if(GAFIME_METAL_LOCAL_RECIPE_APPLY)
        add_executable(gafime_metal_resident_recipe
            "${GAFIME_METAL_RECIPE_SOURCES}/metal_resident_recipe_test.cpp")
        target_include_directories(gafime_metal_resident_recipe PRIVATE
            "${CMAKE_CURRENT_LIST_DIR}/../common")
        target_compile_features(gafime_metal_resident_recipe PRIVATE cxx_std_23)
        target_link_libraries(gafime_metal_resident_recipe PRIVATE "${CMAKE_DL_LIBS}")
        if(GAFIME_METAL_LOCAL_RECIPE_PEARSON)
            add_test(NAME gafime_metal_resident_recipe
                COMMAND gafime_metal_resident_recipe $<TARGET_FILE:gafime_metal_v1> --expect-pearson)
        else()
            add_test(NAME gafime_metal_resident_recipe
                COMMAND gafime_metal_resident_recipe $<TARGET_FILE:gafime_metal_v1>)
        endif()
    endif()
    # Host result-finalization regression; includes the actual private writer
    # but never allocates a Metal matrix or invokes a device.
    add_executable(gafime_metal_result_metadata
        "${CMAKE_CURRENT_LIST_DIR}/../../tests/gpu/metal_result_metadata_test.mm")
    target_compile_features(gafime_metal_result_metadata PRIVATE cxx_std_23)
    target_compile_options(gafime_metal_result_metadata PRIVATE -fobjc-arc)
    target_link_libraries(gafime_metal_result_metadata PRIVATE
        "-framework Foundation" "-framework Metal")
    add_test(NAME gafime_metal_result_metadata COMMAND gafime_metal_result_metadata)
    # Unlike the host writer fixture, this test always requires device execution.
    add_executable(gafime_metal_descriptor_partition
        "${CMAKE_CURRENT_LIST_DIR}/../../tests/gpu/device_descriptor_partition.cpp")
    target_compile_definitions(gafime_metal_descriptor_partition PRIVATE
        GAFIME_PARTITION_BACKEND=GAFIME_BACKEND_METAL)
    target_compile_features(gafime_metal_descriptor_partition PRIVATE cxx_std_20)
    target_include_directories(gafime_metal_descriptor_partition PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../common")
    target_link_libraries(gafime_metal_descriptor_partition PRIVATE gafime_metal_v1)
    add_test(NAME gafime_metal_descriptor_partition COMMAND gafime_metal_descriptor_partition)
    set(GAFIME_ABI_CONSUMER_PAYLOAD_TARGET gafime_metal_v1)
    set(GAFIME_ABI_CONSUMER_BACKEND_KIND 4)
    set(GAFIME_ABI_CONSUMER_EXPECTED_ROUTE_COUNT 1)
    set(GAFIME_ABI_CONSUMER_TEST_SUFFIX metal)
    set(GAFIME_ABI_CONSUMER_ENABLE_DYNAMIC_ARITY ON)
    add_subdirectory(
        "${CMAKE_CURRENT_LIST_DIR}/../../tests/gpu/abi_consumers"
        "${CMAKE_CURRENT_BINARY_DIR}/abi_consumers"
    )
    unset(GAFIME_ABI_CONSUMER_PAYLOAD_TARGET)
    unset(GAFIME_ABI_CONSUMER_BACKEND_KIND)
    unset(GAFIME_ABI_CONSUMER_EXPECTED_ROUTE_COUNT)
    unset(GAFIME_ABI_CONSUMER_TEST_SUFFIX)
    unset(GAFIME_ABI_CONSUMER_ENABLE_DYNAMIC_ARITY)
endif()

option(
    GAFIME_METAL_BUILD_BENCHMARKS
    "Build test-only Metal native timing/decomposition evidence tools"
    OFF
)
if(GAFIME_METAL_BUILD_BENCHMARKS)
    # This executable is an evidence fixture, not part of the payload and not
    # an ordinary correctness-oriented CTest. Its direct metallib lane is
    # supplemental GPUStartTime/GPUEndTime evidence; the helper also loads the
    # exact wheel payload at runtime and exercises either the historical pre-freeze typed ABI
    # 1.1 baseline or the current generic numeric-route ABI 1.1 without adding
    # instrumentation to product code. One helper binary is therefore usable
    # for baseline/candidate A/B evidence; product and harness source bindings
    # are supplied independently at runtime and fail closed when dirty.
    add_executable(
        gafime_metal_precision_native_timing
        "${CMAKE_CURRENT_LIST_DIR}/../../tests/gpu/metal_precision_native_timing.mm"
    )
    add_dependencies(
        gafime_metal_precision_native_timing
        gafime_metal_v1_metallib
    )
    target_compile_features(
        gafime_metal_precision_native_timing
        PRIVATE cxx_std_20
    )
    target_compile_options(
        gafime_metal_precision_native_timing
        PRIVATE -O3 -fobjc-arc
    )
    target_compile_definitions(
        gafime_metal_precision_native_timing
        PRIVATE
            GAFIME_METAL_TIMING_DEFAULT_LIBRARY_PATH="${GAFIME_METAL_LIBRARY}"
            GAFIME_METAL_TIMING_SHADER_SOURCE="${CMAKE_CURRENT_LIST_DIR}/shader.metal"
    )
    target_link_libraries(
        gafime_metal_precision_native_timing
        PRIVATE
            "-framework Foundation"
            "-framework Metal"
    )
endif()
