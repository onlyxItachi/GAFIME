cmake_minimum_required(VERSION 3.26)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(gafime_abi_consumers LANGUAGES C CXX)
    include(CTest)
    set(GAFIME_ABI_CONSUMER_PAYLOAD_PATH "" CACHE FILEPATH
        "Payload shared library used by standalone ABI consumer tests")
    set(GAFIME_ABI_CONSUMER_BACKEND_KIND "2" CACHE STRING
        "GafimeBackendKind value for the payload under test")
    set(GAFIME_ABI_CONSUMER_EXPECTED_ROUTE_COUNT "3" CACHE STRING
        "Expected supported numeric-route count")
    if(NOT DEFINED GAFIME_ABI_CONSUMER_TEST_SUFFIX)
        set(GAFIME_ABI_CONSUMER_TEST_SUFFIX "standalone")
    endif()
else()
    enable_language(C)
    enable_language(CXX)
endif()

if(NOT DEFINED GAFIME_ABI_CONSUMER_TEST_SUFFIX)
    set(GAFIME_ABI_CONSUMER_TEST_SUFFIX "payload")
endif()

if(DEFINED GAFIME_ABI_CONSUMER_PAYLOAD_TARGET AND
   TARGET ${GAFIME_ABI_CONSUMER_PAYLOAD_TARGET})
    set(_gafime_abi_payload "$<TARGET_FILE:${GAFIME_ABI_CONSUMER_PAYLOAD_TARGET}>")
    set(_gafime_abi_payload_target "${GAFIME_ABI_CONSUMER_PAYLOAD_TARGET}")
elseif(GAFIME_ABI_CONSUMER_PAYLOAD_PATH)
    set(_gafime_abi_payload "${GAFIME_ABI_CONSUMER_PAYLOAD_PATH}")
    set(_gafime_abi_payload_target "")
else()
    message(FATAL_ERROR
        "Set GAFIME_ABI_CONSUMER_PAYLOAD_TARGET or GAFIME_ABI_CONSUMER_PAYLOAD_PATH")
endif()

set(_gafime_abi_suffix "${GAFIME_ABI_CONSUMER_TEST_SUFFIX}")

find_package(Threads REQUIRED)

function(gafime_configure_c_consumer target)
    set_target_properties(${target} PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_LIST_DIR}")
    target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
    elseif(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX)
    endif()
    if(_gafime_abi_payload_target)
        add_dependencies(${target} ${_gafime_abi_payload_target})
    endif()
endfunction()

function(gafime_configure_cxx_contract_test target)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_LIST_DIR}")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
    elseif(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX)
    endif()
endfunction()

# Host-only synchronization/fault-injection test; never opens a GPU payload.
set(_gafime_execution_gate_target
    "gafime_payload_execution_gate_${_gafime_abi_suffix}")
add_executable(${_gafime_execution_gate_target} payload_execution_gate_test.cpp)
gafime_configure_cxx_contract_test(${_gafime_execution_gate_target})
target_link_libraries(${_gafime_execution_gate_target} PRIVATE Threads::Threads)
add_test(NAME ${_gafime_execution_gate_target} COMMAND ${_gafime_execution_gate_target})
set_tests_properties(${_gafime_execution_gate_target} PROPERTIES TIMEOUT 15)

# Host-only policy shared by the CUDA, HIP and Metal launchers.
set(_gafime_magnitude_target "gafime_abi_finite_magnitude_${_gafime_abi_suffix}")
add_executable(${_gafime_magnitude_target} finite_magnitude_test.cpp)
gafime_configure_cxx_contract_test(${_gafime_magnitude_target})
add_test(NAME ${_gafime_magnitude_target} COMMAND ${_gafime_magnitude_target})

# CPU-side traversal shared by CUDA and HIP before upload.
set(_gafime_host_pack_target "gafime_abi_host_pack_${_gafime_abi_suffix}")
add_executable(${_gafime_host_pack_target} host_pack_test.cpp)
gafime_configure_cxx_contract_test(${_gafime_host_pack_target})
add_test(NAME ${_gafime_host_pack_target} COMMAND ${_gafime_host_pack_target})

# Verify the host keys without requiring a device or a live capture.
set(_gafime_graph_key_target "gafime_abi_graph_keys_${_gafime_abi_suffix}")
add_executable(${_gafime_graph_key_target} precision_graph_test.cpp)
gafime_configure_cxx_contract_test(${_gafime_graph_key_target})
add_test(NAME ${_gafime_graph_key_target} COMMAND ${_gafime_graph_key_target})

# Deliberately not a CTest workload: collision qualification needs an explicitly
# selected fixed candidate, hashes, bounded subprocesses and operator preflight.
option(GAFIME_ABI_CONSUMER_BUILD_CONCURRENCY_SHIMS
    "Build foreign-call shims for the opt-in execution coordination regression" OFF)
if(GAFIME_ABI_CONSUMER_BUILD_CONCURRENCY_SHIMS)
    foreach(_abi_version IN ITEMS 1_0 1_1)
        set(_shim "gafime_abi_${_abi_version}_concurrency_${_gafime_abi_suffix}")
        add_library(${_shim} SHARED "abi_${_abi_version}_c_consumer.c")
        gafime_configure_c_consumer(${_shim})
        target_compile_definitions(${_shim} PRIVATE
            "main=gafime_abi_${_abi_version}_consumer_main")
        set_target_properties(${_shim} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    endforeach()
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME "gafime_execution_gate_source_${_gafime_abi_suffix}"
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_LIST_DIR}/../test_execution_gate_source.py")
endif()

set(_gafime_validation_contract_target
    "gafime_abi_validation_contract_${_gafime_abi_suffix}")
add_executable(
    ${_gafime_validation_contract_target}
    abi_validation_contract_test.cpp
)
gafime_configure_cxx_contract_test(${_gafime_validation_contract_target})
add_test(
    NAME ${_gafime_validation_contract_target}
    COMMAND ${_gafime_validation_contract_target}
)

set(_gafime_abi10_target "gafime_abi_1_0_c_consumer_${_gafime_abi_suffix}")
add_executable(${_gafime_abi10_target} abi_1_0_c_consumer.c)
gafime_configure_c_consumer(${_gafime_abi10_target})
add_test(
    NAME ${_gafime_abi10_target}
    COMMAND ${_gafime_abi10_target}
        "${_gafime_abi_payload}"
        "${GAFIME_ABI_CONSUMER_BACKEND_KIND}"
)
set_tests_properties(${_gafime_abi10_target} PROPERTIES SKIP_RETURN_CODE 77)

if(GAFIME_ABI_CONSUMER_ENABLE_DYNAMIC_ARITY)
    set(_gafime_abi10_dynamic_target
        "gafime_abi_1_0_dynamic_arity6_${_gafime_abi_suffix}")
    add_executable(
        ${_gafime_abi10_dynamic_target}
        abi_1_0_dynamic_arity6_consumer.c
    )
    gafime_configure_c_consumer(${_gafime_abi10_dynamic_target})
    add_test(
        NAME ${_gafime_abi10_dynamic_target}
        COMMAND ${_gafime_abi10_dynamic_target}
            "${_gafime_abi_payload}"
            "${GAFIME_ABI_CONSUMER_BACKEND_KIND}"
    )
    set_tests_properties(${_gafime_abi10_dynamic_target} PROPERTIES SKIP_RETURN_CODE 77)
endif()

set(_gafime_abi11_target "gafime_abi_1_1_c_consumer_${_gafime_abi_suffix}")
add_executable(${_gafime_abi11_target} abi_1_1_c_consumer.c)
gafime_configure_c_consumer(${_gafime_abi11_target})
add_test(
    NAME ${_gafime_abi11_target}
    COMMAND ${_gafime_abi11_target}
        "${_gafime_abi_payload}"
        "${GAFIME_ABI_CONSUMER_BACKEND_KIND}"
        "${GAFIME_ABI_CONSUMER_EXPECTED_ROUTE_COUNT}"
)
set_tests_properties(${_gafime_abi11_target} PROPERTIES SKIP_RETURN_CODE 77)

option(GAFIME_ABI_CONSUMER_ENABLE_TYPED_BASELINE
    "Build and run the historical pre-freeze typed ABI 1.1 baseline consumer" OFF)
if(GAFIME_ABI_CONSUMER_ENABLE_TYPED_BASELINE)
    set(_gafime_abi11_typed_target
        "gafime_abi_1_1_typed_c_consumer_${_gafime_abi_suffix}")
    add_executable(
        ${_gafime_abi11_typed_target}
        abi_1_1_typed_c_consumer.c
    )
    gafime_configure_c_consumer(${_gafime_abi11_typed_target})
    add_test(
        NAME ${_gafime_abi11_typed_target}
        COMMAND ${_gafime_abi11_typed_target}
            "${_gafime_abi_payload}"
            "${GAFIME_ABI_CONSUMER_BACKEND_KIND}"
            "${GAFIME_ABI_CONSUMER_EXPECTED_ROUTE_COUNT}"
    )
    set_tests_properties(
        ${_gafime_abi11_typed_target}
        PROPERTIES SKIP_RETURN_CODE 77
    )
endif()

set(_gafime_cross_generation_target
    "gafime_abi_cross_generation_consumer_${_gafime_abi_suffix}")
add_executable(
    ${_gafime_cross_generation_target}
    abi_cross_generation_consumer.c
)
gafime_configure_c_consumer(${_gafime_cross_generation_target})
add_test(
    NAME ${_gafime_cross_generation_target}
    COMMAND ${_gafime_cross_generation_target}
        "${_gafime_abi_payload}"
        "${GAFIME_ABI_CONSUMER_BACKEND_KIND}"
)
set_tests_properties(${_gafime_cross_generation_target} PROPERTIES SKIP_RETURN_CODE 77)

set(_gafime_fixture_target "gafime_abi_1_2_route_fixture_${_gafime_abi_suffix}")
add_library(${_gafime_fixture_target} SHARED abi_1_2_route_fixture.c)
set_target_properties(${_gafime_fixture_target} PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)
target_compile_definitions(${_gafime_fixture_target} PRIVATE GAFIME_GPU_BUILDING_DLL)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${_gafime_fixture_target} PRIVATE -Wall -Wextra -Werror)
elseif(MSVC)
    target_compile_options(${_gafime_fixture_target} PRIVATE /W4 /WX)
endif()

set(_gafime_route_test_target "gafime_abi_route_compatibility_${_gafime_abi_suffix}")
add_executable(${_gafime_route_test_target} abi_route_compatibility_test.c)
gafime_configure_c_consumer(${_gafime_route_test_target})
add_dependencies(${_gafime_route_test_target} ${_gafime_fixture_target})
add_test(
    NAME ${_gafime_route_test_target}
    COMMAND ${_gafime_route_test_target} "$<TARGET_FILE:${_gafime_fixture_target}>"
)

find_program(GAFIME_RUSTC_EXECUTABLE NAMES rustc)
if(GAFIME_RUSTC_EXECUTABLE)
    set(_gafime_rust_output
        "${CMAKE_CURRENT_BINARY_DIR}/gafime_abi_1_1_rust_consumer_${_gafime_abi_suffix}${CMAKE_EXECUTABLE_SUFFIX}")
    set(_gafime_rust_target "gafime_abi_1_1_rust_consumer_${_gafime_abi_suffix}_build")
    add_custom_command(
        OUTPUT "${_gafime_rust_output}"
        COMMAND "${GAFIME_RUSTC_EXECUTABLE}"
            --edition=2021
            -Dwarnings
            "${CMAKE_CURRENT_LIST_DIR}/abi_1_1_rust_consumer.rs"
            -o "${_gafime_rust_output}"
        DEPENDS "${CMAKE_CURRENT_LIST_DIR}/abi_1_1_rust_consumer.rs"
        VERBATIM
    )
    add_custom_target(${_gafime_rust_target} ALL DEPENDS "${_gafime_rust_output}")
    if(_gafime_abi_payload_target)
        add_dependencies(${_gafime_rust_target} ${_gafime_abi_payload_target})
    endif()
    add_test(
        NAME "gafime_abi_1_1_rust_consumer_${_gafime_abi_suffix}"
        COMMAND "${_gafime_rust_output}"
            "${_gafime_abi_payload}"
            "${GAFIME_ABI_CONSUMER_BACKEND_KIND}"
            "${GAFIME_ABI_CONSUMER_EXPECTED_ROUTE_COUNT}"
    )
    set_tests_properties(
        "gafime_abi_1_1_rust_consumer_${_gafime_abi_suffix}"
        PROPERTIES SKIP_RETURN_CODE 77
    )
else()
    message(STATUS "rustc not found; standalone Rust ABI consumer will not be built")
endif()

unset(_gafime_abi_payload)
unset(_gafime_abi_payload_target)
unset(_gafime_abi_suffix)
