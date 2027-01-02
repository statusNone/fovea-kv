# SPDX-License-Identifier: MIT
# fovea-kv — Standalone Model-Agnostic C++20 + C11-ABI KV-Cache Feed Driver
cmake_minimum_required(VERSION 3.20)
project(fovea_kv VERSION 2.4.0 LANGUAGES C CXX)

include(GNUInstallDirs)
set(CMAKE_SKIP_RPATH ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(FOVEA_LLAMA_DIR "" CACHE PATH "Optional llama.cpp install prefix or build directory")
option(FOVEA_KV_BUILD_FAULT_TEST "Build optional injected-OOM multi-victim rollback test binary" OFF)
set(FOVEA_KV_ENABLE_CUDA "AUTO" CACHE STRING "Build optional in-place CUDA Fovea Compass kernels (AUTO, ON, OFF)")
set_property(CACHE FOVEA_KV_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)
set(FOVEA_KV_CUDA_ARCH "89" CACHE STRING "CUDA SM architecture for optional Fovea Compass kernels")

set(_FOVEA_HAVE_CUDA OFF)
if(NOT FOVEA_KV_ENABLE_CUDA STREQUAL "OFF")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(_FOVEA_HAVE_CUDA ON)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        message(STATUS "CUDA enabled for Fovea Compass (arch=sm_${FOVEA_KV_CUDA_ARCH}, compiler=${CMAKE_CUDA_COMPILER})")
    elseif(FOVEA_KV_ENABLE_CUDA STREQUAL "ON")
        message(FATAL_ERROR "FOVEA_KV_ENABLE_CUDA=ON but no CUDA compiler (nvcc) was found")
    else()
        message(STATUS "CUDA compiler not found; building CPU-only Fovea Compass")
    endif()
else()
    message(STATUS "FOVEA_KV_ENABLE_CUDA=OFF; building CPU-only Fovea Compass")
endif()

set(_FOVEA_LLAMA_ROOT "${FOVEA_LLAMA_DIR}")
if(NOT _FOVEA_LLAMA_ROOT AND DEFINED ENV{FOVEA_LLAMA_DIR} AND NOT "$ENV{FOVEA_LLAMA_DIR}" STREQUAL "")
    set(_FOVEA_LLAMA_ROOT "$ENV{FOVEA_LLAMA_DIR}")
elseif(NOT _FOVEA_LLAMA_ROOT AND DEFINED ENV{LLAMA_CPP_DIR} AND NOT "$ENV{LLAMA_CPP_DIR}" STREQUAL "")
    set(_FOVEA_LLAMA_ROOT "$ENV{LLAMA_CPP_DIR}")
elseif(NOT _FOVEA_LLAMA_ROOT AND EXISTS "${CMAKE_SOURCE_DIR}/../llama.cpp")
    set(_FOVEA_LLAMA_ROOT "${CMAKE_SOURCE_DIR}/../llama.cpp")
endif()

set(_FOVEA_LLAMA_LIB_HINTS "")
set(_FOVEA_LLAMA_INC_HINTS "")
if(_FOVEA_LLAMA_ROOT)
    list(APPEND _FOVEA_LLAMA_LIB_HINTS
        "${_FOVEA_LLAMA_ROOT}/lib"
        "${_FOVEA_LLAMA_ROOT}/lib64"
        "${_FOVEA_LLAMA_ROOT}/build/bin"
        "${_FOVEA_LLAMA_ROOT}/build/src"
        "${_FOVEA_LLAMA_ROOT}/build/ggml/src"
        "${_FOVEA_LLAMA_ROOT}/bin"
    )
    list(APPEND _FOVEA_LLAMA_INC_HINTS
        "${_FOVEA_LLAMA_ROOT}/include"
        "${_FOVEA_LLAMA_ROOT}/ggml/include"
    )
endif()

# Locate llama.cpp shared libraries and OpenSSL libcrypto (read-only)
find_library(LLAMA_LIB NAMES llama HINTS ${_FOVEA_LLAMA_LIB_HINTS} REQUIRED)
find_library(GGML_LIB NAMES ggml HINTS ${_FOVEA_LLAMA_LIB_HINTS} REQUIRED)
find_library(GGML_BASE_LIB NAMES ggml-base HINTS ${_FOVEA_LLAMA_LIB_HINTS} REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(JANSSON REQUIRED IMPORTED_TARGET jansson>=2.10)
find_library(CRYPTO_LIB NAMES crypto REQUIRED)
find_path(LLAMA_INCLUDE_DIR NAMES llama.h HINTS ${_FOVEA_LLAMA_INC_HINTS} REQUIRED)
find_path(GGML_INCLUDE_DIR NAMES ggml.h HINTS ${_FOVEA_LLAMA_INC_HINTS} REQUIRED)

# Deterministic reproducible build flags (byte-identical rebuilds from ANY build dir)
set(FOVEA_COMMON_FLAGS
    -O3
    -Wall
    -Wextra
    -Werror
    -fno-ident
    -fmacro-prefix-map=${CMAKE_SOURCE_DIR}=fovea-kv
    -fdebug-prefix-map=${CMAKE_SOURCE_DIR}=fovea-kv
    -ffile-prefix-map=${CMAKE_SOURCE_DIR}=fovea-kv
)

set(FOVEA_LINK_FLAGS
    -Wl,--build-id=none
)

# 1. Shared library exporting strictly the clean extern "C" ABI (include/fovea_kv.h)
#    No build-tree RPATH embedded in libfovea_kv.so; zero fault-injection code compiled in.
set(_FOVEA_KV_SOURCES
    src/fovea_kv_core.cpp
    src/calibration.cpp
    src/fovea_compass_cpu.cpp
    src/fovea_cal_toml.c
)
if(_FOVEA_HAVE_CUDA)
    list(APPEND _FOVEA_KV_SOURCES src/fovea_compass.cu)
endif()
add_library(fovea_kv SHARED ${_FOVEA_KV_SOURCES})
target_include_directories(fovea_kv
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR}
)
target_compile_definitions(fovea_kv PRIVATE FOVEA_KV_BUILD_SHARED)
if(_FOVEA_HAVE_CUDA)
    target_compile_definitions(fovea_kv PRIVATE FOVEA_KV_WITH_CUDA=1)
    set_target_properties(fovea_kv PROPERTIES CUDA_ARCHITECTURES "${FOVEA_KV_CUDA_ARCH}")
    target_compile_options(fovea_kv PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xptxas=-v;-Xcompiler=-fPIC,-Wall,-Wextra>
    )
endif()
target_compile_options(fovea_kv PRIVATE
    $<$<COMPILE_LANGUAGE:C,CXX>:${FOVEA_COMMON_FLAGS};-fvisibility=hidden;-frandom-seed=fovea_kv_core_v1>
    $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>
)
target_link_options(fovea_kv PRIVATE ${FOVEA_LINK_FLAGS})
if(UNIX AND NOT APPLE)
    target_link_options(fovea_kv PRIVATE "-Wl,--version-script=${CMAKE_SOURCE_DIR}/cmake/exports.map")
    set_property(TARGET fovea_kv APPEND PROPERTY LINK_DEPENDS "${CMAKE_SOURCE_DIR}/cmake/exports.map")
endif()
target_link_libraries(fovea_kv PRIVATE
    ${LLAMA_LIB}
    ${GGML_LIB}
    ${GGML_BASE_LIB}
    ${CRYPTO_LIB}
    PkgConfig::JANSSON
    pthread
    m
)
if(_FOVEA_HAVE_CUDA)
    target_link_libraries(fovea_kv PRIVATE CUDA::cudart)
endif()
set_target_properties(fovea_kv PROPERTIES
    OUTPUT_NAME "fovea_kv"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    SKIP_BUILD_RPATH ON
)

# 2. Thin line-delimited JSON-RPC stdio daemon built strictly on include/fovea_kv.h
add_executable(fovea-kv-daemon src/fovea_kv_daemon.cpp)
target_include_directories(fovea-kv-daemon PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_compile_options(fovea-kv-daemon PRIVATE
    ${FOVEA_COMMON_FLAGS}
    -frandom-seed=fovea_kv_daemon_v1
)
target_link_options(fovea-kv-daemon PRIVATE ${FOVEA_LINK_FLAGS})
target_link_libraries(fovea-kv-daemon PRIVATE fovea_kv)
set_target_properties(fovea-kv-daemon PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

add_executable(fovea-calibrate src/fovea_calibrate.cpp)
target_compile_options(fovea-calibrate PRIVATE ${FOVEA_COMMON_FLAGS} -frandom-seed=fovea_calibrate_v1)
target_link_options(fovea-calibrate PRIVATE ${FOVEA_LINK_FLAGS})
set_target_properties(fovea-calibrate PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_link_libraries(fovea-calibrate PRIVATE fovea_kv PkgConfig::JANSSON)

# 3. Standalone 12-part C++20 hardware/invariance/multi-model/fault-injection self-test binary
add_executable(fovea_kv_selftest src/fovea_kv_selftest.cpp)
target_include_directories(fovea_kv_selftest PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${LLAMA_INCLUDE_DIR}
    ${GGML_INCLUDE_DIR}
)
target_compile_options(fovea_kv_selftest PRIVATE
    ${FOVEA_COMMON_FLAGS}
    -frandom-seed=fovea_kv_selftest_v1
)
target_link_options(fovea_kv_selftest PRIVATE ${FOVEA_LINK_FLAGS})
target_link_libraries(fovea_kv_selftest PRIVATE fovea_kv ${LLAMA_LIB} m)
set_target_properties(fovea_kv_selftest PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# 4. Optional isolated fault-injection multi-victim rollback test (OFF by default; never touches libfovea_kv.so!)
if(FOVEA_KV_BUILD_FAULT_TEST)
    set(_FOVEA_FAULT_SOURCES src/fovea_kv_core.cpp src/fovea_compass_cpu.cpp src/fovea_cal_toml.c)
    if(_FOVEA_HAVE_CUDA)
        list(APPEND _FOVEA_FAULT_SOURCES src/fovea_compass.cu)
    endif()
    add_library(fovea_fault_core STATIC ${_FOVEA_FAULT_SOURCES})
    target_include_directories(fovea_fault_core PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${LLAMA_INCLUDE_DIR}
        ${GGML_INCLUDE_DIR}
    )
    target_compile_definitions(fovea_fault_core PRIVATE
        FOVEA_KV_ENABLE_FAULT_INJECTION=1
    )
    if(_FOVEA_HAVE_CUDA)
        target_compile_definitions(fovea_fault_core PRIVATE FOVEA_KV_WITH_CUDA=1)
        set_target_properties(fovea_fault_core PROPERTIES CUDA_ARCHITECTURES "${FOVEA_KV_CUDA_ARCH}")
        target_compile_options(fovea_fault_core PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xptxas=-v;-Xcompiler=-fPIC,-Wall,-Wextra>
        )
    endif()
    target_compile_options(fovea_fault_core PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:${FOVEA_COMMON_FLAGS};-frandom-seed=fovea_fault_core_v1>
    )
    target_link_libraries(fovea_fault_core PRIVATE
        ${LLAMA_LIB}
        ${GGML_LIB}
        ${GGML_BASE_LIB}
        ${CRYPTO_LIB}
        pthread
        m
    )
    if(_FOVEA_HAVE_CUDA)
        target_link_libraries(fovea_fault_core PRIVATE CUDA::cudart)
    endif()
    foreach(test IN ITEMS fovea_kv_rollback_test hybrid_test)
        add_executable(${test} tests/${test}.cpp)
        target_include_directories(${test} PRIVATE ${CMAKE_SOURCE_DIR}/include ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
        target_compile_options(${test} PRIVATE ${FOVEA_COMMON_FLAGS})
        target_compile_definitions(${test} PRIVATE FOVEA_KV_ENABLE_FAULT_INJECTION=1)
        target_link_options(${test} PRIVATE ${FOVEA_LINK_FLAGS})
        target_link_libraries(${test} PRIVATE fovea_fault_core)
    endforeach()
endif()

# Install rules & pkg-config metadata
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/fovea-kv.pc.in"
    "${CMAKE_BINARY_DIR}/fovea-kv.pc"
    @ONLY
)

install(TARGETS fovea_kv
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(TARGETS fovea-kv-daemon fovea-calibrate
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(FILES
    "${CMAKE_SOURCE_DIR}/include/fovea_kv.h"
    "${CMAKE_SOURCE_DIR}/include/fovea_kv_compass.h"
    "${CMAKE_SOURCE_DIR}/include/fovea_kv_backend.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(FILES "${CMAKE_BINARY_DIR}/fovea-kv.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

include(CTest)
if(BUILD_TESTING)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(flash_test tests/flash_test.cpp)
        target_include_directories(flash_test PRIVATE ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
        target_compile_options(flash_test PRIVATE ${FOVEA_COMMON_FLAGS})
        target_link_libraries(flash_test PRIVATE fovea_kv ${LLAMA_LIB} ${GGML_BASE_LIB} ${CMAKE_DL_LIBS})
        add_library(flash_capability MODULE tests/flash_capability.cpp)
        target_include_directories(flash_capability PRIVATE ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
        target_compile_options(flash_capability PRIVATE ${FOVEA_COMMON_FLAGS})
        target_link_options(flash_capability PRIVATE -Wl,--no-as-needed)
        target_link_libraries(flash_capability PRIVATE ${LLAMA_LIB} ${GGML_BASE_LIB} ${CMAKE_DL_LIBS})
        find_package(Python3 COMPONENTS Interpreter QUIET)
        foreach(kind IN ITEMS MODEL HYBRID)
            if(Python3_Interpreter_FOUND AND EXISTS "$ENV{FOVEA_KV_TEST_${kind}}")
                add_test(NAME flash_snapshot_${kind} COMMAND "${Python3_EXECUTABLE}" -B
                    "${CMAKE_SOURCE_DIR}/tests/flash_snapshot_test.py" "$ENV{FOVEA_KV_TEST_${kind}}")
                set_tests_properties(flash_snapshot_${kind} PROPERTIES ENVIRONMENT
                    "CUDA_VISIBLE_DEVICES=;PYTHONPATH=${CMAKE_SOURCE_DIR}/python;FOVEA_KV_LIB_PATH=$<TARGET_FILE:fovea_kv>;LD_PRELOAD=$<TARGET_FILE:flash_capability>")
            endif()
        endforeach()
        function(add_flash_checks name model delta)
            if(EXISTS "${model}")
                foreach(taps IN ITEMS 0 1)
                    add_test(NAME ${name}_taps_${taps} COMMAND flash_test "${model}" 0 ${delta} ${taps} ${ARGN})
                    set_tests_properties(${name}_taps_${taps} PROPERTIES ENVIRONMENT
                        "CUDA_VISIBLE_DEVICES=;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")
                endforeach()
            endif()
        endfunction()
        add_flash_checks(flash "$ENV{FOVEA_KV_TEST_MODEL}" 256)
        add_flash_checks(flash_hybrid "$ENV{FOVEA_KV_TEST_HYBRID}" 2048)
        add_flash_checks(flash_qsa "$ENV{FOVEA_KV_TEST_QSA}" 2048)
        add_flash_checks(flash_swa "$ENV{FOVEA_KV_TEST_SWA}" 2048 "${CMAKE_SOURCE_DIR}/docs/gemma-2-2b-it-Q6_K.fovea.json")
        if(EXISTS "$ENV{FOVEA_KV_TEST_MODEL}")
            add_executable(compass_final_mean_test tests/compass_final_mean_test.cpp)
            target_include_directories(compass_final_mean_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
            target_compile_options(compass_final_mean_test PRIVATE ${FOVEA_COMMON_FLAGS})
            target_link_libraries(compass_final_mean_test PRIVATE fovea_kv ${LLAMA_LIB} ${GGML_BASE_LIB} m)
            add_test(NAME compass_final_mean COMMAND compass_final_mean_test "$ENV{FOVEA_KV_TEST_MODEL}")
            set_tests_properties(compass_final_mean PROPERTIES ENVIRONMENT
                "CUDA_VISIBLE_DEVICES=;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")
        endif()
        if(EXISTS "$ENV{FOVEA_KV_TEST_QSA}")
            if(NOT TARGET compass_final_mean_test)
                add_executable(compass_final_mean_test tests/compass_final_mean_test.cpp)
                target_include_directories(compass_final_mean_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
                target_compile_options(compass_final_mean_test PRIVATE ${FOVEA_COMMON_FLAGS})
                target_link_libraries(compass_final_mean_test PRIVATE fovea_kv ${LLAMA_LIB} ${GGML_BASE_LIB} m)
            endif()
            add_test(NAME compass_final_mean_qsa COMMAND compass_final_mean_test "$ENV{FOVEA_KV_TEST_QSA}")
            set_tests_properties(compass_final_mean_qsa PROPERTIES ENVIRONMENT
                "CUDA_VISIBLE_DEVICES=;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")
        endif()
    endif()
    if(FOVEA_KV_BUILD_FAULT_TEST AND DEFINED ENV{FOVEA_KV_TEST_HYBRID})
        add_test(NAME hybrid COMMAND "${CMAKE_SOURCE_DIR}/tests/hybrid_copy_test.sh"
            "$<TARGET_FILE_DIR:hybrid_test>" "$ENV{FOVEA_KV_TEST_HYBRID}"
            "-I${LLAMA_INCLUDE_DIR}" "-I${GGML_INCLUDE_DIR}")
        set_tests_properties(hybrid PROPERTIES ENVIRONMENT
            "CUDA_VISIBLE_DEVICES=;CXX=${CMAKE_CXX_COMPILER}")
    endif()
    if(FOVEA_KV_BUILD_FAULT_TEST AND EXISTS "$ENV{FOVEA_KV_TEST_MODEL}")
        add_test(NAME rollback COMMAND fovea_kv_rollback_test --model "$ENV{FOVEA_KV_TEST_MODEL}")
        add_test(NAME rollback_no_taps COMMAND fovea_kv_rollback_test --model "$ENV{FOVEA_KV_TEST_MODEL}" --no-taps)
        set_tests_properties(rollback rollback_no_taps PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
    endif()
    add_executable(fovea_profile_test tests/profile_test.cpp)
    target_compile_options(fovea_profile_test PRIVATE ${FOVEA_COMMON_FLAGS})
    target_link_libraries(fovea_profile_test PRIVATE fovea_kv)
    add_test(NAME profile COMMAND fovea_profile_test "${CMAKE_SOURCE_DIR}/tests/synthetic.fovea.json")
    set_tests_properties(profile PROPERTIES ENVIRONMENT
        "CUDA_VISIBLE_DEVICES=;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")
endif()

if(BUILD_TESTING AND UNIX)
    add_library(fovea_dory_adapter SHARED examples/dory_backend_adapter.c)
    target_include_directories(fovea_dory_adapter PRIVATE include)
    target_link_libraries(fovea_dory_adapter PRIVATE ${CMAKE_DL_LIBS})
    add_executable(dory_backend_test tests/dory_backend_test.c)
    target_link_libraries(dory_backend_test PRIVATE fovea_kv fovea_dory_adapter m)
    add_test(NAME dory_backend COMMAND dory_backend_test)
    set_tests_properties(dory_backend PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT
        "CUDA_VISIBLE_DEVICES=;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")
endif()

if(BUILD_TESTING)
    add_executable(backend_test tests/backend_test.c)
    target_link_libraries(backend_test PRIVATE fovea_kv)
    add_test(NAME backend COMMAND backend_test)
    set_tests_properties(backend PROPERTIES ENVIRONMENT
        "CUDA_VISIBLE_DEVICES=;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")

    add_executable(compass_cpu_test tests/compass_cpu_test.cpp)
    target_include_directories(compass_cpu_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
    target_compile_options(compass_cpu_test PRIVATE ${FOVEA_COMMON_FLAGS})
    target_link_libraries(compass_cpu_test PRIVATE fovea_kv m)
    add_test(NAME compass_cpu COMMAND compass_cpu_test)
    set(FOVEA_COMPASS_TEST_ENV "CUDA_VISIBLE_DEVICES=" "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")
    if(DEFINED ENV{FOVEA_KV_TEST_MODEL} AND EXISTS "$ENV{FOVEA_KV_TEST_MODEL}")
        list(APPEND FOVEA_COMPASS_TEST_ENV "FOVEA_KV_TEST_MODEL=$ENV{FOVEA_KV_TEST_MODEL}")
    endif()
    if(DEFINED ENV{FOVEA_KV_TEST_QSA} AND EXISTS "$ENV{FOVEA_KV_TEST_QSA}")
        list(APPEND FOVEA_COMPASS_TEST_ENV "FOVEA_KV_TEST_QSA=$ENV{FOVEA_KV_TEST_QSA}")
    endif()
    set_tests_properties(compass_cpu PROPERTIES ENVIRONMENT "${FOVEA_COMPASS_TEST_ENV}")

    add_executable(pack_cal_toml_test tests/pack_cal_toml_test.c)
    target_include_directories(pack_cal_toml_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_options(pack_cal_toml_test PRIVATE ${FOVEA_COMMON_FLAGS})
    target_link_libraries(pack_cal_toml_test PRIVATE fovea_kv m)
    add_test(NAME pack_cal_toml COMMAND pack_cal_toml_test)
    set_tests_properties(pack_cal_toml PROPERTIES ENVIRONMENT
        "CUDA_VISIBLE_DEVICES=;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")

    add_executable(backend_v24_abi_test tests/backend_v24_abi_test.c)
    target_include_directories(backend_v24_abi_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_options(backend_v24_abi_test PRIVATE ${FOVEA_COMMON_FLAGS})
    target_link_libraries(backend_v24_abi_test PRIVATE fovea_kv m)
    add_test(NAME backend_v24_abi COMMAND backend_v24_abi_test)
    set_tests_properties(backend_v24_abi PROPERTIES ENVIRONMENT
        "CUDA_VISIBLE_DEVICES=;LD_LIBRARY_PATH=$<TARGET_FILE_DIR:fovea_kv>:$ENV{LD_LIBRARY_PATH}")

    if(_FOVEA_HAVE_CUDA AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(compass_gpu_stage2_test tests/compass_gpu_stage2_test.cu)
        target_include_directories(compass_gpu_stage2_test PRIVATE
            ${CMAKE_SOURCE_DIR}/include ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
        target_compile_definitions(compass_gpu_stage2_test PRIVATE FOVEA_KV_WITH_CUDA=1)
        set_target_properties(compass_gpu_stage2_test PROPERTIES CUDA_ARCHITECTURES "${FOVEA_KV_CUDA_ARCH}")
        target_compile_options(compass_gpu_stage2_test PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=-Wall,-Wextra,-Werror>)
        target_link_libraries(compass_gpu_stage2_test PRIVATE
            fovea_kv CUDA::cudart ${LLAMA_LIB} ${GGML_BASE_LIB} ${CMAKE_DL_LIBS} m)
    endif()
endif()
