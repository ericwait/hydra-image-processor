cmake_minimum_required(VERSION 3.23)

# CPU-only builds need no CUDA toolkit: the CUDA language is never enabled and
# HydraCudaStatic is built as a pure C++17 library (see src/c/Cuda/CMakeLists.txt).
# Declared before project() because it selects the project languages.
option(HYDRA_CPU_ONLY "Build CPU backend only (no CUDA toolkit required)" OFF)

# Default GPU architectures when the caller doesn't specify any.
# 'all-major' (requires CMake >= 3.23) targets all major real architectures
# supported by the toolkit, plus PTX of the newest for forward compatibility.
# conda-forge overrides this via CMAKE_ARGS; developers can override with
# -DCMAKE_CUDA_ARCHITECTURES=... (e.g. "native" for a single local GPU).
if(NOT HYDRA_CPU_ONLY AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "all-major" CACHE STRING "CUDA architectures to build for")
endif()

# The version is single-sourced from [project].version in pyproject.toml.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _pyproject_content)
string(REGEX MATCH "version[ \t]*=[ \t]*\"([0-9]+\\.[0-9]+\\.[0-9]+)\"" _ "${_pyproject_content}")
if(NOT CMAKE_MATCH_1)
    message(FATAL_ERROR "Failed to parse [project].version from pyproject.toml")
endif()
set(HYDRA_VERSION "${CMAKE_MATCH_1}")

if(HYDRA_CPU_ONLY)
    project(HydraImageProcessor VERSION ${HYDRA_VERSION} LANGUAGES C CXX)
else()
    project(HydraImageProcessor VERSION ${HYDRA_VERSION} LANGUAGES C CXX CUDA)
endif()

# CACHE so -DHYDRA_MODULE_NAME=HIP (used by the MATLAB CI) can override it;
# a plain set() would silently shadow the command-line value.
set(HYDRA_MODULE_NAME "Hydra" CACHE STRING "Name of the built extension module")

# Tests build by default for local development; wheel/feedstock builds pass
# -DHYDRA_BUILD_TESTS=OFF to skip the standalone C++ accuracy executable.
option(HYDRA_BUILD_TESTS "Build the C++ accuracy tests" ON)

# Pure C++ consumers (e.g. the vcpkg port) pass -DHYDRA_BUILD_BINDINGS=OFF;
# Python wheel builds pass -DHYDRA_INSTALL_CXX=OFF (see pyproject.toml).
option(HYDRA_BUILD_BINDINGS "Build Python and MATLAB bindings when found" ON)
option(HYDRA_INSTALL_CXX "Install C++ library, headers, and CMake config" ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# enable_testing() must run at the top level for ctest to see tests
# registered in subdirectories.
if (HYDRA_BUILD_TESTS)
    enable_testing()
endif()

# Use CMake's modern FindCUDAToolkit module
if(NOT HYDRA_CPU_ONLY)
    find_package(CUDAToolkit REQUIRED)
endif()

# Find OpenMP - uses llvm-openmp from conda-forge on Windows
find_package(OpenMP)

# Recorded in hydra-config.cmake so consumers re-find OpenMP only when the
# library was actually built against it.
if(OpenMP_CXX_FOUND)
    set(HYDRA_USE_OPENMP ON)
else()
    set(HYDRA_USE_OPENMP OFF)
endif()

# Find optional dependencies
if(HYDRA_BUILD_BINDINGS)
    find_package(Matlab COMPONENTS MAIN_PROGRAM OPTIONAL_COMPONENTS MEX_COMPILER)
    find_package(Python3 COMPONENTS Development.Module NumPy OPTIONAL)
endif()

# Generated version header (<hydra/Version.h> once installed)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/src/c/Version.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/Version.h"
    @ONLY
)

# Setup backend Hydra CUDA library (static) for CUDA building
add_subdirectory(src/c/Cuda)

if (HYDRA_BUILD_TESTS)
    add_subdirectory(src/c/test_back)
endif()

if(HYDRA_BUILD_BINDINGS)
    # Setup MEX interface if Matlab was found
    if (Matlab_FOUND)
        add_subdirectory(src/c/Mex)
    endif()

    # Setup Python interface if Python is found
    if (Python3_FOUND)
        add_subdirectory(src/c/Python)
    endif()
endif()

# C++ package install: headers, CMake package config, and exported targets.
# (The HydraCudaStatic target and its Cuda/ headers are installed from
# src/c/Cuda/CMakeLists.txt.)
if(HYDRA_INSTALL_CXX)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/Version.h"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hydra
    )

    # ScriptCmds headers pulled in by Cuda/CWrapperAutogen.h
    install(FILES
        src/c/ScriptCmds/ScriptioMaps.h
        src/c/ScriptCmds/LinkageTraitTfms.h
        src/c/ScriptCmds/GenCommands.h
        src/c/ScriptCmds/ScriptCommands.h
        src/c/ScriptCmds/ScriptCommandDefines.h
        src/c/ScriptCmds/ScriptTraits.h
        src/c/ScriptCmds/ScriptTraitTfms.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hydra/ScriptCmds
    )

    install(FILES
        src/c/mph/const_string.h
        src/c/mph/integer_sequence.h
        src/c/mph/preproc_helper.h
        src/c/mph/qualifier_helpers.h
        src/c/mph/tuple_helpers.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hydra/mph
    )

    # hydra-config.cmake.in reads @HYDRA_USE_OPENMP@ and @HYDRA_CPU_ONLY@
    # (the latter decides whether consumers must find the CUDA toolkit).
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/hydra-config.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/hydra-config.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Hydra
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/hydra-config-version.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/hydra-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/hydra-config-version.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Hydra
    )

    install(EXPORT HydraTargets
        FILE HydraTargets.cmake
        NAMESPACE Hydra::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Hydra
    )
endif()
