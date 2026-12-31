# Set a variable to turn on/off PROCESS_MUTEX support
option(USE_PROCESS_MUTEX "Use process-level mutex to guard GPU calls" OFF)

# Common settings for both libraries.
# GPU architectures are controlled by CMAKE_CUDA_ARCHITECTURES (defaulted in
# the top-level CMakeLists.txt and overridable by conda-forge / developers),
# so we intentionally do NOT hardcode an architecture list here.
set(COMMON_INCLUDES
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/hydra/Cuda>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/hydra>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/..>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../Common>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../Cpu>
    $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/generated>
)

# Public headers that are free of CUDA includes (installed in every build mode).
set(COMMON_HEADERS
    BackendDispatch.h
    BufferConversions.h
    CHelpers.h
    CudaDeviceStats.h
    CWrapperAutogen.h
    CWrappers.h
    Defines.h
    ImageSample.h
    ImageView.h
    KernelGenerators.h
    Vec.h
)

# Public headers that include <cuda_runtime.h>; not built or installed when
# HYDRA_CPU_ONLY is ON.
set(CUDA_ONLY_HEADERS
    CudaDeviceInfo.h
    CudaUtilities.h
)

# Shared host/device headers (HYDRA_HOST_DEVICE); compile under plain C++17
# as well as nvcc, so they are installed in every build mode.
set(COMMON_HOST_DEVICE_HEADERS
    ImageDimensions.cuh
    KernelIterator.cuh
)

# Internal driver headers: compiled into the library but NOT installed.
# ImageChunk.h includes CudaImageContainer.cuh (not installed), so shipping it
# would leave a non-self-contained header in the public include directory.
set(COMMON_PRIVATE_HEADERS
    ImageChunk.h
)

set(COMMON_CUDA_SOURCES
    CudaAddTwoImages.cuh
    CudaClosure.cuh
    CudaDeviceCount.cuh
    CudaDeviceImages.cuh
    CudaElementWiseDifference.cuh
    CudaEntropyFilter.cuh
    CudaGaussian.cuh
    CudaGetMinMax.cuh
    CudaHighPassFilter.cuh
    CudaIdentityFilter.cuh
    CudaImageContainer.cuh
    CudaImageContainerClean.cuh
    CudaLoG.cuh
    CudaMaxFilter.cuh
    CudaMeanAndVariance.cuh
    CudaMeanFilter.cuh
    CudaMedianFilter.cuh
    CudaMemoryStats.cuh
    CudaMinFilter.cuh
    CudaMinMax.cuh
    CudaMultiplySum.cuh
    CudaNLMeans.cuh
    CudaOpener.cuh
    CudaStdFilter.cuh
    CudaSum.cuh
    CudaVarFilter.cuh
    CudaWienerFilter.cuh
    Kernel.cuh
    SeparableMultiplySum.cuh
)

# Pure C++17 sources shared by the CUDA and CPU-only builds (no CUDA headers).
set(COMMON_CPP_SOURCES
    BackendDispatch.cpp
    CHelpers.cpp
    GaussianKernel.cpp
    LoGKernel.cpp
)

# Sources that need the CUDA toolkit (dual GPU+CPU build only).
set(CUDA_CPP_SOURCES
    CudaDeviceInfo.cpp
    CudaDeviceStats.cpp
    CudaUtilities.cpp
    ImageChunk.cpp

    CWrapperAutogen.cu
    CWrappers.cu
    Kernel.cu
    KernelIterator.cu
)

# CPU backend. The dual build compiles the CPU drivers through
# CWrapperAutogen.cu; these translation units replace the .cu wrappers when
# there is no CUDA backend at all.
set(CPU_HEADERS
    ../Cpu/CpuClosure.h
    ../Cpu/CpuElementWiseDifference.h
    ../Cpu/CpuEntropyFilter.h
    ../Cpu/CpuGaussian.h
    ../Cpu/CpuGetMinMax.h
    ../Cpu/CpuHighPassFilter.h
    ../Cpu/CpuIdentityFilter.h
    ../Cpu/CpuLoG.h
    ../Cpu/CpuMaxFilter.h
    ../Cpu/CpuMeanFilter.h
    ../Cpu/CpuMedianFilter.h
    ../Cpu/CpuMinFilter.h
    ../Cpu/CpuMultiplySum.h
    ../Cpu/CpuNLMeans.h
    ../Cpu/CpuOpener.h
    ../Cpu/CpuStdFilter.h
    ../Cpu/CpuSum.h
    ../Cpu/CpuVarFilter.h
    ../Cpu/CpuWienerFilter.h
)

# Per-pixel kernel bodies (HYDRA_HOST_DEVICE) shared by the CUDA __global__
# kernels and the CPU drivers. Internal implementation headers: not installed.
set(COMMON_KERNEL_HEADERS
    ../Common/AddTwoImagesKernel.h
    ../Common/ElementWiseDifferenceKernel.h
    ../Common/EntropyFilterKernel.h
    ../Common/IdentityKernel.h
    ../Common/MeanAndVarianceKernel.h
    ../Common/MedianFilterKernel.h
    ../Common/MinMaxFilterKernel.h
    ../Common/MultiplySumKernel.h
    ../Common/NLMeansKernel.h
    ../Common/WienerFilterKernel.h
)

set(CPU_ONLY_CPP_SOURCES
    ../Cpu/CpuWrappers.cpp
    ../Cpu/CpuWrapperAutogen.cpp
)

# Determine the OpenMP flag based on the compiler
if(MSVC)
    message(STATUS "MSVC compiler detected")
    # Use LLVM OpenMP (/openmp:llvm) so the runtime matches conda-forge's llvm-openmp package.
    # /openmp (vcomp) would conflict with libomp.dll loaded by other conda packages.
    set(OPENMP_FLAG "/openmp:llvm")
    message(STATUS "Using LLVM OpenMP (/openmp:llvm)")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(STATUS "GCC/Clang compiler detected")
    set(OPENMP_FLAG "-fopenmp")
else()
    message(FATAL_ERROR "Unsupported compiler: ${CMAKE_CXX_COMPILER_ID}")
endif()

# Function to set up both static and shared libraries.
# With HYDRA_CPU_ONLY the target keeps its name (so bindings and consumers link
# the same target) but is a pure C++17 library with no CUDA sources or runtime.
function(setup_cuda_library LIB_NAME STATIC_OR_SHARED)
    add_library(${LIB_NAME} ${STATIC_OR_SHARED} "")

    target_compile_features(${LIB_NAME} PUBLIC cxx_std_17)
    target_include_directories(${LIB_NAME}
        PUBLIC ${COMMON_INCLUDES}
    )

    set_target_properties(${LIB_NAME} PROPERTIES
        POSITION_INDEPENDENT_CODE ON
    )

    target_sources(${LIB_NAME}
        PRIVATE ${COMMON_HEADERS} ${COMMON_HOST_DEVICE_HEADERS} ${CPU_HEADERS} ${COMMON_KERNEL_HEADERS}
        PRIVATE ${COMMON_CPP_SOURCES}
    )

    if(HYDRA_CPU_ONLY)
        # PUBLIC so the bindings and downstream consumers see the same define
        target_compile_definitions(${LIB_NAME} PUBLIC HYDRA_CPU_ONLY)

        if(OpenMP_CXX_FOUND)
            target_link_libraries(${LIB_NAME} PRIVATE OpenMP::OpenMP_CXX)
            target_compile_options(${LIB_NAME} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:${OPENMP_FLAG}>
            )
        endif()

        target_sources(${LIB_NAME}
            PRIVATE ${CPU_ONLY_CPP_SOURCES}
        )
    else()
        # Link CUDA static runtime
        target_link_libraries(${LIB_NAME} PUBLIC CUDA::cudart_static)

        # Link OpenMP libraries
        if(OpenMP_CXX_FOUND)
            target_link_libraries(${LIB_NAME} PRIVATE OpenMP::OpenMP_CXX)
            # Set CUDA-specific compile options
            target_compile_options(${LIB_NAME} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:${OPENMP_FLAG}>
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OPENMP_FLAG}>
            )
        endif()

        set_target_properties(${LIB_NAME} PROPERTIES
            CUDA_STANDARD 17
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
        )

        target_sources(${LIB_NAME}
            PRIVATE ${CUDA_ONLY_HEADERS}
            PRIVATE ${COMMON_PRIVATE_HEADERS} ${COMMON_CUDA_SOURCES} ${CUDA_CPP_SOURCES}
        )
    endif()
endfunction()

# Setup static and shared libraries
setup_cuda_library(HydraCudaStatic STATIC)
# setup_cuda_library(HydraCuda SHARED)

# C++ install: public headers + the exported static library target.
# install(EXPORT HydraTargets ...) lives in the top-level CMakeLists.txt.
if(HYDRA_INSTALL_CXX)
    install(FILES ${COMMON_HEADERS} ${COMMON_HOST_DEVICE_HEADERS}
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hydra/Cuda
    )

    # These include <cuda_runtime.h>, so they are useless without a CUDA toolkit
    if(NOT HYDRA_CPU_ONLY)
        install(FILES ${CUDA_ONLY_HEADERS}
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hydra/Cuda
        )
    endif()

    install(TARGETS HydraCudaStatic
        EXPORT HydraTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()
