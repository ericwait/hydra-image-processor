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
    $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/generated>
)

set(COMMON_HEADERS
    BufferConversions.h
    CHelpers.h
    CudaDeviceInfo.h
    CudaDeviceStats.h
    CudaUtilities.h
    CWrapperAutogen.h
    CWrappers.h
    Defines.h
    ImageView.h
    KernelGenerators.h
    Vec.h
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
    ImageDimensions.cuh
    Kernel.cuh
    KernelIterator.cuh
    SeparableMultiplySum.cuh
)

set(COMMON_CPP_SOURCES
    CHelpers.cpp
    CudaDeviceInfo.cpp
    CudaDeviceStats.cpp
    CudaUtilities.cpp
    GaussianKernel.cpp
    ImageChunk.cpp
    LoGKernel.cpp

    CWrapperAutogen.cu
    CWrappers.cu
    Kernel.cu
    KernelIterator.cu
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

# Function to set up both static and shared CUDA libraries
function(setup_cuda_library LIB_NAME STATIC_OR_SHARED)
    add_library(${LIB_NAME} ${STATIC_OR_SHARED} "")

    target_compile_features(${LIB_NAME} PUBLIC cxx_std_17)
    target_include_directories(${LIB_NAME}
        PUBLIC ${COMMON_INCLUDES}
    )
    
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
        POSITION_INDEPENDENT_CODE ON
    )

    target_sources(${LIB_NAME}
        PRIVATE ${COMMON_HEADERS}
        PRIVATE ${COMMON_PRIVATE_HEADERS} ${COMMON_CUDA_SOURCES} ${COMMON_CPP_SOURCES}
    )
endfunction()

# Setup static and shared libraries
setup_cuda_library(HydraCudaStatic STATIC)
# setup_cuda_library(HydraCuda SHARED)

# C++ install: public headers + the exported static library target.
# install(EXPORT HydraTargets ...) lives in the top-level CMakeLists.txt.
if(HYDRA_INSTALL_CXX)
    install(FILES ${COMMON_HEADERS} ImageDimensions.cuh
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/hydra/Cuda
    )

    install(TARGETS HydraCudaStatic
        EXPORT HydraTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()
