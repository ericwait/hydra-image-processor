#pragma once
// Per-pixel IdentityFilter math shared by the CUDA __global__ kernel
// (Cuda/CudaIdentityFilter.cuh) and the CPU backend (Cpu/CpuIdentityFilter.h).
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.

#include "Cuda/Defines.h"

template <class PixelTypeOut, class PixelTypeIn>
HYDRA_HOST_DEVICE inline PixelTypeOut evalIdentityPixel(PixelTypeIn v)
{
	return static_cast<PixelTypeOut>(v);
}
