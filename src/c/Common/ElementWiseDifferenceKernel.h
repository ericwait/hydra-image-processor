#pragma once
// Per-pixel ElementWiseDifference math shared by the CUDA __global__ kernel
// (Cuda/CudaElementWiseDifference.cuh) and the CPU backend
// (Cpu/CpuElementWiseDifference.h).
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.

#include "Cuda/Defines.h"

// a - b computed in double, then saturated to [minValue, maxValue].
template <class PixelTypeOut, class PixelType1In, class PixelType2In>
HYDRA_HOST_DEVICE inline PixelTypeOut evalElementWiseDifferencePixel(PixelType1In a, PixelType2In b, PixelTypeOut minValue, PixelTypeOut maxValue)
{
	double outVal = static_cast<double>(a) - static_cast<double>(b);
	return static_cast<PixelTypeOut>(CLAMP(outVal, minValue, maxValue));
}
