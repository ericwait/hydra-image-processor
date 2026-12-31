#pragma once
// Per-pixel AddTwoImages math shared by the CUDA __global__ kernel
// (Cuda/CudaAddTwoImages.cuh) and the CPU backend (Cpu/CpuLoG.h), so both
// backends run the exact same arithmetic.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.
//
// Image1Accessor and Image2Accessor must provide a const
// operator()(Vec<std::size_t>).

#include "Cuda/Defines.h"
#include "Cuda/Vec.h"

#include <cstddef>

// imageIn1 + imageIn2 * image2Factor at coord, computed in double, then
// saturated to [minValue, maxValue].
template <class PixelTypeOut, class Image1Accessor, class Image2Accessor>
HYDRA_HOST_DEVICE inline PixelTypeOut evalAddTwoImagesPixel(const Image1Accessor& imageIn1, const Image2Accessor& imageIn2, Vec<std::size_t> coord, PixelTypeOut minValue, PixelTypeOut maxValue, double image2Factor = 1.0)
{
	double outVal = static_cast<double>(imageIn2(coord)) * image2Factor;
	outVal += static_cast<double>(imageIn1(coord));

	return hydraClampCast<PixelTypeOut>(outVal, minValue, maxValue);
}
