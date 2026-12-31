#pragma once
// Per-pixel WienerFilter math shared by the CUDA __global__ kernel
// (Cuda/CudaWienerFilter.cuh) and the CPU backend (Cpu/CpuWienerFilter.h),
// so both backends run the exact same arithmetic.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.
//
// ImageAccessor must provide getDims(), a const operator()(Vec<float>), and a
// const operator()(Vec<std::size_t>);
// KernelAccessor must provide getDims() and a const operator()(Vec<std::size_t>).

#include "Cuda/Defines.h"
#include "Cuda/Vec.h"

#include "Common/MeanAndVarianceKernel.h"

#include <cstddef>

// Adaptive Wiener estimate at coord: the neighborhood mean plus the part of
// the pixel's deviation from it that the local variance explains beyond the
// noise variance.
// NOTE: this is the long-standing GPU formula, kept as-is. A neighborhood
// with zero variance divides 0 by 0, so the result there is NaN (which is
// undefined once cast to an integer pixel type).
template <class PixelTypeOut, class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline PixelTypeOut evalWienerFilterPixel(const ImageAccessor& imageIn, const KernelAccessor& kern, Vec<std::size_t> coord, double noiseVariance, PixelTypeOut minValue, PixelTypeOut maxValue)
{
	const double mu = evalMeanPixel(imageIn, kern, coord);
	const double var = evalVariancePixel(imageIn, kern, coord, mu);

	const double factor = MAX(0.0, var - noiseVariance) / var;

	const double outVal = mu + factor * (static_cast<double>(imageIn(coord)) - mu);

	return hydraClampCast<PixelTypeOut>(outVal, minValue, maxValue);
}
