#pragma once
// Per-pixel MultiplySum math shared by the CUDA __global__ kernels
// (Cuda/CudaMultiplySum.cuh) and the CPU backend (Cpu/CpuMultiplySum.h), so
// both backends run the exact same arithmetic.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.
//
// ImageAccessor must provide getDims() and a const operator()(Vec<float>);
// KernelAccessor must provide getDims() and a const operator()(Vec<std::size_t>).

#include "Cuda/Defines.h"
#include "Cuda/KernelIterator.cuh"
#include "Cuda/Vec.h"

#include <cstddef>

// Kernel-weighted sum of the neighborhood around coord. Zero kernel entries
// are skipped, and the sum is renormalized by the kernel weight that landed
// inside the image (so truncated border neighborhoods keep their energy).
template <class PixelTypeOut, class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline PixelTypeOut evalMultiplySumPixel(const ImageAccessor& imageIn, const KernelAccessor& kern, Vec<std::size_t> coord, PixelTypeOut minValue, PixelTypeOut maxValue, bool normalize = true)
{
	KernelIterator kIt(coord, imageIn.getDims(), kern.getDims());
	double outVal = 0;
	double normVal = 0;

	for (; !kIt.end(); ++kIt)
	{
		Vec<float> imInPos = kIt.getImageCoordinate();
		double curVal = static_cast<double>(imageIn(imInPos));
		Vec<std::size_t> kernCoord = kIt.getKernelCoordinate();
		float kernVal = kern(kernCoord);

		if (kernVal != 0.0f)
		{
			outVal += curVal * kernVal;
			normVal += kernVal;
		}
	}

	if (normalize)
		outVal /= normVal;

	return static_cast<PixelTypeOut>(CLAMP(outVal, minValue, maxValue));
}

// MultiplySum with the neighborhood mean removed before weighting (used by
// LoG). When hasOtherKern is true the result is bias-corrected and normalized
// by otherKern's weights; otherwise otherKern is ignored and this reduces to
// evalMultiplySumPixel.
template <class PixelTypeOut, class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline PixelTypeOut evalMultiplySumBiasPixel(const ImageAccessor& imageIn, const KernelAccessor& kern, const KernelAccessor& otherKern, bool hasOtherKern, Vec<std::size_t> coord, PixelTypeOut minValue, PixelTypeOut maxValue, bool normalize = true)
{
	const KernelAccessor& normKern = (hasOtherKern) ? (otherKern) : (kern);

	KernelIterator kIt(coord, imageIn.getDims(), kern.getDims());
	double outVal = 0;
	double biasVals = 0;
	double normVal = 0;
	double inVals = 0;
	std::size_t numNeighborHood = 0;

	for (; !kIt.end(); ++kIt)
	{
		Vec<float> imInPos = kIt.getImageCoordinate();
		double curVal = static_cast<double>(imageIn(imInPos));
		Vec<std::size_t> kernCoord = kIt.getKernelCoordinate();
		float kernVal = kern(kernCoord);
		float otherKernVal = normKern(kernCoord);

		if (kernVal != 0.0f)
		{
			outVal += curVal * kernVal;
			biasVals += kernVal;
			normVal += otherKernVal;
			inVals += curVal;
			++numNeighborHood;
		}
	}

	if (hasOtherKern)
		outVal -= ((inVals / numNeighborHood) * biasVals);

	if (normalize)
		outVal /= normVal;

	return static_cast<PixelTypeOut>(CLAMP(outVal, minValue, maxValue));
}
