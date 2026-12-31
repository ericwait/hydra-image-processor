#pragma once
// Per-pixel NLMeans math shared by the CUDA __global__ kernel
// (Cuda/CudaNLMeans.cuh) and the CPU backend (Cpu/CpuNLMeans.h), so both
// backends run the exact same arithmetic.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.
//
// Each accessor must provide getDims(), a const operator()(Vec<float>), and a
// const operator()(Vec<std::size_t>).

#include "Cuda/Defines.h"
#include "Cuda/KernelIterator.cuh"
#include "Cuda/Vec.h"

#include <cmath>
#include <cstddef>

// Approximate non-local means at coord. Every other voxel of the search
// window is weighted by a Fisher-discriminant distance between its patch and
// the patch at coord, using the patch means and variances computed
// beforehand (imageMean, imageVariance); the voxel at coord itself gets the
// largest weight found.
// NOTE: this is the long-standing GPU formula, kept as-is. Two patches that
// both have zero variance divide by zero, and a window holding only the voxel
// itself normalizes 0 by 0.
template <class PixelTypeOut, class ImageAccessorIn, class ImageAccessorMean, class ImageAccessorVar>
HYDRA_HOST_DEVICE inline PixelTypeOut evalNLMeansMvPixel(const ImageAccessorIn& imageIn, const ImageAccessorMean& imageMean, const ImageAccessorVar& imageVariance, Vec<std::size_t> coord, double h, int searchWindowRadius, PixelTypeOut minValue, PixelTypeOut maxValue)
{
	// The window never extends more than the image size in any direction
	const Vec<int> searchVec = Vec<int>::min(Vec<int>(imageIn.getDims()) - 1, Vec<int>(searchWindowRadius));

	const float inputVal = static_cast<float>(imageIn(coord));
	const float inputMeanVal = static_cast<float>(imageMean(coord));
	const float inputVarVal = static_cast<float>(imageVariance(coord));

	double wMax = 0.;
	double wAccumulator = 0.;
	double outputAccumulator = 0.;

	KernelIterator kIt(coord, imageIn.getDims(), Vec<std::size_t>(searchVec * 2 + 1));
	for (; !kIt.end(); ++kIt)
	{
		const Vec<float> kernelPos = kIt.getImageCoordinate();
		if (kernelPos == Vec<float>(coord))
			continue;

		const float kernelMeanVal = static_cast<float>(imageMean(kernelPos));
		const float kernelVarVal = static_cast<float>(imageVariance(kernelPos));
		const float kernelVal = static_cast<float>(imageIn(kernelPos));

		// The distance is evaluated in float, as on the GPU
		double w = SQR(inputMeanVal - kernelMeanVal) / (inputVarVal + kernelVarVal);
		w = std::exp(-w / SQR(h));
		if (w > wMax)
			wMax = w;

		wAccumulator += w;
		outputAccumulator += w * kernelVal;
	}

	// Add in the value at coord, weighted by wMax
	outputAccumulator += wMax * inputVal;
	wAccumulator += wMax;

	// Now normalize
	const double outVal = outputAccumulator / wAccumulator;

	return hydraClampCast<PixelTypeOut>(outVal, minValue, maxValue);
}
