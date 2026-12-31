#pragma once
// Per-pixel neighborhood mean and variance math shared by the CUDA device
// functions (Cuda/CudaMeanAndVariance.cuh, Cuda/CudaMeanFilter.cuh) and the
// CPU backend (Cpu/CpuMeanFilter.h), so both backends run the exact same
// arithmetic.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.
//
// ImageAccessor must provide getDims() and a const operator()(Vec<float>);
// KernelAccessor must provide getDims() and a const operator()(Vec<std::size_t>).

#include "Cuda/Defines.h"
#include "Cuda/KernelIterator.cuh"
#include "Cuda/Vec.h"

#include <cstddef>

// Kernel-weighted sum of the neighborhood around coord divided by the number
// of non-zero kernel entries that landed inside the image (a count, not the
// kernel weight: non-binary kernels scale the result).
template <class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline double evalMeanPixel(const ImageAccessor& imageIn, const KernelAccessor& kern, Vec<std::size_t> coord)
{
	KernelIterator kIt(coord, imageIn.getDims(), kern.getDims());
	double mu = 0;
	std::size_t count = 0;

	for (; !kIt.end(); ++kIt)
	{
		Vec<float> imInPos = kIt.getImageCoordinate();
		double inVal = static_cast<double>(imageIn(imInPos));
		Vec<std::size_t> kernCoord = kIt.getKernelCoordinate();
		float kernVal = kern(kernCoord);

		if (kernVal != 0.0f)
		{
			mu += inVal * kernVal;
			++count;
		}
	}

	return mu / static_cast<double>(count);
}

// Neighborhood variance around coord given the neighborhood mean mu.
// NOTE: this is the long-standing GPU formula, sum(SQR(kernVal*inVal) - SQR(mu)) / count,
// kept bit-for-bit (it is not sum(SQR(kernVal*inVal - mu)) / count).
template <class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline double evalVariancePixel(const ImageAccessor& imageIn, const KernelAccessor& kern, Vec<std::size_t> coord, double mu)
{
	KernelIterator kIt(coord, imageIn.getDims(), kern.getDims());
	double varOut = 0;
	std::size_t count = 0;

	for (; !kIt.end(); ++kIt)
	{
		Vec<float> imInPos = kIt.getImageCoordinate();
		double inVal = static_cast<double>(imageIn(imInPos));
		Vec<std::size_t> kernCoord = kIt.getKernelCoordinate();
		float kernVal = kern(kernCoord);

		if (kernVal != 0.0f)
		{
			varOut += SQR(kernVal*inVal) - SQR(mu);
			++count;
		}
	}

	return varOut / static_cast<double>(count);
}
