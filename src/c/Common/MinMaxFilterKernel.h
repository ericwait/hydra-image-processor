#pragma once
// Per-pixel MinFilter / MaxFilter math shared by the CUDA __global__ kernels
// (Cuda/CudaMinFilter.cuh, Cuda/CudaMaxFilter.cuh) and the CPU backend
// (Cpu/CpuMinFilter.h, Cpu/CpuMaxFilter.h), so both backends run the exact
// same arithmetic.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.
//
// ImageAccessor must provide getDims() and a const operator()(Vec<float>);
// KernelAccessor must provide getDims() and a const operator()(Vec<std::size_t>).

#include "Cuda/Defines.h"
#include "Cuda/KernelIterator.cuh"
#include "Cuda/Vec.h"

#include <cstddef>

// Minimum of the kernel-weighted neighborhood around coord. Zero kernel
// entries are skipped; non-zero entries multiply the pixel before comparing.
template <class PixelTypeOut, class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline PixelTypeOut evalMinFilterPixel(const ImageAccessor& imageIn, const KernelAccessor& kern, Vec<std::size_t> coord, PixelTypeOut minValue, PixelTypeOut maxValue)
{
	KernelIterator kIt(coord, imageIn.getDims(), kern.getDims());
	double outVal = static_cast<double>(maxValue);

	for (; !kIt.end(); ++kIt)
	{
		Vec<float> imInPos = kIt.getImageCoordinate();
		double inVal = static_cast<double>(imageIn(imInPos));
		Vec<std::size_t> kernCoord = kIt.getKernelCoordinate();
		float kernVal = kern(kernCoord);

		if (kernVal != 0.0f)
		{
			inVal = inVal * kernVal;
			if (outVal > inVal)
				outVal = inVal;
		}
	}

	return hydraClampCast<PixelTypeOut>(outVal, minValue, maxValue);
}

// Maximum of the kernel-weighted neighborhood around coord. Zero kernel
// entries are skipped; non-zero entries multiply the pixel before comparing.
template <class PixelTypeOut, class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline PixelTypeOut evalMaxFilterPixel(const ImageAccessor& imageIn, const KernelAccessor& kern, Vec<std::size_t> coord, PixelTypeOut minValue, PixelTypeOut maxValue)
{
	KernelIterator kIt(coord, imageIn.getDims(), kern.getDims());
	double outVal = static_cast<double>(minValue);

	for (; !kIt.end(); ++kIt)
	{
		Vec<float> imInPos = kIt.getImageCoordinate();
		double inVal = static_cast<double>(imageIn(imInPos));
		Vec<std::size_t> kernCoord = kIt.getKernelCoordinate();
		float kernVal = kern(kernCoord);

		if (kernVal != 0.0f)
		{
			inVal = inVal * kernVal;
			if (outVal < inVal)
				outVal = inVal;
		}
	}

	return hydraClampCast<PixelTypeOut>(outVal, minValue, maxValue);
}
