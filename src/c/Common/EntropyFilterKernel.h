#pragma once
// Per-pixel EntropyFilter math shared by the CUDA __global__ kernel
// (Cuda/CudaEntropyFilter.cuh) and the CPU backend (Cpu/CpuEntropyFilter.h),
// so both backends run the exact same arithmetic.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.
//
// ImageAccessor must provide getDims() and a const operator()(Vec<float>);
// KernelAccessor must provide getDims() and a const operator()(Vec<std::size_t>).

#include "Cuda/Defines.h"
#include "Cuda/KernelIterator.cuh"
#include "Cuda/Vec.h"

#include <cmath>
#include <cstddef>

// Shannon entropy (in bits) of the kernel-weighted neighborhood around coord,
// from a histogram of NUM_BINS bins spanning [minValue, maxValue]. Both
// backends run this on a float copy of the image, so the range is float.
//
// NOTE: this is the long-standing GPU formula, kept as-is:
//  - the range is split into 256 bins of (maxValue - minValue) / 256, so a
//    value equal to maxValue lands in bin 256, one past the histogram;
//  - only bins [0, 255) are summed, so bin 255 never contributes;
//  - every non-zero kernel entry is counted in the probability denominator,
//    even when its value is not summed.
// The only differences from the original device code are memory-safety
// guards: values outside the histogram are dropped rather than written out of
// bounds, every bin is zero-initialized, and a range that is not positive
// (constant image) returns 0 instead of dividing by zero.
template <class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline float evalEntropyFilterPixel(const ImageAccessor& imageIn, const KernelAccessor& kern, Vec<std::size_t> coord, float minValue, float maxValue)
{
	unsigned int histogram[NUM_BINS] = {};

	const double binWidth = static_cast<double>(maxValue - minValue) / 256.0;

	// Also catches a NaN range
	if (!(binWidth > 0.0))
		return 0.0f;

	KernelIterator kIt(coord, imageIn.getDims(), kern.getDims());
	double outVal = 0;
	unsigned int count = 0;

	for (; !kIt.end(); ++kIt)
	{
		Vec<float> imInPos = kIt.getImageCoordinate();
		double inVal = static_cast<double>(imageIn(imInPos));
		Vec<std::size_t> kernCoord = kIt.getKernelCoordinate();
		float kernVal = kern(kernCoord);

		if (kernVal != 0.0f)
		{
			// Range-checked in double: converting an out-of-range (or NaN)
			// double to int is undefined
			const double binPos = std::floor((inVal * kernVal - minValue) / binWidth);
			if (binPos >= 0.0 && binPos < static_cast<double>(NUM_BINS))
				++(histogram[static_cast<int>(binPos)]);

			++count;
		}
	}

	for (int i = 0; i < NUM_BINS - 1; ++i)
	{
		// count == 0 (all-zero kernel) gives NaN, which fails the test below
		double val = static_cast<double>(histogram[i]) / static_cast<double>(count);
		if (val > 0)
			outVal += val * std::log2(val);
	}

	return static_cast<float>(-outVal);
}
