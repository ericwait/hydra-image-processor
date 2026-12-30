#pragma once
// CPU driver for ElementWiseDifference; same name and signature as the CUDA
// host driver in Cuda/CudaElementWiseDifference.cuh, and the same per-pixel
// math (shared through Common/ElementWiseDifferenceKernel.h).
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/Defines.h"
#include "Cuda/ImageDimensions.cuh"
#include "Cuda/ImageView.h"
#include "Cuda/Vec.h"

#include "Common/ElementWiseDifferenceKernel.h"

#include <cstddef>
#include <limits>

namespace CpuBackend
{
	template <class PixelType1In, class PixelType2In, class PixelTypeOut>
	void cElementWiseDifference(ImageView<PixelType1In> image1In, ImageView<PixelType2In> image2In, ImageView<PixelTypeOut> imageOut, int device = -1)
	{
		(void)device;

		const PixelTypeOut MIN_VAL = std::numeric_limits<PixelTypeOut>::lowest();
		const PixelTypeOut MAX_VAL = std::numeric_limits<PixelTypeOut>::max();

		const ImageDimensions dims1 = image1In.getDims();
		const ImageDimensions dims2 = image2In.getDims();
		const ImageDimensions dimsOut = imageOut.getDims();

		// Only the region common to both inputs is computed (the CUDA kernel's
		// minDims test); imageOut is included so a small output is never overrun.
		const ImageDimensions minDims(
			Vec<std::size_t>::min(Vec<std::size_t>::min(dims1.dims, dims2.dims), dimsOut.dims),
			MIN(MIN(dims1.chan, dims2.chan), dimsOut.chan),
			MIN(MIN(dims1.frame, dims2.frame), dimsOut.frame));

		const std::ptrdiff_t numElements = static_cast<std::ptrdiff_t>(minDims.getNumElements());
		if (numElements == 0)
			return;

		const PixelType1In* im1Ptr = image1In.getConstPtr();
		const PixelType2In* im2Ptr = image2In.getConstPtr();
		PixelTypeOut* outPtr = imageOut.getPtr();

		// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
		#pragma omp parallel for
#endif
		for (std::ptrdiff_t i = 0; i < numElements; ++i)
		{
			// Each image is addressed with its own dimensions so mismatched
			// shapes line up by (x, y, z, channel, frame) coordinate
			const ImageDimensions coord = minDims.coordAddressOf(static_cast<std::size_t>(i));

			// CUDA loads both inputs into PixelTypeOut device buffers (sendROI
			// casts), so the operands are cast before the subtraction here too
			const PixelTypeOut a = static_cast<PixelTypeOut>(im1Ptr[dims1.linearAddressAt(coord)]);
			const PixelTypeOut b = static_cast<PixelTypeOut>(im2Ptr[dims2.linearAddressAt(coord)]);

			outPtr[dimsOut.linearAddressAt(coord)] = evalElementWiseDifferencePixel<PixelTypeOut>(a, b, MIN_VAL, MAX_VAL);
		}
	}
}
