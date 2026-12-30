#pragma once
// CPU driver for IdentityFilter; same name and signature as the CUDA host
// driver in Cuda/CudaIdentityFilter.cuh, and the same per-pixel math (shared
// through Common/IdentityKernel.h).
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/Defines.h"
#include "Cuda/ImageView.h"

#include "Common/IdentityKernel.h"

#include <cstddef>

namespace CpuBackend
{
	template <class PixelTypeIn, class PixelTypeOut>
	void cIdentityFilter(ImageView<PixelTypeIn> imageIn, ImageView<PixelTypeOut> imageOut, int device = -1)
	{
		(void)device;

		const std::ptrdiff_t numElements = static_cast<std::ptrdiff_t>(MIN(imageIn.getNumElements(), imageOut.getNumElements()));

		const PixelTypeIn* inPtr = imageIn.getConstPtr();
		PixelTypeOut* outPtr = imageOut.getPtr();

		// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
		#pragma omp parallel for
#endif
		for (std::ptrdiff_t i = 0; i < numElements; ++i)
			outPtr[i] = evalIdentityPixel<PixelTypeOut>(inPtr[i]);
	}
}
