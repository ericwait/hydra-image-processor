#pragma once
// CPU driver for NLMeans; same name and signature as the CUDA host driver in
// Cuda/CudaNLMeans.cuh, and the same per-pixel math (shared through
// Common/MeanAndVarianceKernel.h and Common/NLMeansKernel.h). This is the
// approximate non-local means: patches are compared through their mean and
// variance rather than voxel by voxel.
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/Defines.h"
#include "Cuda/ImageDimensions.cuh"
#include "Cuda/ImageSample.h"
#include "Cuda/ImageView.h"
#include "Cuda/Vec.h"

#include "Common/MeanAndVarianceKernel.h"
#include "Common/NLMeansKernel.h"

#include <cstddef>
#include <limits>
#include <memory>

namespace CpuBackend
{
	// Window radii are int here even though the script command passes doubles
	// (matches cNLMeans in CudaNLMeans.cuh)
	template <class PixelTypeIn, class PixelTypeOut>
	void cNLMeans(ImageView<PixelTypeIn> imageIn, ImageView<PixelTypeOut> imageOut, double h, int searchWindowRadius, int nhoodRadius, int device = -1)
	{
		(void)device;

		const PixelTypeOut MIN_VAL = std::numeric_limits<PixelTypeOut>::lowest();
		const PixelTypeOut MAX_VAL = std::numeric_limits<PixelTypeOut>::max();

		const ImageDimensions inDims = imageIn.getDims();
		const ImageDimensions outDims = imageOut.getDims();
		const Vec<std::size_t> spatialDims = inDims.dims;
		const std::ptrdiff_t sliceSize = static_cast<std::ptrdiff_t>(spatialDims.product());

		if (imageIn.getNumElements() == 0)
			return;

		// The patch is an all-ones cube; a null kernel pointer is an all-ones
		// kernel, so nothing is allocated for it
		const HostKernelAccessor patchKern(nullptr, Vec<std::size_t>(1 + 2 * nhoodRadius));

		// The filter runs on the input cast to PixelTypeOut, and the patch
		// means and variances are stored in PixelTypeOut (clamped, and
		// truncated for the integer types), like the CUDA device buffers.
		// (unique_ptr rather than std::vector: std::vector<bool> is bit-packed)
		std::unique_ptr<PixelTypeOut[]> inBuffer(new PixelTypeOut[sliceSize]);
		std::unique_ptr<PixelTypeOut[]> meanBuffer(new PixelTypeOut[sliceSize]);
		std::unique_ptr<PixelTypeOut[]> varBuffer(new PixelTypeOut[sliceSize]);

		// Each (frame, channel) is filtered as an independent 3D volume
		for (unsigned int frame = 0; frame < inDims.frame; ++frame)
		{
			for (unsigned int chan = 0; chan < inDims.chan; ++chan)
			{
				const ImageDimensions sliceCoord(Vec<std::size_t>(0), chan, frame);
				const PixelTypeIn* inSlice = imageIn.getConstPtr() + inDims.linearAddressAt(sliceCoord);
				PixelTypeOut* outSlice = imageOut.getPtr() + outDims.linearAddressAt(sliceCoord);

				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					inBuffer[i] = static_cast<PixelTypeOut>(inSlice[i]);

				const HostImageAccessor<PixelTypeOut> inImage(inBuffer.get(), spatialDims);
				PixelTypeOut* meanPtr = meanBuffer.get();
				PixelTypeOut* varPtr = varBuffer.get();

				// Stage 1: mean and variance of the patch around every voxel
				// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
				#pragma omp parallel for
#endif
				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
				{
					const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));
					const double mu = evalMeanPixel(inImage, patchKern, coord);
					const double var = evalVariancePixel(inImage, patchKern, coord, mu);
					meanPtr[i] = hydraClampCast<PixelTypeOut>(mu, MIN_VAL, MAX_VAL);
					varPtr[i] = hydraClampCast<PixelTypeOut>(var, MIN_VAL, MAX_VAL);
				}

				const HostImageAccessor<PixelTypeOut> meanImage(meanPtr, spatialDims);
				const HostImageAccessor<PixelTypeOut> varImage(varPtr, spatialDims);

				// Stage 2: weighted average over the search window. The result
				// goes straight to the output, so every voxel reads the patch
				// means of stage 1 (the CUDA kernel overwrites the mean buffer
				// while other threads may still be reading it).
#ifdef _OPENMP
				#pragma omp parallel for
#endif
				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
				{
					const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));
					outSlice[i] = evalNLMeansMvPixel<PixelTypeOut>(inImage, meanImage, varImage, coord, h, searchWindowRadius, MIN_VAL, MAX_VAL);
				}
			}
		}
	}
}
