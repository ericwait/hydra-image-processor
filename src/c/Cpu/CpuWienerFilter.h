#pragma once
// CPU driver for WienerFilter; same name and signature as the CUDA host
// driver in Cuda/CudaWienerFilter.cuh, and the same per-pixel math (shared
// through Common/WienerFilterKernel.h and Common/MeanAndVarianceKernel.h).
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/Defines.h"
#include "Cuda/ImageDimensions.cuh"
#include "Cuda/ImageSample.h"
#include "Cuda/ImageView.h"
#include "Cuda/Vec.h"

#include "Common/MeanAndVarianceKernel.h"
#include "Common/WienerFilterKernel.h"
#include "Cpu/CpuGetMinMax.h"

#include <cstddef>
#include <limits>
#include <memory>

namespace CpuBackend
{
	// A noiseVariance of exactly -1.0 asks for the noise variance to be
	// estimated from each volume (see below).
	template <class PixelTypeIn, class PixelTypeOut>
	void cWienerFilter(ImageView<PixelTypeIn> imageIn, ImageView<PixelTypeOut> imageOut, ImageView<float> kernel, double noiseVariance = -1.0, int device = -1)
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

		// A null kernel pointer is an all-ones kernel (matches Kernel::load)
		const HostKernelAccessor kern(kernel.getConstPtr(), kernel.getSpatialDims());

		const bool estimateNoise = (noiseVariance == -1.0);

		// The filter runs on the input cast to PixelTypeOut, like the CUDA
		// device buffers.
		// (unique_ptr rather than std::vector: std::vector<bool> is bit-packed)
		std::unique_ptr<PixelTypeOut[]> inBuffer(new PixelTypeOut[sliceSize]);
		std::unique_ptr<PixelTypeOut[]> varBuffer;
		if (estimateNoise)
			varBuffer.reset(new PixelTypeOut[sliceSize]);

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

				double lclNoiseVar = noiseVariance;
				if (estimateNoise)
				{
					// The noise variance is the mean of the local variances
					// (as stored in PixelTypeOut: clamped, and truncated for
					// the integer types) scaled by the square of the volume's
					// maximum. This matches the CUDA driver.
					PixelTypeOut* varPtr = varBuffer.get();

					// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
					#pragma omp parallel for
#endif
					for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					{
						const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));
						const double mu = evalMeanPixel(inImage, kern, coord);
						const double var = evalVariancePixel(inImage, kern, coord, mu);
						varPtr[i] = hydraClampCast<PixelTypeOut>(var, MIN_VAL, MAX_VAL);
					}

					// Sequential so the double sum does not depend on the
					// thread count
					double sum = 0.0;
					for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
						sum += static_cast<double>(varPtr[i]);

					lclNoiseVar = sum / static_cast<double>(sliceSize);

					// Qualified: argument-dependent lookup would also find the
					// CUDA driver of the same name in the dual build
					PixelTypeOut minVal = MAX_VAL;
					PixelTypeOut maxVal = MIN_VAL;
					CpuBackend::cGetMinMax(ImageView<PixelTypeOut>(inBuffer.get(), spatialDims), minVal, maxVal);

					lclNoiseVar *= SQR(static_cast<double>(maxVal));
				}

				// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
				#pragma omp parallel for
#endif
				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
				{
					const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));
					outSlice[i] = evalWienerFilterPixel<PixelTypeOut>(inImage, kern, coord, lclNoiseVar, MIN_VAL, MAX_VAL);
				}
			}
		}
	}
}
