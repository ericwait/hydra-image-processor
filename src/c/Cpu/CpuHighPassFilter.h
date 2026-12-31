#pragma once
// CPU driver for HighPassFilter; same name and signature as the CUDA host
// driver in Cuda/CudaHighPassFilter.cuh. Like the CUDA driver it blurs the
// input with one separable Gaussian (x, y, z MultiplySum passes on float
// buffers) and subtracts the blurred image from the original, keeping only
// the non-negative part. The kernels come from Cuda/KernelGenerators.h and
// the per-pixel math is shared through Common/MultiplySumKernel.h and
// Common/ElementWiseDifferenceKernel.h.
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/ImageDimensions.cuh"
#include "Cuda/ImageSample.h"
#include "Cuda/ImageView.h"
#include "Cuda/KernelGenerators.h"
#include "Cuda/Vec.h"

#include "Common/ElementWiseDifferenceKernel.h"
#include "Common/MultiplySumKernel.h"

#include <cstddef>
#include <limits>
#include <memory>
#include <utility>

namespace CpuBackend
{
	template <class PixelTypeIn, class PixelTypeOut>
	void cHighPassFilter(ImageView<PixelTypeIn> imageIn, ImageView<PixelTypeOut> imageOut, Vec<double> sigmas, int device = -1)
	{
		(void)device;

		// All passes run in float, whatever the image types (matches CUDA)
		const float MIN_VAL = std::numeric_limits<float>::lowest();
		const float MAX_VAL = std::numeric_limits<float>::max();

		const ImageDimensions inDims = imageIn.getDims();
		const ImageDimensions outDims = imageOut.getDims();
		const Vec<std::size_t> spatialDims = inDims.dims;
		const std::ptrdiff_t sliceSize = static_cast<std::ptrdiff_t>(spatialDims.product());

		if (imageIn.getNumElements() == 0)
			return;

		// The three 1D kernels are stored back to back: x, then y, then z
		Vec<std::size_t> kernDims(0);
		const std::unique_ptr<float[]> hostKernels(createGaussianKernel(sigmas, kernDims));

		const HostKernelAccessor kernels[3] = {
			HostKernelAccessor(hostKernels.get(), Vec<std::size_t>(kernDims.x, 1, 1)),
			HostKernelAccessor(hostKernels.get() + kernDims.x, Vec<std::size_t>(1, kernDims.y, 1)),
			HostKernelAccessor(hostKernels.get() + kernDims.x + kernDims.y, Vec<std::size_t>(1, 1, kernDims.z))
		};

		std::unique_ptr<float[]> bufferA(new float[sliceSize]);
		std::unique_ptr<float[]> bufferB(new float[sliceSize]);

		// Each (frame, channel) is filtered as an independent 3D volume
		for (unsigned int frame = 0; frame < inDims.frame; ++frame)
		{
			for (unsigned int chan = 0; chan < inDims.chan; ++chan)
			{
				const ImageDimensions sliceCoord(Vec<std::size_t>(0), chan, frame);
				const PixelTypeIn* inSlice = imageIn.getConstPtr() + inDims.linearAddressAt(sliceCoord);
				PixelTypeOut* outSlice = imageOut.getPtr() + outDims.linearAddressAt(sliceCoord);

				float* curBuffer = bufferA.get();
				float* nextBuffer = bufferB.get();

				// The input is cast to float before the first pass
				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					curBuffer[i] = static_cast<float>(inSlice[i]);

				// Blur the input. Separable passes: x, then y, then z
				for (int axis = 0; axis < 3; ++axis)
				{
					const HostImageAccessor<float> curImage(curBuffer, spatialDims);
					const HostKernelAccessor& kern = kernels[axis];

					// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
					#pragma omp parallel for
#endif
					for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					{
						const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));
						nextBuffer[i] = evalMultiplySumPixel<float>(curImage, kern, coord, MIN_VAL, MAX_VAL, true);
					}

					std::swap(curBuffer, nextBuffer);
				}

				// Subtract the blurred image from the original (cast to float
				// again, like the second CUDA sendROI). The float difference
				// saturates at 0 from below, so only the part of the image
				// brighter than its surroundings survives. The result is then
				// cast (not clamped) to the output type, like the CUDA host
				// readback.
				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
				{
					const float diff = evalElementWiseDifferencePixel<float>(static_cast<float>(inSlice[i]), curBuffer[i], 0.0f, MAX_VAL);
					outSlice[i] = static_cast<PixelTypeOut>(diff);
				}
			}
		}
	}
}
