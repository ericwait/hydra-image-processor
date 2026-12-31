#pragma once
// CPU driver for MedianFilter; same name and signature as the CUDA host
// driver in Cuda/CudaMedianFilter.cuh, and the same per-pixel math (shared
// through Common/MedianFilterKernel.h).
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/ImageDimensions.cuh"
#include "Cuda/ImageSample.h"
#include "Cuda/ImageView.h"
#include "Cuda/Vec.h"

#include "Common/MedianFilterKernel.h"

#include <cstddef>
#include <limits>
#include <memory>
#include <utility>

namespace CpuBackend
{
	template <class PixelTypeIn, class PixelTypeOut>
	void cMedianFilter(ImageView<PixelTypeIn> imageIn, ImageView<PixelTypeOut> imageOut, ImageView<float> kernel, int numIterations = 1, int device = -1)
	{
		(void)device;

		const PixelTypeOut MIN_VAL = std::numeric_limits<PixelTypeOut>::lowest();
		const PixelTypeOut MAX_VAL = std::numeric_limits<PixelTypeOut>::max();

		if (imageIn.getNumElements() == 0)
			return;

		// A single-voxel neighborhood is its own median: return the input cast
		// to the output type, whatever numIterations is (matches CUDA)
		if (kernel.getSpatialDims() == Vec<std::size_t>(1))
		{
			const std::ptrdiff_t numElements = static_cast<std::ptrdiff_t>(imageOut.getNumElements());
			const PixelTypeIn* inPtr = imageIn.getConstPtr();
			PixelTypeOut* outPtr = imageOut.getPtr();

			for (std::ptrdiff_t i = 0; i < numElements; ++i)
				outPtr[i] = static_cast<PixelTypeOut>(inPtr[i]);

			return;
		}

		const ImageDimensions inDims = imageIn.getDims();
		const ImageDimensions outDims = imageOut.getDims();
		const Vec<std::size_t> spatialDims = inDims.dims;
		const std::ptrdiff_t sliceSize = static_cast<std::ptrdiff_t>(spatialDims.product());

		// A null kernel pointer is an all-ones kernel (matches Kernel::load)
		const HostKernelAccessor kern(kernel.getConstPtr(), kernel.getSpatialDims());
		const std::size_t kernelVolume = kernel.getSpatialDims().product();

		// Ping-pong buffers hold PixelTypeOut, like the CUDA device buffers.
		// (unique_ptr rather than std::vector: std::vector<bool> is bit-packed)
		std::unique_ptr<PixelTypeOut[]> bufferA;
		std::unique_ptr<PixelTypeOut[]> bufferB;
		if (numIterations > 0)
		{
			bufferA.reset(new PixelTypeOut[sliceSize]);
			bufferB.reset(new PixelTypeOut[sliceSize]);
		}

		// Each (frame, channel) is filtered as an independent 3D volume
		for (unsigned int frame = 0; frame < inDims.frame; ++frame)
		{
			for (unsigned int chan = 0; chan < inDims.chan; ++chan)
			{
				const ImageDimensions sliceCoord(Vec<std::size_t>(0), chan, frame);
				const PixelTypeIn* inSlice = imageIn.getConstPtr() + inDims.linearAddressAt(sliceCoord);
				PixelTypeOut* outSlice = imageOut.getPtr() + outDims.linearAddressAt(sliceCoord);

				// With no iterations CUDA returns the input cast to the output
				// type (sendROI casts into the buffer, retriveROI writes it back)
				if (numIterations <= 0)
				{
					for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
						outSlice[i] = static_cast<PixelTypeOut>(inSlice[i]);

					continue;
				}

				PixelTypeOut* curBuffer = bufferA.get();
				PixelTypeOut* nextBuffer = bufferB.get();

				// The input is cast to the output type before the first pass
				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					curBuffer[i] = static_cast<PixelTypeOut>(inSlice[i]);

				for (int iter = 0; iter < numIterations; ++iter)
				{
					const HostImageAccessor<PixelTypeOut> curImage(curBuffer, spatialDims);

#ifdef _OPENMP
					#pragma omp parallel
#endif
					{
						// One neighborhood scratch buffer per thread (the CUDA
						// kernel gives each thread a slice of shared memory)
						std::unique_ptr<PixelTypeOut[]> scratch(new PixelTypeOut[kernelVolume]);

						// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
						#pragma omp for
#endif
						for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
						{
							const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));
							nextBuffer[i] = evalMedianFilterPixel<PixelTypeOut>(curImage, kern, coord, scratch.get(), MIN_VAL, MAX_VAL);
						}
					}

					std::swap(curBuffer, nextBuffer);
				}

				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					outSlice[i] = curBuffer[i];
			}
		}
	}
}
