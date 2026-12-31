#pragma once
// CPU driver for LoG (Laplacian of Gaussian); same name and signature as the
// CUDA host driver in Cuda/CudaLoG.cuh. Like the CUDA driver it works on
// float buffers and sums one separable term per axis with a non-zero sigma:
// the 1D LoG kernel along that axis (bias-corrected MultiplySum, normalized
// by the matching Gaussian) and the 1D Gaussian along every other axis with a
// non-zero sigma. The kernels come from Cuda/KernelGenerators.h and the
// per-pixel math is shared through Common/MultiplySumKernel.h and
// Common/AddTwoImagesKernel.h.
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/ImageDimensions.cuh"
#include "Cuda/ImageSample.h"
#include "Cuda/ImageView.h"
#include "Cuda/KernelGenerators.h"
#include "Cuda/Vec.h"

#include "Common/AddTwoImagesKernel.h"
#include "Common/MultiplySumKernel.h"

#include <cstddef>
#include <limits>
#include <memory>
#include <utility>

namespace CpuBackend
{
	// Output is always float
	template <class PixelTypeIn>
	void cLoG(ImageView<PixelTypeIn> imageIn, ImageView<float> imageOut, Vec<double> sigmas, int device = -1)
	{
		(void)device;

		const float MIN_VAL = std::numeric_limits<float>::lowest();
		const float MAX_VAL = std::numeric_limits<float>::max();

		const ImageDimensions inDims = imageIn.getDims();
		const ImageDimensions outDims = imageOut.getDims();
		const Vec<std::size_t> spatialDims = inDims.dims;
		const std::ptrdiff_t sliceSize = static_cast<std::ptrdiff_t>(spatialDims.product());

		if (imageIn.getNumElements() == 0)
			return;

		// Six 1D kernels stored back to back: the LoG kernels for x, y, z,
		// then (logStride further on) the Gaussian kernels for x, y, z
		Vec<std::size_t> kernelDims(0);
		const std::unique_ptr<float[]> hostKernels(createLoG_GausKernels(sigmas, kernelDims));
		const std::size_t logStride = kernelDims.sum();

		const HostKernelAccessor logKernels[3] = {
			HostKernelAccessor(hostKernels.get(), Vec<std::size_t>(kernelDims.x, 1, 1)),
			HostKernelAccessor(hostKernels.get() + kernelDims.x, Vec<std::size_t>(1, kernelDims.y, 1)),
			HostKernelAccessor(hostKernels.get() + kernelDims.x + kernelDims.y, Vec<std::size_t>(1, 1, kernelDims.z))
		};

		const HostKernelAccessor gausKernels[3] = {
			HostKernelAccessor(hostKernels.get() + logStride, Vec<std::size_t>(kernelDims.x, 1, 1)),
			HostKernelAccessor(hostKernels.get() + logStride + kernelDims.x, Vec<std::size_t>(1, kernelDims.y, 1)),
			HostKernelAccessor(hostKernels.get() + logStride + kernelDims.x + kernelDims.y, Vec<std::size_t>(1, 1, kernelDims.z))
		};

		std::unique_ptr<float[]> bufferA(new float[sliceSize]);
		std::unique_ptr<float[]> bufferB(new float[sliceSize]);
		std::unique_ptr<float[]> accumBuffer(new float[sliceSize]);

		// Each (frame, channel) is filtered as an independent 3D volume
		for (unsigned int frame = 0; frame < inDims.frame; ++frame)
		{
			for (unsigned int chan = 0; chan < inDims.chan; ++chan)
			{
				const ImageDimensions sliceCoord(Vec<std::size_t>(0), chan, frame);
				const PixelTypeIn* inSlice = imageIn.getConstPtr() + inDims.linearAddressAt(sliceCoord);
				float* outSlice = imageOut.getPtr() + outDims.linearAddressAt(sliceCoord);

				// The per-axis terms are summed into a zeroed scratch image, so
				// all-zero sigmas return zeros (matches CUDA)
				float* accum = accumBuffer.get();
				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					accum[i] = 0.0f;

				for (int logAxis = 0; logAxis < 3; ++logAxis)
				{
					if (sigmas.e[logAxis] == 0)
						continue;

					float* curBuffer = bufferA.get();
					float* nextBuffer = bufferB.get();

					// Every term starts over from the input cast to float
					for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
						curBuffer[i] = static_cast<float>(inSlice[i]);

					// Passes run in x, y, z order whichever axis carries the
					// LoG kernel; axes with a zero sigma are skipped
					for (int axis = 0; axis < 3; ++axis)
					{
						if (sigmas.e[axis] == 0)
							continue;

						const HostImageAccessor<float> curImage(curBuffer, spatialDims);
						const HostKernelAccessor& logKern = logKernels[axis];
						const HostKernelAccessor& gausKern = gausKernels[axis];
						const bool isLoGAxis = (axis == logAxis);

						// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
						#pragma omp parallel for
#endif
						for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
						{
							const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));

							// LoG pass: bias-corrected and normalized by the
							// Gaussian of the same axis. Otherwise a plain
							// Gaussian smoothing pass.
							if (isLoGAxis)
								nextBuffer[i] = evalMultiplySumBiasPixel<float>(curImage, logKern, gausKern, true, coord, MIN_VAL, MAX_VAL, true);
							else
								nextBuffer[i] = evalMultiplySumPixel<float>(curImage, gausKern, coord, MIN_VAL, MAX_VAL, true);
						}

						std::swap(curBuffer, nextBuffer);
					}

					// Add this axis' term to the running sum (in place)
					const HostImageAccessor<float> termImage(curBuffer, spatialDims);
					const HostImageAccessor<float> accumImage(accum, spatialDims);

#ifdef _OPENMP
					#pragma omp parallel for
#endif
					for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					{
						const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));
						accum[i] = evalAddTwoImagesPixel<float>(termImage, accumImage, coord, MIN_VAL, MAX_VAL);
					}
				}

				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					outSlice[i] = accum[i];
			}
		}
	}
}
