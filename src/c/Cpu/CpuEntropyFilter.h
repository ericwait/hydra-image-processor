#pragma once
// CPU driver for EntropyFilter; same name and signature as the CUDA host
// driver in Cuda/CudaEntropyFilter.cuh, and the same per-pixel math (shared
// through Common/EntropyFilterKernel.h). The output is always float.
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/ImageDimensions.cuh"
#include "Cuda/ImageSample.h"
#include "Cuda/ImageView.h"
#include "Cuda/Vec.h"

#include "Common/EntropyFilterKernel.h"
#include "Cpu/CpuGetMinMax.h"

#include <cstddef>
#include <memory>

namespace CpuBackend
{
	template <class PixelTypeIn>
	void cEntropyFilter(ImageView<PixelTypeIn> imageIn, ImageView<float> imageOut, ImageView<float> kernel, int device = -1)
	{
		(void)device;

		const ImageDimensions inDims = imageIn.getDims();
		const ImageDimensions outDims = imageOut.getDims();
		const Vec<std::size_t> spatialDims = inDims.dims;
		const std::ptrdiff_t sliceSize = static_cast<std::ptrdiff_t>(spatialDims.product());

		if (imageIn.getNumElements() == 0)
			return;

		// A null kernel pointer is an all-ones kernel (matches Kernel::load)
		const HostKernelAccessor kern(kernel.getConstPtr(), kernel.getSpatialDims());

		// The filter runs on a float copy of the image, like the CUDA device
		// buffers (so the histogram range is float for every input type)
		std::unique_ptr<float[]> inBuffer(new float[sliceSize]);

		// Each (frame, channel) is filtered as an independent 3D volume
		for (unsigned int frame = 0; frame < inDims.frame; ++frame)
		{
			for (unsigned int chan = 0; chan < inDims.chan; ++chan)
			{
				const ImageDimensions sliceCoord(Vec<std::size_t>(0), chan, frame);
				const PixelTypeIn* inSlice = imageIn.getConstPtr() + inDims.linearAddressAt(sliceCoord);
				float* outSlice = imageOut.getPtr() + outDims.linearAddressAt(sliceCoord);

				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
					inBuffer[i] = static_cast<float>(inSlice[i]);

				// The histogram spans the range of this volume only (CUDA
				// takes the min/max of each device buffer).
				// Qualified: argument-dependent lookup would also find the
				// CUDA driver of the same name in the dual build.
				float minVal = 0.0f;
				float maxVal = 0.0f;
				CpuBackend::cGetMinMax(ImageView<float>(inBuffer.get(), spatialDims), minVal, maxVal);

				const HostImageAccessor<float> inImage(inBuffer.get(), spatialDims);

				// Signed flattened index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
				#pragma omp parallel for
#endif
				for (std::ptrdiff_t i = 0; i < sliceSize; ++i)
				{
					const Vec<std::size_t> coord = spatialDims.coordAddressOf(static_cast<std::size_t>(i));
					outSlice[i] = evalEntropyFilterPixel(inImage, kern, coord, minVal, maxVal);
				}
			}
		}
	}
}
