#pragma once
// CPU driver for GetMinMax; same name and signature as the CUDA host driver
// in Cuda/CudaGetMinMax.cuh.
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/ImageView.h"

#include <cstddef>
#include <limits>
#include <memory>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace CpuBackend
{
	template <class PixelType>
	void cGetMinMax(ImageView<PixelType> imageIn, PixelType& minVal, PixelType& maxVal, int device = -1)
	{
		(void)device;

		minVal = std::numeric_limits<PixelType>::max();
		maxVal = std::numeric_limits<PixelType>::lowest();

		const std::ptrdiff_t numElements = static_cast<std::ptrdiff_t>(imageIn.getNumElements());
		if (numElements == 0)
			return;

		const PixelType* imPtr = imageIn.getConstPtr();

		// One min/max pair per thread, merged sequentially below (MSVC's
		// OpenMP 2.0 has no min/max reductions).
		// (unique_ptr rather than std::vector: std::vector<bool> is bit-packed,
		// so threads writing neighboring elements would race)
		int numThreads = 1;
#ifdef _OPENMP
		numThreads = omp_get_max_threads();
#endif
		std::unique_ptr<PixelType[]> mins(new PixelType[numThreads]);
		std::unique_ptr<PixelType[]> maxs(new PixelType[numThreads]);
		for (int i = 0; i < numThreads; ++i)
		{
			mins[i] = minVal;
			maxs[i] = maxVal;
		}

#ifdef _OPENMP
		#pragma omp parallel num_threads(numThreads)
#endif
		{
			int threadIdx = 0;
#ifdef _OPENMP
			threadIdx = omp_get_thread_num();
#endif
			PixelType localMin = std::numeric_limits<PixelType>::max();
			PixelType localMax = std::numeric_limits<PixelType>::lowest();

			// Signed index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
			#pragma omp for nowait
#endif
			for (std::ptrdiff_t i = 0; i < numElements; ++i)
			{
				if (localMin > imPtr[i])
					localMin = imPtr[i];
				if (localMax < imPtr[i])
					localMax = imPtr[i];
			}

			mins[threadIdx] = localMin;
			maxs[threadIdx] = localMax;
		}

		for (int i = 0; i < numThreads; ++i)
		{
			if (minVal > mins[i])
				minVal = mins[i];
			if (maxVal < maxs[i])
				maxVal = maxs[i];
		}
	}
}
