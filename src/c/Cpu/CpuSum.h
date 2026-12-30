#pragma once
// CPU driver for Sum; same name and signature as the CUDA host driver in
// Cuda/CudaSum.cuh.
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/ImageView.h"

#include <cstddef>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace CpuBackend
{
	// Template order is <OutType, PixelTypeIn> (matches cSum in CudaSum.cuh)
	template <class OutType, class PixelTypeIn>
	void cSum(ImageView<PixelTypeIn> imageIn, OutType& outVal, int device = -1)
	{
		(void)device;

		outVal = 0;

		const std::ptrdiff_t numElements = static_cast<std::ptrdiff_t>(imageIn.getNumElements());
		if (numElements == 0)
			return;

		const PixelTypeIn* imPtr = imageIn.getConstPtr();

		// One partial sum per thread, merged sequentially below. This avoids an
		// OpenMP reduction clause, which MSVC's OpenMP 2.0 restricts.
		int numThreads = 1;
#ifdef _OPENMP
		numThreads = omp_get_max_threads();
#endif
		std::vector<OutType> sums(numThreads, static_cast<OutType>(0));

#ifdef _OPENMP
		#pragma omp parallel num_threads(numThreads)
#endif
		{
			int threadIdx = 0;
#ifdef _OPENMP
			threadIdx = omp_get_thread_num();
#endif
			OutType localSum = 0;

			// Signed index: MSVC's OpenMP 2.0 requires it
#ifdef _OPENMP
			#pragma omp for nowait
#endif
			for (std::ptrdiff_t i = 0; i < numElements; ++i)
				localSum += static_cast<OutType>(imPtr[i]);

			sums[threadIdx] = localSum;
		}

		for (int i = 0; i < numThreads; ++i)
			outVal += sums[i];
	}
}
