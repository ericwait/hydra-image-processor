#pragma once
#include "CudaImageContainer.cuh"
#include "CudaDeviceImages.cuh"
#include "CudaUtilities.h"
#include "CudaDeviceInfo.h"
#include "Kernel.cuh"
#include "KernelIterator.cuh"
#include "ImageDimensions.cuh"
#include "ImageChunk.h"
#include "Defines.h"
#include "Vec.h"

#include "Common/MedianFilterKernel.h"

#include <cuda_runtime.h>
#include <limits>
#include <omp.h>
#include <cstring>

template <class PixelTypeIn, class PixelTypeOut>
__global__ void cudaMedianFilter(CudaImageContainer<PixelTypeIn> imageIn, CudaImageContainer<PixelTypeOut> imageOut, Kernel constKernelMem, PixelTypeOut minValue, PixelTypeOut maxValue)
{
	extern __shared__ unsigned char valsShared[];
	PixelTypeIn* vals = (PixelTypeIn*)valsShared;

	Vec<std::size_t> threadCoordinate;
	GetThreadBlockCoordinate(threadCoordinate);

	if (threadCoordinate < imageIn.getDims())
	{
		Vec<std::size_t> blockDimVec(blockDim.x, blockDim.y, blockDim.z);
		std::size_t linearThreadIdx = blockDimVec.linearAddressAt(Vec<std::size_t>(threadIdx.x, threadIdx.y, threadIdx.z));
		int sharedMemOffset = linearThreadIdx*constKernelMem.getDims().product();

		// Math shared with the CPU backend (Common/MedianFilterKernel.h);
		// each thread gets its own slice of the block's shared memory
		imageOut(threadCoordinate) = evalMedianFilterPixel<PixelTypeOut>(imageIn, constKernelMem, threadCoordinate, vals + sharedMemOffset, minValue, maxValue);
	}
}


template <class PixelTypeIn, class PixelTypeOut>
void cMedianFilter(ImageView<PixelTypeIn> imageIn, ImageView<PixelTypeOut> imageOut, ImageView<float> kernel, int numIterations = 1, int device = -1)
{
	const PixelTypeOut MIN_VAL = std::numeric_limits<PixelTypeOut>::lowest();
	const PixelTypeOut MAX_VAL = std::numeric_limits<PixelTypeOut>::max();
	const int NUM_BUFF_NEEDED = 2;

	if (kernel.getSpatialDims()==Vec<std::size_t>(1))
	{
		if (std::is_same<PixelTypeIn, PixelTypeOut>::value)
		{
			std::memcpy(imageOut.getPtr(), imageIn.getPtr(), sizeof(PixelTypeOut)*imageOut.getNumElements());
		}
		else
		{
			PixelTypeOut* outPtr = imageOut.getPtr();
			PixelTypeIn* inPtr = imageIn.getPtr();
			for (std::size_t i = 0; i < imageOut.getNumElements(); ++i)
			{
				outPtr[i] = (PixelTypeOut)inPtr[i];
			}
		}
		return;
	}

	CudaDevices cudaDevs(cudaMedianFilter<PixelTypeIn, PixelTypeOut>, device);

	std::size_t sizeOfsharedMem = kernel.getNumElements() * sizeof(PixelTypeIn);
	std::size_t numThreads = (std::size_t)floor((double)cudaDevs.getMinSharedMem() / (double)sizeOfsharedMem);
	
	if (numThreads < 32) // TODO: Use global memory
		throw std::runtime_error("Median neighborhood is too large to fit in shared memory on the GPU");

	numThreads = MIN(numThreads, cudaDevs.getMaxThreadsPerBlock());
	cudaDevs.setMaxThreadsPerBlock(numThreads);

	std::size_t maxTypeSize = MAX(sizeof(PixelTypeIn), sizeof(PixelTypeOut));
	std::vector<ImageChunk> chunks = calculateBuffers(imageIn.getDims(), NUM_BUFF_NEEDED, cudaDevs, maxTypeSize,kernel.getSpatialDims());

	Vec<std::size_t> maxDeviceDims;
	setMaxDeviceDims(chunks, maxDeviceDims);

	omp_set_num_threads(MIN(chunks.size(), cudaDevs.getNumDevices()));
	#pragma omp parallel default(shared)
	{
		const int CUDA_IDX = omp_get_thread_num();
		const int N_THREADS = omp_get_num_threads();
		const int CUR_DEVICE = cudaDevs.getDeviceIdx(CUDA_IDX);

		CudaDeviceImages<PixelTypeOut> deviceImages(NUM_BUFF_NEEDED, maxDeviceDims, CUR_DEVICE);
		Kernel constKernelMem(kernel, CUR_DEVICE);

		for (int i = CUDA_IDX; i < chunks.size(); i += N_THREADS)
		{
			if (!chunks[i].sendROI(imageIn, deviceImages.getCurBuffer()))
				throw std::runtime_error("Error sending ROI to device!");

			deviceImages.setAllDims(chunks[i].getFullChunkSize());

			std::size_t sharedMemorysize = kernel.getNumElements() * sizeof(PixelTypeIn) * chunks[i].threads.x * chunks[i].threads.y * chunks[i].threads.z;

			for (int j = 0; j < numIterations; ++j)
			{
				cudaMedianFilter<<<chunks[i].blocks, chunks[i].threads,sharedMemorysize>>>(*(deviceImages.getCurBuffer()),
					*(deviceImages.getNextBuffer()), constKernelMem, MIN_VAL, MAX_VAL);
				deviceImages.incrementBuffer();
			}
			chunks[i].retriveROI(imageOut, deviceImages.getCurBuffer());
		}

		constKernelMem.clean();
	}
}
