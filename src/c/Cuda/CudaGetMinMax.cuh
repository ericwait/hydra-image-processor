#pragma once

#include "CudaImageContainer.cuh" 
#include "Vec.h" 

#include <algorithm>
#include <cmath>

template <class PixelType>
__global__ void cudaGetMinMax(PixelType* arrayIn, PixelType* minsOut, PixelType* maxsOut, std::size_t n, PixelType minVal, PixelType maxVal)
{
	extern __shared__ unsigned char sharedMem[];
	PixelType* mins = (PixelType*)sharedMem;
	PixelType* maxs = mins + blockDim.x;

	std::size_t i = threadIdx.x + blockIdx.x*blockDim.x;
	std::size_t imStride = blockDim.x*gridDim.x;

	if (i<n)
	{
		mins[threadIdx.x] = arrayIn[i];
		maxs[threadIdx.x] = arrayIn[i];

		while (i + imStride<n)
		{
			i += imStride;

			if (mins[threadIdx.x] > arrayIn[i])
				mins[threadIdx.x] = arrayIn[i];
			if (maxs[threadIdx.x] < arrayIn[i])
				maxs[threadIdx.x] = arrayIn[i];
		}
	}
	else
	{
		mins[threadIdx.x] = maxVal;
		maxs[threadIdx.x] = minVal;
	}

	__syncthreads();


	for (int localStride = blockDim.x / 2; localStride>0; localStride /= 2)
	{
		if (threadIdx.x<localStride)
		{
			if (mins[threadIdx.x] > mins[threadIdx.x + localStride])
				mins[threadIdx.x] = mins[threadIdx.x + localStride];
			if (maxs[threadIdx.x] < maxs[threadIdx.x + localStride])
				maxs[threadIdx.x] = maxs[threadIdx.x + localStride];
		}

		__syncthreads();
	}

	if (threadIdx.x == 0)
	{
		minsOut[blockIdx.x] = mins[0];
		maxsOut[blockIdx.x] = maxs[0];
	}
	__syncthreads();
}

template <typename PixelType>
class MinMaxMem
{
public:
	MinMaxMem()
	{
		initMin = std::numeric_limits<PixelType>::lowest();
		initMax = std::numeric_limits<PixelType>::max();

		deviceMins = NULL;
		deviceMaxs = NULL;
		hostMins = NULL;
		hostMaxs = NULL;

		maxThreads = 0;
		maxBlocks = 0;
	}

	~MinMaxMem()
	{
		HANDLE_ERROR(cudaFree(deviceMins));
		HANDLE_ERROR(cudaFree(deviceMaxs));

		delete[] hostMins;
		delete[] hostMaxs;
	}

	void memalloc(std::size_t numValsPerChunk, int& threads, int& blocks)
	{
		maxThreads = getKernelMaxThreads(cudaGetMinMax<PixelType>);

		// The kernel's tree reduction halves the stride each pass, so the block
		// size must be a power of 2 or elements are silently dropped.
		int pow2 = 1;
		while (pow2 * 2 <= maxThreads)
			pow2 *= 2;
		maxThreads = pow2;

		maxBlocks = std::max(1, (int)std::ceil((double)numValsPerChunk / ((double)maxThreads * 2.0)));

		HANDLE_ERROR(cudaMalloc((void**)&deviceMins, sizeof(PixelType)*maxBlocks));
		HANDLE_ERROR(cudaMalloc((void**)&deviceMaxs, sizeof(PixelType)*maxBlocks));

		hostMins = new PixelType[maxBlocks];
		hostMaxs = new PixelType[maxBlocks];

		threads = maxThreads;
		blocks = maxBlocks;
	}

	void retrieve(PixelType& minVal, PixelType& maxVal, int numBlocks = -1)
	{
		// Only the first numBlocks slots were written by the last kernel launch.
		if (numBlocks < 0)
			numBlocks = maxBlocks;

		HANDLE_ERROR(cudaMemcpy(hostMins, deviceMins, sizeof(PixelType)*numBlocks, cudaMemcpyDeviceToHost));
		HANDLE_ERROR(cudaMemcpy(hostMaxs, deviceMaxs, sizeof(PixelType)*numBlocks, cudaMemcpyDeviceToHost));

		for (int i = 0; i < numBlocks; ++i)
		{
			if (minVal > hostMins[i])
				minVal = hostMins[i];
			if (maxVal < hostMaxs[i])
				maxVal = hostMaxs[i];
		}
	}

	PixelType initMin;
	PixelType initMax;
	PixelType* deviceMins;
	PixelType* deviceMaxs;
	PixelType* hostMins;
	PixelType* hostMaxs;

	int maxThreads;
	int maxBlocks;
};

template <class PixelType>
void cGetMinMax(CudaImageContainer<PixelType>* cudaImage, PixelType& minVal, PixelType& maxVal)
{
	minVal = std::numeric_limits<PixelType>::max();
	maxVal = std::numeric_limits<PixelType>::lowest();

	std::size_t numValsPerChunk = cudaImage->getDims().product();
	if (numValsPerChunk == 0)
		return;

	int threads, blocks;

	MinMaxMem<PixelType> minMaxMem;
	minMaxMem.memalloc(numValsPerChunk, threads, blocks);

	std::size_t sharedMemSize = sizeof(PixelType)*threads * 2;
	cudaGetMinMax<<<blocks, threads, sharedMemSize>>>(cudaImage->getImagePointer(), minMaxMem.deviceMins, minMaxMem.deviceMaxs, numValsPerChunk, minMaxMem.initMin, minMaxMem.initMax);
	DEBUG_KERNEL_CHECK();

	minMaxMem.retrieve(minVal, maxVal, blocks);
}

template <class PixelType>
void cGetMinMax(ImageView<PixelType> imageIn, PixelType& minVal, PixelType& maxVal, int device = -1)
{
	int targetDevice = (device < 0) ? 0 : device;
	HANDLE_ERROR(cudaSetDevice(targetDevice));

	minVal = std::numeric_limits<PixelType>::max();
	maxVal = std::numeric_limits<PixelType>::lowest();

	std::size_t numValues = imageIn.getNumElements();
	if (numValues == 0)
		return;

	PixelType* deviceBuffer = NULL;
	MinMaxMem<PixelType> minMaxMem;

	std::size_t availMem, total;
	HANDLE_ERROR(cudaMemGetInfo(&availMem, &total));

	std::size_t numValsPerChunk = MIN(numValues, (std::size_t)((availMem*MAX_MEM_AVAIL) / sizeof(PixelType)));
	int threads, maxBlocks;
	minMaxMem.memalloc(numValsPerChunk, threads, maxBlocks);
	HANDLE_ERROR(cudaMalloc((void**)&deviceBuffer, sizeof(PixelType)*numValsPerChunk));

	for (std::size_t startIdx = 0; startIdx < numValues; startIdx += numValsPerChunk)
	{
		std::size_t curNumVals = MIN(numValsPerChunk, numValues - startIdx);

		HANDLE_ERROR(cudaMemcpy(deviceBuffer, imageIn.getConstPtr() + startIdx, sizeof(PixelType)*curNumVals, cudaMemcpyHostToDevice));

		int blocks = std::min(maxBlocks, std::max(1, (int)std::ceil((double)curNumVals / ((double)threads * 2.0))));
		std::size_t sharedMemSize = sizeof(PixelType)*threads * 2;

		cudaGetMinMax<<<blocks, threads, sharedMemSize>>>(deviceBuffer, minMaxMem.deviceMins, minMaxMem.deviceMaxs, curNumVals, minMaxMem.initMin, minMaxMem.initMax);
		DEBUG_KERNEL_CHECK();

		minMaxMem.retrieve(minVal, maxVal, blocks);
	}

	HANDLE_ERROR(cudaFree(deviceBuffer));
}
