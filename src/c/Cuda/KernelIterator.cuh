#pragma once

#include "Defines.h"
#include "Vec.h"

#include <cstdint>
#include <climits>
#include <cfloat>

#ifdef __CUDACC__
#include <cuda_runtime.h>

__device__ void GetThreadBlockCoordinate(Vec<std::size_t>& coordinate);
#endif

// Header-only so the same iterator is shared by the CUDA kernels (nvcc) and
// the CPU backend (plain C++17, no CUDA toolkit).
class KernelIterator
{
public:
	HYDRA_HOST_DEVICE KernelIterator(Vec<std::size_t> inputPos, Vec<std::size_t> inputSize, Vec<std::size_t> kernelSize);
	HYDRA_HOST_DEVICE ~KernelIterator();

	HYDRA_HOST_DEVICE KernelIterator& operator++();
	HYDRA_HOST_DEVICE bool end() { return isEnd; }
	HYDRA_HOST_DEVICE void reset();
	HYDRA_HOST_DEVICE Vec<float> getImageCoordinate();
	HYDRA_HOST_DEVICE std::size_t getKernelIdx();
	HYDRA_HOST_DEVICE Vec<std::size_t> getKernelCoordinate() { return iterator; }

private:
	HYDRA_HOST_DEVICE KernelIterator() {}

	// This is the first coordinate that to be used in the image
	// If the coordinate is non-integer, then the image should be interpolated
	Vec<float> inputStartCoordinate;

	// This is the first index of the kernel to use
	Vec<std::size_t> kernelStartIdx;

	// This is the last index of the kernel to use (e.g. end+1 is out of bounds)
	Vec<std::size_t> kernelEndIdx;

	// This indicates the current position
	Vec<std::size_t> iterator;

	Vec<std::size_t> dims;

	bool isEnd;
};

HYDRA_HOST_DEVICE inline KernelIterator::KernelIterator(Vec<std::size_t> inputPos, Vec<std::size_t> inputSize, Vec<std::size_t> kernelSize)
{
	Vec<float> inputCoordinate(inputPos);

	// If kernel size is odd, this will be integer, else we will get a real number
	Vec<float> kernelHalfSize = (Vec<float>(kernelSize) - 1) / 2.0f;

	// This puts the first kernel position in the center of the voxel
	// i.e. 1 is the second voxel position but 1.5 is an interpolated position between the first and second positions
	inputStartCoordinate = inputCoordinate - kernelHalfSize;

	// The negative here will make the kernel start w/in if it went out of bounds
	// e.g. a -1 will start at the kernel's second position
	kernelStartIdx = Vec<std::intmax_t>::max(Vec<std::intmax_t>(0), Vec<std::intmax_t>(-inputStartCoordinate));

	// This should be the last place in the image that will be considered
	Vec<float> imageEndCoordinate = inputStartCoordinate + Vec<float>(kernelSize - 1);
	Vec<float> outOfBoundsAmount = imageEndCoordinate - Vec<float>(inputSize - 1);

	kernelEndIdx = kernelSize - Vec<std::size_t>(Vec<float>::max(1, outOfBoundsAmount + 1));

	iterator = kernelStartIdx;
	dims = kernelSize;
	isEnd = false;
}

HYDRA_HOST_DEVICE inline KernelIterator::~KernelIterator()
{
	isEnd = true;
	iterator = Vec<std::size_t>(ULLONG_MAX);
	inputStartCoordinate = Vec<float>(FLT_MAX_EXP);
	kernelStartIdx = Vec<std::size_t>(ULLONG_MAX);
	kernelEndIdx = Vec<std::size_t>(0);
}

HYDRA_HOST_DEVICE inline KernelIterator& KernelIterator::operator++()
{
	if (++iterator.x > kernelEndIdx.x)
	{
		iterator.x = kernelStartIdx.x;

		if (++iterator.y > kernelEndIdx.y)
		{
			iterator.y = kernelStartIdx.y;
			if (++iterator.z > kernelEndIdx.z)
			{
				iterator.z = kernelEndIdx.z;
				isEnd = true;
			}
		}
	}

	return *this;
}

HYDRA_HOST_DEVICE inline void KernelIterator::reset()
{
	isEnd = false;
	iterator = Vec<std::size_t>(0);
}

HYDRA_HOST_DEVICE inline Vec<float> KernelIterator::getImageCoordinate()
{
	return inputStartCoordinate + Vec<float>(iterator);
}

HYDRA_HOST_DEVICE inline std::size_t KernelIterator::getKernelIdx()
{
	std::size_t idx = dims.linearAddressAt(iterator);
	return idx;
}
