#pragma once

#include "Vec.h"
#include "ImageSample.h"

#include <string>
#include "CudaUtilities.h"
#include "CudaDeviceStats.h"

template <class PixelType>
class CudaImageContainer
{
public:
	__host__ __device__ ~CudaImageContainer()
	{
		defaults();
	}

	__host__ __device__ CudaImageContainer(const CudaImageContainer& other)
	{
		device = other.device;
		maxImageDims = other.maxImageDims;
		imageDims = other.imageDims;
		roiStarts = other.roiStarts;
		roiSizes = other.roiSizes;
		image = other.image;
	}

	const PixelType* getConstImagePointer() const {return image;}

	int getDeviceNumber() const {return device;}

	PixelType* getDeviceImagePointer() {return image;}

	__host__ __device__ PixelType* getImagePointer(){return image;}

	__device__ PixelType& operator()(const Vec<std::size_t> coordinate)
	{
        return accessValue(coordinate);
	}

	// __host__ __device__ (with the const accessValue/getIdx it uses) so the
	// HYDRA_HOST_DEVICE sampleImageTrilinear template can call it under nvcc.
	__host__ __device__ const PixelType& operator()( Vec<std::size_t> coordinate) const
	{
        return accessValue(coordinate);
	}

	// __host__ __device__ so the shared HYDRA_HOST_DEVICE per-pixel evaluators
	// (src/c/Common/) can call it under nvcc.
	__host__ __device__ const PixelType operator()(Vec<float> pos) const
	{
		// Shared with the CPU backend so both sample identically (see ImageSample.h)
		return sampleImageTrilinear<PixelType>(*this, pos);
	}

	__device__ PixelType& operator[](std::size_t idx)
	{
        return accessValue(idx);
	}

	__device__ const PixelType& operator[]( std::size_t idx) const
	{
        return accessValue(idx);
	}

	__host__ __device__ const Vec<std::size_t> getDims() const { return imageDims; }
	__host__ __device__ const Vec<std::size_t> getROIDims() const { return roiSizes; }
	__host__ __device__ std::size_t getWidth() const { return roiSizes.x; }
	__host__ __device__ std::size_t getHeight() const { return roiSizes.y; }
	__host__ __device__ std::size_t getDepth() const { return roiSizes.z; }

	bool setDims(Vec<std::size_t> dims)
	{
		if (maxImageDims.product()<dims.product())
			return false;

		imageDims = dims;

		return true;
	}
	bool setROIstart(Vec<std::size_t> starts)
	{
		if (starts >= imageDims)
			return false;

		roiStarts = starts;
		return true;
	}
	bool setROIsize(Vec<std::size_t> sizes)
	{
		if (roiStarts + sizes > imageDims)
			return false;

		roiSizes = sizes;
		return true;
	}
	void resetROI()
	{
		roiStarts = Vec<std::size_t>(0, 0, 0);
		roiSizes = imageDims;
	}

	void loadImage(const PixelType* imageIn, Vec<std::size_t> dims)
	{
		HANDLE_ERROR(cudaSetDevice(device));
		if (dims != imageDims)
		{
			if (image != NULL)
			{
				HANDLE_ERROR(cudaFree(image));
			}
			checkFreeMemory(sizeof(PixelType)*dims.product(), device, true);
			HANDLE_ERROR(cudaMalloc((void**)&image, sizeof(PixelType)*dims.product()));
			imageDims = dims;
		}

		HANDLE_ERROR(cudaMemcpy(image, imageIn, sizeof(PixelType)*dims.product(), cudaMemcpyHostToDevice));
	}

protected:
	CudaImageContainer()
	{
		defaults();
		image = NULL;
	}

	CudaImageContainer(const PixelType* imageIn, Vec<std::size_t> dims, int device = 0) {}

	CudaImageContainer(Vec<std::size_t> dims, int device = 0) {}

	__host__ __device__ void defaults()
	{
		maxImageDims = Vec<std::size_t>(0, 0, 0);
		imageDims = Vec<std::size_t>(0, 0, 0);
		device = 0;
		roiStarts = Vec<std::size_t>(0, 0, 0);
		roiSizes = Vec<std::size_t>(0, 0, 0);
	}

	__device__ PixelType& accessValue(Vec<std::size_t> coordinate)
	{
		return image[getIdx(coordinate)];
	}

	__host__ __device__ const PixelType& accessValue(Vec<std::size_t> coordinate) const
	{
		return image[getIdx(coordinate)];
	}

	__device__ PixelType& accessValue(std::size_t idx)
	{
		return image[getIdx(idx)];
	}

	__device__ const PixelType& accessValue(std::size_t idx) const
	{
		return image[getIdx(idx)];
	}

	__host__ __device__ std::size_t getIdx(Vec<std::size_t> coordinate) const
	{
		coordinate += Vec<std::size_t>(roiStarts);

		return imageDims.linearAddressAt(coordinate);
	}

	__device__ std::size_t getIdx(std::size_t idx) const
	{
		Vec<std::size_t> deviceStarts = Vec<std::size_t>(roiStarts);
		if (deviceStarts == Vec<std::size_t>(0, 0, 0))
			return idx;

		Vec<std::size_t> coordinate = imageDims.coordAddressOf(idx) + deviceStarts;

		return imageDims.linearAddressAt(coordinate);
	}

	int device;
	Vec<std::size_t> maxImageDims;
	Vec<std::size_t> imageDims;
	Vec<std::size_t> roiStarts;
	Vec<std::size_t> roiSizes;
	PixelType*	image;
};
