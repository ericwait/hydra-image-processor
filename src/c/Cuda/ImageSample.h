#pragma once
// Image sampling shared by the CUDA device containers and the CPU backend.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.

#include "Defines.h"
#include "Vec.h"

#include <cmath>
#include <cstddef>

// Samples img at pos. Integer positions are read directly; anything else is
// trilinearly interpolated, with corners outside the ROI contributing zero.
// Math example from http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#linear-filtering
//
// ImageAccessor must provide getROIDims() and operator()(Vec<std::size_t>).
template <typename PixelType, typename ImageAccessor>
HYDRA_HOST_DEVICE inline PixelType sampleImageTrilinear(const ImageAccessor& img, Vec<float> pos)
{
	if (pos.floor() == pos)
		return static_cast<PixelType>(img(Vec<std::size_t>(pos)));

	const Vec<std::size_t> roiDims = img.getROIDims();

	Vec<float> betaPos = pos - 0.5f;

	// Signed corner indices: betaPos is negative within half a voxel of the
	// low edge, and converting a negative float to an unsigned type is UB.
	const std::ptrdiff_t i = static_cast<std::ptrdiff_t>(std::floor(betaPos.x));
	const std::ptrdiff_t j = static_cast<std::ptrdiff_t>(std::floor(betaPos.y));
	const std::ptrdiff_t k = static_cast<std::ptrdiff_t>(std::floor(betaPos.z));
	const float alpha = betaPos.x - std::floor(betaPos.x);
	const float beta = betaPos.y - std::floor(betaPos.y);
	const float gamma = betaPos.z - std::floor(betaPos.z);

	double val = 0.0;
	for (int dz = 0; dz < 2; ++dz)
	{
		for (int dy = 0; dy < 2; ++dy)
		{
			for (int dx = 0; dx < 2; ++dx)
			{
				const std::ptrdiff_t x = i + dx;
				const std::ptrdiff_t y = j + dy;
				const std::ptrdiff_t z = k + dz;

				if (x >= 0 && y >= 0 && z >= 0
					&& static_cast<std::size_t>(x) < roiDims.x
					&& static_cast<std::size_t>(y) < roiDims.y
					&& static_cast<std::size_t>(z) < roiDims.z)
				{
					// Same operand order as the original unrolled form so the
					// float weight product is bit-identical on GPU and CPU.
					val += (dx ? alpha : (1 - alpha)) * (dy ? beta : (1 - beta)) * (dz ? gamma : (1 - gamma))
						* img(Vec<std::size_t>(static_cast<std::size_t>(x), static_cast<std::size_t>(y), static_cast<std::size_t>(z)));
				}
			}
		}
	}

	return static_cast<PixelType>(val);
}


// Non-owning host-side view of a single 3D (x,y,z) volume, exposing the subset
// of the CudaImageContainer interface that the shared kernel bodies use.
template <typename PixelType>
class HostImageAccessor
{
public:
	// Members are HYDRA_HOST_DEVICE only so the shared HYDRA_HOST_DEVICE
	// evaluators can call them without nvcc host/device warnings.
	HYDRA_HOST_DEVICE HostImageAccessor(PixelType* data, Vec<std::size_t> dims)
		: data(data), dims(dims)
	{}

	HYDRA_HOST_DEVICE Vec<std::size_t> getDims() const { return dims; }
	HYDRA_HOST_DEVICE Vec<std::size_t> getROIDims() const { return dims; }

	HYDRA_HOST_DEVICE PixelType& operator()(Vec<std::size_t> coordinate) { return data[dims.linearAddressAt(coordinate)]; }
	HYDRA_HOST_DEVICE const PixelType& operator()(Vec<std::size_t> coordinate) const { return data[dims.linearAddressAt(coordinate)]; }

	HYDRA_HOST_DEVICE PixelType operator()(Vec<float> pos) const { return sampleImageTrilinear<PixelType>(*this, pos); }

	HYDRA_HOST_DEVICE PixelType& operator[](std::size_t idx) { return data[idx]; }
	HYDRA_HOST_DEVICE const PixelType& operator[](std::size_t idx) const { return data[idx]; }

private:
	PixelType* data;
	Vec<std::size_t> dims;
};


// Non-owning host-side view of a float kernel. A null data pointer is an
// all-ones kernel (matching Kernel::setOnes) without allocating one.
class HostKernelAccessor
{
public:
	HYDRA_HOST_DEVICE HostKernelAccessor(const float* data, Vec<std::size_t> dims)
		: data(data), dims(dims)
	{}

	HYDRA_HOST_DEVICE Vec<std::size_t> getDims() const { return dims; }

	HYDRA_HOST_DEVICE float operator()(Vec<std::size_t> coordinate) const { return (data) ? (data[dims.linearAddressAt(coordinate)]) : (1.0f); }
	HYDRA_HOST_DEVICE float operator[](std::size_t idx) const { return (data) ? (data[idx]) : (1.0f); }

private:
	const float* data;
	Vec<std::size_t> dims;
};
