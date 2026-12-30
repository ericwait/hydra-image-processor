#include "KernelIterator.cuh"

__device__ void GetThreadBlockCoordinate(Vec<std::size_t>& coordinate)
{
	coordinate.x = threadIdx.x + blockIdx.x * blockDim.x;
	coordinate.y = threadIdx.y + blockIdx.y * blockDim.y;
	coordinate.z = threadIdx.z + blockIdx.z * blockDim.z;
}
