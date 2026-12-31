#pragma once
// Per-pixel MedianFilter math (quickselect + neighborhood gather) shared by
// the CUDA __global__ kernel (Cuda/CudaMedianFilter.cuh) and the CPU backend
// (Cpu/CpuMedianFilter.h), so both backends run the exact same arithmetic.
// Pure C++17 + HYDRA_HOST_DEVICE: this header must not include any CUDA headers.
//
// ImageAccessor must provide getDims() and a const operator()(Vec<float>);
// KernelAccessor must provide getDims() and a const operator()(Vec<std::size_t>).

#include "Cuda/Defines.h"
#include "Cuda/KernelIterator.cuh"
#include "Cuda/Vec.h"

#include <cstddef>

// a > b. The bool overload avoids MSVC C4804 (relational operators on bool).
template <class PixelType>
HYDRA_HOST_DEVICE inline bool medianGreater(PixelType a, PixelType b)
{
	return a > b;
}

HYDRA_HOST_DEVICE inline bool medianGreater(bool a, bool b)
{
	return a && !b;
}

// Partitions [pB, pE) around its last element and returns the pivot's final
// position: everything before it is <= pivot, everything after is > pivot.
template <class PixelType>
HYDRA_HOST_DEVICE inline PixelType* SubDivide(PixelType* pB, PixelType* pE)
{
	PixelType* pPivot = --pE;
	const PixelType pivot = *pPivot;

	while (pB < pE)
	{
		if (medianGreater(*pB, pivot))
		{
			--pE;
			PixelType temp = *pB;
			*pB = *pE;
			*pE = temp;
		}
		else
			++pB;
	}

	PixelType temp = *pPivot;
	*pPivot = *pE;
	*pE = temp;

	return pE;
}

// Quickselect: reorders [pB, pE) in place so that the k-th smallest element
// (0-based) sits at pB[k].
template <class PixelType>
HYDRA_HOST_DEVICE inline void SelectElement(PixelType* pB, PixelType* pE, std::size_t k)
{
	while (true)
	{
		PixelType* pPivot = SubDivide(pB, pE);
		std::size_t n = pPivot - pB;

		if (n == k)
			break;

		if (n > k)
			pE = pPivot;
		else
		{
			pB = pPivot + 1;
			k -= (n + 1);
		}
	}
}

// Median of vals[0, numVals), reordering vals in place. An even count returns
// the upper of the two middle values. An empty neighborhood returns zero.
template <class PixelType>
HYDRA_HOST_DEVICE inline PixelType findMedian(PixelType* vals, int numVals)
{
	if (numVals <= 0)
		return PixelType{};

	SelectElement(vals, vals + numVals, numVals / 2);
	return vals[numVals / 2];
}

// Median of the kernel-weighted neighborhood around coord. Zero kernel
// entries are skipped; non-zero entries multiply the pixel before it is
// stored. scratchBuf must hold kern.getDims().product() elements and must not
// be shared between concurrently evaluated pixels.
template <class PixelTypeOut, class ScratchType, class ImageAccessor, class KernelAccessor>
HYDRA_HOST_DEVICE inline PixelTypeOut evalMedianFilterPixel(const ImageAccessor& imageIn, const KernelAccessor& kern, Vec<std::size_t> coord, ScratchType* scratchBuf, PixelTypeOut minValue, PixelTypeOut maxValue)
{
	int kernelVolume = 0;

	KernelIterator kIt(coord, imageIn.getDims(), kern.getDims());
	for (; !kIt.end(); ++kIt)
	{
		Vec<float> imInPos = kIt.getImageCoordinate();
		double inVal = static_cast<double>(imageIn(imInPos));
		Vec<std::size_t> kernCoord = kIt.getKernelCoordinate();
		float kernVal = kern(kernCoord);

		if (kernVal != 0.0f)
		{
			scratchBuf[kernelVolume] = static_cast<ScratchType>(inVal * kernVal);
			++kernelVolume;
		}
	}

	const ScratchType med = findMedian(scratchBuf, kernelVolume);
	return hydraClampCast<PixelTypeOut>(static_cast<double>(med), minValue, maxValue);
}
