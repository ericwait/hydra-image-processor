#pragma once
// Placeholder CPU drivers. Each mirrors the signature of the CUDA host driver
// of the same name (src/c/Cuda/Cuda<Op>.cuh) so the generated stubs in
// GenCommands.h can call CpuBackend::<driver>(...) with identical arguments.
// As real CPU drivers land, their stub here is removed.
//
// Pure C++17: this header must not include any CUDA headers.

#include "Cuda/ImageView.h"
#include "Cuda/Vec.h"

#include <stdexcept>

namespace CpuBackend
{
	template <class PixelTypeIn, class PixelTypeOut>
	void cClosure(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, int = 1, int = -1)
	{
		throw std::runtime_error("Closure CPU backend is not yet implemented (planned in Step 3).");
	}

	// Output is always float
	template <class PixelTypeIn>
	void cEntropyFilter(ImageView<PixelTypeIn>, ImageView<float>, ImageView<float>, int = -1)
	{
		throw std::runtime_error("EntropyFilter CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cGaussian(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, Vec<double>, int = 1, int = -1)
	{
		throw std::runtime_error("Gaussian CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cHighPassFilter(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, Vec<double>, int = -1)
	{
		throw std::runtime_error("HighPassFilter CPU backend is not yet implemented (planned in Step 3).");
	}

	// Output is always float
	template <class PixelTypeIn>
	void cLoG(ImageView<PixelTypeIn>, ImageView<float>, Vec<double>, int = -1)
	{
		throw std::runtime_error("LoG CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cMaxFilter(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, int = 1, int = -1)
	{
		throw std::runtime_error("MaxFilter CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cMeanFilter(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, int = 1, int = -1)
	{
		throw std::runtime_error("MeanFilter CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cMedianFilter(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, int = 1, int = -1)
	{
		throw std::runtime_error("MedianFilter CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cMinFilter(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, int = 1, int = -1)
	{
		throw std::runtime_error("MinFilter CPU backend is not yet implemented (planned in Step 3).");
	}

	// Window radii are int here even though the script command passes doubles
	// (matches cNLMeans in CudaNLMeans.cuh)
	template <class PixelTypeIn, class PixelTypeOut>
	void cNLMeans(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, double, int, int, int = -1)
	{
		throw std::runtime_error("NLMeans CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cOpener(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, int = 1, int = -1)
	{
		throw std::runtime_error("Opener CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cStdFilter(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, int = 1, int = -1)
	{
		throw std::runtime_error("StdFilter CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cVarFilter(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, int = 1, int = -1)
	{
		throw std::runtime_error("VarFilter CPU backend is not yet implemented (planned in Step 3).");
	}

	template <class PixelTypeIn, class PixelTypeOut>
	void cWienerFilter(ImageView<PixelTypeIn>, ImageView<PixelTypeOut>, ImageView<float>, double = -1.0, int = -1)
	{
		throw std::runtime_error("WienerFilter CPU backend is not yet implemented (planned in Step 3).");
	}
}
