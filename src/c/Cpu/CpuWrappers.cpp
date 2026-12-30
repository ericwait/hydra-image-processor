// Device-query wrappers for HYDRA_CPU_ONLY builds (replaces Cuda/CWrappers.cu).
// Pure C++17: this file must not include any CUDA headers.
#include "Cuda/CWrappers.h"

void clearDevice()
{
}

int deviceCount()
{
	return 0;
}

int deviceStats(DevStats** stats)
{
	*stats = nullptr;
	return 0;
}

int memoryStats(std::size_t** stats)
{
	*stats = nullptr;
	return 0;
}
