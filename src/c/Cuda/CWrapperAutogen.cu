#include "CWrappers.h"

// TODO: Unify cuda filter includes into single header?
#include "CudaClosure.cuh"
#include "CudaElementWiseDifference.cuh"
#include "CudaEntropyFilter.cuh"
#include "CudaGaussian.cuh"
#include "CudaGetMinMax.cuh"
#include "CudaHighPassFilter.cuh"
#include "CudaIdentityFilter.cuh"
#include "CudaLoG.cuh"
#include "CudaMaxFilter.cuh"
#include "CudaMedianFilter.cuh"
#include "CudaMeanFilter.cuh"
#include "CudaMinFilter.cuh"
#include "CudaMinMax.cuh"
#include "CudaMultiplySum.cuh"
#include "CudaOpener.cuh"
#include "CudaStdFilter.cuh"
#include "CudaSum.cuh"
#include "CudaVarFilter.cuh"
#include "CudaWienerFilter.cuh"
#include "CudaNLMeans.cuh"

// CPU drivers the generated stubs dispatch to (CpuBackend::*)
#include "Cpu/CpuElementWiseDifference.h"
#include "Cpu/CpuGaussian.h"
#include "Cpu/CpuGetMinMax.h"
#include "Cpu/CpuIdentityFilter.h"
#include "Cpu/CpuMaxFilter.h"
#include "Cpu/CpuMeanFilter.h"
#include "Cpu/CpuMedianFilter.h"
#include "Cpu/CpuMinFilter.h"
#include "Cpu/CpuMultiplySum.h"
#include "Cpu/CpuSum.h"

// Placeholders for the ops whose CPU drivers have not landed yet
#include "Cpu/CpuNotImplemented.h"

// Autogenerate all stub calls to cuda backends
#define GENERATE_PROC_STUBS
#include "ScriptCmds/GenCommands.h"
#undef GENERATE_PROC_STUBS
