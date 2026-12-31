// Stub instantiation for HYDRA_CPU_ONLY builds (replaces Cuda/CWrapperAutogen.cu).
// Pure C++17: this file must not include any CUDA headers.
#include "Cuda/CWrappers.h"

#include "Cpu/CpuClosure.h"
#include "Cpu/CpuElementWiseDifference.h"
#include "Cpu/CpuEntropyFilter.h"
#include "Cpu/CpuGaussian.h"
#include "Cpu/CpuGetMinMax.h"
#include "Cpu/CpuHighPassFilter.h"
#include "Cpu/CpuIdentityFilter.h"
#include "Cpu/CpuLoG.h"
#include "Cpu/CpuMaxFilter.h"
#include "Cpu/CpuMeanFilter.h"
#include "Cpu/CpuMedianFilter.h"
#include "Cpu/CpuMinFilter.h"
#include "Cpu/CpuMultiplySum.h"
#include "Cpu/CpuNLMeans.h"
#include "Cpu/CpuOpener.h"
#include "Cpu/CpuStdFilter.h"
#include "Cpu/CpuSum.h"
#include "Cpu/CpuVarFilter.h"
#include "Cpu/CpuWienerFilter.h"

// Autogenerate all stub calls to cpu backends
#define GENERATE_PROC_STUBS
#include "ScriptCmds/GenCommands.h"
#undef GENERATE_PROC_STUBS
