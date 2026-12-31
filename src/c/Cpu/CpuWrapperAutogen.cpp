// Stub instantiation for HYDRA_CPU_ONLY builds (replaces Cuda/CWrapperAutogen.cu).
// Pure C++17: this file must not include any CUDA headers.
#include "Cuda/CWrappers.h"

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

// Autogenerate all stub calls to cpu backends
#define GENERATE_PROC_STUBS
#include "ScriptCmds/GenCommands.h"
#undef GENERATE_PROC_STUBS
