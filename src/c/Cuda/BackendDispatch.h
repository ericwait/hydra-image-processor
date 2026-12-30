#pragma once
// Runtime GPU/CPU backend selection and the warning channel used to report
// CPU fallback. Pure C++: this header must not include any CUDA headers.
//
// Normally included through CWrappers.h, which defines IMAGE_PROCESSOR_API.

#ifndef IMAGE_PROCESSOR_API
    #define IMAGE_PROCESSOR_API
#endif

// Receives non-fatal library warnings (e.g. CPU fallback notices).
using HydraWarnCallback = void(*)(const char* msg);

// Install the warning sink; nullptr restores the default (stderr).
IMAGE_PROCESSOR_API void hydraSetWarnCallback(HydraWarnCallback cb);
IMAGE_PROCESSOR_API void hydraEmitWarning(const char* msg);

// True when the HYDRA_REQUIRE_GPU environment variable is "1" or "TRUE"
// (case-insensitive). Read on every call so it can be toggled at runtime.
IMAGE_PROCESSOR_API bool hydraRequireGpu();

// True when the library was built with HYDRA_CPU_ONLY (no CUDA backend).
IMAGE_PROCESSOR_API bool hydraIsCpuOnlyBuild();

// Decide which backend runs opName for the requested device.
//   device == HYDRA_DEVICE_CPU (-2): CPU, silently.
//   otherwise: GPU when one is usable; else warn and fall back to CPU,
//   or throw std::runtime_error if HYDRA_REQUIRE_GPU is set.
IMAGE_PROCESSOR_API bool hydraShouldUseCpu(int device, const char* opName);
