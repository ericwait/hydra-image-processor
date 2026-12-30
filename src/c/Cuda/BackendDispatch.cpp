// Pure C++17: this file must not include any CUDA headers (it is compiled in
// HYDRA_CPU_ONLY builds, where no CUDA toolkit is available).
#include "CWrappers.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace
{
	void defaultWarnCallback(const char* msg)
	{
		std::fprintf(stderr, "Hydra warning: %s\n", msg);
	}

	std::atomic<HydraWarnCallback> g_warnCallback{ &defaultWarnCallback };
}

void hydraSetWarnCallback(HydraWarnCallback cb)
{
	g_warnCallback.store((cb) ? (cb) : (&defaultWarnCallback));
}

void hydraEmitWarning(const char* msg)
{
	g_warnCallback.load()(msg);
}

bool hydraRequireGpu()
{
	const char* env = std::getenv("HYDRA_REQUIRE_GPU");
	if ( !env )
		return false;

	std::string envStr(env);
	for ( char& c : envStr )
		c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));

	return (envStr == "1" || envStr == "TRUE");
}

bool hydraIsCpuOnlyBuild()
{
#ifdef HYDRA_CPU_ONLY
	return true;
#else
	return false;
#endif
}

bool hydraShouldUseCpu(int device, const char* opName)
{
	// Explicit CPU request: never warn
	if ( device == HYDRA_DEVICE_CPU )
		return true;

#ifdef HYDRA_CPU_ONLY
	if ( hydraRequireGpu() )
		throw std::runtime_error("HYDRA_REQUIRE_GPU is set, but Hydra was built with HYDRA_CPU_ONLY=ON.");

	const std::string msg = std::string("No CUDA backend available (CPU-only build); falling back to CPU for ") + opName + ".";
	hydraEmitWarning(msg.c_str());
	return true;
#else
	// A specific GPU was requested; let the CUDA path validate it
	if ( device >= 0 )
		return false;

	if ( deviceCount() > 0 )
		return false;

	if ( hydraRequireGpu() )
		throw std::runtime_error("HYDRA_REQUIRE_GPU is set and no CUDA GPU was found.");

	const std::string msg = std::string("No CUDA GPU found; falling back to CPU for ") + opName + ".";
	hydraEmitWarning(msg.c_str());
	return true;
#endif
}
