// CPU backend tests: correctness of the CPU drivers (always run, no GPU
// needed) and CPU-vs-GPU parity (run when a CUDA device is present).
// Pure C++17: this file must not include any CUDA headers.
#include "CWrappers.h"
#include "ImageView.h"
#include "Vec.h"

// Used directly (not through the generated stubs) for the type-casting test:
// the stubs only expose same-type input/output.
#include "Cpu/CpuIdentityFilter.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

// Simple minimal unit testing framework (same style as test_accuracy.cpp)
#define TEST_ASSERT(cond) \
    do { \
        if (!(cond)) { \
            printf("[FAILED] %s:%d: Assertion failed: %s\n", __FILE__, __LINE__, #cond); \
            return false; \
        } \
    } while(0)

#define TEST_ASSERT_MSG(cond, msg) \
    do { \
        if (!(cond)) { \
            printf("[FAILED] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            return false; \
        } \
    } while(0)

#define RUN_TEST(func) \
    do { \
        printf("Running %s... ", #func); \
        bool testPassed = false; \
        try { \
            testPassed = func(); \
        } catch (const std::exception& e) { \
            printf("[FAILED] unexpected exception: %s\n", e.what()); \
        } catch (...) { \
            printf("[FAILED] unexpected non-standard exception\n"); \
        } \
        if (testPassed) { \
            printf("[OK]\n"); \
        } else { \
            allPassed = false; \
        } \
    } while(0)

// Runs a templated check for every supported pixel type. Every type is run
// even after a failure so all divergences are reported at once.
#define CHECK_ALL_TYPES(...) \
    do { \
        bool allTypesOk = true; \
        allTypesOk = __VA_ARGS__<bool>() && allTypesOk; \
        allTypesOk = __VA_ARGS__<uint8_t>() && allTypesOk; \
        allTypesOk = __VA_ARGS__<uint16_t>() && allTypesOk; \
        allTypesOk = __VA_ARGS__<int16_t>() && allTypesOk; \
        allTypesOk = __VA_ARGS__<uint32_t>() && allTypesOk; \
        allTypesOk = __VA_ARGS__<int32_t>() && allTypesOk; \
        allTypesOk = __VA_ARGS__<float>() && allTypesOk; \
        allTypesOk = __VA_ARGS__<double>() && allTypesOk; \
        if (!allTypesOk) \
            return false; \
    } while(0)

// Same, for templated checks that take arguments: func<T>(args...)
#define CHECK_ALL_TYPES_ARGS(func, ...) \
    do { \
        bool allTypesOk = true; \
        allTypesOk = func<bool>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<uint8_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<uint16_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<int16_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<uint32_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<int32_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<float>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<double>(__VA_ARGS__) && allTypesOk; \
        if (!allTypesOk) \
            return false; \
    } while(0)

// Same, without bool: for filters whose result is undefined on the constant
// neighborhoods a bool image cannot avoid
#define CHECK_NONBOOL_TYPES_ARGS(func, ...) \
    do { \
        bool allTypesOk = true; \
        allTypesOk = func<uint8_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<uint16_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<int16_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<uint32_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<int32_t>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<float>(__VA_ARGS__) && allTypesOk; \
        allTypesOk = func<double>(__VA_ARGS__) && allTypesOk; \
        if (!allTypesOk) \
            return false; \
    } while(0)

namespace
{
    const int CPU = HYDRA_DEVICE_CPU;
    const int GPU = 0;

    // float/double comparisons between backends (FMA contraction and
    // reduction order may differ); every other type must match exactly.
    const double FLOAT_TOLERANCE = 1e-4;

    template <typename T>
    const char* typeName()
    {
        if (std::is_same<T, bool>::value) return "bool";
        if (std::is_same<T, uint8_t>::value) return "uint8";
        if (std::is_same<T, uint16_t>::value) return "uint16";
        if (std::is_same<T, int16_t>::value) return "int16";
        if (std::is_same<T, uint32_t>::value) return "uint32";
        if (std::is_same<T, int32_t>::value) return "int32";
        if (std::is_same<T, float>::value) return "float";
        if (std::is_same<T, double>::value) return "double";
        return "unknown";
    }

    // Output type of the Sum command for each input type (see ScriptioMaps.h)
    template <typename T>
    struct SumType
    {
        using type = typename std::conditional<std::is_floating_point<T>::value, double,
            typename std::conditional<std::is_signed<T>::value, int64_t, uint64_t>::type>::type;
    };

    // Deterministic test pattern. Magnitudes stay below 200 so that every
    // kernel-weight product is exact in double for the integer types.
    template <typename T>
    T patternValue(std::size_t i)
    {
        const int v = static_cast<int>((i * 37 + (i / 7) * 11) % 200);

        if constexpr (std::is_same<T, bool>::value)
            return (v % 3) == 0;
        else if constexpr (std::is_floating_point<T>::value)
            return static_cast<T>((v - 100) + 0.25 * static_cast<double>(i % 4));
        else if constexpr (std::is_signed<T>::value)
            return static_cast<T>(v - 100);
        else
            return static_cast<T>(v);
    }

    template <typename T>
    void fillPattern(ImageOwner<T>& im, std::size_t offset = 0)
    {
        for (std::size_t i = 0; i < im.getNumElements(); ++i)
            im.getPtr()[i] = patternValue<T>(i + offset);
    }

    std::size_t voxelIdx(Vec<std::size_t> dims, std::size_t x, std::size_t y, std::size_t z)
    {
        return x + y * dims.x + z * dims.x * dims.y;
    }

    template <typename T>
    double maxAbsDiff(const ImageOwner<T>& a, const ImageOwner<T>& b)
    {
        double maxDiff = 0.0;
        for (std::size_t i = 0; i < a.getNumElements(); ++i)
        {
            const double diff = std::abs(static_cast<double>(a.getPtr()[i]) - static_cast<double>(b.getPtr()[i]));
            if (diff > maxDiff)
                maxDiff = diff;
        }
        return maxDiff;
    }

    // Largest difference relative to the value's magnitude (absolute below
    // 1), for results far above 1 such as variances. Infinite when either
    // image holds a non-finite value, so a NaN can never pass as a match.
    template <typename T>
    double maxRelDiff(const ImageOwner<T>& a, const ImageOwner<T>& b)
    {
        double maxDiff = 0.0;
        for (std::size_t i = 0; i < a.getNumElements(); ++i)
        {
            const double aVal = static_cast<double>(a.getPtr()[i]);
            const double bVal = static_cast<double>(b.getPtr()[i]);
            if (!std::isfinite(aVal) || !std::isfinite(bVal))
                return std::numeric_limits<double>::infinity();

            const double diff = std::abs(aVal - bVal) / std::max(1.0, std::abs(aVal));
            if (diff > maxDiff)
                maxDiff = diff;
        }
        return maxDiff;
    }

    template <typename T>
    double parityTolerance()
    {
        return (std::is_floating_point<T>::value) ? (FLOAT_TOLERANCE) : (0.0);
    }

    // Reports (and fails) when two backends differ by more than the tolerance
    bool checkParity(const char* opName, const char* pixelType, double maxDiff, double tolerance)
    {
        if (maxDiff <= tolerance)
            return true;

        printf("\n[FAILED] %s<%s>: CPU vs GPU maxDiff = %.9g (allowed %.9g)\n", opName, pixelType, maxDiff, tolerance);
        return false;
    }

    // Kernel with zero, fractional, and non-uniform weights
    void fillTestKernel(ImageOwner<float>& kernel)
    {
        const float weights[] = { 1.0f, 0.5f, 2.0f, 0.0f, 0.3f, 1.7f, 0.25f };
        const std::size_t numWeights = sizeof(weights) / sizeof(weights[0]);
        for (std::size_t i = 0; i < kernel.getNumElements(); ++i)
            kernel.getPtr()[i] = weights[i % numWeights];
    }

    // Structuring element: ones with a few zero (skipped) entries
    void fillBinaryKernel(ImageOwner<float>& kernel)
    {
        for (std::size_t i = 0; i < kernel.getNumElements(); ++i)
            kernel.getPtr()[i] = (i % 5 == 2) ? (0.0f) : (1.0f);
    }

    enum KernelFill
    {
        KERNEL_ONES, KERNEL_BINARY, KERNEL_WEIGHTED
    };

    // The neighborhood filters share one stub signature; generic lambdas let
    // a single templated parity check drive any of them for any pixel type.
    const auto runMeanFilter = [](auto imIn, auto& imOut, ImageView<float> kernel, int numIterations, int device)
    {
        CudaCall_MeanFilter::run(imIn, imOut, kernel, numIterations, device);
    };

    const auto runMinFilter = [](auto imIn, auto& imOut, ImageView<float> kernel, int numIterations, int device)
    {
        CudaCall_MinFilter::run(imIn, imOut, kernel, numIterations, device);
    };

    const auto runMaxFilter = [](auto imIn, auto& imOut, ImageView<float> kernel, int numIterations, int device)
    {
        CudaCall_MaxFilter::run(imIn, imOut, kernel, numIterations, device);
    };

    const auto runMedianFilter = [](auto imIn, auto& imOut, ImageView<float> kernel, int numIterations, int device)
    {
        CudaCall_MedianFilter::run(imIn, imOut, kernel, numIterations, device);
    };

    const auto runClosure = [](auto imIn, auto& imOut, ImageView<float> kernel, int numIterations, int device)
    {
        CudaCall_Closure::run(imIn, imOut, kernel, numIterations, device);
    };

    const auto runOpener = [](auto imIn, auto& imOut, ImageView<float> kernel, int numIterations, int device)
    {
        CudaCall_Opener::run(imIn, imOut, kernel, numIterations, device);
    };

    const auto runStdFilter = [](auto imIn, auto& imOut, ImageView<float> kernel, int numIterations, int device)
    {
        CudaCall_StdFilter::run(imIn, imOut, kernel, numIterations, device);
    };

    const auto runVarFilter = [](auto imIn, auto& imOut, ImageView<float> kernel, int numIterations, int device)
    {
        CudaCall_VarFilter::run(imIn, imOut, kernel, numIterations, device);
    };

    // Gaussian on the CPU with a freshly zeroed output of the input's shape
    ImageOwner<float> cpuGaussian(ImageView<float> imIn, Vec<double> sigmas, int numIterations)
    {
        ImageOwner<float> imOut(0.0f, imIn.getDims());
        ImageView<float> outView(imOut);
        CudaCall_Gaussian::run(imIn, outView, sigmas, numIterations, CPU);
        return imOut;
    }

    // LoG on the CPU. The output starts at a sentinel (-1) so voxels the
    // driver never writes are detected.
    ImageOwner<float> cpuLoG(ImageView<float> imIn, Vec<double> sigmas)
    {
        ImageOwner<float> imOut(-1.0f, imIn.getDims());
        ImageView<float> outView(imOut);
        CudaCall_LoG::run(imIn, outView, sigmas, CPU);
        return imOut;
    }

    // Runs a neighborhood filter on the CPU over a line of n uint8 voxels and
    // compares the result with the expected line
    template <typename RunFn>
    bool lineFilterMatches(RunFn run, const uint8_t* input, const uint8_t* expected, std::size_t n, const ImageOwner<float>& kernel, int numIterations)
    {
        Vec<std::size_t> dims(n, 1, 1);
        ImageOwner<uint8_t> imIn(dims, 1, 1);
        ImageOwner<uint8_t> imOut(uint8_t(77), dims, 1, 1);
        std::copy(input, input + n, imIn.getPtr());

        ImageView<uint8_t> outView(imOut);
        run(ImageView<uint8_t>(imIn), outView, ImageView<float>(kernel), numIterations, CPU);

        return std::equal(expected, expected + n, imOut.getPtr());
    }

    // Runs a neighborhood filter on the CPU with numIterations = 2 and as two
    // single-iteration runs. True when both give exactly the same image (and
    // the second pass changed something).
    template <typename T, typename RunFn>
    bool twoIterationsMatchTwoRuns(RunFn run, const ImageOwner<T>& imIn, const ImageOwner<float>& kernel)
    {
        ImageOwner<T> twoIterations(T(0), imIn.getDims());
        ImageOwner<T> once(T(0), imIn.getDims());
        ImageOwner<T> twice(T(0), imIn.getDims());

        ImageView<T> twoIterationsView(twoIterations);
        ImageView<T> onceView(once);
        ImageView<T> twiceView(twice);
        run(ImageView<T>(imIn), twoIterationsView, ImageView<float>(kernel), 2, CPU);
        run(ImageView<T>(imIn), onceView, ImageView<float>(kernel), 1, CPU);
        run(ImageView<T>(once), twiceView, ImageView<float>(kernel), 1, CPU);

        return maxAbsDiff(twoIterations, twice) == 0.0 && maxAbsDiff(once, twice) > 0.0;
    }

    // Runs a neighborhood filter on the CPU over a whole 5D image and over
    // each of its (channel, frame) volumes on its own. True when the results
    // match exactly.
    template <typename T, typename RunFn>
    bool volumesFilteredIndependently(RunFn run, const ImageOwner<T>& imIn, const ImageOwner<float>& kernel)
    {
        const ImageDimensions imDims = imIn.getDims();
        const std::size_t volSize = imDims.dims.product();
        const std::size_t numVolumes = imIn.getNumElements() / volSize;

        ImageOwner<T> imOut(T(0), imDims);
        ImageView<T> outView(imOut);
        run(ImageView<T>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t vol = 0; vol < numVolumes; ++vol)
        {
            ImageOwner<T> volOut(T(0), imDims.dims, 1, 1);
            ImageView<T> volOutView(volOut);
            run(ImageView<T>(imIn.getPtr() + vol * volSize, imDims.dims), volOutView, ImageView<float>(kernel), 1, CPU);

            if (!std::equal(volOut.getPtr(), volOut.getPtr() + volSize, imOut.getPtr() + vol * volSize))
                return false;
        }

        return true;
    }

    // HighPassFilter on the CPU against its definition: max(0, in - Gaussian(in))
    // per voxel, computed in float and cast to T. Exact: the driver runs the
    // same float passes as the Gaussian driver.
    template <typename T>
    bool highPassMatchesGaussianReference(const char* label, Vec<std::size_t> dims, unsigned char numChannels, unsigned int numFrames, Vec<double> sigmas)
    {
        ImageOwner<T> imIn(dims, numChannels, numFrames);
        ImageOwner<T> imOut(T(0), dims, numChannels, numFrames);
        fillPattern(imIn);

        ImageView<T> outView(imOut);
        CudaCall_HighPassFilter::run(ImageView<T>(imIn), outView, sigmas, CPU);

        ImageOwner<float> imFloat(imIn.getDims());
        for (std::size_t i = 0; i < imIn.getNumElements(); ++i)
            imFloat.getPtr()[i] = static_cast<float>(imIn.getPtr()[i]);

        ImageOwner<float> blurred = cpuGaussian(imFloat, sigmas, 1);

        for (std::size_t i = 0; i < imIn.getNumElements(); ++i)
        {
            const double diff = static_cast<double>(imFloat.getPtr()[i]) - static_cast<double>(blurred.getPtr()[i]);
            const float expectedFloat = (diff <= 0.0) ? (0.0f) : (static_cast<float>(diff));
            const T expected = static_cast<T>(expectedFloat);

            if (imOut.getPtr()[i] != expected)
            {
                printf("\n[FAILED] HighPassFilter<%s> %s: voxel %zu is %.9g, expected %.9g\n", typeName<T>(), label, i,
                    static_cast<double>(imOut.getPtr()[i]), static_cast<double>(expected));
                return false;
            }
        }

        return true;
    }

    /////////////////
    // Environment / warning-callback helpers for the fallback UX tests
    const char* const REQUIRE_GPU_ENV = "HYDRA_REQUIRE_GPU";

    // value == nullptr removes the variable
    void setEnvVar(const char* name, const char* value)
    {
#ifdef _WIN32
        // An empty value removes the variable from the CRT environment
        _putenv_s(name, (value) ? (value) : (""));
#else
        if (value)
            setenv(name, value, 1);
        else
            unsetenv(name);
#endif
    }

    // Restores HYDRA_REQUIRE_GPU and the default warning sink on scope exit
    // (the TEST_ASSERT macros return early on failure)
    struct FallbackStateGuard
    {
        FallbackStateGuard()
        {
            const char* value = std::getenv(REQUIRE_GPU_ENV);
            hadValue = (value != nullptr);
            if (hadValue)
                oldValue = value;
        }

        ~FallbackStateGuard()
        {
            setEnvVar(REQUIRE_GPU_ENV, (hadValue) ? (oldValue.c_str()) : (nullptr));
            hydraSetWarnCallback(nullptr);
        }

        bool hadValue;
        std::string oldValue;
    };

    int g_warnCount = 0;

    void countingWarnCallback(const char*)
    {
        ++g_warnCount;
    }
}

//////////////////////////////////////////////////////////////////////////
// CPU correctness tests (no GPU required)
//////////////////////////////////////////////////////////////////////////

bool test_cpu_identity()
{
    // Same-type copy of a 4D (multi-channel) image through the generated stub
    {
        Vec<std::size_t> dims(5, 4, 3);
        ImageOwner<uint16_t> imIn(dims, 3, 1);
        ImageOwner<uint16_t> imOut(uint16_t(0), dims, 3, 1);
        fillPattern(imIn);

        ImageView<uint16_t> outView(imOut);
        CudaCall_IdentityFilter::run(ImageView<uint16_t>(imIn), outView, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "IdentityFilter should copy every channel of a 4D image exactly");
    }

    // Casting between pixel types (driver called directly: the stubs are same-type)
    {
        Vec<std::size_t> dims(4, 3, 2);

        ImageOwner<uint8_t> imU8(dims, 1, 1);
        ImageOwner<float> imFloat(0.0f, dims, 1, 1);
        fillPattern(imU8);

        CpuBackend::cIdentityFilter(ImageView<uint8_t>(imU8), ImageView<float>(imFloat), CPU);
        for (std::size_t i = 0; i < imU8.getNumElements(); ++i)
            TEST_ASSERT_MSG(imFloat.getPtr()[i] == static_cast<float>(imU8.getPtr()[i]), "IdentityFilter uint8 -> float should be exact");

        // float -> uint8 truncates toward zero
        ImageOwner<float> imFrac(dims, 1, 1);
        ImageOwner<uint8_t> imTrunc(uint8_t(0), dims, 1, 1);
        for (std::size_t i = 0; i < imFrac.getNumElements(); ++i)
            imFrac.getPtr()[i] = static_cast<float>(i) + 0.75f;

        CpuBackend::cIdentityFilter(ImageView<float>(imFrac), ImageView<uint8_t>(imTrunc), CPU);
        for (std::size_t i = 0; i < imFrac.getNumElements(); ++i)
            TEST_ASSERT_MSG(imTrunc.getPtr()[i] == static_cast<uint8_t>(i), "IdentityFilter float -> uint8 should truncate");
    }

    return true;
}

bool test_cpu_elementwise_difference()
{
    // Unsigned underflow saturates at 0 instead of wrapping
    {
        Vec<std::size_t> dims(4, 4, 2);
        ImageOwner<uint8_t> im1(uint8_t(5), dims, 1, 1);
        ImageOwner<uint8_t> im2(uint8_t(10), dims, 1, 1);
        ImageOwner<uint8_t> imOut(uint8_t(77), dims, 1, 1);

        im1.getPtr()[3] = 200;
        im2.getPtr()[3] = 50;

        ImageView<uint8_t> outView(imOut);
        CudaCall_ElementWiseDifference::run(ImageView<uint8_t>(im1), ImageView<uint8_t>(im2), outView, CPU);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
        {
            const uint8_t expected = (i == 3) ? (150) : (0);
            TEST_ASSERT_MSG(imOut.getPtr()[i] == expected, "ElementWiseDifference uint8 should clamp underflow to 0");
        }
    }

    // Signed overflow saturates at the type's lowest value
    {
        Vec<std::size_t> dims(3, 3, 1);
        ImageOwner<int16_t> im1(int16_t(-30000), dims, 1, 1);
        ImageOwner<int16_t> im2(int16_t(10000), dims, 1, 1);
        ImageOwner<int16_t> imOut(int16_t(0), dims, 1, 1);

        ImageView<int16_t> outView(imOut);
        CudaCall_ElementWiseDifference::run(ImageView<int16_t>(im1), ImageView<int16_t>(im2), outView, CPU);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == -32768, "ElementWiseDifference int16 should clamp to -32768");
    }

    // Float differences keep their sign and fraction
    {
        Vec<std::size_t> dims(3, 2, 2);
        ImageOwner<float> im1(1.5f, dims, 1, 1);
        ImageOwner<float> im2(4.0f, dims, 1, 1);
        ImageOwner<float> imOut(0.0f, dims, 1, 1);

        ImageView<float> outView(imOut);
        CudaCall_ElementWiseDifference::run(ImageView<float>(im1), ImageView<float>(im2), outView, CPU);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == -2.5f, "ElementWiseDifference float should be 1.5 - 4.0 = -2.5");
    }

    // Mismatched shapes: only the region common to both inputs is written,
    // and each image is addressed by coordinate (not by flat index)
    {
        const int16_t SENTINEL = 99;
        Vec<std::size_t> dims1(4, 4, 2);
        Vec<std::size_t> dims2(3, 2, 2);
        ImageOwner<int16_t> im1(dims1, 1, 1);
        ImageOwner<int16_t> im2(dims2, 1, 1);
        ImageOwner<int16_t> imOut(SENTINEL, dims1, 1, 1);

        for (std::size_t i = 0; i < im1.getNumElements(); ++i)
            im1.getPtr()[i] = static_cast<int16_t>(1000 + i);
        for (std::size_t i = 0; i < im2.getNumElements(); ++i)
            im2.getPtr()[i] = static_cast<int16_t>(3 * i);

        ImageView<int16_t> outView(imOut);
        CudaCall_ElementWiseDifference::run(ImageView<int16_t>(im1), ImageView<int16_t>(im2), outView, CPU);

        for (std::size_t z = 0; z < dims1.z; ++z)
        {
            for (std::size_t y = 0; y < dims1.y; ++y)
            {
                for (std::size_t x = 0; x < dims1.x; ++x)
                {
                    const bool inCommon = (x < dims2.x && y < dims2.y && z < dims2.z);
                    const int16_t expected = (inCommon)
                        ? (static_cast<int16_t>(im1.getPtr()[voxelIdx(dims1, x, y, z)] - im2.getPtr()[voxelIdx(dims2, x, y, z)]))
                        : (SENTINEL);

                    TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims1, x, y, z)] == expected, "ElementWiseDifference should only write the common region of mismatched shapes");
                }
            }
        }
    }

    return true;
}

bool test_cpu_sum()
{
    Vec<std::size_t> dims(32, 32, 10);

    {
        ImageOwner<uint8_t> im(dims, 1, 1);
        uint64_t expected = 0;
        for (std::size_t i = 0; i < im.getNumElements(); ++i)
        {
            im.getPtr()[i] = static_cast<uint8_t>(i % 256);
            expected += im.getPtr()[i];
        }

        uint64_t sum = 1;
        CudaCall_Sum::run(ImageView<uint8_t>(im), sum, CPU);
        TEST_ASSERT_MSG(sum == expected, "Sum uint8 should be exact");
    }

    {
        ImageOwner<int16_t> im(dims, 1, 1);
        int64_t expected = 0;
        for (std::size_t i = 0; i < im.getNumElements(); ++i)
        {
            im.getPtr()[i] = static_cast<int16_t>(static_cast<int>(i % 2001) - 1500);
            expected += im.getPtr()[i];
        }

        int64_t sum = 1;
        CudaCall_Sum::run(ImageView<int16_t>(im), sum, CPU);
        TEST_ASSERT_MSG(sum == expected, "Sum int16 should be exact (including negatives)");
    }

    {
        // Multiples of 0.25 sum exactly in double regardless of thread order
        ImageOwner<float> im(dims, 1, 1);
        double expected = 0.0;
        for (std::size_t i = 0; i < im.getNumElements(); ++i)
        {
            im.getPtr()[i] = 0.25f * static_cast<float>(static_cast<int>(i % 41) - 20);
            expected += im.getPtr()[i];
        }

        double sum = 1.0;
        CudaCall_Sum::run(ImageView<float>(im), sum, CPU);
        TEST_ASSERT_MSG(sum == expected, "Sum float should match the sequential double sum");
    }

    {
        ImageView<uint8_t> empty;
        uint64_t sum = 123;
        CudaCall_Sum::run(empty, sum, CPU);
        TEST_ASSERT_MSG(sum == 0, "Sum of an empty image should be 0");
    }

    return true;
}

bool test_cpu_min_max()
{
    Vec<std::size_t> dims(32, 32, 10);

    // Non-zero minimum: values strictly in [10, 209]
    {
        ImageOwner<uint8_t> im(dims, 1, 1);
        for (std::size_t i = 0; i < im.getNumElements(); ++i)
            im.getPtr()[i] = static_cast<uint8_t>(10 + (i % 200));

        uint8_t mn = 0, mx = 0;
        CudaCall_GetMinMax::run(ImageView<uint8_t>(im), mn, mx, CPU);

        TEST_ASSERT_MSG(mn == 10, "Minimum value should be 10 for [10, 209] data");
        TEST_ASSERT_MSG(mx == 209, "Maximum value should be 209 for [10, 209] data");
    }

    // Small image (1024 elements)
    {
        Vec<std::size_t> smallDims(16, 16, 4);
        ImageOwner<uint8_t> im(smallDims, 1, 1);
        for (std::size_t i = 0; i < im.getNumElements(); ++i)
            im.getPtr()[i] = static_cast<uint8_t>(10 + (i % 200));

        uint8_t mn = 0, mx = 0;
        CudaCall_GetMinMax::run(ImageView<uint8_t>(im), mn, mx, CPU);

        TEST_ASSERT_MSG(mn == 10, "Minimum value should be 10 for small [10, 209] image");
        TEST_ASSERT_MSG(mx == 209, "Maximum value should be 209 for small [10, 209] image");
    }

    // Odd element count (1105) with signed float data; the extremes sit in
    // the last elements so a dropped tail is detected
    {
        Vec<std::size_t> oddDims(17, 13, 5);
        ImageOwner<float> im(oddDims, 1, 1);
        const std::size_t n = im.getNumElements();
        for (std::size_t i = 0; i < n; ++i)
            im.getPtr()[i] = static_cast<float>(i % 50) - 25.0f;
        im.getPtr()[n - 1] = -42.5f;
        im.getPtr()[n - 2] = 123.25f;

        float mn = 0.0f, mx = 0.0f;
        CudaCall_GetMinMax::run(ImageView<float>(im), mn, mx, CPU);

        TEST_ASSERT_MSG(mn == -42.5f, "Minimum value should be -42.5 for float image");
        TEST_ASSERT_MSG(mx == 123.25f, "Maximum value should be 123.25 for float image");
    }

    // Empty input leaves the (max, lowest) initial values
    {
        ImageView<uint8_t> empty;
        uint8_t mn = 7, mx = 7;
        CudaCall_GetMinMax::run(empty, mn, mx, CPU);

        TEST_ASSERT_MSG(mn == 255, "Minimum of an empty uint8 image should stay at the type max");
        TEST_ASSERT_MSG(mx == 0, "Maximum of an empty uint8 image should stay at the type lowest");
    }

    return true;
}

bool test_cpu_multiply_sum_odd_kernel()
{
    // An impulse of 27 under a 3x3x3 box kernel becomes a 3x3x3 block of 1s
    Vec<std::size_t> dims(7, 7, 5);
    ImageOwner<float> imIn(0.0f, dims, 1, 1);
    ImageOwner<float> imOut(-1.0f, dims, 1, 1);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);

    imIn.getPtr()[voxelIdx(dims, 3, 3, 2)] = 27.0f;

    ImageView<float> outView(imOut);
    CudaCall_MultiplySum::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 1, CPU);

    for (std::size_t z = 0; z < dims.z; ++z)
    {
        for (std::size_t y = 0; y < dims.y; ++y)
        {
            for (std::size_t x = 0; x < dims.x; ++x)
            {
                const bool inBlock = (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 1 && z <= 3);
                const float expected = (inBlock) ? (1.0f) : (0.0f);
                TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, x, y, z)] == expected, "MultiplySum 3x3x3 should spread an impulse over its 3x3x3 neighborhood");
            }
        }
    }

    return true;
}

bool test_cpu_multiply_sum_even_kernel()
{
    Vec<std::size_t> dims(8, 8, 6);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(4, 4, 2), 1, 1);

    // An even kernel samples at half-voxel positions, which resolve to the
    // voxel below: a 4-wide axis covers [c-2, c+1] and a 2-wide axis [c-1, c].
    {
        ImageOwner<float> imIn(0.0f, dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        imIn.getPtr()[voxelIdx(dims, 4, 4, 3)] = 32.0f;

        ImageView<float> outView(imOut);
        CudaCall_MultiplySum::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t z = 0; z < dims.z; ++z)
        {
            for (std::size_t y = 0; y < dims.y; ++y)
            {
                for (std::size_t x = 0; x < dims.x; ++x)
                {
                    const bool inBlock = (x >= 3 && x <= 6 && y >= 3 && y <= 6 && z >= 3 && z <= 4);
                    const float expected = (inBlock) ? (1.0f) : (0.0f);
                    TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, x, y, z)] == expected, "MultiplySum 4x4x2 should spread an impulse over [c-2,c+1]x[c-2,c+1]x[c-1,c]");
                }
            }
        }
    }

    // Constant image: the interior and the high corner are preserved. At the
    // low corner the taps that fall below the image (betaPos < 0) read zero
    // but keep their kernel weight, so only 2*2*1 of the 3*3*2 counted taps
    // contribute: 9 * 4 / 18 = 2. This pins the current GPU behavior.
    {
        ImageOwner<float> imIn(9.0f, dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);

        ImageView<float> outView(imOut);
        CudaCall_MultiplySum::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 4, 4, 3)] == 9.0f, "MultiplySum 4x4x2 should preserve a constant image in the interior");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 7, 7, 5)] == 9.0f, "MultiplySum 4x4x2 should preserve a constant image at the high corner");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 0, 0, 0)] == 2.0f, "MultiplySum 4x4x2 low corner should be 9 * 4 / 18 = 2");
    }

    return true;
}

bool test_cpu_multiply_sum_iterations()
{
    // 1D box filter applied twice: [.. 9 ..] -> [.. 3 3 3 ..] -> [.. 1 2 3 2 1 ..]
    Vec<std::size_t> dims(9, 1, 1);
    ImageOwner<float> imIn(0.0f, dims, 1, 1);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);
    imIn.getPtr()[4] = 9.0f;

    {
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        ImageView<float> outView(imOut);
        CudaCall_MultiplySum::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 2, CPU);

        const float expected[9] = { 0.0f, 0.0f, 1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 0.0f, 0.0f };
        for (std::size_t i = 0; i < 9; ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == expected[i], "MultiplySum with numIterations = 2 should apply the kernel twice");
    }

    // Zero iterations returns the input unchanged
    {
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        ImageView<float> outView(imOut);
        CudaCall_MultiplySum::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 0, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "MultiplySum with numIterations = 0 should return the input");
    }

    return true;
}

bool test_cpu_multiply_sum_multi_channel()
{
    // 5D image whose (channel, frame) volumes are each a different constant.
    // Every volume must come back unchanged: volumes are filtered
    // independently and truncated border neighborhoods are renormalized.
    Vec<std::size_t> dims(5, 5, 3);
    const unsigned char NUM_CHAN = 2;
    const unsigned int NUM_FRAMES = 2;
    ImageOwner<uint16_t> imIn(dims, NUM_CHAN, NUM_FRAMES);
    ImageOwner<uint16_t> imOut(uint16_t(0), dims, NUM_CHAN, NUM_FRAMES);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);

    const std::size_t volSize = dims.product();
    for (unsigned int frame = 0; frame < NUM_FRAMES; ++frame)
    {
        for (unsigned int chan = 0; chan < NUM_CHAN; ++chan)
        {
            const uint16_t val = static_cast<uint16_t>(10 * (chan + 1) + 100 * frame);
            uint16_t* vol = imIn.getPtr() + (chan + frame * NUM_CHAN) * volSize;
            std::fill(vol, vol + volSize, val);
        }
    }

    ImageView<uint16_t> outView(imOut);
    CudaCall_MultiplySum::run(ImageView<uint16_t>(imIn), outView, ImageView<float>(kernel), 1, CPU);

    TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "MultiplySum should filter each (channel, frame) volume independently");

    return true;
}

bool test_cpu_multiply_sum_constant_border()
{
    // Border neighborhoods are truncated, and renormalizing by the kernel
    // weight inside the image keeps a constant image constant everywhere.
    Vec<std::size_t> dims(6, 5, 4);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);

    {
        ImageOwner<uint8_t> imIn(uint8_t(7), dims, 1, 1);
        ImageOwner<uint8_t> imOut(uint8_t(0), dims, 1, 1);

        ImageView<uint8_t> outView(imOut);
        CudaCall_MultiplySum::run(ImageView<uint8_t>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "MultiplySum should preserve a constant uint8 image, borders included");
    }

    {
        ImageOwner<double> imIn(12.5, dims, 1, 1);
        ImageOwner<double> imOut(0.0, dims, 1, 1);

        ImageView<double> outView(imOut);
        CudaCall_MultiplySum::run(ImageView<double>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "MultiplySum should preserve a constant double image, borders included");
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// MeanFilter

bool test_cpu_mean_filter_odd_kernel()
{
    Vec<std::size_t> dims(7, 7, 5);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);

    // An impulse of 27 under a 3x3x3 mean becomes a 3x3x3 block of 1s
    {
        ImageOwner<float> imIn(0.0f, dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        imIn.getPtr()[voxelIdx(dims, 3, 3, 2)] = 27.0f;

        ImageView<float> outView(imOut);
        CudaCall_MeanFilter::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t z = 0; z < dims.z; ++z)
        {
            for (std::size_t y = 0; y < dims.y; ++y)
            {
                for (std::size_t x = 0; x < dims.x; ++x)
                {
                    const bool inBlock = (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 1 && z <= 3);
                    const float expected = (inBlock) ? (1.0f) : (0.0f);
                    TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, x, y, z)] == expected, "MeanFilter 3x3x3 should spread an impulse over its 3x3x3 neighborhood");
                }
            }
        }
    }

    // Truncated border neighborhoods divide by the taps inside the image
    {
        ImageOwner<uint8_t> imIn(uint8_t(7), dims, 1, 1);
        ImageOwner<uint8_t> imOut(uint8_t(0), dims, 1, 1);

        ImageView<uint8_t> outView(imOut);
        CudaCall_MeanFilter::run(ImageView<uint8_t>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "MeanFilter should preserve a constant uint8 image, borders included");
    }

    // The sum is kernel-weighted but divided by the tap count (not the
    // kernel weight), so a kernel of 2s doubles a constant image
    {
        ImageOwner<float> twos(2.0f, Vec<std::size_t>(3, 3, 3), 1, 1);
        ImageOwner<float> imIn(5.0f, dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);

        ImageView<float> outView(imOut);
        CudaCall_MeanFilter::run(ImageView<float>(imIn), outView, ImageView<float>(twos), 1, CPU);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == 10.0f, "MeanFilter with a kernel of 2s should double a constant image");
    }

    return true;
}

bool test_cpu_mean_filter_even_kernel()
{
    // Even kernels sample at half-voxel positions, which resolve to the voxel
    // below: a 4-wide axis covers [c-2, c+1] and a 2-wide axis [c-1, c].
    Vec<std::size_t> dims(8, 8, 6);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(4, 4, 2), 1, 1);

    {
        ImageOwner<float> imIn(0.0f, dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        imIn.getPtr()[voxelIdx(dims, 4, 4, 3)] = 32.0f;

        ImageView<float> outView(imOut);
        CudaCall_MeanFilter::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t z = 0; z < dims.z; ++z)
        {
            for (std::size_t y = 0; y < dims.y; ++y)
            {
                for (std::size_t x = 0; x < dims.x; ++x)
                {
                    const bool inBlock = (x >= 3 && x <= 6 && y >= 3 && y <= 6 && z >= 3 && z <= 4);
                    const float expected = (inBlock) ? (1.0f) : (0.0f);
                    TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, x, y, z)] == expected, "MeanFilter 4x4x2 should spread an impulse over [c-2,c+1]x[c-2,c+1]x[c-1,c]");
                }
            }
        }
    }

    // Constant image: preserved in the interior and at the high corner. At
    // the low corner the taps below the image read zero but are still
    // counted, so only 2*2*1 of the 3*3*2 taps contribute: 9 * 4 / 18 = 2.
    // This pins the current GPU behavior.
    {
        ImageOwner<float> imIn(9.0f, dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);

        ImageView<float> outView(imOut);
        CudaCall_MeanFilter::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 4, 4, 3)] == 9.0f, "MeanFilter 4x4x2 should preserve a constant image in the interior");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 7, 7, 5)] == 9.0f, "MeanFilter 4x4x2 should preserve a constant image at the high corner");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 0, 0, 0)] == 2.0f, "MeanFilter 4x4x2 low corner should be 9 * 4 / 18 = 2");
    }

    return true;
}

bool test_cpu_mean_filter_iterations()
{
    // 1D mean applied twice: [.. 9 ..] -> [.. 3 3 3 ..] -> [.. 1 2 3 2 1 ..]
    Vec<std::size_t> dims(9, 1, 1);
    ImageOwner<float> imIn(0.0f, dims, 1, 1);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);
    imIn.getPtr()[4] = 9.0f;

    {
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        ImageView<float> outView(imOut);
        CudaCall_MeanFilter::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 2, CPU);

        const float expected[9] = { 0.0f, 0.0f, 1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 0.0f, 0.0f };
        for (std::size_t i = 0; i < 9; ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == expected[i], "MeanFilter with numIterations = 2 should apply the kernel twice");
    }

    // Zero iterations returns the input unchanged
    {
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        ImageView<float> outView(imOut);
        CudaCall_MeanFilter::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 0, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "MeanFilter with numIterations = 0 should return the input");
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// MinFilter / MaxFilter

bool test_cpu_min_max_filter_odd_kernel()
{
    Vec<std::size_t> dims(7, 7, 5);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);

    // MaxFilter dilates a bright voxel into a 3x3x3 block; MinFilter erodes
    // a dark voxel into one. Truncated border neighborhoods add nothing.
    ImageOwner<uint8_t> bright(uint8_t(0), dims, 1, 1);
    ImageOwner<uint8_t> dark(uint8_t(50), dims, 1, 1);
    bright.getPtr()[voxelIdx(dims, 3, 3, 2)] = 200;
    dark.getPtr()[voxelIdx(dims, 3, 3, 2)] = 5;

    ImageOwner<uint8_t> maxOut(uint8_t(77), dims, 1, 1);
    ImageOwner<uint8_t> minOut(uint8_t(77), dims, 1, 1);
    ImageView<uint8_t> maxView(maxOut);
    ImageView<uint8_t> minView(minOut);
    CudaCall_MaxFilter::run(ImageView<uint8_t>(bright), maxView, ImageView<float>(kernel), 1, CPU);
    CudaCall_MinFilter::run(ImageView<uint8_t>(dark), minView, ImageView<float>(kernel), 1, CPU);

    for (std::size_t z = 0; z < dims.z; ++z)
    {
        for (std::size_t y = 0; y < dims.y; ++y)
        {
            for (std::size_t x = 0; x < dims.x; ++x)
            {
                const bool inBlock = (x >= 2 && x <= 4 && y >= 2 && y <= 4 && z >= 1 && z <= 3);
                const std::size_t idx = voxelIdx(dims, x, y, z);
                TEST_ASSERT_MSG(maxOut.getPtr()[idx] == ((inBlock) ? (200) : (0)), "MaxFilter 3x3x3 should dilate a bright voxel into a 3x3x3 block");
                TEST_ASSERT_MSG(minOut.getPtr()[idx] == ((inBlock) ? (5) : (50)), "MinFilter 3x3x3 should erode a dark voxel into a 3x3x3 block");
            }
        }
    }

    return true;
}

bool test_cpu_min_max_filter_even_kernel()
{
    // A 4-wide axis covers [c-2, c+1] and a 2-wide axis [c-1, c] (see the
    // MultiplySum even-kernel test)
    Vec<std::size_t> dims(8, 8, 6);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(4, 4, 2), 1, 1);

    ImageOwner<uint8_t> bright(uint8_t(0), dims, 1, 1);
    ImageOwner<uint8_t> dark(uint8_t(50), dims, 1, 1);
    bright.getPtr()[voxelIdx(dims, 4, 4, 3)] = 200;
    dark.getPtr()[voxelIdx(dims, 4, 4, 3)] = 5;

    ImageOwner<uint8_t> maxOut(uint8_t(77), dims, 1, 1);
    ImageOwner<uint8_t> minOut(uint8_t(77), dims, 1, 1);
    ImageView<uint8_t> maxView(maxOut);
    ImageView<uint8_t> minView(minOut);
    CudaCall_MaxFilter::run(ImageView<uint8_t>(bright), maxView, ImageView<float>(kernel), 1, CPU);
    CudaCall_MinFilter::run(ImageView<uint8_t>(dark), minView, ImageView<float>(kernel), 1, CPU);

    for (std::size_t z = 0; z < dims.z; ++z)
    {
        for (std::size_t y = 0; y < dims.y; ++y)
        {
            for (std::size_t x = 0; x < dims.x; ++x)
            {
                const bool inBlock = (x >= 3 && x <= 6 && y >= 3 && y <= 6 && z >= 3 && z <= 4);
                const std::size_t idx = voxelIdx(dims, x, y, z);
                TEST_ASSERT_MSG(maxOut.getPtr()[idx] == ((inBlock) ? (200) : (0)), "MaxFilter 4x4x2 should dilate a bright voxel over [c-2,c+1]x[c-2,c+1]x[c-1,c]");

                // Low-edge voxels have taps below the image, which read zero
                // and win the minimum. This pins the current GPU behavior.
                const bool lowEdge = (x < 2 || y < 2 || z < 1);
                const uint8_t expectedMin = (lowEdge) ? (0) : ((inBlock) ? (5) : (50));
                TEST_ASSERT_MSG(minOut.getPtr()[idx] == expectedMin, "MinFilter 4x4x2 should erode a dark voxel over its block and read zero below the low edges");
            }
        }
    }

    return true;
}

bool test_cpu_min_max_filter_iterations()
{
    // Two passes of a 3-wide kernel reach two voxels to each side
    Vec<std::size_t> dims(9, 1, 1);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);

    ImageOwner<int16_t> bright(int16_t(-3), dims, 1, 1);
    ImageOwner<int16_t> dark(int16_t(40), dims, 1, 1);
    bright.getPtr()[4] = 12;
    dark.getPtr()[4] = -8;

    {
        ImageOwner<int16_t> maxOut(int16_t(0), dims, 1, 1);
        ImageOwner<int16_t> minOut(int16_t(0), dims, 1, 1);
        ImageView<int16_t> maxView(maxOut);
        ImageView<int16_t> minView(minOut);
        CudaCall_MaxFilter::run(ImageView<int16_t>(bright), maxView, ImageView<float>(kernel), 2, CPU);
        CudaCall_MinFilter::run(ImageView<int16_t>(dark), minView, ImageView<float>(kernel), 2, CPU);

        for (std::size_t i = 0; i < 9; ++i)
        {
            const bool reached = (i >= 2 && i <= 6);
            TEST_ASSERT_MSG(maxOut.getPtr()[i] == ((reached) ? (12) : (-3)), "MaxFilter with numIterations = 2 should dilate twice");
            TEST_ASSERT_MSG(minOut.getPtr()[i] == ((reached) ? (-8) : (40)), "MinFilter with numIterations = 2 should erode twice");
        }
    }

    // Zero iterations returns the input unchanged
    {
        ImageOwner<int16_t> maxOut(int16_t(0), dims, 1, 1);
        ImageOwner<int16_t> minOut(int16_t(0), dims, 1, 1);
        ImageView<int16_t> maxView(maxOut);
        ImageView<int16_t> minView(minOut);
        CudaCall_MaxFilter::run(ImageView<int16_t>(bright), maxView, ImageView<float>(kernel), 0, CPU);
        CudaCall_MinFilter::run(ImageView<int16_t>(dark), minView, ImageView<float>(kernel), 0, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(bright, maxOut) == 0.0, "MaxFilter with numIterations = 0 should return the input");
        TEST_ASSERT_MSG(maxAbsDiff(dark, minOut) == 0.0, "MinFilter with numIterations = 0 should return the input");
    }

    return true;
}

bool test_cpu_min_max_filter_weighted_kernel()
{
    // Non-zero weights multiply the pixel before comparing; zero weights are
    // skipped. Kernel [0.5, 0, 2]: out[p] = min/max(0.5 * in[p-1], 2 * in[p+1])
    {
        const std::size_t N = 9;
        Vec<std::size_t> dims(N, 1, 1);
        ImageOwner<float> kernel(Vec<std::size_t>(3, 1, 1), 1, 1);
        kernel.getPtr()[0] = 0.5f;
        kernel.getPtr()[1] = 0.0f;
        kernel.getPtr()[2] = 2.0f;

        ImageOwner<float> imIn(dims, 1, 1);
        for (std::size_t i = 0; i < N; ++i)
            imIn.getPtr()[i] = static_cast<float>(i + 1);

        ImageOwner<float> maxOut(-1.0f, dims, 1, 1);
        ImageOwner<float> minOut(-1.0f, dims, 1, 1);
        ImageView<float> maxView(maxOut);
        ImageView<float> minView(minOut);
        CudaCall_MaxFilter::run(ImageView<float>(imIn), maxView, ImageView<float>(kernel), 1, CPU);
        CudaCall_MinFilter::run(ImageView<float>(imIn), minView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t p = 0; p < N; ++p)
        {
            // Neighbors outside the image are not visited
            const bool hasLeft = (p >= 1);
            const bool hasRight = (p + 1 < N);
            const float left = (hasLeft) ? (0.5f * imIn.getPtr()[p - 1]) : (0.0f);
            const float right = (hasRight) ? (2.0f * imIn.getPtr()[p + 1]) : (0.0f);

            const float expectedMax = (hasLeft && hasRight) ? (std::max(left, right)) : ((hasLeft) ? (left) : (right));
            const float expectedMin = (hasLeft && hasRight) ? (std::min(left, right)) : ((hasLeft) ? (left) : (right));

            TEST_ASSERT_MSG(maxOut.getPtr()[p] == expectedMax, "MaxFilter should weight each neighbor by its kernel value and skip zero weights");
            TEST_ASSERT_MSG(minOut.getPtr()[p] == expectedMin, "MinFilter should weight each neighbor by its kernel value and skip zero weights");
        }
    }

    // Weighted values saturate at the output type's range
    {
        Vec<std::size_t> dims(4, 3, 2);
        ImageOwner<uint8_t> imIn(uint8_t(200), dims, 1, 1);
        ImageOwner<uint8_t> maxOut(uint8_t(0), dims, 1, 1);
        ImageOwner<uint8_t> minOut(uint8_t(0), dims, 1, 1);
        ImageOwner<float> two(2.0f, Vec<std::size_t>(1, 1, 1), 1, 1);
        ImageOwner<float> half(0.5f, Vec<std::size_t>(1, 1, 1), 1, 1);

        ImageView<uint8_t> maxView(maxOut);
        ImageView<uint8_t> minView(minOut);
        CudaCall_MaxFilter::run(ImageView<uint8_t>(imIn), maxView, ImageView<float>(two), 1, CPU);
        CudaCall_MinFilter::run(ImageView<uint8_t>(imIn), minView, ImageView<float>(half), 1, CPU);

        for (std::size_t i = 0; i < imIn.getNumElements(); ++i)
        {
            TEST_ASSERT_MSG(maxOut.getPtr()[i] == 255, "MaxFilter uint8 should clamp 200 * 2 to 255");
            TEST_ASSERT_MSG(minOut.getPtr()[i] == 100, "MinFilter uint8 should scale 200 * 0.5 to 100");
        }
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// MedianFilter

bool test_cpu_median_filter_odd_kernel()
{
    // A single outlier never reaches the median, truncated borders included
    {
        Vec<std::size_t> dims(7, 7, 5);
        ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);
        ImageOwner<uint8_t> imIn(uint8_t(10), dims, 1, 1);
        ImageOwner<uint8_t> imOut(uint8_t(0), dims, 1, 1);
        imIn.getPtr()[voxelIdx(dims, 3, 3, 2)] = 255;

        ImageView<uint8_t> outView(imOut);
        CudaCall_MedianFilter::run(ImageView<uint8_t>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == 10, "MedianFilter 3x3x3 should remove a single outlier");
    }

    // 1D ordering. The two-value border neighborhoods return the upper value.
    {
        const std::size_t N = 7;
        const int16_t input[N] = { 5, 1, 4, 2, 3, 9, 7 };
        const int16_t expected[N] = { 5, 4, 2, 3, 3, 7, 9 };

        Vec<std::size_t> dims(N, 1, 1);
        ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);
        ImageOwner<int16_t> imIn(dims, 1, 1);
        ImageOwner<int16_t> imOut(int16_t(0), dims, 1, 1);
        std::copy(input, input + N, imIn.getPtr());

        ImageView<int16_t> outView(imOut);
        CudaCall_MedianFilter::run(ImageView<int16_t>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t i = 0; i < N; ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == expected[i], "MedianFilter 3x1x1 should return the middle of each neighborhood");
    }

    return true;
}

bool test_cpu_median_filter_even_kernel()
{
    // A 4-wide axis covers [c-2, c+1] and a 2-wide axis [c-1, c]. An even
    // number of values returns the upper of the two middle values.
    Vec<std::size_t> dims(8, 8, 6);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(4, 4, 2), 1, 1);

    // Ramp along x (value = x + 1). Away from the low edges the x values of
    // a neighborhood are {x-1, x, x+1, x+2} in equal numbers, so the upper
    // median is x + 1; at the high edge they are {x-1, x, x+1} and it is x.
    {
        ImageOwner<uint16_t> imIn(dims, 1, 1);
        ImageOwner<uint16_t> imOut(uint16_t(0), dims, 1, 1);
        for (std::size_t z = 0; z < dims.z; ++z)
            for (std::size_t y = 0; y < dims.y; ++y)
                for (std::size_t x = 0; x < dims.x; ++x)
                    imIn.getPtr()[voxelIdx(dims, x, y, z)] = static_cast<uint16_t>(x + 1);

        ImageView<uint16_t> outView(imOut);
        CudaCall_MedianFilter::run(ImageView<uint16_t>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t z = 1; z < dims.z; ++z)
        {
            for (std::size_t y = 2; y < dims.y; ++y)
            {
                for (std::size_t x = 2; x < dims.x; ++x)
                {
                    const uint16_t expected = static_cast<uint16_t>((x == dims.x - 1) ? (x) : (x + 1));
                    TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, x, y, z)] == expected, "MedianFilter 4x4x2 should return the upper median of an x ramp");
                }
            }
        }
    }

    // Constant image: preserved in the interior and at the high corner. At
    // the low corner 14 of the 18 taps fall below the image and read zero,
    // so the median is 0. This pins the current GPU behavior.
    {
        ImageOwner<uint16_t> imIn(uint16_t(10), dims, 1, 1);
        ImageOwner<uint16_t> imOut(uint16_t(77), dims, 1, 1);

        ImageView<uint16_t> outView(imOut);
        CudaCall_MedianFilter::run(ImageView<uint16_t>(imIn), outView, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 4, 4, 3)] == 10, "MedianFilter 4x4x2 should preserve a constant image in the interior");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 7, 7, 5)] == 10, "MedianFilter 4x4x2 should preserve a constant image at the high corner");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 0, 0, 0)] == 0, "MedianFilter 4x4x2 low corner should be 0 (14 of 18 taps read zero)");
    }

    return true;
}

bool test_cpu_median_filter_single_voxel_kernel()
{
    // 1x1x1 fast path: the input is returned as-is, whatever numIterations is
    Vec<std::size_t> dims(6, 5, 4);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(1, 1, 1), 1, 1);
    ImageOwner<uint16_t> imIn(dims, 2, 1);
    fillPattern(imIn);

    for (int numIterations = 0; numIterations <= 2; ++numIterations)
    {
        ImageOwner<uint16_t> imOut(uint16_t(0), dims, 2, 1);
        ImageView<uint16_t> outView(imOut);
        CudaCall_MedianFilter::run(ImageView<uint16_t>(imIn), outView, ImageView<float>(kernel), numIterations, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "MedianFilter 1x1x1 should return every channel of the input unchanged");
    }

    return true;
}

bool test_cpu_median_filter_iterations()
{
    // [5 1 4 2 3 9 7] -> [5 4 2 3 3 7 9] -> [5 4 3 3 3 7 9]
    const std::size_t N = 7;
    const int16_t input[N] = { 5, 1, 4, 2, 3, 9, 7 };
    const int16_t expected[N] = { 5, 4, 3, 3, 3, 7, 9 };

    Vec<std::size_t> dims(N, 1, 1);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);
    ImageOwner<int16_t> imIn(dims, 1, 1);
    std::copy(input, input + N, imIn.getPtr());

    {
        ImageOwner<int16_t> imOut(int16_t(0), dims, 1, 1);
        ImageView<int16_t> outView(imOut);
        CudaCall_MedianFilter::run(ImageView<int16_t>(imIn), outView, ImageView<float>(kernel), 2, CPU);

        for (std::size_t i = 0; i < N; ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == expected[i], "MedianFilter with numIterations = 2 should apply the kernel twice");
    }

    // Zero iterations returns the input unchanged
    {
        ImageOwner<int16_t> imOut(int16_t(0), dims, 1, 1);
        ImageView<int16_t> outView(imOut);
        CudaCall_MedianFilter::run(ImageView<int16_t>(imIn), outView, ImageView<float>(kernel), 0, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "MedianFilter with numIterations = 0 should return the input");
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// Gaussian

bool test_cpu_gaussian_3d()
{
    // Kernel extents are 11 x 7 x 5 for these sigmas
    const Vec<double> sigmas(2.0, 1.5, 1.0);
    Vec<std::size_t> dims(21, 15, 11);

    // Constant images are preserved everywhere: truncated border
    // neighborhoods are renormalized by the kernel weight inside the image
    {
        ImageOwner<float> imIn(10.0f, dims, 1, 1);
        ImageOwner<float> imOut = cpuGaussian(imIn, sigmas, 1);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) <= FLOAT_TOLERANCE, "Gaussian should preserve a constant float image, borders included");

        // The float result is truncated to the integer type, so the constant
        // must come back exactly (not as 6.9999...)
        ImageOwner<uint8_t> imU8(uint8_t(7), dims, 1, 1);
        ImageOwner<uint8_t> outU8(uint8_t(0), dims, 1, 1);
        ImageView<uint8_t> outView(outU8);
        CudaCall_Gaussian::run(ImageView<uint8_t>(imU8), outView, sigmas, 1, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imU8, outU8) == 0.0, "Gaussian should preserve a constant uint8 image, borders included");
    }

    // Interior impulse: no neighborhood that sees it is truncated, so the
    // response is the (unit-sum) kernel itself and energy is preserved
    {
        const float IMPULSE = 100.0f;
        ImageOwner<float> imIn(0.0f, dims, 1, 1);
        imIn.getPtr()[voxelIdx(dims, 10, 7, 5)] = IMPULSE;

        ImageOwner<float> imOut = cpuGaussian(imIn, sigmas, 1);
        const float* out = imOut.getPtr();

        double total = 0.0;
        float peak = 0.0f;
        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
        {
            total += out[i];
            peak = std::max(peak, out[i]);
            TEST_ASSERT_MSG(out[i] >= 0.0f, "Gaussian of a non-negative image should be non-negative");
        }

        if (std::abs(total - IMPULSE) > 1e-3)
        {
            printf("[FAILED] Gaussian impulse energy: sum = %.9g, expected %.9g\n", total, static_cast<double>(IMPULSE));
            return false;
        }

        const float center = out[voxelIdx(dims, 10, 7, 5)];
        TEST_ASSERT_MSG(center == peak && center > 0.0f, "Gaussian impulse response should peak at the impulse");

        // Symmetric along each axis
        TEST_ASSERT_MSG(std::abs(out[voxelIdx(dims, 9, 7, 5)] - out[voxelIdx(dims, 11, 7, 5)]) <= 1e-6, "Gaussian impulse response should be symmetric in x");
        TEST_ASSERT_MSG(std::abs(out[voxelIdx(dims, 10, 6, 5)] - out[voxelIdx(dims, 10, 8, 5)]) <= 1e-6, "Gaussian impulse response should be symmetric in y");
        TEST_ASSERT_MSG(std::abs(out[voxelIdx(dims, 10, 7, 4)] - out[voxelIdx(dims, 10, 7, 6)]) <= 1e-6, "Gaussian impulse response should be symmetric in z");

        // Each sigma is applied along its own axis: wider sigma, slower falloff
        TEST_ASSERT_MSG(out[voxelIdx(dims, 11, 7, 5)] > out[voxelIdx(dims, 10, 8, 5)], "Gaussian should fall off slower in x (sigma 2.0) than in y (sigma 1.5)");
        TEST_ASSERT_MSG(out[voxelIdx(dims, 10, 8, 5)] > out[voxelIdx(dims, 10, 7, 6)], "Gaussian should fall off slower in y (sigma 1.5) than in z (sigma 1.0)");

        // The support is exactly the 11 x 7 x 5 kernel extent
        TEST_ASSERT_MSG(out[voxelIdx(dims, 15, 7, 5)] > 0.0f && out[voxelIdx(dims, 16, 7, 5)] == 0.0f, "Gaussian sigma 2.0 should reach 5 voxels in x");
        TEST_ASSERT_MSG(out[voxelIdx(dims, 10, 10, 5)] > 0.0f && out[voxelIdx(dims, 10, 11, 5)] == 0.0f, "Gaussian sigma 1.5 should reach 3 voxels in y");
        TEST_ASSERT_MSG(out[voxelIdx(dims, 10, 7, 7)] > 0.0f && out[voxelIdx(dims, 10, 7, 8)] == 0.0f, "Gaussian sigma 1.0 should reach 2 voxels in z");
    }

    return true;
}

bool test_cpu_gaussian_zero_sigma()
{
    // A zero sigma leaves its axis untouched (a single-tap kernel of 1)
    const Vec<double> sigmas(2.0, 2.0, 0.0);
    Vec<std::size_t> dims(15, 15, 4);
    const std::size_t sliceSize = dims.x * dims.y;

    // Every z slice is a different constant: nothing may leak between slices
    {
        ImageOwner<float> imIn(dims, 1, 1);
        for (std::size_t z = 0; z < dims.z; ++z)
            std::fill(imIn.getPtr() + z * sliceSize, imIn.getPtr() + (z + 1) * sliceSize, 10.0f * static_cast<float>(z + 1));

        ImageOwner<float> imOut = cpuGaussian(imIn, sigmas, 1);

        TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) <= FLOAT_TOLERANCE, "Gaussian with sigma z = 0 should not blur across z");
    }

    // An impulse spreads within its own z slice only
    {
        ImageOwner<float> imIn(0.0f, dims, 1, 1);
        imIn.getPtr()[voxelIdx(dims, 7, 7, 1)] = 100.0f;

        ImageOwner<float> imOut = cpuGaussian(imIn, sigmas, 1);

        for (std::size_t z = 0; z < dims.z; ++z)
        {
            for (std::size_t i = 0; i < sliceSize; ++i)
            {
                if (z != 1)
                    TEST_ASSERT_MSG(imOut.getPtr()[z * sliceSize + i] == 0.0f, "Gaussian with sigma z = 0 should leave other z slices at exactly 0");
            }
        }

        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 8, 8, 1)] > 0.0f, "Gaussian with sigma z = 0 should still blur in x and y");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 7, 7, 1)] < 100.0f, "Gaussian with sigma z = 0 should spread the impulse in x and y");
    }

    return true;
}

bool test_cpu_gaussian_iterations()
{
    const Vec<double> sigmas(1.0, 1.0, 1.0);
    Vec<std::size_t> dims(12, 10, 6);
    ImageOwner<float> imIn(dims, 1, 1);
    fillPattern(imIn);

    // Two iterations are exactly one iteration applied twice (the passes
    // stay in float, so nothing is lost between the two single runs)
    ImageOwner<float> twoIterations = cpuGaussian(imIn, sigmas, 2);
    ImageOwner<float> once = cpuGaussian(imIn, sigmas, 1);
    ImageOwner<float> twice = cpuGaussian(once, sigmas, 1);

    TEST_ASSERT_MSG(maxAbsDiff(twoIterations, twice) == 0.0, "Gaussian with numIterations = 2 should equal two single-iteration runs");
    TEST_ASSERT_MSG(maxAbsDiff(once, twice) > 0.0, "A second Gaussian iteration should keep smoothing");

    // Zero iterations returns the input unchanged
    ImageOwner<float> noIterations = cpuGaussian(imIn, sigmas, 0);
    TEST_ASSERT_MSG(maxAbsDiff(imIn, noIterations) == 0.0, "Gaussian with numIterations = 0 should return the input");

    return true;
}

bool test_cpu_gaussian_multi_channel()
{
    // Each (channel, frame) volume is filtered independently: the 5D result
    // must equal filtering every volume on its own
    const Vec<double> sigmas(1.0, 1.5, 0.5);
    Vec<std::size_t> dims(9, 8, 5);
    const unsigned char NUM_CHAN = 3;
    const unsigned int NUM_FRAMES = 2;
    ImageOwner<float> imIn(dims, NUM_CHAN, NUM_FRAMES);
    fillPattern(imIn);

    ImageOwner<float> imOut = cpuGaussian(imIn, sigmas, 1);

    const std::size_t volSize = dims.product();
    for (std::size_t vol = 0; vol < static_cast<std::size_t>(NUM_CHAN) * NUM_FRAMES; ++vol)
    {
        ImageOwner<float> volOut = cpuGaussian(ImageView<float>(imIn.getPtr() + vol * volSize, dims), sigmas, 1);

        for (std::size_t i = 0; i < volSize; ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[vol * volSize + i] == volOut.getPtr()[i], "Gaussian should filter each (channel, frame) volume independently");
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// Closure / Opener

bool test_cpu_closure()
{
    // 3-wide structuring element on a line: MaxFilter passes, then MinFilter
    const std::size_t N = 11;
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);

    // A one-voxel dark hole (index 2) and a three-voxel dark gap (6..8)
    const uint8_t dark[N] = { 50, 50, 5, 50, 50, 50, 5, 5, 5, 50, 50 };
    const uint8_t holeFilled[N] = { 50, 50, 50, 50, 50, 50, 5, 5, 5, 50, 50 };
    const uint8_t allFilled[N] = { 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50 };

    TEST_ASSERT_MSG(lineFilterMatches(runClosure, dark, holeFilled, N, kernel, 1), "Closure should fill a dark hole narrower than the kernel and keep a gap as wide as it");
    TEST_ASSERT_MSG(lineFilterMatches(runClosure, dark, allFilled, N, kernel, 2), "Closure with numIterations = 2 should dilate twice, then erode twice (fills the 3-wide gap)");
    TEST_ASSERT_MSG(lineFilterMatches(runClosure, dark, dark, N, kernel, 0), "Closure with numIterations = 0 should return the input");

    // Bright features survive a closing untouched (they do not survive an
    // opening: this pins the dilate-then-erode order)
    const uint8_t bright[N] = { 10, 10, 200, 10, 10, 10, 200, 200, 200, 10, 10 };
    TEST_ASSERT_MSG(lineFilterMatches(runClosure, bright, bright, N, kernel, 1), "Closure should leave bright features unchanged");

    return true;
}

bool test_cpu_opener()
{
    // 3-wide structuring element on a line: MinFilter passes, then MaxFilter
    const std::size_t N = 11;
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);

    // A one-voxel bright spike (index 2) and a three-voxel bright bar (6..8)
    const uint8_t bright[N] = { 10, 10, 200, 10, 10, 10, 200, 200, 200, 10, 10 };
    const uint8_t spikeRemoved[N] = { 10, 10, 10, 10, 10, 10, 200, 200, 200, 10, 10 };
    const uint8_t allRemoved[N] = { 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 };

    TEST_ASSERT_MSG(lineFilterMatches(runOpener, bright, spikeRemoved, N, kernel, 1), "Opener should remove a bright spike narrower than the kernel and keep a bar as wide as it");
    TEST_ASSERT_MSG(lineFilterMatches(runOpener, bright, allRemoved, N, kernel, 2), "Opener with numIterations = 2 should erode twice, then dilate twice (removes the 3-wide bar)");
    TEST_ASSERT_MSG(lineFilterMatches(runOpener, bright, bright, N, kernel, 0), "Opener with numIterations = 0 should return the input");

    // Dark features survive an opening untouched (they do not survive a
    // closing: this pins the erode-then-dilate order)
    const uint8_t dark[N] = { 50, 50, 5, 50, 50, 50, 5, 5, 5, 50, 50 };
    TEST_ASSERT_MSG(lineFilterMatches(runOpener, dark, dark, N, kernel, 1), "Opener should leave dark features unchanged");

    return true;
}

bool test_cpu_closure_opener_multi_channel()
{
    // 5D image, 3x3x3 structuring element with a few skipped entries
    Vec<std::size_t> dims(9, 8, 5);
    const unsigned char NUM_CHAN = 2;
    const unsigned int NUM_FRAMES = 2;
    const int NUM_ITERATIONS = 2;
    ImageOwner<int16_t> imIn(dims, NUM_CHAN, NUM_FRAMES);
    ImageOwner<float> kernel(Vec<std::size_t>(3, 3, 3), 1, 1);
    fillPattern(imIn);
    fillBinaryKernel(kernel);

    ImageOwner<int16_t> closed(int16_t(0), dims, NUM_CHAN, NUM_FRAMES);
    ImageOwner<int16_t> opened(int16_t(0), dims, NUM_CHAN, NUM_FRAMES);
    ImageView<int16_t> closedView(closed);
    ImageView<int16_t> openedView(opened);
    CudaCall_Closure::run(ImageView<int16_t>(imIn), closedView, ImageView<float>(kernel), NUM_ITERATIONS, CPU);
    CudaCall_Opener::run(ImageView<int16_t>(imIn), openedView, ImageView<float>(kernel), NUM_ITERATIONS, CPU);

    // Closure is numIterations MaxFilter passes followed by numIterations
    // MinFilter passes; Opener is the reverse
    {
        ImageOwner<int16_t> dilated(int16_t(0), dims, NUM_CHAN, NUM_FRAMES);
        ImageOwner<int16_t> dilatedEroded(int16_t(0), dims, NUM_CHAN, NUM_FRAMES);
        ImageView<int16_t> dilatedView(dilated);
        ImageView<int16_t> dilatedErodedView(dilatedEroded);
        CudaCall_MaxFilter::run(ImageView<int16_t>(imIn), dilatedView, ImageView<float>(kernel), NUM_ITERATIONS, CPU);
        CudaCall_MinFilter::run(ImageView<int16_t>(dilated), dilatedErodedView, ImageView<float>(kernel), NUM_ITERATIONS, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(closed, dilatedEroded) == 0.0, "Closure should equal MaxFilter followed by MinFilter with the same numIterations");

        ImageOwner<int16_t> eroded(int16_t(0), dims, NUM_CHAN, NUM_FRAMES);
        ImageOwner<int16_t> erodedDilated(int16_t(0), dims, NUM_CHAN, NUM_FRAMES);
        ImageView<int16_t> erodedView(eroded);
        ImageView<int16_t> erodedDilatedView(erodedDilated);
        CudaCall_MinFilter::run(ImageView<int16_t>(imIn), erodedView, ImageView<float>(kernel), NUM_ITERATIONS, CPU);
        CudaCall_MaxFilter::run(ImageView<int16_t>(eroded), erodedDilatedView, ImageView<float>(kernel), NUM_ITERATIONS, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(opened, erodedDilated) == 0.0, "Opener should equal MinFilter followed by MaxFilter with the same numIterations");
        TEST_ASSERT_MSG(maxAbsDiff(closed, opened) > 0.0, "Closure and Opener should differ on a textured image");
    }

    // Each (channel, frame) volume is filtered independently: the 5D result
    // must equal filtering every volume on its own
    const std::size_t volSize = dims.product();
    for (std::size_t vol = 0; vol < static_cast<std::size_t>(NUM_CHAN) * NUM_FRAMES; ++vol)
    {
        ImageOwner<int16_t> volClosed(int16_t(0), dims, 1, 1);
        ImageOwner<int16_t> volOpened(int16_t(0), dims, 1, 1);
        ImageView<int16_t> volClosedView(volClosed);
        ImageView<int16_t> volOpenedView(volOpened);
        CudaCall_Closure::run(ImageView<int16_t>(imIn.getPtr() + vol * volSize, dims), volClosedView, ImageView<float>(kernel), NUM_ITERATIONS, CPU);
        CudaCall_Opener::run(ImageView<int16_t>(imIn.getPtr() + vol * volSize, dims), volOpenedView, ImageView<float>(kernel), NUM_ITERATIONS, CPU);

        for (std::size_t i = 0; i < volSize; ++i)
        {
            TEST_ASSERT_MSG(closed.getPtr()[vol * volSize + i] == volClosed.getPtr()[i], "Closure should filter each (channel, frame) volume independently");
            TEST_ASSERT_MSG(opened.getPtr()[vol * volSize + i] == volOpened.getPtr()[i], "Opener should filter each (channel, frame) volume independently");
        }
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// LoG

bool test_cpu_log_3d()
{
    // Kernel extents are 11 x 11 x 11 for these sigmas
    const Vec<double> sigmas(1.0, 1.0, 1.0);
    Vec<std::size_t> dims(15, 15, 13);

    // A constant image has no second derivative: the bias correction removes
    // the neighborhood mean, truncated border neighborhoods included
    {
        ImageOwner<float> imIn(10.0f, dims, 1, 1);
        ImageOwner<float> imOut = cpuLoG(imIn, sigmas);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
            TEST_ASSERT_MSG(std::abs(imOut.getPtr()[i]) <= FLOAT_TOLERANCE, "LoG of a constant image should be 0 everywhere, borders included");
    }

    // Interior impulse: the response is the (negated) Mexican hat
    {
        ImageOwner<float> imIn(0.0f, dims, 1, 1);
        imIn.getPtr()[voxelIdx(dims, 7, 7, 6)] = 100.0f;

        ImageOwner<float> imOut = cpuLoG(imIn, sigmas);
        const float* out = imOut.getPtr();

        TEST_ASSERT_MSG(out[voxelIdx(dims, 7, 7, 6)] < 0.0f, "LoG should be negative at the center of a bright impulse");
        TEST_ASSERT_MSG(out[voxelIdx(dims, 9, 7, 6)] > 0.0f, "LoG should turn positive two sigmas away from a bright impulse");

        // Symmetric along each axis
        TEST_ASSERT_MSG(std::abs(out[voxelIdx(dims, 6, 7, 6)] - out[voxelIdx(dims, 8, 7, 6)]) <= FLOAT_TOLERANCE, "LoG impulse response should be symmetric in x");
        TEST_ASSERT_MSG(std::abs(out[voxelIdx(dims, 7, 6, 6)] - out[voxelIdx(dims, 7, 8, 6)]) <= FLOAT_TOLERANCE, "LoG impulse response should be symmetric in y");
        TEST_ASSERT_MSG(std::abs(out[voxelIdx(dims, 7, 7, 5)] - out[voxelIdx(dims, 7, 7, 7)]) <= FLOAT_TOLERANCE, "LoG impulse response should be symmetric in z");

        // Equal sigmas: the same response along every axis
        TEST_ASSERT_MSG(std::abs(out[voxelIdx(dims, 8, 7, 6)] - out[voxelIdx(dims, 7, 8, 6)]) <= FLOAT_TOLERANCE, "LoG with equal sigmas should respond equally in x and y");
        TEST_ASSERT_MSG(std::abs(out[voxelIdx(dims, 8, 7, 6)] - out[voxelIdx(dims, 7, 7, 7)]) <= FLOAT_TOLERANCE, "LoG with equal sigmas should respond equally in x and z");

        // The support is exactly the 11-voxel kernel extent (5 to each side)
        TEST_ASSERT_MSG(out[voxelIdx(dims, 12, 7, 6)] != 0.0f && out[voxelIdx(dims, 13, 7, 6)] == 0.0f, "LoG sigma 1.0 should reach 5 voxels in x");
        TEST_ASSERT_MSG(out[voxelIdx(dims, 7, 12, 6)] != 0.0f && out[voxelIdx(dims, 7, 13, 6)] == 0.0f, "LoG sigma 1.0 should reach 5 voxels in y");
        TEST_ASSERT_MSG(out[voxelIdx(dims, 7, 7, 11)] != 0.0f && out[voxelIdx(dims, 7, 7, 12)] == 0.0f, "LoG sigma 1.0 should reach 5 voxels in z");
    }

    return true;
}

bool test_cpu_log_zero_sigma()
{
    Vec<std::size_t> dims(15, 13, 4);
    const std::size_t sliceSize = dims.x * dims.y;
    ImageOwner<float> imIn(dims, 1, 1);
    fillPattern(imIn);

    // All-zero sigmas: no axis contributes, so the output is exactly 0
    {
        ImageOwner<float> imOut = cpuLoG(imIn, Vec<double>(0.0, 0.0, 0.0));

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == 0.0f, "LoG with sigmas (0, 0, 0) should return zeros");
    }

    // A zero sigma drops its axis entirely (2D LoG): every z slice must
    // equal that slice filtered on its own
    {
        const Vec<double> sigmas(1.0, 1.0, 0.0);
        ImageOwner<float> imOut = cpuLoG(imIn, sigmas);

        double maxResponse = 0.0;
        for (std::size_t z = 0; z < dims.z; ++z)
        {
            ImageOwner<float> sliceOut = cpuLoG(ImageView<float>(imIn.getPtr() + z * sliceSize, Vec<std::size_t>(dims.x, dims.y, 1)), sigmas);

            for (std::size_t i = 0; i < sliceSize; ++i)
            {
                TEST_ASSERT_MSG(imOut.getPtr()[z * sliceSize + i] == sliceOut.getPtr()[i], "LoG with sigma z = 0 should filter each z slice on its own");
                maxResponse = std::max(maxResponse, static_cast<double>(std::abs(sliceOut.getPtr()[i])));
            }
        }

        TEST_ASSERT_MSG(maxResponse > 1.0, "LoG with sigma z = 0 should still respond in x and y");
    }

    // A single non-zero sigma (1D LoG along y): rows along x stay independent
    {
        const Vec<double> sigmas(0.0, 1.0, 0.0);
        ImageOwner<float> impulse(0.0f, dims, 1, 1);
        impulse.getPtr()[voxelIdx(dims, 7, 6, 1)] = 100.0f;

        ImageOwner<float> imOut = cpuLoG(impulse, sigmas);

        for (std::size_t z = 0; z < dims.z; ++z)
        {
            for (std::size_t y = 0; y < dims.y; ++y)
            {
                for (std::size_t x = 0; x < dims.x; ++x)
                {
                    if (x != 7 || z != 1)
                        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, x, y, z)] == 0.0f, "LoG with only sigma y should not spread along x or z");
                }
            }
        }

        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 7, 6, 1)] < 0.0f, "LoG with only sigma y should be negative at the impulse");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 7, 8, 1)] > 0.0f, "LoG with only sigma y should turn positive two sigmas away along y");
    }

    return true;
}

bool test_cpu_log_multi_channel()
{
    // Each (channel, frame) volume is filtered independently: the 5D result
    // must equal filtering every volume on its own. Integer input, float output.
    const Vec<double> sigmas(1.0, 0.5, 0.5);
    Vec<std::size_t> dims(11, 9, 5);
    const unsigned char NUM_CHAN = 2;
    const unsigned int NUM_FRAMES = 2;
    ImageOwner<uint8_t> imIn(dims, NUM_CHAN, NUM_FRAMES);
    ImageOwner<float> imOut(-1.0f, dims, NUM_CHAN, NUM_FRAMES);
    fillPattern(imIn);

    ImageView<float> outView(imOut);
    CudaCall_LoG::run(ImageView<uint8_t>(imIn), outView, sigmas, CPU);

    const std::size_t volSize = dims.product();
    double maxResponse = 0.0;
    for (std::size_t vol = 0; vol < static_cast<std::size_t>(NUM_CHAN) * NUM_FRAMES; ++vol)
    {
        ImageOwner<float> volOut(-1.0f, dims, 1, 1);
        ImageView<float> volOutView(volOut);
        CudaCall_LoG::run(ImageView<uint8_t>(imIn.getPtr() + vol * volSize, dims), volOutView, sigmas, CPU);

        for (std::size_t i = 0; i < volSize; ++i)
        {
            TEST_ASSERT_MSG(imOut.getPtr()[vol * volSize + i] == volOut.getPtr()[i], "LoG should filter each (channel, frame) volume independently");
            maxResponse = std::max(maxResponse, static_cast<double>(std::abs(volOut.getPtr()[i])));
        }
    }

    TEST_ASSERT_MSG(maxResponse > 1.0, "LoG of a textured uint8 image should not be flat");

    return true;
}

//////////////////////////////////////////////////////////////////////////
// HighPassFilter

bool test_cpu_high_pass_filter()
{
    // Kernel extents are 5 x 5 x 5 for these sigmas
    const Vec<double> sigmas(1.0, 1.0, 1.0);
    Vec<std::size_t> dims(11, 11, 9);

    // A constant image has nothing above its own blur, borders included
    {
        ImageOwner<uint8_t> imU8(uint8_t(7), dims, 1, 1);
        ImageOwner<uint8_t> outU8(uint8_t(77), dims, 1, 1);
        ImageView<uint8_t> u8View(outU8);
        CudaCall_HighPassFilter::run(ImageView<uint8_t>(imU8), u8View, sigmas, CPU);

        for (std::size_t i = 0; i < outU8.getNumElements(); ++i)
            TEST_ASSERT_MSG(outU8.getPtr()[i] == 0, "HighPassFilter of a constant uint8 image should be 0 everywhere");

        ImageOwner<float> imFloat(10.0f, dims, 1, 1);
        ImageOwner<float> outFloat(-1.0f, dims, 1, 1);
        ImageView<float> floatView(outFloat);
        CudaCall_HighPassFilter::run(ImageView<float>(imFloat), floatView, sigmas, CPU);

        for (std::size_t i = 0; i < outFloat.getNumElements(); ++i)
            TEST_ASSERT_MSG(outFloat.getPtr()[i] >= 0.0f && outFloat.getPtr()[i] <= FLOAT_TOLERANCE, "HighPassFilter of a constant float image should be 0 everywhere");
    }

    // Bright impulse: only the impulse is brighter than its blur. Everywhere
    // else the difference is negative and saturates at 0.
    {
        const std::size_t center = voxelIdx(dims, 5, 5, 4);
        ImageOwner<float> imIn(0.0f, dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        imIn.getPtr()[center] = 100.0f;

        ImageView<float> outView(imOut);
        CudaCall_HighPassFilter::run(ImageView<float>(imIn), outView, sigmas, CPU);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
        {
            if (i != center)
                TEST_ASSERT_MSG(imOut.getPtr()[i] == 0.0f, "HighPassFilter should clamp negative differences to 0");
        }

        TEST_ASSERT_MSG(imOut.getPtr()[center] > 50.0f && imOut.getPtr()[center] < 100.0f, "HighPassFilter should keep most of a bright impulse");
    }

    // Dark hole in a bright image: the hole stays at 0 (it is darker than
    // its blur) while its neighbors, now brighter than their blur, respond
    {
        const std::size_t center = voxelIdx(dims, 5, 5, 4);
        ImageOwner<float> imIn(100.0f, dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        imIn.getPtr()[center] = 0.0f;

        ImageView<float> outView(imOut);
        CudaCall_HighPassFilter::run(ImageView<float>(imIn), outView, sigmas, CPU);

        TEST_ASSERT_MSG(imOut.getPtr()[center] == 0.0f, "HighPassFilter should be 0 in a dark hole");
        TEST_ASSERT_MSG(imOut.getPtr()[voxelIdx(dims, 6, 5, 4)] > 1.0f, "HighPassFilter should respond next to a dark hole");

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] >= 0.0f, "HighPassFilter should never be negative");
    }

    return true;
}

bool test_cpu_high_pass_filter_reference()
{
    // Textured images against max(0, in - Gaussian(in)): float keeps the
    // fraction, integer types truncate the float difference
    if (!highPassMatchesGaussianReference<float>("3D", Vec<std::size_t>(13, 11, 7), 1, 1, Vec<double>(1.5, 1.0, 1.0)))
        return false;

    if (!highPassMatchesGaussianReference<uint8_t>("3D", Vec<std::size_t>(13, 11, 7), 1, 1, Vec<double>(1.5, 1.0, 1.0)))
        return false;

    // A zero sigma leaves its axis unblurred (single-tap kernel of 1)
    if (!highPassMatchesGaussianReference<uint16_t>("sigma z = 0", Vec<std::size_t>(13, 11, 4), 1, 1, Vec<double>(1.0, 1.0, 0.0)))
        return false;

    // 5D: each (channel, frame) volume is filtered independently, like Gaussian
    if (!highPassMatchesGaussianReference<int16_t>("5D", Vec<std::size_t>(9, 8, 5), 2, 2, Vec<double>(1.0, 1.0, 1.0)))
        return false;

    // All-zero sigmas: the blur is the input itself, so nothing is left
    {
        Vec<std::size_t> dims(6, 5, 4);
        ImageOwner<int16_t> imIn(dims, 1, 1);
        ImageOwner<int16_t> imOut(int16_t(77), dims, 1, 1);
        fillPattern(imIn);

        ImageView<int16_t> outView(imOut);
        CudaCall_HighPassFilter::run(ImageView<int16_t>(imIn), outView, Vec<double>(0.0, 0.0, 0.0), CPU);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == 0, "HighPassFilter with sigmas (0, 0, 0) should return zeros");
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// StdFilter / VarFilter

bool test_cpu_std_var_filter_line()
{
    // 3-wide window on a line holding a single 6. Border windows hold the two
    // voxels inside the image:
    //   {6, 0}    -> mean 3, variance 9, standard deviation 3
    //   {6, 0, 0} -> mean 2, variance 8, standard deviation sqrt(8)
    const std::size_t N = 9;
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);
    const uint8_t input[N] = { 6, 0, 0, 0, 0, 0, 0, 0, 0 };

    // uint8 truncates: sqrt(8) = 2.83 -> 2
    const uint8_t varOnce[N] = { 9, 8, 0, 0, 0, 0, 0, 0, 0 };
    const uint8_t stdOnce[N] = { 3, 2, 0, 0, 0, 0, 0, 0, 0 };

    // The second pass runs on the truncated first pass.
    // Variance of {9, 8} = 0.25, {9, 8, 0} = 16.22, {8, 0, 0} = 14.22;
    // standard deviation of {3, 2} = 0.5, {3, 2, 0} = 1.25, {2, 0, 0} = 0.94
    const uint8_t varTwice[N] = { 0, 16, 14, 0, 0, 0, 0, 0, 0 };
    const uint8_t stdTwice[N] = { 0, 1, 0, 0, 0, 0, 0, 0, 0 };

    TEST_ASSERT_MSG(lineFilterMatches(runVarFilter, input, varOnce, N, kernel, 1), "VarFilter 3x1x1 should return the variance of each window, truncated for uint8");
    TEST_ASSERT_MSG(lineFilterMatches(runStdFilter, input, stdOnce, N, kernel, 1), "StdFilter 3x1x1 should return the standard deviation of each window, truncated for uint8");
    TEST_ASSERT_MSG(lineFilterMatches(runVarFilter, input, varTwice, N, kernel, 2), "VarFilter with numIterations = 2 should take the variance of the first pass");
    TEST_ASSERT_MSG(lineFilterMatches(runStdFilter, input, stdTwice, N, kernel, 2), "StdFilter with numIterations = 2 should take the standard deviation of the first pass");
    TEST_ASSERT_MSG(lineFilterMatches(runVarFilter, input, input, N, kernel, 0), "VarFilter with numIterations = 0 should return the input");
    TEST_ASSERT_MSG(lineFilterMatches(runStdFilter, input, input, N, kernel, 0), "StdFilter with numIterations = 0 should return the input");

    // float keeps the fraction
    {
        Vec<std::size_t> dims(N, 1, 1);
        ImageOwner<float> imIn(0.0f, dims, 1, 1);
        ImageOwner<float> varOut(-1.0f, dims, 1, 1);
        ImageOwner<float> stdOut(-1.0f, dims, 1, 1);
        imIn.getPtr()[0] = 6.0f;

        ImageView<float> varView(varOut);
        ImageView<float> stdView(stdOut);
        CudaCall_VarFilter::run(ImageView<float>(imIn), varView, ImageView<float>(kernel), 1, CPU);
        CudaCall_StdFilter::run(ImageView<float>(imIn), stdView, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(varOut.getPtr()[0] == 9.0f && varOut.getPtr()[1] == 8.0f, "VarFilter float should be 9 and 8 next to the 6");
        TEST_ASSERT_MSG(stdOut.getPtr()[0] == 3.0f, "StdFilter float should be 3 at the border next to the 6");
        TEST_ASSERT_MSG(stdOut.getPtr()[1] == static_cast<float>(std::sqrt(8.0)), "StdFilter float should be sqrt(8) one voxel in");

        for (std::size_t i = 2; i < N; ++i)
        {
            TEST_ASSERT_MSG(varOut.getPtr()[i] == 0.0f, "VarFilter float should be exactly 0 over constant windows");
            TEST_ASSERT_MSG(stdOut.getPtr()[i] == 0.0f, "StdFilter float should be exactly 0 over constant windows");
        }
    }

    return true;
}

bool test_cpu_std_var_filter_volume()
{
    Vec<std::size_t> dims(7, 6, 5);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);

    // A constant image has no spread, truncated border neighborhoods included
    {
        ImageOwner<uint8_t> imU8(uint8_t(7), dims, 1, 1);
        ImageOwner<uint8_t> varU8(uint8_t(77), dims, 1, 1);
        ImageOwner<uint8_t> stdU8(uint8_t(77), dims, 1, 1);
        ImageView<uint8_t> varU8View(varU8);
        ImageView<uint8_t> stdU8View(stdU8);
        CudaCall_VarFilter::run(ImageView<uint8_t>(imU8), varU8View, ImageView<float>(kernel), 1, CPU);
        CudaCall_StdFilter::run(ImageView<uint8_t>(imU8), stdU8View, ImageView<float>(kernel), 1, CPU);

        ImageOwner<float> imFloat(12.5f, dims, 1, 1);
        ImageOwner<float> varFloat(-1.0f, dims, 1, 1);
        ImageOwner<float> stdFloat(-1.0f, dims, 1, 1);
        ImageView<float> varFloatView(varFloat);
        ImageView<float> stdFloatView(stdFloat);
        CudaCall_VarFilter::run(ImageView<float>(imFloat), varFloatView, ImageView<float>(kernel), 1, CPU);
        CudaCall_StdFilter::run(ImageView<float>(imFloat), stdFloatView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t i = 0; i < imU8.getNumElements(); ++i)
        {
            TEST_ASSERT_MSG(varU8.getPtr()[i] == 0, "VarFilter of a constant uint8 image should be 0 everywhere");
            TEST_ASSERT_MSG(stdU8.getPtr()[i] == 0, "StdFilter of a constant uint8 image should be 0 everywhere");
            TEST_ASSERT_MSG(varFloat.getPtr()[i] == 0.0f, "VarFilter of a constant float image should be exactly 0 everywhere");
            TEST_ASSERT_MSG(stdFloat.getPtr()[i] == 0.0f, "StdFilter of a constant float image should be exactly 0 everywhere");
        }
    }

    // A textured image has spread everywhere, and StdFilter is the square
    // root of VarFilter
    {
        ImageOwner<float> imIn(dims, 1, 1);
        ImageOwner<float> varOut(-1.0f, dims, 1, 1);
        ImageOwner<float> stdOut(-1.0f, dims, 1, 1);
        fillPattern(imIn);

        ImageView<float> varView(varOut);
        ImageView<float> stdView(stdOut);
        CudaCall_VarFilter::run(ImageView<float>(imIn), varView, ImageView<float>(kernel), 1, CPU);
        CudaCall_StdFilter::run(ImageView<float>(imIn), stdView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t i = 0; i < imIn.getNumElements(); ++i)
        {
            const double var = varOut.getPtr()[i];
            const double stdDev = stdOut.getPtr()[i];

            TEST_ASSERT_MSG(std::isfinite(var) && var > 0.0, "VarFilter of a textured image should be positive everywhere");
            TEST_ASSERT_MSG(std::isfinite(stdDev) && stdDev > 0.0, "StdFilter of a textured image should be positive everywhere");
            TEST_ASSERT_MSG(std::abs(stdDev * stdDev - var) <= 1e-5 * std::max(1.0, var), "StdFilter should be the square root of VarFilter");
        }
    }

    return true;
}

bool test_cpu_std_var_filter_iterations()
{
    // 5D image, 3x3x3 kernel with a few skipped entries
    Vec<std::size_t> dims(7, 6, 5);
    ImageOwner<float> kernel(Vec<std::size_t>(3, 3, 3), 1, 1);
    fillBinaryKernel(kernel);

    ImageOwner<float> imFloat(dims, 2, 2);
    ImageOwner<uint8_t> imU8(dims, 2, 2);
    fillPattern(imFloat);
    fillPattern(imU8);

    // Every pass filters the previous pass's output as stored in the output
    // type, so two iterations are exactly two single-iteration runs
    TEST_ASSERT_MSG(twoIterationsMatchTwoRuns(runVarFilter, imFloat, kernel), "VarFilter float with numIterations = 2 should equal two single-iteration runs");
    TEST_ASSERT_MSG(twoIterationsMatchTwoRuns(runStdFilter, imFloat, kernel), "StdFilter float with numIterations = 2 should equal two single-iteration runs");
    TEST_ASSERT_MSG(twoIterationsMatchTwoRuns(runVarFilter, imU8, kernel), "VarFilter uint8 with numIterations = 2 should equal two single-iteration runs");
    TEST_ASSERT_MSG(twoIterationsMatchTwoRuns(runStdFilter, imU8, kernel), "StdFilter uint8 with numIterations = 2 should equal two single-iteration runs");

    TEST_ASSERT_MSG(volumesFilteredIndependently(runVarFilter, imFloat, kernel), "VarFilter should filter each (channel, frame) volume independently");
    TEST_ASSERT_MSG(volumesFilteredIndependently(runStdFilter, imFloat, kernel), "StdFilter should filter each (channel, frame) volume independently");

    return true;
}

//////////////////////////////////////////////////////////////////////////
// EntropyFilter

bool test_cpu_entropy_filter()
{
    // A constant image has no range to build a histogram over: the result is
    // exactly 0 (not NaN from a zero bin width)
    {
        Vec<std::size_t> dims(6, 5, 4);
        ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);

        ImageOwner<uint8_t> imU8(uint8_t(7), dims, 1, 1);
        ImageOwner<float> outU8(-1.0f, dims, 1, 1);
        ImageView<float> outU8View(outU8);
        CudaCall_EntropyFilter::run(ImageView<uint8_t>(imU8), outU8View, ImageView<float>(kernel), CPU);

        ImageOwner<float> imFloat(12.5f, dims, 1, 1);
        ImageOwner<float> outFloat(-1.0f, dims, 1, 1);
        ImageView<float> outFloatView(outFloat);
        CudaCall_EntropyFilter::run(ImageView<float>(imFloat), outFloatView, ImageView<float>(kernel), CPU);

        for (std::size_t i = 0; i < outU8.getNumElements(); ++i)
        {
            TEST_ASSERT_MSG(outU8.getPtr()[i] == 0.0f, "EntropyFilter of a constant uint8 image should be exactly 0 everywhere");
            TEST_ASSERT_MSG(outFloat.getPtr()[i] == 0.0f, "EntropyFilter of a constant float image should be exactly 0 everywhere");
        }
    }

    // 3-wide window on a line with range [0, 128], so the 256 bins are 0.5
    // wide: 0 falls in bin 0 and 64 in bin 128. The maximum (128) falls in
    // bin 256, past the histogram: it still counts toward the window size but
    // adds no term. This pins the current GPU behavior.
    {
        const std::size_t N = 8;
        const uint8_t input[N] = { 0, 64, 64, 0, 0, 0, 0, 128 };

        const double third = 1.0 / 3.0;
        const double oneAndTwo = -(third * std::log2(third) + 2.0 * third * std::log2(2.0 * third));
        const double twoOfThree = -(2.0 * third * std::log2(2.0 * third));

        // Windows: {0,64} {0,64,64} {64,64,0} {64,0,0} {0,0,0} {0,0,0} {0,0,128} {0,128}
        const double expected[N] = { 1.0, oneAndTwo, oneAndTwo, oneAndTwo, 0.0, 0.0, twoOfThree, 0.5 };

        Vec<std::size_t> dims(N, 1, 1);
        ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);
        ImageOwner<uint8_t> imIn(dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        std::copy(input, input + N, imIn.getPtr());

        ImageView<float> outView(imOut);
        CudaCall_EntropyFilter::run(ImageView<uint8_t>(imIn), outView, ImageView<float>(kernel), CPU);

        for (std::size_t i = 0; i < N; ++i)
        {
            if (std::abs(static_cast<double>(imOut.getPtr()[i]) - expected[i]) > 1e-6)
            {
                printf("\n[FAILED] EntropyFilter line: voxel %zu is %.9g, expected %.9g\n", i, static_cast<double>(imOut.getPtr()[i]), expected[i]);
                return false;
            }
        }
    }

    // A textured image has entropy everywhere, bounded by the window size
    {
        Vec<std::size_t> dims(7, 6, 5);
        ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);
        ImageOwner<uint8_t> imIn(dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        fillPattern(imIn);

        ImageView<float> outView(imOut);
        CudaCall_EntropyFilter::run(ImageView<uint8_t>(imIn), outView, ImageView<float>(kernel), CPU);

        const float maxEntropy = static_cast<float>(std::log2(27.0)) + 1e-4f;
        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
        {
            const float entropy = imOut.getPtr()[i];
            TEST_ASSERT_MSG(std::isfinite(entropy), "EntropyFilter of a textured image should be finite");
            TEST_ASSERT_MSG(entropy > 0.0f, "EntropyFilter of a textured image should be positive everywhere");
            TEST_ASSERT_MSG(entropy <= maxEntropy, "EntropyFilter of a 3x3x3 window should not exceed log2(27)");
        }
    }

    return true;
}

bool test_cpu_entropy_filter_multi_channel()
{
    // The histogram range is taken from each (channel, frame) volume, so the
    // 5D result must equal filtering every volume on its own. The second
    // channel has a quarter of the first one's range: under a shared range
    // its maximum would no longer fall past the histogram.
    Vec<std::size_t> dims(9, 8, 5);
    const unsigned char NUM_CHAN = 2;
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);
    ImageOwner<uint8_t> imIn(dims, NUM_CHAN, 1);
    ImageOwner<float> imOut(-1.0f, dims, NUM_CHAN, 1);
    fillPattern(imIn);

    const std::size_t volSize = dims.product();
    for (std::size_t i = 0; i < volSize; ++i)
        imIn.getPtr()[volSize + i] = static_cast<uint8_t>(imIn.getPtr()[volSize + i] / 4);

    ImageView<float> outView(imOut);
    CudaCall_EntropyFilter::run(ImageView<uint8_t>(imIn), outView, ImageView<float>(kernel), CPU);

    for (std::size_t vol = 0; vol < NUM_CHAN; ++vol)
    {
        ImageOwner<float> volOut(-1.0f, dims, 1, 1);
        ImageView<float> volOutView(volOut);
        CudaCall_EntropyFilter::run(ImageView<uint8_t>(imIn.getPtr() + vol * volSize, dims), volOutView, ImageView<float>(kernel), CPU);

        for (std::size_t i = 0; i < volSize; ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[vol * volSize + i] == volOut.getPtr()[i], "EntropyFilter should take the histogram range from each (channel, frame) volume");
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// WienerFilter

bool test_cpu_wiener_filter_line()
{
    // 3-wide window on a line with no constant window (a window without
    // variance divides 0 by 0):
    //   border windows {6, 0}        -> mean 3, variance 9
    //   interior windows {6, 0, 0}.. -> mean 2, variance 8
    const std::size_t N = 7;
    Vec<std::size_t> dims(N, 1, 1);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 1, 1), 1, 1);
    const float input[N] = { 6.0f, 0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 6.0f };

    // Explicit noise variance: out = mean + (var - noise) / var * (in - mean)
    {
        ImageOwner<float> imIn(dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        std::copy(input, input + N, imIn.getPtr());

        ImageView<float> outView(imOut);
        CudaCall_WienerFilter::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), 4.0, CPU);

        // Borders: 3 + 5/9 * 3; interior zeros: 2 + 1/2 * -2; interior 6: 2 + 1/2 * 4
        const double border = 3.0 + (5.0 / 9.0) * 3.0;
        const double expected[N] = { border, 1.0, 1.0, 4.0, 1.0, 1.0, border };

        for (std::size_t i = 0; i < N; ++i)
        {
            if (std::abs(static_cast<double>(imOut.getPtr()[i]) - expected[i]) > 1e-5)
            {
                printf("\n[FAILED] WienerFilter line: voxel %zu is %.9g, expected %.9g\n", i, static_cast<double>(imOut.getPtr()[i]), expected[i]);
                return false;
            }
        }
    }

    // Estimated noise variance (noiseVariance = -1): the mean of the local
    // variances times the squared image maximum, (2 * 9 + 5 * 8) / 7 * 36.
    // That is above every local variance, so the result is the local mean.
    {
        const float expected[N] = { 3.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 3.0f };

        ImageOwner<float> imIn(dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        std::copy(input, input + N, imIn.getPtr());

        ImageView<float> outView(imOut);
        CudaCall_WienerFilter::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), -1.0, CPU);

        for (std::size_t i = 0; i < N; ++i)
            TEST_ASSERT_MSG(imOut.getPtr()[i] == expected[i], "WienerFilter with an estimated noise variance above every local variance should return the local mean");

        ImageOwner<uint8_t> imU8(dims, 1, 1);
        ImageOwner<uint8_t> outU8(uint8_t(77), dims, 1, 1);
        for (std::size_t i = 0; i < N; ++i)
            imU8.getPtr()[i] = static_cast<uint8_t>(input[i]);

        ImageView<uint8_t> outU8View(outU8);
        CudaCall_WienerFilter::run(ImageView<uint8_t>(imU8), outU8View, ImageView<float>(kernel), -1.0, CPU);

        for (std::size_t i = 0; i < N; ++i)
            TEST_ASSERT_MSG(outU8.getPtr()[i] == static_cast<uint8_t>(expected[i]), "WienerFilter uint8 with an estimated noise variance should return the local mean");
    }

    // Estimated noise variance on the same line scaled to [0, 0.75]: the
    // local variances are 9/64 (borders) and 1/8, and the estimate falls
    // below both, so part of every deviation from the mean is kept
    {
        const double noise = ((2.0 * (9.0 / 64.0) + 5.0 * (1.0 / 8.0)) / 7.0) * (0.75 * 0.75);
        const double borderFactor = ((9.0 / 64.0) - noise) / (9.0 / 64.0);
        const double innerFactor = ((1.0 / 8.0) - noise) / (1.0 / 8.0);

        const double border = 0.375 + borderFactor * (0.75 - 0.375);
        const double innerLow = 0.25 + innerFactor * (0.0 - 0.25);
        const double innerHigh = 0.25 + innerFactor * (0.75 - 0.25);
        const double expected[N] = { border, innerLow, innerLow, innerHigh, innerLow, innerLow, border };

        ImageOwner<float> imIn(dims, 1, 1);
        ImageOwner<float> imOut(-1.0f, dims, 1, 1);
        for (std::size_t i = 0; i < N; ++i)
            imIn.getPtr()[i] = input[i] / 8.0f;

        ImageView<float> outView(imOut);
        CudaCall_WienerFilter::run(ImageView<float>(imIn), outView, ImageView<float>(kernel), -1.0, CPU);

        TEST_ASSERT_MSG(borderFactor > 0.0 && innerFactor > 0.0, "The estimated noise variance should fall below the local variances of this line");

        for (std::size_t i = 0; i < N; ++i)
        {
            if (std::abs(static_cast<double>(imOut.getPtr()[i]) - expected[i]) > 1e-6)
            {
                printf("\n[FAILED] WienerFilter estimated noise: voxel %zu is %.9g, expected %.9g\n", i, static_cast<double>(imOut.getPtr()[i]), expected[i]);
                return false;
            }
        }
    }

    return true;
}

bool test_cpu_wiener_filter_volume()
{
    // 5D textured image: every neighborhood has variance
    Vec<std::size_t> dims(7, 6, 5);
    const unsigned char NUM_CHAN = 2;
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);

    ImageOwner<float> imFloat(dims, NUM_CHAN, 1);
    ImageOwner<uint8_t> imU8(dims, NUM_CHAN, 1);
    fillPattern(imFloat);
    fillPattern(imU8);

    // No noise: all of the deviation from the mean is kept, so the image
    // comes back unchanged
    {
        ImageOwner<float> imOut(-1.0f, dims, NUM_CHAN, 1);
        ImageView<float> outView(imOut);
        CudaCall_WienerFilter::run(ImageView<float>(imFloat), outView, ImageView<float>(kernel), 0.0, CPU);

        TEST_ASSERT_MSG(maxRelDiff(imFloat, imOut) <= FLOAT_TOLERANCE, "WienerFilter with noiseVariance = 0 should return the input");
    }

    // Noise above every local variance: none of the deviation is kept, so
    // the result is exactly MeanFilter
    {
        const double HUGE_NOISE = 1e12;

        ImageOwner<float> wienerFloat(-1.0f, dims, NUM_CHAN, 1);
        ImageOwner<float> meanFloat(-2.0f, dims, NUM_CHAN, 1);
        ImageView<float> wienerFloatView(wienerFloat);
        ImageView<float> meanFloatView(meanFloat);
        CudaCall_WienerFilter::run(ImageView<float>(imFloat), wienerFloatView, ImageView<float>(kernel), HUGE_NOISE, CPU);
        CudaCall_MeanFilter::run(ImageView<float>(imFloat), meanFloatView, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(maxRelDiff(wienerFloat, meanFloat) == 0.0, "WienerFilter float with a huge noiseVariance should equal MeanFilter");

        ImageOwner<uint8_t> wienerU8(uint8_t(77), dims, NUM_CHAN, 1);
        ImageOwner<uint8_t> meanU8(uint8_t(78), dims, NUM_CHAN, 1);
        ImageView<uint8_t> wienerU8View(wienerU8);
        ImageView<uint8_t> meanU8View(meanU8);
        CudaCall_WienerFilter::run(ImageView<uint8_t>(imU8), wienerU8View, ImageView<float>(kernel), HUGE_NOISE, CPU);
        CudaCall_MeanFilter::run(ImageView<uint8_t>(imU8), meanU8View, ImageView<float>(kernel), 1, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(wienerU8, meanU8) == 0.0, "WienerFilter uint8 with a huge noiseVariance should equal MeanFilter");
    }

    // In between, the result moves from the mean toward the input
    {
        ImageOwner<float> imOut(-1.0f, dims, NUM_CHAN, 1);
        ImageOwner<float> meanOut(-2.0f, dims, NUM_CHAN, 1);
        ImageView<float> outView(imOut);
        ImageView<float> meanView(meanOut);
        CudaCall_WienerFilter::run(ImageView<float>(imFloat), outView, ImageView<float>(kernel), 2000.0, CPU);
        CudaCall_MeanFilter::run(ImageView<float>(imFloat), meanView, ImageView<float>(kernel), 1, CPU);

        for (std::size_t i = 0; i < imOut.getNumElements(); ++i)
        {
            const double inVal = imFloat.getPtr()[i];
            const double meanVal = meanOut.getPtr()[i];
            const double outVal = imOut.getPtr()[i];

            TEST_ASSERT_MSG(std::isfinite(outVal), "WienerFilter of a textured image should be finite");
            TEST_ASSERT_MSG(outVal >= std::min(inVal, meanVal) - 1e-3 && outVal <= std::max(inVal, meanVal) + 1e-3, "WienerFilter should lie between the local mean and the input");
        }
    }

    return true;
}

//////////////////////////////////////////////////////////////////////////
// NLMeans

bool test_cpu_nl_means()
{
    // Small textured volume: every 3x3x3 patch has variance (two patches
    // without variance divide by zero)
    Vec<std::size_t> dims(6, 5, 4);
    const double PATCH_RADIUS = 1.0;
    ImageOwner<float> imIn(dims, 1, 1);
    fillPattern(imIn);

    const std::size_t numVoxels = imIn.getNumElements();
    double imMin = imIn.getPtr()[0];
    double imMax = imIn.getPtr()[0];
    double imMean = 0.0;
    for (std::size_t i = 0; i < numVoxels; ++i)
    {
        imMin = std::min(imMin, static_cast<double>(imIn.getPtr()[i]));
        imMax = std::max(imMax, static_cast<double>(imIn.getPtr()[i]));
        imMean += imIn.getPtr()[i];
    }
    imMean /= static_cast<double>(numVoxels);

    // A huge h flattens every weight to 1, which leaves the plain average of
    // the search window (the voxel itself included)...
    const double FLAT_H = 1e6;

    // ...over the whole volume when the window covers it
    {
        ImageOwner<float> imOut(-1000.0f, dims, 1, 1);
        ImageView<float> outView(imOut);
        CudaCall_NLMeans::run(ImageView<float>(imIn), outView, FLAT_H, 10.0, PATCH_RADIUS, CPU);

        for (std::size_t i = 0; i < numVoxels; ++i)
            TEST_ASSERT_MSG(std::abs(static_cast<double>(imOut.getPtr()[i]) - imMean) <= 1e-3, "NLMeans with flat weights and a window covering the volume should return the volume mean");
    }

    // ...and over the 3x3x3 neighborhood (truncated at the borders) for a
    // search radius of 1, which is MeanFilter
    {
        ImageOwner<float> box(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);
        ImageOwner<float> imOut(-1000.0f, dims, 1, 1);
        ImageOwner<float> meanOut(-2000.0f, dims, 1, 1);
        ImageView<float> outView(imOut);
        ImageView<float> meanView(meanOut);
        CudaCall_NLMeans::run(ImageView<float>(imIn), outView, FLAT_H, 1.0, PATCH_RADIUS, CPU);
        CudaCall_MeanFilter::run(ImageView<float>(imIn), meanView, ImageView<float>(box), 1, CPU);

        TEST_ASSERT_MSG(maxAbsDiff(imOut, meanOut) <= 1e-3, "NLMeans with flat weights and a search radius of 1 should equal a 3x3x3 MeanFilter");
    }

    // Selective weights: the result is still a weighted average of the
    // volume's own values, so it is finite and inside their range
    {
        ImageOwner<float> imOut(-1000.0f, dims, 1, 1);
        ImageView<float> outView(imOut);
        CudaCall_NLMeans::run(ImageView<float>(imIn), outView, 1.0, 2.0, PATCH_RADIUS, CPU);

        for (std::size_t i = 0; i < numVoxels; ++i)
        {
            const double out = imOut.getPtr()[i];
            TEST_ASSERT_MSG(std::isfinite(out), "NLMeans of a textured volume should be finite");
            TEST_ASSERT_MSG(out >= imMin - 1e-3 && out <= imMax + 1e-3, "NLMeans should stay inside the range of the input");
        }

        ImageOwner<uint8_t> imU8(dims, 1, 1);
        ImageOwner<uint8_t> outU8(uint8_t(255), dims, 1, 1);
        fillPattern(imU8);

        ImageView<uint8_t> outU8View(outU8);
        CudaCall_NLMeans::run(ImageView<uint8_t>(imU8), outU8View, 1.0, 2.0, PATCH_RADIUS, CPU);

        const uint8_t u8Min = *std::min_element(imU8.getPtr(), imU8.getPtr() + numVoxels);
        const uint8_t u8Max = *std::max_element(imU8.getPtr(), imU8.getPtr() + numVoxels);
        for (std::size_t i = 0; i < numVoxels; ++i)
            TEST_ASSERT_MSG(outU8.getPtr()[i] >= u8Min && outU8.getPtr()[i] <= u8Max, "NLMeans uint8 should stay inside the range of the input");
    }

    return true;
}

bool test_cpu_nl_means_multi_channel()
{
    // Each (channel, frame) volume is filtered independently: the 5D result
    // must equal filtering every volume on its own
    Vec<std::size_t> dims(6, 5, 4);
    const unsigned char NUM_CHAN = 2;
    const unsigned int NUM_FRAMES = 2;
    ImageOwner<float> imIn(dims, NUM_CHAN, NUM_FRAMES);
    ImageOwner<float> imOut(-1000.0f, dims, NUM_CHAN, NUM_FRAMES);
    fillPattern(imIn);

    ImageView<float> outView(imOut);
    CudaCall_NLMeans::run(ImageView<float>(imIn), outView, 4.0, 2.0, 1.0, CPU);

    const std::size_t volSize = dims.product();
    for (std::size_t vol = 0; vol < static_cast<std::size_t>(NUM_CHAN) * NUM_FRAMES; ++vol)
    {
        ImageOwner<float> volOut(-1000.0f, dims, 1, 1);
        ImageView<float> volOutView(volOut);
        CudaCall_NLMeans::run(ImageView<float>(imIn.getPtr() + vol * volSize, dims), volOutView, 4.0, 2.0, 1.0, CPU);

        for (std::size_t i = 0; i < volSize; ++i)
        {
            TEST_ASSERT_MSG(std::isfinite(volOut.getPtr()[i]), "NLMeans of a textured volume should be finite");
            TEST_ASSERT_MSG(imOut.getPtr()[vol * volSize + i] == volOut.getPtr()[i], "NLMeans should filter each (channel, frame) volume independently");
        }
    }

    return true;
}

bool test_cpu_explicit_device_is_silent()
{
    // Explicitly requesting the CPU is not a fallback: no warning and no
    // error, even in strict (HYDRA_REQUIRE_GPU) mode.
    FallbackStateGuard guard;

    g_warnCount = 0;
    hydraSetWarnCallback(&countingWarnCallback);
    setEnvVar(REQUIRE_GPU_ENV, "1");
    TEST_ASSERT_MSG(hydraRequireGpu(), "HYDRA_REQUIRE_GPU=1 should enable strict mode");

    Vec<std::size_t> dims(4, 4, 2);
    ImageOwner<uint8_t> imIn(uint8_t(3), dims, 1, 1);
    ImageOwner<uint8_t> imOut(uint8_t(0), dims, 1, 1);

    ImageView<uint8_t> outView(imOut);
    CudaCall_IdentityFilter::run(ImageView<uint8_t>(imIn), outView, CPU);

    TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "Explicit CPU device should still run with HYDRA_REQUIRE_GPU=1");
    TEST_ASSERT_MSG(g_warnCount == 0, "Explicit CPU device should emit no fallback warning");

    return true;
}

#ifdef HYDRA_CPU_ONLY
bool test_cpu_only_implicit_fallback()
{
    FallbackStateGuard guard;

    Vec<std::size_t> dims(4, 4, 2);
    ImageOwner<uint8_t> imIn(uint8_t(3), dims, 1, 1);
    ImageOwner<uint8_t> imOut(uint8_t(0), dims, 1, 1);
    ImageView<uint8_t> outView(imOut);

    // Default device with no CUDA backend: runs on the CPU and warns
    g_warnCount = 0;
    hydraSetWarnCallback(&countingWarnCallback);
    setEnvVar(REQUIRE_GPU_ENV, nullptr);

    CudaCall_IdentityFilter::run(ImageView<uint8_t>(imIn), outView, -1);

    TEST_ASSERT_MSG(maxAbsDiff(imIn, imOut) == 0.0, "Implicit fallback should still run on the CPU");
    TEST_ASSERT_MSG(g_warnCount == 1, "Implicit fallback should emit exactly one warning");

    // Strict mode turns the implicit fallback into an error
    setEnvVar(REQUIRE_GPU_ENV, "1");

    bool threw = false;
    try
    {
        CudaCall_IdentityFilter::run(ImageView<uint8_t>(imIn), outView, -1);
    }
    catch (const std::runtime_error&)
    {
        threw = true;
    }

    TEST_ASSERT_MSG(threw, "Implicit fallback should throw std::runtime_error when HYDRA_REQUIRE_GPU=1");

    return true;
}
#endif

//////////////////////////////////////////////////////////////////////////
// CPU vs. GPU parity tests (need a CUDA device)
//////////////////////////////////////////////////////////////////////////

template <typename T>
bool parityIdentity()
{
    Vec<std::size_t> dims(19, 13, 7);
    ImageOwner<T> imIn(dims, 2, 1);
    ImageOwner<T> outCpu(T(0), dims, 2, 1);
    ImageOwner<T> outGpu(T(0), dims, 2, 1);
    fillPattern(imIn);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    CudaCall_IdentityFilter::run(ImageView<T>(imIn), cpuView, CPU);
    CudaCall_IdentityFilter::run(ImageView<T>(imIn), gpuView, GPU);

    return checkParity("IdentityFilter", typeName<T>(), maxAbsDiff(outCpu, outGpu), 0.0);
}

template <typename T>
bool parityElementWiseDifference()
{
    Vec<std::size_t> dims(19, 13, 7);
    ImageOwner<T> im1(dims, 2, 1);
    ImageOwner<T> im2(dims, 2, 1);
    ImageOwner<T> outCpu(T(0), dims, 2, 1);
    ImageOwner<T> outGpu(T(0), dims, 2, 1);

    // Different patterns so the difference takes both signs (unsigned types clamp)
    fillPattern(im1);
    fillPattern(im2, 61);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    CudaCall_ElementWiseDifference::run(ImageView<T>(im1), ImageView<T>(im2), cpuView, CPU);
    CudaCall_ElementWiseDifference::run(ImageView<T>(im1), ImageView<T>(im2), gpuView, GPU);

    return checkParity("ElementWiseDifference", typeName<T>(), maxAbsDiff(outCpu, outGpu), 0.0);
}

template <typename T>
bool parityGetMinMax()
{
    Vec<std::size_t> dims(33, 31, 9);
    ImageOwner<T> imIn(dims, 1, 1);
    fillPattern(imIn);

    T minCpu = T(0), maxCpu = T(0);
    T minGpu = T(0), maxGpu = T(0);
    CudaCall_GetMinMax::run(ImageView<T>(imIn), minCpu, maxCpu, CPU);
    CudaCall_GetMinMax::run(ImageView<T>(imIn), minGpu, maxGpu, GPU);

    if (minCpu == minGpu && maxCpu == maxGpu)
        return true;

    printf("\n[FAILED] GetMinMax<%s>: CPU [%.9g, %.9g] vs GPU [%.9g, %.9g]\n", typeName<T>(),
        static_cast<double>(minCpu), static_cast<double>(maxCpu), static_cast<double>(minGpu), static_cast<double>(maxGpu));
    return false;
}

// Shared Sum comparison: dims must be large enough (more elements than the
// device's max threads per block) that the GPU driver takes its device path
template <typename T>
bool paritySumImpl(const char* label, Vec<std::size_t> dims)
{
    ImageOwner<T> imIn(dims, 1, 1);
    fillPattern(imIn);

    typename SumType<T>::type sumCpu = 0;
    typename SumType<T>::type sumGpu = 0;
    CudaCall_Sum::run(ImageView<T>(imIn), sumCpu, CPU);
    CudaCall_Sum::run(ImageView<T>(imIn), sumGpu, GPU);

    const double cpuVal = static_cast<double>(sumCpu);
    const double gpuVal = static_cast<double>(sumGpu);

    // Integer sums must match exactly; float sums differ by reduction order
    const bool match = (std::is_floating_point<T>::value)
        ? (std::abs(cpuVal - gpuVal) <= FLOAT_TOLERANCE * std::max(1.0, std::abs(cpuVal)))
        : (sumCpu == sumGpu);

    if (match)
        return true;

    printf("\n[FAILED] %s<%s>: CPU %.17g vs GPU %.17g (diff %.9g)\n", label, typeName<T>(), cpuVal, gpuVal, std::abs(cpuVal - gpuVal));
    return false;
}

template <typename T>
bool paritySum()
{
    return paritySumImpl<T>("Sum", Vec<std::size_t>(64, 48, 20));
}

// 2D image (4096 elements): calcBlockThread sizes the block as
// sqrt(maxThreads) x sqrt(maxThreads), which is not a power of 2 whenever
// maxThreads is not a power of 4. Guards the cudaSum block reduction against
// dropping elements for such thread counts.
template <typename T>
bool paritySum2D()
{
    return paritySumImpl<T>("Sum 2D", Vec<std::size_t>(64, 64, 1));
}

// Shared MultiplySum comparison: CPU vs GPU over the whole image
template <typename T>
bool parityMultiplySumImpl(const char* label, Vec<std::size_t> kernelDims, int numIterations, unsigned char numChannels)
{
    Vec<std::size_t> dims(21, 17, 9);
    ImageOwner<T> imIn(dims, numChannels, 1);
    ImageOwner<T> outCpu(T(0), dims, numChannels, 1);
    ImageOwner<T> outGpu(T(0), dims, numChannels, 1);
    ImageOwner<float> kernel(kernelDims, 1, 1);
    fillPattern(imIn);
    fillTestKernel(kernel);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    CudaCall_MultiplySum::run(ImageView<T>(imIn), cpuView, ImageView<float>(kernel), numIterations, CPU);
    CudaCall_MultiplySum::run(ImageView<T>(imIn), gpuView, ImageView<float>(kernel), numIterations, GPU);

    // Exact for bool/integer types: both backends run the same per-pixel
    // code and every kernel-weight product is exact in double for this data.
    return checkParity(label, typeName<T>(), maxAbsDiff(outCpu, outGpu), parityTolerance<T>());
}

template <typename T>
bool parityMultiplySumOdd()
{
    return parityMultiplySumImpl<T>("MultiplySum 3x3x3", Vec<std::size_t>(3, 3, 3), 1, 1);
}

template <typename T>
bool parityMultiplySumIterations()
{
    return parityMultiplySumImpl<T>("MultiplySum 3x3x3 numIterations=3", Vec<std::size_t>(3, 3, 3), 3, 1);
}

template <typename T>
bool parityMultiplySumMultiChannel()
{
    return parityMultiplySumImpl<T>("MultiplySum 3x3x3 4D", Vec<std::size_t>(3, 3, 3), 1, 3);
}

// Even kernels sample at half-voxel positions through the shared trilinear
// accessor. Low-edge voxels (where betaPos < 0) and the rest of the image
// are compared separately so a border-only divergence is easy to spot.
template <typename T>
bool parityMultiplySumEvenKernel()
{
    Vec<std::size_t> dims(12, 10, 6);
    Vec<std::size_t> kernelDims(4, 4, 2);
    ImageOwner<T> imIn(dims, 1, 1);
    ImageOwner<T> outCpu(T(0), dims, 1, 1);
    ImageOwner<T> outGpu(T(0), dims, 1, 1);
    ImageOwner<float> kernel(kernelDims, 1, 1);
    fillPattern(imIn);
    fillTestKernel(kernel);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    CudaCall_MultiplySum::run(ImageView<T>(imIn), cpuView, ImageView<float>(kernel), 1, CPU);
    CudaCall_MultiplySum::run(ImageView<T>(imIn), gpuView, ImageView<float>(kernel), 1, GPU);

    double lowEdgeDiff = 0.0;
    double otherDiff = 0.0;
    for (std::size_t z = 0; z < dims.z; ++z)
    {
        for (std::size_t y = 0; y < dims.y; ++y)
        {
            for (std::size_t x = 0; x < dims.x; ++x)
            {
                const std::size_t idx = voxelIdx(dims, x, y, z);
                const double diff = std::abs(static_cast<double>(outCpu.getPtr()[idx]) - static_cast<double>(outGpu.getPtr()[idx]));

                // Voxels whose neighborhood reaches below the image
                const bool lowEdge = (x < kernelDims.x / 2 || y < kernelDims.y / 2 || z < kernelDims.z / 2);
                if (lowEdge)
                    lowEdgeDiff = std::max(lowEdgeDiff, diff);
                else
                    otherDiff = std::max(otherDiff, diff);
            }
        }
    }

    const bool lowEdgeOk = checkParity("MultiplySum 4x4x2 (low-edge voxels)", typeName<T>(), lowEdgeDiff, parityTolerance<T>());
    const bool otherOk = checkParity("MultiplySum 4x4x2 (interior and high-edge voxels)", typeName<T>(), otherDiff, parityTolerance<T>());

    return lowEdgeOk && otherOk;
}

// Shared comparison for the neighborhood filters (MeanFilter, MinFilter,
// MaxFilter, MedianFilter): CPU vs GPU over the whole image. Bool and integer
// types must always match exactly; floatTolerance applies to float/double.
template <typename T, typename RunFn>
bool parityKernelFilter(const char* label, RunFn run, Vec<std::size_t> kernelDims, KernelFill kernelFill, int numIterations, unsigned char numChannels, double floatTolerance)
{
    Vec<std::size_t> dims(21, 17, 9);
    ImageOwner<T> imIn(dims, numChannels, 1);
    ImageOwner<T> outCpu(T(0), dims, numChannels, 1);
    ImageOwner<T> outGpu(T(0), dims, numChannels, 1);
    ImageOwner<float> kernel(1.0f, kernelDims, 1, 1);
    fillPattern(imIn);

    if (kernelFill == KERNEL_BINARY)
        fillBinaryKernel(kernel);
    else if (kernelFill == KERNEL_WEIGHTED)
        fillTestKernel(kernel);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    run(ImageView<T>(imIn), cpuView, ImageView<float>(kernel), numIterations, CPU);
    run(ImageView<T>(imIn), gpuView, ImageView<float>(kernel), numIterations, GPU);

    const double tolerance = (std::is_floating_point<T>::value) ? (floatTolerance) : (0.0);
    return checkParity(label, typeName<T>(), maxAbsDiff(outCpu, outGpu), tolerance);
}

// Gaussian runs in float on both backends and casts the result to T
template <typename T>
bool parityGaussian(const char* label, Vec<double> sigmas, int numIterations, unsigned char numChannels)
{
    Vec<std::size_t> dims(21, 17, 9);
    ImageOwner<T> imIn(dims, numChannels, 1);
    ImageOwner<T> outCpu(T(0), dims, numChannels, 1);
    ImageOwner<T> outGpu(T(0), dims, numChannels, 1);
    fillPattern(imIn);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    CudaCall_Gaussian::run(ImageView<T>(imIn), cpuView, sigmas, numIterations, CPU);
    CudaCall_Gaussian::run(ImageView<T>(imIn), gpuView, sigmas, numIterations, GPU);

    // Exact for bool/integer types: every float-image x float-kernel product
    // is exact in double, so FMA contraction cannot change the float result
    // that gets truncated to T.
    return checkParity(label, typeName<T>(), maxAbsDiff(outCpu, outGpu), parityTolerance<T>());
}

// Wave 3-5 parity (Closure, Opener, LoG, HighPassFilter, StdFilter,
// VarFilter, EntropyFilter, WienerFilter, NLMeans): there is no GPU backend
// to compare against in a CPU-only build
#ifndef HYDRA_CPU_ONLY

// LoG runs in float on both backends and always returns float, whatever T is
template <typename T>
bool parityLoG(const char* label, Vec<double> sigmas, unsigned char numChannels)
{
    Vec<std::size_t> dims(25, 21, 13);
    ImageOwner<T> imIn(dims, numChannels, 1);

    // Different sentinels: a voxel neither backend writes shows up as a diff
    ImageOwner<float> outCpu(-1.0f, dims, numChannels, 1);
    ImageOwner<float> outGpu(1.0f, dims, numChannels, 1);
    fillPattern(imIn);

    ImageView<float> cpuView(outCpu);
    ImageView<float> gpuView(outGpu);
    CudaCall_LoG::run(ImageView<T>(imIn), cpuView, sigmas, CPU);
    CudaCall_LoG::run(ImageView<T>(imIn), gpuView, sigmas, GPU);

    // The bias correction multiplies two doubles, so FMA contraction may
    // differ between the backends: the float tolerance applies to every T
    return checkParity(label, typeName<T>(), maxAbsDiff(outCpu, outGpu), FLOAT_TOLERANCE);
}

// HighPassFilter runs in float on both backends and casts the result to T
template <typename T>
bool parityHighPassFilter(const char* label, Vec<double> sigmas, unsigned char numChannels)
{
    Vec<std::size_t> dims(21, 17, 9);
    ImageOwner<T> imIn(dims, numChannels, 1);
    ImageOwner<T> outCpu(T(0), dims, numChannels, 1);
    ImageOwner<T> outGpu(T(0), dims, numChannels, 1);
    fillPattern(imIn);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    CudaCall_HighPassFilter::run(ImageView<T>(imIn), cpuView, sigmas, CPU);
    CudaCall_HighPassFilter::run(ImageView<T>(imIn), gpuView, sigmas, GPU);

    // The float difference is truncated to the integer types, so they may
    // differ by one count. A tolerance of 1 would be vacuous for bool, which
    // must match exactly.
    double tolerance = FLOAT_TOLERANCE;
    if (std::is_same<T, bool>::value)
        tolerance = 0.0;
    else if (std::is_integral<T>::value)
        tolerance = 1.0;

    return checkParity(label, typeName<T>(), maxAbsDiff(outCpu, outGpu), tolerance);
}

bool test_parity_closure()
{
    // MaxFilter and MinFilter passes only: no accumulation, so every type
    // (float/double included) must be exact
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "Closure 3x3x3", runClosure, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "Closure 4x4x2", runClosure, Vec<std::size_t>(4, 4, 2), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "Closure 3x3x3 numIterations=2 4D", runClosure, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 2, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "Closure 3x3x3 weighted", runClosure, Vec<std::size_t>(3, 3, 3), KERNEL_WEIGHTED, 1, 1, 0.0);
    return true;
}

bool test_parity_opener()
{
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "Opener 3x3x3", runOpener, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "Opener 4x4x2", runOpener, Vec<std::size_t>(4, 4, 2), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "Opener 3x3x3 numIterations=2 4D", runOpener, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 2, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "Opener 3x3x3 weighted", runOpener, Vec<std::size_t>(3, 3, 3), KERNEL_WEIGHTED, 1, 1, 0.0);
    return true;
}

bool test_parity_log()
{
    CHECK_ALL_TYPES_ARGS(parityLoG, "LoG sigmas (1, 1, 1)", Vec<double>(1.0, 1.0, 1.0), 1);
    CHECK_ALL_TYPES_ARGS(parityLoG, "LoG sigmas (1.5, 1, 0.5)", Vec<double>(1.5, 1.0, 0.5), 1);
    CHECK_ALL_TYPES_ARGS(parityLoG, "LoG sigmas (1, 1, 0)", Vec<double>(1.0, 1.0, 0.0), 1);
    CHECK_ALL_TYPES_ARGS(parityLoG, "LoG sigmas (0, 1, 0)", Vec<double>(0.0, 1.0, 0.0), 1);
    CHECK_ALL_TYPES_ARGS(parityLoG, "LoG sigmas (0, 0, 0)", Vec<double>(0.0, 0.0, 0.0), 1);
    CHECK_ALL_TYPES_ARGS(parityLoG, "LoG sigmas (1, 1, 1) 4D", Vec<double>(1.0, 1.0, 1.0), 3);
    return true;
}

bool test_parity_high_pass_filter()
{
    CHECK_ALL_TYPES_ARGS(parityHighPassFilter, "HighPassFilter sigmas (2, 1.5, 1)", Vec<double>(2.0, 1.5, 1.0), 1);
    CHECK_ALL_TYPES_ARGS(parityHighPassFilter, "HighPassFilter sigmas (2, 2, 0)", Vec<double>(2.0, 2.0, 0.0), 1);
    CHECK_ALL_TYPES_ARGS(parityHighPassFilter, "HighPassFilter sigmas (2, 1.5, 1) 4D", Vec<double>(2.0, 1.5, 1.0), 3);
    return true;
}

//////////////////////////////////////////////////////////////////////////
// Wave 4 parity (StdFilter, VarFilter, EntropyFilter, WienerFilter) and
// Wave 5 parity (NLMeans)

// Compares results that both backends compute in double with the same shared
// code and then store in T. The variance subtracts two products, which the
// GPU may contract into a fused multiply-add while the host compiler does
// not, so the doubles can differ in their last bits:
//  - float/double: compared relative to the value (variances reach 1e4);
//  - integer types: a value sitting on an integer boundary may truncate to
//    either side, so they may differ by one count;
//  - bool: any non-zero value is true, and the zeros are exact on both
//    backends, so it must match exactly.
template <typename T>
bool checkTruncatedParity(const char* label, const ImageOwner<T>& outCpu, const ImageOwner<T>& outGpu)
{
    if (std::is_floating_point<T>::value)
        return checkParity(label, typeName<T>(), maxRelDiff(outCpu, outGpu), FLOAT_TOLERANCE);

    const double tolerance = (std::is_same<T, bool>::value) ? (0.0) : (1.0);
    return checkParity(label, typeName<T>(), maxAbsDiff(outCpu, outGpu), tolerance);
}

// Shared comparison for StdFilter and VarFilter: CPU vs GPU over the whole image
template <typename T, typename RunFn>
bool parityStatFilter(const char* label, RunFn run, Vec<std::size_t> kernelDims, KernelFill kernelFill, int numIterations, unsigned char numChannels)
{
    Vec<std::size_t> dims(21, 17, 9);
    ImageOwner<T> imIn(dims, numChannels, 1);
    ImageOwner<T> outCpu(T(0), dims, numChannels, 1);
    ImageOwner<T> outGpu(T(0), dims, numChannels, 1);
    ImageOwner<float> kernel(1.0f, kernelDims, 1, 1);
    fillPattern(imIn);

    if (kernelFill == KERNEL_BINARY)
        fillBinaryKernel(kernel);
    else if (kernelFill == KERNEL_WEIGHTED)
        fillTestKernel(kernel);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    run(ImageView<T>(imIn), cpuView, ImageView<float>(kernel), numIterations, CPU);
    run(ImageView<T>(imIn), gpuView, ImageView<float>(kernel), numIterations, GPU);

    return checkTruncatedParity(label, outCpu, outGpu);
}

// EntropyFilter runs on a float copy of the image on both backends and always
// returns float, whatever T is
template <typename T>
bool parityEntropyFilter(const char* label, Vec<std::size_t> kernelDims, KernelFill kernelFill, unsigned char numChannels)
{
    Vec<std::size_t> dims(21, 17, 9);
    ImageOwner<T> imIn(dims, numChannels, 1);

    // Different sentinels: a voxel neither backend writes shows up as a diff
    ImageOwner<float> outCpu(-1.0f, dims, numChannels, 1);
    ImageOwner<float> outGpu(1.0f, dims, numChannels, 1);
    ImageOwner<float> kernel(1.0f, kernelDims, 1, 1);
    fillPattern(imIn);

    if (kernelFill == KERNEL_BINARY)
        fillBinaryKernel(kernel);

    ImageView<float> cpuView(outCpu);
    ImageView<float> gpuView(outGpu);
    CudaCall_EntropyFilter::run(ImageView<T>(imIn), cpuView, ImageView<float>(kernel), CPU);
    CudaCall_EntropyFilter::run(ImageView<T>(imIn), gpuView, ImageView<float>(kernel), GPU);

    // With 0/1 kernel weights both backends fill identical histograms, so
    // only log2 and the summation order can differ (entropies are below 5)
    return checkParity(label, typeName<T>(), maxRelDiff(outCpu, outGpu), FLOAT_TOLERANCE);
}

// WienerFilter: CPU vs GPU over the whole image. The image has more voxels
// than a device block has threads, as the estimated-noise path needs: the
// GPU's cudaMinMax block reduction only covers power-of-2 block sizes, and
// smaller images get a block sized to the image.
template <typename T>
bool parityWienerFilter(const char* label, KernelFill kernelFill, double noiseVariance, unsigned char numChannels)
{
    Vec<std::size_t> dims(21, 17, 9);
    ImageOwner<T> imIn(dims, numChannels, 1);
    ImageOwner<T> outCpu(T(0), dims, numChannels, 1);
    ImageOwner<T> outGpu(T(0), dims, numChannels, 1);
    ImageOwner<float> kernel(1.0f, Vec<std::size_t>(3, 3, 3), 1, 1);
    fillPattern(imIn);

    if (kernelFill == KERNEL_BINARY)
        fillBinaryKernel(kernel);

    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    CudaCall_WienerFilter::run(ImageView<T>(imIn), cpuView, ImageView<float>(kernel), noiseVariance, CPU);
    CudaCall_WienerFilter::run(ImageView<T>(imIn), gpuView, ImageView<float>(kernel), noiseVariance, GPU);

    return checkTruncatedParity(label, outCpu, outGpu);
}

// NLMeans: CPU vs GPU on a volume chosen so the GPU result is deterministic.
// cudaNLMeans_mv writes each voxel's result into the buffer of patch means
// while other threads may still be reading that buffer for their neighbors,
// so in general the GPU output depends on thread scheduling (the CPU driver
// writes to a separate buffer and always reads the original means). Here the
// 4x4x2 volume is a single block of 32 threads (one warp), and the search
// window covers the whole volume, so every thread runs the same number of
// loop iterations and all of the warp's reads complete before its writes.
template <typename T>
bool parityNLMeans(const char* label, double h)
{
    Vec<std::size_t> dims(4, 4, 2);
    ImageOwner<T> imIn(dims, 1, 1);
    ImageOwner<T> outCpu(T(0), dims, 1, 1);
    ImageOwner<T> outGpu(T(0), dims, 1, 1);

    // Textured: every 3x3x3 patch has variance (two patches without variance
    // divide by zero)
    fillPattern(imIn);

    // Search radius 3 reaches every voxel from every voxel; patch radius 1
    ImageView<T> cpuView(outCpu);
    ImageView<T> gpuView(outGpu);
    CudaCall_NLMeans::run(ImageView<T>(imIn), cpuView, h, 3.0, 1.0, CPU);
    CudaCall_NLMeans::run(ImageView<T>(imIn), gpuView, h, 3.0, 1.0, GPU);

    // exp() also differs in its last bits between the backends
    return checkTruncatedParity(label, outCpu, outGpu);
}

bool test_parity_std_filter()
{
    CHECK_ALL_TYPES_ARGS(parityStatFilter, "StdFilter 3x3x3", runStdFilter, Vec<std::size_t>(3, 3, 3), KERNEL_ONES, 1, 1);
    CHECK_ALL_TYPES_ARGS(parityStatFilter, "StdFilter 4x4x2", runStdFilter, Vec<std::size_t>(4, 4, 2), KERNEL_BINARY, 1, 1);
    CHECK_ALL_TYPES_ARGS(parityStatFilter, "StdFilter 3x3x3 weighted 4D", runStdFilter, Vec<std::size_t>(3, 3, 3), KERNEL_WEIGHTED, 1, 2);

    // Multiple iterations for float/double only: a one-count difference in an
    // integer first pass is amplified by the second pass
    if (!parityStatFilter<float>("StdFilter 3x3x3 numIterations=2", runStdFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 1))
        return false;

    if (!parityStatFilter<double>("StdFilter 3x3x3 numIterations=2", runStdFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 1))
        return false;

    return true;
}

bool test_parity_var_filter()
{
    CHECK_ALL_TYPES_ARGS(parityStatFilter, "VarFilter 3x3x3", runVarFilter, Vec<std::size_t>(3, 3, 3), KERNEL_ONES, 1, 1);
    CHECK_ALL_TYPES_ARGS(parityStatFilter, "VarFilter 4x4x2", runVarFilter, Vec<std::size_t>(4, 4, 2), KERNEL_BINARY, 1, 1);
    CHECK_ALL_TYPES_ARGS(parityStatFilter, "VarFilter 3x3x3 weighted 4D", runVarFilter, Vec<std::size_t>(3, 3, 3), KERNEL_WEIGHTED, 1, 2);

    // Multiple iterations for float/double only (see test_parity_std_filter)
    if (!parityStatFilter<float>("VarFilter 3x3x3 numIterations=2", runVarFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 1))
        return false;

    if (!parityStatFilter<double>("VarFilter 3x3x3 numIterations=2", runVarFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 1))
        return false;

    return true;
}

bool test_parity_entropy_filter()
{
    // 0/1 kernels only: a fractional weight scales the value before it is
    // binned, and a product landing on a bin edge could fall either way
    CHECK_ALL_TYPES_ARGS(parityEntropyFilter, "EntropyFilter 3x3x3", Vec<std::size_t>(3, 3, 3), KERNEL_ONES, 1);
    CHECK_ALL_TYPES_ARGS(parityEntropyFilter, "EntropyFilter 4x4x2", Vec<std::size_t>(4, 4, 2), KERNEL_ONES, 1);
    CHECK_ALL_TYPES_ARGS(parityEntropyFilter, "EntropyFilter 3x3x3 binary 4D", Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 3);
    return true;
}

bool test_parity_wiener_filter()
{
    // bool is left out: a neighborhood without variance divides 0 by 0, the
    // NaN is then cast to the pixel type (undefined), and a bool image has
    // all-false/all-true neighborhoods. The pattern images of the other types
    // have variance in every neighborhood.

    // Explicit noise variance, in the middle of the local variances so both
    // branches of max(0, var - noise) are taken
    CHECK_NONBOOL_TYPES_ARGS(parityWienerFilter, "WienerFilter noiseVariance=2000", KERNEL_ONES, 2000.0, 1);
    CHECK_NONBOOL_TYPES_ARGS(parityWienerFilter, "WienerFilter noiseVariance=0", KERNEL_ONES, 0.0, 1);
    CHECK_NONBOOL_TYPES_ARGS(parityWienerFilter, "WienerFilter noiseVariance=2000 binary 4D", KERNEL_BINARY, 2000.0, 2);

    // Noise variance estimated from each volume (the default, -1)
    CHECK_NONBOOL_TYPES_ARGS(parityWienerFilter, "WienerFilter estimated noise", KERNEL_ONES, -1.0, 1);
    CHECK_NONBOOL_TYPES_ARGS(parityWienerFilter, "WienerFilter estimated noise binary 4D", KERNEL_BINARY, -1.0, 2);
    return true;
}

bool test_parity_nl_means()
{
    // bool is left out for the same reason as WienerFilter: two patches
    // without variance divide by zero
    CHECK_NONBOOL_TYPES_ARGS(parityNLMeans, "NLMeans h=4", 4.0);
    CHECK_NONBOOL_TYPES_ARGS(parityNLMeans, "NLMeans h=20", 20.0);
    return true;
}

#endif // !HYDRA_CPU_ONLY

bool test_parity_mean_filter()
{
    // Integer types are exact: both backends run the same per-pixel code and
    // every kernel-weight product is exact in double for this data.
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MeanFilter 3x3x3", runMeanFilter, Vec<std::size_t>(3, 3, 3), KERNEL_ONES, 1, 1, FLOAT_TOLERANCE);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MeanFilter 4x4x2", runMeanFilter, Vec<std::size_t>(4, 4, 2), KERNEL_ONES, 1, 1, FLOAT_TOLERANCE);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MeanFilter 3x3x3 weighted numIterations=2 4D", runMeanFilter, Vec<std::size_t>(3, 3, 3), KERNEL_WEIGHTED, 2, 2, FLOAT_TOLERANCE);
    return true;
}

bool test_parity_min_filter()
{
    // No accumulation, so every type (float/double included) must be exact
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MinFilter 3x3x3", runMinFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MinFilter 4x4x2", runMinFilter, Vec<std::size_t>(4, 4, 2), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MinFilter 3x3x3 numIterations=2 4D", runMinFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 2, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MinFilter 3x3x3 weighted", runMinFilter, Vec<std::size_t>(3, 3, 3), KERNEL_WEIGHTED, 1, 1, 0.0);
    return true;
}

bool test_parity_max_filter()
{
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MaxFilter 3x3x3", runMaxFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MaxFilter 4x4x2", runMaxFilter, Vec<std::size_t>(4, 4, 2), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MaxFilter 3x3x3 numIterations=2 4D", runMaxFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 2, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MaxFilter 3x3x3 weighted", runMaxFilter, Vec<std::size_t>(3, 3, 3), KERNEL_WEIGHTED, 1, 1, 0.0);
    return true;
}

bool test_parity_median_filter()
{
    // Binary kernels only: a weighted value is stored in the pixel type
    // without clamping, which is undefined when it does not fit.
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MedianFilter 3x3x3", runMedianFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MedianFilter 4x4x2", runMedianFilter, Vec<std::size_t>(4, 4, 2), KERNEL_ONES, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MedianFilter 1x1x1", runMedianFilter, Vec<std::size_t>(1, 1, 1), KERNEL_ONES, 1, 1, 0.0);
    CHECK_ALL_TYPES_ARGS(parityKernelFilter, "MedianFilter 3x3x3 numIterations=2 4D", runMedianFilter, Vec<std::size_t>(3, 3, 3), KERNEL_BINARY, 2, 2, 0.0);
    return true;
}

bool test_parity_gaussian()
{
    CHECK_ALL_TYPES_ARGS(parityGaussian, "Gaussian sigmas (2, 1.5, 1)", Vec<double>(2.0, 1.5, 1.0), 1, 1);
    CHECK_ALL_TYPES_ARGS(parityGaussian, "Gaussian sigmas (2, 2, 0)", Vec<double>(2.0, 2.0, 0.0), 1, 1);
    CHECK_ALL_TYPES_ARGS(parityGaussian, "Gaussian sigmas (2, 1.5, 1) numIterations=2", Vec<double>(2.0, 1.5, 1.0), 2, 1);
    CHECK_ALL_TYPES_ARGS(parityGaussian, "Gaussian sigmas (2, 1.5, 1) 4D", Vec<double>(2.0, 1.5, 1.0), 1, 3);
    return true;
}

bool test_parity_identity()
{
    CHECK_ALL_TYPES(parityIdentity);
    return true;
}

bool test_parity_elementwise_difference()
{
    CHECK_ALL_TYPES(parityElementWiseDifference);
    return true;
}

bool test_parity_min_max()
{
    CHECK_ALL_TYPES(parityGetMinMax);
    return true;
}

bool test_parity_sum()
{
    CHECK_ALL_TYPES(paritySum);
    return true;
}

bool test_parity_sum_2d()
{
    CHECK_ALL_TYPES(paritySum2D);
    return true;
}

bool test_parity_multiply_sum_odd_kernel()
{
    CHECK_ALL_TYPES(parityMultiplySumOdd);
    return true;
}

bool test_parity_multiply_sum_iterations()
{
    CHECK_ALL_TYPES(parityMultiplySumIterations);
    return true;
}

bool test_parity_multiply_sum_multi_channel()
{
    CHECK_ALL_TYPES(parityMultiplySumMultiChannel);
    return true;
}

bool test_parity_multiply_sum_even_kernel()
{
    CHECK_ALL_TYPES(parityMultiplySumEvenKernel);
    return true;
}

int main()
{
    bool allPassed = true;

    const int devCount = deviceCount();

    printf("Starting C++ CPU Parity Tests (%s build, %d CUDA device(s))\n", hydraIsCpuOnlyBuild() ? "CPU-only" : "GPU+CPU", devCount);
    printf("===========================\n");

    // CPU correctness: always run
    RUN_TEST(test_cpu_identity);
    RUN_TEST(test_cpu_elementwise_difference);
    RUN_TEST(test_cpu_sum);
    RUN_TEST(test_cpu_min_max);
    RUN_TEST(test_cpu_multiply_sum_odd_kernel);
    RUN_TEST(test_cpu_multiply_sum_even_kernel);
    RUN_TEST(test_cpu_multiply_sum_iterations);
    RUN_TEST(test_cpu_multiply_sum_multi_channel);
    RUN_TEST(test_cpu_multiply_sum_constant_border);
    RUN_TEST(test_cpu_mean_filter_odd_kernel);
    RUN_TEST(test_cpu_mean_filter_even_kernel);
    RUN_TEST(test_cpu_mean_filter_iterations);
    RUN_TEST(test_cpu_min_max_filter_odd_kernel);
    RUN_TEST(test_cpu_min_max_filter_even_kernel);
    RUN_TEST(test_cpu_min_max_filter_iterations);
    RUN_TEST(test_cpu_min_max_filter_weighted_kernel);
    RUN_TEST(test_cpu_median_filter_odd_kernel);
    RUN_TEST(test_cpu_median_filter_even_kernel);
    RUN_TEST(test_cpu_median_filter_single_voxel_kernel);
    RUN_TEST(test_cpu_median_filter_iterations);
    RUN_TEST(test_cpu_gaussian_3d);
    RUN_TEST(test_cpu_gaussian_zero_sigma);
    RUN_TEST(test_cpu_gaussian_iterations);
    RUN_TEST(test_cpu_gaussian_multi_channel);
    RUN_TEST(test_cpu_closure);
    RUN_TEST(test_cpu_opener);
    RUN_TEST(test_cpu_closure_opener_multi_channel);
    RUN_TEST(test_cpu_log_3d);
    RUN_TEST(test_cpu_log_zero_sigma);
    RUN_TEST(test_cpu_log_multi_channel);
    RUN_TEST(test_cpu_high_pass_filter);
    RUN_TEST(test_cpu_high_pass_filter_reference);
    RUN_TEST(test_cpu_std_var_filter_line);
    RUN_TEST(test_cpu_std_var_filter_volume);
    RUN_TEST(test_cpu_std_var_filter_iterations);
    RUN_TEST(test_cpu_entropy_filter);
    RUN_TEST(test_cpu_entropy_filter_multi_channel);
    RUN_TEST(test_cpu_wiener_filter_line);
    RUN_TEST(test_cpu_wiener_filter_volume);
    RUN_TEST(test_cpu_nl_means);
    RUN_TEST(test_cpu_nl_means_multi_channel);
    RUN_TEST(test_cpu_explicit_device_is_silent);
#ifdef HYDRA_CPU_ONLY
    RUN_TEST(test_cpu_only_implicit_fallback);
#endif

    // CPU vs. GPU parity: only with a CUDA device
    if (devCount > 0)
    {
        RUN_TEST(test_parity_identity);
        RUN_TEST(test_parity_elementwise_difference);
        RUN_TEST(test_parity_min_max);
        RUN_TEST(test_parity_sum);
        RUN_TEST(test_parity_sum_2d);
        RUN_TEST(test_parity_multiply_sum_odd_kernel);
        RUN_TEST(test_parity_multiply_sum_iterations);
        RUN_TEST(test_parity_multiply_sum_multi_channel);
        RUN_TEST(test_parity_multiply_sum_even_kernel);
        RUN_TEST(test_parity_mean_filter);
        RUN_TEST(test_parity_min_filter);
        RUN_TEST(test_parity_max_filter);
        RUN_TEST(test_parity_median_filter);
        RUN_TEST(test_parity_gaussian);
#ifndef HYDRA_CPU_ONLY
        RUN_TEST(test_parity_closure);
        RUN_TEST(test_parity_opener);
        RUN_TEST(test_parity_log);
        RUN_TEST(test_parity_high_pass_filter);
        RUN_TEST(test_parity_std_filter);
        RUN_TEST(test_parity_var_filter);
        RUN_TEST(test_parity_entropy_filter);
        RUN_TEST(test_parity_wiener_filter);
        RUN_TEST(test_parity_nl_means);
#endif
    }
    else
    {
        printf("No CUDA devices found (count=%d). Skipping CPU-vs-GPU parity tests.\n", devCount);
    }

    printf("\nTest Summary: %s\n", allPassed ? "PASSED" : "FAILED");

    return allPassed ? 0 : 1;
}
