# Hydra Image Processor Roadmap

This document assesses how far the current implementation is from the project's ideals and lays out the agreed plan of record:
five ordered steps, plus later phases, executed on feature branches that PR into `develop`.
It was last updated after merging PR #11 (`feature/matlab-ci`), PR #12 (`Development.Module`), and the `feature/vcpkg` CMake export/port salvage onto `develop`.
The re-arrangeable operation backlog referenced by Step 5 lives in [BACKLOG.md](BACKLOG.md).

## Vision

Hydra aims to be:

1. A library of **fast, GPU-accelerated filters** usable from multiple languages (C/C++, MATLAB, Python, C#, ...).
2. **Energy-isolated at image boundaries**: kernels are renormalized at edges instead of padding/reflecting,
   so no energy is invented or lost at borders.
3. **Runtime-hardware-aware**: images larger than GPU memory are chunked automatically,
   and work is distributed across multiple GPUs when available.

Parts of this vision are already real and load-bearing:

- The energy-insulated boundary exists: `KernelIterator` (`src/c/Cuda/KernelIterator.cu`) clips the kernel window at image borders,
  and `cudaMultiplySum` (`src/c/Cuda/CudaMultiplySum.cuh`) accumulates the in-bounds kernel weight and renormalizes.
- Chunking and multi-GPU distribution exist: `src/c/Cuda/ImageChunk.cpp` sizes chunks (including kernel-halo margins)
  to the smallest GPU's free memory, and every host driver stripes chunks across one OpenMP thread per GPU.
- The multi-language architecture exists: every operation is declared once in `src/c/ScriptCmds/ScriptCommands.h`,
  and X-macro passes in `GenCommands.h` generate the parsers, pixel-type dispatch, help text,
  and command tables consumed by both the Python and MATLAB frontends.

The gaps are in **distribution** (nothing is installable from a public registry today),
**reach** (no CPU path, no C ABI, NVIDIA-only),
and **throughput features** (no FFT, no cross-call GPU residency, no GPU-direct I/O).

## Gap assessment

| Goal | Current state | Distance |
| --- | --- | --- |
| conda / mamba / pixi / uv | **Shipped for conda/mamba/pixi (`v4.0.0`)** via `conda-forge/hydra-image-processor-feedstock`, `scikit-build-core`, `ci.yml`, and `release.yml`. PyPI sdist was intentionally skipped; `pip`/`uv` wait for Step 3 CPU wheels. | Small (Step 3 CPU wheels) |
| vcpkg / conan | **CMake install/export + overlay port ready** (`Hydra::Hydra` / `Hydra::HydraCudaStatic`, `ports/hydra/`, `scripts/update-vcpkg-files.py`). Verified with a standalone `find_package(Hydra CONFIG REQUIRED)` consumer. Port `SHA512` fills in on next tagged release; Conan and C ABI design note still open. | Small |
| CPU fallback | **All 19 C++ ops implemented on `feature/cpu-backend`** (pure C++17 `HYDRA_HOST_DEVICE` shared kernels, `CpuNotImplemented.h` removed, `CPU CI` matrix on Linux/Windows/macOS). Remaining: retire Python `local/core.py` stubs, deprecate MATLAB `+HIP/+Local`, publish CPU wheels / conda CPU variant. | Small |
| Pipelining (vRAM residency) | Every API call is a full upload-compute-download round trip. Composites (Closure, Gaussian, LoG) already ping-pong on-device within one call, but nothing survives across calls. | Medium-far |
| Additional filters / FFT | 19 compute commands today; zero FFT references; global ops (watershed, connected components) absent. Full candidate list now lives in [BACKLOG.md](BACKLOG.md). | Near for compositions, far for global ops |
| C# + NuGet | Nothing. No `extern "C"` API (only mangled C++ templates over `ImageView<T>`), shared-lib target commented out, empty `.def` files. | Far — needs C ABI + shared lib (later phase) |
| Non-NVIDIA GPU | Raw CUDA everywhere; zero OpenCL/SYCL/HIP references. The only backend seam is the generated `CudaCall_<Name>::run` stubs calling CUDA drivers directly. | Far — deliberately deferred (later phase) |
| GPU-direct disk I/O | The C++ core has zero file I/O by design (in-memory `ImageView` only). No GDS/nvImageCodec/nvTIFF references. | Far — and of questionable value (later phase) |

Cross-cutting status notes:

- **Version single-source**: `pyproject.toml` is the canonical version (`4.0.0`), read by CMake into `project(VERSION)` and `Version.h` (`<hydra/Version.h>`), at Python runtime via `importlib.metadata`, and enforced by `release.yml` (tag == `pyproject.toml` version).
- **CI status**: `ci.yml` gates Windows + Linux CUDA builds (`lfs: false`) and runs import smoke tests; **PR #11** (`matlab-multibuild.yml` overhaul + MATLAB smoke tests) and **PR #12** (Python 3.15 `Development.Module` fix) are merged into `develop`. CI runners are still GPU-less until the CPU backend (Step 3) lands.
- **Test data weight**: `test_data/` is ~435 MB of Git-LFS TIFFs; `ci.yml` already uses `lfs: false`.

## Development workflow

- **`develop` is the integration branch.** It starts by fast-forwarding to the current working HEAD plus this roadmap
  (`origin/develop` is a clean ancestor — 0 unique commits, 31 behind — so this is conflict-free).
  The old `conda-forge` dev branch is retired after the fast-forward; that name is reserved for the future feedstock.
- **All work happens on feature branches PR'd into `develop`** (e.g. `feature/version-single-source`,
  `feature/scikit-build-core`, `feature/cpu-backend-infra`). Useful material is pulled or cherry-picked from
  existing branches — notably `feature/vcpkg` — rather than merged wholesale (see Step 0).
- **`main` is the release branch**: untouched until the first `v4.0.0` release PR from `develop`; tags live there.
- **Parallel lanes.** Steps 1-2 (packaging: CMake install/export, recipes, CI) and Step 3 (CPU backend: `src/c/Cpu/`,
  dispatch macro, tests) touch mostly disjoint files and can proceed concurrently on separate feature branches
  once Step 0 lands. Step 4 should follow Step 3, because the CPU parity tests are the safety net for its refactoring.
  Backlog items (Step 5) unlock as Step 3's op waves land.

```text
Step 0: foundations (branch reset, version single-source, recipe fixes, install/export)
    │
    ├──► Step 1: conda / mamba / pixi / uv(sdist) ──► Step 2: vcpkg / conan
    │        (CPU wheels + conda CPU variant are Step 3 deliverables that close Step 1 follow-ups)
    │
    └──► Step 3: CPU fallback (parallel lane with Steps 1-2)
                │
                └──► Step 4: pipelining (design doc ──► device-apply refactor ──► executor)

Step 5: operation backlog (BACKLOG.md — seeded now, groomed continuously)
Later:  C ABI ──► C# + NuGet;  non-NVIDIA GPU assessment;  GPU-direct disk I/O
```

Effort key (solo-maintainer scale): **S** = days, **M** = 1-3 weeks, **L** = 1-2 months, **XL** = a quarter or more.

## Step 0 — Foundations (complete)

Status as of post-`v4.0.0` `develop`:

- **[Done] Branch reset**: `develop` is the integration branch (`feature/*` -> `develop` -> `main`), `v4.0.0` is tagged on `main`, and the old `conda-forge` dev branch name is retired.
- **[Done] Salvage `feature/vcpkg` by file, not by merge**:
  Implemented CMake `project(VERSION)` (parsed from `pyproject.toml`), `src/c/Version.h.in` (`@PROJECT_VERSION*@`),
  `cmake/hydra-config.cmake.in`, `HYDRA_BUILD_BINDINGS` / `HYDRA_INSTALL_CXX` options, `GNUInstallDirs` install rules,
  exported `Hydra::HydraCudaStatic` + `Hydra::Hydra` targets, `ports/hydra/` overlay port (`LICENSE.md`), and `scripts/update-vcpkg-files.py`.
  Verified with a standalone `find_package(Hydra CONFIG REQUIRED)` consumer build on GPU and confirmed Python wheels do not include C++ install artifacts.
  Skipped `.gitversion.yml` and self-hosted `hydra-ci.yml`.
- **[Done — revised] Single-source the version**: `pyproject.toml` (`[project].version = "4.0.0"`) is the single source of truth instead of a separate root `VERSION` file.
  CMake reads it into `project(VERSION)` and configures `Version.h`; `hydra_image_processor.__version__` reads installed package metadata; `release.yml` asserts tag == `pyproject.toml` version; PR #11 handles programmatic `.prj`/toolbox versioning.
- **[Done — superseded] Fix the known recipe bugs**: the in-repo `recipe/` and anaconda.org upload workflow were retired in `v4.0.0`.
  Distribution now goes solely through `conda-forge/hydra-image-processor-feedstock` as a patch-free `pip install .` wrapper.
- **[Done] License/metadata cleanup**: `LICENSE.md` is canonical (preserving both 2018 and 2020 copyright lines), duplicate `license.txt` removed,
  `pyproject.toml` points to `LICENSE.md`, and build-from-source instructions are in `readme.md` and `CONTRIBUTING.md`.
- **[Done] Small code prep for Step 3**: renamed `local.core.sum` to `sum_array` (avoiding shadowing Python's builtin `sum` and matching `local/__init__.py`);
  reserved `HYDRA_DEVICE_CPU = -2` and added `HYDRA_HOST_DEVICE` in `src/c/Cuda/Defines.h`.
- **[Done] Configurable CUDA arch list**: root `CMakeLists.txt` defines `CMAKE_CUDA_ARCHITECTURES` as a cache variable defaulting to `all-major` so packagers and developers can override it (e.g. `75`, `86`, `native`).

## Step 1 — conda / mamba / pixi / uv, with a documented update process (shipped in `v4.0.0`)

**Goal**: a user can `conda install`/`mamba install`/`pixi add` a GPU build, and the maintainer can publish an update with one tag push.

- **[Done] Python build integration — scikit-build-core** (L).
  `pyproject.toml` lives at the repo root, `pip install .` drives the top-level CMake, and `install(TARGETS HydraPy ...)` packages the extension plus top-level `HIP`/`Hydra` shims.
  Follow-up merged: **PR #12** switched `find_package(Python3)` to `Development.Module` / `Python3::Module` for Python 3.15 compatibility on conda-forge.
- **[Revised] PyPI / uv story**: PyPI sdist was intentionally **skipped** (`readme.md` states `pip`/`uv` are not currently supported; conda/mamba/pixi are the supported channels).
  **No CUDA wheels on PyPI** (GB-class, ABI-fragile, a maintenance treadmill).
  CPU-only wheels via cibuildwheel remain an explicit **Step 3 deliverable** that will add binary `pip`/`uv` installs.
- **[Done] conda-forge feedstock**: `v4.0.0` ships via `conda-forge/hydra-image-processor-feedstock` (Windows + Linux); in-repo `recipe/` and anaconda.org upload were retired.
  The CPU variant (`cuda_compiler_version: [None, 12.x/13.x]` matrix) remains a **Step 3 deliverable**.
  An optional root `pixi.toml` for contributor dev/test tasks has not been added yet.
- **[Done — revised] Release automation + documentation**: `.github/workflows/release.yml` validates tag == `pyproject.toml` version and creates the GitHub Release; conda-forge's autotick bot opens the feedstock bump PR.
  The release and verification process is documented in `CONTRIBUTING.md` and `TESTING.md` (instead of a separate `RELEASING.md`).
  MATLAB `.mltbx` packaging + smoke tests merged in **PR #11** (`feature/matlab-ci`).
- **[Done] LFS bandwidth**: `ci.yml` checks out with `lfs: false`. Long-term option remains moving test data to a GitHub Release asset or Zenodo.

## Step 2 — vcpkg / conan

**Goal**: a C++ consumer gets `find_package(Hydra)` from a registry, and each release updates the port automatically.

- **vcpkg** (overlay port done; release automation remaining).
  `ports/hydra/` (`vcpkg.json`, `portfile.cmake`), `HYDRA_BUILD_BINDINGS=OFF`, and `scripts/update-vcpkg-files.py` are on `develop`.
  Remaining: run `scripts/update-vcpkg-files.py <tag> <version>` against the next tagged release (or wire it into `release.yml`) to replace `SHA512 0`.
  Ship as an **overlay port / small self-hosted registry first**;
  submit to the central microsoft/vcpkg registry after 2-3 stable releases
  (central CI review of CUDA ports is slow, and every release needs a version-database PR).
- **conan** (S-M). Assess after vcpkg works: the Step 0 install/export is package-manager-agnostic,
  so a `conanfile.py` is mostly metadata. Publish to ConanCenter only if users ask;
  otherwise document consuming via `conan` from a git URL.
- **C ABI design note** (S, design only — implementation is a later phase):
  while the export surface is being shaped here, write down the flat C API design (see "Later phases")
  so Step 2's installed headers and targets don't need rework when it lands.

## Step 3 — CPU fallback (parallel lane with Steps 1-2; XL total)

**Goal**: every filter runs on machines without an NVIDIA GPU; implicit fallback **warns**;
a **strict flag** turns fallback into an error; CI finally executes filters.

- **Where the code lives**: new `src/c/Cpu/` mirroring the CUDA headers one-to-one (`CpuMultiplySum.h`, `CpuMaxFilter.h`, ...).
  Each defines a host driver with the **same name and signature** as its CUDA counterpart, inside `namespace CpuBackend`.
  Identical signatures keep the dispatch change to a two-line macro edit.
- **Dispatch, two layers**:
    1. CMake option `HYDRA_CPU_ONLY`: builds `src/c/Cpu/` only — no `LANGUAGES CUDA`, no `find_package(CUDAToolkit)`.
       This unlocks the Step 1 follow-ups (CPU wheels, conda CPU variant) and GPU-less CI.
    2. In dual builds, the generated stub body (`_SCR_GEN_TYPED_IMPL` in `src/c/ScriptCmds/GenCommands.h`, ~lines 182-186)
       becomes: if `device == HYDRA_DEVICE_CPU` or `deviceCount() == 0`, call `CpuBackend::cFoo(...)`,
       else call the CUDA driver.
       Fallback semantics move out of the Python/MATLAB wrappers and into C++, where every frontend inherits them.
       A future HIP backend is another namespace and another branch — no rewrite.
- **Fallback UX (explicit requirements)**:
    - **Warning on implicit fallback**: when `device == -1` (default) and no GPU is found, the dispatch emits a warning
      through each frontend's native channel — Python `RuntimeWarning`, MATLAB `warning('Hydra:cpuFallback', ...)`,
      C/C++ a stderr message (later a registerable callback). Explicitly requesting `device = HYDRA_DEVICE_CPU` is silent —
      intentional CPU use is not a fallback.
    - **Strict mode**: `HYDRA_REQUIRE_GPU=1` environment variable (following the existing `HYDRA_ENABLE_MUTEX` pattern
      in `src/c/ScriptCmds/HydraConfig.h`, surfaced via the `CheckConfig` command) makes implicit fallback an error
      instead of a warning. Useful for benchmarking and for pipelines where silent CPU execution would be misleading.
- **Boundary-condition & math parity is non-negotiable — share the code, don't reimplement it (decided)**:
    - Move `KernelIterator` method bodies into the header and decorate with `HYDRA_HOST_DEVICE`.
      The class is pure `Vec` arithmetic with no CUDA intrinsics,
      so a CPU loop using the same iterator performs **bit-identical per-pixel arithmetic** for neighborhood ops.
      Bitwise equality — not tolerance matching — becomes the test target (where reduction order permits).
    - Factor the fractional-coordinate trilinear accessor (`CudaImageContainer.cuh`, ~lines 46-100, hit by even-sized kernels)
      into a shared `HYDRA_HOST_DEVICE` free function (e.g. `src/c/Cuda/ImageSample.h`) used by both backends.
      This is exactly where silent divergence would hide.
    - Share single-source `HYDRA_HOST_DEVICE` per-pixel kernel bodies (e.g. `evalMultiplySumPixel(...)`, `evalMaxFilterPixel(...)`)
      parameterized over a lightweight image/kernel accessor so CUDA `__global__` wrappers and OpenMP CPU loops execute the exact same math.
    - **Preserve exact current GPU behavior first; track kernel fixes second**: during CPU parity bring-up, match existing GPU behavior faithfully and defer pre-existing kernel quirk fixes (e.g. `CudaMeanAndVariance.cuh` variance formula `SQR(kernVal*inVal) - SQR(mu)`, `CudaEntropyFilter.cuh` `i < 255` histogram loop and `maxValue` bin clamping) to separate follow-up PRs once parity tests are green.
      (`CudaGetMinMax.cuh` block-count truncation, power-of-2 reduction rounding, and partial-chunk retrieval bugs are already fixed on `develop`.)
- **Parallelization**: OpenMP `parallel for` over a flattened output-pixel index
  (mirroring `GetThreadBlockCoordinate` on the GPU side).
  Skip the `ImageChunk` machinery on CPU — host RAM is the ceiling.
  Caveat: MSVC ships OpenMP 2.0, so use signed flattened index loops (or `/openmp:llvm`).
- **Op implementation waves** (each op is S once the infrastructure exists):
    0. **[Done on `feature/cpu-backend`]** Infrastructure: `HYDRA_CPU_ONLY`, header-only `HYDRA_HOST_DEVICE` `KernelIterator`, shared `ImageSample.h` + host accessors, `BackendDispatch` (`HYDRA_REQUIRE_GPU` + warning callbacks), `GenCommands.h` dispatch, `CpuNotImplemented.h` stubs.
    1. **[Done on `feature/cpu-backend`]** `MultiplySum` (validates shared `HYDRA_HOST_DEVICE` evaluator + even-kernel parity with `max_diff=0`), `Sum`, `GetMinMax`, `ElementWiseDifference`, `IdentityFilter`, plus `test_cpu_parity` (`CppCpuParityTest`).
    2. **[Done on `feature/cpu-backend`]** `MeanFilter`, `Gaussian` (separable, reuses `evalMultiplySumPixel` with `max_diff=0`), `MinFilter`, `MaxFilter`, `MedianFilter`, plus multi-platform CPU-only CI (`.github/workflows/cpu-ci.yml`).
    3. **[Done on `feature/cpu-backend`]** `Closure`, `Opener`, `LoG`, `HighPassFilter` — pure compositions of waves 1-2 (plus shared `AddTwoImagesKernel.h`).
    4. **[Done on `feature/cpu-backend`]** `StdFilter`, `VarFilter`, `EntropyFilter`, `WienerFilter` — shared `EntropyFilterKernel.h` (with bounds/NaN/zero-width safety guards) and `WienerFilterKernel.h`.
    5. **[Done on `feature/cpu-backend`]** `NLMeans` — shared `NLMeansKernel.h`, separate output buffer on CPU (avoiding GPU in-place overwrite race), zero-allocation patch kernel. `CpuNotImplemented.h` removed; all 19 `SCR_CMD` operations now run on C++ CPU and in `.github/workflows/cpu-ci.yml` across Linux, Windows, and macOS.
- **Tracked pre-existing GPU kernel quirks (deferred per parity-first decision)**:
    - `CudaMeanAndVariance.cuh`: variance formula `SQR(kernVal*inVal) - SQR(mu)`; `StdFilter` can take `sqrt` of a tiny negative rounding error.
    - `CudaEntropyFilter.cuh`: `i < 255` histogram loop omits bin 255, and `maxValue` lands in bin 256 (OOB stack write now safely dropped on both backends while keeping `count` unchanged).
    - `CudaWienerFilter.cuh`: `var == 0` divides `0 / 0` (NaN); `cWienerFilter` declares min/max as `PixelTypeIn` against a `PixelTypeOut` buffer; `cudaMinMax` still has the non-power-of-2 block reduction bug already fixed in `cudaGetMinMax` and `cudaSum`.
    - `CudaNLMeans.cuh`: `cudaNLMeans_mv` overwrites `imageOutMean` in-place while neighbor threads may still read it; zero-variance patch pairs divide by zero; `cNLMeans` leaks `kernelMem` and never calls `constKernelMem.clean()`.
    - `CudaAddTwoImages.cuh`: `cAddTwoImages` launches its kernel with `(image2Factor, MIN_VAL, MAX_VAL)` in the `(minValue, maxValue, image2Factor)` slots (not in the command table; `LoG` calls the kernel directly).
    - `CudaVarFilter.cuh`: `cVarFilter` sizes devices using `cudaStdFilter` (harmless copy-paste).
- **Retire the language-native fallbacks** once the C++ backend covers them:
  delete the Python `local/core.py` stubs and the `_gpu_with_fallback` wrapper;
  deprecate MATLAB `+HIP/+Local` for one release with a warning
  (the toolbox functions pad/reflect at borders and therefore diverge from Hydra's boundary at edge pixels), then remove.
- **Testing and CI payoff** (M, woven through the waves):
    - New `src/c/test_back/test_cpu_parity.cpp` (pattern cloned from `test_accuracy.cpp`):
      CPU vs the `test_data/` ground-truth TIFFs on GitHub-hosted runners,
      plus CPU-vs-GPU bitwise comparison (via `device=-2` vs default) where a GPU exists.
    - Consolidate the loose Python scripts into a pytest suite under `src/Python/tests/`, parameterized over the 8 pixel types.
    - New CPU-only CI workflow (linux/macos/windows matrix, `-DHYDRA_CPU_ONLY=ON`) —
      the first CI in the project's history that computes anything.
    - Close the Step 1 follow-ups: CPU wheels via cibuildwheel to PyPI (uv users get binaries),
      CPU variant added to the conda-forge feedstock.
- **Risk mitigations**: land the `GenCommands.h` macro edit with the CUDA path only and diff preprocessor output
  before adding the CPU branch (an X-macro mistake breaks all 24 commands at once);
  add a dedicated even-kernel interpolation parity test;
  while in there, consider consolidating the 8-pixel-type list —
  currently duplicated across `ScriptCommandImpl.h`, `GenCommands.h`, and `LinkageTraitTfms.h` — into one X-macro header.
  Document clearly that CPU mode is a correctness/accessibility path, not a performance claim.

## Step 4 — Filter pipelining (XL; after Step 3; starts with a design doc)

**Goal**: run a chain of filters keeping data in vRAM as long as possible,
with the ability to emit intermediate results to host memory at chosen points.

This step explicitly begins with a **design document** (`docs/design/pipeline.md`, reviewed as its own PR)
before implementation — the descriptor format, memory model, and frontend API deserve deliberate design.
Direction of record, to be refined by that document:

- **A pipeline API ("declare the chain, execute once"), not exposed device handles.**
  An opaque GPU-array handle crossing the Python/MATLAB boundary drags in cross-language lifetime management,
  multi-GPU placement, and error-state surface —
  and is fundamentally incompatible with chunking (a chunked image cannot stay resident).
  The pipeline generalizes what Closure/Gaussian/LoG already do internally:
  per chunk, upload once, run every op in the chain via `CudaDeviceImages` ping-pong, download once.
  It works whether or not the image fits in vRAM — residency handles do not.
- **Intermediate outputs (host taps)**: each stage descriptor carries an `emit` flag;
  the executor retrieves that stage's ROI to a caller-provided host buffer in addition to feeding the next stage.
  Tapped stages cost one extra device-to-host copy — data still never makes a round trip back up.
  This satisfies "send intermediate results out to host memory" without breaking residency for the rest of the chain.
- **Prerequisite refactor — device-apply split** (L, mechanical, protected by Step 3's parity tests):
  split each CUDA driver into `deviceApply(residentBuffers, params, chunk)` plus the existing transfer shell.
  No behavior change; it is the enabling refactor for the executor and improves code health regardless.
- **Backend**: a `PipelineExecutor` consuming a list of op descriptors and calling the `deviceApply` entry points.
  The chunk halo becomes the **sum** of per-op kernel halos across the chain (extend `ImageChunk.cpp`),
  so interior pixels never see window clipping mid-chain
  and boundary semantics are identical to running the ops as separate calls.
  The CPU backend runs the same descriptor list trivially (taps are just pointer copies), keeping parity testable.
- **Frontend**: one new `SCR_CMD_NOPROC` command (e.g. `RunPipeline`)
  taking the descriptor list through the existing struct/deferred-type machinery,
  plus thin fluent builders in Python and MATLAB.
- Later, if profiling shows transfer-bound single-op workloads on fits-in-vRAM images,
  a residency handle can be added *on top of* the executor — do not lead with it.
- **Open questions for the design doc**: descriptor schema and intermediate pixel-type promotion (the `OutMap` machinery);
  halo-sum growth for long chains of large kernels (mid-chain re-tiling is research-grade — likely document the limit);
  multi-GPU chunk striping interaction with taps (output ordering); error semantics mid-chain;
  how strict mode (`HYDRA_REQUIRE_GPU`) applies to whole-pipeline fallback.

## Step 5 — Operation backlog (seeded now; groomed continuously)

The explicit, priority-ordered list of operations to implement lives in **[BACKLOG.md](BACKLOG.md)** —
one row per operation with priority, effort, chunking compatibility, dependencies, and status.
Reordering rows is reprioritizing; rows are mirrored to GitHub issues as they are picked up.
It includes the FFT work (frequency-domain convolution, bandpass/DoG, Richardson-Lucy deconvolution),
the cheap morphological compositions, new local kernels,
and the **global operations (connected components, watershed, distance transform)** —
which are listed with an explicit architecture caveat:
they require global propagation passes that conflict with the streaming-chunk design,
so each needs either a fits-on-one-GPU gate or a border-merge design before implementation.

Key technical notes that constrain backlog items:

- **FFT stack**: cuFFT on GPU (ships with the toolkit); **pocketfft** on CPU (BSD-3, header-only, powers NumPy/SciPy —
  FFTW rejected on GPL license). Chunking via overlap-add/overlap-save fits the existing `ImageChunk` margin model;
  FFT plan and scratch memory must join the chunk-size budget.
  Boundary story: default to **normalized convolution** (divide the zero-padded convolution by the convolution
  of a ones-mask), which reproduces the energy-insulated boundary exactly for one extra cacheable transform.
  cuFFT is a large *dynamic* redistributable — adding it breaks the "cudart_static-only, small packages" assumption
  that the conda and (future) NuGet packaging rely on; check before landing.
- **Global ops**: correct chunked versions are research-grade border-merging problems.
  The supported near-term posture is documented interop — Hydra for filtering, scikit-image/ITK for global
  segmentation — unless/until a fits-on-one-GPU mode is added.

## Later phases (after the five steps; kept on the map, no dates)

- **C ABI + shared library** (L; design written during Step 2, implemented here):
  `src/c/CApi/` with `HydraC.h` (pure C header), one exported function per operation (~24 total),
  pixel type as an enum in a caller-owned descriptor struct, 8-way type dispatch inside the shim,
  generated from the same `GenCommands.h` X-macros so new ops get C entry points automatically.
  Error codes + thread-local `hydra_last_error_message()`; nothing throws across the ABI.
  Built as `hydra_c` SHARED, statically linking the backend, `CXX_VISIBILITY_PRESET hidden` —
  the templated C++ surface never crosses a DLL boundary. Serves C#, Rust, Julia, Java, and ctypes alike.
  Testable without a GPU thanks to Step 3.
- **C# + NuGet** (M + M, after the C ABI): `bindings/csharp/` netstandard2.0 P/Invoke layer over `HydraC.h`
  with an ergonomic `Span<T>` API; NuGet with `runtimes/{win-x64,linux-x64}/native` layout from release artifacts;
  `dotnet test` runs on the CPU backend.
- **Non-NVIDIA GPU support** (assessment of record): **hipify/ROCm over SYCL/Kokkos** when the time comes.
  The kernels are idiomatic CUDA with direct HIP equivalents, and the Step 3 namespace seam accommodates
  a `HipBackend::` branch without redesign. SYCL/Kokkos would mean rewriting the kernel layer for a heavy dependency —
  unjustified while the CPU backend covers non-NVIDIA users.
  Trigger to act: demonstrated user demand plus access to AMD test hardware. Effort if triggered: L-XL.
- **GPU-direct disk I/O** (recommendation: defer): nvTIFF doesn't cover OME-TIFF/BigTIFF hyperstacks;
  GPUDirect Storage needs `nvidia-fs`/DGX-class deployments (Linux-only); nvImageCodec targets JPEG-family codecs.
  The pragmatic 80% win is **pinned-host-memory double-buffered prefetch** (M) feeding the Step 4 executor
  (e.g. `tifffile`/`zarr` readers filling `cudaHostRegister`-ed buffers), overlapping disk I/O with compute.
  Any I/O layer belongs in the Python package or a `hydra-io` companion — never in `src/c/Cuda`.
  Revisit only after Step 4 ships and profiling shows I/O-bound pipelines.

## Top risks

1. **LFS bandwidth exhaustion** — 435 MB of test data multiplied by a growing CI matrix; address in Step 1 before adding jobs.
2. **conda-forge review latency for CUDA recipes** (weeks) — the anaconda.org channel is the hedge;
   the Step 3 CPU variant strengthens the submission.
3. **X-macro edits break all 24 commands at once** — mitigate with staged landing and preprocessor-output diffing (Step 3).
4. **cuFFT vs the "cudart_static-only, small redistributables" assumption** that conda and NuGet packaging rely on —
   a standing cross-check whenever FFT backlog items start.
5. **Version-drift regression** — the tag == `VERSION` CI guard is the enforcement;
   without it the five-version chaos returns.
6. **CPU performance expectations** — document CPU mode as a correctness and accessibility path, not a performance claim.
