# Hydra Image Processor

## Project Overview

Hydra Image Processor (Hydra) is a high-performance library for signal filters and image analysis, capable of handling 1-5 dimensional data (x, y, z, channels, time). Its core feature is the ability to efficiently process data larger than GPU memory by optimally chunking it and distributing higher-dimensional chunks across multiple GPUs, while ensuring energy-insulated boundary conditions to prevent edge artifacts.

The project consists of a core C++/CUDA library with bindings for:
*   **Python**: A Conda-installable package `hydra-image-processor`.
*   **MATLAB**: A toolbox interface.

## Key Technologies

*   **Languages**: C++, CUDA, Python, MATLAB.
*   **Build System**: CMake, Ninja.
*   **Package Managers**: Conda, Pip.
*   **CI/CD**: GitHub Actions.

## Directory Structure

*   `src/c/Cuda`: Core C++/CUDA implementation of image processing kernels and chunking logic.
*   `src/c/Python`: C++ source for the Python extension module (`Hydra.pyd`/`Hydra.so`).
*   `src/c/Mex`: C++ source for the MATLAB MEX interface.
*   `src/Python`: Source code for the Python package (`hydra_image_processor`).
*   `src/MATLAB`: MATLAB toolbox code and wrappers.
*   `cmake/`: CMake package config template (`hydra-config.cmake.in`).
*   `ports/hydra/`: vcpkg overlay port (`vcpkg.json`, `portfile.cmake`).
*   `scripts/`: Release helper scripts (`update-vcpkg-files.py`).
*   `.github/workflows`: CI/CD workflows (`ci.yml`, `release.yml`, `matlab-multibuild.yml`).

The conda-forge recipe lives in the external
`conda-forge/hydra-image-processor-feedstock` repository; there is no in-repo `recipe/`.

## Building and Running

### Prerequisites

*   NVIDIA GPU with CUDA support (at runtime; CI builds without a GPU).
*   CUDA Toolkit (12.x or 13.x; `nvcc` required to build).
*   CMake (3.23+) and Ninja (or Visual Studio generator on Windows).
*   C++ Compiler (MSVC on Windows, GCC/Clang on Linux).
*   Python 3.10+.

### Python Build (Local Development)

To build and install the Python package locally from the repository root:

```bash
# This project uses scikit-build-core: `pip install` drives CMake, compiles the
# CUDA extension, and installs the package.
pip install . --no-build-isolation -v
```

For fast local iteration targeting a single GPU architecture (e.g. `86` or `native`):

```bash
CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=native" pip install . --no-build-isolation -v
```

Alternatively, using the Visual Studio CMake preset defined in `CMakePresets.json`:

```bash
cmake --preset VS64
cmake --build --preset VS64-debug
```

Or for a C++-only install / downstream `find_package(Hydra CONFIG REQUIRED)` consumer (`Hydra::Hydra` / `Hydra::HydraCudaStatic`):

```bash
cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=native -DHYDRA_BUILD_BINDINGS=OFF -DHYDRA_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX=install
cmake --build build --config Release
cmake --install build
```

Or with Ninja directly for the Python extension:

```bash
cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --config Release --target HydraPy
```

### Conda Package Distribution

The package is distributed via the conda-forge feedstock
(`conda-forge/hydra-image-processor-feedstock`), a thin `pip install .` wrapper
around this repository's scikit-build-core build. There is no in-repo recipe;
releases are tag-driven (see CONTRIBUTING.md). Install with:

```bash
conda install -c conda-forge hydra-image-processor
```

### MATLAB Build

The MATLAB toolbox is built using the `.prj` file:
`src/MATLAB/HydraImageProcessor.prj`.

## Development Conventions

*   **Hybrid Implementation**: The Python package uses a "GPU-first, CPU-fallback" pattern. Wrappers in `src/Python/hydra_image_processor/core.py` try to call the compiled CUDA module and catch exceptions to fall back to local CPU implementations.
*   **Chunking Strategy**: Large images are automatically split into chunks that fit in GPU memory. This logic is handled in the C++ core (`ImageChunk.cpp`).
*   **Packaging**: The Python wheel includes the compiled extension binary (`Hydra.pyd` or `Hydra.so`) linked against the static CUDA runtime (`cudart_static`) plus top-level `HIP` and `Hydra` compatibility shims. No manual `libomp` DLL copy is performed.
*   **Testing**: GitHub CI runners have no GPU and only verify builds and imports. Run GPU accuracy tests locally after `git lfs pull`:
    *   C++: `ctest --test-dir build --output-on-failure` (target `test_accuracy`).
    *   Python: `python src/Python/Test/test_accuracy.py` (release gate; see `TESTING.md`).
*   **Branching**: `develop` is the integration branch; cut `feature/*` branches from `develop`, PR back into `develop`, and open a `develop` -> `main` PR for releases (see `CONTRIBUTING.md`).
