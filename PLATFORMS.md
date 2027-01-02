# Platforms

Where siann runs, which versions of the software around it it supports, and how to build it where no wheel fits.

## Support by platform

| Platform | Support |
| --- | --- |
| macOS, Apple silicon | supported: a wheel; the CPU and Apple's GPU |
| Linux, x86-64 | supported: a wheel (needs AVX2: Intel from 2013, AMD from 2015); the CPU and NVIDIA GPUs (`pip install "siann[cuda12]"` or `"siann[cuda13]"` adds CuPy, for the CUDA graph search `index.tune()` can choose) |
| Linux, ARM | supported: a wheel; the CPU |
| Google Cloud TPU VMs | experimental: `pip install "siann[tpu]"` adds the TPU backend ([BACKENDS](BACKENDS.md#pytorch-tpu)) |
| Linux, AMD GPUs (ROCm) | in principle (PyTorch's ROCm builds run Triton, which siann's NVIDIA path uses), untested: expect sharp edges |
| Windows, x86-64 | supported: a wheel (needs AVX2); the CPU. NVIDIA GPUs: not supported (siann's NVIDIA kernels are Triton's, which publishes no Windows wheels) and untested |

## Versions

siann supports one set of versions on every platform; installing it accepts newer ones, which are untested:

<!-- tested versions: scripts/tested_versions.py writes this table; edit the files it reads -->
| | Supported | Installable (beyond Supported: untested) |
| --- | --- | --- |
| Python | 3.13; 3.12 and 3.14 for the wheels' basic functions | 3.12 or later |
| NumPy | 2.5.5 | 2.5.5 or later |
| MLX (Apple's GPU) | 0.32.4 | 0.32.4 or later |
| PyTorch (NVIDIA GPUs; Apple's GPU through MPS) | 2.14.1 (on NVIDIA its CUDA 13.0 build) | 2.14.1 or later |
| Triton (siann's NVIDIA kernels) | 3.8.0 (the one PyTorch 2.14.1 pins) | the one PyTorch pins |
| JAX, TorchTPU (Google's TPUs) | 0.12.1, 0.3.0 | 0.11 or later, 0.2 or later |
| cuVS (the NVIDIA plug-in) | 26.06 | one whose CAGRA files are format 5 or 6 (PLUGINS) |
| Rust (building from source) | 1.100.0 | 1.88 or later |
<!-- end of tested versions -->

Python 3.13 with PyTorch 2.14.1 is the newest combination siann's NVIDIA GPU code supports: PyTorch 2.15 needs
Triton 3.9, which has no wheel for Python 3.13 on Linux, the Python of the NVIDIA environments siann's GPU code is
verified in. siann holds every platform to that set rather than support one set here and another there.

## Where no wheel fits

On an x86-64 processor without AVX2, a Mac with an Intel processor or another platform, `pip install --no-binary siann siann`
builds siann from source for that machine, with a [Rust](https://rustup.rs) toolchain
([DEVELOPMENT](DEVELOPMENT.md#building-from-source)); such builds are untested.
