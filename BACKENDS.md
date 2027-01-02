# Backends

*Part of the [siann documentation](README.md#documentation).*

A backend is the framework siann's GPU work runs through, the one `backend=` chooses: MLX or PyTorch's MPS backend
on Apple's GPU, PyTorch with Triton on NVIDIA GPUs, and PyTorch with Pallas on Google's TPUs (through TorchTPU, whose APIs are themselves experimental). The CPU always runs siann's own Rust code
([IMPLEMENTATION](IMPLEMENTATION.md#on-the-cpu)). siann runs the same kernels and methods on each backend and
checks every result against exact search. This page describes what each backend offers and its pitfalls; [BENCHMARKS](BENCHMARKS.md) has the full measurements. The comparisons run through
`benchmarks/backends.py`, which starts each backend in its own process.

## Summary

| Backend | Runs on | Custom kernels | Exact search, 1M x 128, 1,000 queries (L2 / L1) |
| --- | --- | --- | ---: |
| MLX 0.32 | GPU (Metal), CPU | yes: `mx.fast.metal_kernel` | 0.046 s / 0.081 s with siann's kernels |
| PyTorch 2.14.1 or newer, MPS backend | GPU (Metal), CPU | yes: `torch.mps.compile_shader` | 0.10 s / 0.082 s with siann's kernels |
| PyTorch, CUDA | NVIDIA GPUs | yes: Triton | on a T4, 200,000 x 128: 0.021 s / 0.066 s with siann's kernels |
| PyTorch, TPU | Google TPUs | yes: Pallas, through TorchTPU | exact search only (L2, cosine, inner product); [below](#pytorch-tpu) |

For reference, on the CPU: FAISS 1.16, the benchmark siann is measured against, takes 0.39 s / 1.8 s, and siann's
Rust code 0.47 s for L1.
With only each framework's built-in operations, every GPU backend is slower than FAISS on the CPU:
0.25-0.6 times its speed, the frameworks within 1.6 times of each other. **The GPU's advantage
comes entirely from custom kernels,** so a comparison of backends is mostly a comparison of how well
each supports them, and of the speed of its built-in matrix multiply.

## Backends and plug-ins

A backend is how siann's own GPU code reaches a GPU: the sections below. A plug-in is another library's
implementation, cuVS on NVIDIA GPUs, which siann can use beside its own for graphs; siann is
complete without it ([PLUGINS](PLUGINS.md)).

## MLX

Apple's array framework for its own chips ([ml-explore/mlx](https://github.com/ml-explore/mlx)), and siann's default GPU
backend. It evaluates lazily:
operations build a graph, which runs when a result is needed (`mx.eval`). Custom Metal kernels (Metal
is Apple's GPU programming language) are written as source strings through `mx.fast.metal_kernel`. Sizes
compiled in as template arguments make each new value compile a new kernel, so siann compiles in only the
sizes that set an array's length in registers or threadgroup memory (the dimension, k, threads per query)
and reads the rest, such as the batch size, from a small buffer at run time (`benchmarks/compile_cost.py`).

- **The fastest matrix multiply of the three:** 6.7 ms for 256 x 1M x 128, against PyTorch's 14.2 ms;
  fused with the norms through `mx.addmm`, 6.9 ms. This is why MLX leads on L2.
- **Evaluate each tile:** MLX evaluates lazily, so a search evaluated only at the end keeps every tile's
  distance matrix alive ([IMPLEMENTATION](IMPLEMENTATION.md#on-gpus-and-tpus)).
- **`argpartition` suits choosing a few dozen of a few thousand per row:** 0.30 ms for 100 rows of
  4,000 at k = 64, against 1.0 ms for siann's two-stage selection kernel, whose running top-k per thread
  does not fit in registers at that k. For the top 10 of a million, siann's kernel is the one to use
  ([IMPLEMENTATION](IMPLEMENTATION.md#on-gpus-and-tpus)).
- **`mx.compile`** (whole-function compilation) speeds up built-in L1 from 7.2 to 4.4 s, and does
  nothing for L2.
- **Its CPU backend is not competitive:** 15 times slower than FAISS.
- **A full buffer cache slows other code.** MLX keeps freed buffers for reuse, up to `mx.set_cache_limit`.
  Left full of one computation's buffers, it slows the next one, whose buffers are of other sizes: siann's
  GPU IVF ran slower after a built-in IVF had filled it, until `mx.clear_cache()`. A computation whose
  buffer sizes change on every call (gathers padded to each batch's longest row) defeats the cache, and
  rounding the sizes up to a few fixed ones restores it (`builtin_ivf.py` does both). By default the
  cache may hold as much as the GPU's working set, so siann caps it at its memory budget, unless the program
  has set a lower cap ([IMPLEMENTATION](IMPLEMENTATION.md#memory)).
- **A kernel's output past 2^31 elements overflows** (an `OverflowError` that terminates the process): the
  list-major scan's candidates for 100,000 GloVe queries at nprobe 364 come to 5.8 billion. siann's chunks
  keep each call far below it.

## PyTorch (MPS)

PyTorch's Metal backend, called MPS after Apple's Metal Performance Shaders ([pytorch.org](https://pytorch.org)).
`torch.mps.compile_shader` compiles Metal source into callable kernels (siann needs PyTorch 2.14.1 or newer: on
2.11 its kernels there return wrong neighbors), so siann's
kernels run on it with the Metal code unchanged (`siann.torch_kernels`, `siann.ivf_torch`).
`siann.Index(..., backend="torch")` uses it for every GPU step, building included, without importing MLX
(`pip install siann[torch]`); `backend="auto"` takes MLX where it finds a GPU, and PyTorch otherwise.

- **The same kernel runs at the same speed as in MLX:** L1 0.082 against 0.081 s; the top-k kernel 3.8
  against 4.2 ms per tile. A custom kernel's speed belongs to the kernel, not the framework.
- **The GPU IVF too** returns the same neighbors as MLX's, from the same float32, float16 or byte lists,
  and runs level with it on batches of 10,000 (`benchmarks/torch_select_ab.py`).
  PyTorch's fixed cost of about 0.2 ms per call makes it 0.84-0.97 times MLX's speed on batches of 100
  and 0.50-0.88 times on single queries.
- **The matrix multiply is about half MLX's speed,** and is the whole L2 gap (0.10 against 0.046 s).
  `torch.addmm` still helps: 18.1 against 31.4 ms per tile written out.
- **Its GPU can run slow for a while after other GPU work:** routing measured on a just-built index found
  it slower than it runs in some builds, so siann measures PyTorch's routes twice and keeps each path's
  best rate.
- **`torch.cdist(p=1)` builds the whole broadcast** (queries x vectors x dimensions) and fails beyond
  2^31 elements ("tensors requiring 64-bit indexing are not supported"); siann's harness passes it 16
  queries at a time.
- **FAISS and PyTorch cannot share a process on macOS:** each loads its own copy of the OpenMP
  runtime (the library both use for CPU threads), and the second aborts ("libomp.dylib already
  initialized"). Run them in separate processes.

## PyTorch (CUDA)

PyTorch on an NVIDIA GPU, with [Triton](https://triton-lang.org) (OpenAI's language for GPU kernels, written in
Python, which PyTorch's CUDA builds include) for siann's kernels (`siann.triton_kernels`). `backend="torch"` takes it
where PyTorch finds no Apple GPU and finds an NVIDIA one; nothing beyond PyTorch is needed, and CuPy adds a second
graph search, in CUDA, that `index.tune()` times against the Triton search and keeps where it is faster (`pip install
"siann[cuda12]"` or `"siann[cuda13]"`, for the machine's CUDA version; the plan names the search in use). Exact search and
graph search run on the GPU (the graph's by siann's beam search, its width calibrated to the recall target as on the
Mac: in Triton, `siann.triton_graph`, by default; in CUDA, `siann.cuda_graph`, where [CuPy](https://cupy.dev) is installed
and `index.tune()` found it faster, which compiles it at run time; the same neighbors either way), and so does the IVF (`siann.ivf_triton`: one Triton scan for every batch
size, with no list-major scan as on Apple's GPU). On a T4 it leads FAISS's GPU brute
force for L1 and L-infinity at every batch size, and is within 2-9% of it for L2, cosine and inner product at
1,000 queries per call ([Exact search on NVIDIA
GPUs](BENCHMARKS.md#exact-search-on-nvidia-gpus)); its IVF runs 1.6-3.1x FAISS's GPU IVF at the same recall in
batches, and its graph search 1.3-3.1x ([The IVF on NVIDIA GPUs](BENCHMARKS.md#the-ivf-on-nvidia-gpus), [Graphs on NVIDIA
GPUs](BENCHMARKS.md#graphs-on-nvidia-gpus)).

**AMD GPUs** should work in principle: PyTorch's ROCm builds expose an AMD GPU through the same `torch.cuda`
interface, and Triton has an AMD backend, so `backend="torch"` would run the same kernels there. It is untested:
siann has not run on AMD hardware, and the kernels' block sizes were tuned on NVIDIA's 32-thread warps, where
AMD's data-center GPUs run 64-thread wavefronts. cuVS, the NVIDIA plug-in, does not run there.

- **L2, cosine and inner product** are cuBLAS's matrix multiply through `torch.matmul`, then siann's Triton
  selection, which reads the matrix a tile at a time and keeps each query's best k in registers (a float's
  bits made to sort as the float does, negative distances included; ties by index). L1 and L-infinity are a
  Triton kernel that computes the distances and selects in one pass, writing no matrix.
- **`torch.topk` over a long row is slow:** 24.1 ms for 1,000 rows of 200,000 distances, against 6.1 ms for
  siann's selection.
- **`torch.addmm` adds the norms as a full matrix** (it expands the vector before the multiply): 21.9 ms
  against 15.2 ms for the bare product. siann's selection forms |x|^2 - 2 q.x (or -q.x) as it reads the
  product instead, so the matrix is written once and read once.
- **Large calls pay:** a call's copies, launches and final merge took a fifth of the time for 1,000 queries
  in calls of 256 (27.6 against 20.0 ms, `nvidia_exact_t4_product.txt`, `nvidia_exact_t4_tiles.txt`), so a
  call takes up to 4,096 queries on CUDA, within the memory budget.
- **Tested without a GPU:** the same code runs on PyTorch's CPU device through Triton's interpreter
  (`SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1`), which is how CI checks it against NumPy.

## PyTorch (TPU)

PyTorch on a Google Cloud TPU through [TorchTPU](https://github.com/google-pytorch/torch_tpu) (Google's PyTorch
backend for TPUs, the device `"tpu"`), with siann's kernel written in Pallas (JAX's kernel language,
`siann.pallas_kernels`) and called through TorchTPU's `torch.tpu.pallas.jax_op` (`siann.tpu`). `backend="torch"` takes
it where PyTorch finds no Apple or NVIDIA GPU and TorchTPU finds a TPU. Install `siann[tpu]` (TorchTPU and JAX) on a
Cloud TPU VM, with PyTorch's CPU build: `pip install "siann[tpu]" --extra-index-url
https://download.pytorch.org/whl/cpu`.

- **Exact search runs on the TPU,** by L2, cosine and inner product, for k up to 128: one kernel computes each tile
  of scores on the TPU's matrix unit at full float32 precision and keeps each query's best k as it goes, so no
  distance matrix reaches memory, and it finds the CPU's neighbors (ties by index). Batches are padded to 128,
  1,024 or 4,096 queries (larger ones go in calls of 4,096), so that a new batch size never compiles the kernel
  again. L1, L-infinity and larger k search on the CPU.
- **Approximate search and building run on the CPU:** the IVF, graphs and their builds. A TPU is built for dense
  matrix products, not the scattered reads an IVF scan or a graph search makes. `index.plan` says what runs where.
- **The kernel's speed,** measured through TorchTPU on a TPU v5e (Colab; `benchmarks/torchtpu_pallas_probe.py`,
  `torchtpu_pallas_v5e.txt`; Gaussian vectors, 128 dimensions, k = 10): over 1,000,000 vectors, 57,174 queries per
  second in batches of 1,000 against PyTorch's own exact search's 22,829 (2.5 times); over 200,000, 1.5-1.9
  times; and batches of 10,000 over a million vectors, whose distance matrix PyTorch's search cannot fit in the
  TPU's 16 GB.
- **What has been checked:** on a TPU v5e (Colab), siann's TPU backend passes every check of
  `benchmarks/tpu_backend_check.py` (`benchmarks/notebooks/tpu_backend.ipynb`, `tpu_backend_check_v5e.txt`): exact search
  there finds the CPU's neighbors by L2, cosine and inner product, at k = 1, 10 and 100 and batches of 1 to 5,000;
  L1 and k above 128 run on the CPU; an IVF index keeps approximate search on the CPU. Over 200,000 vectors of 128
  dimensions it searched 48,000-144,000 queries per second in batches of 100-4,096. In CI it runs on PyTorch's CPU
  device, the kernel through Pallas's interpreter and a stand-in for `jax_op` (`python/tests/test_tpu.py`), with a
  test that the kernel's annotations resolve as TorchTPU reads them. TorchTPU marks its own `jax_op`,
  through which siann calls the kernel, as experimental, so it may change.
- **When exact search moves to the TPU:** from siann's default batch size for the metric, measured on a Mac, until
  `index.tune()` measures this machine.
