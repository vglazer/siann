# Backends

*Part of the [siann documentation](README.md#documentation).*

A Mac has several ways to run numerical code on its GPU and CPU, and PyTorch reaches NVIDIA GPUs too. siann
measures each of them on the same searches, with the same algorithms, and checks every result against exact
search. This page
describes what each backend offers and its pitfalls; [BENCHMARKS](BENCHMARKS.md) has the full
measurements. The comparisons run through `benchmarks/backends.py`, which starts each backend in its own
process.

## Summary

| Backend | Runs on | Custom kernels | Exact search, 1M x 128, 1,000 queries (L2 / L1) |
| --- | --- | --- | ---: |
| FAISS 1.16 | CPU | no (it is a library of indexes) | 0.39 s / 1.8 s |
| MLX 0.32 | GPU (Metal), CPU | yes: `mx.fast.metal_kernel` | 0.046 s / 0.081 s with siann's kernels |
| PyTorch 2.15, MPS backend | GPU (Metal), CPU | yes: `torch.mps.compile_shader` | 0.10 s / 0.082 s with siann's kernels |
| PyTorch, CUDA | NVIDIA GPUs | yes: Triton | on a T4, 200,000 x 128: 0.021 s / 0.066 s with siann's kernels |
| siann's Rust code | CPU | (it is the kernel) | L1: 0.47 s |

With only each framework's built-in operations, every GPU backend is slower than FAISS on the CPU:
0.25-0.6 times its speed, the frameworks within 1.6 times of each other. **The GPU's advantage
comes entirely from custom kernels,** so a comparison of backends is mostly a comparison of how well
each supports them, and of the speed of its built-in matrix multiply.

## Backends and plug-ins

A backend is how siann's own code reaches a device: the sections below. A plug-in is another library's
implementation, which siann can use in place of its own; siann is complete without any. Each GPU backend has
one, for CAGRA graphs (L2, cosine and inner product): [mlxvs](https://github.com/mikepapadim/mlxvs) on MLX
(cuVS's methods on the Mac; `pip install siann[mlxvs]`), and [cuVS](https://github.com/rapidsai/cuvs) on
PyTorch on NVIDIA GPUs (`pip install cuvs-cu12 cupy-cuda12x --extra-index-url=https://pypi.nvidia.com`, or the
CUDA 13 packages). Each builds graphs faster than siann's builder and searches them on the GPU. By default
(`graph_builder="auto"`, `graph_search="auto"`) siann builds with the plug-in where it is installed, and
calibrates and times both GPU searches, routing each batch size to the faster; the plan says which. `"siann"`,
`"mlxvs"` or `"cuvs"` chooses one, even where it is slower (to compare them, or to keep the graphs of a pipeline
built on the plug-in). siann searches cuVS's own graphs (siann._cuvs reads cuVS's CAGRA files), and cuVS siann's. A plug-in chosen where it cannot run is refused with the reason; a saved index that
chose one loads on any machine, with siann's own code where the plug-in cannot run, the plan saying so.

## MLX

Apple's array framework for its own chips ([ml-explore/mlx](https://github.com/ml-explore/mlx)), and siann's default GPU
backend. It evaluates lazily:
operations build a graph, which runs when a result is needed (`mx.eval`). Custom Metal kernels (Metal
is Apple's GPU programming language) are written as source strings through `mx.fast.metal_kernel`. Sizes
compiled in as template arguments make each new value compile a new kernel, so siann compiles in only the
sizes that set an array's length in registers or threadgroup memory (the dimension, k, threads per query)
and reads the rest, such as the batch size, from a small buffer at run time ([What a new batch size
costs](BENCHMARKS.md#what-a-new-batch-size-costs)).

- **The fastest matrix multiply of the three:** 6.7 ms for 256 x 1M x 128, against PyTorch's 14.2 ms;
  fused with the norms through `mx.addmm`, 6.9 ms. This is why MLX leads on L2.
- **Evaluate each tile:** MLX evaluates lazily, so a search evaluated only at the end keeps every tile's
  distance matrix alive ([IMPLEMENTATION](IMPLEMENTATION.md#on-the-gpu)).
- **`argpartition` suits choosing a few dozen of a few thousand per row:** 0.30 ms for 100 rows of
  4,000 at k = 64, against 1.0 ms for siann's two-stage selection kernel, whose running top-k per thread
  does not fit in registers at that k. For the top 10 of a million, siann's kernel is the one to use
  ([IMPLEMENTATION](IMPLEMENTATION.md#on-the-gpu)).
- **`mx.compile`** (whole-function compilation) speeds up built-in L1 from 7.2 to 4.4 s, and does
  nothing for L2.
- **Its CPU backend is not competitive:** 15 times slower than FAISS.
- **A full buffer cache slows other code.** MLX keeps freed buffers for reuse, up to `mx.set_cache_limit`.
  Left full of one computation's buffers, it slows the next one, whose buffers are of other sizes: siann's
  GPU IVF ran slower after a built-in IVF had filled it, until `mx.clear_cache()`. A computation whose
  buffer sizes change on every call (gathers padded to each batch's longest row) defeats the cache, and
  rounding the sizes up to a few fixed ones restores it (`builtin_ivf.py` does both). By default the
  cache may hold as much as the GPU's working set, so siann caps it at twice its memory budget, unless the
  program has set a lower cap ([IMPLEMENTATION](IMPLEMENTATION.md#memory)).
- **A kernel's output past 2^31 elements overflows** (an `OverflowError` that terminates the process): the
  list-major scan's candidates for 100,000 GloVe queries at nprobe 364 come to 5.8 billion. siann's chunks
  keep each call far below it.

## PyTorch (MPS)

PyTorch's Metal backend, called MPS after Apple's Metal Performance Shaders ([pytorch.org](https://pytorch.org)).
`torch.mps.compile_shader` (in PyTorch 2.15) compiles Metal source into callable kernels, so siann's
kernels run on it with the Metal code unchanged (`siann.torch_kernels`, `siann.ivf_torch`).
`siann.Index(..., backend="torch")` uses it for every GPU step, building included, without importing MLX
(`pip install siann[torch]`); `backend="auto"` takes MLX where it finds a GPU, and PyTorch otherwise.

- **The same kernel runs at the same speed as in MLX:** L1 0.082 against 0.081 s; the top-k kernel 3.8
  against 4.2 ms per tile. A custom kernel's speed belongs to the kernel, not the framework.
- **The GPU IVF too** returns the same neighbors as MLX's, from the same float32, float16 or byte lists,
  and runs level with it on batches of 10,000 ([PyTorch against MLX](BENCHMARKS.md#pytorch-against-mlx)).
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
where PyTorch finds no Apple GPU and finds an NVIDIA one; nothing beyond PyTorch is installed. Exact search and
graph search run on the GPU (the graph's by siann's Triton beam search, `siann.triton_graph`, its width calibrated
to the recall target as on the Mac), and so does the IVF (`siann.ivf_triton`: one Triton scan for every batch
size, with no list-major scan as on Apple's GPU). On a T4 it matches or leads FAISS's GPU
brute force from 1,000 queries per call, except for inner product and cosine ([Exact search on NVIDIA
GPUs](BENCHMARKS.md#exact-search-on-nvidia-gpus)); its IVF runs 1.4-3.1x FAISS's GPU IVF at the same recall, and
its graph search 1.3-3.0x ([The IVF on NVIDIA GPUs](BENCHMARKS.md#the-ivf-on-nvidia-gpus), [Graphs on NVIDIA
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

## FAISS

Meta's similarity-search library ([facebookresearch/faiss](https://github.com/facebookresearch/faiss)), the standard to beat. siann compares against its CPU indexes: the
flat index for exact search, IVF-Flat and IVF with scalar quantization, and HNSW (a graph index, its
strongest CPU method for approximate search), plain and compressed.

- **Its exact L2 is BLAS plus a top-k,** with Accelerate on a Mac, the same BLAS NumPy calls; siann's own
  BLAS path is faster mainly by choosing the tile sizes for the cache
  ([Exact search on the CPU](BENCHMARKS.md#exact-search-on-the-cpu)).
- **Set `faiss.cvar.distance_compute_blas_threshold = 20`** for exact L2 below 128 dimensions.
  FAISS 1.16 defaults it to 128,000, so with fewer queries it skips BLAS and runs 4-7 times slower
  (GloVe-100: 2.90 s against 0.42 s).
- **Keep its Metal GPU path's exact-search calls small.** FAISS 1.16's Mac builds include a Metal
  backend (flat and IVF indexes), whose GPU memory is counted outside the process: a call of 10,000
  queries against a million vectors needs more than 40 GB and can freeze the machine
  ([BENCHMARKS](BENCHMARKS.md#faisss-metal-path-on-the-gpu)). Its IVF index on the GPU is an opaque
  `faiss.Index`: set nprobe with `SearchParametersIVF`.
- **HNSW handles L1 well,** and is the method to beat for single queries and small batches.
- **Pad to a multiple of 8 dimensions for its compressed indexes.** Its scalar quantizer
  (`IndexIVFScalarQuantizer`, `IndexHNSWSQ`) has a fast SIMD path only for such dimensions: at 100
  (GloVe), float16 search is 6.5 times slower than at 104, and slower than float32. Zero columns leave
  L2 distances unchanged.
- **Its compressed indexes are strong.** `QT_8bit_direct` (bytes) and `QT_fp16` lists, not by residual,
  hold exactly the vectors siann's compressed lists do, and compression speeds up its HNSW 1.6-2.3
  times on SIFT. For bytes, FAISS also **rounds the query to integers** and computes in integer
  arithmetic: exact for integer queries like SIFT's, approximate for others.
- **Its IVF can split one query over threads** (`parallel_mode = 1`), but it pays about 100
  microseconds to wake the threads, as any split on a shared pool does.
- **Its inner product (`IndexFlatIP`) is faster than its L2** (0.29 against 0.46 s for 1,000 queries
  on GloVe), having no norms to add.
- **Its L-infinity (`METRIC_Linf`) is slow:** three times its own L1 time for exact search (0.97
  against 0.33 s on 200,000 Gaussian vectors).

## siann's Rust CPU code

Safe Rust in two crates: the engine (`crates/siann`, plain Rust, threaded with rayon, Rust's
data-parallelism library) and its Python bindings (`crates/siann-py`, through PyO3, the bridge that lets
Python call Rust), built into the package as `siann._cpu`. The engine has exact search and an IVF for L1,
L2, L-infinity and inner product, with the blocked layout described in
[IMPLEMENTATION](IMPLEMENTATION.md#on-the-cpu), IVF lists stored as float32, float16 or uint8, and
`L2TopK`, which ranks NumPy's BLAS products for exact L2. It exists for the cases where FAISS and the
frameworks' CPU backends fall short: exact L1 and L-infinity, and IVF for single queries.

The code relies on the compiler to turn plain loops into NEON instructions, without `unsafe` (which
explicit NEON intrinsics would need); the rules that keep it fast are in
[DEVELOPMENT](DEVELOPMENT.md#rules-for-changing-the-code). Rust has no stable float16 type (it exists
only in nightly builds), so float16 lists are stored as their 16-bit patterns and widened in safe code
(see [IMPLEMENTATION](IMPLEMENTATION.md#on-the-cpu), "float16 lists").
