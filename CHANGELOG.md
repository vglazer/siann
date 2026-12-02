# Changelog

siann's releases, newest first. From 1.0.0 the API (the names `siann` exports, and the Rust crate's documented
serving API) changes only with a new major version. Earlier releases are described on
[GitHub](https://github.com/vglazer/siann/releases).

## 1.0.0

### One engine, in Rust

- **Every CPU search runs in Rust,** from choosing the path to the final ranking, in one call from Python: the same
  code a Rust service runs through the `siann` crate, with the same results and speed.
- **BLAS built in.** siann's Rust code calls a BLAS (a library of matrix routines) itself: Apple's Accelerate on
  macOS, and a single-threaded OpenBLAS built into the Linux and Windows wheels. NumPy's BLAS plays no part, so the
  advice to import siann before NumPy, and its warning, are gone.
- **Index files are written by Rust,** and routing decisions are made there too.

### Faster

- **CPU graph search** computes distances with vector instructions: single queries 1.27-2.54 times faster (GloVe,
  Music-100, DBpedia), the same neighbors.
- **float16 rows for the CPU graph search from 256 dimensions,** converted by the processor's own instruction (ARM,
  x86-64 F16C): on DBpedia (1,536 dimensions) 1.16 times faster on single queries and 1.55 times in batches of 100,
  recall within 0.0005.
- **Scoring** at the end of every search is 5.3-5.7 times faster at 1,536 dimensions, about 2 times at 128.
- **Index.search's own overhead** drops from about 14 microseconds per call to about 4.

### Overrides

- `search(path=...)` chooses the device and method for one search; `index.paths` lists them. `search(ef=...)` sets
  the graph's search width, as `nprobe=` sets the IVF's.
- The Rust crate takes the same overrides: `Method::Path`, `SearchPath`, `Index::paths`.

### Fixes

- A graph built in a process that had already built another of the same size could come out different from one
  built alone; graphs are now the same either way.
- siann's Metal graph search could not run at 1,536 dimensions at its widest; its width is now held to what the
  GPU's threadgroup memory allows, and a GPU graph search that cannot reach the recall target is left out instead
  of the whole graph.
- `nprobe=` now always keeps a search on the IVF.

### Compatibility

- `gpu=` is now `backend=` (on `siann.Index`, `Index.load` and `siann.tune`): it chooses the framework siann's GPU
  work runs through (`"auto"`, `"mlx"` or `"torch"`), beside `device=`, which chooses where a search runs. The old
  name is refused with a message naming the new one.
- The optional mlxvs plug-in installs as `siann[mlxvs]` (formerly `siann[graph]`): siann builds and searches graphs
  without it.
- Type hints on the public arguments (`ArrayLike` for vectors and ids, `os.PathLike` for paths).
- The Rust crate needs Rust 1.88. `Method`, `SearchPath`, `Neighbors` and `Error` are non-exhaustive, and the
  methods the Python package uses to build an index from its parts are no longer part of the crate's documented
  API.
- Index files from 0.6 load as before.

### Benchmarks

siann against FAISS, every path pinned: on an Apple M3 Max, single queries 1.3-4.7 times FAISS's HNSW at the same
recall (0.96 times on 1,536-dimension embeddings at recall 0.95), large batches on the GPU 2.0-7.6 times; on an
NVIDIA T4, in batches, the IVF 1.8-3.1 times FAISS's GPU IVF and the graph 1.3-3.1 times. See [How it
compares](https://github.com/vglazer/siann#how-it-compares) and
[BENCHMARKS](https://github.com/vglazer/siann/blob/main/BENCHMARKS.md).
