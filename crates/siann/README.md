# siann (Rust)

Serve the nearest-neighbor indexes that the [siann](https://pypi.org/project/siann/) Python package builds:
load the file `index.save(path)` wrote, and search it on the CPU from a Rust service. This crate is the engine the
Python package itself runs on the CPU, so a Rust service finds the same neighbors, in the same order and with the
same scores. Build and calibrate where
building is fast (on a GPU, through siann's own builder, NVIDIA's cuVS or mlxvs on the Mac, or from a graph
cuVS or mlxvs saved, imported by the Python package's `siann.Index.from_cagra`, or an HNSW graph FAISS built,
by `siann.Index.from_hnsw`); serve the saved index on any machine.

```rust
let index = siann::Index::load("approx.siann")?;
let found = index.search(&queries, 10)?;      // queries: row by row, index.dim() values each
// found.ids, found.scores: queries x 10, best first; -1 where fewer than 10 were found
```

- **Methods:** exact search, the IVF and graphs (CAGRA graphs, or HNSW graphs FAISS built, searched from where a
  descent of their upper layers ends), for L2, cosine, inner product, L1 and L-infinity; vectors
  stored as float32 or bytes (and, for the graph's search from 256 dimensions, float16 copies, as the file says),
  and the index's own ids.
- **The same choices as Python:** each batch takes the CPU path the file's routes give for its size (siann's
  defaults, or those `index.tune()` measured), with the CPU's choices it measured, at the calibrated widths
  (nprobe, the graph's ef) and with the graph search's early-termination rules calibration kept (Adaptive Beam
  Search, Terminus; `Index::graph_rules` reads them, and `ef` is then a cap); `search_with` names a method and a width instead,
  or one path (`Method::Path`, `Index::paths`), as Python's `search(path=...)` does, and `search_with_rules` other
  rules (`Rules`, `Stop`, `Terminus`), as Python's `search(stop=...)` does.
- **Scores** are each metric's natural value: the distance for L2, L1 and L-infinity, the similarity for cosine
  and inner product.
- **Checked end to end:** the Python package's tests save indexes of every kind and metric, load each file here,
  and compare the results with the package's `index.search(..., device="cpu")`, which must be identical
  ([`python/tests/test_rust_serving.py`](https://github.com/vglazer/siann/blob/main/python/tests/test_rust_serving.py)).

It needs Rust 1.88 or later. `cargo run --release --example search -- index.siann` loads a file and searches it. The Python package binds
this crate as `siann._cpu` (through [`crates/siann-py`](https://github.com/vglazer/siann/tree/main/crates/siann-py)); its modules beyond the serving API are internal.
