//! Serving indexes that the [siann](https://pypi.org/project/siann/) Python package built: load the file
//! `index.save(path)` wrote, and search it on the CPU from Rust, with the same neighbors, in the same order, as
//! the Python package's search on the CPU. Build and calibrate where building is fast (a GPU, through siann's
//! own builder, NVIDIA's cuVS or mlxvs, or by importing a graph cuVS or FAISS built); serve the saved index from a
//! Rust service on any machine.
//!
//! ```no_run
//! let index = siann::Index::load("approx.siann")?;
//! let queries = vec![0.0f32; 10 * index.dim()];          // ten queries, row by row
//! let found = index.search(&queries, 10)?;              // each query's 10 nearest
//! println!("{:?} {:?}", &found.ids[..10], &found.scores[..10]);
//! # Ok::<(), siann::Error>(())
//! ```
//!
//! Exact search, the IVF and graphs (CAGRA graphs, or HNSW graphs FAISS built, each query descending HNSW's upper
//! layers first), for L2, cosine, inner product, L1 and L-infinity; each batch takes the CPU path the file's
//! routes give for its size (siann's defaults, or those `index.tune()` measured), at the calibrated widths and
//! with the early-termination rules calibration kept (distance-based and rank-based termination), unless
//! [`Index::search_with`] names a method or [`Index::search_with_rules`] other [`Rules`]. Scores are each metric's natural value (the distance for L2, L1 and
//! L-infinity; the similarity for cosine and inner product). The same code is the Python package's CPU engine;
//! its other modules are internal.

#![deny(unsafe_code)] // allowed only in `blas` (the calls into the platform's BLAS) and `half` (float16 widening)

#[doc(hidden)]
pub mod blas;
#[doc(hidden)]
pub mod elem;
#[doc(hidden)]
pub mod flat;
#[doc(hidden)]
pub mod graph;
#[doc(hidden)]
pub mod graph_build;
#[doc(hidden)]
pub mod half;
mod index;
#[doc(hidden)]
pub mod ivf;
#[doc(hidden)]
pub mod kernels;
#[doc(hidden)]
pub mod metric;
#[doc(hidden)]
pub mod npz;
#[doc(hidden)]
pub mod ops;
#[doc(hidden)]
pub mod products;
#[doc(hidden)]
pub mod routes;
#[cfg(test)]
mod tests;
#[doc(hidden)]
pub mod vectors;

pub use graph::{DistanceRule, RANK_DEPTH, REFERENCE_RANK, RankRule, RankWeights, Rules};
pub use index::{Error, Index, Method, Neighbors, SearchPath};
#[doc(hidden)]
pub use index::{FORMAT, FORMAT_VERSION, GraphStats};

/// An error, as a message: the bindings raise it as Python's `ValueError`.
#[doc(hidden)]
pub type Result<T> = std::result::Result<T, String>;

/// A matrix borrowed from the caller, row-major: `data` holds `rows` rows of `cols` values.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct Mat<'a, T> {
    pub data: &'a [T],
    pub rows: usize,
    pub cols: usize,
}
