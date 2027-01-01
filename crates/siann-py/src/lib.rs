//! siann's CPU paths, in safe Rust: exact and IVF k-nearest neighbors for L1, L2, L-infinity and inner
//! product, the top-k that ranks BLAS products for L2 and inner product, and the scores of returned
//! neighbors. Built into the siann Python package as `siann._cpu`.
//!
//! The search itself is in the `siann` crate (`crates/siann`), plain Rust over slices; this crate binds it
//! to Python with PyO3:
//! it reads NumPy arrays (in place where it can), releases the GIL while the engine runs, and raises the
//! engine's errors as `ValueError`.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use siann::Mat;
use siann::elem::widen_half;
use siann::graph::{Graph, Rows};
use siann::metric::Kind;
use siann::ops::{self, Buffer, Changes};
use siann::products::ListProducts;
use siann::vectors::Vectors;

/// The engine's error, as Python's `ValueError`.
fn value_error(e: String) -> PyErr {
    PyValueError::new_err(e)
}

fn metric(name: &str) -> PyResult<Kind> {
    Kind::parse(name).map_err(value_error)
}

/// A C-contiguous float32 buffer with `d` columns, copied.
fn read(py: Python<'_>, buf: &Bound<'_, PyAny>, d: usize) -> PyResult<Vec<f32>> {
    let buf = PyBuffer::<f32>::get(buf)?;
    let v = buf.to_vec(py)?;
    if d == 0 || v.len() % d != 0 {
        return Err(PyValueError::new_err(
            "expected a C-contiguous float32 array with d columns",
        ));
    }
    Ok(v)
}

/// A NumPy matrix, read in place; `what` is the error if it is not C-contiguous.
fn mat<'a, T: numpy::Element>(a: &'a PyReadonlyArray2<'_, T>, what: &str) -> PyResult<Mat<'a, T>> {
    let (rows, cols) = a.as_array().dim();
    let data = a
        .as_slice()
        .map_err(|_| PyValueError::new_err(what.to_string()))?;
    Ok(Mat { data, rows, cols })
}

/// A NumPy vector, read in place; `what` is the error if it is not contiguous.
fn vector<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'_, T>, what: &str) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(what.to_string()))
}

/// The best k of each query's L2 distances, kept across blocks of base vectors, for exact L2 search
/// with the products from a BLAS matrix multiply (NumPy's `@`, Accelerate on a Mac): for each block,
/// `push_l2` takes the queries' products with the block's vectors and the vectors' squared norms, and
/// ranks by |x|^2 - 2 q.x (|q|^2 is the same for all of a query's candidates). Reads NumPy's arrays in
/// place, without copying; the queries' rows are split over threads.
#[pyclass]
struct L2TopK(siann::products::L2TopK);

#[pymethods]
impl L2TopK {
    #[new]
    fn py_new(nq: usize, k: usize) -> PyResult<Self> {
        Ok(L2TopK(
            siann::products::L2TopK::new(nq, k).map_err(value_error)?,
        ))
    }

    /// One block: `prod` (nq, m), C-contiguous float32, the products of the queries with base vectors
    /// `offset` to `offset + m`; `norms` (m,), their squared norms.
    fn push_l2(
        &mut self,
        py: Python<'_>,
        prod: PyReadonlyArray2<'_, f32>,
        norms: PyReadonlyArray1<'_, f32>,
        offset: usize,
    ) -> PyResult<()> {
        let p = prod
            .as_slice()
            .map_err(|_| PyValueError::new_err("prod must be C-contiguous"))?;
        let nm = vector(&norms, "norms must be contiguous")?;
        let tops = &mut self.0;
        py.detach(|| tops.push_l2(p, nm, offset))
            .map_err(value_error)
    }

    /// A group of IVF lists, each list `i` given as `prods[i]` (len(rows[i]), m_i), the products of
    /// the queries `rows[i]` (distinct within a list) with the list's m_i vectors, whose squared norms
    /// are `norms[i]` and whose ids in the base are `ids[i]`. The lists are ranked in parallel, each
    /// into its own best k per query, which are then merged into the queries' best k.
    fn push_l2_lists(
        &mut self,
        py: Python<'_>,
        prods: Vec<PyReadonlyArray2<'_, f32>>,
        norms: Vec<PyReadonlyArray1<'_, f32>>,
        ids: Vec<PyReadonlyArray1<'_, i64>>,
        rows: Vec<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<()> {
        let n = prods.len();
        if norms.len() != n || ids.len() != n || rows.len() != n {
            return Err(PyValueError::new_err(
                "prods, norms, ids and rows must have one entry per list",
            ));
        }
        let what = "arrays must be C-contiguous";
        let mut lists: Vec<ListProducts<'_>> = Vec::with_capacity(n);
        for i in 0..n {
            let p = prods[i]
                .as_slice()
                .map_err(|_| PyValueError::new_err(what))?;
            lists.push((
                p,
                vector(&norms[i], what)?,
                vector(&ids[i], what)?,
                vector(&rows[i], what)?,
            ));
        }
        let tops = &mut self.0;
        py.detach(|| tops.push_l2_lists(&lists))
            .map_err(value_error)
    }

    /// The indices of each query's k nearest, flattened (nq * k), nearest first.
    fn result<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.0.result().into_pyarray(py)
    }
}

/// Each returned neighbor's score, computed from the vectors in f32: for `ids` (nq, k) int64 rows of `x`
/// (n, d) and queries `q` (nq, d), both C-contiguous float32 and read in place, the Euclidean distance
/// for "l2", the sum of absolute differences for "l1", the largest for "linf" and the inner product for
/// "ip" (and cosine, on unit vectors); infinity (minus infinity for "ip") where an id is -1. Large batches
/// are spread over threads.
/// A CAGRA graph's links, (n, `degree`) int64, from a k-nearest-neighbor graph `knn` (n, k) int64, each row
/// a vector's candidates nearest first (-1 for none; its own row and repeats skipped): each vector's `degree / 2`
/// candidates with the fewest detours, then reverse links and its next-best candidates (siann::graph_build).
#[pyfunction]
fn optimize_graph<'py>(
    py: Python<'py>,
    knn: PyReadonlyArray2<'_, i64>,
    degree: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let m = mat(&knn, "knn must be C-contiguous")?;
    let (n, k) = (m.rows, m.cols);
    let out = py
        .detach(|| siann::graph_build::optimize(m.data, n, k, degree))
        .map_err(value_error)?;
    PyArray1::from_vec(py, out).reshape([n, degree])
}

/// Links for vectors added to a graph, without rebuilding it (siann::graph_build::extend): `links` (n, degree)
/// the graph's rows, `cand` (m, k) each new vector's candidates nearest first. Returns (m, degree).
#[pyfunction]
fn extend_graph<'py>(
    py: Python<'py>,
    links: PyReadonlyArray2<'_, i64>,
    cand: PyReadonlyArray2<'_, i64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let l = mat(&links, "links must be C-contiguous")?;
    let c = mat(&cand, "cand must be C-contiguous")?;
    let (n, degree, m, k) = (l.rows, l.cols, c.rows, c.cols);
    let out = py
        .detach(|| siann::graph_build::extend(l.data, n, degree, c.data, m, k))
        .map_err(value_error)?;
    PyArray1::from_vec(py, out).reshape([m, degree])
}

/// Each query's `k` nearest found by searching the graph `links` (n, degree; rows or -1) over `x` (n, d, its
/// float32 rows) by `metric` ("l1", "l2", "linf" or "ip"), `ef` candidates wide: rows (nq, k), nearest first, -1
/// where fewer were found. For extending a graph (siann._graph_build.extend_links): the candidates of the vectors
/// added to it, found in the graph as it was built.
#[pyfunction]
fn graph_candidates<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
    links: PyReadonlyArray2<'_, i64>,
    metric: &str,
    xq: PyReadonlyArray2<'_, f32>,
    k: usize,
    ef: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let kind = self::metric(metric)?;
    let (xm, l, q) = (
        mat(&x, "x must be C-contiguous")?,
        mat(&links, "links must be C-contiguous")?,
        mat(&xq, "xq must be C-contiguous")?,
    );
    if q.cols != xm.cols {
        return Err(PyValueError::new_err("xq must have x's columns"));
    }
    let found = py
        .detach(|| {
            let rows: siann::vectors::Shared = xm.data.to_vec().into();
            Graph::new(
                &rows,
                xm.cols,
                kind,
                Rows::F32(rows.clone()),
                l.data,
                l.cols,
                siann::graph::ENTRIES,
            )?
            .search(q.data, k, ef.max(k))
        })
        .map_err(value_error)?;
    let n = xm.rows;
    let out: Vec<i64> = found
        .iter()
        .map(|&r| if (r as usize) < n { i64::from(r) } else { -1 })
        .collect();
    PyArray1::from_vec(py, out).reshape([q.rows, k])
}

#[pyfunction]
fn scores<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
    q: PyReadonlyArray2<'_, f32>,
    ids: PyReadonlyArray2<'_, i64>,
    metric: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let kind = self::metric(metric)?;
    let what = "x, q and ids must be C-contiguous";
    let (xm, qm, im) = (mat(&x, what)?, mat(&q, what)?, mat(&ids, what)?);
    let out = py
        .detach(|| ops::scores(xm, qm, im, kind))
        .map_err(value_error)?;
    PyArray1::from_vec(py, out).reshape([im.rows, im.cols])
}

/// Ids and scores, both (nq, k).
type Ranked<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>);
/// Rank-based termination as Python passes it: (depth, patience, decaying weights (tau, beta, epsilon) or None).
type PyRankRule = (u32, u32, Option<(f32, f32, f32)>);
/// A graph search's early-termination rules as Python passes them: (the distance-based rule's factor, the rank-based rule),
/// either None for off.
type PyRules = (Option<f32>, Option<PyRankRule>);

fn as_rank_rule((depth, patience, decay): PyRankRule) -> siann::graph::RankRule {
    siann::graph::RankRule {
        depth,
        patience,
        decay: decay.map(|(tau, beta, epsilon)| siann::graph::RankWeights { tau, beta, epsilon }),
    }
}

fn as_rules((factor, rank_rule): PyRules) -> siann::graph::Rules {
    siann::graph::Rules {
        distance_rule: factor.map(|factor| siann::graph::DistanceRule { factor }),
        rank_rule: rank_rule.map(as_rank_rule),
    }
}

/// A counted graph search, as Python receives it: (ids, scores, hops, distances, found at, expanded or None).
type Counted<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray2<i64>>,
    Option<Bound<'py, PyArray1<i64>>>,
    Option<Traced<'py>>,
);

/// A traced search's every vector seen ([`siann::GraphStats`]): ids, distances, hops, parents, whether each entered
/// the best ef, and the count per query.
type Traced<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<u32>>,
);

/// The results of a search, ranked: each row of `ids` (nq, k) int64 rows of `x`, with their scores as
/// `scores` computes them, sorted best first by score (smallest for "l1", "l2", "linf"; largest for "ip"), ties
/// by id, and -1 last. Returns (ids, scores). Searches return this order, so that it always agrees with the
/// scores returned, whatever precision a path ranked in (the GPU's float16 lists).
#[pyfunction]
fn rank<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
    q: PyReadonlyArray2<'_, f32>,
    ids: PyReadonlyArray2<'_, i64>,
    metric: &str,
) -> PyResult<Ranked<'py>> {
    let kind = self::metric(metric)?;
    let what = "x, q and ids must be C-contiguous";
    let (xm, qm, im) = (mat(&x, what)?, mat(&q, what)?, mat(&ids, what)?);
    let (iv, sv) = py
        .detach(|| ops::rank(xm, qm, im, kind))
        .map_err(value_error)?;
    let shape = [im.rows, im.cols];
    Ok((
        PyArray1::from_vec(py, iv).reshape(shape)?,
        PyArray1::from_vec(py, sv).reshape(shape)?,
    ))
}

/// Ids, scores and how many masked rows each query met, (nq, k), (nq, k) and (nq,).
type Merged<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i64>>,
);

/// The search results of an index that has changed, merged: for each query, its candidates among the main
/// vectors `x` (`rows`, (nq, m) int64 rows of x, -1 for none) less those `dead` masks, named by `ids` (each
/// row's id; by default the row), and among the added vectors `xb` (`brows`, rows of xb, named by `bids`);
/// each scored as `scores` scores it, and the best k kept, ranked as `rank` ranks them (ties by id, -1 last).
/// Also returns how many of each query's main candidates were masked, so that a caller can search again the
/// queries left with too few.
#[pyfunction]
#[pyo3(signature = (x, q, rows, k, metric, dead = None, ids = None, xb = None, brows = None, bids = None))]
#[allow(clippy::too_many_arguments)] // PyO3 takes the keyword arguments as parameters
fn merge_results<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
    q: PyReadonlyArray2<'_, f32>,
    rows: PyReadonlyArray2<'_, i64>,
    k: usize,
    metric: &str,
    dead: Option<PyReadonlyArray1<'_, bool>>,
    ids: Option<PyReadonlyArray1<'_, i64>>,
    xb: Option<PyReadonlyArray2<'_, f32>>,
    brows: Option<PyReadonlyArray2<'_, i64>>,
    bids: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<Merged<'py>> {
    let kind = self::metric(metric)?;
    let what = "arrays must be C-contiguous";
    let (xm, qm, rm) = (mat(&x, what)?, mat(&q, what)?, mat(&rows, what)?);
    let buffer = match (&xb, &brows, &bids) {
        (Some(bx), Some(br), Some(bi)) => Some(Buffer {
            x: mat(bx, what)?,
            rows: mat(br, what)?,
            ids: vector(bi, what)?,
        }),
        (None, None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "merge_results: give xb, brows and bids together",
            ));
        }
    };
    let changes = Changes {
        dead: match &dead {
            Some(a) => Some(vector(a, what)?),
            None => None,
        },
        ids: match &ids {
            Some(a) => Some(vector(a, what)?),
            None => None,
        },
        buffer,
    };
    let (out_i, out_s, hits) = py
        .detach(|| ops::merge_results(xm, qm, rm, k, kind, changes))
        .map_err(value_error)?;
    let nq = qm.rows;
    Ok((
        PyArray1::from_vec(py, out_i).reshape([nq, k])?,
        PyArray1::from_vec(py, out_s).reshape([nq, k])?,
        PyArray1::from_vec(py, hits),
    ))
}

/// The rows of `x` scaled to unit length (for cosine), and how many rows were zero (left as they are).
#[pyfunction]
fn normalize<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, usize)> {
    let xm = mat(&x, "x must be C-contiguous")?;
    let (v, zeros) = py.detach(|| ops::normalize(xm.data, xm.cols));
    Ok((
        PyArray1::from_vec(py, v).reshape([xm.rows, xm.cols])?,
        zeros,
    ))
}

/// Each row's squared Euclidean norm (for ranking L2 by |x|^2 - 2 q.x).
#[pyfunction]
fn sq_norms<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let xm = mat(&x, "x must be C-contiguous")?;
    let out = py.detach(|| ops::sq_norms(xm.data, xm.cols));
    Ok(PyArray1::from_vec(py, out))
}

/// Whether every value of `x` is an integer from 0 to 255 (so that storing it as bytes loses nothing).
#[pyfunction]
fn is_bytes(py: Python<'_>, x: PyReadonlyArray2<'_, f32>) -> PyResult<bool> {
    let xm = mat(&x, "x must be C-contiguous")?;
    Ok(py.detach(|| ops::is_bytes(xm.data)))
}

/// The ids sorted by list and the lists' offsets.
type Grouped<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

/// The base vectors grouped by list: given each one's list (`assign`, int64, each below `nlist`), the ids sorted
/// by list, stably (a counting sort), and the offsets where each list starts (nlist + 1). Returns
/// (order, offsets).
#[pyfunction]
fn group_by_list<'py>(
    py: Python<'py>,
    assign: PyReadonlyArray1<'_, i64>,
    nlist: usize,
) -> PyResult<Grouped<'py>> {
    let a = vector(&assign, "assign must be contiguous")?;
    let (order, offsets) = ops::group_by_list(a, nlist).map_err(value_error)?;
    Ok((
        PyArray1::from_vec(py, order),
        PyArray1::from_vec(py, offsets),
    ))
}

/// k-means' update: each cluster's mean (its rows of `x` summed in row order in f32, then divided in f64, as
/// NumPy's `add.reduceat` and division compute it), and how many rows each has. Rows of `c` for empty
/// clusters are left as they are. Returns the counts; `c` (k, d) is updated in place.
#[pyfunction]
fn centroid_means<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
    assign: PyReadonlyArray1<'_, i64>,
    c: &Bound<'py, PyArray2<f32>>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let xm = mat(&x, "x must be C-contiguous")?;
    let a = vector(&assign, "assign must be contiguous")?;
    let (k, cd) = c.readonly().as_array().dim();
    let mut cw = c.readwrite();
    let cs = cw
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("c must be C-contiguous"))?;
    let counts = ops::centroid_means(xm, a, cs, k, cd).map_err(value_error)?;
    Ok(PyArray1::from_vec(py, counts))
}

/// Recall for calibration: the share of `found` (nq, k) neighbors, -1 a miss, whose `scores` are at least as
/// good as each query's true k-th score `kth` (nq,), with a relative tolerance of 1e-6 (ties count as found).
#[pyfunction]
fn recall_of(
    found: PyReadonlyArray2<'_, i64>,
    scores: PyReadonlyArray2<'_, f32>,
    kth: PyReadonlyArray1<'_, f32>,
    larger_better: bool,
) -> PyResult<f64> {
    let what = "arrays must be C-contiguous";
    let (f, s, t) = (mat(&found, what)?, mat(&scores, what)?, vector(&kth, what)?);
    ops::recall_of(f, s.data, t, larger_better).map_err(value_error)
}

/// Each row of `rows` (nq, m) without the query's own id `own` (nq,), its first `k` kept and -1 after: the truth
/// and the results when the calibration sample is the index's own vectors.
#[pyfunction]
fn without_own<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray2<'_, i64>,
    own: PyReadonlyArray1<'_, i64>,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let r = mat(&rows, "rows must be C-contiguous")?;
    let o = vector(&own, "own must be contiguous")?;
    let out = ops::without_own(r, o, k).map_err(value_error)?;
    PyArray1::from_vec(py, out).reshape([r.rows, k])
}

/// float16 values (their bits, a uint16 buffer) widened to f32 as the lists widen them: for
/// check_kernels.py, which compares every finite float16 with NumPy's conversion.
#[pyfunction]
fn widen_f16(py: Python<'_>, bits: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    let h = PyBuffer::<u16>::get(bits)?.to_vec(py)?;
    Ok(h.into_iter().map(widen_half).collect())
}

/// The CPU core of an index: the siann crate's `siann::Index`, built from the Python index's parts or loaded from
/// a file. Python's CPU searches run through its `rows`, and every search, the GPU's included, through its
/// `finish` (ranking, ids, padding), so that Python and a Rust service run the same code. Behind a read-write
/// lock: searches share it, and adding the IVF or the graph (at the first search that needs them) waits for them.
#[pyclass]
struct Core(RwLock<siann::Index>);

/// The NumPy array the Python package keeps for an index, lent to the engine instead of copied into it: float32,
/// C-contiguous and read-only (checked when lent), kept alive by the reference held here.
struct Lent {
    _array: Py<PyArray2<f32>>,
    addr: usize,
    len: usize,
}

impl Vectors for Lent {
    fn values(&self) -> &[f32] {
        // SAFETY: `addr` and `len` are the array's own float32 data, C-contiguous, not empty (checked in Core's
        // constructor); `_array` holds a reference to the array, which keeps that memory alive while `self` lives;
        // the array is read-only, so neither Python nor this crate's bindings write to it.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.addr as *const f32, self.len)
        }
    }
}

fn core_error(e: siann::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

impl Core {
    fn get(&self) -> PyResult<RwLockReadGuard<'_, siann::Index>> {
        self.0
            .read()
            .map_err(|_| PyValueError::new_err("the core's lock is poisoned"))
    }

    fn get_mut(&self) -> PyResult<RwLockWriteGuard<'_, siann::Index>> {
        self.0
            .write()
            .map_err(|_| PyValueError::new_err("the core's lock is poisoned"))
    }
}

#[pymethods]
impl Core {
    /// An exact index over `x` (n, d; normalized already for cosine) by `metric`, its rows known by `ids`. A
    /// read-only array is lent to the engine, which reads it in place for as long as the core lives; a writable
    /// one is copied.
    #[new]
    #[pyo3(signature = (x, metric, ids = None))]
    fn py_new(
        py: Python<'_>,
        x: PyReadonlyArray2<'_, f32>,
        metric: &str,
        ids: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Self> {
        let xm = mat(&x, "x must be C-contiguous")?;
        let d = xm.cols;
        let writeable: bool = x.getattr("flags")?.getattr("writeable")?.extract()?;
        let data: Arc<dyn Vectors> = if !writeable && !xm.data.is_empty() {
            Arc::new(Lent {
                _array: (*x).clone().unbind(),
                addr: xm.data.as_ptr() as usize,
                len: xm.data.len(),
            })
        } else {
            Arc::new(xm.data.to_vec())
        };
        let ids = match &ids {
            Some(a) => Some(vector(a, "ids must be contiguous")?.to_vec()),
            None => None,
        };
        let index = py
            .detach(|| siann::Index::lent(data, d, metric, ids))
            .map_err(core_error)?;
        Ok(Core(RwLock::new(index)))
    }

    /// The address of the vectors the engine reads: the NumPy array's own where it was lent, not copied.
    fn _vectors_address(&self) -> PyResult<usize> {
        Ok(self.get()?.vectors().as_ptr() as usize)
    }

    /// An index file saved by `index.save`, as a Rust service loads it.
    #[staticmethod]
    fn load(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let index = py
            .detach(|| siann::Index::load(&path))
            .map_err(core_error)?;
        Ok(Core(RwLock::new(index)))
    }

    /// Adds the IVF (siann::Index::set_ivf).
    fn set_ivf(
        &self,
        py: Python<'_>,
        centroids: PyReadonlyArray2<'_, f32>,
        assign: PyReadonlyArray1<'_, i64>,
        ivf_metric: &str,
        bytes: bool,
        nprobe: usize,
    ) -> PyResult<()> {
        let c = mat(&centroids, "centroids must be C-contiguous")?;
        let a = vector(&assign, "assign must be contiguous")?;
        py.detach(|| {
            self.get_mut()?
                .set_ivf(c.data, a, ivf_metric, bytes, nprobe)
                .map_err(core_error)
        })
    }

    /// The CPU's choices for this index: ((threads, pieces) of a split single query, or None without an IVF;
    /// the batch size exact search goes through the BLAS from).
    fn cpu_choices(&self) -> PyResult<(Option<(usize, usize)>, usize)> {
        Ok(self.get()?.cpu_choices())
    }

    /// Sets them (`index.tune()`; benchmarks/cpu_constants.py); a value not given is kept.
    #[pyo3(signature = (split=None, blas_from=None))]
    fn set_cpu_choices(
        &self,
        split: Option<(usize, usize)>,
        blas_from: Option<usize>,
    ) -> PyResult<()> {
        self.get_mut()?.set_cpu_choices(split, blas_from);
        Ok(())
    }

    /// Adds the graph (siann::Index::set_graph): links (n, degree) int64; its CPU search reads float16 copies of
    /// the rows where `half`, and starts from about `entries` entry vectors.
    #[pyo3(signature = (links, ef, half = false, entries = siann::graph::ENTRIES))]
    fn set_graph(
        &self,
        py: Python<'_>,
        links: PyReadonlyArray2<'_, i64>,
        ef: usize,
        half: bool,
        entries: usize,
    ) -> PyResult<()> {
        let l = mat(&links, "links must be C-contiguous")?;
        py.detach(|| {
            self.get_mut()?
                .set_graph(l.data, l.cols, ef, half, entries)
                .map_err(core_error)
        })
    }

    /// HNSW's upper layers above the graph (siann::Index::set_graph_layers): `levels` each node's top layer
    /// (empty: none), `widths` links per node on each layer from 1, `links` the nodes' upper lists in turn.
    fn set_graph_layers(
        &self,
        py: Python<'_>,
        entry: usize,
        levels: PyReadonlyArray1<'_, u32>,
        widths: Vec<usize>,
        links: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<()> {
        let levels = levels
            .as_slice()
            .map_err(|_| PyValueError::new_err("levels must be contiguous"))?;
        let links = links
            .as_slice()
            .map_err(|_| PyValueError::new_err("links must be contiguous"))?;
        py.detach(|| {
            self.get_mut()?
                .set_graph_layers(entry, levels, &widths, links)
                .map_err(core_error)
        })
    }

    /// The graph search's stopping rule beside its width (siann::Index::set_graph_stop): stop before a candidate
    /// whose score is more than `factor` times the k-th nearest found's; None: the width alone.
    #[pyo3(signature = (factor = None))]
    fn set_graph_distance_rule(&self, factor: Option<f32>) -> PyResult<()> {
        self.get_mut()?
            .set_graph_distance_rule(factor)
            .map_err(core_error)
    }

    /// The graph search's rank-based termination beside its width (siann::Index::set_graph_rank_rule): (depth, patience,
    /// decaying weights or None); None: off.
    #[pyo3(signature = (rank_rule = None))]
    fn set_graph_rank_rule(&self, rank_rule: Option<PyRankRule>) -> PyResult<()> {
        self.get_mut()?
            .set_graph_rank_rule(rank_rule.map(as_rank_rule))
            .map_err(core_error)
    }

    /// The candidate rows (nq, k) int64 of one CPU path (siann::Index::rows); `coarse` "auto", "blas" or "rust".
    #[pyo3(signature = (xq, k, path, width = 0, coarse = "auto"))]
    fn rows<'py>(
        &self,
        py: Python<'py>,
        xq: PyReadonlyArray2<'_, f32>,
        k: usize,
        path: &str,
        width: usize,
        coarse: &str,
    ) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let q = mat(&xq, "xq must be C-contiguous")?;
        let rows = py.detach(|| {
            self.get()?
                .rows(q.data, k, path, width, coarse)
                .map_err(core_error)
        })?;
        PyArray1::from_vec(py, rows).reshape([q.rows, k])
    }

    /// A search finished (siann::Index::finish): (ids, scores), (nq, k) each.
    fn finish<'py>(
        &self,
        py: Python<'py>,
        xq: PyReadonlyArray2<'_, f32>,
        rows: PyReadonlyArray2<'_, i64>,
        k: usize,
    ) -> PyResult<Ranked<'py>> {
        let (q, r) = (
            mat(&xq, "xq must be C-contiguous")?,
            mat(&rows, "rows must be C-contiguous")?,
        );
        let found = py.detach(|| {
            self.get()?
                .finish(q.data, r.data, r.cols, k)
                .map_err(core_error)
        })?;
        Ok((
            PyArray1::from_vec(py, found.ids).reshape([q.rows, k])?,
            PyArray1::from_vec(py, found.scores).reshape([q.rows, k])?,
        ))
    }

    /// The CPU paths the index can search by (siann::Index::paths), by name.
    fn paths(&self) -> PyResult<Vec<&'static str>> {
        Ok(self.get()?.paths().into_iter().map(|p| p.name()).collect())
    }

    /// Each query's k nearest as a Rust service searches (siann::Index::search_with): (ids, scores). `method` is
    /// "auto", "exact", "ivf", "graph" or a CPU path (siann::Method::Path: "cpu-list" and so on); `width` the IVF's
    /// nprobe or the graph's ef (the calibrated one where None); `rules`, a graph search's early termination in
    /// place of the index's (siann::Index::search_with_rules): (the distance-based rule's factor, the rank-based rule's
    /// (depth, patience, weights)), either None for off; None: the index's own.
    #[pyo3(signature = (xq, k, method = "auto", width = None, rules = None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        xq: &Bound<'_, PyAny>,
        k: usize,
        method: &str,
        width: Option<usize>,
        rules: Option<PyRules>,
    ) -> PyResult<Ranked<'py>> {
        let how = match method {
            "auto" => siann::Method::Auto,
            "exact" => siann::Method::Exact,
            "ivf" => siann::Method::Ivf { nprobe: width },
            "graph" => siann::Method::Graph { ef: width },
            path if path.starts_with("cpu-") => siann::Method::Path {
                path: siann::SearchPath::parse(path).map_err(core_error)?,
                width,
            },
            _ => {
                return Err(PyValueError::new_err(
                    "method is 'auto', 'exact', 'ivf', 'graph' or a CPU path such as 'cpu-list'",
                ));
            }
        };
        let d = self.get()?.dim();
        let v = read(py, xq, d)?;
        let rules = rules.map(as_rules);
        let found = py.detach(|| {
            self.get()?
                .search_with_rules(&v, k, how, rules)
                .map_err(core_error)
        })?;
        let nq = found.ids.len() / k;
        Ok((
            PyArray1::from_vec(py, found.ids).reshape([nq, k])?,
            PyArray1::from_vec(py, found.scores).reshape([nq, k])?,
        ))
    }

    /// Each query's k nearest by the graph's search on the CPU, `ef` wide (the calibrated width where None), with
    /// its work counted (siann::Index::graph_stats): (ids, scores, hops, distances, found at, and where
    /// `expanded`, the ids each query expanded, one query's after another's; else None); `rules` as for `search`;
    /// and where `trace`, every vector each query saw (ids, distances, hops, parents, the count per query), else None.
    #[pyo3(signature = (xq, k, ef = None, expanded = false, rules = None, trace = false))]
    #[allow(clippy::too_many_arguments)] // the search's settings and what to record
    fn graph_stats<'py>(
        &self,
        py: Python<'py>,
        xq: &Bound<'_, PyAny>,
        k: usize,
        ef: Option<usize>,
        expanded: bool,
        rules: Option<PyRules>,
        trace: bool,
    ) -> PyResult<Counted<'py>> {
        let d = self.get()?.dim();
        let v = read(py, xq, d)?;
        let st = py.detach(|| {
            self.get()?
                .graph_stats(&v, k, ef, expanded, rules.map(as_rules), trace)
                .map_err(core_error)
        })?;
        let nq = st.hops.len();
        Ok((
            PyArray1::from_vec(py, st.neighbors.ids).reshape([nq, k])?,
            PyArray1::from_vec(py, st.neighbors.scores).reshape([nq, k])?,
            PyArray1::from_vec(py, st.hops),
            PyArray1::from_vec(py, st.distances),
            PyArray1::from_vec(py, st.found_at).reshape([nq, k])?,
            expanded.then(|| PyArray1::from_vec(py, st.expanded)),
            trace.then(|| {
                (
                    PyArray1::from_vec(py, st.seen),
                    PyArray1::from_vec(py, st.seen_distance),
                    PyArray1::from_vec(py, st.seen_at),
                    PyArray1::from_vec(py, st.parent),
                    PyArray1::from_vec(py, st.seen_kept),
                    PyArray1::from_vec(py, st.seen_count),
                )
            }),
        ))
    }

    /// (len, dim, metric, kind, nprobe, ef, has_graph), as the crate reports them.
    #[allow(clippy::type_complexity)] // the tuple Python receives
    fn describe(
        &self,
    ) -> PyResult<(
        usize,
        usize,
        String,
        String,
        Option<usize>,
        Option<usize>,
        bool,
    )> {
        let i = self.get()?;
        Ok((
            i.len(),
            i.dim(),
            i.metric().into(),
            i.kind().into(),
            i.nprobe(),
            i.ef(),
            i.has_graph(),
        ))
    }
}

/// Writes an index file (a `.npz`, as `np.savez` writes one: siann::npz::write): `entries` are (name, NumPy element
/// type, shape, the values' bytes as a contiguous uint8 array).
#[pyfunction]
fn write_npz(
    py: Python<'_>,
    path: std::path::PathBuf,
    entries: Vec<(String, String, Vec<usize>, PyReadonlyArray1<'_, u8>)>,
) -> PyResult<()> {
    let data: Vec<&[u8]> = entries
        .iter()
        .map(|e| {
            e.3.as_slice()
                .map_err(|_| PyValueError::new_err("each array's bytes must be contiguous"))
        })
        .collect::<PyResult<_>>()?;
    let list: Vec<siann::npz::Entry<'_>> = entries
        .iter()
        .zip(&data)
        .map(|(e, d)| siann::npz::Entry {
            name: &e.0,
            descr: &e.1,
            shape: &e.2,
            data: d,
        })
        .collect();
    py.detach(|| siann::npz::write(&path, &list))
        .map_err(value_error)
}

/// Whether each id of `query` is one of `ids` (siann::ops::ids_in, NumPy's isin), for the id bookkeeping.
#[pyfunction]
fn ids_in<'py>(
    py: Python<'py>,
    query: PyReadonlyArray1<'_, i64>,
    ids: PyReadonlyArray1<'_, i64>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let (q, s) = (
        vector(&query, "query must be contiguous")?,
        vector(&ids, "ids must be contiguous")?,
    );
    let out = py.detach(|| ops::ids_in(q, s));
    Ok(PyArray1::from_vec(py, out))
}

/// The distinct ids, sorted (siann::ops::unique_ids).
#[pyfunction]
fn unique_ids<'py>(
    py: Python<'py>,
    ids: PyReadonlyArray1<'_, i64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let v = vector(&ids, "ids must be contiguous")?;
    let out = py.detach(|| ops::unique_ids(v));
    Ok(PyArray1::from_vec(py, out))
}

/// Whether the ids are the rows' own numbers, 0 to n - 1 (siann::ops::ids_are_rows).
#[pyfunction]
fn ids_are_rows(ids: PyReadonlyArray1<'_, i64>) -> PyResult<bool> {
    Ok(ops::ids_are_rows(vector(&ids, "ids must be contiguous")?))
}

/// The entry vectors of a GPU graph search: `width` rows spread evenly through n, -1 to `room` slots
/// (siann::graph::spread_entries).
#[pyfunction]
fn graph_entries<'py>(
    py: Python<'py>,
    n: usize,
    width: usize,
    room: usize,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let e = siann::graph::spread_entries(n, width, room).map_err(value_error)?;
    Ok(PyArray1::from_vec(py, e))
}

/// cuVS's starting nodes for a search `width` wide over n vectors of `degree` links (siann::graph::cuvs_entries).
#[pyfunction]
fn graph_cuvs_entries(
    py: Python<'_>,
    n: usize,
    width: usize,
    degree: usize,
) -> Bound<'_, PyArray1<i64>> {
    let e: Vec<i64> = siann::graph::cuvs_entries(n, width, degree)
        .into_iter()
        .map(i64::from)
        .collect();
    PyArray1::from_vec(py, e)
}

/// Whether siann's Rust code calls a BLAS (Accelerate, on macOS) for exact L2 and inner product.
#[pyfunction]
fn blas_available() -> bool {
    siann::blas::available()
}

/// Exact L2 (or inner product, with zero norms) through the BLAS siann's Rust code calls: each query's k nearest
/// rows of `x` (n, d), int64 (nq, k); `norms` the rows' squared norms.
#[pyfunction]
fn exact_blas<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
    norms: PyReadonlyArray1<'_, f32>,
    q: PyReadonlyArray2<'_, f32>,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let (xm, qm) = (
        mat(&x, "x must be C-contiguous")?,
        mat(&q, "q must be C-contiguous")?,
    );
    let nm = vector(&norms, "norms must be contiguous")?;
    if xm.cols != qm.cols {
        return Err(PyValueError::new_err(
            "x and q must have the same number of columns",
        ));
    }
    let found = py
        .detach(|| siann::products::exact_blas(xm.data, nm, xm.cols, qm.data, k))
        .map_err(value_error)?;
    let ids: Vec<i64> = found
        .into_iter()
        .map(|i| if i == u32::MAX { -1 } else { i64::from(i) })
        .collect();
    PyArray1::from_vec(py, ids).reshape([qm.rows, k])
}

/// The routes from measured rates, as `siann._ivf.measure_routes` decides them: `rates` (path, batch, queries per
/// second) in the order measured, `batches` the sizes timed, `gpu` whether the GPU was. Returns the routes as JSON.
#[pyfunction]
#[pyo3(signature = (rates, batches, gpu, start=None))]
fn routes_from_rates(
    rates: Vec<(String, u64, f64)>,
    batches: Vec<u64>,
    gpu: bool,
    start: Option<Vec<(u64, Vec<String>)>>,
) -> PyResult<String> {
    let v = siann::routes::from_rates_from(&rates, &batches, gpu, start.as_deref())
        .map_err(value_error)?;
    Ok(v.to_string())
}

/// The (path, batch) rates to time again (siann::routes::dips).
#[pyfunction]
fn route_dips(rates: Vec<(String, u64, f64)>) -> Vec<(String, u64)> {
    siann::routes::dips(&rates)
}

/// Routing's defaults (siann::routes::default_routes) for an index: the GPU backend in use or None, which
/// searches it has, its dimension, the CPU graph's calibrated width, whether the metric goes through BLAS, and the
/// batch sizes of the table. Returns the routes as JSON.
#[pyfunction]
#[pyo3(signature = (gpu, cpu_graph, gpu_graph, gpu_list, dim, graph_width, blas, batches))]
#[allow(clippy::too_many_arguments)]
fn default_routes(
    gpu: Option<String>,
    cpu_graph: bool,
    gpu_graph: bool,
    gpu_list: bool,
    dim: usize,
    graph_width: Option<u64>,
    blas: bool,
    batches: Vec<u64>,
) -> String {
    let f = siann::routes::Facts {
        gpu: gpu.as_deref(),
        cpu_graph,
        gpu_graph,
        gpu_list,
        dim,
        graph_width,
        blas,
    };
    siann::routes::default_routes(&f, &batches).to_string()
}

/// Candidates (name, rate) fastest first, `default` first unless another is MARGIN times faster
/// (siann::routes::ranked).
#[pyfunction]
fn ranked_with_margin(rates: Vec<(String, f64)>, default: &str) -> Vec<String> {
    let r: Vec<(&str, f64)> = rates.iter().map(|(n, v)| (n.as_str(), *v)).collect();
    siann::routes::ranked(&r, default)
        .into_iter()
        .map(str::to_string)
        .collect()
}

/// The batch size from which path b is taken over path a (siann::routes::crossover_with_margin): each a list of
/// (batch, rate).
#[pyfunction]
fn crossover_with_margin(a: Vec<(u64, f64)>, b: Vec<(u64, f64)>, default: u64) -> u64 {
    siann::routes::crossover_with_margin(&a, &b, default)
}

/// An index's routes (JSON, as the index file keeps them), parsed once, for the path each search takes.
#[pyclass]
struct Routes(siann::routes::Routes);

#[pymethods]
impl Routes {
    #[new]
    fn py_new(json: &str) -> PyResult<Self> {
        let v: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| PyValueError::new_err(format!("routes: {e}")))?;
        Ok(Routes(siann::routes::Routes::parse(&v)))
    }

    /// The path a batch of `batch` queries takes: `device` "cpu", "gpu" or None (either); `approximate`, exact
    /// search left out; `gpu`, the GPU usable; `graph`, the index has a graph; `graph_gpu`, the GPU searches it;
    /// `plugin_graph`, the plug-in's search too.
    #[pyo3(signature = (batch, device = None, approximate = false, gpu = false, graph = false, graph_gpu = false, plugin_graph = false))]
    #[allow(clippy::too_many_arguments)] // PyO3 takes the keyword arguments as parameters
    fn path(
        &self,
        batch: u64,
        device: Option<&str>,
        approximate: bool,
        gpu: bool,
        graph: bool,
        graph_gpu: bool,
        plugin_graph: bool,
    ) -> PyResult<String> {
        let device = match device {
            None => None,
            Some("cpu") => Some("cpu"),
            Some("gpu") => Some("gpu"),
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "device must be 'cpu' or 'gpu', not {other}"
                )));
            }
        };
        let can = siann::routes::Can {
            device,
            approximate,
            gpu,
            graph,
            graph_gpu,
            plugin_graph,
        };
        Ok(self.0.path(batch, &can))
    }
}

/// The CPU's default choices: the threads and pieces a split single query takes (siann::ivf::SPLIT, SPLIT_TASKS)
/// and the batch size exact search goes through the BLAS from (siann::products::BLAS_FROM).
#[pyfunction]
fn cpu_defaults() -> (usize, usize, usize) {
    (
        siann::ivf::SPLIT,
        siann::ivf::SPLIT_TASKS,
        siann::products::BLAS_FROM,
    )
}

/// The engine's threads: rayon's global pool (siann._threads sizes it at import).
#[pyfunction]
fn cpu_threads() -> usize {
    rayon::current_num_threads()
}

/// Sizes rayon's global pool (the engine's threads) to `n` threads, if it has not started yet (siann._threads, at
/// import: one thread per performance core on macOS). Returns whether it did.
#[pyfunction]
fn set_threads(n: usize) -> bool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .is_ok()
}

#[pymodule]
fn _cpu(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The engine's constants, so that Python keeps no copies of them.
    m.add("NEVER", siann::routes::NEVER)?;
    let routes = PyDict::new(m.py());
    for (name, from) in siann::routes::DEFAULTS {
        routes.set_item(name, from)?;
    }
    m.add("DEFAULT_ROUTES", routes)?;
    m.add("GRAPH_ENTRIES", siann::graph::ENTRIES)?;
    m.add("GRAPH_FEW_ENTRIES", siann::graph::FEW_ENTRIES)?;
    m.add("GRAPH_CUVS_ENTRIES", siann::graph::CUVS_ENTRIES)?;
    m.add("GRAPH_REFERENCE_RANK", siann::graph::REFERENCE_RANK)?;
    // the verified GPU kernel files (triton_graph.py, graph_metal.py) still import the 4.x name; it goes when the GPU
    // kernel work re-verifies them (the register of exceptions)
    m.add("GRAPH_STOP_K", siann::graph::REFERENCE_RANK)?;
    m.add("FORMAT", siann::FORMAT)?;
    m.add("FORMAT_VERSION", siann::FORMAT_VERSION)?;
    m.add_class::<Routes>()?;
    m.add_function(wrap_pyfunction!(graph_entries, m)?)?;
    m.add_function(wrap_pyfunction!(graph_cuvs_entries, m)?)?;
    m.add_function(wrap_pyfunction!(write_npz, m)?)?;
    m.add_function(wrap_pyfunction!(ids_in, m)?)?;
    m.add_function(wrap_pyfunction!(unique_ids, m)?)?;
    m.add_function(wrap_pyfunction!(ids_are_rows, m)?)?;
    m.add_function(wrap_pyfunction!(blas_available, m)?)?;
    m.add_function(wrap_pyfunction!(exact_blas, m)?)?;
    m.add_function(wrap_pyfunction!(routes_from_rates, m)?)?;
    m.add_function(wrap_pyfunction!(route_dips, m)?)?;
    m.add_function(wrap_pyfunction!(crossover_with_margin, m)?)?;
    m.add_function(wrap_pyfunction!(ranked_with_margin, m)?)?;
    m.add_function(wrap_pyfunction!(default_routes, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_threads, m)?)?;
    m.add_class::<Core>()?;
    m.add_class::<L2TopK>()?;
    m.add_function(wrap_pyfunction!(widen_f16, m)?)?;
    m.add_function(wrap_pyfunction!(scores, m)?)?;
    m.add_function(wrap_pyfunction!(rank, m)?)?;
    m.add_function(wrap_pyfunction!(merge_results, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(sq_norms, m)?)?;
    m.add_function(wrap_pyfunction!(is_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(group_by_list, m)?)?;
    m.add_function(wrap_pyfunction!(centroid_means, m)?)?;
    m.add_function(wrap_pyfunction!(recall_of, m)?)?;
    m.add_function(wrap_pyfunction!(without_own, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_graph, m)?)?;
    m.add_function(wrap_pyfunction!(extend_graph, m)?)?;
    m.add_function(wrap_pyfunction!(graph_candidates, m)?)?;
    Ok(())
}
