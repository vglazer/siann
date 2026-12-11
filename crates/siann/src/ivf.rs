//! Inverted lists. Each base vector belongs to its nearest centroid's list, stored in blocks. A query finds
//! its `nprobe` nearest centroids, then scans their lists: one thread per query, so that single queries
//! are cheap and batches spread across cores; or, for large batches, list-major, each list scanned once for
//! all the queries that probe it.

use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// The order of a coarse step's candidates (distance, list): nearer first and, at equal distances (-0.0 equal to
/// 0.0), the lower list, so that which of several equally near lists is probed does not depend on the selection
/// (the GPU's coarse step orders them the same way).
fn nearer_then_lower(a: &(f32, u32), b: &(f32, u32)) -> std::cmp::Ordering {
    (a.0 + 0.0).total_cmp(&(b.0 + 0.0)).then(a.1.cmp(&b.1))
}

use super::elem::Elem;
use super::flat::flat_search;
use super::kernels::{
    L, QB, TopK, block_dists, block_dists_one, block_dists_one_direct, to_blocks,
};
use super::metric::{Kind, Metric, with_metric};
use super::{Mat, Result, ops};

/// The thread pool for split queries of `threads` threads, made once and kept. Split queries run on
/// a small pool of their own: on rayon's global pool (every core), a query injected into the pool
/// wakes its sleeping threads, which costs more than the split saves (BENCHMARKS.md, "Approximate search: single queries").
pub(crate) fn split_pool(threads: usize) -> Result<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| "split pool lock poisoned".to_string())?;
    if let Some(pool) = pools.get(&threads) {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("siann-split-{i}"))
            .build()
            .map_err(|e| format!("cannot start split pool: {e}"))?,
    );
    pools.insert(threads, Arc::clone(&pool));
    Ok(pool)
}

/// Each query's nearest `nprobe` lists from `products` (nq, nlist), its products with the centroids, as
/// BLAS computes them for a batch: ranked by |c|^2 - 2 q.c for L2 (the same order as the distance) and by
/// -q.c for inner product, selected as the Rust coarse step selects (in linear time, in no set order).
fn probes_from_products(
    products: Mat<'_, f32>,
    nq: usize,
    cnorms: &[f32],
    metric: Kind,
    nprobe: usize,
) -> Result<Vec<u32>> {
    let nlist = cnorms.len();
    if products.rows != nq || products.cols != nlist {
        return Err("products must be (nq, nlist)".into());
    }
    let l2 = match metric {
        Kind::L2 => true,
        Kind::Ip => false,
        _ => return Err("products give the coarse step for L2 and inner product only".into()),
    };
    let nprobe = nprobe.min(nlist);
    let mut out = vec![0u32; nq * nprobe];
    out.par_chunks_mut(nprobe)
        .zip(products.data.par_chunks(nlist))
        .for_each(|(o, row)| {
            let mut dist: Vec<(f32, u32)> = row
                .iter()
                .zip(cnorms)
                .enumerate()
                .map(|(c, (&pv, &n))| (if l2 { n - 2.0 * pv } else { -pv }, c as u32))
                .collect();
            if nprobe < nlist {
                dist.select_nth_unstable_by(nprobe - 1, nearer_then_lower);
            }
            for (o, &(_, c)) in o.iter_mut().zip(&dist[..nprobe]) {
                *o = c;
            }
        });
    Ok(out)
}

/// One inverted list: its vectors in blocks, and their ids in the base.
struct List<T> {
    blocks: Vec<[T; L]>,
    ids: Vec<u32>,
    /// The vectors row by row, if `T::ROW_MAJOR` (byte lists, for integer queries); else empty.
    rows: Vec<T>,
}

/// The inverted lists, stored as f32 or bytes.
enum Lists {
    F32(Vec<List<f32>>),
    U8(Vec<List<u8>>),
}

/// The vectors given for the lists, in their storage type: the base vectors themselves (f32), or their bytes.
pub enum Stored {
    F32,
    U8(Vec<u8>),
}

/// Runs `$body` with `$lists` the lists, whichever their storage.
macro_rules! with_lists {
    ($lists:expr, $l:ident => $body:expr) => {
        match $lists {
            Lists::F32($l) => $body,
            Lists::U8($l) => $body,
        }
    };
}

/// The threads a split query is spread over (`Ivf::search` with `split`).
pub const SPLIT: usize = 4;

/// The pieces a split query's work (the coarse step, the probed lists) is cut into, run on the [`SPLIT`] threads:
/// more pieces than threads, since the lists differ in size and a thread with a short piece takes another. Single
/// SIFT1M and Music-100 queries at recall 0.95 and 0.99 (benchmarks/cpu_constants.py), against 4 pieces: 4 Linux
/// ARM CPUs 0.60-0.81 of the time, an M3 Max 1.00-1.08. More threads (8) were faster still on Linux, 0.49-0.68,
/// but 1.17-1.64 on the M3 Max.
pub const SPLIT_TASKS: usize = 16;

/// How one query is searched: lists to scan, and parallel tasks (one: this thread).
#[derive(Clone, Copy)]
struct Probe {
    nprobe: usize,
    tasks: usize,
}

/// Each list's members (ids), in blocks.
fn make_lists<T: Elem>(members: Vec<Vec<u32>>, x: &[T], d: usize) -> Vec<List<T>> {
    members
        .into_par_iter()
        .map(|ids| {
            let row = |i: u32| &x[i as usize * d..(i as usize + 1) * d];
            let blocks = to_blocks(ids.iter().map(|&i| row(i)), d);
            let rows = if T::ROW_MAJOR {
                ids.iter().flat_map(|&i| row(i).iter().copied()).collect()
            } else {
                Vec::new()
            };
            List { blocks, ids, rows }
        })
        .collect()
}

/// Inverted lists over given centroids.
pub struct Ivf {
    pub d: usize,
    metric: Kind,
    nlist: usize,
    centroids: Vec<[f32; L]>,
    /// The centroids' squared norms, for a coarse step from BLAS products.
    cnorms: Vec<f32>,
    lists: Lists,
    /// A split query's threads and pieces: [`SPLIT`] and [`SPLIT_TASKS`] unless set ([`Ivf::set_split`]).
    split: (usize, usize),
}

impl Ivf {
    /// The threads and pieces a split query takes.
    pub fn split(&self) -> (usize, usize) {
        self.split
    }

    /// Sets the threads and pieces a split query takes, in place of [`SPLIT`] and [`SPLIT_TASKS`] (the Python
    /// package's `index.tune()`, which times them on this machine; at least one each).
    #[doc(hidden)]
    pub fn set_split(&mut self, threads: usize, tasks: usize) {
        self.split = (threads.max(1), tasks.max(1));
    }

    /// From base vectors `xb` and centroids `cents` (rows of `d`), searched by `metric`, each base vector
    /// in the list of its nearest centroid by `assign` (found by exact search), or in the list `lists`
    /// gives it; the lists store `stored` (the base vectors themselves, or the same in a smaller type).
    pub fn new(
        xb: Vec<f32>,
        cents: &[f32],
        d: usize,
        metric: Kind,
        assign: Kind,
        stored: Stored,
        lists: Option<&[i64]>,
    ) -> Result<Self> {
        match &stored {
            Stored::F32 => {}
            Stored::U8(h) => {
                if h.len() != xb.len() {
                    return Err("stored must have the shape of xb".into());
                }
                if h.iter().zip(&xb).any(|(&b, &v)| f32::from(b) != v) {
                    return Err(
                        "uint8 lists need xb's coordinates to be integers from 0 to 255, equal to stored"
                            .into(),
                    );
                }
            }
        }
        let nlist = cents.len() / d;
        if nlist == 0 {
            return Err("need at least one centroid".into());
        }
        let given: Option<Vec<u32>> = match lists {
            Some(a) => {
                if a.len() != xb.len() / d || a.iter().any(|&l| l < 0 || l as usize >= nlist) {
                    return Err("lists must give each base vector a list in range".into());
                }
                Some(a.iter().map(|&l| l as u32).collect())
            }
            None => None,
        };
        let centroids = to_blocks(cents.chunks_exact(d), d);
        let assignment = given.unwrap_or_else(|| {
            with_metric!(assign, M => flat_search::<M>(&centroids, d, nlist, &xb, 1, 256, false))
        });
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); nlist];
        for (i, &c) in assignment.iter().enumerate() {
            members[c as usize].push(i as u32);
        }
        let lists = match &stored {
            Stored::F32 => Lists::F32(make_lists(members, &xb, d)),
            Stored::U8(h) => Lists::U8(make_lists(members, h, d)),
        };
        let cnorms = (0..nlist)
            .map(|c| {
                let (b, l) = (c / L, c % L);
                centroids[b * d..(b + 1) * d]
                    .iter()
                    .map(|v| v[l] * v[l])
                    .sum()
            })
            .collect();
        Ok(Ivf {
            d,
            metric,
            nlist,
            centroids,
            cnorms,
            lists,
            split: (SPLIT, SPLIT_TASKS),
        })
    }

    /// The indices of the k nearest base vectors to each query of `xq` among the lists of its `nprobe`
    /// nearest centroids, flattened, nearest first; u32::MAX where fewer than k were found. With
    /// `products`, the queries' products with the centroids (as a BLAS matrix multiply gives them for a
    /// batch), the coarse step ranks those (L2 and inner product).
    pub fn search(
        &self,
        xq: &[f32],
        k: usize,
        nprobe: usize,
        split: bool,
        products: Option<Mat<'_, f32>>,
    ) -> Result<Vec<u32>> {
        self.run(xq, k, nprobe, split, products, None)
    }

    /// As [`Ivf::search`], each query's k nearest then ranked by their exact scores against `exact` (the index's
    /// float32 vectors, which the lists may round) by `kind`, as `ops::rank` ranks them, on the thread that
    /// searched it: (rows, -1 for none; scores). Ranking afterwards reads rows cached in other cores.
    #[allow(clippy::too_many_arguments)] // the search's and the ranking's
    pub fn search_ranked(
        &self,
        xq: &[f32],
        k: usize,
        nprobe: usize,
        split: bool,
        products: Option<Mat<'_, f32>>,
        exact: &[f32],
        kind: Kind,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        if !exact.len().is_multiple_of(self.d) {
            return Err("the exact vectors must be rows of d values".into());
        }
        let nq = xq.len() / self.d;
        let mut ids = vec![-1i64; nq * k];
        let mut scores = vec![0.0f32; nq * k];
        self.run(
            xq,
            k,
            nprobe,
            split,
            products,
            Some((exact, kind, &mut ids, &mut scores)),
        )?;
        Ok((ids, scores))
    }

    #[allow(clippy::type_complexity)] // the optional ranking's inputs and outputs, together
    fn run(
        &self,
        xq: &[f32],
        k: usize,
        nprobe: usize,
        split: bool,
        products: Option<Mat<'_, f32>>,
        ranked: Option<(&[f32], Kind, &mut [i64], &mut [f32])>,
    ) -> Result<Vec<u32>> {
        if k == 0 || nprobe == 0 {
            return Err("need k > 0 and nprobe > 0".into());
        }
        let d = self.d;
        let given = match products {
            Some(p) => Some(probes_from_products(
                p,
                xq.len() / d,
                &self.cnorms,
                self.metric,
                nprobe,
            )?),
            None => None,
        };
        let per = nprobe.min(self.nlist);
        let probe = |i: usize| given.as_ref().map(|g| &g[i * per..(i + 1) * per]);
        let (threads, tasks) = self.split;
        let pool = if split {
            Some(split_pool(threads)?)
        } else {
            None
        };
        let mut out = vec![u32::MAX; (xq.len() / d) * k];
        with_lists!(&self.lists, lists => with_metric!(self.metric, M => if let Some(pool) = &pool {
            pool.install(|| {
                for (i, (o, q)) in out.chunks_mut(k).zip(xq.chunks(d)).enumerate() {
                    self.search_one::<M, _>(lists, q, k, Probe { nprobe, tasks }, probe(i), o);
                }
            });
            // one query at a time over the pool: ranked here, after the batch, as ranking each costs no more
            if let Some((x, kind, ids, scores)) = ranked {
                for (((o, q), i), s) in out.chunks(k).zip(xq.chunks(d)).zip(ids.chunks_mut(k)).zip(scores.chunks_mut(k)) {
                    ops::rank_one(x, d, kind, q, o, i, s);
                }
            }
        } else {
            let batch = |out: &mut [u32], ranked: Option<(&[f32], Kind, &mut [i64], &mut [f32])>| match ranked {
                None => out.par_chunks_mut(k)
                    .zip(xq.par_chunks(d))
                    .enumerate()
                    .for_each(|(i, (o, q))| self.search_one::<M, _>(lists, q, k, Probe { nprobe, tasks: 1 }, probe(i), o)),
                Some((x, kind, ids, scores)) => out.par_chunks_mut(k)
                    .zip(xq.par_chunks(d))
                    .zip(ids.par_chunks_mut(k).zip(scores.par_chunks_mut(k)))
                    .enumerate()
                    .for_each(|(i, ((o, q), (r, s)))| {
                        self.search_one::<M, _>(lists, q, k, Probe { nprobe, tasks: 1 }, probe(i), o);
                        ops::rank_one(x, d, kind, q, o, r, s);
                    }),
            };
            batch(&mut out, ranked);
        }));
        Ok(out)
    }

    /// The same search, list-major: queries are grouped by the lists they probe, and each list is
    /// scanned once for all of them, `QB` queries at a time, so that it is read from memory once per
    /// batch rather than once per query. For large batches. `products`, as for `search`.
    pub fn search_list_major(
        &self,
        xq: &[f32],
        k: usize,
        nprobe: usize,
        products: Option<Mat<'_, f32>>,
    ) -> Result<Vec<u32>> {
        if k == 0 || nprobe == 0 {
            return Err("need k > 0 and nprobe > 0".into());
        }
        let given = match products {
            Some(p) => Some(probes_from_products(
                p,
                xq.len() / self.d,
                &self.cnorms,
                self.metric,
                nprobe,
            )?),
            None => None,
        };
        Ok(
            with_lists!(&self.lists, lists => with_metric!(self.metric, M => self.search_list_major_impl::<M, _>(lists, xq, k, nprobe, given.as_deref()))),
        )
    }

    /// The number of vectors in each list.
    pub fn list_sizes(&self) -> Vec<usize> {
        with_lists!(&self.lists, lists => lists.iter().map(|l| l.ids.len()).collect())
    }

    /// The distances from one query to every centroid, with their ids, in `tasks` parallel tasks
    /// (one: on this thread).
    fn coarse<M: Metric>(&self, q: &[f32], tasks: usize) -> Vec<(f32, u32)> {
        let d = self.d;
        let block = |(b, blk): (usize, &[[f32; L]])| {
            block_dists_one::<M>(q, blk)
                .into_iter()
                .enumerate()
                .map(move |(l, v)| (v, (b * L + l) as u32))
        };
        let mut coarse: Vec<(f32, u32)> = if tasks > 1 {
            let per = (self.centroids.len() / d).div_ceil(tasks);
            self.centroids
                .par_chunks(d * per)
                .enumerate()
                .flat_map_iter(|(c, chunk)| {
                    chunk
                        .chunks_exact(d)
                        .enumerate()
                        .flat_map(move |(i, blk)| block((c * per + i, blk)))
                })
                .collect()
        } else {
            self.centroids
                .chunks_exact(d)
                .enumerate()
                .flat_map(block)
                .collect()
        };
        coarse.truncate(self.nlist);
        coarse
    }

    /// The vectors of one list, pushed into `top` in order.
    fn scan_one<M: Metric, T: Elem>(
        &self,
        list: &List<T>,
        q: &[f32],
        q8: Option<&[u8]>,
        top: &mut TopK,
        buf: &mut Vec<[f32; L]>,
    ) {
        if let Some(q8) = q8 {
            // integer query, byte list: exact integer distances, vector by vector
            for (x, &id) in list.rows.chunks_exact(self.d).zip(&list.ids) {
                top.push(T::int_dist::<M>(q8, x) as f32, id);
            }
            return;
        }
        for (b, blk) in list.blocks.chunks_exact(self.d).enumerate() {
            let dists = if T::DIRECT {
                block_dists_one_direct::<M, T>(q, blk)
            } else {
                block_dists_one::<M>(q, T::as_f32(blk, buf))
            };
            for (l, v) in dists.into_iter().enumerate() {
                if let Some(&id) = list.ids.get(b * L + l) {
                    top.push(v, id);
                }
            }
        }
    }

    /// One query. With `tasks` above one (run on a split pool of that many threads), the coarse step
    /// and the list scans are spread over that many parallel tasks, each scanning a contiguous run of
    /// the probed lists, and the tasks' best k merged: the same result as one thread, ties included,
    /// as a best k breaks ties by id whatever the order of the scan.
    fn search_one<M: Metric, T: Elem>(
        &self,
        lists: &[List<T>],
        q: &[f32],
        k: usize,
        how: Probe,
        given: Option<&[u32]>,
        out: &mut [u32],
    ) {
        let Probe { nprobe, tasks } = how;
        // Byte lists with an integer query take the exact integer path.
        let q8 = if M::INTEGER {
            T::integer_query(q)
        } else {
            None
        };
        // The nearest nprobe centroids, unless the caller found them (a batch's coarse step through BLAS).
        let found: Vec<u32>;
        let probes: &[u32] = match given {
            Some(p) => p,
            None => {
                let mut coarse = self.coarse::<M>(q, tasks);
                let nprobe = nprobe.min(coarse.len());
                if nprobe < coarse.len() {
                    coarse.select_nth_unstable_by(nprobe - 1, nearer_then_lower);
                }
                found = coarse[..nprobe].iter().map(|&(_, c)| c).collect();
                &found
            }
        };
        // Scan their lists.
        let mut top = TopK::new(k);
        if tasks > 1 {
            let parts: Vec<TopK> = probes
                .par_chunks(probes.len().div_ceil(tasks).max(1))
                .map(|run| {
                    let mut t = TopK::new(k);
                    let mut buf = Vec::new();
                    for &c in run {
                        self.scan_one::<M, T>(
                            &lists[c as usize],
                            q,
                            q8.as_deref(),
                            &mut t,
                            &mut buf,
                        );
                    }
                    t
                })
                .collect();
            for t in &parts {
                for (&v, &id) in t.dist.iter().zip(&t.idx) {
                    top.push(v, id);
                }
            }
        } else {
            let mut buf = Vec::new();
            for &c in probes {
                self.scan_one::<M, T>(&lists[c as usize], q, q8.as_deref(), &mut top, &mut buf);
            }
        }
        out.copy_from_slice(&top.idx);
    }

    /// One list against the queries that probe it, `QB` at a time: the best k in this list for each
    /// of those queries, as (query, distances and ids).
    fn scan_list<M: Metric, T: Elem>(
        &self,
        list: &List<T>,
        queries: &[u32],
        xq: &[f32],
        k: usize,
    ) -> Vec<(u32, TopK)> {
        let d = self.d;
        let mut out = Vec::with_capacity(queries.len());
        let mut qq = vec![[0.0f32; QB]; d];
        let mut buf = Vec::new();
        for group in queries.chunks(QB) {
            for slot in qq.iter_mut() {
                *slot = [0.0; QB];
            }
            for (a, &qi) in group.iter().enumerate() {
                for (j, &v) in xq[qi as usize * d..(qi as usize + 1) * d]
                    .iter()
                    .enumerate()
                {
                    qq[j][a] = v;
                }
            }
            let mut tops: Vec<TopK> = (0..group.len()).map(|_| TopK::new(k)).collect();
            for (b, blk) in list.blocks.chunks_exact(d).enumerate() {
                let acc = block_dists::<M>(&qq, T::as_f32(blk, &mut buf));
                for (top, row) in tops.iter_mut().zip(&acc) {
                    for (l, &v) in row.iter().enumerate() {
                        if let Some(&id) = list.ids.get(b * L + l) {
                            top.push(v, id);
                        }
                    }
                }
            }
            out.extend(group.iter().copied().zip(tops));
        }
        out
    }

    fn search_list_major_impl<M: Metric, T: Elem>(
        &self,
        lists: &[List<T>],
        xq: &[f32],
        k: usize,
        nprobe: usize,
        given: Option<&[u32]>,
    ) -> Vec<u32> {
        let d = self.d;
        let nq = xq.len() / d;
        // Each query's nearest nprobe centroids, by exact search over the centroids, unless given.
        let (nprobe, probes) = match given {
            Some(p) => (p.len() / nq.max(1), p.to_vec()),
            None => {
                let nprobe = nprobe.min(self.nlist);
                let found = flat_search::<M>(&self.centroids, d, self.nlist, xq, nprobe, 32, false);
                (nprobe, found)
            }
        };
        // For each list, the queries that probe it.
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); self.nlist];
        for (qi, ps) in probes.chunks_exact(nprobe).enumerate() {
            for &c in ps {
                if let Some(m) = members.get_mut(c as usize) {
                    m.push(qi as u32);
                }
            }
        }
        // Scan each list once for all of its queries.
        let partial: Vec<Vec<(u32, TopK)>> = lists
            .par_iter()
            .zip(members.par_iter())
            .map(|(list, queries)| self.scan_list::<M, T>(list, queries, xq, k))
            .collect();
        // Merge: each query's best k over its lists.
        let mut tops: Vec<TopK> = (0..nq).map(|_| TopK::new(k)).collect();
        for (qi, t) in partial.iter().flatten() {
            let top = &mut tops[*qi as usize];
            for (&v, &id) in t.dist.iter().zip(&t.idx) {
                top.push(v, id);
            }
        }
        tops.iter().flat_map(|t| t.idx.iter().copied()).collect()
    }
}
