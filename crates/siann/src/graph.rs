//! Search of a proximity graph on the CPU: each vector linked to `degree` near ones (a CAGRA graph, built on
//! the GPU by cuVS or mlxvs), searched best first from a spread set of entry vectors (as CAGRA starts from
//! many: a graph's clusters need not be linked to each other), keeping the `ef` nearest found so far,
//! as HNSW searches its bottom layer. One thread per query; a query's visited vectors are marked in a
//! per-thread array of epochs, so that nothing is cleared between queries.

use rayon::prelude::*;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::elem::Elem;
use super::ivf::split_pool;
use super::metric::{Kind, Metric, with_metric};
use super::{Result, ops};

/// Lanes of running distances over a row: independent sums the compiler maps onto vector instructions.
const LANES: usize = 16;
/// Batches below this many queries run on a pool of their own, a thread per query up to the cores.
const SMALL_BATCH: usize = 64;
/// Entry vectors a search starts from by default: the one nearest the mean, and the rest spread evenly through
/// the rows. Fewer ([`FEW_ENTRIES`]) save their distances on every query where the graph lets every search reach its
/// neighbors from them; the Python package's calibration chooses, per graph.
pub const ENTRIES: usize = 256;
/// The fewer entry vectors calibration tries: on a graph that is one connected mass, as many as needed.
pub const FEW_ENTRIES: usize = 16;
/// Rows a node's neighbors span, at most, for the search to touch every cache line of each before computing
/// distances: within a first-level data cache (32-128 KB on current processors). Above it (1,536-dimension
/// float32 rows at 32 links), touching only each row's first line is 1.45 times faster.
const TOUCH_ALL_BYTES: usize = 32 * 1024;
/// The most links per vector a graph may have (CAGRA's are 32 or 64).
pub const MAX_DEGREE: usize = 128;

/// One query's work in a graph search ([`Graph::search_stats`]): the vectors it expanded, the distances it
/// computed, each vector that entered its best `ef` with the hop at which it did, and where `record`, the vectors
/// it expanded in the order it did.
#[derive(Clone, Default)]
pub struct Counts {
    pub hops: u32,
    pub distances: u32,
    pub reached: Vec<(u32, u32)>,
    pub record: bool,
    pub expanded: Vec<u32>,
}

/// The graph's search with its work counted ([`Graph::search_stats`]): each query's k nearest (flattened, as
/// [`Graph::search`] returns them), the vectors it expanded, the distances it computed, and the hop at which each
/// of its nearest was first reached (flattened as `nearest`); where asked for, the vectors each query expanded, in
/// the order it did, one query's after another's (query i's `hops[i]` of them), else empty.
pub struct Stats {
    pub nearest: Vec<u32>,
    pub hops: Vec<u32>,
    pub distances: Vec<u32>,
    pub found_at: Vec<u32>,
    pub expanded: Vec<u32>,
}

/// The vectors as the graph's search reads them: rows of f32 (shared, as the serving index's own copy is), of
/// float16 bits (half the memory a search reads; `elem::narrow_half`), or of bytes (SIFT's integer coordinates).
pub enum Rows {
    F32(crate::vectors::Shared),
    F16(Vec<u16>),
    U8(Vec<u8>),
}

impl Rows {
    /// x's rows as float16, or None where a coordinate is past float16's range (its largest finite value is
    /// 65,504), which the search could not widen back.
    pub fn half(x: &[f32]) -> Option<Rows> {
        let h: Vec<u16> = x.iter().map(|&v| super::elem::narrow_half(v)).collect();
        h.iter()
            .all(|&b| b & 0x7c00 != 0x7c00)
            .then_some(Rows::F16(h))
    }
}

/// A distance and a vector, ordered by distance then id (so that ties do not depend on the search's order).
#[derive(Clone, Copy, PartialEq)]
struct Near(f32, u32);

impl Eq for Near {}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Near {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

/// One row's distance to the query, in `LANES` running sums joined at the end.
#[inline]
fn row_dist<M: Metric, T: Elem>(q: &[f32], x: &[T]) -> f32 {
    let mut acc = [0.0f32; LANES];
    let (q16, q_rest) = q.as_chunks::<LANES>();
    let (x16, x_rest) = x.as_chunks::<LANES>();
    for (qs, xs) in q16.iter().zip(x16) {
        for l in 0..LANES {
            acc[l] = M::combine(acc[l], qs[l], T::lane(xs[l]));
        }
    }
    for (l, (&a, &b)) in q_rest.iter().zip(x_rest).enumerate() {
        acc[l] = M::combine(acc[l], a, T::lane(b));
    }
    let mut out = acc[0];
    for &v in &acc[1..] {
        out = M::join(out, v);
    }
    out
}

/// Rows read at once by `rows_dist`: their memory loads in flight together.
const GROUP: usize = 4;
/// Lanes per row in `rows_dist`: GROUP x GROUP_LANES running sums fit in the vector registers.
const GROUP_LANES: usize = 8;

/// Distances from the query to `GROUP` rows, computed in one interleaved pass, so that the rows' loads from
/// memory overlap (a search reads rows scattered through memory, and is limited by fetching them).
#[inline]
fn rows_dist<M: Metric, T: Elem>(q: &[f32], xs: [&[T]; GROUP]) -> [f32; GROUP] {
    // each row's sums a local array of their own, which the compiler keeps in vector registers (sums indexed in
    // one shared array stayed in memory, a lane at a time: 1.75 times slower at 1,536 dimensions)
    #[inline(always)]
    fn step<M: Metric, T: Elem>(
        acc: &mut [f32; GROUP_LANES],
        qs: &[f32; GROUP_LANES],
        xs: &[T; GROUP_LANES],
    ) {
        for l in 0..GROUP_LANES {
            acc[l] = M::combine(acc[l], qs[l], T::lane(xs[l]));
        }
    }
    let (q8, q_rest) = q.as_chunks::<GROUP_LANES>();
    let rows = xs.map(|x| x.as_chunks::<GROUP_LANES>());
    let (mut a0, mut a1, mut a2, mut a3) = (
        [0.0f32; GROUP_LANES],
        [0.0f32; GROUP_LANES],
        [0.0f32; GROUP_LANES],
        [0.0f32; GROUP_LANES],
    );
    for ((((qs, x0), x1), x2), x3) in q8
        .iter()
        .zip(rows[0].0)
        .zip(rows[1].0)
        .zip(rows[2].0)
        .zip(rows[3].0)
    {
        step::<M, T>(&mut a0, qs, x0);
        step::<M, T>(&mut a1, qs, x1);
        step::<M, T>(&mut a2, qs, x2);
        step::<M, T>(&mut a3, qs, x3);
    }
    let mut acc = [a0, a1, a2, a3];
    let mut out = [0.0f32; GROUP];
    for (g, (_, rest)) in rows.iter().enumerate() {
        for (l, (&a, &b)) in q_rest.iter().zip(rest.iter()).enumerate() {
            acc[g][l] = M::combine(acc[g][l], a, T::lane(b));
        }
        let mut v = acc[g][0];
        for &a in &acc[g][1..] {
            v = M::join(v, a);
        }
        out[g] = v;
    }
    out
}

thread_local! {
    /// Per thread: `GROUP` rows widened to f32, for storages the distance loop cannot widen in registers.
    static WIDE: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// `rows_dist` for any storage: rows that widen in registers (f32, bytes) directly; float16 rows converted and
/// summed in one pass by the processor's conversion instruction (`half::rows_dist`), or, without one, widened to
/// f32 first, a row at a time (inside the distance loop the compiler loaded the halves one at a time: single
/// queries over float16 rows at 0.38 times float32's speed on DBpedia; widened first, 0.59 times). Every way sums
/// in the same order, so the distances are the same.
#[inline]
fn group_dist<M: Metric, T: Elem>(q: &[f32], xs: [&[T]; GROUP]) -> [f32; GROUP] {
    if T::DIRECT {
        return rows_dist::<M, T>(q, xs);
    }
    if let Some(d) = T::fused_rows_dist::<M>(q, xs) {
        return d;
    }
    WIDE.with(|w| {
        let mut w = w.borrow_mut();
        let d = q.len();
        w.resize(GROUP * d, 0.0);
        for (out, x) in w.chunks_exact_mut(d.max(1)).zip(xs) {
            T::widen_into(x, out);
        }
        let r = |g: usize| &w[g * d..(g + 1) * d];
        rows_dist::<M, f32>(q, [r(0), r(1), r(2), r(3)])
    })
}

thread_local! {
    /// Per thread: the epoch of the current query, and each vector's epoch when last visited, a byte (a quarter
    /// of the memory a search writes into at scattered places), cleared every 255 queries.
    static VISITED: RefCell<(u8, Vec<u8>)> = const { RefCell::new((0, Vec::new())) };
}

/// A stopping rule for the graph search beside its width (Adaptive Beam Search, Al-Jazzazi et al.): stop before expanding a
/// candidate whose score is more than `factor` times the [`STOP_K`]-th nearest found so far's (the k-th where a
/// search asks for more). A rule on distances, stop
/// beyond (1 + gamma) times the k-th's distance, is factor (1 + gamma)^2 on squared L2 (and so on cosine, searched
/// as L2 over unit vectors) and 1 + gamma on L1 and L-infinity; the inner product's scores are not distances, and
/// it has no such rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    pub factor: f32,
}

/// The nearest found that the stopping rule measures against, at least (the k calibration tunes it at): measured
/// against the first found, a search for one neighbor stopped almost at once (recall@1 0.76 against the width's
/// 0.97 on GloVe-100, the rule tuned at 10).
pub const STOP_K: usize = 10;

/// A graph over n vectors of d dimensions: `links` holds each vector's `degree` neighbors in turn.
pub struct Graph {
    pub d: usize,
    n: usize,
    degree: usize,
    metric: Kind,
    rows: Rows,
    links: Vec<u32>,
    /// Where every search starts: the vector nearest the mean, and others spread evenly through the rows.
    entries: Vec<u32>,
    /// The stopping rule every search applies beside its width, if any.
    stop: Option<Stop>,
    /// Patience in Proximity beside the width, if any: stop after this many expansions in a row that left the
    /// [`STOP_K`] nearest found (the k-th where a search asks for more) unchanged.
    patience: Option<u32>,
    /// Whether a found candidate already beyond the stopping rule's bound is left out of the queue of candidates to
    /// expand (it would stop the search when reached, so leaving it out changes nothing but the queue's size; off
    /// only in a test that checks exactly that).
    prune: bool,
}

impl Graph {
    /// From the vectors `x` (n rows of `d`, used to find the entries: the vector nearest their mean and every
    /// ceil(n / (`entries` - 1))-th row, about `entries` in all), the rows the search reads (`rows`: x itself,
    /// or the same as bytes), and the links (n x `degree`, each below n, or -1 for none).
    pub fn new(
        x: &[f32],
        d: usize,
        metric: Kind,
        rows: Rows,
        links: &[i64],
        degree: usize,
        entries: usize,
    ) -> Result<Self> {
        let n = x.len() / d;
        if n == 0 || degree == 0 || degree > MAX_DEGREE || links.len() != n * degree {
            return Err(format!(
                "links must be (n, degree), n > 0, degree at most {MAX_DEGREE}"
            ));
        }
        if entries == 0 {
            return Err("a graph search needs at least one entry vector".into());
        }
        if links.iter().any(|&l| l < -1 || l >= n as i64) {
            return Err("each link must be -1 or a row of x".into());
        }
        match &rows {
            Rows::F32(v) if v.len() != x.len() => {
                return Err("rows must have the shape of x".into());
            }
            Rows::U8(v) if v.len() != x.len() => return Err("rows must have the shape of x".into()),
            Rows::F16(v) if v.len() != x.len() => {
                return Err("rows must have the shape of x".into());
            }
            Rows::F16(v) if v.iter().any(|&b| b & 0x7c00 == 0x7c00) => {
                return Err("float16 rows must be finite".into());
            }
            Rows::U8(v) if v.iter().zip(x).any(|(&b, &f)| f32::from(b) != f) => {
                return Err("byte rows need x's coordinates to be integers from 0 to 255".into());
            }
            _ => {}
        }
        let mut mean = vec![0.0f64; d];
        for row in x.chunks_exact(d) {
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += f64::from(v);
            }
        }
        let mean: Vec<f32> = mean.iter().map(|&m| (m / n as f64) as f32).collect();
        let entry = x
            .par_chunks(d)
            .enumerate()
            .map(|(i, row)| Near(row_dist::<super::metric::L2, f32>(&mean, row), i as u32))
            .min()
            .map_or(0, |b| b.1);
        let spread: Vec<u32> = if entries > 1 {
            let step = n.div_ceil(entries - 1).max(1);
            (0..n).step_by(step).map(|i| i as u32).collect()
        } else {
            Vec::new()
        };
        let mut entries: Vec<u32> = std::iter::once(entry).chain(spread).collect();
        entries.sort_unstable();
        entries.dedup();
        Ok(Graph {
            d,
            n,
            degree,
            metric,
            rows,
            links: links
                .iter()
                .map(|&l| if l < 0 { u32::MAX } else { l as u32 })
                .collect(),
            entries,
            stop: None,
            patience: None,
            prune: true,
        })
    }

    /// Sets the stopping rule every search applies beside its width (None: the width alone).
    pub fn set_stop(&mut self, stop: Option<Stop>) -> Result<()> {
        if let Some(s) = stop
            && !(s.factor.is_finite() && s.factor >= 1.0)
        {
            return Err("a stopping rule needs a finite factor of at least 1".into());
        }
        if stop.is_some() && matches!(self.metric, Kind::Ip) {
            return Err(
                "the inner product's scores are not distances: it has no stopping rule".into(),
            );
        }
        self.stop = stop;
        Ok(())
    }

    /// The stopping rule every search applies beside its width, if any.
    pub fn stop(&self) -> Option<Stop> {
        self.stop
    }

    /// Sets Patience in Proximity beside the width (Teofili and Lin; counted in expansions): stop after `p`
    /// expansions in a row that left the [`STOP_K`] nearest found unchanged (None: off). Any score, the inner
    /// product's included.
    pub fn set_patience(&mut self, patience: Option<u32>) -> Result<()> {
        if patience == Some(0) {
            return Err("patience must be at least 1 expansion".into());
        }
        self.patience = patience;
        Ok(())
    }

    /// Patience in Proximity beside the width, if any (expansions).
    pub fn patience(&self) -> Option<u32> {
        self.patience
    }

    #[cfg(test)]
    pub(crate) fn set_prune(&mut self, prune: bool) {
        self.prune = prune;
    }

    /// The indices of each query's k nearest found, flattened, nearest first (u32::MAX where fewer were found),
    /// searching with `ef` candidates (at least k): one thread per query.
    pub fn search(&self, xq: &[f32], k: usize, ef: usize) -> Result<Vec<u32>> {
        let nq = xq.len() / self.d;
        let mut out = vec![u32::MAX; nq * k];
        let mut none = vec![Counts::default(); nq];
        self.run::<false>(xq, k, ef, &mut out, &mut none, None)?;
        Ok(out)
    }

    /// As [`Graph::search`], each query's k nearest then ranked by their exact scores against `exact` (the index's
    /// float32 vectors, which the graph's rows may round) by `kind`, as `ops::rank` ranks them, on the thread that
    /// searched it: (rows, -1 for none; scores). Ranking afterwards, on one thread or many, reads rows that are in
    /// other cores' caches, or wakes a pool whose threads have gone to sleep.
    pub fn search_ranked(
        &self,
        xq: &[f32],
        k: usize,
        ef: usize,
        exact: &[f32],
        kind: Kind,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        if exact.len() != self.n * self.d {
            return Err("the exact vectors must be the graph's, (n, d)".into());
        }
        let nq = xq.len() / self.d;
        let mut out = vec![u32::MAX; nq * k];
        let mut none = vec![Counts::default(); nq];
        let mut ids = vec![-1i64; nq * k];
        let mut scores = vec![0.0f32; nq * k];
        self.run::<false>(
            xq,
            k,
            ef,
            &mut out,
            &mut none,
            Some((exact, kind, &mut ids, &mut scores)),
        )?;
        Ok((ids, scores))
    }

    /// As [`Graph::search`], counting each query's work: the vectors it expanded (hops), the distances it
    /// computed (its entry vectors' included), and for each of its k nearest the hop at which it was first
    /// reached (0 for an entry vector; u32::MAX where fewer were found); where `expanded`, also the vectors each
    /// query expanded ([`Stats`]).
    pub fn search_stats(&self, xq: &[f32], k: usize, ef: usize, expanded: bool) -> Result<Stats> {
        let nq = xq.len() / self.d;
        let mut out = vec![u32::MAX; nq * k];
        let start = Counts {
            record: expanded,
            ..Counts::default()
        };
        let mut counts = vec![start; nq];
        self.run::<true>(xq, k, ef, &mut out, &mut counts, None)?;
        let hops = counts.iter().map(|c| c.hops).collect();
        let distances = counts.iter().map(|c| c.distances).collect();
        let mut found_at = vec![u32::MAX; nq * k];
        for (i, c) in counts.iter().enumerate() {
            for j in 0..k {
                let v = out[i * k + j];
                if v != u32::MAX {
                    found_at[i * k + j] = c
                        .reached
                        .iter()
                        .find(|&&(id, _)| id == v)
                        .map_or(u32::MAX, |&(_, hop)| hop);
                }
            }
        }
        let expanded = counts
            .iter()
            .flat_map(|c| c.expanded.iter().copied())
            .collect();
        Ok(Stats {
            nearest: out,
            hops,
            distances,
            found_at,
            expanded,
        })
    }

    /// Searches every query of `xq` into `out` (k each), counting each one's work into `counts` where STATS, and
    /// where `ranked` is given, ranking each query's results into its ids and scores (`ops::rank_one`) by the exact
    /// vectors and kind it names, on the same thread.
    #[allow(clippy::type_complexity)] // the optional ranking's inputs and outputs, together
    fn run<const STATS: bool>(
        &self,
        xq: &[f32],
        k: usize,
        ef: usize,
        out: &mut [u32],
        counts: &mut [Counts],
        ranked: Option<(&[f32], Kind, &mut [i64], &mut [f32])>,
    ) -> Result<()> {
        if k == 0 || ef < k {
            return Err("need k > 0 and ef >= k".into());
        }
        let nq = xq.len() / self.d;
        let one = |o: &mut [u32], q: &[f32], c: &mut Counts| {
            with_metric!(self.metric, M => match &self.rows {
                Rows::F32(r) => self.one::<M, f32, STATS>(r, q, k, ef, o, c),
                Rows::U8(r) => self.one::<M, u8, STATS>(r, q, k, ef, o, c),
                Rows::F16(r) => self.one::<M, u16, STATS>(r, q, k, ef, o, c),
            })
        };
        let d = self.d;
        let batch = |out: &mut [u32],
                     counts: &mut [Counts],
                     ranked: Option<(&[f32], Kind, &mut [i64], &mut [f32])>| {
            match ranked {
                None => out
                    .par_chunks_mut(k)
                    .zip(xq.par_chunks(d))
                    .zip(counts.par_iter_mut())
                    .for_each(|((o, q), c)| one(o, q, c)),
                Some((x, kind, ids, scores)) => out
                    .par_chunks_mut(k)
                    .zip(xq.par_chunks(d))
                    .zip(counts.par_iter_mut())
                    .zip(ids.par_chunks_mut(k).zip(scores.par_chunks_mut(k)))
                    .for_each(|(((o, q), c), (i, s))| {
                        one(o, q, c);
                        ops::rank_one(x, d, kind, q, o, i, s);
                    }),
            }
        };
        if nq == 1 {
            // on this thread: handing one query to a pool costs a thread's wake-up
            one(out, xq, &mut counts[0]);
            if let Some((x, kind, ids, scores)) = ranked {
                ops::rank_one(x, d, kind, xq, out, ids, scores);
            }
        } else if nq < SMALL_BATCH {
            // a pool of its own, as many threads as queries up to the cores: waking rayon's global pool costs
            // more than a small batch
            split_pool(nq.min(rayon::current_num_threads()))?
                .install(|| batch(out, counts, ranked));
        } else {
            batch(out, counts, ranked);
        }
        Ok(())
    }

    fn one<M: Metric, T: Elem, const STATS: bool>(
        &self,
        rows: &[T],
        q: &[f32],
        k: usize,
        ef: usize,
        out: &mut [u32],
        counts: &mut Counts,
    ) {
        let d = self.d;
        let q8 = if M::INTEGER {
            T::integer_query(q)
        } else {
            None
        };
        let dist = |i: u32| -> f32 {
            let x = &rows[i as usize * d..(i as usize + 1) * d];
            match &q8 {
                Some(q8) => T::int_dist::<M>(q8, x) as f32,
                None => group_dist::<M, T>(q, [x; GROUP])[0], // summed as the grouped rows are
            }
        };
        VISITED.with(|v| {
            let (epoch, seen) = &mut *v.borrow_mut();
            if seen.len() < self.n {
                seen.resize(self.n, 0);
            }
            *epoch = epoch.wrapping_add(1);
            if *epoch == 0 {
                seen.fill(0);
                *epoch = 1;
            }
            let epoch = *epoch;
            // candidates to expand, nearest first; the ef nearest found, farthest on top
            let mut todo: BinaryHeap<std::cmp::Reverse<Near>> = BinaryHeap::new();
            let (mut ids, mut dists) = ([0u32; MAX_DEGREE], [0.0f32; MAX_DEGREE]);
            let mut best: BinaryHeap<Near> = BinaryHeap::with_capacity(ef + 1);
            // the max(k, STOP_K) nearest found, farthest on top: kept only for the stopping rules
            let stop = self.stop;
            let patience = self.patience;
            let rules = stop.is_some() || patience.is_some();
            let kr = k.max(STOP_K);
            let mut topk: BinaryHeap<Near> =
                BinaryHeap::with_capacity(if rules { kr + 1 } else { 0 });
            // true if c entered the kr nearest found
            let keep = |topk: &mut BinaryHeap<Near>, c: Near| -> bool {
                if rules && (topk.len() < kr || c < *topk.peek().unwrap()) {
                    topk.push(c);
                    if topk.len() > kr {
                        topk.pop();
                    }
                    return true;
                }
                false
            };
            // Patience in Proximity: expansions in a row that left the kr nearest found unchanged
            let mut unchanged: u32 = 0;
            let entry_dists: Vec<f32> = if q8.is_none() {
                let row = |i: u32| &rows[i as usize * d..(i as usize + 1) * d];
                self.entries
                    .chunks(GROUP)
                    .flat_map(|g| {
                        let pick = |j: usize| row(g[j.min(g.len() - 1)]);
                        group_dist::<M, T>(q, [pick(0), pick(1), pick(2), pick(3)])
                            .into_iter()
                            .take(g.len())
                    })
                    .collect()
            } else {
                self.entries.iter().map(|&e| dist(e)).collect()
            };
            if STATS {
                counts.distances += self.entries.len() as u32;
            }
            for (&e, &de) in self.entries.iter().zip(&entry_dists) {
                let start = Near(de, e);
                seen[e as usize] = epoch;
                if best.len() < ef || start < *best.peek().unwrap() {
                    todo.push(std::cmp::Reverse(start));
                    if STATS {
                        counts.reached.push((e, 0));
                    }
                    best.push(start);
                    keep(&mut topk, start);
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
            while let Some(std::cmp::Reverse(c)) = todo.pop() {
                if best.len() >= ef && c > *best.peek().unwrap() {
                    break;
                }
                if let Some(p) = patience
                    && unchanged >= p
                {
                    break;
                }
                if let (Some(s), Some(kth)) = (stop, topk.peek().filter(|_| topk.len() >= kr))
                    && kth.0 > 0.0
                    && c.0 > s.factor * kth.0
                {
                    break;
                }
                if STATS {
                    counts.hops += 1;
                    if counts.record {
                        counts.expanded.push(c.1);
                    }
                }
                // the unvisited neighbors, then their distances, GROUP rows at a time
                let mut m = 0;
                for &nb in &self.links[c.1 as usize * self.degree..(c.1 as usize + 1) * self.degree]
                {
                    if nb != u32::MAX && seen[nb as usize] != epoch {
                        seen[nb as usize] = epoch;
                        ids[m] = nb;
                        m += 1;
                    }
                }
                // Touch each neighbor's row before computing any distance: ordinary loads, so that the rows'
                // fetches from memory all start now and overlap (a safe stand-in for a prefetch instruction).
                // Where a node's neighbors fit in the first-level cache, every cache line of each row; where
                // they do not, the touched lines would be evicted before they are used, so only each row's
                // first line, the processor's own prefetcher streaming the rest.
                let line = (64 / std::mem::size_of::<T>()).max(1);
                let step = if self.degree * d * std::mem::size_of::<T>() <= TOUCH_ALL_BYTES {
                    line
                } else {
                    d.max(1)
                };
                let mut touched = 0.0f32;
                for &nb in &ids[..m] {
                    let row = &rows[nb as usize * d..(nb as usize + 1) * d];
                    for v in row.iter().step_by(step) {
                        touched += T::lane(*v);
                    }
                }
                std::hint::black_box(touched);
                let mut j = 0;
                if q8.is_none() {
                    let row = |i: u32| &rows[i as usize * d..(i as usize + 1) * d];
                    while j + GROUP <= m {
                        let g = group_dist::<M, T>(
                            q,
                            [
                                row(ids[j]),
                                row(ids[j + 1]),
                                row(ids[j + 2]),
                                row(ids[j + 3]),
                            ],
                        );
                        dists[j..j + GROUP].copy_from_slice(&g);
                        j += GROUP;
                    }
                }
                for k in j..m {
                    dists[k] = dist(ids[k]);
                }
                if STATS {
                    counts.distances += m as u32;
                }
                let mut moved = false;
                for (&nb, &dv) in ids[..m].iter().zip(&dists[..m]) {
                    let cand = Near(dv, nb);
                    if best.len() < ef || cand < *best.peek().unwrap() {
                        // a candidate beyond the stopping rule's bound would stop the search when reached
                        // (the bound only falls), so it need not wait in the queue (Al-Jazzazi et al.)
                        let beyond = self.prune
                            && matches!((stop, topk.peek().filter(|_| topk.len() >= kr)),
                                (Some(s), Some(kth)) if kth.0 > 0.0 && cand.0 > s.factor * kth.0);
                        if !beyond {
                            todo.push(std::cmp::Reverse(cand));
                        }
                        if STATS {
                            counts.reached.push((nb, counts.hops));
                        }
                        best.push(cand);
                        moved |= keep(&mut topk, cand);
                        if best.len() > ef {
                            best.pop();
                        }
                    }
                }
                unchanged = if moved { 0 } else { unchanged + 1 };
            }
            let found = best.into_sorted_vec();
            for (o, c) in out.iter_mut().zip(found.iter().take(k)) {
                *o = c.1;
            }
        });
    }
}

/// The entry vectors of a GPU graph search (siann's Metal and Triton searches): `width` vectors spread evenly
/// through the n rows (fewer, each once, where n is smaller), sorted, then -1 to `room` slots. The rows are NumPy's
/// `np.unique(np.linspace(0, n - 1, min(width, n)).astype(np.int32))`, computed as NumPy computes them (float64
/// steps, the last row exactly n - 1), so that the searches start where they always have.
pub fn spread_entries(n: usize, width: usize, room: usize) -> Result<Vec<i32>> {
    let num = width.min(n);
    if num > room {
        return Err(format!("room for {room} entries, but {num} are spread"));
    }
    let mut out = vec![-1i32; room];
    if num == 0 {
        return Ok(out);
    }
    let delta = (n - 1) as f64;
    let mut rows: Vec<i32> = (0..num)
        .map(|i| {
            let y = if num > 1 {
                let div = (num - 1) as f64;
                let step = delta / div;
                if step == 0.0 {
                    (i as f64 / div) * delta
                } else {
                    i as f64 * step
                }
            } else {
                i as f64 * delta
            };
            y as i32
        })
        .collect();
    if num > 1 {
        rows[num - 1] = (n - 1) as i32;
    }
    rows.sort_unstable();
    rows.dedup();
    out[..rows.len()].copy_from_slice(&rows);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{GROUP, rows_dist};
    use crate::elem::widen_half;
    use crate::metric::{Ip, L1, L2, Linf, Metric};

    /// Random finite float16 values (bits), from `seed`.
    fn halves(n: usize, seed: u64) -> Vec<u16> {
        let mut state = seed;
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let h = (state >> 48) as u16;
            if h & 0x7c00 != 0x7c00 {
                out.push(h);
            }
        }
        out
    }

    fn check<M: Metric>() {
        for d in [1, 5, 8, 13, 64, 100, 128, 1536] {
            let q: Vec<f32> = halves(d, 7).into_iter().map(widen_half).collect();
            let rows: Vec<Vec<u16>> = (0..GROUP as u64).map(|g| halves(d, 11 + g)).collect();
            let wide: Vec<Vec<f32>> = rows
                .iter()
                .map(|r| r.iter().map(|&h| widen_half(h)).collect())
                .collect();
            let want = rows_dist::<M, f32>(&q, [&wide[0], &wide[1], &wide[2], &wide[3]]);
            if let Some(got) =
                crate::half::rows_dist::<M>(&q, [&rows[0], &rows[1], &rows[2], &rows[3]])
            {
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g.to_bits(), w.to_bits(), "d {d}: {g} against {w}");
                }
            }
        }
    }

    #[test]
    fn fused_float16_distances_are_the_f32_distances_over_the_rows_widened() {
        check::<L2>();
        check::<Ip>();
        check::<L1>();
        check::<Linf>();
    }
}
