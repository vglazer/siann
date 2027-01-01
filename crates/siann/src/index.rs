//! Serving an index that the siann Python package built and saved: [`Index::load`] reads the file
//! `index.save(path)` wrote, and [`Index::search`] returns the same neighbors, in the same order, as the Python
//! package's search on the CPU (`index.search(xq, k, device="cpu")`): the same path for each batch size (the
//! routes measured when the index was built), the same calibrated widths (nprobe, the graph's ef), the same
//! ranking by exact score, ties by row, and the index's own ids. It is also the Python package's CPU core: the
//! package builds one from its parts ([`Index::new`], [`Index::set_ivf`], [`Index::set_graph`]), searches the CPU's
//! paths through [`Index::rows`] and finishes every search, the GPU's included, through [`Index::finish`].

use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use serde_json::Value;

use super::blas;
use super::flat::Flat;
use super::graph::{ENTRIES, Graph, Rows};
use super::ivf::{Ivf, Stored};
use super::metric::Kind;
use super::npz::Npz;
use super::products::{BLAS_FROM, exact_blas};
use super::routes::{Can, Routes};
use super::vectors::{Shared, Vectors};
use super::{Mat, ops};

/// An error loading or searching an index.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Error(String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Error(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Error(s.to_string())
    }
}

/// The index file's format, as `siann.Index.save` writes it.
pub const FORMAT: &str = "siann-index";
/// Queries per coarse-step multiply through the BLAS: products of at most 2,048 x nlist floats.
const COARSE_CHUNK: usize = 2048;
/// Ranked rows and their scores, (nq x k) each.
type Ranked = (Vec<i64>, Vec<f32>);
/// The latest format version this crate reads.
pub const FORMAT_VERSION: u64 = 3;

/// Each query's k nearest: `ids` and `scores`, row-major (`queries * k`), best first; -1 and the metric's
/// worst score (infinity for a distance, minus infinity for a similarity) where fewer than k were found.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Neighbors {
    /// The neighbors' row ids, `k` per query, best first; -1 where fewer than `k` were found.
    pub ids: Vec<i64>,
    /// Their scores, aligned with `ids`: a distance (smaller is nearer) or a similarity (larger is nearer).
    pub scores: Vec<f32>,
    /// Neighbors per query: the row length of `ids` and `scores`.
    pub k: usize,
}

/// How a search runs: as the index routes its batch size on the CPU (`Auto`), or by one method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Method {
    /// The path the index measured fastest on the CPU for the batch's size, as the Python package takes it.
    Auto,
    /// Exact search.
    Exact,
    /// The IVF, probing `nprobe` lists (the calibrated number where None), by the scan the index routes the
    /// batch's size to.
    Ivf {
        /// Lists to probe; None for the calibrated number.
        nprobe: Option<usize>,
    },
    /// The graph, `ef` candidates wide (the calibrated width where None).
    Graph {
        /// The search's width; None for the calibrated width. The early-termination rules the index keeps
        /// ([`Index::graph_rules`]) apply at any width, which they then cap.
        ef: Option<usize>,
    },
    /// One path, whatever the batch's size: `width` the IVF's nprobe or the graph's ef (the calibrated one
    /// where None; exact search takes none). `Index::paths` lists an index's paths.
    Path {
        /// The path, whatever the batch's size.
        path: SearchPath,
        /// The IVF's nprobe or the graph's ef; None for the calibrated one (exact search takes none).
        width: Option<usize>,
    },
}

/// A search path on the CPU, as the Python package names them in `index.paths` and takes them in
/// `search(path=...)`: exact search ("cpu-exact"), the graph ("cpu-graph"), and the IVF's scans, which find the
/// same neighbors by different loops: query-major ("cpu-query"), query-major with each query's lists found
/// through BLAS ("cpu-query-blas"), a single query split over 4 threads ("cpu-split"), list-major ("cpu-list").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SearchPath {
    /// Exact search ("cpu-exact").
    Exact,
    /// The graph ("cpu-graph").
    Graph,
    /// The IVF, query-major ("cpu-query").
    Query,
    /// The IVF, query-major, each query's lists found through BLAS ("cpu-query-blas").
    QueryBlas,
    /// The IVF, a single query split over 4 threads ("cpu-split").
    Split,
    /// The IVF, list-major ("cpu-list").
    List,
}

impl SearchPath {
    /// The path's name, as the Python package gives it ("cpu-list" and so on).
    pub fn name(self) -> &'static str {
        match self {
            SearchPath::Exact => "cpu-exact",
            SearchPath::Graph => "cpu-graph",
            SearchPath::Query => "cpu-query",
            SearchPath::QueryBlas => "cpu-query-blas",
            SearchPath::Split => "cpu-split",
            SearchPath::List => "cpu-list",
        }
    }

    /// The path a name names ("cpu-exact", "cpu-graph", "cpu-query", "cpu-query-blas", "cpu-split", "cpu-list").
    pub fn parse(path: &str) -> Result<SearchPath, Error> {
        Ok(match path {
            "cpu-exact" => SearchPath::Exact,
            "cpu-graph" => SearchPath::Graph,
            "cpu-query" => SearchPath::Query,
            "cpu-query-blas" => SearchPath::QueryBlas,
            "cpu-split" => SearchPath::Split,
            "cpu-list" => SearchPath::List,
            other => return Err(Error(format!("{other} is not a CPU path"))),
        })
    }
}

/// The IVF and its graph, where the index has them.
struct Approx {
    ivf: Ivf,
    centroids: Vec<f32>,
    metric: Kind,
    bytes: bool,
    nprobe: usize,
    graph: Option<(Graph, usize)>,
    routes: Routes,
}

/// A graph search with its work counted ([`Index::graph_stats`]): the neighbors, and for each query the vectors the
/// search expanded (hops), the distances it computed (its entry vectors' included), and for each neighbor the hop at
/// which the search first reached it (0 for an entry vector, -1 where padded), flattened as the neighbors are;
/// where asked for, the vectors each query expanded, by id, in the order it did, one query's after another's
/// (query i's `hops[i]` of them), else empty.
#[doc(hidden)]
pub struct GraphStats {
    pub neighbors: Neighbors,
    pub hops: Vec<u32>,
    pub distances: Vec<u32>,
    pub found_at: Vec<i64>,
    pub expanded: Vec<i64>,
    /// Where traced: every vector each query computed the distance of, in order, one query's after another's
    /// (`seen_count[i]` for query i): its id, its distance (the search's score), the hop it was seen during and the
    /// id of the vector whose expansion reached it (-1 for a starting vector), and whether it entered the best `ef`
    /// when seen (`seen_kept`). Empty where not traced.
    pub seen: Vec<i64>,
    pub seen_distance: Vec<f32>,
    pub seen_at: Vec<u32>,
    pub parent: Vec<i64>,
    pub seen_kept: Vec<bool>,
    pub seen_count: Vec<u32>,
}

/// An index searched on the CPU: loaded from a file the siann Python package saved, or built from its parts.
pub struct Index {
    x: Shared,
    n: usize,
    d: usize,
    metric: String,
    kernel: Kind,
    ids: Option<Vec<i64>>,
    flat: OnceLock<Flat>,
    norms: OnceLock<Vec<f32>>,
    approx: Option<Approx>,
    recall: Option<f64>,
    /// The batch size exact search goes through the BLAS from: [`BLAS_FROM`] unless set.
    blas_from: usize,
}

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value, Error> {
    v.get(key)
        .ok_or_else(|| Error(format!("the index file's metadata has no {key}")))
}

impl Index {
    /// An exact index over `x` (rows of `d`; normalized already for cosine), searched by `metric` ("l2", "l1",
    /// "linf", "cosine" or "ip"), its rows known by `ids` (one each; their row numbers where None).
    #[doc(hidden)] // the Python package's: it builds the index from its parts; not part of the crate's API
    pub fn new(x: Vec<f32>, d: usize, metric: &str, ids: Option<Vec<i64>>) -> Result<Index, Error> {
        Index::lent(Arc::new(x), d, metric, ids)
    }

    /// As [`Index::new`], over vectors the caller lends for as long as the index lives, rather than gives.
    #[doc(hidden)] // the Python package's: it lends the NumPy array it keeps; not part of the crate's API
    pub fn lent(
        x: Arc<dyn Vectors>,
        d: usize,
        metric: &str,
        ids: Option<Vec<i64>>,
    ) -> Result<Index, Error> {
        let x = Shared::new(x);
        if d == 0 || !x.len().is_multiple_of(d) {
            return Err("x must hold rows of d values".into());
        }
        let n = x.len() / d;
        if ids.as_ref().is_some_and(|i| i.len() != n) {
            return Err("ids must hold one id per row".into());
        }
        let kernel = Kind::parse(if metric == "cosine" { "ip" } else { metric })?;
        Ok(Index {
            x,
            n,
            d,
            metric: metric.to_string(),
            kernel,
            ids,
            flat: OnceLock::new(), // exact search's copy, made when a search first needs it
            norms: OnceLock::new(),
            approx: None,
            recall: None,
            blas_from: BLAS_FROM,
        })
    }

    /// Adds the IVF: its `centroids` (rows of d), each row's list (`assign`), searched by `ivf_metric` (cosine as
    /// "l2" on unit vectors), its lists stored as bytes where `bytes`; probing `nprobe` lists by default.
    #[doc(hidden)] // the Python package's: it builds the index from its parts; not part of the crate's API
    pub fn set_ivf(
        &mut self,
        centroids: &[f32],
        assign: &[i64],
        ivf_metric: &str,
        bytes: bool,
        nprobe: usize,
    ) -> Result<(), Error> {
        let metric = Kind::parse(ivf_metric)?;
        let stored = if bytes {
            Stored::U8(self.x.iter().map(|&v| v as u8).collect())
        } else {
            Stored::F32
        };
        let assign_metric = if matches!(metric, Kind::Ip) {
            Kind::L2
        } else {
            metric
        };
        let ivf = Ivf::new(
            self.x.to_vec(),
            centroids,
            self.d,
            metric,
            assign_metric,
            stored,
            Some(assign),
        )?;
        self.approx = Some(Approx {
            ivf,
            centroids: centroids.to_vec(),
            metric,
            bytes,
            nprobe,
            graph: None,
            routes: Routes::parse(&Value::Null),
        });
        Ok(())
    }

    /// Adds the graph to the IVF: `links` (n x `degree`, rows or -1), searched `ef` candidates wide by default
    /// from about `entries` entry vectors (`graph::CUVS_ENTRIES`: cuVS's starting nodes); its search reads float16 copies of the rows where `half` (bytes where
    /// the IVF stores bytes, else f32).
    #[doc(hidden)] // the Python package's: it builds the index from its parts; not part of the crate's API
    pub fn set_graph(
        &mut self,
        links: &[i64],
        degree: usize,
        ef: usize,
        half: bool,
        entries: usize,
    ) -> Result<(), Error> {
        let x = self.x.clone();
        let d = self.d;
        let a = self
            .approx
            .as_mut()
            .ok_or("a graph needs the IVF first (set_ivf)")?;
        let rows = if a.bytes {
            Rows::U8(x.iter().map(|&v| v as u8).collect())
        } else if half {
            Rows::half(&x).ok_or("float16 rows need every coordinate within float16's range")?
        } else {
            Rows::F32(x.clone())
        };
        a.graph = Some((
            Graph::new(&x, d, a.metric, rows, links, degree, entries)?,
            ef,
        ));
        Ok(())
    }

    /// Sets HNSW's upper layers above the graph (`siann::graph::Layers::new`'s arguments; `levels` empty: none):
    /// every search then starts where HNSW's greedy descent of them ends.
    #[doc(hidden)] // the Python package's: graphs imported from FAISS's HNSW
    pub fn set_graph_layers(
        &mut self,
        entry: usize,
        levels: &[u32],
        widths: &[usize],
        links: &[i64],
    ) -> Result<(), Error> {
        let n = self.n;
        let (g, _) = self
            .approx
            .as_mut()
            .and_then(|a| a.graph.as_mut())
            .ok_or("the index has no graph")?;
        let layers = if levels.is_empty() {
            None
        } else {
            Some(crate::graph::Layers::new(n, entry, levels, widths, links)?)
        };
        g.set_layers(layers)?;
        Ok(())
    }

    /// Sets the graph search's stopping rule beside its width (`siann::graph::DistanceRule`: its factor on scores; None:
    /// the width alone).
    #[doc(hidden)] // the Python package's: a prototype of distance-based termination, not part of the crate's API
    pub fn set_graph_distance_rule(&mut self, factor: Option<f32>) -> Result<(), Error> {
        let (g, _) = self
            .approx
            .as_mut()
            .and_then(|a| a.graph.as_mut())
            .ok_or("the index has no graph")?;
        g.set_distance_rule(factor.map(|factor| crate::graph::DistanceRule { factor }))?;
        Ok(())
    }

    /// Sets the graph search's rank-based termination beside its width (`siann::graph::Graph::set_rank_rule`; None: off).
    #[doc(hidden)] // the Python package's, as set_graph_stop
    pub fn set_graph_rank_rule(
        &mut self,
        rank_rule: Option<crate::graph::RankRule>,
    ) -> Result<(), Error> {
        let (g, _) = self
            .approx
            .as_mut()
            .and_then(|a| a.graph.as_mut())
            .ok_or("the index has no graph")?;
        g.set_rank_rule(rank_rule)?;
        Ok(())
    }

    /// The CPU's choices of how to search this index: the threads and pieces a split single query takes (`None`
    /// without an IVF), and the batch size exact search goes through the BLAS from.
    pub fn cpu_choices(&self) -> (Option<(usize, usize)>, usize) {
        (self.approx.as_ref().map(|a| a.ivf.split()), self.blas_from)
    }

    /// Sets them, in place of `ivf::SPLIT`, `ivf::SPLIT_TASKS` and `products::BLAS_FROM` (the Python package's
    /// `index.tune()`, which times them on this machine); `split` is ignored without an IVF.
    #[doc(hidden)]
    pub fn set_cpu_choices(&mut self, split: Option<(usize, usize)>, blas_from: Option<usize>) {
        if let (Some((threads, tasks)), Some(a)) = (split, self.approx.as_mut()) {
            a.ivf.set_split(threads, tasks);
        }
        if let Some(b) = blas_from {
            self.blas_from = b.max(1);
        }
    }

    /// Sets the routes (the JSON the index file keeps), for [`Index::search`]'s own choice of path.
    #[doc(hidden)] // the Python package's: it builds the index from its parts; not part of the crate's API
    pub fn set_routes(&mut self, routes: &Value) {
        if let Some(a) = self.approx.as_mut() {
            a.routes = Routes::parse(routes);
        }
    }

    /// Reads an index file that the siann Python package wrote (`index.save(path)`, format version 3 or
    /// earlier). Added vectors are merged and removed ones dropped when Python saves, so the file is searched
    /// as it is: its graph at the calibrated width, with the early-termination rules calibration kept, and an HNSW
    /// graph (imported from FAISS) with its upper layers, each search starting where their descent ends.
    pub fn load(path: impl AsRef<Path>) -> Result<Index, Error> {
        let mut z = Npz::open(path.as_ref())?;
        let meta: Value = serde_json::from_str(&z.array("meta")?.text("meta")?)
            .map_err(|e| Error(format!("the index file's metadata is not JSON: {e}")))?;
        if field(&meta, "format")?.as_str() != Some(FORMAT) {
            return Err("not a saved siann index".into());
        }
        let version = field(&meta, "format_version")?.as_u64().unwrap_or(0);
        if version > FORMAT_VERSION {
            return Err(Error(format!(
                "saved in format {version}; this crate reads format {FORMAT_VERSION} and earlier: upgrade it"
            )));
        }
        let x = z.array("x")?;
        let (n, d) = match x.shape[..] {
            [n, d] => (n, d),
            _ => return Err("x is not a matrix".into()),
        };
        let x = x.f32s("x")?;
        let metric = field(&meta, "metric")?
            .as_str()
            .ok_or("metric is not text")?
            .to_string();
        let ids = if z.has("ids") {
            Some(z.array("ids")?.i64s("ids")?)
        } else {
            None
        };
        let mut index = Index::new(x, d, &metric, ids)?;
        index.recall = meta.get("recall").and_then(Value::as_f64);
        if meta.get("kind").and_then(Value::as_str) == Some("ivf") && n > 0 {
            let ivf_metric = field(&meta, "ivf_metric")?
                .as_str()
                .ok_or("ivf_metric is not text")?;
            let bytes = meta.get("storage").and_then(Value::as_str) == Some("uint8");
            let centroids = z.array("centroids")?.f32s("centroids")?;
            let assign = z.array("assign")?.i64s("assign")?;
            let nprobe = field(&meta, "nprobe")?
                .as_u64()
                .ok_or("nprobe is not a number")? as usize;
            index.set_ivf(&centroids, &assign, ivf_metric, bytes, nprobe)?;
            if let (Some(g), true) = (meta.get("graph"), z.has("graph"))
                && !g.is_null()
            {
                let links = z.array("graph")?;
                let degree = *links.shape.get(1).ok_or("graph is not a matrix")?;
                let links = links.i64s("graph")?;
                let ef = g
                    .get("ef")
                    .and_then(Value::as_u64)
                    .ok_or("the graph has no calibrated ef")? as usize;
                let half = g.get("rows").and_then(Value::as_str) == Some("float16");
                // the entry vectors' number, or cuVS's starting nodes ("cuvs")
                let entries = match g.get("entries") {
                    Some(Value::String(s)) if s == "cuvs" => crate::graph::CUVS_ENTRIES,
                    Some(e) => e
                        .as_u64()
                        .ok_or("the graph's entries are a number or \"cuvs\"")?
                        as usize,
                    None => ENTRIES,
                };
                index.set_graph(&links, degree, ef, half, entries)?;
                // the search's early termination, as calibration kept it
                if let Some(f) = g.get("stop").and_then(Value::as_f64) {
                    index.set_graph_distance_rule(Some(f as f32))?;
                }
                // the rank-based rule's patience, depth and weights (a file from siann 3.3 records a patience alone:
                // depth 10)
                if let Some(p) = g.get("patience").and_then(Value::as_u64) {
                    let depth = g
                        .get("depth")
                        .and_then(Value::as_u64)
                        .map_or(crate::graph::RANK_DEPTH, |d| d as u32);
                    let decay = g.get("decay").filter(|w| !w.is_null()).map(|w| {
                        let num = |key: &str| {
                            w.get(key).and_then(Value::as_f64).unwrap_or(f64::NAN) as f32
                        };
                        crate::graph::RankWeights {
                            tau: num("tau"),
                            beta: num("beta"),
                            epsilon: num("epsilon"),
                        }
                    });
                    index.set_graph_rank_rule(Some(crate::graph::RankRule {
                        depth,
                        patience: p as u32,
                        decay,
                    }))?;
                }
                // HNSW's upper layers, for a graph imported from FAISS
                if let (Some(h), true) =
                    (g.get("hnsw").filter(|h| !h.is_null()), z.has("hnsw_levels"))
                {
                    let entry = h
                        .get("entry")
                        .and_then(Value::as_u64)
                        .ok_or("the HNSW layers have no entry")?
                        as usize;
                    let widths: Vec<usize> = h
                        .get("widths")
                        .and_then(Value::as_array)
                        .ok_or("the HNSW layers have no widths")?
                        .iter()
                        .map(|w| {
                            w.as_u64()
                                .map(|w| w as usize)
                                .ok_or("a width is not a number")
                        })
                        .collect::<Result<_, _>>()?;
                    let levels: Vec<u32> = z
                        .array("hnsw_levels")?
                        .i64s("hnsw_levels")?
                        .iter()
                        .map(|&l| l as u32)
                        .collect();
                    let links = z.array("hnsw_links")?.i64s("hnsw_links")?;
                    index.set_graph_layers(entry, &levels, &widths, &links)?;
                }
            }
            index.set_routes(meta.get("routes").unwrap_or(&Value::Null));
        }
        // the CPU's choices `index.tune()` measured, kept as the routes are
        if let Some(c) = meta.get("cpu_choices") {
            let split = c.get("split").and_then(Value::as_array).and_then(|v| {
                match (
                    v.first().and_then(Value::as_u64),
                    v.get(1).and_then(Value::as_u64),
                ) {
                    (Some(t), Some(p)) => Some((t as usize, p as usize)),
                    _ => None,
                }
            });
            let blas_from = c
                .get("blas_from")
                .and_then(Value::as_u64)
                .map(|b| b as usize);
            index.set_cpu_choices(split, blas_from);
        }
        Ok(index)
    }

    /// The number of vectors.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the index holds no vectors.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The vectors, rows of [`Index::dim`] values: the index's own, or those lent to it.
    #[doc(hidden)] // the Python package's tests: whether its NumPy array was lent rather than copied
    pub fn vectors(&self) -> &[f32] {
        &self.x
    }

    /// The vectors' dimension.
    pub fn dim(&self) -> usize {
        self.d
    }

    /// The metric: "l2", "l1", "linf", "cosine" or "ip".
    pub fn metric(&self) -> &str {
        &self.metric
    }

    /// "exact", "ivf" or "graph" (an IVF with a graph beside it), as the index was built.
    pub fn kind(&self) -> &str {
        match &self.approx {
            Some(a) if a.graph.is_some() => "graph",
            Some(_) => "ivf",
            None => "exact",
        }
    }

    /// Whether the index has a graph.
    pub fn has_graph(&self) -> bool {
        self.approx.as_ref().is_some_and(|a| a.graph.is_some())
    }

    /// The recall target the index was calibrated to (None for exact search).
    pub fn recall_target(&self) -> Option<f64> {
        self.recall
    }

    /// The calibrated number of lists each query probes (None for exact search).
    pub fn nprobe(&self) -> Option<usize> {
        self.approx.as_ref().map(|a| a.nprobe)
    }

    /// The graph's calibrated search width on the CPU (None without a graph): where an early-termination rule is
    /// kept ([`Index::graph_rules`]), a cap the rule usually stops well within.
    pub fn ef(&self) -> Option<usize> {
        self.approx
            .as_ref()
            .and_then(|a| a.graph.as_ref().map(|g| g.1))
    }

    /// The graph search's early-termination rules, as calibration kept them (None without a graph): distance-based
    /// termination ([`crate::DistanceRule`]: a search stops before a candidate whose score is more than its factor times
    /// the 10th nearest found's; squared distances for L2 and cosine) and rank-based termination ([`crate::RankRule`]: a
    /// search stops after its patience in expansions in a row without progress among the nearest found); either,
    /// both or neither. [`Index::search_with_rules`] searches by others.
    pub fn graph_rules(&self) -> Option<crate::Rules> {
        self.approx
            .as_ref()
            .and_then(|a| a.graph.as_ref().map(|g| g.0.rules()))
    }

    /// The paths this index can search by (`Method::Path`): exact search, and the IVF's scans and the graph
    /// where it has them, in the order the Python package's `index.paths` lists them.
    pub fn paths(&self) -> Vec<SearchPath> {
        let mut out = vec![SearchPath::Exact];
        if let Some(a) = &self.approx {
            out.extend([
                SearchPath::Split,
                SearchPath::Query,
                SearchPath::QueryBlas,
                SearchPath::List,
            ]);
            if a.graph.is_some() {
                out.push(SearchPath::Graph);
            }
        }
        out
    }

    /// Each query's k nearest; `queries` holds them row by row (a multiple of `dim()` values). The path is the
    /// one the index routes the batch's size to on the CPU.
    pub fn search(&self, queries: &[f32], k: usize) -> Result<Neighbors, Error> {
        self.search_with(queries, k, Method::Auto)
    }

    /// Each query's k nearest by `method`.
    pub fn search_with(
        &self,
        queries: &[f32],
        k: usize,
        method: Method,
    ) -> Result<Neighbors, Error> {
        self.search_with_rules(queries, k, method, None)
    }

    /// As [`Index::search_with`], the graph's search applying `rules` in place of the early-termination rules the
    /// index keeps, where given (as Python's `search(stop=...)`): `Some(Rules::default())` searches by the width
    /// alone; `None` keeps the index's ([`Index::graph_rules`]). Rules apply only where the search takes the graph,
    /// and are refused where they cannot apply (the distance-based rule's factor below 1 or on the inner product,
    /// the rank-based rule's patience or depth 0).
    pub fn search_with_rules(
        &self,
        queries: &[f32],
        k: usize,
        method: Method,
        rules: Option<crate::Rules>,
    ) -> Result<Neighbors, Error> {
        if k == 0 {
            return Err("k must be positive".into());
        }
        if self.d == 0 || !queries.len().is_multiple_of(self.d) {
            return Err(Error(format!(
                "queries must hold a multiple of {} values",
                self.d
            )));
        }
        if queries.iter().any(|v| !v.is_finite()) {
            return Err("the queries hold infinity or NaN".into());
        }
        let nq = queries.len() / self.d;
        let kk = k.min(self.n);
        if nq == 0 || kk == 0 {
            return self.finish(&[], &[], 0, k).map(|mut f| {
                f.ids = vec![-1; nq * k];
                f.scores = vec![self.worst(); nq * k];
                f
            });
        }
        let q = self.as_ranked(queries)?;
        let (path, width) = self.path(nq, method)?;
        let blas_coarse = matches!(path, SearchPath::QueryBlas | SearchPath::List);
        let (rows, scores) = match self.ranked_on(&q, kk, path, width, blas_coarse, rules)? {
            Some(ranked) => ranked,
            None => {
                let rows = self.rows_on(&q, kk, path, width, blas_coarse, true)?;
                self.rank_rows(&q, &rows, kk)?
            }
        };
        Ok(self.label(rows, scores, nq, kk, k))
    }

    /// The queries as the index ranks them: normalized for cosine.
    fn as_ranked<'a>(&self, queries: &'a [f32]) -> Result<Cow<'a, [f32]>, Error> {
        Ok(if self.metric == "cosine" {
            let (v, zeros) = ops::normalize(queries, self.d);
            if zeros > 0 {
                return Err(Error(format!(
                    "cosine is undefined for a zero vector, and the queries hold {zeros}"
                )));
            }
            Cow::Owned(v)
        } else {
            Cow::Borrowed(queries)
        })
    }

    /// Each query's k nearest by the graph's search on the CPU, `ef` candidates wide (the calibrated width where
    /// None), with the search's work counted ([`GraphStats`]), where `expanded` the vectors each query expanded,
    /// and where `trace` every vector it computed the distance of. The neighbors are those of
    /// `search_with(queries, k, Method::Graph { ef })`.
    #[doc(hidden)] // the Python package's Index.graph_stats; not part of the crate's API
    #[allow(clippy::too_many_arguments)] // the search's settings and what to record
    pub fn graph_stats(
        &self,
        queries: &[f32],
        k: usize,
        ef: Option<usize>,
        expanded: bool,
        rules: Option<crate::graph::Rules>,
        trace: bool,
    ) -> Result<GraphStats, Error> {
        if k == 0 {
            return Err("k must be positive".into());
        }
        if self.d == 0 || !queries.len().is_multiple_of(self.d) {
            return Err(Error(format!(
                "queries must hold a multiple of {} values",
                self.d
            )));
        }
        if queries.iter().any(|v| !v.is_finite()) {
            return Err("the queries hold infinity or NaN".into());
        }
        let (g, calibrated) = self
            .approx
            .as_ref()
            .and_then(|a| a.graph.as_ref())
            .ok_or("the index has no graph")?;
        let nq = queries.len() / self.d;
        let kk = k.min(self.n);
        let q = self.as_ranked(queries)?;
        let rules = rules.unwrap_or_else(|| g.rules());
        let st = g.search_stats_with(
            &q,
            kk,
            ef.unwrap_or(*calibrated).max(kk),
            rules,
            expanded,
            trace,
        )?;
        let rows: Vec<i64> = st
            .nearest
            .iter()
            .map(|&r| if r == u32::MAX { -1 } else { r as i64 })
            .collect();
        let (ranked, scores) = self.rank_rows(&q, &rows, kk)?;
        // each neighbor's hop, moved with it from the search's order to the ranked one, padded as it is
        let mut found_at = vec![-1i64; nq * k];
        for i in 0..nq {
            let theirs = &rows[i * kk..(i + 1) * kk];
            for j in 0..kk {
                let r = ranked[i * kk + j];
                if let Some(p) = theirs.iter().position(|&x| r >= 0 && x == r) {
                    let f = st.found_at[i * kk + p];
                    found_at[i * k + j] = if f == u32::MAX { -1 } else { f as i64 };
                }
            }
        }
        let label = |r: u32| -> i64 {
            if r == u32::MAX {
                -1
            } else {
                self.ids.as_ref().map_or(r as i64, |own| own[r as usize])
            }
        };
        let expanded = st.expanded.iter().map(|&r| label(r)).collect();
        let seen = st.seen.iter().map(|s| label(s.id)).collect();
        let seen_distance = st.seen.iter().map(|s| s.distance).collect();
        let seen_at = st.seen.iter().map(|s| s.hop).collect();
        let parent = st.seen.iter().map(|s| label(s.parent)).collect();
        let seen_kept = st.seen.iter().map(|s| s.kept).collect();
        Ok(GraphStats {
            neighbors: self.label(ranked, scores, nq, kk, k),
            hops: st.hops,
            distances: st.distances,
            found_at,
            expanded,
            seen,
            seen_distance,
            seen_at,
            parent,
            seen_kept,
            seen_count: st.seen_count,
        })
    }

    /// The candidate rows of each query's k nearest (k at most `len()`) by one CPU path ("cpu-exact", "cpu-graph",
    /// "cpu-query", "cpu-query-blas", "cpu-split", "cpu-list"), `width` the IVF's nprobe or the graph's ef: row
    /// numbers, nq x k, -1 where fewer were found, nearest first by the path's own distances. `queries` are as the
    /// index ranks them (normalized already for cosine). `coarse` is how the IVF's batch paths find each query's
    /// lists: "auto" (as the path says: "cpu-query-blas" and "cpu-list" through the BLAS, for L2 and inner product,
    /// where one is linked), "blas" or "rust" (siann's own coarse step); for "cpu-exact", "rust" keeps it in siann's
    /// own kernel, which the others leave for the BLAS from a few queries (L2 and inner product).
    #[doc(hidden)] // the Python package's: it builds the index from its parts; not part of the crate's API
    pub fn rows(
        &self,
        queries: &[f32],
        k: usize,
        path: &str,
        width: usize,
        coarse: &str,
    ) -> Result<Vec<i64>, Error> {
        if self.d == 0 || !queries.len().is_multiple_of(self.d) || k == 0 || k > self.n {
            return Err("queries must hold rows of d values, and 0 < k <= len()".into());
        }
        let route = SearchPath::parse(path)?;
        let blas_coarse = match coarse {
            "auto" => matches!(route, SearchPath::QueryBlas | SearchPath::List),
            "blas" => route != SearchPath::Split,
            "rust" => false,
            other => {
                return Err(Error(format!(
                    "coarse must be 'auto', 'blas' or 'rust', not {other}"
                )));
            }
        };
        self.rows_on(queries, k, route, width, blas_coarse, coarse != "rust")
    }

    /// Each query's k nearest by `route`, ranked as they are found, on the threads that searched them (while their
    /// rows are in those cores' caches), where the path searches query by query (the graph, the IVF's query-major
    /// scan); None for the other paths, whose rows [`Index::rank_rows`] ranks.
    fn ranked_on(
        &self,
        q: &[f32],
        k: usize,
        route: SearchPath,
        width: usize,
        blas_coarse: bool,
        rules: Option<crate::graph::Rules>,
    ) -> Result<Option<Ranked>, Error> {
        Ok(match route {
            SearchPath::Graph => {
                let (g, _) = self
                    .approx
                    .as_ref()
                    .and_then(|a| a.graph.as_ref())
                    .ok_or("the index has no graph")?;
                let rules = rules.unwrap_or_else(|| g.rules());
                Some(g.search_ranked_with(q, k, width.max(k), rules, &self.x, self.kernel)?)
            }
            SearchPath::Query | SearchPath::QueryBlas => {
                let a = self.approx.as_ref().ok_or("the index has no IVF")?;
                let scan = |qs: &[f32], p: Option<Mat<'_, f32>>| {
                    a.ivf
                        .search_ranked(qs, k, width.max(1), false, p, &self.x, self.kernel)
                        .map_err(Error::from)
                };
                let (mut ids, mut scores) = (Vec::with_capacity(q.len() / self.d * k), Vec::new());
                for (i, s) in self.ivf_chunks(a, q, blas_coarse, scan)? {
                    ids.extend(i);
                    scores.extend(s);
                }
                Some((ids, scores))
            }
            _ => None,
        })
    }

    /// The IVF's `scan` of the queries `q`: with their coarse step's products through the BLAS where `blas_coarse`
    /// (for L2 and inner product, where the BLAS is linked), COARSE_CHUNK queries at a time (each query's lists
    /// depend on it alone), each chunk's multiply split over the threads where the BLAS is single-threaded, ranked
    /// in Rust as its own coarse step ranks distances; else in one call. Each call's result, in order.
    fn ivf_chunks<T>(
        &self,
        a: &Approx,
        q: &[f32],
        blas_coarse: bool,
        scan: impl Fn(&[f32], Option<Mat<'_, f32>>) -> Result<T, Error>,
    ) -> Result<Vec<T>, Error> {
        if !(blas_coarse && blas::available() && matches!(a.metric, Kind::L2 | Kind::Ip)) {
            return Ok(vec![scan(q, None)?]);
        }
        let nq = q.len() / self.d;
        let nlist = a.centroids.len() / self.d;
        let mut out = Vec::new();
        let mut p = vec![0.0f32; COARSE_CHUNK.min(nq) * nlist];
        for qs in q.chunks(COARSE_CHUNK * self.d) {
            let rows = qs.len() / self.d;
            let buf = &mut p[..rows * nlist];
            blas::products_threaded(qs, &a.centroids, self.d, buf)?;
            out.push(scan(
                qs,
                Some(Mat {
                    data: buf,
                    rows,
                    cols: nlist,
                }),
            )?);
        }
        Ok(out)
    }

    fn rows_on(
        &self,
        q: &[f32],
        k: usize,
        route: SearchPath,
        width: usize,
        blas_coarse: bool,
        exact_blas: bool,
    ) -> Result<Vec<i64>, Error> {
        let nq = q.len() / self.d;
        let found: Vec<u32> = match route {
            SearchPath::Exact => self.exact(q, nq, k, exact_blas)?,
            SearchPath::Graph => {
                let (g, _) = self
                    .approx
                    .as_ref()
                    .and_then(|a| a.graph.as_ref())
                    .ok_or("the index has no graph")?;
                g.search(q, k, width.max(k))?
            }
            SearchPath::Query | SearchPath::QueryBlas | SearchPath::Split | SearchPath::List => {
                let a = self.approx.as_ref().ok_or("the index has no IVF")?;
                let nprobe = width.max(1);
                let split = route == SearchPath::Split;
                let scan = |qs: &[f32], p: Option<Mat<'_, f32>>| -> Result<Vec<u32>, Error> {
                    Ok(if route == SearchPath::List {
                        a.ivf.search_list_major(qs, k, nprobe, p)?
                    } else {
                        a.ivf.search(qs, k, nprobe, split, p)?
                    })
                };
                self.ivf_chunks(a, q, blas_coarse, scan)?.concat()
            }
        };
        Ok(found
            .iter()
            .map(|&i| {
                if (i as usize) < self.n {
                    i64::from(i)
                } else {
                    -1
                }
            })
            .collect())
    }

    /// Finishes a search: each query's candidate `rows` (nq x `kk`, -1 for none; any path's, the GPU's included)
    /// ranked by their exact scores, ties by row, mapped to the index's ids, and padded to k with -1 and the
    /// metric's worst score. `queries` as the index ranks them (normalized already for cosine).
    #[doc(hidden)] // the Python package's: it builds the index from its parts; not part of the crate's API
    pub fn finish(
        &self,
        queries: &[f32],
        rows: &[i64],
        kk: usize,
        k: usize,
    ) -> Result<Neighbors, Error> {
        let nq = queries.len().checked_div(self.d).unwrap_or(0);
        if rows.len() != nq * kk || kk > k {
            return Err("rows must be (nq, kk), kk at most k".into());
        }
        let (rows, scores) = self.rank_rows(queries, rows, kk)?;
        Ok(self.label(rows, scores, nq, kk, k))
    }

    /// Each query's candidate rows (nq x kk) ranked by their exact scores, ties by row: (rows, scores).
    fn rank_rows(
        &self,
        queries: &[f32],
        rows: &[i64],
        kk: usize,
    ) -> Result<(Vec<i64>, Vec<f32>), Error> {
        let nq = queries.len().checked_div(self.d).unwrap_or(0);
        if rows.iter().any(|&r| r >= self.n as i64) {
            return Err("a row beyond the index".into());
        }
        Ok(if nq == 0 || kk == 0 {
            (Vec::new(), Vec::new())
        } else {
            ops::rank(
                Mat {
                    data: &self.x,
                    rows: self.n,
                    cols: self.d,
                },
                Mat {
                    data: queries,
                    rows: nq,
                    cols: self.d,
                },
                Mat {
                    data: rows,
                    rows: nq,
                    cols: kk,
                },
                self.kernel,
            )?
        })
    }

    /// Ranked rows (nq x kk) and their scores as a search returns them: the index's ids, padded to k with -1 and
    /// the metric's worst score.
    fn label(&self, ids: Vec<i64>, scores: Vec<f32>, nq: usize, kk: usize, k: usize) -> Neighbors {
        let ids: Vec<i64> = match &self.ids {
            Some(own) => ids
                .iter()
                .map(|&i| if i >= 0 { own[i as usize] } else { -1 })
                .collect(),
            None => ids,
        };
        if kk == k {
            return Neighbors { ids, scores, k };
        }
        let worst = self.worst();
        let mut out = Neighbors {
            ids: Vec::with_capacity(nq * k),
            scores: Vec::with_capacity(nq * k),
            k,
        };
        for r in 0..nq {
            out.ids.extend_from_slice(&ids[r * kk..(r + 1) * kk]);
            out.ids.extend(std::iter::repeat_n(-1, k - kk));
            out.scores.extend_from_slice(&scores[r * kk..(r + 1) * kk]);
            out.scores.extend(std::iter::repeat_n(worst, k - kk));
        }
        out
    }

    /// The metric's worst score: infinity for a distance, minus infinity for a similarity.
    fn worst(&self) -> f32 {
        if self.kernel.similarity() {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        }
    }

    /// Exact search, as the Python package's search on the CPU runs it: L2 and inner product through the BLAS
    /// from `blas_from` queries where one is linked, siann's own kernel otherwise.
    fn exact(&self, q: &[f32], nq: usize, k: usize, blas: bool) -> Result<Vec<u32>, Error> {
        if blas
            && blas::available()
            && matches!(self.kernel, Kind::L2 | Kind::Ip)
            && nq >= self.blas_from
        {
            let norms = self.norms.get_or_init(|| {
                if matches!(self.kernel, Kind::L2) {
                    ops::sq_norms(&self.x, self.d)
                } else {
                    vec![0.0; self.n]
                }
            });
            return Ok(exact_blas(&self.x, norms, self.d, q, k)?);
        }
        Ok(self
            .flat
            .get_or_init(|| Flat::new(&self.x, self.d, self.kernel))
            .search(q, k, 32, true)?)
    }

    /// The path and width (nprobe or ef) a batch of `batch` queries takes by `method`.
    fn path(&self, batch: usize, method: Method) -> Result<(SearchPath, usize), Error> {
        let Some(a) = &self.approx else {
            return match method {
                Method::Auto | Method::Exact => Ok((SearchPath::Exact, 0)),
                Method::Path { path, width } => self.given(path, width),
                _ => Err("an exact index has no IVF or graph".into()),
            };
        };
        let ef = a.graph.as_ref().map_or(0, |g| g.1);
        match method {
            Method::Exact => Ok((SearchPath::Exact, 0)),
            Method::Graph { ef: given } => {
                if a.graph.is_none() {
                    return Err("the index has no graph".into());
                }
                Ok((SearchPath::Graph, given.unwrap_or(ef)))
            }
            Method::Ivf { nprobe } => Ok((self.routed(a, batch, true), nprobe.unwrap_or(a.nprobe))),
            Method::Auto => {
                let r = self.routed(a, batch, false);
                Ok((r, if r == SearchPath::Graph { ef } else { a.nprobe }))
            }
            Method::Path { path, width } => self.given(path, width),
        }
    }

    /// The path given by `Method::Path`, checked against the index's paths, with its width (the calibrated one
    /// where None).
    fn given(&self, path: SearchPath, width: Option<usize>) -> Result<(SearchPath, usize), Error> {
        if !self.paths().contains(&path) {
            return Err(Error(format!(
                "{} is not one of this index's paths",
                path.name()
            )));
        }
        let a = self.approx.as_ref();
        match path {
            SearchPath::Exact if width.is_some() => Err("exact search takes no width".into()),
            SearchPath::Exact => Ok((SearchPath::Exact, 0)),
            SearchPath::Graph => Ok((
                path,
                width.unwrap_or_else(|| a.and_then(|a| a.graph.as_ref()).map_or(0, |g| g.1)),
            )),
            _ => Ok((path, width.unwrap_or_else(|| a.map_or(0, |a| a.nprobe)))),
        }
    }

    /// The CPU path the Python package's search on the CPU takes (siann::routes::Routes::path, held to the CPU);
    /// ``ivf_only``: the IVF's paths only (exact search and the graph left out).
    fn routed(&self, a: &Approx, batch: usize, ivf_only: bool) -> SearchPath {
        let can = Can {
            device: Some("cpu"),
            approximate: ivf_only,
            gpu: false,
            graph: a.graph.is_some() && !ivf_only,
            graph_gpu: false,
            plugin_graph: false,
        };
        SearchPath::parse(&a.routes.path(batch as u64, &can)).unwrap_or(SearchPath::Query)
    }
}
