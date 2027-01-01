//! The engine against brute force, without Python: exact search for every metric, the IVF probing every list,
//! the storages and the integer path, and the bookkeeping functions. The full checks, against NumPy, are
//! `benchmarks/check_kernels.py` and the Python tests.

use super::elem::widen_half;
use super::flat::Flat;
use super::graph::{DistanceRule, ENTRIES, FEW_ENTRIES, Graph, Layers, Rows};
use super::ivf::{Ivf, Stored};
use super::kernels::TopK;
use super::metric::{Kind, score};
use super::{Mat, ops};

const KINDS: [Kind; 4] = [Kind::L1, Kind::L2, Kind::Linf, Kind::Ip];

/// `n` rows of `d` pseudo-random values in [-1, 1), the same on every run.
fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n * d)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// Each query's k nearest rows of `x` by brute force: smallest distance (largest inner product) first,
/// ties by row.
fn brute(x: &[f32], q: &[f32], d: usize, k: usize, kind: Kind) -> Vec<u32> {
    q.chunks_exact(d)
        .flat_map(|qv| {
            let mut all: Vec<(f32, u32)> = x
                .chunks_exact(d)
                .enumerate()
                .map(|(i, xv)| {
                    let s = score(kind, qv, xv);
                    (if kind.similarity() { -s } else { s }, i as u32)
                })
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            all.into_iter().take(k).map(|(_, i)| i)
        })
        .collect()
}

/// Whether two results name the same neighbors in each query, allowing for neighbors whose scores differ
/// only by rounding (the kernels sum in another order than `score`).
fn same_up_to_rounding(a: &[u32], b: &[u32], x: &[f32], q: &[f32], d: usize, k: usize, kind: Kind) {
    for (qi, (ra, rb)) in a.chunks(k).zip(b.chunks(k)).enumerate() {
        let qv = &q[qi * d..(qi + 1) * d];
        for (&ia, &ib) in ra.iter().zip(rb) {
            let (sa, sb) = (
                score(kind, qv, &x[ia as usize * d..(ia as usize + 1) * d]),
                score(kind, qv, &x[ib as usize * d..(ib as usize + 1) * d]),
            );
            assert!(
                (sa - sb).abs() <= 1e-4 * sa.abs().max(1.0),
                "query {qi}: {ia} against {ib}"
            );
        }
    }
}

fn mat(data: &[f32], rows: usize, cols: usize) -> Mat<'_, f32> {
    Mat { data, rows, cols }
}

#[test]
fn topk_keeps_the_smallest_ties_by_id() {
    let mut t = TopK::new(3);
    for (v, i) in [(5.0, 1), (1.0, 9), (1.0, 2), (3.0, 4), (1.0, 7)] {
        t.push(v, i);
    }
    assert_eq!(t.idx, vec![2, 7, 9]);
    assert_eq!(t.dist, vec![1.0, 1.0, 1.0]);
}

#[test]
fn float16_widens_exactly() {
    assert_eq!(widen_half(0x3c00), 1.0);
    assert_eq!(widen_half(0xc000), -2.0);
    assert_eq!(widen_half(0x7bff), 65504.0);
    assert_eq!(widen_half(0x0001), 2f32.powi(-24)); // the smallest subnormal
    assert_eq!(widen_half(0x8000).to_bits(), (-0.0f32).to_bits());
}

#[test]
fn exact_search_matches_brute_force() {
    let (n, d, k) = (1003, 19, 7);
    let (x, q) = (data(n, d, 1), data(37, d, 2));
    for kind in KINDS {
        let flat = Flat::new(&x, d, kind);
        let whole = flat.search(&q, k, 32, false).unwrap();
        same_up_to_rounding(&whole, &brute(&x, &q, d, k, kind), &x, &q, d, k, kind);
        // dividing the base among threads, or taking queries 4 at a time, changes nothing
        assert_eq!(flat.search(&q, k, 32, true).unwrap(), whole);
        assert_eq!(flat.search(&q, k, 4, true).unwrap(), whole);
        // each query searched alone (block_dists_single) finds what it finds in the batch, to the bit
        for (i, qi) in q.chunks_exact(d).enumerate() {
            for split in [false, true] {
                assert_eq!(
                    flat.search(qi, k, 32, split).unwrap(),
                    whole[i * k..(i + 1) * k]
                );
            }
        }
    }
    assert!(
        Flat::new(&x, d, Kind::L2)
            .search(&q, n + 1, 32, true)
            .is_err()
    );
}

#[test]
fn ivf_probing_every_list_is_exact() {
    let (n, d, k, nlist) = (2000, 12, 10, 23);
    let (x, q) = (data(n, d, 3), data(41, d, 4));
    let cents = &x[..nlist * d];
    for kind in KINDS {
        let flat = Flat::new(&x, d, kind).search(&q, k, 32, true).unwrap();
        let ivf = Ivf::new(x.clone(), cents, d, kind, kind, Stored::F32, None).unwrap();
        assert_eq!(ivf.list_sizes().iter().sum::<usize>(), n);
        let query = ivf.search(&q, k, nlist, false, None).unwrap();
        same_up_to_rounding(&query, &flat, &x, &q, d, k, kind);
        assert_eq!(ivf.search(&q, k, nlist, true, None).unwrap(), query);
        let list = ivf.search_list_major(&q, k, nlist, None).unwrap();
        same_up_to_rounding(&list, &flat, &x, &q, d, k, kind);
    }
}

#[test]
fn byte_lists_and_the_integer_path_agree_with_float_lists() {
    let (n, d, k, nlist) = (1500, 16, 10, 17);
    let x: Vec<f32> = data(n, d, 5)
        .iter()
        .map(|v| ((v + 1.0) * 127.0).floor())
        .collect();
    let q: Vec<f32> = x[..30 * d].iter().map(|v| (v + 3.0).min(255.0)).collect();
    let bytes: Vec<u8> = x.iter().map(|&v| v as u8).collect();
    let cents = &x[..nlist * d];
    for kind in [Kind::L1, Kind::L2, Kind::Linf] {
        let float = Ivf::new(x.clone(), cents, d, kind, kind, Stored::F32, None).unwrap();
        let u8s = Ivf::new(
            x.clone(),
            cents,
            d,
            kind,
            kind,
            Stored::U8(bytes.clone()),
            None,
        )
        .unwrap();
        // integer queries take the integer path, exact: the same neighbors, ties included
        assert_eq!(
            u8s.search(&q, k, 5, false, None).unwrap(),
            float.search(&q, k, 5, false, None).unwrap()
        );
    }
    let mut wrong = bytes.clone();
    wrong[0] = wrong[0].wrapping_add(1);
    assert!(
        Ivf::new(
            x.clone(),
            cents,
            d,
            Kind::L2,
            Kind::L2,
            Stored::U8(wrong),
            None
        )
        .is_err()
    );
}

#[test]
fn results_ranked_and_merged() {
    let (n, d) = (50, 4);
    let (x, q) = (data(n, d, 6), data(2, d, 7));
    let m = |data, rows| mat(data, rows, d);
    let ids = [3i64, -1, 7, 1, 7, 2];
    let (ranked, scores) = ops::rank(
        m(&x, n),
        m(&q, 2),
        Mat {
            data: &ids,
            rows: 2,
            cols: 3,
        },
        Kind::L2,
    )
    .unwrap();
    assert_eq!(ranked[2], -1); // -1 last
    assert!(scores[0] <= scores[1] && scores[3] <= scores[4] && scores[4] <= scores[5]);
    let dead: Vec<bool> = (0..n).map(|i| i == 7).collect();
    let changes = ops::Changes {
        dead: Some(&dead),
        ..Default::default()
    };
    let (merged, _, hits) = ops::merge_results(
        m(&x, n),
        m(&q, 2),
        Mat {
            data: &ids,
            rows: 2,
            cols: 3,
        },
        2,
        Kind::L2,
        changes,
    )
    .unwrap();
    assert!(!merged.contains(&7)); // a removed row is never returned
    assert_eq!(hits, vec![1, 1]);
}

#[test]
fn grouping_by_list_is_stable() {
    let (order, offsets) = ops::group_by_list(&[2, 0, 2, 1, 0], 3).unwrap();
    assert_eq!(order, vec![1, 4, 3, 0, 2]);
    assert_eq!(offsets, vec![0, 2, 3, 5]);
    assert!(ops::group_by_list(&[3], 3).is_err());
}

#[test]
fn graph_search_on_a_nearest_neighbor_graph_is_exact() {
    // each vector linked to its 24 true nearest: best-first search from any entry finds the exact neighbors
    let (n, d, k, deg) = (1500, 8, 5, 24);
    let x = data(n, d, 9);
    let q: Vec<f32> = x[..40 * d].to_vec();
    for kind in [Kind::L2, Kind::L1, Kind::Ip] {
        let nn = Flat::new(&x, d, kind)
            .search(&x, deg + 1, 32, true)
            .unwrap();
        let links: Vec<i64> = nn
            .chunks(deg + 1)
            .flat_map(|r| r[1..].iter().map(|&i| i as i64))
            .collect();
        let g = Graph::new(
            &x,
            d,
            kind,
            Rows::F32(x.clone().into()),
            &links,
            deg,
            ENTRIES,
        )
        .unwrap();
        let found = g.search(&q, k, 64).unwrap();
        same_up_to_rounding(&found, &brute(&x, &q, d, k, kind), &x, &q, d, k, kind);
    }
    assert!(
        Graph::new(
            &x,
            d,
            Kind::L2,
            Rows::F32(x.clone().into()),
            &[0; 3],
            2,
            ENTRIES
        )
        .is_err()
    );
}

#[test]
fn counting_a_graph_search_changes_nothing_it_finds() {
    // search_stats finds what search finds; every neighbor was reached at some hop no later than the last; and a
    // vector's distance is computed at most once (the search marks what it has seen), so at most n per query
    let (n, d, k, deg) = (1500, 8, 5, 24);
    let x = data(n, d, 13);
    let q = data(60, d, 14);
    for kind in [Kind::L2, Kind::L1, Kind::Ip] {
        let nn = Flat::new(&x, d, kind)
            .search(&x, deg + 1, 32, true)
            .unwrap();
        let links: Vec<i64> = nn
            .chunks(deg + 1)
            .flat_map(|r| r[1..].iter().map(|&i| i as i64))
            .collect();
        let g = Graph::new(
            &x,
            d,
            kind,
            Rows::F32(x.clone().into()),
            &links,
            deg,
            ENTRIES,
        )
        .unwrap();
        for ef in [k, 16, 64] {
            let st = g.search_stats(&q, k, ef, false).unwrap();
            assert_eq!(st.nearest, g.search(&q, k, ef).unwrap());
            assert!(st.expanded.is_empty());
            // recorded, the same search: as many expanded as hops, each once, and each neighbor found at a hop
            // after 0 linked from the vector expanded at that hop
            let rec = g.search_stats(&q, k, ef, true).unwrap();
            assert_eq!(rec.nearest, st.nearest);
            assert_eq!(rec.hops, st.hops);
            assert_eq!(
                rec.expanded.len(),
                st.hops.iter().map(|&h| h as usize).sum::<usize>()
            );
            let mut at = 0;
            for i in 0..60 {
                let mine = &rec.expanded[at..at + st.hops[i] as usize];
                at += mine.len();
                let mut once = mine.to_vec();
                once.sort_unstable();
                once.dedup();
                assert_eq!(once.len(), mine.len());
                for j in 0..k {
                    let (v, hop) = (st.nearest[i * k + j], st.found_at[i * k + j]);
                    if hop >= 1 && hop != u32::MAX {
                        let from = mine[hop as usize - 1] as usize;
                        assert!(links[from * deg..(from + 1) * deg].contains(&(v as i64)));
                    }
                }
            }
            for i in 0..60 {
                assert!(st.hops[i] >= 1 && st.distances[i] as usize <= n);
                for j in 0..k {
                    assert!(st.found_at[i * k + j] <= st.hops[i]);
                }
            }
        }
    }
}

#[test]
fn the_distance_rule_only_stops_a_search_earlier() {
    // with the rule, a search takes the plain search's steps until it stops: never more distances at the same
    // width, the same search where the rule never fires, and at k = 1 a search measured against the 10th found
    // (REFERENCE_RANK) as at k = 10; the inner product (scores, not distances) and factors below 1 are refused
    let (n, d, deg) = (1500, 8, 24);
    let x = data(n, d, 21);
    let q = data(60, d, 22);
    for kind in [Kind::L2, Kind::L1, Kind::Linf, Kind::Ip] {
        let nn = Flat::new(&x, d, kind)
            .search(&x, deg + 1, 32, true)
            .unwrap();
        let links: Vec<i64> = nn
            .chunks(deg + 1)
            .flat_map(|r| r[1..].iter().map(|&i| i as i64))
            .collect();
        let mut g = Graph::new(
            &x,
            d,
            kind,
            Rows::F32(x.clone().into()),
            &links,
            deg,
            ENTRIES,
        )
        .unwrap();
        let plain = g.search_stats(&q, 10, 64, false).unwrap();
        if matches!(kind, Kind::Ip) {
            assert!(
                g.set_distance_rule(Some(DistanceRule { factor: 1.1 }))
                    .is_err()
            );
            continue;
        }
        assert!(
            g.set_distance_rule(Some(DistanceRule { factor: 0.5 }))
                .is_err()
        );
        assert!(
            g.set_distance_rule(Some(DistanceRule { factor: f32::NAN }))
                .is_err()
        );
        g.set_distance_rule(Some(DistanceRule { factor: 1e30 }))
            .unwrap();
        let never = g.search_stats(&q, 10, 64, false).unwrap();
        assert_eq!(never.nearest, plain.nearest);
        assert_eq!(never.distances, plain.distances);
        g.set_distance_rule(Some(DistanceRule { factor: 1.02 }))
            .unwrap();
        assert_eq!(g.distance_rule(), Some(DistanceRule { factor: 1.02 }));
        let ruled = g.search_stats(&q, 10, 64, false).unwrap();
        assert!(
            ruled
                .distances
                .iter()
                .zip(&plain.distances)
                .all(|(r, p)| r <= p)
        );
        assert!(ruled.distances.iter().sum::<u32>() < plain.distances.iter().sum::<u32>());
        let one = g.search_stats(&q, 1, 64, false).unwrap();
        assert_eq!(one.distances, ruled.distances);
        for i in 0..60 {
            assert_eq!(one.nearest[i], ruled.nearest[i * 10]);
        }
        g.set_distance_rule(None).unwrap();
        assert_eq!(
            g.search_stats(&q, 10, 64, false).unwrap().nearest,
            plain.nearest
        );
    }
}

/// A graph of each vector's `deg` nearest (itself left out), and queries, for the stopping-rule tests.
fn rule_graph(kind: Kind, seed: u64) -> (Graph, Vec<f32>) {
    let (n, d, deg) = (1500, 8, 24);
    let x = data(n, d, seed);
    let q = data(60, d, seed + 1);
    let nn = Flat::new(&x, d, kind)
        .search(&x, deg + 1, 32, true)
        .unwrap();
    let links: Vec<i64> = nn
        .chunks(deg + 1)
        .flat_map(|r| r[1..].iter().map(|&i| i as i64))
        .collect();
    let g = Graph::new(
        &x,
        d,
        kind,
        Rows::F32(x.clone().into()),
        &links,
        deg,
        ENTRIES,
    )
    .unwrap();
    (g, q)
}

/// Rank-based termination with a step weight at its default depth.
fn steps(patience: u32) -> super::graph::RankRule {
    super::graph::RankRule {
        depth: super::graph::RANK_DEPTH,
        patience,
        decay: None,
    }
}

#[test]
fn leaving_out_candidates_beyond_the_rules_bound_changes_nothing() {
    // a candidate already beyond the distance rule's bound would stop the search when reached, so leaving it out
    // of the queue must leave every result, distance count and expansion count exactly as they were
    for kind in [Kind::L2, Kind::L1, Kind::Linf] {
        let (mut g, q) = rule_graph(kind, 31);
        for factor in [1.0, 1.02, 1.1, 1.5] {
            for patience in [None, Some(3)] {
                g.set_distance_rule(Some(DistanceRule { factor })).unwrap();
                g.set_rank_rule(patience.map(steps)).unwrap();
                g.set_prune(false);
                let full = g.search_stats(&q, 10, 64, true).unwrap();
                g.set_prune(true);
                let pruned = g.search_stats(&q, 10, 64, true).unwrap();
                assert_eq!(pruned.nearest, full.nearest);
                assert_eq!(pruned.distances, full.distances);
                assert_eq!(pruned.hops, full.hops);
            }
        }
    }
}

#[test]
fn terminus_only_stops_a_search_earlier() {
    // with rank-based termination (here its step weight at depth 10), a search takes the plain search's steps until it stops: never more distances at
    // the same width, the same search where it never fires, fewer distances overall where it does; any score,
    // the inner product's included; a patience of 0 is refused; with the distance rule too, never more than either
    for kind in [Kind::L2, Kind::L1, Kind::Linf, Kind::Ip] {
        let (mut g, q) = rule_graph(kind, 41);
        let plain = g.search_stats(&q, 10, 64, false).unwrap();
        assert!(g.set_rank_rule(Some(steps(0))).is_err());
        g.set_rank_rule(Some(steps(1_000_000))).unwrap();
        let never = g.search_stats(&q, 10, 64, false).unwrap();
        assert_eq!(never.nearest, plain.nearest);
        assert_eq!(never.distances, plain.distances);
        g.set_rank_rule(Some(steps(2))).unwrap();
        assert_eq!(g.rank_rule(), Some(steps(2)));
        let patient = g.search_stats(&q, 10, 64, false).unwrap();
        assert!(
            patient
                .distances
                .iter()
                .zip(&plain.distances)
                .all(|(a, b)| a <= b)
        );
        assert!(patient.distances.iter().sum::<u32>() < plain.distances.iter().sum::<u32>());
        if !matches!(kind, Kind::Ip) {
            g.set_distance_rule(Some(DistanceRule { factor: 1.02 }))
                .unwrap();
            let both = g.search_stats(&q, 10, 64, false).unwrap();
            g.set_rank_rule(None).unwrap();
            let rule = g.search_stats(&q, 10, 64, false).unwrap();
            assert!(
                both.distances
                    .iter()
                    .zip(&rule.distances)
                    .all(|(a, b)| a <= b)
            );
            assert!(
                both.distances
                    .iter()
                    .zip(&patient.distances)
                    .all(|(a, b)| a <= b)
            );
            g.set_distance_rule(None).unwrap();
        }
        g.set_rank_rule(None).unwrap();
        assert_eq!(
            g.search_stats(&q, 10, 64, false).unwrap().nearest,
            plain.nearest
        );
    }
}

#[test]
fn terminus_waits_longer_for_a_deeper_change_and_stops_sooner_on_a_higher_threshold() {
    // at the same patience, a deeper depth counts more expansions as progress (any change among the 10 nearest is
    // one among the 32), so its searches compute at least as many distances; with decaying weights, a higher
    // epsilon counts more expansions as without progress, so at most as many; weights it cannot use are refused
    let total = |s: &super::graph::Stats| s.distances.iter().sum::<u32>();
    for kind in [Kind::L2, Kind::Ip] {
        let (mut g, q) = rule_graph(kind, 61);
        let at = |g: &mut Graph, t: super::graph::RankRule| {
            g.set_rank_rule(Some(t)).unwrap();
            g.search_stats(&q, 10, 64, false).unwrap()
        };
        let shallow = at(&mut g, steps(3));
        let deep = at(
            &mut g,
            super::graph::RankRule {
                depth: 32,
                ..steps(3)
            },
        );
        assert!(
            deep.distances
                .iter()
                .zip(&shallow.distances)
                .all(|(a, b)| a >= b)
        );
        assert!(total(&deep) > total(&shallow));
        let decay = |epsilon| super::graph::RankRule {
            depth: super::graph::RANK_DEPTH,
            patience: 3,
            decay: Some(super::graph::RankWeights {
                tau: 1.8,
                beta: 0.5,
                epsilon,
            }),
        };
        let low = at(&mut g, decay(0.001));
        let high = at(&mut g, decay(0.1));
        assert!(
            high.distances
                .iter()
                .zip(&low.distances)
                .all(|(a, b)| a <= b)
        );
        assert!(total(&high) < total(&low));
        for bad in [
            (0.0, 0.5, 0.1),
            (1.8, -1.0, 0.1),
            (1.8, 0.5, -0.1),
            (f32::NAN, 0.5, 0.1),
        ] {
            let t = super::graph::RankRule {
                decay: Some(super::graph::RankWeights {
                    tau: bad.0,
                    beta: bad.1,
                    epsilon: bad.2,
                }),
                ..steps(3)
            };
            assert!(g.set_rank_rule(Some(t)).is_err());
        }
        assert!(
            g.set_rank_rule(Some(super::graph::RankRule {
                depth: 0,
                ..steps(3)
            }))
            .is_err()
        );
        g.set_rank_rule(None).unwrap();
    }
}

#[test]
fn an_optimized_graph_keeps_its_rows_valid_and_finds_the_neighbors() {
    // a 32-nearest graph pruned to 16 links: no vector linked to itself or twice, every vector reachable (linked
    // from some other), and best-first search on it finds nearly every true neighbor of new queries
    let (n, d, k, kin, deg) = (3000, 8, 10, 32, 16);
    let x = data(n, d, 11);
    let q = data(200, d, 12);
    for kind in [Kind::L2, Kind::L1, Kind::Ip] {
        let nn = Flat::new(&x, d, kind)
            .search(&x, kin + 1, 32, true)
            .unwrap();
        let knn: Vec<i64> = nn.iter().map(|&i| i as i64).collect(); // each row's own first: skipped
        let links = super::graph_build::optimize(&knn, n, kin + 1, deg).unwrap();
        let mut into = vec![0usize; n];
        for (u, row) in links.chunks(deg).enumerate() {
            let valid: Vec<i64> = row.iter().copied().filter(|&v| v >= 0).collect();
            assert!(
                valid.iter().all(|&v| v as usize != u),
                "a vector linked to itself"
            );
            let mut s = valid.clone();
            s.sort_unstable();
            s.dedup();
            assert_eq!(s.len(), valid.len(), "a link repeated");
            for &v in &valid {
                into[v as usize] += 1;
            }
        }
        assert!(
            into.iter().filter(|&&c| c == 0).count() < n / 100,
            "vectors no link reaches"
        );
        let g = Graph::new(
            &x,
            d,
            kind,
            Rows::F32(x.clone().into()),
            &links,
            deg,
            ENTRIES,
        )
        .unwrap();
        let found = g.search(&q, k, 48).unwrap();
        let truth = brute(&x, &q, d, k, kind);
        let hits: usize = found
            .chunks(k)
            .zip(truth.chunks(k))
            .map(|(f, t)| f.iter().filter(|v| t.contains(v)).count())
            .sum();
        let r = hits as f64 / truth.len() as f64;
        assert!(r > 0.95, "recall {r}");
    }
    assert!(super::graph_build::optimize(&[0, 1, 2], 2, 2, 1).is_err()); // 3 values for 2 x 2
    assert!(super::graph_build::optimize(&[0, 5], 2, 1, 1).is_err()); // 5 is not a row
}

#[test]
fn a_graph_search_ranked_as_it_goes_ranks_as_ops_rank_does() {
    let (n, d, k) = (2000, 12, 9);
    // integer coordinates: many equal scores, so ties by row are exercised
    let x: Vec<f32> = data(n, d, 31).iter().map(|v| (v * 3.0).round()).collect();
    let q: Vec<f32> = data(100, d, 32).iter().map(|v| (v * 3.0).round()).collect();
    for kind in [Kind::L1, Kind::L2, Kind::Linf, Kind::Ip] {
        let mut links = vec![-1i64; n * 16];
        for (i, l) in links.chunks_mut(16).enumerate() {
            for (j, v) in l.iter_mut().enumerate() {
                *v = ((i * 7 + j * 131 + 1) % n) as i64;
            }
        }
        let g = Graph::new(
            &x,
            d,
            kind,
            Rows::F32(x.clone().into()),
            &links,
            16,
            ENTRIES,
        )
        .unwrap();
        for nq in [1, 5, 100] {
            let qs = &q[..nq * d];
            let found: Vec<i64> = g
                .search(qs, k, 24)
                .unwrap()
                .iter()
                .map(|&r| if r == u32::MAX { -1 } else { r as i64 })
                .collect();
            let want = ops::rank(
                mat(&x, n, d),
                mat(qs, nq, d),
                Mat {
                    data: &found[..],
                    rows: nq,
                    cols: k,
                },
                kind,
            )
            .unwrap();
            let (ids, scores) = g.search_ranked(qs, k, 24, &x, kind).unwrap();
            assert!(
                ids == want.0
                    && scores
                        .iter()
                        .zip(&want.1)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{} queries",
                nq
            );
        }
    }
}

#[test]
fn an_ivf_search_ranked_as_it_goes_ranks_as_ops_rank_does() {
    let (n, d, k, nlist, nq) = (3000, 12, 9, 31, 70);
    // integer coordinates: many equal scores, so ties by row are exercised
    let x: Vec<f32> = data(n, d, 41).iter().map(|v| (v * 3.0).round()).collect();
    let q: Vec<f32> = data(nq, d, 42).iter().map(|v| (v * 3.0).round()).collect();
    let cents = &x[..nlist * d];
    // the queries' products with the centroids, as the BLAS gives them for the coarse step
    let products: Vec<f32> = q
        .chunks(d)
        .flat_map(|qv| {
            cents
                .chunks(d)
                .map(move |c| qv.iter().zip(c).map(|(a, b)| a * b).sum::<f32>())
        })
        .collect();
    for kind in KINDS {
        let ivf = Ivf::new(x.clone(), cents, d, kind, kind, Stored::F32, None).unwrap();
        let with_products = matches!(kind, Kind::L2 | Kind::Ip);
        for split in [false, true] {
            for given in [false, true] {
                if given && !with_products {
                    continue;
                }
                let p = given.then_some(Mat {
                    data: &products[..],
                    rows: nq,
                    cols: nlist,
                });
                let found: Vec<i64> = ivf
                    .search(&q, k, 5, split, p)
                    .unwrap()
                    .iter()
                    .map(|&r| if r == u32::MAX { -1 } else { r as i64 })
                    .collect();
                let im = Mat {
                    data: &found[..],
                    rows: nq,
                    cols: k,
                };
                let want = ops::rank(mat(&x, n, d), mat(&q, nq, d), im, kind).unwrap();
                let (ids, scores) = ivf.search_ranked(&q, k, 5, split, p, &x, kind).unwrap();
                assert!(
                    ids == want.0
                        && scores
                            .iter()
                            .zip(&want.1)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "split {split}, products {given}"
                );
            }
        }
    }
}

#[test]
fn a_graph_starts_from_the_entry_vectors_it_is_given() {
    // no links: a search computes the distances to its entry vectors and nothing else
    let (n, d) = (1000, 8);
    let x = data(n, d, 41);
    let q = data(3, d, 42);
    let links = vec![-1i64; n * 4];
    let count = |entries: usize| {
        let g = Graph::new(
            &x,
            d,
            Kind::L2,
            Rows::F32(x.clone().into()),
            &links,
            4,
            entries,
        )
        .unwrap();
        g.search_stats(&q, 1, 1, false).unwrap().distances[0] as usize
    };
    // the vector nearest the mean, and every ceil(n / (entries - 1))-th row (it may be one of them)
    assert!((1000 / 4..=1000 / 4 + 1).contains(&count(ENTRIES)));
    assert!((15..=16).contains(&count(FEW_ENTRIES)));
    assert_eq!(count(1), 1);
    // CUVS_ENTRIES: cuVS's starting nodes for the width (32 + the degree, rounded as cuVS rounds its list)
    assert_eq!(
        count(super::graph::CUVS_ENTRIES),
        super::graph::cuvs_entries(n, 1, 4).len()
    );
}

#[test]
fn products_split_over_threads_match_one_call() {
    // the coarse step's multiply split by rows over threads (as with OpenBLAS, built single-threaded): each row of
    // the result is the same row's products, whatever the number of rows and of parts
    if !super::blas::available() {
        return; // nothing to split where no BLAS is linked (the callers use siann's own kernels)
    }
    let (d, n) = (20, 37);
    let b = data(n, d, 3);
    for m in [1, 2, 3, 7, 100] {
        let a = data(m, d, 4 + m as u64);
        let mut one = vec![0.0f32; m * n];
        super::blas::products_split(&a, &b, d, &mut one, 1).unwrap();
        for parts in [1, 2, 3, 4, 8, 200] {
            let mut split = vec![f32::NAN; m * n];
            super::blas::products_split(&a, &b, d, &mut split, parts).unwrap();
            for (x, y) in one.iter().zip(&split) {
                assert!(
                    (x - y).abs() <= 1e-5 * (1.0 + x.abs()),
                    "m {m}, parts {parts}: {x} against {y}"
                );
            }
        }
    }
    let mut out = vec![0.0f32; 4];
    assert!(super::blas::products_split(&data(2, d, 5), &b, d, &mut out, 2).is_err());
}

#[test]
fn hnsw_layers_start_each_search_where_the_descent_ends() {
    // one upper layer over every 10th node, each linked to its 6 nearest such nodes: a search starts from one
    // node, where the descent ends, so it computes far fewer distances than from the entry vectors, and finds
    // much the same; the layers are checked as given
    let (mut g, q) = rule_graph(Kind::L2, 41);
    let (n, d) = (1500, 8);
    let x = data(n, d, 41);
    let up: Vec<usize> = (0..n).step_by(10).collect();
    let dist =
        |a: usize, b: usize| -> f32 { (0..d).map(|j| (x[a * d + j] - x[b * d + j]).powi(2)).sum() };
    let mut links = Vec::new();
    for &i in &up {
        let mut near: Vec<usize> = up.iter().copied().filter(|&j| j != i).collect();
        near.sort_by(|&a, &b| dist(i, a).total_cmp(&dist(i, b)));
        links.extend(near[..6].iter().map(|&j| j as i64));
    }
    let levels: Vec<u32> = (0..n).map(|i| u32::from(i % 10 == 0)).collect();
    let plain = g.search_stats(&q, 10, 32, false).unwrap();
    g.set_layers(Some(Layers::new(n, 0, &levels, &[6], &links).unwrap()))
        .unwrap();
    let layered = g.search_stats(&q, 10, 32, false).unwrap();
    let total = |s: &super::graph::Stats| s.distances.iter().map(|&v| u64::from(v)).sum::<u64>();
    assert!(total(&layered) < total(&plain));
    let same = plain
        .nearest
        .chunks(10)
        .zip(layered.nearest.chunks(10))
        .map(|(a, b)| a.iter().filter(|v| b.contains(v)).count())
        .sum::<usize>();
    assert!(same as f64 >= 0.8 * plain.nearest.len() as f64);
    assert!(Layers::new(n, 1, &levels, &[6], &links).is_err()); // the entry not on the top layer
    assert!(Layers::new(n, 0, &levels, &[6], &links[1..]).is_err()); // links short
    assert!(Layers::new(n, 0, &levels[1..], &[6], &links).is_err()); // levels short
    assert!(Layers::new(n, 0, &levels, &[], &links).is_err()); // no width for layer 1
    let mut bad = links.clone();
    bad[0] = n as i64;
    assert!(Layers::new(n, 0, &levels, &[6], &bad).is_err()); // a link past the rows
    assert!(
        g.set_layers(Some(
            Layers::new(n - 1, 9, &levels[1..], &[6], &links[6..]).unwrap()
        ))
        .is_err()
    );
}

#[test]
fn rules_given_for_a_search_are_the_graphs_rules_for_that_search() {
    // search_stats_with(rules) finds and counts exactly what search_stats finds with the same rules set on the
    // graph; the graph's own rules are untouched; rules it cannot apply are refused
    let (mut g, q) = rule_graph(Kind::L2, 51);
    let given = super::graph::Rules {
        distance_rule: Some(DistanceRule { factor: 1.2 }),
        rank_rule: Some(steps(4)),
    };
    let with = g
        .search_stats_with(&q, 10, 64, given, false, false)
        .unwrap();
    assert_eq!(g.rules(), super::graph::Rules::default());
    g.set_distance_rule(given.distance_rule).unwrap();
    g.set_rank_rule(given.rank_rule).unwrap();
    let set = g.search_stats(&q, 10, 64, false).unwrap();
    assert_eq!(with.nearest, set.nearest);
    assert_eq!(with.distances, set.distances);
    let off = g
        .search_stats_with(&q, 10, 64, super::graph::Rules::default(), false, false)
        .unwrap();
    assert!(off.distances.iter().sum::<u32>() >= set.distances.iter().sum::<u32>());
    let bad = super::graph::Rules {
        distance_rule: None,
        rank_rule: Some(steps(0)),
    };
    assert!(g.search_stats_with(&q, 10, 64, bad, false, false).is_err());
    let (ip, q2) = rule_graph(Kind::Ip, 52);
    let abs = super::graph::Rules {
        distance_rule: Some(DistanceRule { factor: 1.1 }),
        rank_rule: None,
    };
    assert!(
        ip.search_stats_with(&q2, 10, 64, abs, false, false)
            .is_err()
    );
}

#[test]
fn a_search_can_start_from_cuvs_s_nodes() {
    // cuVS's seeding (as the Python tests and the CAGRA study's copy compute it); a graph searched from it
    // computes every start's distance and finds what the search from spread entries finds, nearly
    let seeds = super::graph::cuvs_entries(1000, 40, 32);
    assert_eq!(&seeds[..8], &[223, 954, 685, 416, 582, 747, 44, 209]);
    assert_eq!(seeds.len(), 95);
    let (n, d, deg) = (1500, 8, 24);
    let x = data(n, d, 61);
    let q = data(60, d, 62);
    let nn = Flat::new(&x, d, Kind::L2)
        .search(&x, deg + 1, 32, true)
        .unwrap();
    let links: Vec<i64> = nn
        .chunks(deg + 1)
        .flat_map(|r| r[1..].iter().map(|&i| i as i64))
        .collect();
    let make = |entries| {
        Graph::new(
            &x,
            d,
            Kind::L2,
            Rows::F32(x.clone().into()),
            &links,
            deg,
            entries,
        )
        .unwrap()
    };
    let cuvs = make(super::graph::CUVS_ENTRIES);
    let spread = make(ENTRIES);
    let from_cuvs = cuvs.search_stats(&q, 10, 64, false).unwrap();
    let starts = super::graph::cuvs_entries(n, 64, deg).len() as u32;
    assert!(from_cuvs.distances.iter().all(|&c| c >= starts));
    let from_spread = spread.search_stats(&q, 10, 64, false).unwrap();
    let same = from_cuvs
        .nearest
        .chunks(10)
        .zip(from_spread.nearest.chunks(10))
        .filter(|(a, b)| {
            let mut a = a.to_vec();
            let mut b = b.to_vec();
            a.sort_unstable();
            b.sort_unstable();
            a == b
        })
        .count();
    assert!(same >= 55, "{same} of 60");
}
