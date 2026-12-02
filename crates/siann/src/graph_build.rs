//! Building a CAGRA graph from a k-nearest-neighbor graph, as CAGRA does (Ootomo et al., 2024; NVIDIA cuVS's
//! `graph_core`): each vector's candidate links are reordered by how many detours they have, the best `degree`
//! kept, and the second half of each list given over to reverse links (links into the vector from others), so
//! that every vector can be reached. The k-nearest-neighbor graph itself (each vector's candidates, nearest
//! first) comes from elsewhere: siann's IVF searching the base vectors.
//!
//! A link u -> v has a detour through w, another of u's candidates, when u -> w and w -> v both rank before
//! u -> v (max(rank(u, w), rank(w, v)) < rank(u, v)): v is then reachable through w, and the direct link adds
//! less. The count depends only on ranks, not distances, so the build is the same for every metric.

use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Result;

/// Per thread: `stamp[x]` is 1 + the vector whose candidates `rank[x]` currently describes (0: none), so that
/// nothing is cleared between vectors; `build` the `optimize` call the stamps belong to. A thread clears its
/// stamps when it first works on a new call: left from an earlier graph of as many vectors, a stamp equal to
/// this vector's would count another graph's candidates as detours (the graph then depended on which thread
/// had taken which vector before).
struct Marks {
    build: u64,
    stamp: Vec<u32>,
    rank: Vec<u16>,
}

thread_local! {
    static MARKS: RefCell<Marks> =
        const { RefCell::new(Marks { build: 0, stamp: Vec::new(), rank: Vec::new() }) };
}

/// Each `optimize` call's number, from 1.
static BUILDS: AtomicU64 = AtomicU64::new(1);

/// The graph's links, (n, `degree`) rows: from `knn` (n, `k`) rows, each a vector's candidates nearest first
/// (-1 for none; a vector's own row and repeats are skipped). Each row of the result is the `degree / 2` links
/// with the fewest detours (ties by rank), then reverse links (the vectors that kept this one, those that
/// ranked it highest first) and the vector's next-best links in turn, until `degree` are filled; -1 where a
/// vector has fewer.
pub fn optimize(knn: &[i64], n: usize, k: usize, degree: usize) -> Result<Vec<i64>> {
    if k == 0
        || degree == 0
        || knn.len() != n * k
        || n >= u32::MAX as usize
        || k > u16::MAX as usize
    {
        return Err("need knn of n rows of k > 0 candidates, degree > 0".into());
    }
    if knn.iter().any(|&v| v < -1 || v >= n as i64) {
        return Err("each candidate must be -1 or a row".into());
    }
    // a vector's candidates as rows: its own row and repeats removed, order kept
    let cand: Vec<Vec<u32>> = (0..n)
        .into_par_iter()
        .map(|u| {
            let mut out: Vec<u32> = Vec::with_capacity(k);
            for &v in &knn[u * k..(u + 1) * k] {
                if v >= 0 && v as usize != u && !out.contains(&(v as u32)) {
                    out.push(v as u32);
                }
            }
            out
        })
        .collect();

    // each vector's candidates reordered by detours, the best `degree` kept
    let build = BUILDS.fetch_add(1, Ordering::Relaxed);
    let pruned: Vec<Vec<u32>> = (0..n)
        .into_par_iter()
        .map(|u| {
            MARKS.with(|m| {
                let mut m = m.borrow_mut();
                if m.stamp.len() < n {
                    m.stamp = vec![0; n];
                    m.rank = vec![0; n];
                } else if m.build != build {
                    m.stamp.fill(0);
                }
                m.build = build;
                let list = &cand[u];
                let tag = u as u32 + 1;
                for (r, &x) in list.iter().enumerate() {
                    m.stamp[x as usize] = tag;
                    m.rank[x as usize] = r as u16;
                }
                let mut detours = vec![0u32; list.len()];
                for (i, &w) in list.iter().enumerate() {
                    for (r_wx, &x) in cand[w as usize].iter().enumerate() {
                        if m.stamp[x as usize] == tag {
                            let r_ux = m.rank[x as usize] as usize;
                            if r_ux > i.max(r_wx) {
                                detours[r_ux] += 1;
                            }
                        }
                    }
                }
                let mut order: Vec<usize> = (0..list.len()).collect();
                order.sort_by_key(|&r| (detours[r], r));
                order.truncate(degree);
                order.iter().map(|&r| list[r]).collect()
            })
        })
        .collect();

    // reverse links: for each vector, the ones that kept it, by the rank they gave it, then by row
    let mut count = vec![0usize; n + 1];
    for list in &pruned {
        for &v in list {
            count[v as usize + 1] += 1;
        }
    }
    for i in 0..n {
        count[i + 1] += count[i];
    }
    let mut fill = count.clone();
    let mut back = vec![(0u32, 0u32); count[n]];
    for (u, list) in pruned.iter().enumerate() {
        for (p, &v) in list.iter().enumerate() {
            back[fill[v as usize]] = (p as u32, u as u32);
            fill[v as usize] += 1;
        }
    }

    let protect = degree / 2;
    let mut out = vec![-1i64; n * degree];
    out.par_chunks_mut(degree).enumerate().for_each(|(u, row)| {
        let mut rev: Vec<(u32, u32)> = back[count[u]..count[u + 1]].to_vec();
        rev.sort_unstable();
        let fwd = &pruned[u];
        let mut taken: Vec<u32> = Vec::with_capacity(degree);
        for &v in fwd.iter().take(protect) {
            taken.push(v);
        }
        for &(_, v) in &rev {
            if taken.len() == degree {
                break;
            }
            if !taken.contains(&v) {
                taken.push(v);
            }
        }
        for &v in fwd.iter().skip(protect) {
            if taken.len() == degree {
                break;
            }
            if !taken.contains(&v) {
                taken.push(v);
            }
        }
        for (slot, &v) in row.iter_mut().zip(&taken) {
            *slot = v as i64;
        }
    });
    Ok(out)
}

/// Links for `m` vectors added to a graph of `n` (rows n.. n + m), without rebuilding it: `links` (n, `degree`)
/// rows are the graph's (-1 for none), `cand` (m, `k`) rows each new vector's candidates nearest first (rows of
/// the graph or other new vectors; -1 for none; its own row and repeats skipped). Each new vector's candidates
/// are reordered by detours as `optimize` reorders them, a graph vector's own links standing for its candidates
/// and a new vector's candidates for its; the result's rows are the `degree / 2` with the fewest detours, then
/// reverse links from the other new vectors (those that ranked it highest first), then its next-best, until
/// `degree` are filled; -1 where a vector has fewer. The graph's own rows are left to the caller, which links the
/// new vectors into them.
pub fn extend(
    links: &[i64],
    n: usize,
    degree: usize,
    cand: &[i64],
    m: usize,
    k: usize,
) -> Result<Vec<i64>> {
    let total = n + m;
    if k == 0
        || degree == 0
        || links.len() != n * degree
        || cand.len() != m * k
        || total >= u32::MAX as usize
        || k.max(degree) > u16::MAX as usize
    {
        return Err(
            "need links of n rows of degree > 0, cand of m rows of k > 0 candidates".into(),
        );
    }
    if links.iter().any(|&v| v < -1 || v >= n as i64)
        || cand.iter().any(|&v| v < -1 || v >= total as i64)
    {
        return Err(
            "each link must be -1 or a row of the graph, each candidate -1 or a row".into(),
        );
    }
    let own: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|i| {
            let u = n + i;
            let mut out: Vec<u32> = Vec::with_capacity(k);
            for &v in &cand[i * k..(i + 1) * k] {
                if v >= 0 && v as usize != u && !out.contains(&(v as u32)) {
                    out.push(v as u32);
                }
            }
            out
        })
        .collect();
    let graph_row = |w: usize| {
        links[w * degree..(w + 1) * degree]
            .iter()
            .take_while(|&&v| v >= 0)
    };
    let build = BUILDS.fetch_add(1, Ordering::Relaxed);
    let pruned: Vec<Vec<u32>> = (0..m)
        .into_par_iter()
        .map(|i| {
            MARKS.with(|mk| {
                let mut mk = mk.borrow_mut();
                if mk.stamp.len() < total {
                    mk.stamp = vec![0; total];
                    mk.rank = vec![0; total];
                } else if mk.build != build {
                    mk.stamp.fill(0);
                }
                mk.build = build;
                let list = &own[i];
                let tag = (n + i) as u32 + 1;
                for (r, &x) in list.iter().enumerate() {
                    mk.stamp[x as usize] = tag;
                    mk.rank[x as usize] = r as u16;
                }
                let mut detours = vec![0u32; list.len()];
                let mut count = |r_wx: usize, x: usize, i_w: usize, mk: &Marks| {
                    if mk.stamp[x] == tag {
                        let r_ux = mk.rank[x] as usize;
                        if r_ux > i_w.max(r_wx) {
                            detours[r_ux] += 1;
                        }
                    }
                };
                for (i_w, &w) in list.iter().enumerate() {
                    let w = w as usize;
                    if w < n {
                        for (r_wx, &x) in graph_row(w).enumerate() {
                            count(r_wx, x as usize, i_w, &mk);
                        }
                    } else {
                        for (r_wx, &x) in own[w - n].iter().enumerate() {
                            count(r_wx, x as usize, i_w, &mk);
                        }
                    }
                }
                let mut order: Vec<usize> = (0..list.len()).collect();
                order.sort_by_key(|&r| (detours[r], r));
                order.truncate(degree);
                order.iter().map(|&r| list[r]).collect()
            })
        })
        .collect();

    // reverse links among the new vectors: for each, the new ones that kept it, by the rank they gave it, then row
    let mut back: Vec<Vec<(u32, u32)>> = vec![Vec::new(); m];
    for (i, list) in pruned.iter().enumerate() {
        for (p, &v) in list.iter().enumerate() {
            if v as usize >= n {
                back[v as usize - n].push((p as u32, (n + i) as u32));
            }
        }
    }
    let protect = degree / 2;
    let mut out = vec![-1i64; m * degree];
    out.par_chunks_mut(degree).enumerate().for_each(|(i, row)| {
        let mut rev = back[i].clone();
        rev.sort_unstable();
        let fwd = &pruned[i];
        let mut taken: Vec<u32> = Vec::with_capacity(degree);
        for &v in fwd.iter().take(protect) {
            taken.push(v);
        }
        for &(_, v) in &rev {
            if taken.len() == degree {
                break;
            }
            if !taken.contains(&v) {
                taken.push(v);
            }
        }
        for &v in fwd.iter().skip(protect) {
            if taken.len() == degree {
                break;
            }
            if !taken.contains(&v) {
                taken.push(v);
            }
        }
        for (slot, &v) in row.iter_mut().zip(&taken) {
            *slot = v as i64;
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{extend, optimize};

    /// A k-nearest-neighbor graph of random candidates (distinct, none a vector's own row), from `seed`.
    fn random(n: usize, k: usize, seed: u64) -> Vec<i64> {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut out = Vec::with_capacity(n * k);
        for u in 0..n {
            let mut row: Vec<i64> = Vec::with_capacity(k);
            while row.len() < k {
                let v = next() % n;
                if v != u && !row.contains(&(v as i64)) {
                    row.push(v as i64);
                }
            }
            out.extend(row);
        }
        out
    }

    #[test]
    fn a_graph_does_not_depend_on_the_graphs_built_before_it() {
        let (n, k, degree) = (3000, 32, 16);
        let (a, b) = (random(n, k, 1), random(n, k, 2));
        let alone = optimize(&a, n, k, degree).unwrap();
        for _ in 0..5 {
            optimize(&b, n, k, degree).unwrap(); // another graph of as many vectors, on the same threads
            assert_eq!(optimize(&a, n, k, degree).unwrap(), alone);
        }
    }

    #[test]
    fn extended_rows_are_links_and_do_not_depend_on_earlier_calls() {
        let (n, m, k, degree) = (3000, 300, 32, 16);
        let links = optimize(&random(n, k, 3), n, k, degree).unwrap();
        let cand = random(n + m, k, 4)[n * k..].to_vec(); // rows n.. of a random graph over n + m: any row
        let first = extend(&links, n, degree, &cand, m, k).unwrap();
        assert_eq!(first.len(), m * degree);
        for (i, row) in first.chunks(degree).enumerate() {
            let kept: Vec<i64> = row.iter().copied().filter(|&v| v >= 0).collect();
            assert_eq!(kept.len(), degree);
            assert!(
                kept.iter()
                    .all(|&v| v != (n + i) as i64 && v < (n + m) as i64)
            );
            let mut sorted = kept.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), kept.len());
        }
        for _ in 0..3 {
            optimize(&random(n + m, k, 5), n + m, k, degree).unwrap(); // stamps left on the threads
            assert_eq!(extend(&links, n, degree, &cand, m, k).unwrap(), first);
        }
    }
}
