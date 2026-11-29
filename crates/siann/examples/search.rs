//! Loads an index the siann Python package saved and searches it with its own first vectors as queries:
//!
//! ```sh
//! python -c "import siann, numpy as np; x = np.random.default_rng(0).standard_normal((20000, 32), np.float32); siann.Index(x, 'cosine', recall=0.95).save('demo.siann')"
//! cargo run --release --example search -- demo.siann
//! ```

use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: search <index file>")?;
    let t = Instant::now();
    let index = siann::Index::load(&path)?;
    println!(
        "{path}: {} vectors of {} dimensions, metric {}, {}{}{}, loaded in {:.2} s",
        index.len(),
        index.dim(),
        index.metric(),
        index.kind(),
        index
            .nprobe()
            .map_or(String::new(), |p| format!(", nprobe {p}")),
        index
            .ef()
            .map_or(String::new(), |e| format!(", a graph searched with ef {e}")),
        t.elapsed().as_secs_f64()
    );
    // five queries, row by row
    let d = index.dim();
    let queries: Vec<f32> = (0..5 * d)
        .map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0)
        .collect();
    let t = Instant::now();
    let found = index.search(&queries, 10)?;
    println!("5 queries in {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
    for (q, (ids, scores)) in found
        .ids
        .chunks(found.k)
        .zip(found.scores.chunks(found.k))
        .enumerate()
    {
        println!("query {q}: ids {:?}", ids);
        println!(
            "         scores {:?}",
            scores
                .iter()
                .map(|s| (s * 1000.0).round() / 1000.0)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}
