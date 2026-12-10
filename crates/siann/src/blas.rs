//! The matrix multiply that exact L2 and inner-product search rest on, through a BLAS: on macOS, Apple's Accelerate
//! (part of the operating system, which uses the chip's matrix units); elsewhere, with the `openblas` feature,
//! OpenBLAS built single-threaded and linked statically (`build.rs`). Either is called from siann's own threads,
//! each call a share of the work, so that no BLAS thread pool runs, or spins, beside them: one threading model on
//! every platform. Accelerate, which runs threads of its own when called once for a whole multiply, searched exact
//! batches more slowly that way, its multiply and siann's ranking taking turns instead of each thread doing both
//! (`benchmarks/release_compare.py`, `release_compare_2.4.0_mac.txt`). This is the only module of the crate with
//! `unsafe` code: calls into a C library, each behind a safe function that checks every shape and length first.
//! Where no BLAS is linked, `available()` is false and the callers use siann's own kernels.

use super::Result;

#[cfg(any(target_os = "macos", feature = "openblas"))]
#[allow(unsafe_code)]
mod ffi {
    // CBLAS's constants (cblas.h)
    pub const ROW_MAJOR: i32 = 101;
    pub const NO_TRANS: i32 = 111;
    pub const TRANS: i32 = 112;

    #[cfg_attr(target_os = "macos", link(name = "Accelerate", kind = "framework"))]
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );

        #[allow(clippy::too_many_arguments)]
        pub fn cblas_sgemv(
            order: i32,
            trans: i32,
            m: i32,
            n: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            x: *const f32,
            incx: i32,
            beta: f32,
            y: *mut f32,
            incy: i32,
        );
    }
}

/// Whether a BLAS is linked (Accelerate on macOS; OpenBLAS with the `openblas` feature).
pub fn available() -> bool {
    cfg!(any(target_os = "macos", feature = "openblas"))
}

/// Whether the BLAS is called once for a whole multiply, running threads of its own. Always false from 2.4.0: every
/// BLAS, Accelerate too, is called from siann's threads.
#[deprecated(
    since = "2.4.0",
    note = "always false: every BLAS is called from siann's threads"
)]
pub const THREADED: bool = false;

/// `out` (m x n) = `a` (m x d) times `b` (n x d) transposed, all row-major: each query's products with each base
/// vector, as NumPy's `a @ b.T` computes them. Kept for the crate's users; it now runs [`products_threaded`].
#[deprecated(
    since = "2.3.1",
    note = "use products_threaded, or products_in_job inside a rayon job that owns its share of the work"
)]
pub fn products(a: &[f32], b: &[f32], d: usize, out: &mut [f32]) -> Result<()> {
    products_threaded(a, b, d, out)
}

/// [`products_threaded`] in one BLAS call, for a caller already on one of rayon's threads in a job that owns its
/// share of the work (exact search's blocks of the base). A call from anywhere else would run on one thread while
/// the others wait (the coarse step's loss before 2.3.1), so it is an error.
pub fn products_in_job(a: &[f32], b: &[f32], d: usize, out: &mut [f32]) -> Result<()> {
    if rayon::current_thread_index().is_none() {
        return Err("a BLAS call outside rayon's threads: use products_threaded".into());
    }
    multiply(a, b, d, out)
}

/// The one BLAS call, shapes checked; the public functions decide which thread it runs on.
fn multiply(a: &[f32], b: &[f32], d: usize, out: &mut [f32]) -> Result<()> {
    if d == 0 || !a.len().is_multiple_of(d) || !b.len().is_multiple_of(d) {
        return Err("a and b must hold rows of d values".into());
    }
    let (m, n) = (a.len() / d, b.len() / d);
    if out.len() != m * n {
        return Err("out must hold m x n values".into());
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let fits = |v: usize| i32::try_from(v).is_ok();
    if !(fits(m) && fits(n) && fits(d)) {
        return Err("a matrix dimension beyond BLAS's 32-bit sizes".into());
    }
    sgemm_nt(a, b, m, n, d, out)
}

/// Queries each thread takes at least when [`products_threaded`] splits the queries; with fewer, it splits `b`
/// instead. A share of a few queries against all of `b` is a narrow multiply that a BLAS runs far below its speed
/// (the IVF's coarse step at 100 queries over 16 threads, about 6 queries a thread against the centroids), while a
/// share of `b` keeps every query in each call; with many queries a thread, splitting them is the faster.
pub const SPLIT_ROWS_FROM: usize = 32;

/// `out` (m x n) = `a` (m x d) times `b` (n x d) transposed, all row-major: each query's products with each base
/// vector, as NumPy's `a @ b.T` computes them, from any thread, split over rayon's threads: by the rows of `a`
/// where each thread takes at least [`SPLIT_ROWS_FROM`] of them, else by the rows of `b` (one call for a single
/// row of `a`: the matrix-vector product).
pub fn products_threaded(a: &[f32], b: &[f32], d: usize, out: &mut [f32]) -> Result<()> {
    let parts = rayon::current_num_threads();
    if d > 0 && a.len() / d >= SPLIT_ROWS_FROM * parts {
        return products_split(a, b, d, out, parts);
    }
    products_split_b(a, b, d, out, parts)
}

/// The product of [`products_threaded`] in up to `parts` BLAS calls on rayon's threads, each taking a contiguous
/// share of the rows of `a` and of `out` (one call for a single row: the matrix-vector product).
pub fn products_split(a: &[f32], b: &[f32], d: usize, out: &mut [f32], parts: usize) -> Result<()> {
    use rayon::prelude::*;
    if d == 0 || !a.len().is_multiple_of(d) || !b.len().is_multiple_of(d) {
        return Err("a and b must hold rows of d values".into());
    }
    let (m, n) = (a.len() / d, b.len() / d);
    if m < 2 || n == 0 || parts < 2 {
        return multiply(a, b, d, out);
    }
    if out.len() != m * n {
        return Err("out must hold m x n values".into());
    }
    let rows = m.div_ceil(parts);
    out.par_chunks_mut(rows * n)
        .zip(a.par_chunks(rows * d))
        .try_for_each(|(o, part)| multiply(part, b, d, o))
}

/// The product of [`products_threaded`] in up to `parts` BLAS calls on rayon's threads, each taking a contiguous
/// share of the rows of `b`, all of `a`, into a buffer of its own, copied into its columns of `out` (one call for
/// a single row of `a`).
pub fn products_split_b(
    a: &[f32],
    b: &[f32],
    d: usize,
    out: &mut [f32],
    parts: usize,
) -> Result<()> {
    use rayon::prelude::*;
    if d == 0 || !a.len().is_multiple_of(d) || !b.len().is_multiple_of(d) {
        return Err("a and b must hold rows of d values".into());
    }
    let (m, n) = (a.len() / d, b.len() / d);
    if out.len() != m * n {
        return Err("out must hold m x n values".into());
    }
    if m < 2 || n < 2 || parts < 2 {
        return multiply(a, b, d, out);
    }
    let cols = n.div_ceil(parts);
    let shares: Vec<(usize, Vec<f32>)> = b
        .par_chunks(cols * d)
        .enumerate()
        .map(|(i, share)| {
            let mut buf = vec![0.0f32; m * (share.len() / d)];
            multiply(a, share, d, &mut buf).map(|_| (i * cols, buf))
        })
        .collect::<Result<_>>()?;
    for (c0, buf) in shares {
        let w = buf.len() / m;
        for (r, row) in buf.chunks_exact(w).enumerate() {
            out[r * n + c0..r * n + c0 + w].copy_from_slice(row);
        }
    }
    Ok(())
}

#[cfg(any(target_os = "macos", feature = "openblas"))]
#[allow(unsafe_code)]
fn sgemm_nt(a: &[f32], b: &[f32], m: usize, n: usize, d: usize, out: &mut [f32]) -> Result<()> {
    if m == 1 {
        // one query: a matrix-vector product, which BLAS libraries take a faster path for (OpenBLAS's sgemm with
        // one row ran 2.5 times slower than its sgemv on 200,000 x 128)
        // SAFETY: `multiply` checked that b holds n rows of d values, a (one row) d values and out n, and that n
        // and d fit in i32. Row-major, no transpose, lda = d: reads exactly b's n x d elements and a's d, writes
        // exactly out's n; the slices are borrowed for the call, out exclusively, and no pointer outlives it.
        unsafe {
            ffi::cblas_sgemv(
                ffi::ROW_MAJOR,
                ffi::NO_TRANS,
                n as i32,
                d as i32,
                1.0,
                b.as_ptr(),
                d as i32,
                a.as_ptr(),
                1,
                0.0,
                out.as_mut_ptr(),
                1,
            );
        }
        return Ok(());
    }
    // SAFETY: `multiply` checked that a holds m rows of d values, b n rows of d, and out m x n, and that m, n
    // and d fit in i32. Row-major with lda = d, ldb = d (b transposed) and ldc = n reads exactly those elements
    // of a and b and writes exactly those of out; the slices are borrowed for the call, out exclusively, and
    // cblas_sgemm keeps no pointer after it returns. OpenBLAS built with USE_LOCKING=1 may be called from several
    // threads at once.
    unsafe {
        ffi::cblas_sgemm(
            ffi::ROW_MAJOR,
            ffi::NO_TRANS,
            ffi::TRANS,
            m as i32,
            n as i32,
            d as i32,
            1.0,
            a.as_ptr(),
            d as i32,
            b.as_ptr(),
            d as i32,
            0.0,
            out.as_mut_ptr(),
            n as i32,
        );
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", feature = "openblas")))]
fn sgemm_nt(
    _a: &[f32],
    _b: &[f32],
    _m: usize,
    _n: usize,
    _d: usize,
    _out: &mut [f32],
) -> Result<()> {
    Err("no BLAS is linked on this platform".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_match_plain_loops() {
        if !available() {
            return;
        }
        let (m, n, d) = (7, 13, 5);
        let a: Vec<f32> = (0..m * d).map(|i| ((i * 7 % 11) as f32) - 5.0).collect();
        let b: Vec<f32> = (0..n * d).map(|i| ((i * 3 % 13) as f32) * 0.5).collect();
        let mut out = vec![0.0; m * n];
        products_threaded(&a, &b, d, &mut out).unwrap();
        for i in 0..m {
            for j in 0..n {
                let want: f32 = (0..d).map(|t| a[i * d + t] * b[j * d + t]).sum();
                assert!((out[i * n + j] - want).abs() < 1e-4, "{i} {j}");
            }
        }
        // one query: the matrix-vector path
        let mut one = vec![0.0; n];
        products_threaded(&a[..d], &b, d, &mut one).unwrap();
        for j in 0..n {
            let want: f32 = (0..d).map(|t| a[t] * b[j * d + t]).sum();
            assert!((one[j] - want).abs() < 1e-4, "{j}");
        }
        assert!(products_threaded(&a, &b, 4, &mut out).is_err());
        assert!(products_threaded(&a, &b, d, &mut out[..5]).is_err());
        // no BLAS call outside rayon's threads; inside a rayon job, the same products
        let mut job = vec![0.0; m * n];
        assert!(products_in_job(&a, &b, d, &mut job).is_err());
        rayon::scope(|_| products_in_job(&a, &b, d, &mut job)).unwrap();
        assert!(job.iter().zip(&out).all(|(x, y)| (x - y).abs() < 1e-4));
        // split by the rows of a or of b, into as many parts as asked: the same products
        for parts in [1, 2, 3, 8] {
            let (mut by_a, mut by_b) = (vec![0.0; m * n], vec![0.0; m * n]);
            products_split(&a, &b, d, &mut by_a, parts).unwrap();
            products_split_b(&a, &b, d, &mut by_b, parts).unwrap();
            assert!(
                by_a.iter().zip(&out).all(|(x, y)| (x - y).abs() < 1e-4),
                "{parts}"
            );
            assert!(
                by_b.iter().zip(&out).all(|(x, y)| (x - y).abs() < 1e-4),
                "{parts}"
            );
        }
    }
}
