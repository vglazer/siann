//! The vectors an index searches: owned by the index (as when [`crate::Index::load`] reads a file), or lent by
//! its caller for as long as the index lives, so that they are not held twice. The Python package lends the
//! NumPy array it keeps rather than copying it into the engine.

use std::ops::Deref;
use std::sync::Arc;

/// Rows of vectors, `d` values each, row-major, that do not change while an index holds them.
pub trait Vectors: Send + Sync {
    fn values(&self) -> &[f32];
}

impl Vectors for Vec<f32> {
    fn values(&self) -> &[f32] {
        self
    }
}

/// The vectors, shared by the parts of an index that read them in place (exact search, the graph's float32
/// rows): cloning shares them, and they read as a slice.
#[derive(Clone)]
pub struct Shared(Arc<dyn Vectors>);

impl Shared {
    pub fn new(v: Arc<dyn Vectors>) -> Shared {
        Shared(v)
    }
}

impl From<Vec<f32>> for Shared {
    fn from(v: Vec<f32>) -> Shared {
        Shared(Arc::new(v))
    }
}

impl Deref for Shared {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        self.0.values()
    }
}
