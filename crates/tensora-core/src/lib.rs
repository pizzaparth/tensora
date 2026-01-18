//! Tensor and automatic differentiation engine behind Tensora.
//!
//! This crate knows nothing about Python. The bindings live in `tensora-py`.

mod dtype;
mod error;
mod layout;

pub use dtype::{DType, Element, Scalar, Storage};
pub use error::{Error, Result};

/// Version of the engine, shared by every crate in the workspace.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_has_three_parts() {
        assert_eq!(VERSION.split('.').count(), 3);
    }
}
