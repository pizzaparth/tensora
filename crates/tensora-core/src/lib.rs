//! Tensor and automatic differentiation engine behind Tensora.
//!
//! This crate knows nothing about Python. The bindings live in `tensora-py`.

mod autograd;
mod backend;
mod cpu;
mod dtype;
mod error;
mod gemm;
mod layout;
mod linalg;
mod ops;
mod random;
mod tensor;

pub use autograd::{NodeInfo, Var, is_recording, set_recording};
pub use backend::{CompareOp, Device, Windows};
pub use dtype::{DType, Element, Scalar, Storage};
pub use error::{Error, Result};
pub use random::Generator;
pub use tensor::Tensor;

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
