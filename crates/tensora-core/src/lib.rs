//! Tensor and automatic differentiation engine behind Tensora.
//!
//! This crate knows nothing about Python. The bindings live in `tensora-py`.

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
