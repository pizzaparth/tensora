//! Python bindings for Tensora, imported as `tensora._core`.

mod convert;
mod random;
mod tensor;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Checks a shape given by the user. Sizes must not be negative.
fn sizes(shape: Vec<isize>) -> PyResult<Vec<usize>> {
    let convert = |n: isize| usize::try_from(n).ok();
    shape
        .iter()
        .map(|&n| convert(n))
        .collect::<Option<_>>()
        .ok_or_else(|| PyValueError::new_err(format!("shape {shape:?} contains a negative size")))
}

#[pymodule]
mod _core {
    use super::*;

    #[pymodule_export]
    use crate::random::PyGenerator;
    #[pymodule_export]
    use crate::tensor::{
        PyTensor, arange, choose, concat, eye, full, is_grad_enabled, set_grad_enabled, tensor,
    };

    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add("__version__", tensora_core::VERSION)
    }
}
