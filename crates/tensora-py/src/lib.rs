//! Python bindings for Tensora, imported as `tensora._core`.

use pyo3::prelude::*;

#[pymodule]
mod _core {
    use super::*;

    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add("__version__", tensora_core::VERSION)
    }
}
