//! The Python `Generator` class.

use std::sync::{Mutex, MutexGuard, PoisonError};

use pyo3::prelude::*;
use tensora_core::{DType, Generator};

use crate::convert::{dtype, raise};
use crate::sizes;
use crate::tensor::PyTensor;

/// Source of random numbers. The same seed always gives the same sequence.
#[pyclass(name = "Generator", module = "tensora", frozen)]
pub struct PyGenerator(Mutex<Generator>);

impl PyGenerator {
    fn lock(&self) -> MutexGuard<'_, Generator> {
        // A panic cannot leave the generator half updated.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[pymethods]
impl PyGenerator {
    #[new]
    fn new(seed: u64) -> PyGenerator {
        PyGenerator(Mutex::new(Generator::new(seed)))
    }

    /// Restarts the sequence from a seed.
    fn seed(&self, seed: u64) {
        *self.lock() = Generator::new(seed);
    }

    /// Four integers that describe the exact position in the sequence.
    fn get_state(&self) -> (u64, u64, u64, u64) {
        self.lock().state().into()
    }

    fn set_state(&self, state: [u64; 4]) -> PyResult<()> {
        *self.lock() = Generator::from_state(state).map_err(raise)?;
        Ok(())
    }

    /// Uniform values from `low` up to, but not including, `high`.
    #[pyo3(signature = (shape, low=0.0, high=1.0, dtype="float32"))]
    fn uniform(&self, shape: Vec<isize>, low: f64, high: f64, dtype: &str) -> PyResult<PyTensor> {
        let dtype = self::dtype(Some(dtype), DType::F32)?;
        self.lock().uniform(&sizes(shape)?, low, high, dtype).map(PyTensor::from).map_err(raise)
    }

    /// Normally distributed values.
    #[pyo3(signature = (shape, mean=0.0, std=1.0, dtype="float32"))]
    fn normal(&self, shape: Vec<isize>, mean: f64, std: f64, dtype: &str) -> PyResult<PyTensor> {
        let dtype = self::dtype(Some(dtype), DType::F32)?;
        self.lock().normal(&sizes(shape)?, mean, std, dtype).map(PyTensor::from).map_err(raise)
    }

    /// The numbers 0 to n - 1 in random order.
    fn permutation(&self, n: usize) -> PyResult<PyTensor> {
        self.lock().permutation(n).map(PyTensor::from).map_err(raise)
    }
}
