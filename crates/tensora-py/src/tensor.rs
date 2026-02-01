//! The Python `Tensor` class.

use pyo3::basic::CompareOp as PyCompare;
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyEllipsis, PyIterator, PyList, PySlice, PyTuple};
use tensora_core::{CompareOp, Error, Result as CoreResult, Tensor};

use crate::convert::{axes, dtype, from_python, raise, scalar, scalar_to_py, to_numpy, varargs};

#[pyclass(name = "Tensor", module = "tensora", frozen)]
#[derive(Clone)]
pub struct PyTensor(pub Tensor);

fn wrap(result: CoreResult<Tensor>) -> PyResult<PyTensor> {
    result.map(PyTensor).map_err(raise)
}

type BinaryFn = fn(&Tensor, &Tensor) -> CoreResult<Tensor>;

impl PyTensor {
    /// Reads the other side of an operator. A Python number takes our dtype.
    fn operand(&self, value: &Bound<'_, PyAny>) -> PyResult<Option<Tensor>> {
        if let Ok(tensor) = value.cast::<PyTensor>() {
            return Ok(Some(tensor.get().0.clone()));
        }
        let Some(number) = scalar(value)? else {
            return Ok(None);
        };
        Tensor::scalar(number, self.0.dtype()).map(Some).map_err(raise)
    }

    /// Runs `f(self, other)`, or `f(other, self)` for reflected operators.
    fn operator<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        f: BinaryFn,
        reflected: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = other.py();
        let Some(other) = self.operand(other)? else {
            return Ok(py.NotImplemented().into_bound(py));
        };
        let out = if reflected { f(&other, &self.0) } else { f(&self.0, &other) };
        Ok(Bound::new(py, wrap(out)?)?.into_any())
    }
}

/// Applies one Python index expression, such as `t[1, ..., ::2]`.
fn index(tensor: &Tensor, key: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    let items = match key.cast::<PyTuple>() {
        Ok(tuple) => tuple.iter().collect(),
        Err(_) => vec![key.clone()],
    };
    let is_dots = |item: &Bound<'_, PyAny>| item.is_instance_of::<PyEllipsis>();
    let used = items.iter().filter(|i| !is_dots(i) && !i.is_none()).count();
    if items.iter().filter(|i| is_dots(i)).count() > 1 {
        return Err(PyIndexError::new_err("an index can contain only one '...'"));
    }
    if used > tensor.ndim() {
        return Err(PyIndexError::new_err(format!(
            "too many indices: got {used} for a tensor with {} dimensions",
            tensor.ndim()
        )));
    }
    let mut out = tensor.clone();
    let mut axis = 0isize;
    for item in &items {
        if is_dots(item) {
            axis += (tensor.ndim() - used) as isize;
        } else if item.is_none() {
            out = out.unsqueeze(axis).map_err(raise)?;
            axis += 1;
        } else if let Ok(slice) = item.cast::<PySlice>() {
            let range = slice.indices(out.shape()[axis as usize] as isize)?;
            // An empty slice may start past the end, which is fine.
            let start = range.start.max(0) as usize;
            out = out.slice(axis, start, range.slicelength, range.step).map_err(raise)?;
            axis += 1;
        } else if let Some(tensora_core::Scalar::Int(i)) = scalar(item)? {
            out = out.select(axis, i as isize).map_err(raise)?;
        } else {
            return Err(PyTypeError::new_err(format!(
                "cannot index with {}: use ints, slices, None or '...', or call index_select",
                item.get_type().name()?
            )));
        }
    }
    Ok(out)
}

#[pymethods]
impl PyTensor {
    /// Makes NumPy arrays leave `array + tensor` to this class.
    #[classattr]
    fn __array_ufunc__() -> Option<bool> {
        None
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.shape())
    }

    /// Steps between neighbours along each axis, counted in elements.
    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.strides())
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.0.dtype().name()
    }

    #[getter]
    fn device(&self) -> String {
        self.0.device().to_string()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.0.ndim()
    }

    #[getter]
    fn numel(&self) -> usize {
        self.0.numel()
    }

    /// Transposed matrix, as a view.
    #[getter(T)]
    fn matrix_transpose(&self) -> PyResult<PyTensor> {
        if self.0.ndim() != 2 {
            return Err(raise(Error::Shape(format!(
                "T: expected a matrix, got shape {:?}. Use permute instead",
                self.0.shape()
            ))));
        }
        self.transpose(0, 1)
    }

    /// The only value of a tensor with one element, as a Python number.
    fn item<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        scalar_to_py(py, self.0.item().map_err(raise)?)
    }

    /// Copy of the values as a NumPy array.
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy(py, &self.0)
    }

    /// Copy of the values as nested Python lists.
    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy(py, &self.0)?.call_method0("tolist")
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if copy == Some(false) {
            return Err(raise(Error::Value("a tensor is always copied into an array".into())));
        }
        let array = to_numpy(py, &self.0)?;
        dtype.map_or(Ok(array.clone()), |dtype| array.call_method1("astype", (dtype,)))
    }

    /// Converts the elements to another dtype.
    fn to(&self, dtype: &str) -> PyResult<PyTensor> {
        wrap(self.0.to_dtype(crate::convert::dtype(Some(dtype), self.0.dtype())?))
    }

    #[pyo3(signature = (*shape))]
    fn reshape(&self, shape: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        wrap(self.0.reshape(&varargs(shape)?))
    }

    #[pyo3(signature = (*axes))]
    fn permute(&self, axes: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        wrap(self.0.permute(&varargs(axes)?))
    }

    fn transpose(&self, a: isize, b: isize) -> PyResult<PyTensor> {
        wrap(self.0.transpose(a, b))
    }

    #[pyo3(signature = (*shape))]
    fn broadcast_to(&self, shape: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        wrap(self.0.broadcast_to(&crate::sizes(varargs(shape)?)?))
    }

    fn unsqueeze(&self, axis: isize) -> PyResult<PyTensor> {
        wrap(self.0.unsqueeze(axis))
    }

    fn squeeze(&self, axis: isize) -> PyResult<PyTensor> {
        wrap(self.0.squeeze(axis))
    }

    fn diagonal(&self) -> PyResult<PyTensor> {
        wrap(self.0.diagonal())
    }

    fn index_select(&self, axis: isize, indices: &Bound<'_, PyTensor>) -> PyResult<PyTensor> {
        wrap(self.0.index_select(axis, &indices.get().0))
    }

    /// True if both tensors look at the same memory.
    fn shares_storage(&self, other: &Bound<'_, PyTensor>) -> bool {
        self.0.shares_storage(&other.get().0)
    }

    fn abs(&self) -> PyResult<PyTensor> {
        wrap(self.0.abs())
    }

    fn exp(&self) -> PyResult<PyTensor> {
        wrap(self.0.exp())
    }

    fn log(&self) -> PyResult<PyTensor> {
        wrap(self.0.log())
    }

    fn sqrt(&self) -> PyResult<PyTensor> {
        wrap(self.0.sqrt())
    }

    fn sin(&self) -> PyResult<PyTensor> {
        wrap(self.0.sin())
    }

    fn cos(&self) -> PyResult<PyTensor> {
        wrap(self.0.cos())
    }

    fn tanh(&self) -> PyResult<PyTensor> {
        wrap(self.0.tanh())
    }

    #[pyo3(signature = (axis=None, keepdim=false))]
    fn sum(&self, axis: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
        wrap(self.0.sum(axes(axis)?.as_deref(), keepdim))
    }

    #[pyo3(signature = (axis=None, keepdim=false))]
    fn mean(&self, axis: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
        wrap(self.0.mean(axes(axis)?.as_deref(), keepdim))
    }

    #[pyo3(signature = (axis=None, keepdim=false))]
    fn min(&self, axis: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
        wrap(self.0.min(axes(axis)?.as_deref(), keepdim))
    }

    #[pyo3(signature = (axis=None, keepdim=false))]
    fn max(&self, axis: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
        wrap(self.0.max(axes(axis)?.as_deref(), keepdim))
    }

    fn matmul(&self, other: &Bound<'_, PyTensor>) -> PyResult<PyTensor> {
        wrap(self.0.matmul(&other.get().0))
    }

    fn dot(&self, other: &Bound<'_, PyTensor>) -> PyResult<PyTensor> {
        wrap(self.0.dot(&other.get().0))
    }

    fn norm(&self) -> PyResult<PyTensor> {
        wrap(self.0.norm())
    }

    fn trace(&self) -> PyResult<PyTensor> {
        wrap(self.0.trace())
    }

    /// Solves `self @ x = b`.
    fn solve(&self, b: &Bound<'_, PyTensor>) -> PyResult<PyTensor> {
        wrap(self.0.solve(&b.get().0))
    }

    fn __neg__(&self) -> PyResult<PyTensor> {
        wrap(self.0.neg())
    }

    fn __abs__(&self) -> PyResult<PyTensor> {
        self.abs()
    }

    fn __add__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::add, false)
    }

    fn __radd__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::add, true)
    }

    fn __sub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::sub, false)
    }

    fn __rsub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::sub, true)
    }

    fn __mul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::mul, false)
    }

    fn __rmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::mul, true)
    }

    fn __truediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::div, false)
    }

    fn __rtruediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::div, true)
    }

    fn __pow__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err("pow: a modulus is not supported"));
        }
        self.operator(other, Tensor::pow, false)
    }

    fn __rpow__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        _modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Tensor::pow, true)
    }

    fn __matmul__(&self, other: &Bound<'_, PyTensor>) -> PyResult<PyTensor> {
        self.matmul(other)
    }

    /// Compares element by element, unlike most Python objects.
    fn __richcmp__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        op: PyCompare,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.operator(
            other,
            match op {
                PyCompare::Eq => |a, b| a.compare(CompareOp::Eq, b),
                PyCompare::Ne => |a, b| a.compare(CompareOp::Ne, b),
                PyCompare::Lt => |a, b| a.compare(CompareOp::Lt, b),
                PyCompare::Le => |a, b| a.compare(CompareOp::Le, b),
                PyCompare::Gt => |a, b| a.compare(CompareOp::Gt, b),
                PyCompare::Ge => |a, b| a.compare(CompareOp::Ge, b),
            },
            false,
        )
    }

    /// Hashes by identity, because `==` compares elements.
    fn __hash__(slf: &Bound<'_, Self>) -> isize {
        (slf.as_ptr() as isize) >> 4
    }

    fn __bool__(&self, py: Python<'_>) -> PyResult<bool> {
        self.item(py)?.is_truthy()
    }

    fn __len__(&self) -> PyResult<usize> {
        let first = self.0.shape().first().copied();
        first.ok_or_else(|| PyTypeError::new_err("a tensor without axes has no length"))
    }

    /// Goes over the first axis.
    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let rows = (0..self.__len__()? as isize)
            .map(|i| wrap(self.0.select(0, i)))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, rows)?.try_iter()
    }

    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<PyTensor> {
        index(&self.0, key).map(PyTensor)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let options = PyDict::new(py);
        options.set_item("separator", ", ")?;
        options.set_item("prefix", "tensor(")?;
        let text: String = py
            .import("numpy")?
            .call_method("array2string", (to_numpy(py, &self.0)?,), Some(&options))?
            .extract()?;
        Ok(format!("tensor({text}, dtype={})", self.0.dtype()))
    }
}

/// Creates a tensor from numbers, nested lists or a NumPy array.
#[pyfunction]
#[pyo3(signature = (data, dtype=None))]
pub fn tensor(data: &Bound<'_, PyAny>, dtype: Option<&str>) -> PyResult<PyTensor> {
    if let Ok(tensor) = data.cast::<PyTensor>() {
        let tensor = &tensor.get().0;
        return wrap(tensor.to_dtype(crate::convert::dtype(dtype, tensor.dtype())?));
    }
    from_python(data, dtype).map(PyTensor)
}

/// Takes `a` where the condition is true and `b` elsewhere.
#[pyfunction]
#[pyo3(name = "where")]
pub fn choose(
    condition: &Bound<'_, PyTensor>,
    a: &Bound<'_, PyTensor>,
    b: &Bound<'_, PyTensor>,
) -> PyResult<PyTensor> {
    wrap(Tensor::choose(&condition.get().0, &a.get().0, &b.get().0))
}

#[pyfunction]
#[pyo3(signature = (shape, value, dtype=None))]
pub fn full(
    shape: Vec<isize>,
    value: &Bound<'_, PyAny>,
    dtype: Option<&str>,
) -> PyResult<PyTensor> {
    let number = scalar(value)?
        .ok_or_else(|| PyTypeError::new_err("full: the value must be a bool, int or float"))?;
    let default = match number {
        tensora_core::Scalar::Float(_) => tensora_core::DType::F32,
        tensora_core::Scalar::Int(_) => tensora_core::DType::I64,
        tensora_core::Scalar::Bool(_) => tensora_core::DType::Bool,
    };
    let dtype = crate::convert::dtype(dtype, default)?;
    wrap(Tensor::full(&crate::sizes(shape)?, number, dtype))
}

#[pyfunction]
pub fn arange(start: f64, stop: f64, step: f64, dtype: &str) -> PyResult<PyTensor> {
    let dtype = self::dtype(Some(dtype), tensora_core::DType::I64)?;
    wrap(Tensor::arange(start, stop, step, dtype))
}

#[pyfunction]
#[pyo3(signature = (n, dtype="float32"))]
pub fn eye(n: usize, dtype: &str) -> PyResult<PyTensor> {
    wrap(Tensor::eye(n, self::dtype(Some(dtype), tensora_core::DType::F32)?))
}
