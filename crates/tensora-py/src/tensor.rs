//! The Python `Tensor` class.

use pyo3::basic::CompareOp as PyCompare;
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyEllipsis, PyIterator, PyList, PySlice, PyTuple};
use tensora_core::{CompareOp, Error, Result as CoreResult, Tensor, Var, Windows};

use crate::convert::{axes, dtype, from_python, raise, scalar, scalar_to_py, to_numpy, varargs};

/// An array of numbers with any number of axes.
///
/// Operators work element by element and broadcast. Slices and transposes are
/// views. If `requires_grad` is set, `backward` can collect a gradient here.
#[pyclass(name = "Tensor", module = "tensora", frozen, subclass)]
#[derive(Clone)]
pub struct PyTensor(pub Var);

impl From<Tensor> for PyTensor {
    fn from(tensor: Tensor) -> PyTensor {
        PyTensor(tensor.into())
    }
}

fn wrap(result: CoreResult<Var>) -> PyResult<PyTensor> {
    result.map(PyTensor).map_err(raise)
}

/// `wrap` for new tensors, which have no history.
fn create(result: CoreResult<Tensor>) -> PyResult<PyTensor> {
    result.map(PyTensor::from).map_err(raise)
}

type GraphNode = (u64, &'static str, Vec<usize>, &'static str, bool, Vec<u64>);
type BinaryFn = fn(&Var, &Var) -> CoreResult<Var>;

impl PyTensor {
    /// Reads the other side of an operator. A Python number takes our dtype.
    fn operand(&self, value: &Bound<'_, PyAny>) -> PyResult<Option<Var>> {
        if let Ok(tensor) = value.cast::<PyTensor>() {
            return Ok(Some(tensor.get().0.clone()));
        }
        let Some(number) = scalar(value)? else {
            return Ok(None);
        };
        Tensor::scalar(number, self.0.dtype()).map(|t| Some(t.into())).map_err(raise)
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
fn index(tensor: &Var, key: &Bound<'_, PyAny>) -> PyResult<Var> {
    let items = match key.cast::<PyTuple>() {
        Ok(tuple) => tuple.iter().collect(),
        Err(_) => vec![key.clone()],
    };
    let is_dots = |item: &Bound<'_, PyAny>| item.is_instance_of::<PyEllipsis>();
    let ndim = tensor.shape().len();
    let used = items.iter().filter(|i| !is_dots(i) && !i.is_none()).count();
    if items.iter().filter(|i| is_dots(i)).count() > 1 {
        return Err(PyIndexError::new_err("an index can contain only one '...'"));
    }
    if used > ndim {
        return Err(PyIndexError::new_err(format!(
            "too many indices: got {used} for a tensor with {ndim} dimensions"
        )));
    }
    let mut out = tensor.clone();
    let mut axis = 0isize;
    for item in &items {
        if is_dots(item) {
            axis += (ndim - used) as isize;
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
    #[new]
    #[pyo3(signature = (data, dtype=None, requires_grad=false))]
    fn new(data: &Bound<'_, PyAny>, dtype: Option<&str>, requires_grad: bool) -> PyResult<Self> {
        tensor(data, dtype, requires_grad)
    }

    /// Makes NumPy arrays leave `array + tensor` to this class.
    #[classattr]
    fn __array_ufunc__() -> Option<bool> {
        None
    }

    /// Size along each axis.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.shape())
    }

    /// Steps between neighbours along each axis, counted in elements.
    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.value().strides())
    }

    /// Name of the element type, such as "float32".
    #[getter]
    fn dtype(&self) -> &'static str {
        self.0.dtype().name()
    }

    /// Where the values are kept. Always "cpu" for now.
    #[getter]
    fn device(&self) -> String {
        self.0.value().device().to_string()
    }

    /// Number of axes.
    #[getter]
    fn ndim(&self) -> usize {
        self.0.shape().len()
    }

    /// Number of elements.
    #[getter]
    fn numel(&self) -> usize {
        self.0.value().numel()
    }

    /// Transposed matrix, as a view.
    #[getter(T)]
    fn matrix_transpose(&self) -> PyResult<PyTensor> {
        if self.0.shape().len() != 2 {
            return Err(raise(Error::Shape(format!(
                "T: expected a matrix, got shape {:?}. Use permute instead",
                self.0.shape()
            ))));
        }
        self.transpose(0, 1)
    }

    /// True if `backward` should collect a gradient for this tensor.
    #[getter]
    fn get_requires_grad(&self) -> bool {
        self.0.requires_grad()
    }

    #[setter]
    fn set_requires_grad(&self, on: bool) -> PyResult<()> {
        self.0.set_requires_grad(on).map_err(raise)
    }

    /// True if the tensor was created directly, not by a recorded operation.
    #[getter]
    fn is_leaf(&self) -> bool {
        self.0.is_leaf()
    }

    /// Gradient collected by `backward`, or None.
    #[getter]
    fn get_grad(&self) -> Option<PyTensor> {
        self.0.grad().map(PyTensor::from)
    }

    #[setter]
    fn set_grad(&self, grad: Option<Bound<'_, PyTensor>>) -> PyResult<()> {
        self.0.set_grad(grad.map(|g| g.get().0.value())).map_err(raise)
    }

    /// Adds the gradient of this tensor to every leaf that requires one.
    #[pyo3(signature = (gradient=None, retain_graph=false))]
    fn backward(
        &self,
        py: Python<'_>,
        gradient: Option<&Bound<'_, PyTensor>>,
        retain_graph: bool,
    ) -> PyResult<()> {
        let seed = gradient.map(|g| g.get().0.value());
        py.detach(|| self.0.backward(seed, retain_graph)).map_err(raise)
    }

    /// The same values without their history.
    fn detach(&self) -> PyTensor {
        PyTensor(self.0.detach())
    }

    /// Replaces the values of a leaf without recording the change.
    fn assign(&self, value: &Bound<'_, PyTensor>) -> PyResult<()> {
        self.0.assign(value.get().0.value()).map_err(raise)
    }

    /// Nodes behind this tensor, oldest first, as
    /// (id, operation, shape, dtype, requires_grad, parent ids).
    fn _graph(&self) -> Vec<GraphNode> {
        let describe = |n: tensora_core::NodeInfo| {
            (n.id, n.op, n.shape, n.dtype.name(), n.requires_grad, n.parents)
        };
        self.0.graph().into_iter().map(describe).collect()
    }

    #[getter]
    fn _id(&self) -> u64 {
        self.0.id()
    }

    /// The only value of a tensor with one element, as a Python number.
    fn item<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        scalar_to_py(py, self.0.value().item().map_err(raise)?)
    }

    /// Copy of the values as a NumPy array.
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy(py, &self.0.value())
    }

    /// Copy of the values as nested Python lists.
    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_numpy(py, &self.0.value())?.call_method0("tolist")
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
        let array = to_numpy(py, &self.0.value())?;
        dtype.map_or(Ok(array.clone()), |dtype| array.call_method1("astype", (dtype,)))
    }

    /// Converts the elements to another dtype.
    fn to(&self, dtype: &str) -> PyResult<PyTensor> {
        wrap(self.0.to_dtype(crate::convert::dtype(Some(dtype), self.0.dtype())?))
    }

    /// The same elements in another shape. One size may be -1.
    #[pyo3(signature = (*shape))]
    fn reshape(&self, shape: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        wrap(self.0.reshape(&varargs(shape)?))
    }

    /// Axes in another order, as a view.
    #[pyo3(signature = (*axes))]
    fn permute(&self, axes: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        wrap(self.0.permute(&varargs(axes)?))
    }

    /// Swaps two axes, as a view.
    fn transpose(&self, a: isize, b: isize) -> PyResult<PyTensor> {
        wrap(self.0.transpose(a, b))
    }

    /// Repeats axes of size 1 to fill a larger shape, as a view.
    #[pyo3(signature = (*shape))]
    fn broadcast_to(&self, shape: &Bound<'_, PyTuple>) -> PyResult<PyTensor> {
        wrap(self.0.broadcast_to(&crate::sizes(varargs(shape)?)?))
    }

    /// Adds an axis of size 1.
    fn unsqueeze(&self, axis: isize) -> PyResult<PyTensor> {
        wrap(self.0.unsqueeze(axis))
    }

    /// Removes an axis of size 1.
    fn squeeze(&self, axis: isize) -> PyResult<PyTensor> {
        wrap(self.0.squeeze(axis))
    }

    /// Main diagonal of a matrix, as a view.
    fn diagonal(&self) -> PyResult<PyTensor> {
        wrap(self.0.diagonal())
    }

    /// Picks positions along an axis. `indices` has dtype int64.
    fn index_select(&self, axis: isize, indices: &Bound<'_, PyTensor>) -> PyResult<PyTensor> {
        wrap(self.0.index_select(axis, &indices.get().0.value()))
    }

    /// True if both tensors look at the same memory.
    fn shares_storage(&self, other: &Bound<'_, PyTensor>) -> bool {
        self.0.value().shares_storage(&other.get().0.value())
    }

    /// Absolute value of each element.
    fn abs(&self) -> PyResult<PyTensor> {
        wrap(self.0.abs())
    }

    /// e to the power of each element.
    fn exp(&self) -> PyResult<PyTensor> {
        wrap(self.0.exp())
    }

    /// Natural logarithm of each element.
    fn log(&self) -> PyResult<PyTensor> {
        wrap(self.0.log())
    }

    /// Square root of each element.
    fn sqrt(&self) -> PyResult<PyTensor> {
        wrap(self.0.sqrt())
    }

    /// Sine of each element, in radians.
    fn sin(&self) -> PyResult<PyTensor> {
        wrap(self.0.sin())
    }

    /// Cosine of each element, in radians.
    fn cos(&self) -> PyResult<PyTensor> {
        wrap(self.0.cos())
    }

    /// Hyperbolic tangent of each element.
    fn tanh(&self) -> PyResult<PyTensor> {
        wrap(self.0.tanh())
    }

    /// Error function.
    fn erf(&self) -> PyResult<PyTensor> {
        wrap(self.0.erf())
    }

    /// Each element, or 0 where it is negative.
    fn relu(&self) -> PyResult<PyTensor> {
        wrap(self.0.relu())
    }

    /// 1 / (1 + exp(-x)) for each element.
    fn sigmoid(&self) -> PyResult<PyTensor> {
        wrap(self.0.sigmoid())
    }

    /// log(1 + exp(x)), without overflow for large inputs.
    fn softplus(&self) -> PyResult<PyTensor> {
        wrap(self.0.softplus())
    }

    /// Logarithm of the softmax along an axis.
    fn log_softmax(&self, axis: isize) -> PyResult<PyTensor> {
        wrap(self.0.log_softmax(axis))
    }

    /// Positive values that sum to 1 along an axis.
    fn softmax(&self, axis: isize) -> PyResult<PyTensor> {
        wrap(self.0.log_softmax(axis).and_then(|x| x.exp()))
    }

    /// Sum over an axis, several axes, or everything.
    #[pyo3(signature = (axis=None, keepdim=false))]
    fn sum(&self, axis: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
        wrap(self.0.sum(axes(axis)?.as_deref(), keepdim))
    }

    /// Mean over an axis, several axes, or everything.
    #[pyo3(signature = (axis=None, keepdim=false))]
    fn mean(&self, axis: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
        wrap(self.0.mean(axes(axis)?.as_deref(), keepdim))
    }

    /// Smallest element over an axis, several axes, or everything.
    #[pyo3(signature = (axis=None, keepdim=false))]
    fn min(&self, axis: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
        wrap(self.0.min(axes(axis)?.as_deref(), keepdim))
    }

    /// Largest element over an axis, several axes, or everything.
    #[pyo3(signature = (axis=None, keepdim=false))]
    fn max(&self, axis: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<PyTensor> {
        wrap(self.0.max(axes(axis)?.as_deref(), keepdim))
    }

    /// Sliding windows of images shaped (n, channels, height, width), as
    /// (n, windows, channels * kernel height * kernel width).
    fn unfold(
        &self,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> PyResult<PyTensor> {
        wrap(self.0.unfold(&Windows { kernel, stride, padding }))
    }

    /// Position of the largest element along an axis.
    fn argmax(&self, axis: isize) -> PyResult<PyTensor> {
        wrap(self.0.argmax(axis))
    }

    /// Matrix product, the same as `self @ other`. Extra axes are batches.
    fn matmul(&self, other: &Bound<'_, PyTensor>) -> PyResult<PyTensor> {
        wrap(self.0.matmul(&other.get().0))
    }

    /// Inner product of two vectors.
    fn dot(&self, other: &Bound<'_, PyTensor>) -> PyResult<PyTensor> {
        wrap(self.0.dot(&other.get().0))
    }

    /// Square root of the sum of squares.
    fn norm(&self) -> PyResult<PyTensor> {
        wrap(self.0.norm())
    }

    /// Sum of the main diagonal.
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
        self.operator(other, Var::add, false)
    }

    fn __radd__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Var::add, true)
    }

    fn __sub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Var::sub, false)
    }

    fn __rsub__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Var::sub, true)
    }

    fn __mul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Var::mul, false)
    }

    fn __rmul__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Var::mul, true)
    }

    fn __truediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Var::div, false)
    }

    fn __rtruediv__<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Var::div, true)
    }

    fn __pow__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err("pow: a modulus is not supported"));
        }
        self.operator(other, Var::pow, false)
    }

    fn __rpow__<'py>(
        &self,
        other: &Bound<'py, PyAny>,
        _modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.operator(other, Var::pow, true)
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
            .call_method("array2string", (to_numpy(py, &self.0.value())?,), Some(&options))?
            .extract()?;
        let grad = if self.0.requires_grad() { ", requires_grad=True" } else { "" };
        Ok(format!("tensor({text}, dtype={}{grad})", self.0.dtype()))
    }
}

/// Creates a tensor from numbers, nested lists or a NumPy array.
#[pyfunction]
#[pyo3(signature = (data, dtype=None, requires_grad=false))]
pub fn tensor(
    data: &Bound<'_, PyAny>,
    dtype: Option<&str>,
    requires_grad: bool,
) -> PyResult<PyTensor> {
    let value = if let Ok(tensor) = data.cast::<PyTensor>() {
        let value = tensor.get().0.value();
        value.to_dtype(crate::convert::dtype(dtype, value.dtype())?).map_err(raise)?
    } else {
        from_python(data, dtype)?
    };
    let out = PyTensor::from(value);
    out.0.set_requires_grad(requires_grad).map_err(raise)?;
    Ok(out)
}

/// Takes `a` where the condition is true and `b` elsewhere.
#[pyfunction]
#[pyo3(name = "where")]
pub fn choose(
    condition: &Bound<'_, PyTensor>,
    a: &Bound<'_, PyTensor>,
    b: &Bound<'_, PyTensor>,
) -> PyResult<PyTensor> {
    wrap(Var::choose(&condition.get().0, &a.get().0, &b.get().0))
}

/// Joins tensors along an existing axis.
#[pyfunction]
#[pyo3(signature = (tensors, axis=0))]
pub fn concat(tensors: Vec<Bound<'_, PyTensor>>, axis: isize) -> PyResult<PyTensor> {
    let parts = tensors.iter().map(|t| t.get().0.clone()).collect::<Vec<_>>();
    wrap(Var::concat(&parts, axis))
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
    create(Tensor::full(&crate::sizes(shape)?, number, dtype))
}

#[pyfunction]
pub fn arange(start: f64, stop: f64, step: f64, dtype: &str) -> PyResult<PyTensor> {
    let dtype = self::dtype(Some(dtype), tensora_core::DType::I64)?;
    create(Tensor::arange(start, stop, step, dtype))
}

#[pyfunction]
#[pyo3(signature = (n, dtype="float32"))]
pub fn eye(n: usize, dtype: &str) -> PyResult<PyTensor> {
    create(Tensor::eye(n, self::dtype(Some(dtype), tensora_core::DType::F32)?))
}

/// True if operations on this thread are being recorded.
#[pyfunction]
pub fn is_grad_enabled() -> bool {
    tensora_core::is_recording()
}

/// Turns recording on or off for this thread and returns the old setting.
#[pyfunction]
pub fn set_grad_enabled(on: bool) -> bool {
    tensora_core::set_recording(on)
}
