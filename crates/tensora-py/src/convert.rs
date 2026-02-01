//! Conversions between Python values and engine types.

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyList, PyTuple};
use tensora_core::{DType, Error, Scalar, Storage, Tensor};

pub fn raise(error: Error) -> PyErr {
    let message = error.to_string();
    match error {
        Error::Shape(_) | Error::Value(_) => PyValueError::new_err(message),
        Error::DType(_) => PyTypeError::new_err(message),
        Error::Index(_) => PyIndexError::new_err(message),
    }
}

/// Reads a dtype name such as "float32".
pub fn dtype(name: Option<&str>, default: DType) -> PyResult<DType> {
    name.map_or(Ok(default), |name| DType::from_name(name).map_err(raise))
}

/// Reads a Python bool, int or float. Returns `None` for anything else.
pub fn scalar(value: &Bound<'_, PyAny>) -> PyResult<Option<Scalar>> {
    // bool is a subclass of int in Python, so it is tested first.
    if let Ok(v) = value.cast::<PyBool>() {
        return Ok(Some(Scalar::Bool(v.is_true())));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Some(Scalar::Int(value.extract()?)));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Some(Scalar::Float(value.extract()?)));
    }
    Ok(None)
}

pub fn scalar_to_py(py: Python<'_>, value: Scalar) -> PyResult<Bound<'_, PyAny>> {
    Ok(match value {
        Scalar::Float(v) => v.into_pyobject(py)?.into_any(),
        Scalar::Int(v) => v.into_pyobject(py)?.into_any(),
        Scalar::Bool(v) => v.into_pyobject(py)?.to_owned().into_any(),
    })
}

/// Reads one int or a sequence of ints, as in `sum(0)` and `sum((0, 1))`.
pub fn axes(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<isize>>> {
    match value {
        None => Ok(None),
        Some(v) if v.is_instance_of::<PyInt>() => Ok(Some(vec![v.extract()?])),
        Some(v) => Ok(Some(v.extract()?)),
    }
}

/// Accepts both `f(2, 3)` and `f((2, 3))`.
pub fn varargs(args: &Bound<'_, PyTuple>) -> PyResult<Vec<isize>> {
    if args.len() == 1 {
        let first = args.get_item(0)?;
        if first.is_instance_of::<PyTuple>() || first.is_instance_of::<PyList>() {
            return first.extract();
        }
    }
    args.extract()
}

/// Copies array-like data, going through NumPy.
///
/// Python floats become float32. Arrays keep their dtype.
pub fn from_python(data: &Bound<'_, PyAny>, wanted: Option<&str>) -> PyResult<Tensor> {
    let py = data.py();
    let numpy = py.import("numpy")?;
    let is_array = data.hasattr("dtype")?;
    let array = numpy.call_method1("asarray", (data,))?;
    let name: String = array.getattr("dtype")?.getattr("name")?.extract()?;
    let size: usize = array.getattr("size")?.extract()?;
    let found = if size == 0 && !is_array {
        // An empty list has no values to take a dtype from.
        DType::F32
    } else {
        DType::from_name(&name).map_err(raise)?
    };
    let default = if is_array || found != DType::F64 { found } else { DType::F32 };
    let target = dtype(wanted, default)?;

    let little = match found {
        DType::Bool => "?",
        DType::F32 => "<f4",
        DType::F64 => "<f8",
        DType::I64 => "<i8",
    };
    let array = numpy
        .call_method1("ascontiguousarray", (&array, little))?
        .call_method1("reshape", (array.getattr("shape")?,))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let raw = array.call_method0("tobytes")?;
    let bytes = raw.cast::<PyBytes>()?.as_bytes();
    let storage = match found {
        DType::F32 => Storage::F32(read(bytes, f32::from_le_bytes)),
        DType::F64 => Storage::F64(read(bytes, f64::from_le_bytes)),
        DType::I64 => Storage::I64(read(bytes, i64::from_le_bytes)),
        DType::Bool => Storage::Bool(read(bytes, |[b]| b != 0)),
    };
    Tensor::from_storage(storage, &shape).and_then(|t| t.to_dtype(target)).map_err(raise)
}

fn read<T, const N: usize>(bytes: &[u8], parse: impl Fn([u8; N]) -> T) -> Vec<T> {
    bytes.as_chunks().0.iter().map(|&chunk| parse(chunk)).collect()
}

/// Copies a tensor into a new, writable NumPy array.
pub fn to_numpy<'py>(py: Python<'py>, tensor: &Tensor) -> PyResult<Bound<'py, PyAny>> {
    fn write<T, const N: usize>(data: Vec<T>, bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
        data.into_iter().flat_map(bytes).collect()
    }
    let (bytes, code) = match tensor.dtype() {
        DType::F32 => (write(tensor.to_vec().map_err(raise)?, f32::to_le_bytes), "<f4"),
        DType::F64 => (write(tensor.to_vec().map_err(raise)?, f64::to_le_bytes), "<f8"),
        DType::I64 => (write(tensor.to_vec().map_err(raise)?, i64::to_le_bytes), "<i8"),
        DType::Bool => (write(tensor.to_vec().map_err(raise)?, |v: bool| [v.into()]), "?"),
    };
    let numpy = py.import("numpy")?;
    let shape = PyTuple::new(py, tensor.shape())?;
    numpy
        .call_method1("frombuffer", (PyBytes::new(py, &bytes), code))?
        .call_method1("reshape", (shape,))?
        .call_method0("copy")
}
