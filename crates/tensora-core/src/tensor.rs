//! The tensor: shared storage seen through a layout.

use std::sync::Arc;

use crate::backend::Device;
use crate::dtype::{DType, Element, Scalar, Storage, with_dtype};
use crate::error::{Error, Result};
use crate::layout::{Layout, numel, walk};

/// An n-dimensional array. Cloning is cheap because the storage is shared.
#[derive(Clone, Debug)]
pub struct Tensor {
    storage: Arc<Storage>,
    layout: Layout,
    device: Device,
}

impl Tensor {
    /// Takes ownership of row-major data.
    pub fn from_vec<T: Element>(data: Vec<T>, shape: &[usize]) -> Result<Tensor> {
        Tensor::from_storage(T::wrap(data), shape)
    }

    pub fn from_storage(storage: Storage, shape: &[usize]) -> Result<Tensor> {
        if numel(shape)? != storage.len() {
            return Err(Error::Shape(format!(
                "{} values do not fill shape {shape:?}",
                storage.len()
            )));
        }
        Ok(Tensor {
            storage: Arc::new(storage),
            layout: Layout::contiguous(shape),
            device: Device::Cpu,
        })
    }

    /// Fills a new tensor with one value.
    pub fn full(shape: &[usize], value: Scalar, dtype: DType) -> Result<Tensor> {
        let size = numel(shape)?;
        let one = value.to_storage(dtype)?;
        with_dtype!(dtype, T => {
            let value = <T as Element>::unwrap(&one).expect("dtype was requested")[0];
            Tensor::from_vec(vec![value; size], shape)
        })
    }

    /// A tensor without axes, holding one value.
    pub fn scalar(value: Scalar, dtype: DType) -> Result<Tensor> {
        Tensor::from_storage(value.to_storage(dtype)?, &[])
    }

    /// Evenly spaced values from `start` up to, but not including, `stop`.
    pub fn arange(start: f64, stop: f64, step: f64, dtype: DType) -> Result<Tensor> {
        if step == 0.0 || ![start, stop, step].iter().all(|v| v.is_finite()) {
            return Err(Error::Value(format!(
                "arange: need finite bounds and a non-zero step, got {start}, {stop}, {step}"
            )));
        }
        let size = ((stop - start) / step).ceil().max(0.0);
        if size > (isize::MAX / 8) as f64 {
            return Err(Error::Shape(format!("arange: {size} values are too many")));
        }
        let values = (0..size as usize).map(|i| start + i as f64 * step).collect::<Vec<_>>();
        let len = values.len();
        Tensor::from_vec(values, &[len])?.to_dtype(dtype)
    }

    /// Identity matrix.
    pub fn eye(n: usize, dtype: DType) -> Result<Tensor> {
        let mut data = vec![0.0; numel(&[n, n])?];
        data.iter_mut().step_by(n + 1).for_each(|v| *v = 1.0);
        Tensor::from_vec(data, &[n, n])?.to_dtype(dtype)
    }

    pub fn shape(&self) -> &[usize] {
        &self.layout.shape
    }

    pub fn strides(&self) -> &[isize] {
        &self.layout.strides
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn ndim(&self) -> usize {
        self.layout.ndim()
    }

    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// True if both tensors look at the same memory.
    pub fn shares_storage(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    /// Whole storage as a slice. The layout says which parts belong to the tensor.
    pub(crate) fn data<T: Element>(&self) -> &[T] {
        T::unwrap(&self.storage).expect("caller matched the dtype")
    }

    /// Copies the elements in row-major order.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let data = T::unwrap(&self.storage).ok_or_else(|| {
            Error::DType(format!("cannot read a {} tensor as {}", self.dtype(), T::DTYPE))
        })?;
        let mut out = Vec::with_capacity(self.numel());
        walk([&self.layout], |[start], len, [stride]| {
            if stride == 1 {
                out.extend_from_slice(&data[start..start + len]);
            } else {
                out.extend((0..len as isize).map(|k| data[(start as isize + k * stride) as usize]));
            }
        });
        Ok(out)
    }

    /// The only value of a tensor with one element.
    pub fn item(&self) -> Result<Scalar> {
        if self.numel() != 1 {
            return Err(Error::Shape(format!(
                "item: expected one element, got shape {:?}",
                self.shape()
            )));
        }
        let at = self.layout.offset;
        Ok(match &*self.storage {
            Storage::F32(v) => Scalar::Float(v[at].into()),
            Storage::F64(v) => Scalar::Float(v[at]),
            Storage::I64(v) => Scalar::Int(v[at]),
            Storage::Bool(v) => Scalar::Bool(v[at]),
        })
    }

    /// The same values without gaps, copied only if needed.
    pub fn to_contiguous(&self) -> Tensor {
        if self.layout.is_contiguous() {
            return self.clone();
        }
        with_dtype!(self.dtype(), T => {
            let data = self.to_vec::<T>().expect("dtype matches");
            Tensor::from_vec(data, self.shape()).expect("size matches")
        })
    }

    /// Converts the elements. Float to int64 drops the fraction, and values
    /// that int64 cannot hold are errors.
    pub fn to_dtype(&self, dtype: DType) -> Result<Tensor> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        if self.dtype() == DType::Bool && dtype.is_float() {
            return self.device.backend().mask(self, dtype);
        }
        let storage = match self.dtype() {
            DType::F32 => {
                cast_float(self.to_vec::<f32>()?.into_iter().map(f64::from).collect(), dtype)?
            }
            DType::F64 => cast_float(self.to_vec()?, dtype)?,
            DType::I64 => cast_int(self.to_vec()?, dtype),
            DType::Bool => {
                cast_int(self.to_vec::<bool>()?.into_iter().map(i64::from).collect(), dtype)
            }
        };
        Tensor::from_storage(storage, self.shape())
    }

    fn view(&self, layout: Layout) -> Tensor {
        Tensor { storage: self.storage.clone(), layout, device: self.device }
    }

    /// Changes the shape. One size may be -1 and is then worked out.
    /// Returns a view if the elements are contiguous, and a copy otherwise.
    pub fn reshape(&self, shape: &[isize]) -> Result<Tensor> {
        let mismatch = || {
            Error::Shape(format!("reshape: cannot turn shape {:?} into {shape:?}", self.shape()))
        };
        if shape.iter().any(|&n| n < -1) || shape.iter().filter(|&&n| n == -1).count() > 1 {
            return Err(mismatch());
        }
        let known =
            numel(&shape.iter().filter(|&&n| n != -1).map(|&n| n as usize).collect::<Vec<_>>())?;
        let missing = self.numel().checked_div(known);
        let resolved = shape
            .iter()
            .map(|&n| if n == -1 { missing.ok_or_else(mismatch) } else { Ok(n as usize) })
            .collect::<Result<Vec<_>>>()?;
        if numel(&resolved)? != self.numel() {
            return Err(mismatch());
        }
        let source = self.to_contiguous();
        let layout = Layout { offset: source.layout.offset, ..Layout::contiguous(&resolved) };
        Ok(source.view(layout))
    }

    /// Reorders the axes.
    pub fn permute(&self, axes: &[isize]) -> Result<Tensor> {
        Ok(self.view(self.layout.permute(axes)?))
    }

    /// Swaps two axes.
    pub fn transpose(&self, a: isize, b: isize) -> Result<Tensor> {
        let a = crate::layout::axis_index("transpose", a, self.ndim())?;
        let b = crate::layout::axis_index("transpose", b, self.ndim())?;
        let mut axes = (0..self.ndim() as isize).collect::<Vec<_>>();
        axes.swap(a, b);
        self.permute(&axes)
    }

    /// Repeats axes of size one until the shape matches, without copying.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Tensor> {
        numel(shape)?;
        Ok(self.view(self.layout.broadcast_to("broadcast_to", shape)?))
    }

    /// Keeps `len` elements of an axis, from `start` in steps of `step`.
    pub fn slice(&self, axis: isize, start: usize, len: usize, step: isize) -> Result<Tensor> {
        Ok(self.view(self.layout.slice(axis, start, len, step)?))
    }

    /// Picks one index of an axis and removes the axis.
    pub fn select(&self, axis: isize, index: isize) -> Result<Tensor> {
        Ok(self.view(self.layout.select(axis, index)?))
    }

    pub fn unsqueeze(&self, axis: isize) -> Result<Tensor> {
        Ok(self.view(self.layout.unsqueeze(axis)?))
    }

    pub fn squeeze(&self, axis: isize) -> Result<Tensor> {
        Ok(self.view(self.layout.squeeze(axis)?))
    }

    /// Main diagonal of a matrix, as a view.
    pub fn diagonal(&self) -> Result<Tensor> {
        Ok(self.view(self.layout.diagonal()?))
    }
}

fn cast_float(data: Vec<f64>, dtype: DType) -> Result<Storage> {
    Ok(match dtype {
        DType::F32 => Storage::F32(data.into_iter().map(|v| v as f32).collect()),
        DType::F64 => Storage::F64(data),
        DType::Bool => Storage::Bool(data.into_iter().map(|v| v != 0.0).collect()),
        DType::I64 => {
            // 2^63 is the first float above the range of int64.
            let limit = -(i64::MIN as f64);
            let convert = |v: f64| {
                if v >= -limit && v < limit {
                    Ok(v as i64)
                } else {
                    Err(Error::Value(format!("cannot convert {v} to int64")))
                }
            };
            Storage::I64(data.into_iter().map(convert).collect::<Result<_>>()?)
        }
    })
}

fn cast_int(data: Vec<i64>, dtype: DType) -> Storage {
    match dtype {
        DType::F32 => Storage::F32(data.into_iter().map(|v| v as f32).collect()),
        DType::F64 => Storage::F64(data.into_iter().map(|v| v as f64).collect()),
        DType::I64 => Storage::I64(data),
        DType::Bool => Storage::Bool(data.into_iter().map(|v| v != 0).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> Tensor {
        Tensor::arange(0.0, 6.0, 1.0, DType::I64).unwrap().reshape(&[2, 3]).unwrap()
    }

    #[test]
    fn reshape_is_a_view_only_when_contiguous() {
        let a = grid();
        assert!(a.reshape(&[-1]).unwrap().shares_storage(&a));
        let turned = a.transpose(0, 1).unwrap();
        let flat = turned.reshape(&[6]).unwrap();
        assert!(!flat.shares_storage(&a));
        assert_eq!(flat.to_vec::<i64>().unwrap(), [0, 3, 1, 4, 2, 5]);
    }

    #[test]
    fn reshape_keeps_the_offset_of_a_slice() {
        let row = grid().select(0, 1).unwrap().reshape(&[3, 1]).unwrap();
        assert_eq!(row.to_vec::<i64>().unwrap(), [3, 4, 5]);
    }

    #[test]
    fn reshape_rejects_sizes_that_do_not_fit() {
        for shape in [&[4][..], &[-1, 4], &[-1, -1], &[-2, 3], &[0, -1]] {
            assert!(grid().reshape(shape).is_err(), "{shape:?}");
        }
        let empty = Tensor::full(&[0, 3], Scalar::Int(0), DType::F32).unwrap();
        assert_eq!(empty.reshape(&[-1, 3]).unwrap().shape(), [0, 3]);
    }

    #[test]
    fn conversions_are_checked() {
        let a = Tensor::from_vec(vec![1.9f32, -1.9], &[2]).unwrap();
        assert_eq!(a.to_dtype(DType::I64).unwrap().to_vec::<i64>().unwrap(), [1, -1]);
        for bad in [f64::NAN, f64::INFINITY, 9.3e18] {
            let t = Tensor::from_vec(vec![bad], &[1]).unwrap();
            assert!(t.to_dtype(DType::I64).is_err(), "{bad}");
        }
        assert!(Tensor::full(&[1], Scalar::Float(0.5), DType::I64).is_err());
        assert!(a.to_vec::<f64>().is_err());
    }

    #[test]
    fn creation_checks_its_input() {
        assert!(Tensor::from_vec(vec![1i64, 2], &[3]).is_err());
        assert!(Tensor::arange(0.0, 1.0, 0.0, DType::F32).is_err());
        assert_eq!(Tensor::arange(3.0, 0.0, -2.0, DType::I64).unwrap().numel(), 2);
        assert_eq!(Tensor::eye(0, DType::F32).unwrap().shape(), [0, 0]);
        assert_eq!(
            Tensor::eye(2, DType::Bool).unwrap().to_vec::<bool>().unwrap(),
            [true, false, false, true]
        );
    }
}
