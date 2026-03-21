//! Operations on tensors: check the inputs, broadcast, then call the backend.
//!
//! Dtypes never change silently. Mixing them is an error, and so is dividing
//! int64 tensors. Float operations follow IEEE 754, so `log(-1)` is NaN.

use crate::backend::{BinaryOp, CompareOp, ReduceOp, UnaryOp, Windows};
use crate::dtype::{DType, Scalar, with_dtype, with_float};
use crate::error::{Error, Result};
use crate::layout::{Layout, axis_index, broadcast_shapes, numel, walk};
use crate::tensor::Tensor;

fn same_dtype(op: &str, a: &Tensor, b: &Tensor) -> Result<()> {
    if a.dtype() == b.dtype() {
        return Ok(());
    }
    Err(Error::DType(format!(
        "{op}: dtypes differ: {} and {}. Convert one of them first",
        a.dtype(),
        b.dtype()
    )))
}

fn need_float(op: &str, x: &Tensor) -> Result<()> {
    if x.dtype().is_float() {
        return Ok(());
    }
    Err(Error::DType(format!("{op}: needs a float tensor, got {}", x.dtype())))
}

fn need_number(op: &str, x: &Tensor) -> Result<()> {
    if x.dtype() != DType::Bool {
        return Ok(());
    }
    Err(Error::DType(format!("{op}: does not support bool tensors")))
}

fn broadcast_pair(op: &str, a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    let shape = broadcast_shapes(op, a.shape(), b.shape())?;
    Ok((a.broadcast_to(&shape)?, b.broadcast_to(&shape)?))
}

macro_rules! unary_ops {
    ($($(#[$doc:meta])* $name:ident => $op:ident),* $(,)?) => {
        impl Tensor {
            $($(#[$doc])* pub fn $name(&self) -> Result<Tensor> {
                need_float(stringify!($name), self)?;
                self.device().backend().unary(UnaryOp::$op, self)
            })*
        }
    };
}

unary_ops! {
    exp => Exp,
    /// Natural logarithm.
    log => Log,
    sqrt => Sqrt,
    sin => Sin,
    cos => Cos,
    tanh => Tanh,
    /// Error function.
    erf => Erf,
    relu => Relu,
    sigmoid => Sigmoid,
    /// `log(1 + exp(x))`, without overflow for large inputs.
    softplus => Softplus,
}

macro_rules! binary_ops {
    ($($name:ident => $op:ident, $check:ident);* $(;)?) => {
        impl Tensor {
            $(pub fn $name(&self, other: &Tensor) -> Result<Tensor> {
                let op = stringify!($name);
                same_dtype(op, self, other)?;
                $check(op, self)?;
                let (a, b) = broadcast_pair(op, self, other)?;
                self.device().backend().binary(BinaryOp::$op, &a, &b)
            })*
        }
    };
}

binary_ops! {
    add => Add, need_number;
    sub => Sub, need_number;
    mul => Mul, need_number;
    div => Div, need_float;
    pow => Pow, need_float;
}

impl Tensor {
    pub fn neg(&self) -> Result<Tensor> {
        need_number("neg", self)?;
        self.device().backend().unary(UnaryOp::Neg, self)
    }

    pub fn abs(&self) -> Result<Tensor> {
        need_number("abs", self)?;
        self.device().backend().unary(UnaryOp::Abs, self)
    }

    /// Compares element by element and returns a bool tensor.
    pub fn compare(&self, op: CompareOp, other: &Tensor) -> Result<Tensor> {
        same_dtype("compare", self, other)?;
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            need_number("compare", self)?;
        }
        let (a, b) = broadcast_pair("compare", self, other)?;
        self.device().backend().compare(op, &a, &b)
    }

    /// Takes `a` where the mask is true and `b` elsewhere.
    pub fn choose(mask: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if mask.dtype() != DType::Bool {
            return Err(Error::DType(format!(
                "where: the condition must be bool, got {}",
                mask.dtype()
            )));
        }
        same_dtype("where", a, b)?;
        let shape = broadcast_shapes("where", a.shape(), b.shape())?;
        let shape = broadcast_shapes("where", mask.shape(), &shape)?;
        mask.device().backend().choose(
            &mask.broadcast_to(&shape)?,
            &a.broadcast_to(&shape)?,
            &b.broadcast_to(&shape)?,
        )
    }

    fn reduce(
        &self,
        name: &str,
        op: ReduceOp,
        axes: Option<&[isize]>,
        keepdim: bool,
    ) -> Result<Tensor> {
        need_number(name, self)?;
        let mut marked = vec![axes.is_none(); self.ndim()];
        for &axis in axes.unwrap_or_default() {
            let i = axis_index(name, axis, self.ndim())?;
            if std::mem::replace(&mut marked[i], true) {
                return Err(Error::Value(format!("{name}: axis {axis} is listed twice")));
            }
        }
        let empty = marked.iter().zip(self.shape()).any(|(&m, &n)| m && n == 0);
        if empty && op != ReduceOp::Sum {
            return Err(Error::Value(format!(
                "{name}: no elements to reduce in shape {:?}",
                self.shape()
            )));
        }
        let out = self.device().backend().reduce(op, self, &marked)?;
        if keepdim {
            return Ok(out);
        }
        let kept = marked.iter().zip(self.shape()).filter(|(m, _)| !**m);
        out.reshape(&kept.map(|(_, &n)| n as isize).collect::<Vec<_>>())
    }

    /// Adds elements over the given axes, or over all of them.
    pub fn sum(&self, axes: Option<&[isize]>, keepdim: bool) -> Result<Tensor> {
        self.reduce("sum", ReduceOp::Sum, axes, keepdim)
    }

    pub fn min(&self, axes: Option<&[isize]>, keepdim: bool) -> Result<Tensor> {
        self.reduce("min", ReduceOp::Min, axes, keepdim)
    }

    pub fn max(&self, axes: Option<&[isize]>, keepdim: bool) -> Result<Tensor> {
        self.reduce("max", ReduceOp::Max, axes, keepdim)
    }

    pub fn mean(&self, axes: Option<&[isize]>, keepdim: bool) -> Result<Tensor> {
        need_float("mean", self)?;
        let total = self.reduce("mean", ReduceOp::Sum, axes, keepdim)?;
        let count = match axes {
            None => self.numel(),
            Some(axes) => axes
                .iter()
                .map(|&axis| axis_index("mean", axis, self.ndim()).map(|i| self.shape()[i]))
                .product::<Result<usize>>()?,
        };
        if count == 0 {
            return Err(Error::Value(format!(
                "mean: no elements to reduce in shape {:?}",
                self.shape()
            )));
        }
        total.div(&Tensor::scalar(Scalar::Float(count as f64), self.dtype())?)
    }

    /// Logarithm of the softmax along an axis, without overflow.
    pub fn log_softmax(&self, axis: isize) -> Result<Tensor> {
        need_float("log_softmax", self)?;
        let axes = [axis];
        // The largest element becomes zero, so exp stays within range.
        let shifted = self.sub(&self.max(Some(&axes), true)?)?;
        shifted.sub(&shifted.exp()?.sum(Some(&axes), true)?.log()?)
    }

    /// Matrix product over the last two axes. Earlier axes broadcast.
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor> {
        same_dtype("matmul", self, other)?;
        need_float("matmul", self)?;
        let (a, b) = (self.shape(), other.shape());
        if a.len() < 2 || b.len() < 2 {
            return Err(Error::Shape(format!(
                "matmul: needs at least 2 dimensions on both sides, got {a:?} and {b:?}"
            )));
        }
        let ((outer_a, inner_a), (outer_b, inner_b)) =
            (a.split_at(a.len() - 2), b.split_at(b.len() - 2));
        if inner_a[1] != inner_b[0] {
            return Err(Error::Shape(format!("matmul: inner dimensions differ: {a:?} x {b:?}")));
        }
        let batch = broadcast_shapes("matmul", outer_a, outer_b)?;
        self.device().backend().matmul(
            &self.broadcast_to(&[&batch, inner_a].concat())?,
            &other.broadcast_to(&[&batch, inner_b].concat())?,
        )
    }

    /// Copies sliding windows out of images shaped (n, channels, height, width).
    /// The result is shaped (n, windows, channels * kernel height * kernel width).
    pub fn unfold(&self, windows: &Windows) -> Result<Tensor> {
        need_float("unfold", self)?;
        let &[_, _, height, width] = self.shape() else {
            return Err(Error::Shape(format!(
                "unfold: expected images shaped (n, channels, height, width), got {:?}",
                self.shape()
            )));
        };
        let count = windows.count("unfold", [height, width])?;
        self.device().backend().unfold(self, windows, count)
    }

    /// Adds windows back into images of the given shape. Overlaps add up.
    pub(crate) fn fold(&self, images: &[usize], windows: &Windows) -> Result<Tensor> {
        let count = windows.count("fold", [images[2], images[3]])?;
        self.device().backend().fold(self, images, windows, count)
    }

    /// Joins tensors along an existing axis.
    pub fn concat(parts: &[Tensor], axis: isize) -> Result<Tensor> {
        let Some(first) = parts.first() else {
            return Err(Error::Value("concat: got no tensors".into()));
        };
        let axis = axis_index("concat", axis, first.ndim())?;
        let mut shape = first.shape().to_vec();
        shape[axis] = 0;
        for part in parts {
            same_dtype("concat", first, part)?;
            let fits = part.ndim() == shape.len()
                && (0..shape.len()).all(|i| i == axis || part.shape()[i] == shape[i]);
            if !fits {
                return Err(Error::Shape(format!(
                    "concat: shapes {:?} and {:?} differ outside axis {axis}",
                    first.shape(),
                    part.shape()
                )));
            }
            shape[axis] += part.shape()[axis];
        }
        let before = shape[..axis].iter().product::<usize>();
        let block = shape[axis + 1..].iter().product::<usize>();
        with_dtype!(first.dtype(), T => {
            let data = parts.iter().map(Tensor::to_vec::<T>).collect::<Result<Vec<_>>>()?;
            let mut out = Vec::with_capacity(numel(&shape)?);
            for i in 0..before {
                for (part, values) in parts.iter().zip(&data) {
                    let width = part.shape()[axis] * block;
                    out.extend_from_slice(&values[i * width..(i + 1) * width]);
                }
            }
            Tensor::from_vec(out, &shape)
        })
    }

    /// Position of the largest element along an axis. The first one wins a tie,
    /// and NaN counts as the largest.
    pub fn argmax(&self, axis: isize) -> Result<Tensor> {
        need_number("argmax", self)?;
        let i = axis_index("argmax", axis, self.ndim())?;
        let size = self.shape()[i];
        let mut shape = self.shape().to_vec();
        shape.remove(i);
        if size == 0 {
            return Err(Error::Value(format!(
                "argmax: no elements to reduce in shape {:?}",
                self.shape()
            )));
        }
        let mut order = (0..self.ndim() as isize).filter(|&a| a != i as isize).collect::<Vec<_>>();
        order.push(i as isize);
        with_dtype!(self.dtype(), T => {
            let data = self.permute(&order)?.to_vec::<T>()?;
            // Only NaN cannot be compared with itself.
            let is_nan = |v: T| v.partial_cmp(&v).is_none();
            let best = |row: &[T]| {
                (1..size).fold(0, |b, k| {
                    let better = row[k].partial_cmp(&row[b]).is_some_and(|o| o.is_gt())
                        || (is_nan(row[k]) && !is_nan(row[b]));
                    if better { k } else { b }
                }) as i64
            };
            Tensor::from_vec(data.chunks_exact(size).map(best).collect(), &shape)
        })
    }

    /// Reads a list of positions along an axis. Negative ones count from the end.
    fn positions(&self, size: usize) -> Result<Vec<usize>> {
        if self.dtype() != DType::I64 || self.ndim() != 1 {
            return Err(Error::DType(format!(
                "index_select: indices must be a 1-dimensional int64 tensor, got {} with shape {:?}",
                self.dtype(),
                self.shape()
            )));
        }
        let resolve = |i: i64| {
            let resolved = if i < 0 { i + size as i64 } else { i };
            if (0..size as i64).contains(&resolved) {
                Ok(resolved as usize)
            } else {
                Err(Error::Index(format!(
                    "index_select: index {i} is out of range for an axis of size {size}"
                )))
            }
        };
        self.to_vec::<i64>()?.into_iter().map(resolve).collect()
    }

    /// Copies the listed positions of an axis, in order.
    pub fn index_select(&self, axis: isize, indices: &Tensor) -> Result<Tensor> {
        let axis = axis_index("index_select", axis, self.ndim())?;
        let picks = indices.positions(self.shape()[axis])?;
        let mut shape = self.shape().to_vec();
        shape[axis] = picks.len();
        let size = numel(&shape)?;
        let block = self.shape()[axis + 1..].iter().product::<usize>();
        with_dtype!(self.dtype(), T => {
            let mut out = Vec::with_capacity(size);
            if size > 0 {
                // Borrowed when contiguous, so picking a batch never copies the dataset.
                let source = self.to_contiguous();
                let start = source.layout().offset;
                let data = &source.data::<T>()[start..start + source.numel()];
                for part in data.chunks_exact(self.shape()[axis] * block) {
                    for &i in &picks {
                        out.extend_from_slice(&part[i * block..(i + 1) * block]);
                    }
                }
            }
            Tensor::from_vec(out, &shape)
        })
    }

    /// Reverse of `index_select`: adds each slice to its position in a zero
    /// tensor of the given shape. Positions listed twice add up.
    pub(crate) fn index_add(
        &self,
        shape: &[usize],
        axis: isize,
        indices: &Tensor,
    ) -> Result<Tensor> {
        need_float("index_add", self)?;
        let axis = axis_index("index_add", axis, shape.len())?;
        let picks = indices.positions(shape[axis])?;
        let block = shape[axis + 1..].iter().product::<usize>();
        with_float!(self.dtype(), T => {
            let mut out = vec![T::default(); numel(shape)?];
            if self.numel() > 0 {
                let source = self.to_vec::<T>()?;
                let parts = source.chunks_exact(picks.len() * block);
                for (from, to) in parts.zip(out.chunks_exact_mut(shape[axis] * block)) {
                    for (row, &i) in from.chunks_exact(block).zip(&picks) {
                        for (slot, &v) in to[i * block..(i + 1) * block].iter_mut().zip(row) {
                            *slot += v;
                        }
                    }
                }
            }
            Tensor::from_vec(out, shape)
        })
    }

    /// Writes the elements into a zero tensor of the given shape, at the
    /// positions that `target` describes.
    pub(crate) fn place(&self, shape: &[usize], target: &Layout) -> Result<Tensor> {
        with_float!(self.dtype(), T => {
            let mut out = vec![T::default(); numel(shape)?];
            let data = self.data::<T>();
            walk([self.layout(), target], |[i, o], len, [s, t]| {
                for k in 0..len as isize {
                    out[(o as isize + k * t) as usize] = data[(i as isize + k * s) as usize];
                }
            });
            Tensor::from_vec(out, shape)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats(data: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_vec(data.to_vec(), shape).unwrap()
    }

    fn ints(data: &[i64]) -> Tensor {
        Tensor::from_vec(data.to_vec(), &[data.len()]).unwrap()
    }

    #[test]
    fn arithmetic_broadcasts() {
        let a = floats(&[1., 2., 3., 4.], &[2, 2]);
        let row = floats(&[10., 20.], &[2]);
        let column = row.reshape(&[2, 1]).unwrap();
        assert_eq!(a.add(&row).unwrap().to_vec::<f32>().unwrap(), [11., 22., 13., 24.]);
        assert_eq!(a.mul(&column).unwrap().to_vec::<f32>().unwrap(), [10., 20., 60., 80.]);
        assert_eq!(column.sub(&row).unwrap().to_vec::<f32>().unwrap(), [0., -10., 10., 0.]);
    }

    #[test]
    fn dtypes_never_mix() {
        let a = floats(&[1.], &[1]);
        assert!(matches!(a.add(&ints(&[1])), Err(Error::DType(_))));
        assert!(matches!(ints(&[1]).div(&ints(&[1])), Err(Error::DType(_))));
        let mask = Tensor::from_vec(vec![true], &[1]).unwrap();
        assert!(matches!(mask.add(&mask), Err(Error::DType(_))));
        assert!(matches!(mask.sum(None, false), Err(Error::DType(_))));
        assert!(matches!(mask.compare(CompareOp::Lt, &mask), Err(Error::DType(_))));
        assert!(mask.compare(CompareOp::Eq, &mask).is_ok());
    }

    #[test]
    fn integer_overflow_is_an_error() {
        let big = ints(&[i64::MAX, 1]);
        assert!(matches!(big.add(&ints(&[1])), Err(Error::Value(_))));
        assert!(matches!(big.mul(&ints(&[2])), Err(Error::Value(_))));
        assert!(matches!(big.sum(None, false), Err(Error::Value(_))));
        assert!(matches!(ints(&[i64::MIN]).neg(), Err(Error::Value(_))));
        assert!(matches!(ints(&[i64::MIN]).abs(), Err(Error::Value(_))));
    }

    #[test]
    fn reductions_keep_or_drop_axes() {
        let a = floats(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        let sum = a.sum(Some(&[-1]), true).unwrap();
        assert_eq!((sum.shape(), sum.to_vec::<f32>().unwrap()), (&[2, 1][..], vec![6., 15.]));
        let mean = a.mean(Some(&[0]), false).unwrap();
        assert_eq!((mean.shape(), mean.to_vec::<f32>().unwrap()), (&[3][..], vec![2.5, 3.5, 4.5]));
        assert_eq!(a.max(None, false).unwrap().item().unwrap(), Scalar::Float(6.0));
        assert!(a.sum(Some(&[0, -2]), false).is_err());
        assert!(a.sum(Some(&[2]), false).is_err());
    }

    #[test]
    fn empty_reductions() {
        let empty = floats(&[], &[0, 2]);
        assert_eq!(empty.sum(Some(&[0]), false).unwrap().to_vec::<f32>().unwrap(), [0., 0.]);
        assert_eq!(empty.max(Some(&[1]), false).unwrap().shape(), [0]);
        assert!(empty.max(Some(&[0]), false).is_err());
        assert!(empty.mean(None, false).is_err());
    }

    #[test]
    fn nan_wins_in_min_and_max() {
        for data in [[f32::NAN, 1.], [1., f32::NAN]] {
            let a = floats(&data, &[2]);
            assert!(a.min(None, false).unwrap().to_vec::<f32>().unwrap()[0].is_nan());
            assert!(a.max(None, false).unwrap().to_vec::<f32>().unwrap()[0].is_nan());
        }
        let after = floats(&[f32::NAN, 1., 2.], &[3]);
        assert!(after.max(None, false).unwrap().to_vec::<f32>().unwrap()[0].is_nan());
    }

    #[test]
    fn long_f32_sums_stay_accurate() {
        let a = Tensor::full(&[10_000_000], Scalar::Float(0.1), DType::F32).unwrap();
        let Scalar::Float(sum) = a.sum(None, false).unwrap().item().unwrap() else { panic!() };
        assert!((sum - 1e6).abs() < 1.0, "{sum}");
    }

    #[test]
    fn matmul_handles_batches_and_views() {
        let a = floats(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        let square = a.matmul(&a.transpose(0, 1).unwrap()).unwrap();
        assert_eq!(square.to_vec::<f32>().unwrap(), [14., 32., 32., 77.]);
        let stack = a.broadcast_to(&[4, 1, 2, 3]).unwrap();
        let other = a.transpose(0, 1).unwrap().broadcast_to(&[5, 3, 2]).unwrap();
        let out = stack.matmul(&other).unwrap();
        assert_eq!(out.shape(), [4, 5, 2, 2]);
        assert_eq!(out.to_vec::<f32>().unwrap()[76..], [14., 32., 32., 77.]);
    }

    #[test]
    fn matmul_errors_name_both_shapes() {
        let a = floats(&[0.; 6], &[2, 3]);
        let error = a.matmul(&a).unwrap_err().to_string();
        assert_eq!(error, "matmul: inner dimensions differ: [2, 3] x [2, 3]");
        assert!(a.matmul(&floats(&[0.; 3], &[3])).is_err());
        assert!(ints(&[1]).matmul(&ints(&[1])).is_err());
    }

    #[test]
    fn matmul_with_empty_sides() {
        let out = floats(&[], &[2, 0]).matmul(&floats(&[], &[0, 3])).unwrap();
        assert_eq!(out.to_vec::<f32>().unwrap(), [0.; 6]);
        let none = floats(&[], &[0, 2]).matmul(&floats(&[0.; 6], &[2, 3])).unwrap();
        assert_eq!(none.shape(), [0, 3]);
    }

    #[test]
    fn unfold_pads_with_zeros() {
        let image = floats(&[1., 2., 3., 4.], &[1, 1, 2, 2]);
        let windows = Windows { kernel: [2, 2], stride: [2, 1], padding: [1, 1] };
        let out = image.unfold(&windows).unwrap();
        assert_eq!(out.shape(), [1, 6, 4]);
        let rows = out.to_vec::<f32>().unwrap();
        assert_eq!(rows[..12], [0., 0., 0., 1., 0., 0., 1., 2., 0., 0., 2., 0.]);
        assert_eq!(rows[12..], [0., 3., 0., 0., 3., 4., 0., 0., 4., 0., 0., 0.]);
    }

    #[test]
    fn unfold_checks_its_windows() {
        let image = floats(&[0.; 4], &[1, 1, 2, 2]);
        let windows = |kernel, stride| Windows { kernel, stride, padding: [0, 0] };
        assert!(matches!(image.unfold(&windows([3, 1], [1, 1])), Err(Error::Shape(_))));
        assert!(matches!(image.unfold(&windows([1, 1], [0, 1])), Err(Error::Value(_))));
        assert!(matches!(image.unfold(&windows([0, 1], [1, 1])), Err(Error::Value(_))));
        assert!(floats(&[0.; 4], &[2, 2]).unfold(&windows([1, 1], [1, 1])).is_err());
        // Wide padding leaves some windows completely outside the image.
        let far = Windows { kernel: [1, 1], stride: [1, 1], padding: [3, 3] };
        let sum = floats(&[1.; 4], &[1, 1, 2, 2]).unfold(&far).unwrap().sum(None, false).unwrap();
        assert_eq!(sum.to_vec::<f32>().unwrap(), [4.]);
    }

    #[test]
    fn concat_joins_along_any_axis() {
        let a = floats(&[1., 2., 3., 4.], &[2, 2]);
        let b = floats(&[5., 6.], &[2, 1]);
        let wide = Tensor::concat(&[a.clone(), b.clone(), a.clone()], 1).unwrap();
        assert_eq!(wide.to_vec::<f32>().unwrap(), [1., 2., 5., 1., 2., 3., 4., 6., 3., 4.]);
        let tall = Tensor::concat(&[a.clone(), b.transpose(0, 1).unwrap()], 0).unwrap();
        assert_eq!(tall.to_vec::<f32>().unwrap(), [1., 2., 3., 4., 5., 6.]);
        assert!(matches!(Tensor::concat(&[a.clone(), b], 0), Err(Error::Shape(_))));
        assert!(matches!(Tensor::concat(&[a, ints(&[1])], 0), Err(Error::DType(_))));
        assert!(Tensor::concat(&[], 0).is_err());
    }

    #[test]
    fn argmax_breaks_ties_and_finds_nan() {
        let a = floats(&[1., 3., 3., f32::NAN, 2., f32::NAN], &[2, 3]);
        assert_eq!(a.argmax(1).unwrap().to_vec::<i64>().unwrap(), [1, 0]);
        assert_eq!(a.argmax(0).unwrap().to_vec::<i64>().unwrap(), [1, 0, 1]);
        assert!(floats(&[], &[2, 0]).argmax(1).is_err());
    }

    #[test]
    fn index_select_copies_rows_and_columns() {
        let a = floats(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        let rows = a.index_select(0, &ints(&[1, 1, -2])).unwrap();
        assert_eq!(rows.to_vec::<f32>().unwrap(), [4., 5., 6., 4., 5., 6., 1., 2., 3.]);
        let columns = a.index_select(1, &ints(&[2, 0])).unwrap();
        assert_eq!(columns.to_vec::<f32>().unwrap(), [3., 1., 6., 4.]);
        assert_eq!(a.index_select(0, &ints(&[])).unwrap().shape(), [0, 3]);
        assert!(matches!(a.index_select(0, &ints(&[2])), Err(Error::Index(_))));
    }
}
