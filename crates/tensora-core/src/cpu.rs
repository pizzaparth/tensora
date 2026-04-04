//! Portable CPU kernels.

use crate::backend::{Backend, BinaryOp, CompareOp, ReduceOp, UnaryOp, Windows};
use crate::dtype::{DType, Element, with_dtype, with_float};
use crate::error::{Error, Result};
use crate::gemm;
use crate::layout::{Layout, walk};
use crate::tensor::Tensor;

pub(crate) struct Cpu;

/// Functions shared by f32 and f64.
trait Float: Element + PartialOrd {
    const INFINITY: Self;
    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;
    fn is_nan(self) -> bool;
    fn unary(op: UnaryOp) -> fn(Self) -> Self;
}

macro_rules! float {
    ($type:ident, $erf:ident) => {
        impl Float for $type {
            const INFINITY: Self = $type::INFINITY;

            fn to_f64(self) -> f64 {
                self.into()
            }

            fn from_f64(value: f64) -> Self {
                value as $type
            }

            fn is_nan(self) -> bool {
                $type::is_nan(self)
            }

            fn unary(op: UnaryOp) -> fn(Self) -> Self {
                match op {
                    UnaryOp::Neg => |x| -x,
                    UnaryOp::Abs => $type::abs,
                    UnaryOp::Exp => $type::exp,
                    UnaryOp::Log => $type::ln,
                    UnaryOp::Sqrt => $type::sqrt,
                    UnaryOp::Sin => $type::sin,
                    UnaryOp::Cos => $type::cos,
                    UnaryOp::Tanh => $type::tanh,
                    UnaryOp::Erf => libm::$erf,
                    // Written this way so that NaN stays NaN.
                    UnaryOp::Relu => |x| if x <= 0.0 { 0.0 } else { x },
                    // Both forms avoid overflow for large inputs.
                    UnaryOp::Sigmoid => |x| {
                        if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { x.exp() / (1.0 + x.exp()) }
                    },
                    UnaryOp::Softplus => |x| x.max(0.0) + (-x.abs()).exp().ln_1p(),
                }
            }
        }
    };
}

float!(f32, erff);
float!(f64, erf);

fn at(start: usize, k: usize, stride: isize) -> usize {
    (start as isize + k as isize * stride) as usize
}

/// Large tensors are split into pieces of this many elements, one per task.
const PIECE: usize = 1 << 15;

/// Fills a new vector piece by piece, on several threads if it is large.
/// `write` receives the position of the piece and the piece itself.
fn build<U: Element>(size: usize, piece: usize, write: impl Fn(usize, &mut [U]) + Sync) -> Vec<U> {
    let mut out = vec![U::default(); size];
    #[cfg(feature = "parallel")]
    if size > 2 * PIECE {
        use rayon::prelude::*;
        out.par_chunks_mut(piece).enumerate().for_each(|(i, part)| write(i * piece, part));
        return out;
    }
    out.chunks_mut(piece).enumerate().for_each(|(i, part)| write(i * piece, part));
    out
}

/// The elements as one slice, if they lie next to each other.
fn flat<T: Element>(x: &Tensor) -> Option<&[T]> {
    let start = x.layout().offset;
    x.layout().is_contiguous().then(|| &x.data::<T>()[start..start + x.numel()])
}

fn map1<T: Element, U: Element>(x: &Tensor, f: impl Fn(T) -> U + Sync) -> Result<Tensor> {
    if let Some(data) = flat::<T>(x) {
        let out = build(data.len(), PIECE, |at, part| {
            for (slot, &v) in part.iter_mut().zip(&data[at..]) {
                *slot = f(v);
            }
        });
        return Tensor::from_vec(out, x.shape());
    }
    let data = x.data::<T>();
    let mut out = Vec::with_capacity(x.numel());
    walk([x.layout()], |[start], len, [stride]| {
        if stride == 1 {
            out.extend(data[start..start + len].iter().map(|&v| f(v)));
        } else {
            out.extend((0..len).map(|k| f(data[at(start, k, stride)])));
        }
    });
    Tensor::from_vec(out, x.shape())
}

fn map2<T: Element, U: Element>(
    a: &Tensor,
    b: &Tensor,
    f: impl Fn(T, T) -> U + Sync,
) -> Result<Tensor> {
    if let (Some(x), Some(y)) = (flat::<T>(a), flat::<T>(b)) {
        let out = build(x.len(), PIECE, |at, part| {
            for (slot, (&p, &q)) in part.iter_mut().zip(x[at..].iter().zip(&y[at..])) {
                *slot = f(p, q);
            }
        });
        return Tensor::from_vec(out, a.shape());
    }
    let (x, y) = (a.data::<T>(), b.data::<T>());
    let mut out = Vec::with_capacity(a.numel());
    walk([a.layout(), b.layout()], |[i, j], len, [s, t]| match (s, t) {
        (1, 1) => {
            out.extend(x[i..i + len].iter().zip(&y[j..j + len]).map(|(&p, &q)| f(p, q)));
        }
        (1, 0) => out.extend(x[i..i + len].iter().map(|&p| f(p, y[j]))),
        (0, 1) => out.extend(y[j..j + len].iter().map(|&q| f(x[i], q))),
        _ => out.extend((0..len).map(|k| f(x[at(i, k, s)], y[at(j, k, t)]))),
    });
    Tensor::from_vec(out, a.shape())
}

fn overflow(op: &str) -> Error {
    Error::Value(format!("{op}: int64 overflow"))
}

/// Integer version of `map2` that stops at the first overflow.
fn checked2(name: &str, a: &Tensor, b: &Tensor, f: fn(i64, i64) -> Option<i64>) -> Result<Tensor> {
    let (x, y) = (a.to_vec::<i64>()?, b.to_vec::<i64>()?);
    let out = x.into_iter().zip(y).map(|(p, q)| f(p, q)).collect::<Option<Vec<_>>>();
    Tensor::from_vec(out.ok_or_else(|| overflow(name))?, a.shape())
}

fn compare<T: Element + PartialOrd>(op: CompareOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    match op {
        CompareOp::Eq => map2(a, b, |x: T, y| x == y),
        CompareOp::Ne => map2(a, b, |x: T, y| x != y),
        CompareOp::Lt => map2(a, b, |x: T, y| x < y),
        CompareOp::Le => map2(a, b, |x: T, y| x <= y),
        CompareOp::Gt => map2(a, b, |x: T, y| x > y),
        CompareOp::Ge => map2(a, b, |x: T, y| x >= y),
    }
}

/// Folds `x` into one accumulator per output element.
fn fold<T: Element, A: Copy>(
    x: &Tensor,
    axes: &[bool],
    first: A,
    f: impl Fn(A, T) -> A,
) -> (Vec<A>, Vec<usize>) {
    let shape = x.shape().iter().zip(axes).map(|(&n, &drop)| if drop { 1 } else { n });
    let shape = shape.collect::<Vec<_>>();
    // Reduced axes get stride zero, so every element lands on its accumulator.
    let mut target = Layout::contiguous(&shape);
    target.shape = x.shape().to_vec();
    for (stride, &drop) in target.strides.iter_mut().zip(axes) {
        if drop {
            *stride = 0;
        }
    }
    let data = x.data::<T>();
    let mut out = vec![first; shape.iter().product()];
    walk([x.layout(), &target], |[i, o], len, [s, t]| {
        if t == 0 {
            out[o] = (0..len).fold(out[o], |acc, k| f(acc, data[at(i, k, s)]));
        } else if (s, t) == (1, 1) {
            for (slot, &v) in out[o..o + len].iter_mut().zip(&data[i..i + len]) {
                *slot = f(*slot, v);
            }
        } else {
            for k in 0..len {
                let slot = &mut out[at(o, k, t)];
                *slot = f(*slot, data[at(i, k, s)]);
            }
        }
    });
    (out, shape)
}

fn reduce_float<T: Float>(op: ReduceOp, x: &Tensor, axes: &[bool]) -> Result<Tensor> {
    // NaN wins in min and max, as in NumPy.
    let (out, shape) = match op {
        ReduceOp::Sum => {
            // Adding in f64 keeps long f32 sums accurate.
            let (out, shape) = fold(x, axes, 0.0f64, |acc, v: T| acc + v.to_f64());
            (out.into_iter().map(T::from_f64).collect(), shape)
        }
        ReduceOp::Min => {
            fold(x, axes, T::INFINITY, |acc, v: T| if v < acc || v.is_nan() { v } else { acc })
        }
        ReduceOp::Max => fold(x, axes, T::from_f64(f64::NEG_INFINITY), |acc, v: T| {
            if v > acc || v.is_nan() { v } else { acc }
        }),
    };
    Tensor::from_vec(out, &shape)
}

fn reduce_int(op: ReduceOp, x: &Tensor, axes: &[bool]) -> Result<Tensor> {
    let (out, shape) = match op {
        ReduceOp::Sum => {
            let (out, shape) =
                fold(x, axes, Some(0i64), |acc, v: i64| acc.and_then(|a| a.checked_add(v)));
            let out = out.into_iter().collect::<Option<Vec<_>>>();
            (out.ok_or_else(|| overflow("sum"))?, shape)
        }
        ReduceOp::Min => fold(x, axes, i64::MAX, |acc: i64, v: i64| acc.min(v)),
        ReduceOp::Max => fold(x, axes, i64::MIN, |acc: i64, v: i64| acc.max(v)),
    };
    Tensor::from_vec(out, &shape)
}

fn matmul<T: Float + gemm::Scalar>(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let batch = a.ndim() - 2;
    let (rows, inner, cols) = (a.shape()[batch], a.shape()[batch + 1], b.shape()[batch + 1]);
    let mut shape = a.shape().to_vec();
    shape[batch + 1] = cols;
    let mut out = vec![T::default(); crate::layout::numel(&shape)?];
    if out.is_empty() {
        return Tensor::from_vec(out, &shape);
    }
    let outer = |t: &Tensor| Layout {
        shape: t.shape()[..batch].to_vec(),
        strides: t.strides()[..batch].to_vec(),
        offset: t.layout().offset,
    };
    let (x, y) = (a.data::<T>(), b.data::<T>());
    let inner_strides = |t: &Tensor| [t.strides()[batch], t.strides()[batch + 1]];
    let (left, right) = (inner_strides(a), inner_strides(b));
    let mut blocks = out.chunks_exact_mut(rows * cols);
    walk([&outer(a), &outer(b)], |[i, j], len, [s, t]| {
        for k in 0..len {
            let left = gemm::Matrix { data: x, start: at(i, k, s), strides: left };
            let right = gemm::Matrix { data: y, start: at(j, k, t), strides: right };
            let block = blocks.next().expect("one block per batch");
            T::multiply(gemm::Size { rows, inner, cols }, left, right, block);
        }
    });
    Tensor::from_vec(out, &shape)
}

/// Calls `visit(image position, row position, length)` for every run of
/// neighbouring pixels that a window and one image share.
fn each_run(
    [channels, height, width]: [usize; 3],
    windows: &Windows,
    count: [usize; 2],
    mut visit: impl FnMut(usize, usize, usize),
) {
    let ([kh, kw], [sh, sw], [ph, pw]) = (windows.kernel, windows.stride, windows.padding);
    let mut row = 0;
    for (down, across) in (0..count[0]).flat_map(|i| (0..count[1]).map(move |j| (i, j))) {
        // Part of the window that lies inside the image, left to right.
        let left = pw.saturating_sub(across * sw).min(kw);
        let right = (width + pw).saturating_sub(across * sw).min(kw);
        for channel in 0..channels {
            for y in 0..kh {
                let inside = (down * sh + y).checked_sub(ph).filter(|&y| y < height);
                if let Some(y) = inside.filter(|_| left < right) {
                    let start = (channel * height + y) * width;
                    visit(start + across * sw + left - pw, row + left, right - left);
                }
                row += kw;
            }
        }
    }
}

impl Backend for Cpu {
    fn unfold(&self, x: &Tensor, windows: &Windows, count: [usize; 2]) -> Result<Tensor> {
        let &[n, channels, height, width] = x.shape() else { unreachable!("ops checks this") };
        let per_row = channels * windows.kernel[0] * windows.kernel[1];
        let shape = [n, count[0] * count[1], per_row];
        let (size, image) = (crate::layout::numel(&shape)?, channels * height * width);
        with_float!(x.dtype(), T => {
            let x = x.to_contiguous();
            let data = flat::<T>(&x).expect("made contiguous");
            let rows = shape[1] * per_row;
            let out = build(size, rows.max(1), |at, part: &mut [T]| {
                let pixels = &data[at / rows * image..];
                each_run([channels, height, width], windows, count, |from, to, len| {
                    // Runs are short, and a loop beats a call to memcpy.
                    for (slot, &v) in part[to..to + len].iter_mut().zip(&pixels[from..from + len]) {
                        *slot = v;
                    }
                });
            });
            Tensor::from_vec(out, &shape)
        })
    }

    fn fold(
        &self,
        rows: &Tensor,
        images: &[usize],
        windows: &Windows,
        count: [usize; 2],
    ) -> Result<Tensor> {
        let &[_, channels, height, width] = images else { unreachable!("ops checks this") };
        let (size, image) = (crate::layout::numel(images)?, channels * height * width);
        let per_image = count[0] * count[1] * channels * windows.kernel[0] * windows.kernel[1];
        with_float!(rows.dtype(), T => {
            let rows = rows.to_contiguous();
            let data = flat::<T>(&rows).expect("made contiguous");
            let out = build(size, image.max(1), |at, part: &mut [T]| {
                let source = &data[at / image * per_image..];
                each_run([channels, height, width], windows, count, |to, from, len| {
                    for (slot, &v) in part[to..to + len].iter_mut().zip(&source[from..from + len]) {
                        *slot += v;
                    }
                });
            });
            Tensor::from_vec(out, images)
        })
    }

    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor> {
        if x.dtype() == DType::I64 {
            let (name, f): (_, fn(i64) -> Option<i64>) = match op {
                UnaryOp::Neg => ("neg", i64::checked_neg),
                UnaryOp::Abs => ("abs", i64::checked_abs),
                other => unreachable!("ops never sends int64 to {other:?}"),
            };
            let out = x.to_vec::<i64>()?.into_iter().map(f).collect::<Option<Vec<_>>>();
            return Tensor::from_vec(out.ok_or_else(|| overflow(name))?, x.shape());
        }
        with_float!(x.dtype(), T => map1(x, <T as Float>::unary(op)))
    }

    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if a.dtype() == DType::I64 {
            return match op {
                BinaryOp::Add => checked2("add", a, b, i64::checked_add),
                BinaryOp::Sub => checked2("sub", a, b, i64::checked_sub),
                BinaryOp::Mul => checked2("mul", a, b, i64::checked_mul),
                other => unreachable!("ops never sends int64 to {other:?}"),
            };
        }
        with_float!(a.dtype(), T => match op {
            BinaryOp::Add => map2(a, b, |x: T, y| x + y),
            BinaryOp::Sub => map2(a, b, |x: T, y| x - y),
            BinaryOp::Mul => map2(a, b, |x: T, y| x * y),
            BinaryOp::Div => map2(a, b, |x: T, y| x / y),
            BinaryOp::Pow => map2(a, b, T::powf),
        })
    }

    fn mask(&self, x: &Tensor, dtype: DType) -> Result<Tensor> {
        with_float!(dtype, T => map1(x, |on: bool| if on { T::from_f64(1.0) } else { T::default() }))
    }

    fn compare(&self, op: CompareOp, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        with_dtype!(a.dtype(), T => compare::<T>(op, a, b))
    }

    fn choose(&self, mask: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        with_dtype!(a.dtype(), T => {
            let (m, x, y) = (mask.data::<bool>(), a.data::<T>(), b.data::<T>());
            let mut out = Vec::with_capacity(mask.numel());
            walk([mask.layout(), a.layout(), b.layout()], |[h, i, j], len, [r, s, t]| {
                let pick = |(&m, (&p, &q)): (&bool, (&T, &T))| if m { p } else { q };
                match (r, s, t) {
                    // The usual cases: two full rows, or one row and one fixed value.
                    (1, 1, 1) => {
                        let sides = x[i..i + len].iter().zip(&y[j..j + len]);
                        out.extend(m[h..h + len].iter().zip(sides).map(pick));
                    }
                    (1, 0, 1) => {
                        let sides = y[j..j + len].iter().map(|q| (&x[i], q));
                        out.extend(m[h..h + len].iter().zip(sides).map(pick));
                    }
                    (1, 1, 0) => {
                        let sides = x[i..i + len].iter().map(|p| (p, &y[j]));
                        out.extend(m[h..h + len].iter().zip(sides).map(pick));
                    }
                    _ => out.extend((0..len).map(|k| {
                        if m[at(h, k, r)] { x[at(i, k, s)] } else { y[at(j, k, t)] }
                    })),
                }
            });
            Tensor::from_vec(out, mask.shape())
        })
    }

    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[bool]) -> Result<Tensor> {
        if x.dtype() == DType::I64 {
            return reduce_int(op, x, axes);
        }
        with_float!(x.dtype(), T => reduce_float::<T>(op, x, axes))
    }

    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        with_float!(a.dtype(), T => matmul::<T>(a, b))
    }
}
