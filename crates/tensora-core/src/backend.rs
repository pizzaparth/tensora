//! The line between tensor operations and the code that runs them.
//!
//! `ops` checks inputs and broadcasts. A backend only receives valid work.

use std::fmt;

use crate::cpu::Cpu;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// Where a tensor lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
}

impl Device {
    pub(crate) fn backend(self) -> &'static dyn Backend {
        match self {
            Device::Cpu => &Cpu,
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Cpu => f.write_str("cpu"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Sin,
    Cos,
    Tanh,
    Erf,
    Relu,
    Sigmoid,
    Softplus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Min,
    Max,
}

/// Rectangular windows that slide over images, for convolution and pooling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Windows {
    /// Height and width of a window.
    pub kernel: [usize; 2],
    /// Distance between neighbouring windows.
    pub stride: [usize; 2],
    /// Rows and columns of zeros added on each side of the image.
    pub padding: [usize; 2],
}

impl Windows {
    /// Number of window positions down and across an image.
    pub fn count(&self, op: &str, image: [usize; 2]) -> Result<[usize; 2]> {
        if self.kernel.contains(&0) || self.stride.contains(&0) {
            return Err(Error::Value(format!("{op}: kernel and stride must be at least 1")));
        }
        let mut out = [0; 2];
        for i in 0..2 {
            let room = image[i] + 2 * self.padding[i];
            let free = room.checked_sub(self.kernel[i]).ok_or_else(|| {
                Error::Shape(format!(
                    "{op}: kernel {:?} does not fit an image of {image:?} with padding {:?}",
                    self.kernel, self.padding
                ))
            })?;
            out[i] = free / self.stride[i] + 1;
        }
        Ok(out)
    }
}

/// Kernels for one kind of device.
pub(crate) trait Backend {
    /// `x` is numeric, and a float for everything except `Neg` and `Abs`.
    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor>;

    /// Inputs share a numeric dtype and a shape. `Div` and `Pow` get floats.
    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// Turns a bool tensor into ones and zeros of a float dtype.
    fn mask(&self, x: &Tensor, dtype: DType) -> Result<Tensor>;

    /// Inputs share a dtype and a shape. Bools only support `Eq` and `Ne`.
    fn compare(&self, op: CompareOp, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// Takes `a` where the bool `mask` is true and `b` elsewhere.
    fn choose(&self, mask: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// Reduces the axes marked true and keeps them with size one.
    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[bool]) -> Result<Tensor>;

    /// Float matrices with equal batch axes and matching inner sizes.
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// Copies every window of float images (n, channels, height, width) into a
    /// row of the result, shaped (n, windows, channels * kernel size).
    fn unfold(&self, x: &Tensor, windows: &Windows, count: [usize; 2]) -> Result<Tensor>;

    /// Reverse of `unfold`: adds every row back to its place in the images.
    fn fold(
        &self,
        rows: &Tensor,
        images: &[usize],
        windows: &Windows,
        count: [usize; 2],
    ) -> Result<Tensor>;
}
