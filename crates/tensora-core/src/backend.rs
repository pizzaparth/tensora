//! The line between tensor operations and the code that runs them.
//!
//! `ops` checks inputs and broadcasts. A backend only receives valid work.

use std::fmt;

use crate::cpu::Cpu;
use crate::error::Result;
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

/// Kernels for one kind of device.
pub(crate) trait Backend {
    /// `x` is numeric, and a float for everything except `Neg` and `Abs`.
    fn unary(&self, op: UnaryOp, x: &Tensor) -> Result<Tensor>;

    /// Inputs share a numeric dtype and a shape. `Div` and `Pow` get floats.
    fn binary(&self, op: BinaryOp, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// Inputs share a dtype and a shape. Bools only support `Eq` and `Ne`.
    fn compare(&self, op: CompareOp, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// Takes `a` where the bool `mask` is true and `b` elsewhere.
    fn choose(&self, mask: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// Reduces the axes marked true and keeps them with size one.
    fn reduce(&self, op: ReduceOp, x: &Tensor, axes: &[bool]) -> Result<Tensor>;

    /// Float matrices with equal batch axes and matching inner sizes.
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;
}
