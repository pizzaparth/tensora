//! Reverse-mode automatic differentiation.
//!
//! A [`Var`] is a tensor that remembers how it was computed. Each operation
//! stores its parents and a function that turns the gradient of the result
//! into gradients of the parents. [`Var::backward`] runs these functions from
//! the result back to the leaves.
//!
//! Tensors never change once created, so a backward function can keep the
//! values it needs without copying them, and they cannot go stale.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::backend::{CompareOp, Windows};
use crate::dtype::{DType, Scalar};
use crate::error::{Error, Result};
use crate::layout::{Layout, axis_index};
use crate::tensor::Tensor;

thread_local! {
    static RECORDING: Cell<bool> = const { Cell::new(true) };
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// True if operations on this thread are being recorded.
pub fn is_recording() -> bool {
    RECORDING.get()
}

/// Turns recording on or off for this thread and returns the old setting.
pub fn set_recording(on: bool) -> bool {
    RECORDING.replace(on)
}

/// Maps the gradient of a result to one gradient per parent.
type Backward = Box<dyn Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync>;

enum History {
    /// Created by the user, not by a recorded operation.
    Leaf,
    Recorded {
        parents: Vec<Var>,
        backward: Backward,
    },
    /// Was recorded, but `backward` has released the graph.
    Freed,
}

struct Inner {
    /// Grows with every new node, so parents always have smaller ids.
    id: u64,
    op: &'static str,
    value: Mutex<Tensor>,
    requires_grad: AtomicBool,
    grad: Mutex<Option<Tensor>>,
    history: Mutex<History>,
}

/// A tensor that takes part in differentiation. Clones are the same node.
#[derive(Clone)]
pub struct Var(Arc<Inner>);

/// One node of a computation graph, for inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeInfo {
    pub id: u64,
    pub op: &'static str,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub requires_grad: bool,
    pub parents: Vec<u64>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Every critical section is a plain read or replacement.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Drop for Inner {
    /// Releases long chains in a loop. The default recursive drop would
    /// overflow the stack on graphs with many thousands of steps.
    fn drop(&mut self) {
        let mut pending = take_parents(&self.history);
        while let Some(var) = pending.pop() {
            if let Some(inner) = Arc::into_inner(var.0) {
                pending.extend(take_parents(&inner.history));
            }
        }
    }
}

fn take_parents(history: &Mutex<History>) -> Vec<Var> {
    let mut history = lock(history);
    match std::mem::replace(&mut *history, History::Freed) {
        History::Recorded { parents, .. } => parents,
        History::Leaf => {
            *history = History::Leaf;
            vec![]
        }
        History::Freed => vec![],
    }
}

impl From<Tensor> for Var {
    fn from(value: Tensor) -> Var {
        Var::node("leaf", value, false, History::Leaf)
    }
}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Var").field("op", &self.0.op).field("value", &self.value()).finish()
    }
}

impl Var {
    fn node(op: &'static str, value: Tensor, requires_grad: bool, history: History) -> Var {
        Var(Arc::new(Inner {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            op,
            value: Mutex::new(value),
            requires_grad: AtomicBool::new(requires_grad),
            grad: Mutex::new(None),
            history: Mutex::new(history),
        }))
    }

    /// Wraps the result of an operation and records it if a parent needs it.
    fn record(
        op: &'static str,
        value: Tensor,
        parents: &[&Var],
        backward: impl Fn(&Tensor) -> Result<Vec<Option<Tensor>>> + Send + Sync + 'static,
    ) -> Var {
        if !is_recording() || !parents.iter().any(|p| p.requires_grad()) {
            return value.into();
        }
        let parents = parents.iter().map(|&p| p.clone()).collect();
        Var::node(op, value, true, History::Recorded { parents, backward: Box::new(backward) })
    }

    /// `record` for operations with one parent.
    fn record1(
        &self,
        op: &'static str,
        value: Tensor,
        backward: impl Fn(&Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Var {
        Var::record(op, value, &[self], move |g| Ok(vec![Some(backward(g)?)]))
    }

    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub fn value(&self) -> Tensor {
        lock(&self.0.value).clone()
    }

    pub fn shape(&self) -> Vec<usize> {
        lock(&self.0.value).shape().to_vec()
    }

    pub fn dtype(&self) -> DType {
        lock(&self.0.value).dtype()
    }

    pub fn is_leaf(&self) -> bool {
        matches!(*lock(&self.0.history), History::Leaf)
    }

    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad.load(Ordering::Relaxed)
    }

    /// Marks a leaf as something to differentiate with respect to.
    pub fn set_requires_grad(&self, on: bool) -> Result<()> {
        if !self.is_leaf() {
            return Err(Error::Value(
                "requires_grad: only a leaf can be changed. Use detach first".into(),
            ));
        }
        if on && !self.dtype().is_float() {
            return Err(Error::DType(format!(
                "requires_grad: only float tensors have gradients, got {}",
                self.dtype()
            )));
        }
        self.0.requires_grad.store(on, Ordering::Relaxed);
        Ok(())
    }

    /// Gradient collected by `backward`, if there is one.
    pub fn grad(&self) -> Option<Tensor> {
        lock(&self.0.grad).clone()
    }

    pub fn set_grad(&self, grad: Option<Tensor>) -> Result<()> {
        if let Some(grad) = &grad {
            self.check_like("grad", grad)?;
        }
        *lock(&self.0.grad) = grad;
        Ok(())
    }

    fn check_like(&self, op: &str, other: &Tensor) -> Result<()> {
        if other.shape() != self.shape() {
            return Err(Error::Shape(format!(
                "{op}: expected shape {:?}, got {:?}",
                self.shape(),
                other.shape()
            )));
        }
        if other.dtype() != self.dtype() {
            return Err(Error::DType(format!(
                "{op}: expected dtype {}, got {}",
                self.dtype(),
                other.dtype()
            )));
        }
        Ok(())
    }

    /// The same value without its history.
    pub fn detach(&self) -> Var {
        self.value().into()
    }

    /// Replaces the value of a leaf. This is how optimizers update parameters.
    ///
    /// The change is not recorded, so a leaf that requires a gradient can only
    /// be changed while recording is off. Graphs built earlier keep the old
    /// value and still give correct gradients.
    pub fn assign(&self, value: Tensor) -> Result<()> {
        if !self.is_leaf() {
            return Err(Error::Value("assign: only a leaf can be changed".into()));
        }
        if self.requires_grad() && is_recording() {
            return Err(Error::Value(
                "assign: this tensor requires a gradient. Change it inside no_grad".into(),
            ));
        }
        self.check_like("assign", &value)?;
        *lock(&self.0.value) = value;
        Ok(())
    }

    /// Every node that led to this one, including itself, newest first.
    fn ancestors(&self) -> Vec<Var> {
        let mut seen = HashSet::from([self.id()]);
        let mut found = vec![self.clone()];
        let mut next = 0;
        while next < found.len() {
            let mut fresh = vec![];
            if let History::Recorded { parents, .. } = &*lock(&found[next].0.history) {
                fresh.extend(parents.iter().filter(|p| seen.insert(p.id())).cloned());
            }
            found.extend(fresh);
            next += 1;
        }
        // A parent is always older than its result, so ids give a valid order.
        found.sort_unstable_by_key(|var| std::cmp::Reverse(var.id()));
        found
    }

    /// Describes the computation graph behind this node, oldest node first.
    pub fn graph(&self) -> Vec<NodeInfo> {
        let describe = |var: &Var| NodeInfo {
            id: var.id(),
            op: var.0.op,
            shape: var.shape(),
            dtype: var.dtype(),
            requires_grad: var.requires_grad(),
            parents: match &*lock(&var.0.history) {
                History::Recorded { parents, .. } => parents.iter().map(Var::id).collect(),
                _ => vec![],
            },
        };
        self.ancestors().iter().rev().map(describe).collect()
    }

    /// Adds the gradient of this value to every leaf that requires one.
    ///
    /// `seed` is the gradient of the final objective with respect to this
    /// value. It may be left out for a single element, where it is 1. The graph
    /// is released afterwards unless `retain_graph` is set.
    pub fn backward(&self, seed: Option<Tensor>, retain_graph: bool) -> Result<()> {
        if !self.requires_grad() {
            return Err(Error::Value(
                "backward: nothing here requires a gradient. Set requires_grad on an input".into(),
            ));
        }
        let seed = match seed {
            Some(seed) => {
                self.check_like("backward", &seed)?;
                seed
            }
            None if self.value().numel() == 1 => {
                Tensor::full(&self.shape(), Scalar::Float(1.0), self.dtype())?
            }
            None => {
                return Err(Error::Shape(format!(
                    "backward: shape {:?} is not a single element. Pass a gradient or reduce it",
                    self.shape()
                )));
            }
        };
        let order = self.ancestors();
        // Checked before any gradient is written, so a failure changes nothing.
        if order.iter().any(|var| matches!(*lock(&var.0.history), History::Freed)) {
            return Err(Error::Value(
                "backward: this graph was already released. Use retain_graph on the first call"
                    .into(),
            ));
        }

        let mut grads = HashMap::from([(self.id(), seed)]);
        let mut leaves = vec![];
        for var in &order {
            let Some(grad) = grads.remove(&var.id()) else { continue };
            let history = lock(&var.0.history);
            let History::Recorded { parents, backward } = &*history else {
                leaves.push((var, grad));
                continue;
            };
            for (parent, part) in parents.iter().zip(backward(&grad)?) {
                let Some(part) = part.filter(|_| parent.requires_grad()) else { continue };
                debug_assert_eq!(part.shape(), parent.shape(), "gradient of {}", var.0.op);
                let total = match grads.remove(&parent.id()) {
                    Some(sum) => sum.add(&part)?,
                    None => part,
                };
                grads.insert(parent.id(), total);
            }
        }
        for (leaf, grad) in leaves {
            let mut slot = lock(&leaf.0.grad);
            let total = match slot.take() {
                Some(sum) => sum.add(&grad)?,
                None => grad.to_contiguous(),
            };
            *slot = Some(total);
        }
        if !retain_graph {
            // Kept alive until the end, so that nothing is dropped under a lock.
            let _parents = order.iter().map(|var| take_parents(&var.0.history)).collect::<Vec<_>>();
        }
        Ok(())
    }
}

/// Undoes broadcasting: adds up the copies until the gradient fits `shape`.
fn unbroadcast(grad: &Tensor, shape: &[usize]) -> Result<Tensor> {
    let missing = grad.ndim() - shape.len();
    let axes = (0..grad.ndim())
        .filter(|&i| i < missing || (shape[i - missing] == 1 && grad.shape()[i] != 1))
        .map(|i| i as isize)
        .collect::<Vec<_>>();
    if axes.is_empty() {
        return Ok(grad.clone());
    }
    grad.sum(Some(&axes), true)?.reshape(&signed(shape))
}

fn signed(shape: &[usize]) -> Vec<isize> {
    shape.iter().map(|&n| n as isize).collect()
}

/// `shape` with the reduced axes set to one.
fn kept(shape: &[usize], axes: Option<&[isize]>) -> Result<Vec<isize>> {
    let mut out = signed(shape);
    match axes {
        None => out.fill(1),
        Some(axes) => {
            for &axis in axes {
                out[axis_index("reduce", axis, shape.len())?] = 1;
            }
        }
    }
    Ok(out)
}

/// A one-element tensor with the dtype of `like`.
fn number(value: f64, like: &Tensor) -> Result<Tensor> {
    Tensor::scalar(Scalar::Float(value), like.dtype())
}

/// `x` with zeros wherever `mask` is true.
fn zero_where(mask: &Tensor, x: &Tensor) -> Result<Tensor> {
    Tensor::choose(mask, &number(0.0, x)?, x)
}

impl Var {
    pub fn add(&self, other: &Var) -> Result<Var> {
        let (a, b) = (self.shape(), other.shape());
        let out = self.value().add(&other.value())?;
        Ok(Var::record("add", out, &[self, other], move |g| {
            Ok(vec![Some(unbroadcast(g, &a)?), Some(unbroadcast(g, &b)?)])
        }))
    }

    pub fn sub(&self, other: &Var) -> Result<Var> {
        let (a, b) = (self.shape(), other.shape());
        let out = self.value().sub(&other.value())?;
        Ok(Var::record("sub", out, &[self, other], move |g| {
            Ok(vec![Some(unbroadcast(g, &a)?), Some(unbroadcast(&g.neg()?, &b)?)])
        }))
    }

    pub fn mul(&self, other: &Var) -> Result<Var> {
        let (a, b) = (self.value(), other.value());
        let needs = [self.requires_grad(), other.requires_grad()];
        let out = a.mul(&b)?;
        Ok(Var::record("mul", out, &[self, other], move |g| {
            Ok(vec![
                needs[0].then(|| unbroadcast(&g.mul(&b)?, a.shape())).transpose()?,
                needs[1].then(|| unbroadcast(&g.mul(&a)?, b.shape())).transpose()?,
            ])
        }))
    }

    pub fn div(&self, other: &Var) -> Result<Var> {
        let (a, b) = (self.shape(), other.value());
        let needs = [self.requires_grad(), other.requires_grad()];
        let out = self.value().div(&b)?;
        let quotient = out.clone();
        Ok(Var::record("div", out, &[self, other], move |g| {
            let scaled = g.div(&b)?;
            Ok(vec![
                needs[0].then(|| unbroadcast(&scaled, &a)).transpose()?,
                needs[1]
                    .then(|| unbroadcast(&scaled.mul(&quotient)?.neg()?, b.shape()))
                    .transpose()?,
            ])
        }))
    }

    /// Power. The gradient at a zero base or exponent is taken as zero where
    /// the formula would give NaN although the limit is finite.
    pub fn pow(&self, other: &Var) -> Result<Var> {
        let (a, b) = (self.value(), other.value());
        let needs = [self.requires_grad(), other.requires_grad()];
        let out = a.pow(&b)?;
        let power = out.clone();
        Ok(Var::record("pow", out, &[self, other], move |g| {
            let zero = number(0.0, g)?;
            let base = || {
                let slope = b.mul(&a.pow(&b.sub(&number(1.0, g)?)?)?)?;
                let slope = zero_where(&b.compare(CompareOp::Eq, &zero)?, &slope)?;
                unbroadcast(&g.mul(&slope)?, a.shape())
            };
            let exponent = || {
                let slope = power.mul(&a.log()?)?;
                let slope = zero_where(&a.compare(CompareOp::Eq, &zero)?, &slope)?;
                unbroadcast(&g.mul(&slope)?, b.shape())
            };
            Ok(vec![needs[0].then(base).transpose()?, needs[1].then(exponent).transpose()?])
        }))
    }

    pub fn neg(&self) -> Result<Var> {
        Ok(self.record1("neg", self.value().neg()?, |g| g.neg()))
    }

    /// Absolute value. The gradient at zero is zero.
    pub fn abs(&self) -> Result<Var> {
        let x = self.value();
        Ok(self.record1("abs", x.abs()?, move |g| {
            let zero = number(0.0, g)?;
            let falling = Tensor::choose(&x.compare(CompareOp::Lt, &zero)?, &g.neg()?, g)?;
            zero_where(&x.compare(CompareOp::Eq, &zero)?, &falling)
        }))
    }

    pub fn exp(&self) -> Result<Var> {
        let out = self.value().exp()?;
        Ok(self.record1("exp", out.clone(), move |g| g.mul(&out)))
    }

    /// Natural logarithm.
    pub fn log(&self) -> Result<Var> {
        let x = self.value();
        Ok(self.record1("log", x.log()?, move |g| g.div(&x)))
    }

    pub fn sqrt(&self) -> Result<Var> {
        let out = self.value().sqrt()?;
        Ok(self.record1("sqrt", out.clone(), move |g| g.div(&out.add(&out)?)))
    }

    pub fn sin(&self) -> Result<Var> {
        let x = self.value();
        Ok(self.record1("sin", x.sin()?, move |g| g.mul(&x.cos()?)))
    }

    pub fn cos(&self) -> Result<Var> {
        let x = self.value();
        Ok(self.record1("cos", x.cos()?, move |g| g.mul(&x.sin()?)?.neg()))
    }

    pub fn tanh(&self) -> Result<Var> {
        let out = self.value().tanh()?;
        Ok(self.record1("tanh", out.clone(), move |g| g.sub(&g.mul(&out)?.mul(&out)?)))
    }

    /// Error function.
    pub fn erf(&self) -> Result<Var> {
        let x = self.value();
        Ok(self.record1("erf", x.erf()?, move |g| {
            let bell = x.mul(&x)?.neg()?.exp()?;
            g.mul(&bell.mul(&number(std::f64::consts::FRAC_2_SQRT_PI, g)?)?)
        }))
    }

    /// `max(x, 0)`. The gradient at zero is zero.
    pub fn relu(&self) -> Result<Var> {
        let x = self.value();
        Ok(self.record1("relu", x.relu()?, move |g| {
            zero_where(&x.compare(CompareOp::Le, &number(0.0, g)?)?, g)
        }))
    }

    pub fn sigmoid(&self) -> Result<Var> {
        let out = self.value().sigmoid()?;
        Ok(self.record1("sigmoid", out.clone(), move |g| {
            let part = g.mul(&out)?;
            part.sub(&part.mul(&out)?)
        }))
    }

    /// `log(1 + exp(x))`, without overflow for large inputs.
    pub fn softplus(&self) -> Result<Var> {
        let x = self.value();
        Ok(self.record1("softplus", x.softplus()?, move |g| g.mul(&x.sigmoid()?)))
    }

    /// Logarithm of the softmax along an axis, without overflow.
    pub fn log_softmax(&self, axis: isize) -> Result<Var> {
        let out = self.value().log_softmax(axis)?;
        Ok(self.record1("log_softmax", out.clone(), move |g| {
            g.sub(&out.exp()?.mul(&g.sum(Some(&[axis]), true)?)?)
        }))
    }

    /// Compares element by element. The result has no gradient.
    pub fn compare(&self, op: CompareOp, other: &Var) -> Result<Var> {
        Ok(self.value().compare(op, &other.value())?.into())
    }

    /// Takes `a` where the mask is true and `b` elsewhere.
    pub fn choose(mask: &Var, a: &Var, b: &Var) -> Result<Var> {
        let (mask, x, y) = (mask.value(), a.shape(), b.shape());
        let out = Tensor::choose(&mask, &a.value(), &b.value())?;
        Ok(Var::record("where", out, &[a, b], move |g| {
            let zero = number(0.0, g)?;
            Ok(vec![
                Some(unbroadcast(&Tensor::choose(&mask, g, &zero)?, &x)?),
                Some(unbroadcast(&Tensor::choose(&mask, &zero, g)?, &y)?),
            ])
        }))
    }

    pub fn sum(&self, axes: Option<&[isize]>, keepdim: bool) -> Result<Var> {
        let x = self.value();
        let out = x.sum(axes, keepdim)?;
        let (shape, kept) = (x.shape().to_vec(), kept(x.shape(), axes)?);
        Ok(self.record1("sum", out, move |g| g.reshape(&kept)?.broadcast_to(&shape)))
    }

    pub fn mean(&self, axes: Option<&[isize]>, keepdim: bool) -> Result<Var> {
        let x = self.value();
        let out = x.mean(axes, keepdim)?;
        let (shape, kept) = (x.shape().to_vec(), kept(x.shape(), axes)?);
        let share = out.numel() as f64 / x.numel().max(1) as f64;
        Ok(self.record1("mean", out, move |g| {
            g.mul(&number(share, g)?)?.reshape(&kept)?.broadcast_to(&shape)
        }))
    }

    /// Smallest element. Equal elements share the gradient evenly.
    pub fn min(&self, axes: Option<&[isize]>, keepdim: bool) -> Result<Var> {
        let out = self.value().min(axes, keepdim)?;
        self.extreme("min", out, axes)
    }

    /// Largest element. Equal elements share the gradient evenly.
    pub fn max(&self, axes: Option<&[isize]>, keepdim: bool) -> Result<Var> {
        let out = self.value().max(axes, keepdim)?;
        self.extreme("max", out, axes)
    }

    fn extreme(&self, op: &'static str, out: Tensor, axes: Option<&[isize]>) -> Result<Var> {
        let x = self.value();
        let kept = kept(x.shape(), axes)?;
        let axes = axes.map(<[isize]>::to_vec);
        let best = out.reshape(&kept)?;
        Ok(self.record1(op, out, move |g| {
            let hit = x.compare(CompareOp::Eq, &best)?.to_dtype(g.dtype())?;
            let share = hit.div(&hit.sum(axes.as_deref(), true)?)?;
            share.mul(&g.reshape(&kept)?)
        }))
    }

    /// Matrix product over the last two axes. Earlier axes broadcast.
    pub fn matmul(&self, other: &Var) -> Result<Var> {
        let (a, b) = (self.value(), other.value());
        let needs = [self.requires_grad(), other.requires_grad()];
        let out = a.matmul(&b)?;
        Ok(Var::record("matmul", out, &[self, other], move |g| {
            let left = || unbroadcast(&g.matmul(&b.transpose(-1, -2)?)?, a.shape());
            let right = || unbroadcast(&a.transpose(-1, -2)?.matmul(g)?, b.shape());
            Ok(vec![needs[0].then(left).transpose()?, needs[1].then(right).transpose()?])
        }))
    }

    /// Inner product of two vectors.
    pub fn dot(&self, other: &Var) -> Result<Var> {
        let (a, b) = (self.value(), other.value());
        let out = a.dot(&b)?;
        Ok(Var::record("dot", out, &[self, other], move |g| {
            Ok(vec![Some(g.mul(&b)?), Some(g.mul(&a)?)])
        }))
    }

    /// Euclidean norm over all elements. The gradient of a zero tensor is zero.
    pub fn norm(&self) -> Result<Var> {
        let x = self.value();
        let out = x.norm()?;
        let length = out.clone();
        Ok(self.record1("norm", out, move |g| {
            let empty = length.compare(CompareOp::Eq, &number(0.0, g)?)?;
            zero_where(&empty, &g.mul(&x)?.div(&length)?)
        }))
    }

    /// Sum of the main diagonal of a matrix.
    pub fn trace(&self) -> Result<Var> {
        self.diagonal()?.sum(None, false)
    }

    /// Solves `self @ x = b`.
    pub fn solve(&self, b: &Var) -> Result<Var> {
        let a = self.value();
        let out = a.solve(&b.value())?;
        let x = out.clone();
        Ok(Var::record("solve", out, &[self, b], move |g| {
            let right = a.transpose(0, 1)?.solve(g)?;
            let columns = |t: &Tensor| t.reshape(&[t.shape()[0] as isize, width(t)]);
            let left = columns(&right)?.matmul(&columns(&x)?.transpose(0, 1)?)?.neg()?;
            Ok(vec![Some(left), Some(right)])
        }))
    }

    /// Converts the elements. Gradients pass between the two float types only.
    pub fn to_dtype(&self, dtype: DType) -> Result<Var> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        let (from, out) = (self.dtype(), self.value().to_dtype(dtype)?);
        if !dtype.is_float() {
            return Ok(out.into());
        }
        Ok(self.record1("to", out, move |g| g.to_dtype(from)))
    }

    pub fn reshape(&self, shape: &[isize]) -> Result<Var> {
        let from = signed(&self.shape());
        Ok(self.record1("reshape", self.value().reshape(shape)?, move |g| g.reshape(&from)))
    }

    pub fn permute(&self, axes: &[isize]) -> Result<Var> {
        let out = self.value().permute(axes)?;
        let mut back = vec![0; axes.len()];
        for (to, &from) in axes.iter().enumerate() {
            back[axis_index("permute", from, axes.len())?] = to as isize;
        }
        Ok(self.record1("permute", out, move |g| g.permute(&back)))
    }

    pub fn transpose(&self, a: isize, b: isize) -> Result<Var> {
        Ok(self.record1("transpose", self.value().transpose(a, b)?, move |g| g.transpose(a, b)))
    }

    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Var> {
        let from = self.shape();
        let out = self.value().broadcast_to(shape)?;
        Ok(self.record1("broadcast_to", out, move |g| unbroadcast(g, &from)))
    }

    pub fn unsqueeze(&self, axis: isize) -> Result<Var> {
        let from = signed(&self.shape());
        Ok(self.record1("unsqueeze", self.value().unsqueeze(axis)?, move |g| g.reshape(&from)))
    }

    pub fn squeeze(&self, axis: isize) -> Result<Var> {
        let from = signed(&self.shape());
        Ok(self.record1("squeeze", self.value().squeeze(axis)?, move |g| g.reshape(&from)))
    }

    /// Keeps `len` elements of an axis, from `start` in steps of `step`.
    pub fn slice(&self, axis: isize, start: usize, len: usize, step: isize) -> Result<Var> {
        self.window(
            "slice",
            |l| l.slice(axis, start, len, step),
            |t| t.slice(axis, start, len, step),
        )
    }

    /// Picks one index of an axis and removes the axis.
    pub fn select(&self, axis: isize, index: isize) -> Result<Var> {
        self.window("select", |l| l.select(axis, index), |t| t.select(axis, index))
    }

    /// Main diagonal of a matrix.
    pub fn diagonal(&self) -> Result<Var> {
        self.window("diagonal", Layout::diagonal, Tensor::diagonal)
    }

    /// A view of some elements. Its gradient goes back to the same positions
    /// of an otherwise zero tensor, which the same change of layout finds.
    fn window(
        &self,
        op: &'static str,
        layout: impl Fn(&Layout) -> Result<Layout>,
        view: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Var> {
        let shape = self.shape();
        let target = layout(&Layout::contiguous(&shape))?;
        Ok(self.record1(op, view(&self.value())?, move |g| g.place(&shape, &target)))
    }

    /// Copies sliding windows out of images. See [`Tensor::unfold`].
    pub fn unfold(&self, windows: &Windows) -> Result<Var> {
        let (shape, windows) = (self.shape(), *windows);
        let out = self.value().unfold(&windows)?;
        Ok(self.record1("unfold", out, move |g| g.fold(&shape, &windows)))
    }

    /// Joins tensors along an existing axis.
    pub fn concat(parts: &[Var], axis: isize) -> Result<Var> {
        let values = parts.iter().map(Var::value).collect::<Vec<_>>();
        let out = Tensor::concat(&values, axis)?;
        let sizes = values
            .iter()
            .map(|v| Ok(v.shape()[axis_index("concat", axis, v.ndim())?]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Var::record("concat", out, &parts.iter().collect::<Vec<_>>(), move |g| {
            let mut start = 0;
            let mut cut = |&size: &usize| {
                // An empty part may start past the end, where only zero is valid.
                let part = g.slice(axis, if size == 0 { 0 } else { start }, size, 1)?;
                start += size;
                Ok(Some(part))
            };
            sizes.iter().map(&mut cut).collect()
        }))
    }

    /// Position of the largest element along an axis. It has no gradient.
    pub fn argmax(&self, axis: isize) -> Result<Var> {
        Ok(self.value().argmax(axis)?.into())
    }

    /// Copies the listed positions of an axis, in order.
    pub fn index_select(&self, axis: isize, indices: &Tensor) -> Result<Var> {
        let shape = self.shape();
        let out = self.value().index_select(axis, indices)?;
        let indices = indices.clone();
        Ok(self.record1("index_select", out, move |g| g.index_add(&shape, axis, &indices)))
    }
}

fn width(t: &Tensor) -> isize {
    t.shape().get(1).map_or(1, |&n| n as isize)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(data: &[f64]) -> Var {
        let var = Var::from(Tensor::from_vec(data.to_vec(), &[data.len()]).unwrap());
        var.set_requires_grad(true).unwrap();
        var
    }

    fn grad(var: &Var) -> Vec<f64> {
        var.grad().expect("has a gradient").to_vec().unwrap()
    }

    #[test]
    fn shared_nodes_add_up() {
        // y = (x * x) + (x * x), with the square used twice.
        let x = leaf(&[3.0]);
        let square = x.mul(&x).unwrap();
        square.add(&square).unwrap().backward(None, false).unwrap();
        assert_eq!(grad(&x), [12.0]);
    }

    #[test]
    fn gradients_accumulate_across_calls() {
        let x = leaf(&[2.0]);
        for _ in 0..2 {
            x.mul(&x).unwrap().backward(None, false).unwrap();
        }
        assert_eq!(grad(&x), [8.0]);
        x.set_grad(None).unwrap();
        assert!(x.grad().is_none());
    }

    #[test]
    fn a_released_graph_cannot_be_used_again() {
        let x = leaf(&[2.0]);
        let y = x.exp().unwrap();
        y.backward(None, true).unwrap();
        y.backward(None, false).unwrap();
        let before = grad(&x);
        let error = y.backward(None, false).unwrap_err().to_string();
        assert!(error.contains("already released"), "{error}");
        // The same holds for a new result built on the released part.
        assert!(y.mul(&x).unwrap().backward(None, false).is_err());
        assert_eq!(grad(&x), before);
    }

    #[test]
    fn a_leaf_can_be_its_own_objective() {
        let x = leaf(&[2.0]);
        x.backward(None, false).unwrap();
        x.backward(None, false).unwrap();
        assert_eq!(grad(&x), [2.0]);
    }

    #[test]
    fn larger_results_need_a_seed() {
        let x = leaf(&[1.0, 2.0]);
        let y = x.mul(&x).unwrap();
        assert!(matches!(y.backward(None, false), Err(Error::Shape(_))));
        let wrong = Tensor::from_vec(vec![1.0f64], &[1]).unwrap();
        assert!(y.backward(Some(wrong), false).is_err());
        let seed = Tensor::from_vec(vec![1.0f64, 10.0], &[2]).unwrap();
        y.backward(Some(seed), false).unwrap();
        assert_eq!(grad(&x), [2.0, 40.0]);
    }

    #[test]
    fn nothing_is_recorded_while_recording_is_off() {
        let x = leaf(&[1.0]);
        let old = set_recording(false);
        let y = x.exp().unwrap();
        set_recording(old);
        assert!(!y.requires_grad() && y.is_leaf());
        assert!(y.backward(None, false).is_err());
    }

    #[test]
    fn assignment_does_not_disturb_an_older_graph() {
        let x = leaf(&[3.0]);
        let y = x.mul(&x).unwrap();
        let new = Tensor::from_vec(vec![100.0f64], &[1]).unwrap();
        assert!(x.assign(new.clone()).is_err());
        assert!(y.assign(new.clone()).is_err());
        let old = set_recording(false);
        x.assign(new).unwrap();
        set_recording(old);
        y.backward(None, false).unwrap();
        assert_eq!(grad(&x), [6.0]);
        assert_eq!(x.value().to_vec::<f64>().unwrap(), [100.0]);
    }

    #[test]
    fn long_chains_do_not_overflow_the_stack() {
        let x = leaf(&[1.0]);
        let mut y = x.clone();
        for _ in 0..200_000 {
            y = y.neg().unwrap();
        }
        y.backward(None, true).unwrap();
        assert_eq!(grad(&x), [1.0]);
        drop(y);
    }

    #[test]
    fn only_float_leaves_can_require_gradients() {
        let ints = Var::from(Tensor::from_vec(vec![1i64], &[1]).unwrap());
        assert!(matches!(ints.set_requires_grad(true), Err(Error::DType(_))));
        let y = leaf(&[1.0]).exp().unwrap();
        assert!(y.set_requires_grad(false).is_err());
    }

    #[test]
    fn the_graph_lists_parents_before_results() {
        let x = leaf(&[1.0]);
        let y = x.exp().unwrap();
        let z = y.mul(&x).unwrap();
        let graph = z.graph();
        let ops = graph.iter().map(|n| n.op).collect::<Vec<_>>();
        assert_eq!(ops, ["leaf", "exp", "mul"]);
        assert_eq!(graph[2].parents, [y.id(), x.id()]);
    }
}
