//! Basic linear algebra built on the tensor operations.

use crate::error::{Error, Result};
use crate::tensor::Tensor;

impl Tensor {
    /// Inner product of two vectors.
    pub fn dot(&self, other: &Tensor) -> Result<Tensor> {
        if self.ndim() != 1 || self.shape() != other.shape() {
            return Err(Error::Shape(format!(
                "dot: needs two vectors of the same length, got {:?} and {:?}",
                self.shape(),
                other.shape()
            )));
        }
        self.mul(other)?.sum(None, false)
    }

    /// Euclidean norm over all elements.
    pub fn norm(&self) -> Result<Tensor> {
        self.mul(self)?.sum(None, false)?.sqrt()
    }

    /// Sum of the main diagonal of a matrix.
    pub fn trace(&self) -> Result<Tensor> {
        self.diagonal()?.sum(None, false)
    }

    /// Solves `self @ x = b` for a square matrix and a vector or matrix `b`.
    ///
    /// Uses Gaussian elimination with partial pivoting, in f64.
    pub fn solve(&self, b: &Tensor) -> Result<Tensor> {
        if self.dtype() != b.dtype() || !self.dtype().is_float() {
            return Err(Error::DType(format!(
                "solve: needs two float tensors of the same dtype, got {} and {}",
                self.dtype(),
                b.dtype()
            )));
        }
        let n = self.shape().first().copied().unwrap_or(0);
        let fits = self.shape() == [n, n] && matches!(b.ndim(), 1 | 2) && b.shape()[0] == n;
        if !fits {
            return Err(Error::Shape(format!(
                "solve: needs a square matrix and a matching right side, got {:?} and {:?}",
                self.shape(),
                b.shape()
            )));
        }
        let double = crate::dtype::DType::F64;
        let mut a = self.to_dtype(double)?.to_vec::<f64>()?;
        let mut x = b.to_dtype(double)?.to_vec::<f64>()?;
        let width = b.shape().get(1).copied().unwrap_or(1);

        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))
                .expect("col < n");
            let value = a[pivot * n + col];
            if value == 0.0 || !value.is_finite() {
                return Err(Error::Value("solve: the matrix is singular or not finite".into()));
            }
            if pivot != col {
                (0..n).for_each(|k| a.swap(pivot * n + k, col * n + k));
                (0..width).for_each(|k| x.swap(pivot * width + k, col * width + k));
            }
            for row in col + 1..n {
                let factor = a[row * n + col] / value;
                for k in col..n {
                    a[row * n + k] -= factor * a[col * n + k];
                }
                for k in 0..width {
                    x[row * width + k] -= factor * x[col * width + k];
                }
            }
        }
        for row in (0..n).rev() {
            for k in 0..width {
                let known = (row + 1..n).map(|j| a[row * n + j] * x[j * width + k]).sum::<f64>();
                x[row * width + k] = (x[row * width + k] - known) / a[row * n + row];
            }
        }
        Tensor::from_vec(x, b.shape())?.to_dtype(self.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(data: &[f64], shape: &[usize]) -> Tensor {
        Tensor::from_vec(data.to_vec(), shape).unwrap()
    }

    #[test]
    fn solve_needs_pivoting() {
        let a = matrix(&[0., 1., 2., 0.], &[2, 2]);
        let x = a.solve(&matrix(&[3., 4.], &[2])).unwrap();
        assert_eq!(x.to_vec::<f64>().unwrap(), [2., 3.]);
    }

    #[test]
    fn solve_rejects_bad_systems() {
        let b = matrix(&[1., 2.], &[2]);
        assert!(matches!(matrix(&[1., 2., 2., 4.], &[2, 2]).solve(&b), Err(Error::Value(_))));
        let nan = matrix(&[f64::NAN, 0., 0., 1.], &[2, 2]);
        assert!(matches!(nan.solve(&b), Err(Error::Value(_))));
        assert!(matches!(matrix(&[1., 2.], &[1, 2]).solve(&b), Err(Error::Shape(_))));
        assert!(matches!(matrix(&[1.], &[]).solve(&b), Err(Error::Shape(_))));
    }

    #[test]
    fn dot_norm_and_trace() {
        let v = matrix(&[3., 4.], &[2]);
        assert_eq!(v.dot(&v).unwrap().to_vec::<f64>().unwrap(), [25.]);
        assert_eq!(v.norm().unwrap().to_vec::<f64>().unwrap(), [5.]);
        let a = matrix(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
        assert_eq!(a.trace().unwrap().to_vec::<f64>().unwrap(), [6.]);
        assert!(v.trace().is_err());
        assert!(v.dot(&matrix(&[1.], &[1])).is_err());
    }
}
