//! Matrix multiplication for one pair of matrices.
//!
//! The method is the usual one from GotoBLAS: cut both matrices into blocks
//! that fit the caches, copy the blocks into narrow panels, and let a small
//! kernel multiply one panel by another while the result stays in registers.
//! The kernel is plain Rust with fixed sizes, which the compiler vectorizes.
//!
//! Each element of the result is always summed in the same order, so the
//! number of threads never changes a result.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Depth of a block, chosen so that two panels fit the L1 cache.
const DEPTH: usize = 256;
/// Rows per task. A multiple of the kernel height.
const ROWS: usize = 48;
/// Below this many multiplications, starting threads costs more than it saves.
#[cfg(feature = "parallel")]
const PARALLEL: usize = 2_000_000;

/// Number type with a kernel size that fits its vector registers.
pub trait Scalar: Copy + Default + Send + Sync + std::ops::AddAssign {
    /// `self * factor + sum`
    fn mul_plus(self, factor: Self, sum: Self) -> Self;

    /// Adds `a * b` to `out`, which is row-major and has no gaps.
    fn multiply(size: Size, a: Matrix<Self>, b: Matrix<Self>, out: &mut [Self]);
}

macro_rules! scalar {
    ($type:ty, $height:literal, $width:literal) => {
        impl Scalar for $type {
            #[inline(always)]
            fn mul_plus(self, factor: Self, sum: Self) -> Self {
                // Without hardware support, mul_add calls a slow library function.
                if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
                    self.mul_add(factor, sum)
                } else {
                    self * factor + sum
                }
            }

            fn multiply(size: Size, a: Matrix<Self>, b: Matrix<Self>, out: &mut [Self]) {
                multiply::<Self, $height, $width>(size, a, b, out)
            }
        }
    };
}

scalar!(f32, 6, 16);
scalar!(f64, 6, 8);

/// `rows x inner` times `inner x cols`.
#[derive(Clone, Copy)]
pub struct Size {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
}

/// A matrix inside a larger slice, with any strides.
#[derive(Clone, Copy)]
pub struct Matrix<'a, T> {
    pub data: &'a [T],
    pub start: usize,
    pub strides: [isize; 2],
}

impl<T: Copy> Matrix<'_, T> {
    #[inline(always)]
    fn at(&self, row: usize, col: usize) -> T {
        let step = row as isize * self.strides[0] + col as isize * self.strides[1];
        self.data[(self.start as isize + step) as usize]
    }

    /// Copies part of a row, starting at column `col`.
    #[inline(always)]
    fn copy_row(&self, row: usize, col: usize, target: &mut [T]) {
        if self.strides[1] == 1 {
            let start = (self.start as isize + row as isize * self.strides[0]) as usize + col;
            target.copy_from_slice(&self.data[start..start + target.len()]);
        } else {
            for (j, slot) in target.iter_mut().enumerate() {
                *slot = self.at(row, col + j);
            }
        }
    }
}

fn multiply<T: Scalar, const H: usize, const W: usize>(
    size: Size,
    a: Matrix<T>,
    b: Matrix<T>,
    out: &mut [T],
) {
    let Size { rows, inner, cols } = size;
    if rows == 0 || inner == 0 || cols == 0 {
        return;
    }
    let mut right = vec![T::default(); cols.div_ceil(W) * W * inner.min(DEPTH)];
    for first in (0..inner).step_by(DEPTH) {
        let depth = DEPTH.min(inner - first);
        // Panels of W columns, stored row by row. Missing columns stay zero.
        let right = &mut right[..cols.div_ceil(W) * W * depth];
        for (p, panel) in right.chunks_exact_mut(W * depth).enumerate() {
            for (k, row) in panel.as_chunks_mut::<W>().0.iter_mut().enumerate() {
                let used = W.min(cols - p * W);
                b.copy_row(first + k, p * W, &mut row[..used]);
                row[used..].fill(T::default());
            }
        }
        let right = &*right;

        let work = |(index, block): (usize, &mut [T])| {
            let top = index * ROWS;
            let height = block.len() / cols;
            // Panels of H rows, stored column by column.
            let mut left = vec![T::default(); H * depth];
            for (q, target) in block.chunks_mut(H * cols).enumerate() {
                for (k, column) in left.as_chunks_mut::<H>().0.iter_mut().enumerate() {
                    for (i, slot) in column.iter_mut().enumerate() {
                        let row = q * H + i;
                        *slot =
                            if row < height { a.at(top + row, first + k) } else { T::default() };
                    }
                }
                for (p, panel) in right.chunks_exact(W * depth).enumerate() {
                    let sums = kernel::<T, H, W>(&left, panel);
                    for (line, sums) in target.chunks_exact_mut(cols).zip(&sums) {
                        for (slot, &v) in line[p * W..].iter_mut().zip(sums) {
                            *slot += v;
                        }
                    }
                }
            }
        };

        #[cfg(feature = "parallel")]
        if rows > ROWS && rows * depth * cols >= PARALLEL {
            out.par_chunks_mut(ROWS * cols).enumerate().for_each(work);
            continue;
        }
        out.chunks_mut(ROWS * cols).enumerate().for_each(work);
    }
}

/// Product of one left panel and one right panel.
#[inline(always)]
fn kernel<T: Scalar, const H: usize, const W: usize>(left: &[T], right: &[T]) -> [[T; W]; H] {
    let mut sums = [[T::default(); W]; H];
    for (column, row) in left.as_chunks::<H>().0.iter().zip(right.as_chunks::<W>().0) {
        for i in 0..H {
            for j in 0..W {
                sums[i][j] = column[i].mul_plus(row[j], sums[i][j]);
            }
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(rows: usize, inner: usize, cols: usize) {
        let a = (0..rows * inner).map(|i| (i % 7) as f64 - 3.0).collect::<Vec<_>>();
        let b = (0..inner * cols).map(|i| (i % 5) as f64 - 2.0).collect::<Vec<_>>();
        let mut expected = vec![0.0; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                expected[i * cols + j] =
                    (0..inner).map(|k| a[i * inner + k] * b[k * cols + j]).sum();
            }
        }
        let mut out = vec![0.0; rows * cols];
        let left = Matrix { data: &a, start: 0, strides: [inner as isize, 1] };
        let right = Matrix { data: &b, start: 0, strides: [cols as isize, 1] };
        f64::multiply(Size { rows, inner, cols }, left, right, &mut out);
        assert_eq!(out, expected, "{rows} x {inner} x {cols}");
    }

    #[test]
    fn sizes_around_every_block_edge() {
        for rows in [1, 5, 6, 7, 48, 49] {
            for cols in [1, 7, 8, 9, 17] {
                for inner in [1, 2, 255, 256, 257] {
                    check(rows, inner, cols);
                }
            }
        }
        check(200, 300, 100);
    }
}
