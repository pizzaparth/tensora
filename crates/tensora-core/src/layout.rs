//! How a tensor maps its indices onto flat storage.
//!
//! Every view operation is a change of layout. None of them touch the data.

use crate::error::{Error, Result};

/// Shape, strides and offset, all counted in elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub shape: Vec<usize>,
    pub strides: Vec<isize>,
    pub offset: usize,
}

/// Number of elements in a shape, or an error if it does not fit in memory.
pub fn numel(shape: &[usize]) -> Result<usize> {
    // Zero-sized axes are skipped first, so that (0, huge, huge) is also caught.
    let limit = isize::MAX as usize / 8;
    let size = shape.iter().filter(|&&n| n != 0).try_fold(1usize, |acc, &n| acc.checked_mul(n));
    match size {
        Some(size) if size <= limit => Ok(if shape.contains(&0) { 0 } else { size }),
        _ => Err(Error::Shape(format!("shape {shape:?} is too large"))),
    }
}

/// Resolves a possibly negative axis.
pub fn axis_index(op: &str, axis: isize, ndim: usize) -> Result<usize> {
    let resolved = if axis < 0 { axis + ndim as isize } else { axis };
    if (0..ndim as isize).contains(&resolved) {
        Ok(resolved as usize)
    } else {
        Err(Error::Index(format!("{op}: axis {axis} is out of range for {ndim} dimensions")))
    }
}

/// Shape that both inputs broadcast to, following the NumPy rules.
pub fn broadcast_shapes(op: &str, a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let ndim = a.len().max(b.len());
    let size = |shape: &[usize], i: usize| {
        let missing = ndim - shape.len();
        if i < missing { 1 } else { shape[i - missing] }
    };
    (0..ndim)
        .map(|i| match (size(a, i), size(b, i)) {
            (x, y) if x == y => Ok(x),
            (1, y) => Ok(y),
            (x, 1) => Ok(x),
            _ => Err(Error::Shape(format!("{op}: cannot broadcast shapes {a:?} and {b:?}"))),
        })
        .collect()
}

impl Layout {
    /// Row-major layout with no gaps.
    pub fn contiguous(shape: &[usize]) -> Layout {
        let mut strides = vec![0; shape.len()];
        let mut step = 1isize;
        for (stride, &n) in strides.iter_mut().zip(shape).rev() {
            *stride = step;
            step *= n.max(1) as isize;
        }
        Layout { shape: shape.to_vec(), strides, offset: 0 }
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// True if the elements sit next to each other in row-major order.
    pub fn is_contiguous(&self) -> bool {
        let mut step = 1isize;
        for (&n, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if n == 0 {
                return true;
            }
            if n != 1 {
                if stride != step {
                    return false;
                }
                step *= n as isize;
            }
        }
        true
    }

    pub fn broadcast_to(&self, op: &str, shape: &[usize]) -> Result<Layout> {
        let fits = shape.len() >= self.ndim()
            && self.shape.iter().rev().zip(shape.iter().rev()).all(|(&a, &b)| a == b || a == 1);
        if !fits {
            return Err(Error::Shape(format!(
                "{op}: cannot broadcast shape {:?} to {shape:?}",
                self.shape
            )));
        }
        let missing = shape.len() - self.ndim();
        let mut strides = vec![0; shape.len()];
        for i in 0..self.ndim() {
            if self.shape[i] == shape[i + missing] {
                strides[i + missing] = self.strides[i];
            }
        }
        Ok(Layout { shape: shape.to_vec(), strides, offset: self.offset })
    }

    pub fn permute(&self, axes: &[isize]) -> Result<Layout> {
        let order = axes
            .iter()
            .map(|&axis| axis_index("permute", axis, self.ndim()))
            .collect::<Result<Vec<_>>>()?;
        let mut sorted = order.clone();
        sorted.sort_unstable();
        if !sorted.into_iter().eq(0..self.ndim()) {
            return Err(Error::Shape(format!(
                "permute: {axes:?} must name each of the {} axes once",
                self.ndim()
            )));
        }
        Ok(Layout {
            shape: order.iter().map(|&i| self.shape[i]).collect(),
            strides: order.iter().map(|&i| self.strides[i]).collect(),
            offset: self.offset,
        })
    }

    /// Keeps `len` elements of an axis, from `start` in steps of `step`.
    pub fn slice(&self, axis: isize, start: usize, len: usize, step: isize) -> Result<Layout> {
        let axis = axis_index("slice", axis, self.ndim())?;
        let size = self.shape[axis];
        if step == 0 {
            return Err(Error::Value("slice: step must not be zero".into()));
        }
        let mut out = self.clone();
        out.shape[axis] = len;
        if len == 0 {
            return Ok(out);
        }
        let last = (len as isize - 1).checked_mul(step).and_then(|d| d.checked_add(start as isize));
        if start >= size || !last.is_some_and(|last| (0..size as isize).contains(&last)) {
            return Err(Error::Index(format!(
                "slice: start {start}, length {len}, step {step} leaves axis {axis} of size {size}"
            )));
        }
        out.offset = (self.offset as isize + start as isize * self.strides[axis]) as usize;
        // The stride of a single element is never used, so a huge step is harmless.
        out.strides[axis] = self.strides[axis].wrapping_mul(step);
        Ok(out)
    }

    /// Picks one index of an axis and removes the axis.
    pub fn select(&self, axis: isize, index: isize) -> Result<Layout> {
        let axis = axis_index("select", axis, self.ndim())?;
        let size = self.shape[axis];
        let resolved = if index < 0 { index + size as isize } else { index };
        if !(0..size as isize).contains(&resolved) {
            return Err(Error::Index(format!(
                "index {index} is out of range for axis {axis} of size {size}"
            )));
        }
        let mut out = self.clone();
        out.offset = (self.offset as isize + resolved * self.strides[axis]) as usize;
        out.shape.remove(axis);
        out.strides.remove(axis);
        Ok(out)
    }

    /// Inserts an axis of size one.
    pub fn unsqueeze(&self, axis: isize) -> Result<Layout> {
        let axis = axis_index("unsqueeze", axis, self.ndim() + 1)?;
        let mut out = self.clone();
        out.shape.insert(axis, 1);
        out.strides.insert(axis, 0);
        Ok(out)
    }

    /// Removes an axis of size one.
    pub fn squeeze(&self, axis: isize) -> Result<Layout> {
        let axis = axis_index("squeeze", axis, self.ndim())?;
        if self.shape[axis] != 1 {
            return Err(Error::Shape(format!(
                "squeeze: axis {axis} of shape {:?} does not have size 1",
                self.shape
            )));
        }
        let mut out = self.clone();
        out.shape.remove(axis);
        out.strides.remove(axis);
        Ok(out)
    }

    /// Main diagonal of a matrix.
    pub fn diagonal(&self) -> Result<Layout> {
        let &[rows, cols] = self.shape.as_slice() else {
            return Err(Error::Shape(format!("diagonal: expected a matrix, got {:?}", self.shape)));
        };
        Ok(Layout {
            shape: vec![rows.min(cols)],
            strides: vec![self.strides[0] + self.strides[1]],
            offset: self.offset,
        })
    }
}

/// Visits `N` layouts of the same shape together, one innermost row at a time.
///
/// `visit` receives the start of the row in each storage, the row length, and
/// the stride along the row for each storage.
pub fn walk<const N: usize>(
    layouts: [&Layout; N],
    mut visit: impl FnMut([usize; N], usize, [isize; N]),
) {
    let shape = &layouts[0].shape;
    debug_assert!(layouts.iter().all(|l| &l.shape == shape));
    if shape.contains(&0) {
        return;
    }
    let mut starts = layouts.map(|l| l.offset as isize);
    let Some((&len, outer)) = shape.split_last() else {
        visit(starts.map(|s| s as usize), 1, [0; N]);
        return;
    };
    let inner = layouts.map(|l| l.strides[outer.len()]);
    let mut index = vec![0usize; outer.len()];
    loop {
        visit(starts.map(|s| s as usize), len, inner);
        let mut axis = outer.len();
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            index[axis] += 1;
            if index[axis] < outer[axis] {
                for (start, layout) in starts.iter_mut().zip(&layouts) {
                    *start += layout.strides[axis];
                }
                break;
            }
            for (start, layout) in starts.iter_mut().zip(&layouts) {
                *start -= layout.strides[axis] * (outer[axis] as isize - 1);
            }
            index[axis] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offsets(layout: &Layout) -> Vec<usize> {
        let mut out = vec![];
        walk([layout], |[start], len, [stride]| {
            out.extend((0..len as isize).map(|k| (start as isize + k * stride) as usize));
        });
        out
    }

    #[test]
    fn walk_follows_row_major_order() {
        let layout = Layout::contiguous(&[2, 3, 2]);
        assert_eq!(offsets(&layout), (0..12).collect::<Vec<_>>());
        assert_eq!(offsets(&Layout::contiguous(&[])), [0]);
        assert_eq!(offsets(&Layout::contiguous(&[3, 0])), []);
    }

    #[test]
    fn views_compose() {
        let layout = Layout::contiguous(&[3, 4]);
        let turned = layout.permute(&[1, 0]).unwrap();
        assert_eq!(offsets(&turned), [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]);
        let reversed = turned.slice(0, 3, 2, -2).unwrap();
        assert_eq!(offsets(&reversed), [3, 7, 11, 1, 5, 9]);
        assert_eq!(offsets(&reversed.select(1, -1).unwrap()), [11, 9]);
        assert_eq!(offsets(&layout.diagonal().unwrap()), [0, 5, 10]);
    }

    #[test]
    fn broadcasting_repeats_without_copying() {
        let layout = Layout::contiguous(&[2, 1]).broadcast_to("test", &[2, 2, 3]).unwrap();
        assert_eq!(offsets(&layout), [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]);
        assert_eq!(broadcast_shapes("test", &[3, 1], &[2, 1, 4]).unwrap(), [2, 3, 4]);
        assert_eq!(broadcast_shapes("test", &[1], &[0]).unwrap(), [0]);
        assert!(broadcast_shapes("test", &[2], &[3]).is_err());
        assert!(Layout::contiguous(&[2, 3]).broadcast_to("test", &[3]).is_err());
    }

    #[test]
    fn contiguity_ignores_axes_of_size_one() {
        let layout = Layout::contiguous(&[3, 4]);
        assert!(layout.unsqueeze(1).unwrap().is_contiguous());
        assert!(layout.slice(0, 1, 2, 1).unwrap().is_contiguous());
        assert!(!layout.slice(1, 0, 2, 1).unwrap().is_contiguous());
        assert!(!layout.permute(&[1, 0]).unwrap().is_contiguous());
    }

    #[test]
    fn bad_views_are_errors() {
        let layout = Layout::contiguous(&[3, 4]);
        assert!(layout.permute(&[0, 0]).is_err());
        assert!(layout.permute(&[0]).is_err());
        assert!(layout.slice(0, 1, 3, 1).is_err());
        assert!(layout.slice(0, 0, 2, 0).is_err());
        assert!(layout.slice(0, 0, 2, isize::MAX).is_err());
        assert!(layout.select(2, 0).is_err());
        assert!(layout.select(0, 3).is_err());
        assert!(layout.squeeze(0).is_err());
        assert!(numel(&[usize::MAX, 2]).is_err());
        assert!(numel(&[0, usize::MAX, 2]).is_err());
    }
}
