//! Seeded random numbers.
//!
//! The generator is xoshiro256++ by Blackman and Vigna, seeded with SplitMix64.
//! It is fast and repeatable, and it is not meant for cryptography.

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::numel;
use crate::tensor::Tensor;

/// Source of random numbers. The same seed always gives the same sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generator {
    state: [u64; 4],
}

impl Generator {
    pub fn new(seed: u64) -> Generator {
        let mut mix = seed;
        let state = std::array::from_fn(|_| {
            mix = mix.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = mix;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        });
        Generator { state }
    }

    /// Full state, to save and restore a run.
    pub fn state(&self) -> [u64; 4] {
        self.state
    }

    pub fn from_state(state: [u64; 4]) -> Result<Generator> {
        if state == [0; 4] {
            return Err(Error::Value("generator: the state must not be all zeros".into()));
        }
        Ok(Generator { state })
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform value in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform values in [low, high).
    pub fn uniform(
        &mut self,
        shape: &[usize],
        low: f64,
        high: f64,
        dtype: DType,
    ) -> Result<Tensor> {
        if !(low <= high && (high - low).is_finite()) {
            return Err(Error::Value(format!("uniform: invalid range {low} to {high}")));
        }
        let size = numel(shape)?;
        match dtype {
            DType::F32 => {
                let (low, high, span) = (low as f32, high as f32, (high - low) as f32);
                let draw = |_| loop {
                    let unit = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
                    let value = low + span * unit;
                    // Rounding can reach `high`, which must stay excluded.
                    if value < high || low >= high {
                        return value;
                    }
                };
                Tensor::from_vec((0..size).map(draw).collect(), shape)
            }
            DType::F64 => {
                let draw = |_| loop {
                    let value = low + (high - low) * self.next_f64();
                    if value < high || low >= high {
                        return value;
                    }
                };
                Tensor::from_vec((0..size).map(draw).collect(), shape)
            }
            other => Err(Error::DType(format!("uniform: needs a float dtype, got {other}"))),
        }
    }

    /// Normally distributed values, from the Box-Muller transform.
    pub fn normal(&mut self, shape: &[usize], mean: f64, std: f64, dtype: DType) -> Result<Tensor> {
        if !dtype.is_float() {
            return Err(Error::DType(format!("normal: needs a float dtype, got {dtype}")));
        }
        if !(std >= 0.0 && std.is_finite() && mean.is_finite()) {
            return Err(Error::Value(format!("normal: invalid mean {mean} or std {std}")));
        }
        let size = numel(shape)?;
        let mut data = Vec::with_capacity(size + 1);
        while data.len() < size {
            // 1 - u lies in (0, 1], so the logarithm is finite.
            let radius = std * (-2.0 * (1.0 - self.next_f64()).ln()).sqrt();
            let (sin, cos) = (std::f64::consts::TAU * self.next_f64()).sin_cos();
            data.extend([mean + radius * cos, mean + radius * sin]);
        }
        data.truncate(size);
        Tensor::from_vec(data, shape)?.to_dtype(dtype)
    }

    /// The numbers 0 to n - 1 in random order.
    pub fn permutation(&mut self, n: usize) -> Result<Tensor> {
        numel(&[n])?;
        let mut data = (0..n as i64).collect::<Vec<_>>();
        for i in (1..n).rev() {
            data.swap(i, self.below(i as u64 + 1) as usize);
        }
        Tensor::from_vec(data, &[n])
    }

    /// Unbiased integer in [0, bound), by Lemire's method.
    fn below(&mut self, bound: u64) -> u64 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let wide = u128::from(self.next_u64()) * u128::from(bound);
            if wide as u64 >= threshold {
                return (wide >> 64) as u64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_reference_sequence() {
        // From the authors' C code with state 1, 2, 3, 4.
        let mut g = Generator::from_state([1, 2, 3, 4]).unwrap();
        let first = [41943041, 58720359, 3588806011781223, 3591011842654386];
        assert_eq!(std::array::from_fn(|_| g.next_u64()), first);
    }

    #[test]
    fn seeds_repeat_and_differ() {
        let draw = |seed| Generator::new(seed).uniform(&[8], 0.0, 1.0, DType::F64).unwrap();
        let values = |seed| draw(seed).to_vec::<f64>().unwrap();
        assert_eq!(values(7), values(7));
        assert_ne!(values(7), values(8));
    }

    #[test]
    fn uniform_and_normal_have_the_right_moments() {
        let mut g = Generator::new(0);
        let moments = |t: Tensor| {
            let v = t.to_vec::<f64>().unwrap();
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            (mean, v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64)
        };
        let (mean, var) = moments(g.uniform(&[200_000], -1.0, 3.0, DType::F64).unwrap());
        assert!((mean - 1.0).abs() < 0.02 && (var - 16.0 / 12.0).abs() < 0.02, "{mean} {var}");
        let (mean, var) = moments(g.normal(&[200_001], 2.0, 3.0, DType::F64).unwrap());
        assert!((mean - 2.0).abs() < 0.04 && (var - 9.0).abs() < 0.15, "{mean} {var}");
    }

    #[test]
    fn permutation_uses_every_number_once() {
        let mut order = Generator::new(1).permutation(100).unwrap().to_vec::<i64>().unwrap();
        assert_ne!(order, (0..100).collect::<Vec<_>>());
        order.sort_unstable();
        assert_eq!(order, (0..100).collect::<Vec<_>>());
        assert_eq!(Generator::new(1).permutation(0).unwrap().numel(), 0);
    }

    #[test]
    fn uniform_never_returns_the_upper_bound() {
        let high = 1.0 + 4.0 * f64::from(f32::EPSILON);
        let draws = Generator::new(0).uniform(&[1000], 1.0, high, DType::F32).unwrap();
        assert!(draws.to_vec::<f32>().unwrap().iter().all(|&v| (1.0..high as f32).contains(&v)));
        let fixed = Generator::new(0).uniform(&[2], 0.5, 0.5, DType::F32).unwrap();
        assert_eq!(fixed.to_vec::<f32>().unwrap(), [0.5, 0.5]);
    }

    #[test]
    fn invalid_settings_are_errors() {
        let mut g = Generator::new(0);
        assert!(g.uniform(&[1], 1.0, 0.0, DType::F32).is_err());
        assert!(g.uniform(&[1], 0.0, 1.0, DType::I64).is_err());
        assert!(g.normal(&[1], 0.0, -1.0, DType::F32).is_err());
        assert!(Generator::from_state([0; 4]).is_err());
    }
}
