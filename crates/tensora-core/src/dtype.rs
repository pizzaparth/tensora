//! Element types and the storage that holds them.

use std::fmt;

use crate::error::{Error, Result};

/// Type of the elements in a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F64,
    I64,
    Bool,
}

impl DType {
    pub const ALL: [DType; 4] = [DType::F32, DType::F64, DType::I64, DType::Bool];

    /// Name used in the Python API and in saved files.
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::I64 => "int64",
            DType::Bool => "bool",
        }
    }

    pub fn from_name(name: &str) -> Result<DType> {
        DType::ALL.into_iter().find(|d| d.name() == name).ok_or_else(|| {
            Error::DType(format!("unsupported dtype '{name}': use float32, float64, int64 or bool"))
        })
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F64 | DType::I64 => 8,
            DType::Bool => 1,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F64)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Flat memory behind one or more tensors.
#[derive(Clone, Debug)]
pub enum Storage {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}

impl Storage {
    pub fn dtype(&self) -> DType {
        match self {
            Storage::F32(_) => DType::F32,
            Storage::F64(_) => DType::F64,
            Storage::I64(_) => DType::I64,
            Storage::Bool(_) => DType::Bool,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Storage::F32(v) => v.len(),
            Storage::F64(v) => v.len(),
            Storage::I64(v) => v.len(),
            Storage::Bool(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A Rust type that can be stored in a tensor.
pub trait Element: Copy + PartialEq + Default + Send + Sync + fmt::Debug + 'static {
    const DTYPE: DType;

    fn wrap(data: Vec<Self>) -> Storage;
    fn unwrap(storage: &Storage) -> Option<&[Self]>;
}

macro_rules! element {
    ($type:ty, $variant:ident) => {
        impl Element for $type {
            const DTYPE: DType = DType::$variant;

            fn wrap(data: Vec<Self>) -> Storage {
                Storage::$variant(data)
            }

            fn unwrap(storage: &Storage) -> Option<&[Self]> {
                match storage {
                    Storage::$variant(data) => Some(data),
                    _ => None,
                }
            }
        }
    };
}

element!(f32, F32);
element!(f64, F64);
element!(i64, I64);
element!(bool, Bool);

/// Runs `$body` with `$type` bound to the Rust type of a dtype.
macro_rules! with_dtype {
    ($dtype:expr, $type:ident => $body:expr) => {
        match $dtype {
            $crate::dtype::DType::F32 => {
                type $type = f32;
                $body
            }
            $crate::dtype::DType::F64 => {
                type $type = f64;
                $body
            }
            $crate::dtype::DType::I64 => {
                type $type = i64;
                $body
            }
            $crate::dtype::DType::Bool => {
                type $type = bool;
                $body
            }
        }
    };
}
pub(crate) use with_dtype;

/// Runs `$body` with `$type` bound to f32 or f64.
macro_rules! with_float {
    ($dtype:expr, $type:ident => $body:expr) => {
        match $dtype {
            $crate::dtype::DType::F32 => {
                type $type = f32;
                $body
            }
            $crate::dtype::DType::F64 => {
                type $type = f64;
                $body
            }
            other => unreachable!("{other} reached a float kernel"),
        }
    };
}
pub(crate) use with_float;

/// A single number together with its kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    Float(f64),
    Int(i64),
    Bool(bool),
}

impl Scalar {
    /// Stores the value once as `dtype`. Conversions that would change the
    /// kind of the value, such as 0.5 to int64, are errors.
    pub fn to_storage(self, dtype: DType) -> Result<Storage> {
        match (self, dtype) {
            (Scalar::Float(v), DType::F32) => Ok(Storage::F32(vec![v as f32])),
            (Scalar::Float(v), DType::F64) => Ok(Storage::F64(vec![v])),
            (Scalar::Int(v), DType::F32) => Ok(Storage::F32(vec![v as f32])),
            (Scalar::Int(v), DType::F64) => Ok(Storage::F64(vec![v as f64])),
            (Scalar::Int(v), DType::I64) => Ok(Storage::I64(vec![v])),
            (Scalar::Bool(v), DType::Bool) => Ok(Storage::Bool(vec![v])),
            _ => Err(Error::DType(format!("cannot use {self} as {dtype}: convert it explicitly"))),
        }
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scalar::Float(v) => write!(f, "float {v}"),
            Scalar::Int(v) => write!(f, "int {v}"),
            Scalar::Bool(v) => write!(f, "bool {v}"),
        }
    }
}
