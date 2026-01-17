//! Errors raised by the engine.

use std::fmt;

/// Result of an engine operation.
pub type Result<T> = std::result::Result<T, Error>;

/// What went wrong. The message names the operation and the values involved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Shapes do not fit the operation or each other.
    Shape(String),
    /// The operation does not support this dtype, or the dtypes differ.
    DType(String),
    /// An index or an axis is out of range.
    Index(String),
    /// A value is invalid, such as an integer overflow or a singular matrix.
    Value(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(m) | Error::DType(m) | Error::Index(m) | Error::Value(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for Error {}
