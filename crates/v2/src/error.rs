//! Crate-local error and result types for `dealii-rust-v2`.
//!
//! Validation messages mirror the v1 discipline exactly, but the type is not
//! shared with v1: no conversion bridge belongs inside this crate.

use std::fmt;

/// An invalid input or numerical failure in the standalone v2 crate.
#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Error {}

/// Result type used by the standalone v2 components.
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn error(message: &str) -> Error {
    Error(message.to_string())
}
