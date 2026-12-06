//! Dimension-independent geometry, tensors, and tensor-product quadrature (ADR-0014).
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod lagrange1d;
mod point;
mod quadrature;
mod scalar;
mod simplex_quadrature;
mod tensor;

pub use lagrange1d::*;
pub use point::*;
pub use quadrature::*;
pub use scalar::*;
pub use tensor::*;
