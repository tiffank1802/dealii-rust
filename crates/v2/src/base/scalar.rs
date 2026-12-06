#![forbid(unsafe_code)]

//! The sealed numeric scalar abstraction behind the optional `T` parameter of
//! the v2 geometry, finite-element, and linear-algebra types.

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

mod private {
    /// Prevents scalar implementations outside this module.
    pub trait Sealed {}
}

/// Numeric scalar supported by the generic v2 API (`f64` and `f32`).
///
/// The trait is sealed: only the two primitive floating-point types implement
/// it. `f64` is the default type argument on every generic v2 type, so existing
/// code keeps compiling unchanged. `f32` is an opt-in precision choice: shape
/// functions are evaluated in `f64` and converted back, so `f32` results carry
/// single-precision rounding (roughly `1e-7` relative accuracy).
pub trait Scalar:
    private::Sealed
    + Copy
    + Clone
    + Debug
    + Default
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + Neg<Output = Self>
    + Send
    + Sync
    + 'static
{
    /// Additive identity.
    fn zero() -> Self;

    /// Multiplicative identity.
    fn one() -> Self;

    /// Convert from an `f64` constant, rounding for narrower scalars.
    fn from_f64(value: f64) -> Self;

    /// Widen to `f64` for precision-sensitive internal computations.
    fn to_f64(self) -> f64;

    /// Absolute value.
    fn abs(self) -> Self;

    /// Square root.
    fn sqrt(self) -> Self;

    /// Euclidean hypotenuse `sqrt(self^2 + other^2)`.
    fn hypot(self, other: Self) -> Self;

    /// Integer power.
    fn powi(self, n: i32) -> Self;

    /// Machine epsilon for this scalar.
    fn epsilon() -> Self;

    /// Whether the value is neither NaN nor infinite.
    fn is_finite(self) -> bool;

    /// Grid scale used when quantizing support-point coordinates into integer
    /// DoF keys. Expressed in `f64` so quantization always happens on a stable
    /// grid; narrower scalars use a coarser scale to avoid losing distinct DoFs.
    fn quantize_scale() -> f64;
}

impl private::Sealed for f64 {}
impl private::Sealed for f32 {}

impl Scalar for f64 {
    fn zero() -> Self {
        0.0
    }

    fn one() -> Self {
        1.0
    }

    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn abs(self) -> Self {
        f64::abs(self)
    }

    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }

    fn hypot(self, other: Self) -> Self {
        f64::hypot(self, other)
    }

    fn powi(self, n: i32) -> Self {
        f64::powi(self, n)
    }

    fn epsilon() -> Self {
        f64::EPSILON
    }

    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    fn quantize_scale() -> f64 {
        1e9
    }
}

impl Scalar for f32 {
    fn zero() -> Self {
        0.0
    }

    fn one() -> Self {
        1.0
    }

    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn to_f64(self) -> f64 {
        self as f64
    }

    fn abs(self) -> Self {
        f32::abs(self)
    }

    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }

    fn hypot(self, other: Self) -> Self {
        f32::hypot(self, other)
    }

    fn powi(self, n: i32) -> Self {
        f32::powi(self, n)
    }

    fn epsilon() -> Self {
        f32::EPSILON
    }

    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }

    fn quantize_scale() -> f64 {
        1e5
    }
}
