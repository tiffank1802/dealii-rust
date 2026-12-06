#![forbid(unsafe_code)]

//! Principal invariants of a rank-2 tensor and their derivatives.
//!
//! For a rank-2 tensor `A` the principal invariants are
//! `I1 = tr A`, `I2 = ((tr A)^2 - tr A^2) / 2` and `I3 = det A`. They are the
//! coefficients of the characteristic polynomial
//! `det(A - lambda I) = lambda^3 - I1 lambda^2 + I2 lambda - I3` (in three
//! dimensions; in two dimensions `I3 = det A = I2`) and are the natural
//! arguments of isotropic strain-energy functions `W(I1, I2, I3)`.
//!
//! The derivatives with respect to `A` are `dI1/dA = I`,
//! `dI2/dA = (tr A) I - A^T` and `dI3/dA = cof A`. They are plain rank-2
//! tensors: when differentiating with respect to a symmetric tensor, contract
//! them with a symmetric direction, which is what a variation of a symmetric
//! argument amounts to.

use crate::Result;
use crate::base::{Scalar, Tensor2};
use crate::physics::kinematics::cofactor;

/// Principal invariants `(I1, I2, I3)` of a rank-2 tensor.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Invariants<T> {
    /// First invariant, the trace.
    pub i1: T,
    /// Second invariant, `((tr A)^2 - tr A^2) / 2`.
    pub i2: T,
    /// Third invariant, the determinant.
    pub i3: T,
}

/// Derivatives of the principal invariants with respect to a rank-2 tensor.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct InvariantDerivatives<const DIM: usize, T = f64> {
    /// `dI1/dA = I`.
    pub d_i1: Tensor2<DIM, T>,
    /// `dI2/dA = (tr A) I - A^T`.
    pub d_i2: Tensor2<DIM, T>,
    /// `dI3/dA = cof A`.
    pub d_i3: Tensor2<DIM, T>,
}

/// First invariant `I1 = tr A`.
pub fn i1<const DIM: usize, T: Scalar>(a: &Tensor2<DIM, T>) -> T {
    a.trace()
}

/// Second invariant `I2 = ((tr A)^2 - tr A^2) / 2`.
pub fn i2<const DIM: usize, T: Scalar>(a: &Tensor2<DIM, T>) -> T {
    let trace = a.trace();
    (trace * trace - a.matmul(a).trace()) * T::from_f64(0.5)
}

/// Third invariant `I3 = det A`.
pub fn i3<const DIM: usize, T: Scalar>(a: &Tensor2<DIM, T>) -> T {
    a.determinant()
}

/// All three principal invariants of `a`.
pub fn invariants<const DIM: usize, T: Scalar>(a: &Tensor2<DIM, T>) -> Invariants<T> {
    Invariants {
        i1: i1(a),
        i2: i2(a),
        i3: i3(a),
    }
}

/// Derivative `dI1/dA = I`.
pub fn i1_derivative<const DIM: usize, T: Scalar>() -> Tensor2<DIM, T> {
    Tensor2::identity()
}

/// Derivative `dI2/dA = (tr A) I - A^T`.
pub fn i2_derivative<const DIM: usize, T: Scalar>(a: &Tensor2<DIM, T>) -> Tensor2<DIM, T> {
    Tensor2::identity()
        .scale(a.trace())
        .add(&a.transpose().scale(-T::one()))
}

/// Derivative `dI3/dA = cof A`.
///
/// Returns an error when `A` is singular or has non-finite entries, because
/// the cofactor is evaluated through the inverse transpose.
pub fn i3_derivative<const DIM: usize, T: Scalar>(a: &Tensor2<DIM, T>) -> Result<Tensor2<DIM, T>> {
    cofactor(a)
}

/// Invariants of `a` together with their derivatives.
///
/// Returns an error when `a` is singular or has non-finite entries.
pub fn invariants_and_derivatives<const DIM: usize, T: Scalar>(
    a: &Tensor2<DIM, T>,
) -> Result<(Invariants<T>, InvariantDerivatives<DIM, T>)> {
    let values = invariants(a);
    let derivatives = InvariantDerivatives {
        d_i1: Tensor2::identity(),
        d_i2: Tensor2::identity()
            .scale(values.i1)
            .add(&a.transpose().scale(-T::one())),
        d_i3: i3_derivative(a)?,
    };
    Ok((values, derivatives))
}
