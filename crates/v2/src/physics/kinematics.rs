#![forbid(unsafe_code)]

//! Deformation and strain measures derived from first principles.
//!
//! Notation follows Holzapfel (2000) and Wriggers (2008), matching the
//! functional scope of deal.II's `Physics::Elasticity::Kinematics`:
//! `F = I + grad u`, `C = F^T F`, `b = F F^T`, the Green-Lagrange strain
//! `E = (C - I) / 2`, the small strain `epsilon = sym(grad u)` and the Almansi
//! strain `e = (I - F^-T F^-1) / 2`.
//!
//! Purely algebraic measures propagate non-finite inputs; every operation that
//! divides by a determinant or interprets `F` as a deformation gradient
//! returns [`Result`] and rejects singular or non-finite input. The Jacobian
//! additionally requires `J = det F > 0`, since a negative determinant means
//! the deformation has folded the material over itself.

use crate::base::{Scalar, SymmetricTensor2, Tensor2};
use crate::{Result, error};

/// Deformation gradient `F = I + grad u` from the material displacement
/// gradient `grad u`.
pub fn deformation_gradient<const DIM: usize, T: Scalar>(
    grad_u: &Tensor2<DIM, T>,
) -> Tensor2<DIM, T> {
    grad_u.add(&Tensor2::identity())
}

/// Right Cauchy-Green deformation tensor `C = F^T F`.
pub fn right_cauchy_green<const DIM: usize, T: Scalar>(
    f: &Tensor2<DIM, T>,
) -> SymmetricTensor2<DIM, T> {
    f.transpose().matmul(f).symmetrize()
}

/// Left Cauchy-Green deformation tensor `b = F F^T`.
pub fn left_cauchy_green<const DIM: usize, T: Scalar>(
    f: &Tensor2<DIM, T>,
) -> SymmetricTensor2<DIM, T> {
    f.matmul(&f.transpose()).symmetrize()
}

/// Green-Lagrange strain `E = (F^T F - I) / 2`.
pub fn green_lagrange_strain<const DIM: usize, T: Scalar>(
    f: &Tensor2<DIM, T>,
) -> SymmetricTensor2<DIM, T> {
    let e = right_cauchy_green(f)
        .as_tensor2()
        .add(&Tensor2::identity().scale(-T::one()))
        .scale(T::from_f64(0.5));
    e.symmetrize()
}

/// Small strain tensor `epsilon = (grad u + (grad u)^T) / 2`.
pub fn small_strain<const DIM: usize, T: Scalar>(
    grad_u: &Tensor2<DIM, T>,
) -> SymmetricTensor2<DIM, T> {
    grad_u.symmetrize()
}

/// Almansi strain `e = (I - F^-T F^-1) / 2`.
///
/// Returns an error when `F` is singular or has non-finite entries.
pub fn almansi_strain<const DIM: usize, T: Scalar>(
    f: &Tensor2<DIM, T>,
) -> Result<SymmetricTensor2<DIM, T>> {
    let inverse = inverse(f)?;
    let inverse_metric = inverse.transpose().matmul(&inverse);
    let e = Tensor2::identity()
        .add(&inverse_metric.scale(-T::one()))
        .scale(T::from_f64(0.5));
    Ok(e.symmetrize())
}

/// Jacobian `J = det F` of a deformation gradient.
///
/// Returns an error when `F` has non-finite entries or when `J <= 0` (a
/// singular or inverted deformation is not admissible).
pub fn jacobian<const DIM: usize, T: Scalar>(f: &Tensor2<DIM, T>) -> Result<T> {
    if f.0.iter().flatten().any(|value| !T::is_finite(*value)) {
        return Err(error("deformation gradient must have finite entries"));
    }
    let j = f.determinant();
    if !T::is_finite(j) || j <= T::zero() {
        return Err(error("deformation gradient must have a positive Jacobian"));
    }
    Ok(j)
}

/// Inverse `F^-1` of a deformation gradient.
///
/// Returns an error when `F` is singular or has non-finite entries.
pub fn inverse<const DIM: usize, T: Scalar>(f: &Tensor2<DIM, T>) -> Result<Tensor2<DIM, T>> {
    if f.0.iter().flatten().any(|value| !T::is_finite(*value)) {
        return Err(error("deformation gradient must have finite entries"));
    }
    f.inverse()
        .map_err(|_| error("cannot invert a singular deformation gradient"))
}

/// Cofactor `cof F = (det F) F^-T`, the derivative of `det F` with respect to
/// `F` and the area-mapping part of Nanson's formula.
///
/// Returns an error when `F` is singular or has non-finite entries. The
/// determinant may be negative: the cofactor is an algebraic quantity, unlike
/// the Jacobian, which is validated separately by [`jacobian`].
pub fn cofactor<const DIM: usize, T: Scalar>(f: &Tensor2<DIM, T>) -> Result<Tensor2<DIM, T>> {
    if f.0.iter().flatten().any(|value| !T::is_finite(*value)) {
        return Err(error("deformation gradient must have finite entries"));
    }
    let det = f.determinant();
    if !T::is_finite(det) || det == T::zero() {
        return Err(error(
            "cannot compute the cofactor of a singular deformation gradient",
        ));
    }
    let inverse_transpose = f
        .inverse_transpose()
        .map_err(|_| error("cannot compute the cofactor of a singular deformation gradient"))?;
    Ok(inverse_transpose.scale(det))
}

/// Spatial velocity gradient `l = (dF/dt) F^-1`.
///
/// Returns an error when `F` is singular or has non-finite entries.
pub fn velocity_gradient<const DIM: usize, T: Scalar>(
    f: &Tensor2<DIM, T>,
    d_f_dt: &Tensor2<DIM, T>,
) -> Result<Tensor2<DIM, T>> {
    Ok(d_f_dt.matmul(&inverse(f)?))
}

/// Rate of deformation `d = (l + l^T) / 2`, the symmetric part of the spatial
/// velocity gradient.
///
/// Returns an error when `F` is singular or has non-finite entries.
pub fn rate_of_deformation<const DIM: usize, T: Scalar>(
    f: &Tensor2<DIM, T>,
    d_f_dt: &Tensor2<DIM, T>,
) -> Result<SymmetricTensor2<DIM, T>> {
    Ok(velocity_gradient(f, d_f_dt)?.symmetrize())
}

/// Rate of rotation (spin) `w = (l - l^T) / 2`, the skew part of the spatial
/// velocity gradient.
///
/// Returns an error when `F` is singular or has non-finite entries.
pub fn spin_tensor<const DIM: usize, T: Scalar>(
    f: &Tensor2<DIM, T>,
    d_f_dt: &Tensor2<DIM, T>,
) -> Result<Tensor2<DIM, T>> {
    let l = velocity_gradient(f, d_f_dt)?;
    Ok(l.add(&l.transpose().scale(-T::one()))
        .scale(T::from_f64(0.5)))
}
