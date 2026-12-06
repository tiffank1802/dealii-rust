#![forbid(unsafe_code)]

//! Covariant and contravariant Piola push-forwards for `H(curl)` and `H(div)`
//! finite elements.
//!
//! A reference vector field `\hat v` on `[0, 1]^DIM` is mapped to a physical
//! cell with Jacobian `J` and determinant `det J` by
//! - the covariant Piola transform `v = J^{-T} \hat v` (`H(curl)`), which
//!   preserves line integrals, or
//! - the contravariant Piola transform `v = J \hat v / det J` (`H(div)`), which
//!   preserves normal fluxes.
//!
//! The gradient push-forwards below apply the corresponding tensor transform to
//! the full Jacobian of the vector field. They are exact for affine mappings;
//! for curved mappings the derivative of the Jacobian contributes an additional
//! term that is not represented here. The contravariant divergence is exact for
//! any mapping because `trace(J \hat G J^{-1}) = trace(\hat G)`.

use crate::base::{Scalar, Tensor1, Tensor2};
use crate::{Result, error};

/// Validate a Jacobian determinant and return its reciprocal.
fn checked_inverse_determinant<const DIM: usize, T: Scalar>(determinant: T) -> Result<T> {
    if !T::is_finite(determinant) || determinant == T::zero() {
        return Err(error(
            "Piola push-forward requires a finite non-zero Jacobian determinant",
        ));
    }
    Ok(T::one() / determinant)
}

/// Covariant Piola push-forward `v = J^{-T} \hat v` of an `H(curl)` field.
///
/// `inverse_jacobian` is `J^{-1}`; the returned vector preserves the reference
/// line integral along mapped edges.
pub fn piola_covariant_value<const DIM: usize, T: Scalar>(
    inverse_jacobian: &Tensor2<DIM, T>,
    reference_value: Tensor1<DIM, T>,
) -> Tensor1<DIM, T> {
    inverse_jacobian.matvec_transpose(reference_value)
}

/// Contravariant Piola push-forward `v = J \hat v / det J` of an `H(div)` field.
///
/// Rejects a non-finite or zero `determinant`; the returned vector preserves the
/// reference normal flux through mapped faces.
pub fn piola_contravariant_value<const DIM: usize, T: Scalar>(
    jacobian: &Tensor2<DIM, T>,
    determinant: T,
    reference_value: Tensor1<DIM, T>,
) -> Result<Tensor1<DIM, T>> {
    let inverse_determinant = checked_inverse_determinant::<DIM, T>(determinant)?;
    let mut value = jacobian.matvec(reference_value);
    for component in &mut value.0 {
        *component *= inverse_determinant;
    }
    Ok(value)
}

/// Covariant gradient push-forward `G = J^{-T} \hat G J^{-1}`.
///
/// Row `c` of the result is the physical gradient of component `c` of the
/// pushed-forward field. Exact for affine mappings.
pub fn piola_covariant_gradient<const DIM: usize, T: Scalar>(
    inverse_jacobian: &Tensor2<DIM, T>,
    reference_gradient: &Tensor2<DIM, T>,
) -> Tensor2<DIM, T> {
    inverse_jacobian
        .transpose()
        .matmul(reference_gradient)
        .matmul(inverse_jacobian)
}

/// Contravariant gradient push-forward `G = J \hat G J^{-1} / det J`.
///
/// Row `c` of the result is the physical gradient of component `c` of the
/// pushed-forward field. Rejects a non-finite or zero `determinant`; its trace
/// is the exact physical divergence for any mapping.
pub fn piola_contravariant_gradient<const DIM: usize, T: Scalar>(
    jacobian: &Tensor2<DIM, T>,
    inverse_jacobian: &Tensor2<DIM, T>,
    determinant: T,
    reference_gradient: &Tensor2<DIM, T>,
) -> Result<Tensor2<DIM, T>> {
    let inverse_determinant = checked_inverse_determinant::<DIM, T>(determinant)?;
    Ok(jacobian
        .matmul(reference_gradient)
        .matmul(inverse_jacobian)
        .scale(inverse_determinant))
}
