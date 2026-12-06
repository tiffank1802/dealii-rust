#![forbid(unsafe_code)]

//! Constitutive models for `v2::physics`.
//!
//! Four isotropic models are provided: infinitesimal [`LinearElasticity`]
//! with a consistent fourth-order tangent, finite-strain compressible
//! [`NeoHookean`] elasticity and finite-strain [`SaintVenantKirchhoff`]
//! hyperelasticity, both with first Piola-Kirchhoff stress and its tangent,
//! and small-strain [`J2Plasticity`] (von Mises) elastoplasticity with
//! isotropic hardening, a radial return mapping and the consistent
//! algorithmic tangent.
//!
//! All are parameterized by the Lamé constants `(lambda, mu)`. The admissible
//! set requires `mu > 0` and `lambda + 2 mu / DIM > 0`, which makes the linear
//! elasticity tensor positive definite in `DIM` dimensions (at `F = I` both
//! finite-strain tangents reduce to the same tensor).

mod j2_plasticity;
mod linear_elasticity;
mod neo_hookean;
mod saint_venant_kirchhoff;

pub use j2_plasticity::{J2Plasticity, J2Response, J2State};
pub use linear_elasticity::LinearElasticity;
pub use neo_hookean::NeoHookean;
pub use saint_venant_kirchhoff::SaintVenantKirchhoff;

use crate::base::{Scalar, Tensor2};
use crate::physics::Tensor4;
use crate::{Result, error};

/// Common interface of finite-strain hyperelastic materials.
///
/// The deformation gradient is `F = I + grad u` and the stored strain energy
/// is `W(F)`. The interface exposes the first Piola-Kirchhoff stress
/// `P = dW/dF` together with the material tangent `A = dP/dF`, which are the
/// stress and the linearization used by element assembly kernels such as
/// [`hyperelastic_element`](crate::physics::assembly::hyperelastic_element).
///
/// [`SaintVenantKirchhoff`] and [`NeoHookean`] implement it; a new material
/// only needs to provide a consistent stress/tangent pair to be usable by the
/// assembly kernels.
pub trait HyperelasticMaterial<const DIM: usize, T: Scalar> {
    /// First Piola-Kirchhoff stress `P_{iJ} = dW/dF_{iJ}` and material tangent
    /// `A_{iJkL} = dP_{iJ}/dF_{kL}` at the deformation gradient `F`.
    ///
    /// Returns an error for non-finite `F` or a non-positive Jacobian.
    fn pk1_stress_and_tangent(
        &self,
        f: &Tensor2<DIM, T>,
    ) -> Result<(Tensor2<DIM, T>, Tensor4<DIM, T>)>;
}

/// Transcendental operations required by material models but absent from the
/// sealed base [`Scalar`] trait.
///
/// Only the two supported base scalars implement it, so generic material code
/// stays as usable as the base tensor API allows.
pub trait MaterialScalar: Scalar {
    /// Natural logarithm.
    fn ln(self) -> Self;
}

impl MaterialScalar for f64 {
    fn ln(self) -> Self {
        f64::ln(self)
    }
}

impl MaterialScalar for f32 {
    fn ln(self) -> Self {
        f32::ln(self)
    }
}

/// Validate Lamé parameters in `DIM` dimensions: finite values, `mu > 0` and
/// `lambda + 2 mu / DIM > 0` (positive bulk modulus).
pub(crate) fn validate_lame<const DIM: usize, T: Scalar>(lambda: T, mu: T) -> Result<()> {
    if !lambda.is_finite() || !mu.is_finite() {
        return Err(error("Lame parameters must be finite"));
    }
    if mu <= T::zero() {
        return Err(error("Lame parameter mu must be positive"));
    }
    let bulk = lambda + T::from_f64(2.0) * mu / T::from_f64(DIM as f64);
    if !bulk.is_finite() || bulk <= T::zero() {
        return Err(error(
            "Lame parameters must satisfy lambda + 2 mu / DIM > 0",
        ));
    }
    Ok(())
}

/// Convert Young's modulus `E > 0` and Poisson's ratio `-1 < nu < 0.5` to Lamé
/// parameters `mu = E / (2 (1 + nu))` and
/// `lambda = E nu / ((1 + nu) (1 - 2 nu))`.
pub(crate) fn lame_from_young_poisson<T: Scalar>(young: T, poisson: T) -> Result<(T, T)> {
    if !young.is_finite() || young <= T::zero() {
        return Err(error("Young's modulus must be finite and positive"));
    }
    let half = T::from_f64(0.5);
    if !poisson.is_finite() || poisson <= -T::one() || poisson >= half {
        return Err(error("Poisson's ratio must be finite and in (-1, 0.5)"));
    }
    let one_plus = T::one() + poisson;
    let mu = young / (T::from_f64(2.0) * one_plus);
    let lambda = young * poisson / (one_plus * (T::one() - T::from_f64(2.0) * poisson));
    Ok((lambda, mu))
}
