#![forbid(unsafe_code)]

//! Compressible isotropic Neo-Hookean elasticity.

use crate::Result;
use crate::base::{Scalar, SymmetricTensor2, Tensor2};
use crate::physics::Tensor4;
use crate::physics::kinematics::{inverse, jacobian};

use super::{HyperelasticMaterial, MaterialScalar, lame_from_young_poisson, validate_lame};

/// Compressible isotropic Neo-Hookean material.
///
/// The strain energy is
/// `W(F) = mu/2 (I1 - DIM) - mu ln J + lambda/2 (ln J)^2` with `I1 = tr(F^T F)`
/// and `J = det F`, so that `W(I) = 0` and the small-strain limit reproduces
/// [`LinearElasticity`](super::LinearElasticity) with the same Lamé constants.
///
/// The first Piola-Kirchhoff stress is `P = dW/dF` and the tangent is
/// `A = dP/dF`, both derived analytically and checked against finite
/// differences.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeoHookean<const DIM: usize, T = f64> {
    lambda: T,
    mu: T,
}

impl<const DIM: usize, T: Scalar> NeoHookean<DIM, T> {
    /// Construct validated Lamé parameters.
    ///
    /// Requires finite values, `mu > 0` and `lambda + 2 mu / DIM > 0`.
    pub fn new(lambda: T, mu: T) -> Result<Self> {
        validate_lame::<DIM, T>(lambda, mu)?;
        Ok(Self { lambda, mu })
    }

    /// Construct from Young's modulus `E > 0` and Poisson's ratio
    /// `-1 < nu < 0.5`.
    pub fn from_young_poisson(young: T, poisson: T) -> Result<Self> {
        let (lambda, mu) = lame_from_young_poisson(young, poisson)?;
        Self::new(lambda, mu)
    }

    /// First Lamé parameter.
    pub fn lambda(&self) -> T {
        self.lambda
    }

    /// Shear modulus.
    pub fn mu(&self) -> T {
        self.mu
    }
}

impl<const DIM: usize, T: MaterialScalar> NeoHookean<DIM, T> {
    /// Shared quantities of the stress and tangent evaluations:
    /// `(J, F^-T, ln J)`.
    fn kinematics_quantities(&self, f: &Tensor2<DIM, T>) -> Result<(T, Tensor2<DIM, T>, T)> {
        let j = jacobian(f)?;
        let inverse_transpose = inverse(f)?.transpose();
        Ok((j, inverse_transpose, j.ln()))
    }

    /// Strain energy `W = mu/2 (I1 - DIM) - mu ln J + lambda/2 (ln J)^2`.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn strain_energy(&self, f: &Tensor2<DIM, T>) -> Result<T> {
        let j = jacobian(f)?;
        let ln_j = j.ln();
        let i1 = f.double_contract(f);
        let dim = T::from_f64(DIM as f64);
        Ok(T::from_f64(0.5) * self.mu * (i1 - dim) - self.mu * ln_j
            + T::from_f64(0.5) * self.lambda * ln_j * ln_j)
    }

    /// First Piola-Kirchhoff stress
    /// `P = mu F + (lambda ln J - mu) F^-T`.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn pk1_stress(&self, f: &Tensor2<DIM, T>) -> Result<Tensor2<DIM, T>> {
        let (_, inverse_transpose, ln_j) = self.kinematics_quantities(f)?;
        Ok(self.stress_from(f, &inverse_transpose, ln_j))
    }

    /// First Piola-Kirchhoff stress from already computed kinematic
    /// quantities.
    fn stress_from(
        &self,
        f: &Tensor2<DIM, T>,
        inverse_transpose: &Tensor2<DIM, T>,
        ln_j: T,
    ) -> Tensor2<DIM, T> {
        let coefficient = self.lambda * ln_j - self.mu;
        f.scale(self.mu).add(&inverse_transpose.scale(coefficient))
    }

    /// Tangent `A_{iJkL} = dP_{iJ}/dF_{kL}`
    /// `= mu delta_{ik} delta_{JL}
    ///  + (mu - lambda ln J) F^-T_{iL} F^-T_{kJ}
    ///  + lambda F^-T_{iJ} F^-T_{kL}`.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn tangent(&self, f: &Tensor2<DIM, T>) -> Result<Tensor4<DIM, T>> {
        let (_, inverse_transpose, ln_j) = self.kinematics_quantities(f)?;
        Ok(self.tangent_from(&inverse_transpose, ln_j))
    }

    /// Tangent from already computed kinematic quantities.
    fn tangent_from(&self, inverse_transpose: &Tensor2<DIM, T>, ln_j: T) -> Tensor4<DIM, T> {
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        let coefficient = self.mu - self.lambda * ln_j;
        for i in 0..DIM {
            for j in 0..DIM {
                for k in 0..DIM {
                    for l in 0..DIM {
                        let delta_ik = if i == k { T::one() } else { T::zero() };
                        let delta_jl = if j == l { T::one() } else { T::zero() };
                        data[i][j][k][l] = self.mu * delta_ik * delta_jl
                            + coefficient * inverse_transpose.0[i][l] * inverse_transpose.0[k][j]
                            + self.lambda * inverse_transpose.0[i][j] * inverse_transpose.0[k][l];
                    }
                }
            }
        }
        Tensor4(data)
    }

    /// First Piola-Kirchhoff stress and tangent in one pass, sharing the
    /// inverse and the logarithm.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn pk1_stress_and_tangent(
        &self,
        f: &Tensor2<DIM, T>,
    ) -> Result<(Tensor2<DIM, T>, Tensor4<DIM, T>)> {
        let (_, inverse_transpose, ln_j) = self.kinematics_quantities(f)?;
        Ok((
            self.stress_from(f, &inverse_transpose, ln_j),
            self.tangent_from(&inverse_transpose, ln_j),
        ))
    }

    /// Kirchhoff stress `tau = P F^T`; symmetric for a hyperelastic material.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn kirchhoff_stress(&self, f: &Tensor2<DIM, T>) -> Result<Tensor2<DIM, T>> {
        Ok(self.pk1_stress(f)?.matmul(&f.transpose()))
    }

    /// Cauchy stress `sigma = tau / J`, returned as a symmetric tensor.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn cauchy_stress(&self, f: &Tensor2<DIM, T>) -> Result<SymmetricTensor2<DIM, T>> {
        let j = jacobian(f)?;
        Ok(self.kirchhoff_stress(f)?.symmetrize().scale(T::one() / j))
    }

    /// Second Piola-Kirchhoff stress `S = F^-1 P`, returned as a symmetric
    /// tensor.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn pk2_stress(&self, f: &Tensor2<DIM, T>) -> Result<SymmetricTensor2<DIM, T>> {
        let inverse = inverse(f)?;
        Ok(inverse.matmul(&self.pk1_stress(f)?).symmetrize())
    }
}

impl<const DIM: usize, T: MaterialScalar> HyperelasticMaterial<DIM, T> for NeoHookean<DIM, T> {
    fn pk1_stress_and_tangent(
        &self,
        f: &Tensor2<DIM, T>,
    ) -> Result<(Tensor2<DIM, T>, Tensor4<DIM, T>)> {
        NeoHookean::pk1_stress_and_tangent(self, f)
    }
}
