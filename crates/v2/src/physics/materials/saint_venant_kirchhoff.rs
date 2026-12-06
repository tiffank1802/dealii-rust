#![forbid(unsafe_code)]

//! St. Venant-Kirchhoff hyperelasticity.

use crate::Result;
use crate::base::{Scalar, SymmetricTensor2, Tensor2};
use crate::physics::Tensor4;
use crate::physics::kinematics::{green_lagrange_strain, jacobian};

use super::{HyperelasticMaterial, lame_from_young_poisson, validate_lame};

/// Isotropic St. Venant-Kirchhoff material with Lamé parameters
/// `(lambda, mu)`.
///
/// The strain energy is `W(E) = lambda/2 (tr E)^2 + mu E : E` in the
/// Green-Lagrange strain `E = (F^T F - I) / 2`, the simplest extension of
/// linear elasticity to finite strains. The second Piola-Kirchhoff stress is
/// `S = dW/dE = lambda tr(E) I + 2 mu E`, the first Piola-Kirchhoff stress is
/// `P = F S` and the tangent `A = dP/dF` is derived analytically:
/// `A_{iJkL} = delta_{ik} S_{JL} + lambda F_{iJ} F_{kL}
/// + mu (F_{iL} F_{kJ} + delta_{JL} (F F^T)_{ik})`.
///
/// The material is hyperelastic and frame-indifferent: under a spatial
/// rotation `F -> Q F` the strain is unchanged (`S -> S`), the first
/// Piola-Kirchhoff stress rotates (`P -> Q P`) and the energy is invariant.
/// For small strains it reduces to
/// [`LinearElasticity`](super::LinearElasticity) with the same Lamé constants.
///
/// Every stress or tangent evaluation validates the deformation gradient:
/// non-finite entries and `J = det F <= 0` are rejected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaintVenantKirchhoff<const DIM: usize, T = f64> {
    lambda: T,
    mu: T,
}

impl<const DIM: usize, T: Scalar> SaintVenantKirchhoff<DIM, T> {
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

    /// Validate that the stored parameters are admissible.
    pub fn validate(&self) -> Result<()> {
        validate_lame::<DIM, T>(self.lambda, self.mu)
    }

    /// Second Piola-Kirchhoff stress `S = lambda tr(E) I + 2 mu E` from the
    /// Green-Lagrange strain.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn pk2_stress(&self, f: &Tensor2<DIM, T>) -> Result<SymmetricTensor2<DIM, T>> {
        jacobian(f)?;
        Ok(self.pk2_from(&green_lagrange_strain(f)))
    }

    /// Second Piola-Kirchhoff stress from an already computed strain.
    fn pk2_from(&self, strain: &SymmetricTensor2<DIM, T>) -> SymmetricTensor2<DIM, T> {
        let volumetric = self.lambda * strain.trace();
        let two_mu = T::from_f64(2.0) * self.mu;
        let mut data = [[T::zero(); DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                let identity = if i == j { T::one() } else { T::zero() };
                data[i][j] = volumetric * identity + two_mu * strain.0[i][j];
            }
        }
        SymmetricTensor2(data)
    }

    /// First Piola-Kirchhoff stress `P = F S`.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn pk1_stress(&self, f: &Tensor2<DIM, T>) -> Result<Tensor2<DIM, T>> {
        jacobian(f)?;
        let pk2 = self.pk2_from(&green_lagrange_strain(f));
        Ok(f.matmul(&pk2.as_tensor2()))
    }

    /// Tangent `A_{iJkL} = dP_{iJ} / dF_{kL}`.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn tangent(&self, f: &Tensor2<DIM, T>) -> Result<Tensor4<DIM, T>> {
        jacobian(f)?;
        let pk2 = self.pk2_from(&green_lagrange_strain(f));
        Ok(self.tangent_from(f, &pk2))
    }

    /// Tangent from already computed kinematic quantities.
    fn tangent_from(&self, f: &Tensor2<DIM, T>, pk2: &SymmetricTensor2<DIM, T>) -> Tensor4<DIM, T> {
        let f_ft = f.matmul(&f.transpose());
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                for k in 0..DIM {
                    for l in 0..DIM {
                        let delta_ik = if i == k { T::one() } else { T::zero() };
                        let delta_jl = if j == l { T::one() } else { T::zero() };
                        data[i][j][k][l] = delta_ik * pk2.0[l][j]
                            + self.lambda * f.0[i][j] * f.0[k][l]
                            + self.mu * (f.0[i][l] * f.0[k][j] + delta_jl * f_ft.0[i][k]);
                    }
                }
            }
        }
        Tensor4(data)
    }

    /// First Piola-Kirchhoff stress and tangent in one pass.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn pk1_stress_and_tangent(
        &self,
        f: &Tensor2<DIM, T>,
    ) -> Result<(Tensor2<DIM, T>, Tensor4<DIM, T>)> {
        jacobian(f)?;
        let pk2 = self.pk2_from(&green_lagrange_strain(f));
        Ok((f.matmul(&pk2.as_tensor2()), self.tangent_from(f, &pk2)))
    }

    /// Strain energy `W = lambda/2 (tr E)^2 + mu E : E`.
    ///
    /// Returns an error when `F` is non-finite or has `J <= 0`.
    pub fn strain_energy(&self, f: &Tensor2<DIM, T>) -> Result<T> {
        jacobian(f)?;
        let strain = green_lagrange_strain(f);
        let trace = strain.trace();
        Ok(T::from_f64(0.5) * self.lambda * trace * trace
            + self.mu * strain.double_contract(&strain))
    }
}

impl<const DIM: usize, T: Scalar> HyperelasticMaterial<DIM, T> for SaintVenantKirchhoff<DIM, T> {
    fn pk1_stress_and_tangent(
        &self,
        f: &Tensor2<DIM, T>,
    ) -> Result<(Tensor2<DIM, T>, Tensor4<DIM, T>)> {
        SaintVenantKirchhoff::pk1_stress_and_tangent(self, f)
    }
}
