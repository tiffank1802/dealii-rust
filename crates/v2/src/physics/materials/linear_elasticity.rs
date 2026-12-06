#![forbid(unsafe_code)]

//! Isotropic linear elasticity.

use crate::Result;
use crate::base::{Scalar, SymmetricTensor2};
use crate::physics::Tensor4;

use super::{lame_from_young_poisson, validate_lame};

/// Isotropic linear elasticity with Lamé parameters `(lambda, mu)`.
///
/// The stress is `sigma = lambda tr(epsilon) I + 2 mu epsilon` and the
/// consistent tangent is
/// `C_{ijkl} = lambda delta_{ij} delta_{kl} + mu (delta_{ik} delta_{jl} + delta_{il} delta_{jk})`,
/// so that `sigma = C : epsilon` for every symmetric strain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearElasticity<const DIM: usize, T = f64> {
    lambda: T,
    mu: T,
}

impl<const DIM: usize, T: Scalar> LinearElasticity<DIM, T> {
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

    /// Stress `sigma = lambda tr(epsilon) I + 2 mu epsilon`.
    pub fn stress(&self, strain: &SymmetricTensor2<DIM, T>) -> SymmetricTensor2<DIM, T> {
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

    /// Consistent tangent `C = lambda I otimes I + 2 mu S`.
    pub fn tangent(&self) -> Tensor4<DIM, T> {
        let mut data = [[[[T::zero(); DIM]; DIM]; DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                for k in 0..DIM {
                    for l in 0..DIM {
                        let delta_ij = if i == j { T::one() } else { T::zero() };
                        let delta_kl = if k == l { T::one() } else { T::zero() };
                        let delta_ik = if i == k { T::one() } else { T::zero() };
                        let delta_jl = if j == l { T::one() } else { T::zero() };
                        let delta_il = if i == l { T::one() } else { T::zero() };
                        let delta_jk = if j == k { T::one() } else { T::zero() };
                        data[i][j][k][l] = self.lambda * delta_ij * delta_kl
                            + self.mu * (delta_ik * delta_jl + delta_il * delta_jk);
                    }
                }
            }
        }
        Tensor4(data)
    }

    /// Strain energy `W = lambda (tr epsilon)^2 / 2 + mu epsilon : epsilon`.
    pub fn strain_energy(&self, strain: &SymmetricTensor2<DIM, T>) -> T {
        let trace = strain.trace();
        T::from_f64(0.5) * self.lambda * trace * trace + self.mu * strain.double_contract(strain)
    }

    /// Stress and consistent tangent in one pass.
    pub fn stress_and_tangent(
        &self,
        strain: &SymmetricTensor2<DIM, T>,
    ) -> (SymmetricTensor2<DIM, T>, Tensor4<DIM, T>) {
        (self.stress(strain), self.tangent())
    }

    /// Validate that the stored parameters are admissible.
    pub fn validate(&self) -> Result<()> {
        validate_lame::<DIM, T>(self.lambda, self.mu)
    }
}
