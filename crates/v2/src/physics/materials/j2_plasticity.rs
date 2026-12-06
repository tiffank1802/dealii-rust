#![forbid(unsafe_code)]

//! Small-strain J2 (von Mises) elastoplasticity with isotropic hardening.

use crate::Result;
use crate::base::{Scalar, SymmetricTensor2, Tensor2};
use crate::error;
use crate::physics::Tensor4;

use super::validate_lame;

/// Internal state of the J2 model at the beginning of an increment.
///
/// The state carries the plastic strain tensor `epsilon_p` (deviatoric, since
/// the flow is isochoric) and the accumulated equivalent plastic strain
/// `alpha = integral of ||d epsilon_p|| sqrt(2/3)`, which drives isotropic
/// hardening.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct J2State<const DIM: usize, T = f64> {
    /// Plastic strain `epsilon_p`.
    pub plastic_strain: SymmetricTensor2<DIM, T>,
    /// Accumulated equivalent plastic strain `alpha`.
    pub equivalent_plastic_strain: T,
}

impl<const DIM: usize, T: Scalar> J2State<DIM, T> {
    /// Virgin state: no plastic strain and no hardening.
    pub fn zero() -> Self {
        Self {
            plastic_strain: SymmetricTensor2::zero(),
            equivalent_plastic_strain: T::zero(),
        }
    }

    /// Construct a validated state.
    ///
    /// Requires finite plastic strain entries and a finite, non-negative
    /// equivalent plastic strain.
    pub fn new(
        plastic_strain: SymmetricTensor2<DIM, T>,
        equivalent_plastic_strain: T,
    ) -> Result<Self> {
        if plastic_strain
            .0
            .iter()
            .flatten()
            .any(|value| !T::is_finite(*value))
        {
            return Err(error("plastic strain must have finite entries"));
        }
        if !equivalent_plastic_strain.is_finite() || equivalent_plastic_strain < T::zero() {
            return Err(error(
                "equivalent plastic strain must be finite and non-negative",
            ));
        }
        Ok(Self {
            plastic_strain,
            equivalent_plastic_strain,
        })
    }
}

/// Outcome of one J2 return mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct J2Response<const DIM: usize, T = f64> {
    /// Stress at the end of the increment.
    pub stress: SymmetricTensor2<DIM, T>,
    /// Consistent algorithmic tangent `d sigma / d epsilon`, with the state at
    /// the beginning of the increment held fixed.
    pub tangent: Tensor4<DIM, T>,
    /// State at the end of the increment.
    pub state: J2State<DIM, T>,
    /// Plastic multiplier increment `delta gamma >= 0` (also the increment of
    /// the equivalent plastic strain).
    pub plastic_multiplier: T,
    /// Incremental plastic dissipation
    /// `integral (q - H alpha) d gamma = delta gamma^2 (3 mu + H) / 2 >= 0`.
    pub dissipated_energy: T,
    /// Whether the increment was plastic.
    pub yielded: bool,
}

/// Small-strain J2 (von Mises) elastoplasticity with linear isotropic
/// hardening and Lamé parameters `(lambda, mu)`.
///
/// The yield function is `f(sigma, alpha) = q(sigma) - (sigma_y + H alpha)`
/// with the equivalent von Mises stress `q = sqrt(3/2 ||dev sigma||^2)`, the
/// initial yield stress `sigma_y >= 0`, the isotropic hardening modulus
/// `H >= 0` and the accumulated equivalent plastic strain `alpha`. The flow
/// rule is associative, `d epsilon_p = d gamma (3/2) dev(sigma) / q`, and
/// `d alpha = d gamma`, so `H` is the slope of the uniaxial stress versus the
/// plastic strain. `H = 0` is the perfectly plastic limit.
///
/// The model is written in `DIM` dimensions: `DIM = 3` is the classical von
/// Mises model, `DIM = 2` is the same constitutive equations restricted to
/// two-dimensional tensors with the two-dimensional deviatoric projector (not
/// plane strain).
///
/// The return mapping is a radial return (elastic predictor, plastic
/// corrector) and the tangent is the consistently linearised algorithmic
/// tangent, checked against finite differences.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct J2Plasticity<const DIM: usize, T = f64> {
    lambda: T,
    mu: T,
    yield_stress: T,
    hardening: T,
}

impl<const DIM: usize, T: Scalar> J2Plasticity<DIM, T> {
    /// Construct a validated J2 material.
    ///
    /// Requires admissible Lamé parameters, a finite `yield_stress >= 0` and a
    /// finite `hardening >= 0`.
    pub fn new(lambda: T, mu: T, yield_stress: T, hardening: T) -> Result<Self> {
        validate_lame::<DIM, T>(lambda, mu)?;
        if !yield_stress.is_finite() || yield_stress < T::zero() {
            return Err(error(
                "initial yield stress must be finite and non-negative",
            ));
        }
        if !hardening.is_finite() || hardening < T::zero() {
            return Err(error(
                "isotropic hardening modulus must be finite and non-negative",
            ));
        }
        Ok(Self {
            lambda,
            mu,
            yield_stress,
            hardening,
        })
    }

    /// First Lamé parameter.
    pub fn lambda(&self) -> T {
        self.lambda
    }

    /// Shear modulus.
    pub fn mu(&self) -> T {
        self.mu
    }

    /// Initial yield stress.
    pub fn yield_stress(&self) -> T {
        self.yield_stress
    }

    /// Isotropic hardening modulus.
    pub fn hardening(&self) -> T {
        self.hardening
    }

    /// Elastic tangent `C = lambda I otimes I + 2 mu S`.
    pub fn elastic_tangent(&self) -> Tensor4<DIM, T> {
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

    /// Elastic stress `sigma = lambda tr(epsilon) I + 2 mu epsilon`.
    pub fn elastic_stress(&self, strain: &SymmetricTensor2<DIM, T>) -> SymmetricTensor2<DIM, T> {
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

    /// Equivalent von Mises stress `q = sqrt(3/2 ||dev sigma||^2)`.
    pub fn equivalent_stress(&self, stress: &SymmetricTensor2<DIM, T>) -> T {
        let mean = stress.trace() / T::from_f64(DIM as f64);
        let mut sum = T::zero();
        for i in 0..DIM {
            for j in 0..DIM {
                let deviator = stress.0[i][j] - if i == j { mean } else { T::zero() };
                sum += deviator * deviator;
            }
        }
        (T::from_f64(1.5) * sum).sqrt()
    }

    /// Yield function `f = q(sigma) - (sigma_y + H alpha)`; negative inside
    /// the elastic domain, zero on the yield surface.
    pub fn yield_function(&self, stress: &SymmetricTensor2<DIM, T>, state: &J2State<DIM, T>) -> T {
        self.equivalent_stress(stress)
            - (self.yield_stress + self.hardening * state.equivalent_plastic_strain)
    }

    /// Return mapping from the total strain and the state at the beginning of
    /// the increment.
    ///
    /// Elastic predictor: if the trial stress lies inside the yield surface the
    /// response is elastic and the state is unchanged. Otherwise the plastic
    /// corrector returns the stress onto the expanded yield surface
    /// `q = sigma_y + H alpha` and updates the state.
    ///
    /// Returns an error for non-finite strain entries or an invalid state.
    pub fn return_mapping(
        &self,
        strain: &SymmetricTensor2<DIM, T>,
        state: &J2State<DIM, T>,
    ) -> Result<J2Response<DIM, T>> {
        if strain.0.iter().flatten().any(|value| !T::is_finite(*value)) {
            return Err(error("strain must have finite entries"));
        }
        if state
            .plastic_strain
            .0
            .iter()
            .flatten()
            .any(|value| !T::is_finite(*value))
            || !state.equivalent_plastic_strain.is_finite()
            || state.equivalent_plastic_strain < T::zero()
        {
            return Err(error("invalid plastic state"));
        }

        // Elastic predictor.
        let elastic_strain = strain.add(&state.plastic_strain.scale(-T::one()));
        let trial = self.elastic_stress(&elastic_strain);
        let mean = trial.trace() / T::from_f64(DIM as f64);
        let trial_deviator = trial.as_tensor2().add(&Tensor2::identity().scale(-mean));
        let q_trial = self.equivalent_stress(&trial);
        let radius = self.yield_stress + self.hardening * state.equivalent_plastic_strain;
        let yield_value = q_trial - radius;
        if yield_value <= T::zero() {
            return Ok(J2Response {
                stress: trial,
                tangent: self.elastic_tangent(),
                state: *state,
                plastic_multiplier: T::zero(),
                dissipated_energy: T::zero(),
                yielded: false,
            });
        }

        // Plastic corrector: q_trial > radius >= 0, so q_trial > 0.
        let three_mu = T::from_f64(3.0) * self.mu;
        let delta_gamma = yield_value / (three_mu + self.hardening);
        let flow = trial_deviator.scale(T::from_f64(1.5) * delta_gamma / q_trial);
        let plastic_strain = state.plastic_strain.add(&flow.symmetrize());
        let equivalent_plastic_strain = state.equivalent_plastic_strain + delta_gamma;
        let stress = trial
            .as_tensor2()
            .add(&trial_deviator.scale(-three_mu * delta_gamma / q_trial))
            .symmetrize();
        let tangent = self.consistent_tangent(&trial_deviator, q_trial, delta_gamma);
        let dissipated_energy =
            T::from_f64(0.5) * delta_gamma * delta_gamma * (three_mu + self.hardening);
        Ok(J2Response {
            stress,
            tangent,
            state: J2State {
                plastic_strain,
                equivalent_plastic_strain,
            },
            plastic_multiplier: delta_gamma,
            dissipated_energy,
            yielded: true,
        })
    }

    /// Consistent algorithmic tangent
    /// `C_ep = K I otimes I + 2 mu beta P + 2 mu (H/(3 mu + H) - beta) n otimes n`
    /// with `K = lambda + 2 mu / DIM`, the deviatoric projector
    /// `P = S - I otimes I / DIM`, `beta = 1 - 3 mu d gamma / q_trial` and the
    /// unit normal `n = sqrt(3/2) dev(sigma_trial) / q_trial`.
    fn consistent_tangent(
        &self,
        trial_deviator: &Tensor2<DIM, T>,
        q_trial: T,
        delta_gamma: T,
    ) -> Tensor4<DIM, T> {
        let dim = T::from_f64(DIM as f64);
        let bulk = self.lambda + T::from_f64(2.0) * self.mu / dim;
        let three_mu = T::from_f64(3.0) * self.mu;
        let beta = T::one() - three_mu * delta_gamma / q_trial;
        let normal_scale = T::from_f64(1.5).sqrt() / q_trial;
        let coefficient =
            T::from_f64(2.0) * self.mu * (self.hardening / (three_mu + self.hardening) - beta);
        let half = T::from_f64(0.5);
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
                        let projector = half * (delta_ik * delta_jl + delta_il * delta_jk)
                            - delta_ij * delta_kl / dim;
                        let normal_ij = normal_scale * trial_deviator.0[i][j];
                        let normal_kl = normal_scale * trial_deviator.0[k][l];
                        data[i][j][k][l] = bulk * delta_ij * delta_kl
                            + T::from_f64(2.0) * self.mu * beta * projector
                            + coefficient * normal_ij * normal_kl;
                    }
                }
            }
        }
        Tensor4(data)
    }

    /// Stress from the total strain starting from the virgin state.
    ///
    /// Returns an error for non-finite strain entries.
    pub fn stress(&self, strain: &SymmetricTensor2<DIM, T>) -> Result<SymmetricTensor2<DIM, T>> {
        Ok(self.return_mapping(strain, &J2State::zero())?.stress)
    }
}
