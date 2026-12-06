#![forbid(unsafe_code)]

//! Discontinuous Galerkin face terms: SIPG diffusion and upwind/Rusanov
//! advection.
//!
//! Every kernel evaluates two [`FEFaceValues`] objects describing the two
//! sides of one interior face. Side 1 (`fe1`) fixes the outward normal `n` and
//! the face measure `JxW`; side 2 (`fe2`) is evaluated with the same
//! [`FaceQuadrature`](crate::fe_values::FaceQuadrature) so quadrature point `q`
//! on both sides refers to the same physical point. The caller is responsible
//! for passing the faces with matching intrinsic orientation, as usual when
//! assembling interior faces.
//!
//! The four blocks of a face form are collected in [`FaceMatrixBlocks`]:
//! `m11`, `m12`, `m21`, and `m22`, where the first index is the test side and
//! the second the trial side.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.

use crate::base::{Scalar, Tensor1};
use crate::fe_values::FEFaceValues;
use crate::integrators::LocalMatrix;
use crate::{Result, error};

/// Dense `(n_1 + n_2) x (n_1 + n_2)` face form stored as four blocks.
///
/// Block `m11` couples test and trial functions of side 1, `m12` has side-1
/// test rows and side-2 trial columns, `m21` side-2 test rows and side-1 trial
/// columns, and `m22` couples side 2 with itself. The block dimensions may
/// differ between the sides (`n_1 != n_2`), e.g. on non-matching degrees.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceMatrixBlocks<T = f64> {
    /// Test side 1, trial side 1.
    pub m11: LocalMatrix<T>,
    /// Test side 1, trial side 2.
    pub m12: LocalMatrix<T>,
    /// Test side 2, trial side 1.
    pub m21: LocalMatrix<T>,
    /// Test side 2, trial side 2.
    pub m22: LocalMatrix<T>,
}

impl<T: Scalar> FaceMatrixBlocks<T> {
    /// Number of DoFs on side 1.
    pub fn n_dofs_1(&self) -> usize {
        self.m11.rows()
    }

    /// Number of DoFs on side 2.
    pub fn n_dofs_2(&self) -> usize {
        self.m22.rows()
    }

    /// Quadratic form `x^T M x` with `x = (x1, x2)`.
    ///
    /// Returns an error when `x1` or `x2` does not match the block dimensions.
    pub fn quadratic_form(&self, x1: &[T], x2: &[T]) -> Result<T> {
        if x1.len() != self.n_dofs_1() || x2.len() != self.n_dofs_2() {
            return Err(error(
                "FaceMatrixBlocks::quadratic_form vector length does not match the blocks",
            ));
        }
        let mut sum = T::zero();
        for (i, &xi) in x1.iter().enumerate() {
            for (j, &xj) in x1.iter().enumerate() {
                sum += xi * self.m11[(i, j)] * xj;
            }
            for (j, &xj) in x2.iter().enumerate() {
                sum += xi * self.m12[(i, j)] * xj;
            }
        }
        for (i, &xi) in x2.iter().enumerate() {
            for (j, &xj) in x1.iter().enumerate() {
                sum += xi * self.m21[(i, j)] * xj;
            }
            for (j, &xj) in x2.iter().enumerate() {
                sum += xi * self.m22[(i, j)] * xj;
            }
        }
        Ok(sum)
    }
}

/// Outward unit normal of side 1 as a `DIM`-vector.
///
/// [`FEFaceValues::normal`] returns a `SPACEDIM` vector; this helper narrows it
/// after the caller has checked `SPACEDIM == DIM`.
fn face_normal<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    fe: &FEFaceValues<'_, DIM, SPACEDIM, T>,
    q: usize,
) -> Tensor1<DIM, T> {
    debug_assert_eq!(DIM, SPACEDIM);
    let normal = fe.normal(q);
    let mut out = [T::zero(); DIM];
    for (slot, &value) in out.iter_mut().zip(normal.0.iter()) {
        *slot = value;
    }
    Tensor1(out)
}

/// Validate that two face evaluations can be paired on one interior face.
fn validate_face_pair<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    fe1: &FEFaceValues<'_, DIM, SPACEDIM, T>,
    fe2: &FEFaceValues<'_, DIM, SPACEDIM, T>,
) -> Result<()> {
    if SPACEDIM != DIM {
        return Err(error(
            "face integrators require SPACEDIM == DIM for physical normals and gradients",
        ));
    }
    if fe1.n_quadrature_points() != fe2.n_quadrature_points() {
        return Err(error(
            "face integrators require both sides to use the same face quadrature",
        ));
    }
    if fe1.n_components() != fe2.n_components() {
        return Err(error(
            "face integrators require matching component counts on both sides",
        ));
    }
    Ok(())
}

/// Advection velocity at quadrature point `q`, allowing a constant field
/// (`velocity.len() == 1`) or one value per quadrature point.
fn velocity_at<const DIM: usize, T: Scalar>(
    velocity: &[Tensor1<DIM, T>],
    q: usize,
    n_q_points: usize,
) -> Result<Tensor1<DIM, T>> {
    if velocity.is_empty() {
        return Err(error("advection velocity requires at least one value"));
    }
    if velocity.len() != 1 && velocity.len() != n_q_points {
        return Err(error(
            "advection velocity must have length 1 or the number of quadrature points",
        ));
    }
    Ok(velocity[if velocity.len() == n_q_points { q } else { 0 }])
}

/// Symmetric interior penalty (SIPG) bilinear form on one interior face.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct InteriorPenaltyIntegrator;

impl InteriorPenaltyIntegrator {
    /// SIPG blocks with unit diffusion coefficient:
    /// `a(u, v) = ∫_F (γ [u][v] - {∇u}·[v n] - [u n]·{∇v}) ds`.
    pub fn face_matrix<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe1: &FEFaceValues<'_, DIM, SPACEDIM, T>,
        fe2: &FEFaceValues<'_, DIM, SPACEDIM, T>,
        penalty: T,
    ) -> Result<FaceMatrixBlocks<T>> {
        Self::face_matrix_with_coefficients(fe1, fe2, penalty, T::one(), T::one())
    }

    /// SIPG blocks with diffusion coefficients `factor1` and `factor2` on
    /// sides 1 and 2.
    ///
    /// `penalty` must be finite and non-negative (the stabilizing penalty
    /// `γ ~ p(p + 1) / h` is the caller's choice), and the coefficients must be
    /// finite and non-negative. Requires
    /// [`UpdateFlags::VALUES`](crate::fe_values::UpdateFlags::VALUES),
    /// [`UpdateFlags::GRADIENTS`](crate::fe_values::UpdateFlags::GRADIENTS),
    /// [`UpdateFlags::JXW`](crate::fe_values::UpdateFlags::JXW), and
    /// [`UpdateFlags::NORMALS`](crate::fe_values::UpdateFlags::NORMALS) on both
    /// face evaluations, with `SPACEDIM == DIM`.
    pub fn face_matrix_with_coefficients<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe1: &FEFaceValues<'_, DIM, SPACEDIM, T>,
        fe2: &FEFaceValues<'_, DIM, SPACEDIM, T>,
        penalty: T,
        factor1: T,
        factor2: T,
    ) -> Result<FaceMatrixBlocks<T>> {
        validate_face_pair(fe1, fe2)?;
        if !penalty.is_finite() || penalty < T::zero() {
            return Err(error(
                "InteriorPenaltyIntegrator penalty must be finite and non-negative",
            ));
        }
        if !factor1.is_finite() || factor1 < T::zero() {
            return Err(error(
                "InteriorPenaltyIntegrator side-1 coefficient must be finite and non-negative",
            ));
        }
        if !factor2.is_finite() || factor2 < T::zero() {
            return Err(error(
                "InteriorPenaltyIntegrator side-2 coefficient must be finite and non-negative",
            ));
        }

        let n1 = fe1.dofs_per_cell();
        let n2 = fe2.dofs_per_cell();
        let n_components = fe1.n_components();
        let mut blocks = FaceMatrixBlocks {
            m11: LocalMatrix::zero(n1, n1),
            m12: LocalMatrix::zero(n1, n2),
            m21: LocalMatrix::zero(n2, n1),
            m22: LocalMatrix::zero(n2, n2),
        };
        let half = T::from_f64(0.5);

        for q in 0..fe1.n_quadrature_points() {
            let dx = fe1.jxw(q);
            let normal = face_normal(fe1, q);

            for i in 0..n1 {
                for j in 0..n1 {
                    let mut acc = T::zero();
                    for c in 0..n_components {
                        let vi = fe1.shape_value_component(i, c, q);
                        let ui = fe1.shape_value_component(j, c, q);
                        let dnvi = normal.dot(fe1.shape_grad_component(i, c, q));
                        let dnui = normal.dot(fe1.shape_grad_component(j, c, q));
                        acc += -half * factor1 * dnvi * ui - half * factor1 * dnui * vi
                            + penalty * ui * vi;
                    }
                    blocks.m11[(i, j)] += dx * acc;
                }
                for j in 0..n2 {
                    let mut acc = T::zero();
                    for c in 0..n_components {
                        let vi = fe1.shape_value_component(i, c, q);
                        let ue = fe2.shape_value_component(j, c, q);
                        let dnvi = normal.dot(fe1.shape_grad_component(i, c, q));
                        let dnue = normal.dot(fe2.shape_grad_component(j, c, q));
                        acc += half * factor1 * dnvi * ue
                            - half * factor2 * dnue * vi
                            - penalty * ue * vi;
                    }
                    blocks.m12[(i, j)] += dx * acc;
                }
            }

            for i in 0..n2 {
                for j in 0..n1 {
                    let mut acc = T::zero();
                    for c in 0..n_components {
                        let ve = fe2.shape_value_component(i, c, q);
                        let ui = fe1.shape_value_component(j, c, q);
                        let dnve = normal.dot(fe2.shape_grad_component(i, c, q));
                        let dnui = normal.dot(fe1.shape_grad_component(j, c, q));
                        acc += -half * factor2 * dnve * ui + half * factor1 * dnui * ve
                            - penalty * ui * ve;
                    }
                    blocks.m21[(i, j)] += dx * acc;
                }
                for j in 0..n2 {
                    let mut acc = T::zero();
                    for c in 0..n_components {
                        let ve = fe2.shape_value_component(i, c, q);
                        let ue = fe2.shape_value_component(j, c, q);
                        let dnve = normal.dot(fe2.shape_grad_component(i, c, q));
                        let dnue = normal.dot(fe2.shape_grad_component(j, c, q));
                        acc += half * factor2 * dnve * ue
                            + half * factor2 * dnue * ve
                            + penalty * ue * ve;
                    }
                    blocks.m22[(i, j)] += dx * acc;
                }
            }
        }
        Ok(blocks)
    }
}

/// Upwind and Rusanov (local Lax-Friedrichs) advection fluxes on one interior
/// face.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct UpwindIntegrator;

impl UpwindIntegrator {
    /// Upwind flux `∫_F (w·n) û [v] ds`, where `û` is the value on the
    /// upwind side and `[v] = v_1 - v_2`.
    ///
    /// `velocity` holds either one vector (constant field) or one vector per
    /// quadrature point. Requires `VALUES`, `JXW`, and `NORMALS` on both face
    /// evaluations, with `SPACEDIM == DIM`.
    pub fn face_matrix<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe1: &FEFaceValues<'_, DIM, SPACEDIM, T>,
        fe2: &FEFaceValues<'_, DIM, SPACEDIM, T>,
        velocity: &[Tensor1<DIM, T>],
    ) -> Result<FaceMatrixBlocks<T>> {
        validate_face_pair(fe1, fe2)?;
        // The Rusanov flux with lambda = |w·n| is the upwind flux.
        let mut radius = Vec::with_capacity(fe1.n_quadrature_points());
        for q in 0..fe1.n_quadrature_points() {
            let w = velocity_at(velocity, q, fe1.n_quadrature_points())?;
            radius.push(w.dot(face_normal(fe1, q)).abs());
        }
        Self::rusanov_face_matrix(fe1, fe2, velocity, &radius)
    }

    /// Rusanov (local Lax-Friedrichs) flux with a local spectral radius
    /// `λ >= |w·n|`:
    /// `F̂ = ½ (F_1 + F_2)·n + ½ λ (u_1 - u_2)`.
    ///
    /// `spectral_radius` holds either one value (constant) or one per
    /// quadrature point. It must be finite, non-negative, and bound `|w·n|`;
    /// `λ = |w·n|` reproduces the upwind flux and larger values add
    /// dissipation.
    pub fn rusanov_face_matrix<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe1: &FEFaceValues<'_, DIM, SPACEDIM, T>,
        fe2: &FEFaceValues<'_, DIM, SPACEDIM, T>,
        velocity: &[Tensor1<DIM, T>],
        spectral_radius: &[T],
    ) -> Result<FaceMatrixBlocks<T>> {
        validate_face_pair(fe1, fe2)?;
        let n_q_points = fe1.n_quadrature_points();
        if spectral_radius.is_empty() {
            return Err(error("Rusanov spectral radius requires at least one value"));
        }
        if spectral_radius.len() != 1 && spectral_radius.len() != n_q_points {
            return Err(error(
                "Rusanov spectral radius must have length 1 or the number of quadrature points",
            ));
        }
        for &lambda in spectral_radius {
            if !lambda.is_finite() || lambda < T::zero() {
                return Err(error(
                    "Rusanov spectral radius must be finite and non-negative",
                ));
            }
        }

        let n1 = fe1.dofs_per_cell();
        let n2 = fe2.dofs_per_cell();
        let n_components = fe1.n_components();
        let mut blocks = FaceMatrixBlocks {
            m11: LocalMatrix::zero(n1, n1),
            m12: LocalMatrix::zero(n1, n2),
            m21: LocalMatrix::zero(n2, n1),
            m22: LocalMatrix::zero(n2, n2),
        };
        let half = T::from_f64(0.5);
        let per_point = spectral_radius.len() == n_q_points && n_q_points > 1;

        for q in 0..n_q_points {
            let dx = fe1.jxw(q);
            let w = velocity_at(velocity, q, n_q_points)?;
            let beta = w.dot(face_normal(fe1, q));
            let lambda = spectral_radius[if per_point { q } else { 0 }];
            if lambda < beta.abs() {
                return Err(error(
                    "Rusanov spectral radius must bound |w·n| at every quadrature point",
                ));
            }
            let central = half * beta;
            let dissipative = half * lambda;

            for i in 0..n1 {
                for j in 0..n1 {
                    let mut mass = T::zero();
                    for c in 0..n_components {
                        mass +=
                            fe1.shape_value_component(i, c, q) * fe1.shape_value_component(j, c, q);
                    }
                    blocks.m11[(i, j)] += dx * (central + dissipative) * mass;
                }
                for j in 0..n2 {
                    let mut mass = T::zero();
                    for c in 0..n_components {
                        mass +=
                            fe1.shape_value_component(i, c, q) * fe2.shape_value_component(j, c, q);
                    }
                    blocks.m12[(i, j)] += dx * (central - dissipative) * mass;
                }
            }
            for i in 0..n2 {
                for j in 0..n1 {
                    let mut mass = T::zero();
                    for c in 0..n_components {
                        mass +=
                            fe2.shape_value_component(i, c, q) * fe1.shape_value_component(j, c, q);
                    }
                    blocks.m21[(i, j)] -= dx * (central + dissipative) * mass;
                }
                for j in 0..n2 {
                    let mut mass = T::zero();
                    for c in 0..n_components {
                        mass +=
                            fe2.shape_value_component(i, c, q) * fe2.shape_value_component(j, c, q);
                    }
                    blocks.m22[(i, j)] -= dx * (central - dissipative) * mass;
                }
            }
        }
        Ok(blocks)
    }
}
