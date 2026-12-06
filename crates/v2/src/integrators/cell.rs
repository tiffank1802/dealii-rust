#![forbid(unsafe_code)]

//! Cell-level bilinear forms built on [`FEValues`].
//!
//! Each integrator loops over the quadrature points of an already
//! reinitialized [`FEValues`] object and accumulates a dense
//! [`LocalMatrix`]. The element may be scalar or vector valued: every form is
//! evaluated component-wise and summed over the element's components, matching
//! deal.II's `LocalIntegrators` conventions.

use crate::base::{Scalar, Tensor1};
use crate::fe_values::FEValues;
use crate::integrators::LocalMatrix;
use crate::{Result, error};

/// Local mass matrix `M(i,j) = ∫_Z φ_i · φ_j dx`, summed over all components.
///
/// For a partition-of-unity element the entries sum to the cell measure
/// (`∫ (Σ φ_i)² = |Z|` per component). Requires
/// [`UpdateFlags::VALUES`](crate::fe_values::UpdateFlags::VALUES) and
/// [`UpdateFlags::JXW`](crate::fe_values::UpdateFlags::JXW); it also works on
/// embedded cells (`SPACEDIM != DIM`) because no gradients are involved.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct MassIntegrator;

impl MassIntegrator {
    /// Compute the local mass matrix of `fe_values`.
    pub fn cell_matrix<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
    ) -> Result<LocalMatrix<T>> {
        let n_dofs = fe_values.dofs_per_cell();
        let n_components = fe_values.n_components();
        let mut matrix = LocalMatrix::zero(n_dofs, n_dofs);
        for q in 0..fe_values.n_quadrature_points() {
            let weight = fe_values.jxw(q);
            for i in 0..n_dofs {
                // Only the upper triangle is integrated; the symmetric entry is
                // mirrored so the result is symmetric bit for bit.
                for j in 0..=i {
                    let mut sum = T::zero();
                    for comp in 0..n_components {
                        sum += fe_values.shape_value_component(i, comp, q)
                            * fe_values.shape_value_component(j, comp, q);
                    }
                    let value = weight * sum;
                    matrix[(i, j)] += value;
                    if i != j {
                        matrix[(j, i)] += value;
                    }
                }
            }
        }
        Ok(matrix)
    }
}

/// Local Laplacian `A(i,j) = ∫_Z ∇φ_i : ∇φ_j dx`, summed over all components.
///
/// This is the vector Laplacian applied component-wise, the velocity block of
/// the Stokes operator. Requires
/// [`UpdateFlags::GRADIENTS`](crate::fe_values::UpdateFlags::GRADIENTS) and
/// [`UpdateFlags::JXW`](crate::fe_values::UpdateFlags::JXW), and a square
/// Jacobian (`SPACEDIM == DIM`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct DiffusionIntegrator;

impl DiffusionIntegrator {
    /// Compute the local diffusion (stiffness) matrix of `fe_values`.
    pub fn cell_matrix<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
    ) -> Result<LocalMatrix<T>> {
        if SPACEDIM != DIM {
            return Err(error(
                "DiffusionIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        let n_dofs = fe_values.dofs_per_cell();
        let n_components = fe_values.n_components();
        let mut matrix = LocalMatrix::zero(n_dofs, n_dofs);
        for q in 0..fe_values.n_quadrature_points() {
            let weight = fe_values.jxw(q);
            for i in 0..n_dofs {
                for j in 0..=i {
                    let mut sum = T::zero();
                    for comp in 0..n_components {
                        sum += fe_values
                            .shape_grad_component(i, comp, q)
                            .dot(fe_values.shape_grad_component(j, comp, q));
                    }
                    let value = weight * sum;
                    matrix[(i, j)] += value;
                    if i != j {
                        matrix[(j, i)] += value;
                    }
                }
            }
        }
        Ok(matrix)
    }
}

/// Local advection matrix `M(i,j) = ∫_Z (w · ∇φ_j) φ_i dx` for a velocity
/// field `w`, summed over all components.
///
/// The derivative acts on the trial function (conservation form). For a
/// constant velocity the matrix is skew-symmetric because
/// `∫ (w·∇φ_j) φ_i = -∫ (w·∇φ_i) φ_j` when `div w = 0`. Requires
/// [`UpdateFlags::GRADIENTS`](crate::fe_values::UpdateFlags::GRADIENTS),
/// [`UpdateFlags::VALUES`](crate::fe_values::UpdateFlags::VALUES), and
/// [`UpdateFlags::JXW`](crate::fe_values::UpdateFlags::JXW), and
/// `SPACEDIM == DIM`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct AdvectionIntegrator;

impl AdvectionIntegrator {
    /// Compute the local advection matrix of `fe_values` for `velocity`.
    ///
    /// `velocity` holds either one vector (constant field) or one vector per
    /// quadrature point; any other length is rejected.
    pub fn cell_matrix<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        velocity: &[Tensor1<DIM, T>],
    ) -> Result<LocalMatrix<T>> {
        if SPACEDIM != DIM {
            return Err(error(
                "AdvectionIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        let n_q_points = fe_values.n_quadrature_points();
        if velocity.is_empty() {
            return Err(error(
                "AdvectionIntegrator requires at least one velocity value",
            ));
        }
        if velocity.len() != 1 && velocity.len() != n_q_points {
            return Err(error(
                "AdvectionIntegrator velocity must have length 1 or the number of quadrature points",
            ));
        }
        let per_point = velocity.len() == n_q_points;
        let n_dofs = fe_values.dofs_per_cell();
        let n_components = fe_values.n_components();
        let mut matrix = LocalMatrix::zero(n_dofs, n_dofs);
        for q in 0..n_q_points {
            let velocity_q = velocity[if per_point { q } else { 0 }];
            let weight = fe_values.jxw(q);
            for i in 0..n_dofs {
                for j in 0..n_dofs {
                    let mut sum = T::zero();
                    for comp in 0..n_components {
                        sum += velocity_q.dot(fe_values.shape_grad_component(j, comp, q))
                            * fe_values.shape_value_component(i, comp, q);
                    }
                    matrix[(i, j)] += weight * sum;
                }
            }
        }
        Ok(matrix)
    }
}

/// Local divergence coupling `M(i,j) = ∫_Z φ_i[scalar_comp] div(φ_j[vector block]) dx`.
///
/// The trial DoF `j` contributes through the `DIM` components starting at
/// `vector_comp` (interpreted as a vector field), and the test DoF `i` through
/// the single component `scalar_comp`. The returned matrix is square with
/// `dofs_per_cell` rows and columns: on a mixed element only the
/// `scalar_comp` rows and vector-block columns are populated, so the result can
/// be added directly to a saddle-point matrix. Requires
/// [`UpdateFlags::GRADIENTS`](crate::fe_values::UpdateFlags::GRADIENTS),
/// [`UpdateFlags::VALUES`](crate::fe_values::UpdateFlags::VALUES), and
/// [`UpdateFlags::JXW`](crate::fe_values::UpdateFlags::JXW), and
/// `SPACEDIM == DIM`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct DivergenceIntegrator;

impl DivergenceIntegrator {
    /// Compute the local divergence matrix of `fe_values`.
    ///
    /// Returns an error when `vector_comp..vector_comp + DIM` or `scalar_comp`
    /// lie outside the element's components.
    pub fn cell_matrix<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        vector_comp: usize,
        scalar_comp: usize,
    ) -> Result<LocalMatrix<T>> {
        if SPACEDIM != DIM {
            return Err(error(
                "DivergenceIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        let n_components = fe_values.n_components();
        let vector_end = vector_comp
            .checked_add(DIM)
            .ok_or_else(|| error("DivergenceIntegrator vector component range overflow"))?;
        if vector_end > n_components {
            return Err(error(
                "DivergenceIntegrator vector component range out of bounds",
            ));
        }
        if scalar_comp >= n_components {
            return Err(error("DivergenceIntegrator scalar component out of bounds"));
        }
        let vector = fe_values.vector(vector_comp);
        let scalar = fe_values.scalar(scalar_comp);
        let n_dofs = fe_values.dofs_per_cell();
        let mut matrix = LocalMatrix::zero(n_dofs, n_dofs);
        for q in 0..fe_values.n_quadrature_points() {
            let weight = fe_values.jxw(q);
            for i in 0..n_dofs {
                let test = scalar.value(i, q);
                for j in 0..n_dofs {
                    matrix[(i, j)] += weight * test * vector.divergence(j, q);
                }
            }
        }
        Ok(matrix)
    }
}
