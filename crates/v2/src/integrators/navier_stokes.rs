#![forbid(unsafe_code)]

//! Nonlinear convection kernels for the incompressible Navier-Stokes equations
//! and the linear Oseen pressure blocks.
//!
//! [`NavierStokesIntegrator`] evaluates the convective residual
//! `(u·∇u, v)` and its Newton linearization on a vector-valued velocity
//! element. [`OseenIntegrator`] assembles the Oseen blocks of a Taylor-Hood
//! system: convection `(w·∇u, v)`, pressure gradient `(∇p, v)`, and continuity
//! `(q, ∇·u)`.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.

use crate::base::{Quadrature, Scalar, Tensor1, Tensor2};
use crate::fe::{FESystem, FiniteElement};
use crate::fe_values::{FEValues, UpdateFlags};
use crate::grid::CellGeometry;
use crate::integrators::{AdvectionIntegrator, LocalMatrix};
use crate::mapping::Mapping;
use crate::{Result, error};

/// Convective term of the incompressible Navier-Stokes equations,
/// `N(u)_i = ∫_Z (u·∇u)·φ_i dx`, together with its Fréchet derivative.
///
/// The element is expected to be vector valued with at least `DIM` components;
/// the first `DIM` components are interpreted as the velocity (extra
/// components, such as the pressure of a Taylor-Hood system, have zero velocity
/// shape functions and do not contribute).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct NavierStokesIntegrator;

impl NavierStokesIntegrator {
    /// Validate the shared preconditions of the convection kernels.
    fn validate<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        values: &[T],
    ) -> Result<()> {
        if SPACEDIM != DIM {
            return Err(error(
                "NavierStokesIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        if fe_values.n_components() < DIM {
            return Err(error(
                "NavierStokesIntegrator requires at least DIM components",
            ));
        }
        if values.len() != fe_values.dofs_per_cell() {
            return Err(error(
                "NavierStokesIntegrator values length must equal the number of local DoFs",
            ));
        }
        Ok(())
    }

    /// Velocity field `u_h(x_q) = Σ_k values[k] φ_k(x_q)` at quadrature point `q`.
    fn velocity_at<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        values: &[T],
        q: usize,
    ) -> Tensor1<DIM, T> {
        let view = fe_values.vector(0);
        let mut velocity = Tensor1::zero();
        for (k, &value) in values.iter().enumerate() {
            velocity = velocity + view.value(k, q) * value;
        }
        velocity
    }

    /// Gradient `∇u_h(x_q) = Σ_k values[k] ∇φ_k(x_q)` at quadrature point `q`.
    fn gradient_at<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        values: &[T],
        q: usize,
    ) -> Tensor2<DIM, T> {
        let view = fe_values.vector(0);
        let mut gradient = Tensor2::zero();
        for (k, &value) in values.iter().enumerate() {
            gradient = gradient.add(&view.gradient(k, q).scale(value));
        }
        gradient
    }

    /// Convective residual `r_i = ∫_Z (u_h·∇u_h)·φ_i dx` for the local DoF
    /// vector `values`.
    ///
    /// Returns an error for embedded cells (`SPACEDIM != DIM`), for elements
    /// with fewer than `DIM` components, or when `values` does not have one
    /// entry per local DoF.
    pub fn convection_residual<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        values: &[T],
    ) -> Result<Vec<T>> {
        Self::validate(fe_values, values)?;
        let n_dofs = fe_values.dofs_per_cell();
        let view = fe_values.vector(0);
        let mut residual = vec![T::zero(); n_dofs];
        for q in 0..fe_values.n_quadrature_points() {
            let weight = fe_values.jxw(q);
            let velocity = Self::velocity_at(fe_values, values, q);
            let gradient = Self::gradient_at(fe_values, values, q);
            // (∇u) u, i.e. component c is Σ_d ∂_d u_c u_d.
            let advected = gradient.matvec(velocity);
            for (i, slot) in residual.iter_mut().enumerate() {
                *slot += weight * advected.dot(view.value(i, q));
            }
        }
        Ok(residual)
    }

    /// Newton tangent of the convective residual,
    /// `J = ∫_Z (δu·∇u)·v dx + ∫_Z (u·∇δu)·v dx`.
    ///
    /// This is the sum of [`Self::convection_tangent_test`] and
    /// [`Self::convection_tangent_trial`] evaluated at the same local DoF
    /// vector `values`.
    pub fn convection_tangent<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        values: &[T],
    ) -> Result<LocalMatrix<T>> {
        Self::validate(fe_values, values)?;
        let n_q_points = fe_values.n_quadrature_points();
        let mut velocity_at_q = Vec::with_capacity(n_q_points);
        for q in 0..n_q_points {
            velocity_at_q.push(Self::velocity_at(fe_values, values, q));
        }
        let mut tangent = Self::convection_tangent_trial(fe_values, &velocity_at_q)?;
        let test_part = Self::convection_tangent_test(fe_values, values)?;
        for i in 0..tangent.rows() {
            for j in 0..tangent.cols() {
                tangent[(i, j)] += test_part[(i, j)];
            }
        }
        Ok(tangent)
    }

    /// Trial-function part of the Newton tangent,
    /// `A(i,j) = ∫_Z (u_h·∇φ_j)·φ_i dx`.
    ///
    /// This is the linearization where the advecting field is frozen and the
    /// derivative acts on the trial velocity; it coincides with
    /// [`AdvectionIntegrator::cell_matrix`] for the same velocity field.
    /// `velocity` holds either one vector (constant field) or one vector per
    /// quadrature point.
    pub fn convection_tangent_trial<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        velocity: &[Tensor1<DIM, T>],
    ) -> Result<LocalMatrix<T>> {
        AdvectionIntegrator::cell_matrix(fe_values, velocity)
    }

    /// Test-function part of the Newton tangent,
    /// `B(i,j) = ∫_Z (φ_j·∇u_h)·φ_i dx`.
    ///
    /// This is the linearization where the gradient is frozen and the
    /// derivative acts on the advecting velocity.
    pub fn convection_tangent_test<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        values: &[T],
    ) -> Result<LocalMatrix<T>> {
        Self::validate(fe_values, values)?;
        let n_dofs = fe_values.dofs_per_cell();
        let view = fe_values.vector(0);
        let mut matrix = LocalMatrix::zero(n_dofs, n_dofs);
        for q in 0..fe_values.n_quadrature_points() {
            let weight = fe_values.jxw(q);
            let gradient = Self::gradient_at(fe_values, values, q);
            for i in 0..n_dofs {
                let vi = view.value(i, q);
                for j in 0..n_dofs {
                    let vj = view.value(j, q);
                    // v_i^T (∇u) v_j
                    let mut acc = T::zero();
                    for c in 0..DIM {
                        let mut row = T::zero();
                        for d in 0..DIM {
                            row += gradient.0[c][d] * vj.0[d];
                        }
                        acc += vi.0[c] * row;
                    }
                    matrix[(i, j)] += weight * acc;
                }
            }
        }
        Ok(matrix)
    }
}

/// Local Oseen blocks of a Taylor-Hood system.
///
/// With velocity basis functions `u_a` and pressure basis functions `q_k`, the
/// blocks are `convection(a,b) = ∫_Z (w·∇u_b)·u_a dx`,
/// `pressure_gradient(a,k) = ∫_Z ∇q_k·u_a dx`, and
/// `continuity(k,a) = ∫_Z q_k ∇·u_a dx`. The weak pressure coupling of the
/// momentum equation is `-continuity^T`; `pressure_gradient` is its strong
/// form and differs from `-continuity^T` by face terms that cancel globally
/// for continuous elements.
#[derive(Debug, Clone, PartialEq)]
pub struct OseenBlocks<T = f64> {
    /// Convection block `A(w)` (`n_velocity x n_velocity`).
    pub convection: LocalMatrix<T>,
    /// Pressure gradient block `G` (`n_velocity x n_pressure`).
    pub pressure_gradient: LocalMatrix<T>,
    /// Continuity block `B` (`n_pressure x n_velocity`).
    pub continuity: LocalMatrix<T>,
}

impl<T: Scalar> OseenBlocks<T> {
    /// Number of velocity DoFs in the blocks.
    pub fn n_velocity_dofs(&self) -> usize {
        self.convection.rows()
    }

    /// Number of pressure DoFs in the blocks.
    pub fn n_pressure_dofs(&self) -> usize {
        self.continuity.rows()
    }
}

/// Oseen kernels: convection, pressure gradient, and continuity.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct OseenIntegrator;

impl OseenIntegrator {
    /// Validate a `(vector_comp..vector_comp + DIM, scalar_comp)` component pair.
    fn validate_components<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        vector_comp: usize,
        scalar_comp: usize,
    ) -> Result<()> {
        if SPACEDIM != DIM {
            return Err(error(
                "OseenIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        let n_components = fe_values.n_components();
        let vector_end = vector_comp
            .checked_add(DIM)
            .ok_or_else(|| error("OseenIntegrator vector component range overflow"))?;
        if vector_end > n_components {
            return Err(error(
                "OseenIntegrator vector component range out of bounds",
            ));
        }
        if scalar_comp >= n_components {
            return Err(error("OseenIntegrator scalar component out of bounds"));
        }
        Ok(())
    }

    /// Pressure gradient block `G(i,k) = ∫_Z ∇q_k·φ_i dx`.
    ///
    /// The test functions come from components
    /// `vector_comp..vector_comp + DIM` and the trial functions from
    /// `scalar_comp`. Requires `SPACEDIM == DIM`, `VALUES`, `GRADIENTS`, and
    /// `JXW`.
    pub fn pressure_gradient<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        vector_comp: usize,
        scalar_comp: usize,
    ) -> Result<LocalMatrix<T>> {
        Self::validate_components(fe_values, vector_comp, scalar_comp)?;
        let vector = fe_values.vector(vector_comp);
        let scalar = fe_values.scalar(scalar_comp);
        let n_dofs = fe_values.dofs_per_cell();
        let mut matrix = LocalMatrix::zero(n_dofs, n_dofs);
        for q in 0..fe_values.n_quadrature_points() {
            let weight = fe_values.jxw(q);
            for i in 0..n_dofs {
                let test = vector.value(i, q);
                for k in 0..n_dofs {
                    matrix[(i, k)] += weight * scalar.gradient(k, q).dot(test);
                }
            }
        }
        Ok(matrix)
    }

    /// Continuity block `B(k,i) = ∫_Z q_k ∇·φ_i dx`.
    ///
    /// The trial functions come from components
    /// `vector_comp..vector_comp + DIM` and the test functions from
    /// `scalar_comp`. Requires `SPACEDIM == DIM`, `VALUES`, `GRADIENTS`, and
    /// `JXW`.
    pub fn continuity<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        vector_comp: usize,
        scalar_comp: usize,
    ) -> Result<LocalMatrix<T>> {
        Self::validate_components(fe_values, vector_comp, scalar_comp)?;
        let vector = fe_values.vector(vector_comp);
        let scalar = fe_values.scalar(scalar_comp);
        let n_dofs = fe_values.dofs_per_cell();
        let mut matrix = LocalMatrix::zero(n_dofs, n_dofs);
        for q in 0..fe_values.n_quadrature_points() {
            let weight = fe_values.jxw(q);
            for k in 0..n_dofs {
                let test = scalar.value(k, q);
                for i in 0..n_dofs {
                    matrix[(k, i)] += weight * test * vector.divergence(i, q);
                }
            }
        }
        Ok(matrix)
    }

    /// Assemble the Oseen blocks of the Taylor-Hood system `fe` on `cell`.
    ///
    /// `fe` must be a two-block system `(velocity^DIM, pressure)` of scalar
    /// base elements, like [`FESystem::taylor_hood`]. `velocity` holds either
    /// one vector (constant advecting field) or one vector per quadrature
    /// point. Returns an error for embedded mappings, a different block
    /// structure, or an invalid velocity array.
    pub fn cell_blocks<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        mapping: &dyn Mapping<DIM, SPACEDIM, T>,
        fe: &FESystem<DIM, T>,
        quadrature: &Quadrature<DIM, T>,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        velocity: &[Tensor1<DIM, T>],
    ) -> Result<OseenBlocks<T>> {
        if SPACEDIM != DIM {
            return Err(error(
                "OseenIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        if fe.n_blocks() != 2 {
            return Err(error(
                "OseenIntegrator requires a two-block FESystem (velocity, pressure)",
            ));
        }
        if fe.block_multiplicity(0) != DIM {
            return Err(error("OseenIntegrator velocity block must have DIM copies"));
        }
        if fe.block_multiplicity(1) != 1 {
            return Err(error("OseenIntegrator pressure block must have one copy"));
        }
        if fe.block_element(0).n_components() != 1 || fe.block_element(1).n_components() != 1 {
            return Err(error(
                "OseenIntegrator requires scalar base elements for both blocks",
            ));
        }

        let mut fe_values = FEValues::new(mapping, fe, quadrature, UpdateFlags::ALL)?;
        fe_values.reinit(cell)?;

        let mut velocity_dofs = Vec::new();
        let mut pressure_dofs = Vec::new();
        for i in 0..fe_values.dofs_per_cell() {
            match fe.dof_block(i) {
                0 => velocity_dofs.push(i),
                1 => pressure_dofs.push(i),
                _ => return Err(error("OseenIntegrator FESystem block index out of range")),
            }
        }
        if velocity_dofs.is_empty() || pressure_dofs.is_empty() {
            return Err(error(
                "OseenIntegrator requires non-empty velocity and pressure spaces",
            ));
        }

        let full_convection = AdvectionIntegrator::cell_matrix(&fe_values, velocity)?;
        let full_gradient = Self::pressure_gradient(&fe_values, 0, DIM)?;
        let full_continuity = Self::continuity(&fe_values, 0, DIM)?;

        let n_velocity = velocity_dofs.len();
        let n_pressure = pressure_dofs.len();
        let mut convection = LocalMatrix::zero(n_velocity, n_velocity);
        let mut pressure_gradient = LocalMatrix::zero(n_velocity, n_pressure);
        let mut continuity = LocalMatrix::zero(n_pressure, n_velocity);
        for (a, &i) in velocity_dofs.iter().enumerate() {
            for (b, &j) in velocity_dofs.iter().enumerate() {
                convection[(a, b)] = full_convection[(i, j)];
            }
            for (k, &l) in pressure_dofs.iter().enumerate() {
                pressure_gradient[(a, k)] = full_gradient[(i, l)];
            }
        }
        for (k, &l) in pressure_dofs.iter().enumerate() {
            for (a, &i) in velocity_dofs.iter().enumerate() {
                continuity[(k, a)] = full_continuity[(l, i)];
            }
        }

        Ok(OseenBlocks {
            convection,
            pressure_gradient,
            continuity,
        })
    }
}
