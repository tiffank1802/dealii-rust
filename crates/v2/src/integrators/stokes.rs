#![forbid(unsafe_code)]

//! Taylor-Hood Stokes block integrator.
//!
//! [`StokesIntegrator`] evaluates the local saddle-point blocks of the
//! incompressible Stokes operator on a `FESystem` made of a `DIM`-component
//! velocity space and a scalar pressure space. The blocks are the velocity
//! Laplacian `A`, the divergence coupling `B`, its transpose `B^T`, and the
//! pressure mass matrix `M_p` used by block preconditioners.

use crate::base::{Quadrature, Scalar};
use crate::fe::{FESystem, FiniteElement};
use crate::fe_values::{FEValues, UpdateFlags};
use crate::grid::CellGeometry;
use crate::integrators::LocalMatrix;
use crate::mapping::Mapping;
use crate::{Result, error};

/// Local saddle-point blocks of the Stokes operator on one cell.
///
/// With velocity basis functions `u_j` and pressure basis functions `q_k`, the
/// blocks are `velocity_laplacian(a,b) = ∫_Z ∇u_a : ∇u_b dx`,
/// `divergence(k,a) = ∫_Z q_k div(u_a) dx`, `divergence_transpose = B^T`, and
/// `pressure_mass(k,l) = ∫_Z q_k q_l dx`.
#[derive(Debug, Clone, PartialEq)]
pub struct StokesBlocks<T = f64> {
    /// Velocity Laplacian block `A` (`n_velocity x n_velocity`).
    pub velocity_laplacian: LocalMatrix<T>,
    /// Divergence coupling `B` (`n_pressure x n_velocity`).
    pub divergence: LocalMatrix<T>,
    /// Transposed divergence coupling `B^T` (`n_velocity x n_pressure`).
    pub divergence_transpose: LocalMatrix<T>,
    /// Pressure mass matrix `M_p` (`n_pressure x n_pressure`).
    pub pressure_mass: LocalMatrix<T>,
}

impl<T: Scalar> StokesBlocks<T> {
    /// Number of velocity DoFs in the blocks.
    pub fn n_velocity_dofs(&self) -> usize {
        self.velocity_laplacian.rows()
    }

    /// Number of pressure DoFs in the blocks.
    pub fn n_pressure_dofs(&self) -> usize {
        self.pressure_mass.rows()
    }

    /// Assemble the indefinite saddle-point operator `[A, -B^T; B, 0]`.
    ///
    /// The sign convention matches the weak Stokes form
    /// `∫ ∇u:∇v - ∫ p div v + ∫ q div u` for `-Δu + ∇p = f`, `div u = 0`.
    /// The pressure mass matrix is deliberately excluded: it is a
    /// preconditioner block, not part of the operator.
    pub fn saddle_point_matrix(&self) -> LocalMatrix<T> {
        let n_velocity = self.n_velocity_dofs();
        let n_pressure = self.n_pressure_dofs();
        let mut matrix = LocalMatrix::zero(n_velocity + n_pressure, n_velocity + n_pressure);
        for i in 0..n_velocity {
            for j in 0..n_velocity {
                matrix[(i, j)] = self.velocity_laplacian[(i, j)];
            }
            for k in 0..n_pressure {
                matrix[(i, n_velocity + k)] = -self.divergence_transpose[(i, k)];
            }
        }
        for k in 0..n_pressure {
            for j in 0..n_velocity {
                matrix[(n_velocity + k, j)] = self.divergence[(k, j)];
            }
        }
        matrix
    }
}

/// Local integrator for the Taylor-Hood Stokes saddle-point blocks.
///
/// The expected system is `FESystem::taylor_hood(degree)`:
/// `[(FeQ<DIM>(p), DIM), (FeQ<DIM>(p - 1), 1)]`, i.e. two blocks whose
/// scalar base elements have multiplicities `DIM` and `1`. Inf-sup stability of
/// the chosen degree pair remains the caller's responsibility.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct StokesIntegrator;

impl StokesIntegrator {
    /// Compute the local Stokes blocks on `cell`.
    ///
    /// Returns an error when the mapping is embedded (`SPACEDIM != DIM`),
    /// when `fe` is not a two-block `(velocity^DIM, pressure)` system of scalar
    /// base elements, or when [`FEValues`] rejects the element/quadrature pair.
    pub fn cell_blocks<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        mapping: &dyn Mapping<DIM, SPACEDIM, T>,
        fe: &FESystem<DIM, T>,
        quadrature: &Quadrature<DIM, T>,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
    ) -> Result<StokesBlocks<T>> {
        if SPACEDIM != DIM {
            return Err(error(
                "StokesIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        if fe.n_blocks() != 2 {
            return Err(error(
                "StokesIntegrator requires a two-block FESystem (velocity, pressure)",
            ));
        }
        if fe.block_multiplicity(0) != DIM {
            return Err(error(
                "StokesIntegrator velocity block must have DIM copies",
            ));
        }
        if fe.block_multiplicity(1) != 1 {
            return Err(error("StokesIntegrator pressure block must have one copy"));
        }
        if fe.block_element(0).n_components() != 1 || fe.block_element(1).n_components() != 1 {
            return Err(error(
                "StokesIntegrator requires scalar base elements for both blocks",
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
                _ => return Err(error("StokesIntegrator FESystem block index out of range")),
            }
        }
        if velocity_dofs.is_empty() || pressure_dofs.is_empty() {
            return Err(error(
                "StokesIntegrator requires non-empty velocity and pressure spaces",
            ));
        }

        let velocity = fe_values.vector(0);
        let pressure = fe_values.scalar(DIM);

        let n_velocity = velocity_dofs.len();
        let n_pressure = pressure_dofs.len();
        let mut velocity_laplacian = LocalMatrix::zero(n_velocity, n_velocity);
        let mut divergence = LocalMatrix::zero(n_pressure, n_velocity);
        let mut pressure_mass = LocalMatrix::zero(n_pressure, n_pressure);

        for q in 0..fe_values.n_quadrature_points() {
            let weight = fe_values.jxw(q);
            for i in 0..n_velocity {
                let gradient_i = velocity.gradient(velocity_dofs[i], q);
                let divergence_i = gradient_i.trace();
                // Symmetric velocity Laplacian: integrate the upper triangle
                // and mirror it.
                for j in 0..=i {
                    let value = weight
                        * gradient_i.double_contract(&velocity.gradient(velocity_dofs[j], q));
                    velocity_laplacian[(i, j)] += value;
                    if i != j {
                        velocity_laplacian[(j, i)] += value;
                    }
                }
                for k in 0..n_pressure {
                    divergence[(k, i)] +=
                        weight * pressure.value(pressure_dofs[k], q) * divergence_i;
                }
            }
            for k in 0..n_pressure {
                for l in 0..=k {
                    let value = weight
                        * pressure.value(pressure_dofs[k], q)
                        * pressure.value(pressure_dofs[l], q);
                    pressure_mass[(k, l)] += value;
                    if k != l {
                        pressure_mass[(l, k)] += value;
                    }
                }
            }
        }

        let divergence_transpose = divergence.transpose();
        Ok(StokesBlocks {
            velocity_laplacian,
            divergence,
            divergence_transpose,
            pressure_mass,
        })
    }
}
