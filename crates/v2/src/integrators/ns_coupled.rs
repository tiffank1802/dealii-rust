#![forbid(unsafe_code)]

//! Coupled unsteady Navier-Stokes kernels on Taylor-Hood elements.
//!
//! [`NavierStokesCoupledIntegrator`] assembles the local saddle-point blocks of
//! the incompressible Navier-Stokes operator and evaluates its element-level
//! Newton residual and tangent. [`TimeScheme`] carries the theta and BDF2
//! weights that [`NavierStokesBlocks::time_step_matrix`] applies to those
//! blocks.
//!
//! # Block layout
//!
//! Every matrix is ordered with the velocity DoFs first and the pressure DoFs
//! second, matching [`FESystem::taylor_hood`] (block 0 is the `DIM`-component
//! velocity, block 1 the scalar pressure):
//!
//! ```text
//! [ J_uu  J_up ]   J_uu : n_velocity x n_velocity
//! [ J_pu  J_pp ]   J_up : n_velocity x n_pressure
//!                  J_pu : n_pressure x n_velocity
//!                  J_pp : n_pressure x n_pressure (zero for Stokes/Newton)
//! ```
//!
//! The primitive blocks are `M_u(i,j) = ∫ φ_i·φ_j`,
//! `M_p(k,l) = ∫ q_k q_l`, `A(i,j) = ∫ ∇φ_i:∇φ_j`,
//! `C(i,j) = ∫ (u·∇φ_j)·φ_i`, `C'(i,j) = ∫ (φ_j·∇u)·φ_i`,
//! `G(i,k) = ∫ ∇q_k·φ_i`, `B(k,j) = ∫ q_k div φ_j`, and `B^T = B^T`.
//!
//! # Sign conventions
//!
//! [`NavierStokesBlocks::saddle_point_matrix`] follows
//! [`StokesBlocks::saddle_point_matrix`](crate::integrators::StokesBlocks) and
//! returns `[A + C, -B^T; B, 0]`. The Newton residual of the continuity
//! equation is `-B u`, so its tangent `[νA + C + C', -B^T; -B, 0]` is symmetric
//! in the Stokes limit; [`NavierStokesBlocks::newton_tangent_matrix`] and
//! [`NavierStokesBlocks::time_step_matrix`] use that same symmetric
//! convention. The sign of the pressure test function is therefore the only
//! difference between the two conventions.
//!
//! # Time stepping
//!
//! With the semi-discrete system `M u' + L u = f`, the theta scheme is
//! `(M + θΔtL) u^{n+1} = (M - (1-θ)ΔtL) u^n + Δt(θ f^{n+1} + (1-θ) f^n)` and
//! BDF2 is `(3/2 M + ΔtL) u^{n+1} = 2 M u^n - 1/2 M u^{n-1} + Δt f^{n+1}`.
//! [`TimeScheme::mass_coefficients`] returns the three mass weights and
//! [`TimeScheme::operator_weights`] the three operator weights for the levels
//! `(n+1, n, n-1)`.

use crate::base::{Quadrature, Scalar, Tensor1};
use crate::fe::{FESystem, FiniteElement};
use crate::fe_values::{FEValues, UpdateFlags};
use crate::grid::CellGeometry;
use crate::integrators::{
    AdvectionIntegrator, DiffusionIntegrator, LocalMatrix, MassIntegrator, NavierStokesIntegrator,
    OseenIntegrator,
};
use crate::mapping::Mapping;
use crate::{Result, error};

/// Time discretization of the semi-discrete system `M u' + L u = f`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimeScheme<T = f64> {
    /// One-step theta scheme with `theta` in `[0, 1]`.
    Theta {
        /// Implicit weight: `θ = 0` is explicit Euler, `θ = 1/2`
        /// Crank-Nicolson, and `θ = 1` implicit Euler.
        theta: T,
        /// Time step size.
        dt: T,
    },
    /// Constant-step BDF2.
    Bdf2 {
        /// Time step size.
        dt: T,
    },
}

impl<T: Scalar> TimeScheme<T> {
    /// Construct a theta scheme, requiring `theta` in `[0, 1]` and a finite
    /// positive time step.
    pub fn theta(theta: T, dt: T) -> Result<Self> {
        if !theta.is_finite() || theta < T::zero() || theta > T::one() {
            return Err(error("TimeScheme::theta requires theta in [0, 1]"));
        }
        Self::validate_dt(dt)?;
        Ok(Self::Theta { theta, dt })
    }

    /// Construct a constant-step BDF2 scheme, requiring a finite positive
    /// time step.
    pub fn bdf2(dt: T) -> Result<Self> {
        Self::validate_dt(dt)?;
        Ok(Self::Bdf2 { dt })
    }

    fn validate_dt(dt: T) -> Result<()> {
        if !dt.is_finite() || dt <= T::zero() {
            return Err(error("TimeScheme requires a finite positive time step"));
        }
        Ok(())
    }

    /// Time step size.
    pub fn dt(&self) -> T {
        match *self {
            Self::Theta { dt, .. } | Self::Bdf2 { dt } => dt,
        }
    }

    /// Theta weight, or `None` for BDF2.
    pub fn theta_weight(&self) -> Option<T> {
        match *self {
            Self::Theta { theta, .. } => Some(theta),
            Self::Bdf2 { .. } => None,
        }
    }

    /// Mass weights `(a_new, a_old, a_older)` multiplying
    /// `(u^{n+1}, u^n, u^{n-1})` so that the combination approximates `u'`.
    ///
    /// Theta returns `(1, -1, 0)/Δt`; BDF2 returns `(3/2, -2, 1/2)/Δt`. The
    /// weights sum to zero, so a constant state has zero discrete derivative.
    pub fn mass_coefficients(&self) -> [T; 3] {
        let dt = self.dt();
        let one = T::one();
        match *self {
            Self::Theta { .. } => [one / dt, -one / dt, T::zero()],
            Self::Bdf2 { .. } => {
                let half = T::from_f64(0.5);
                let two = T::from_f64(2.0);
                [T::from_f64(1.5) / dt, -two / dt, half / dt]
            }
        }
    }

    /// Operator weights `(b_new, b_old, b_older)` multiplying the spatial
    /// operator at `(u^{n+1}, u^n, u^{n-1})`.
    ///
    /// Theta returns `(θ, 1 - θ, 0)`; BDF2 returns `(1, 0, 0)`.
    pub fn operator_weights(&self) -> [T; 3] {
        match *self {
            Self::Theta { theta, .. } => [theta, T::one() - theta, T::zero()],
            Self::Bdf2 { .. } => [T::one(), T::zero(), T::zero()],
        }
    }

    /// Whether the scheme is second order (`θ = 1/2` or BDF2).
    pub fn is_second_order(&self) -> bool {
        match *self {
            Self::Theta { theta, .. } => theta == T::from_f64(0.5),
            Self::Bdf2 { .. } => true,
        }
    }

    /// Amplification factor `g(z)` of the scalar model problem `y' = λ y`
    /// with `z = λ Δt`, i.e. `y^{n+1} = g(z) y^n`.
    ///
    /// Theta gives `g = (1 + (1 - θ) z) / (1 - θ z)`; BDF2 gives
    /// `g = (2 + sqrt(1 + 2 z)) / (3 - 2 z)`, the root that satisfies
    /// `g(0) = 1`.
    ///
    /// Returns an error for a non-finite `z`, a vanishing denominator, or a
    /// negative BDF2 discriminant (complex amplification).
    pub fn amplification_factor(&self, z: T) -> Result<T> {
        if !z.is_finite() {
            return Err(error("TimeScheme::amplification_factor requires finite z"));
        }
        match *self {
            Self::Theta { theta, .. } => {
                let denominator = T::one() - theta * z;
                if denominator == T::zero() {
                    return Err(error("theta scheme amplification factor is singular"));
                }
                Ok((T::one() + (T::one() - theta) * z) / denominator)
            }
            Self::Bdf2 { .. } => {
                let denominator = T::from_f64(3.0) - T::from_f64(2.0) * z;
                if denominator == T::zero() {
                    return Err(error("BDF2 amplification factor is singular"));
                }
                let discriminant = T::one() + T::from_f64(2.0) * z;
                if discriminant < T::zero() {
                    return Err(error("BDF2 amplification factor is not real for this z"));
                }
                Ok((T::from_f64(2.0) + discriminant.sqrt()) / denominator)
            }
        }
    }
}

/// Local saddle-point blocks of the unsteady incompressible Navier-Stokes
/// operator on one Taylor-Hood cell.
///
/// The block layout and the sign conventions are documented at the module
/// level. All matrices are ordered with the velocity DoFs first.
#[derive(Debug, Clone, PartialEq)]
pub struct NavierStokesBlocks<T = f64> {
    /// Velocity mass matrix `M_u` (`n_velocity x n_velocity`).
    pub velocity_mass: LocalMatrix<T>,
    /// Pressure mass matrix `M_p` (`n_pressure x n_pressure`), used by block
    /// preconditioners; the incompressible pressure has no time derivative.
    pub pressure_mass: LocalMatrix<T>,
    /// Viscous diffusion `A` (`n_velocity x n_velocity`).
    pub velocity_laplacian: LocalMatrix<T>,
    /// Linearized convection `C(u)` (`n_velocity x n_velocity`) for the
    /// advecting field interpolated from the local DoF vector.
    pub convection: LocalMatrix<T>,
    /// Full Newton tangent of the convection `C(u) + C'(u)`
    /// (`n_velocity x n_velocity`).
    pub convection_tangent: LocalMatrix<T>,
    /// Convective residual `C(u) u` (`n_velocity`).
    pub convection_residual: Vec<T>,
    /// Strong-form pressure gradient `G(i,k) = ∫ ∇q_k·φ_i`
    /// (`n_velocity x n_pressure`).
    pub pressure_gradient: LocalMatrix<T>,
    /// Continuity `B(k,i) = ∫ q_k div φ_i` (`n_pressure x n_velocity`).
    pub continuity: LocalMatrix<T>,
    /// Transposed continuity `B^T` (`n_velocity x n_pressure`).
    pub continuity_transpose: LocalMatrix<T>,
}

impl<T: Scalar> NavierStokesBlocks<T> {
    /// Number of velocity DoFs in the blocks.
    pub fn n_velocity_dofs(&self) -> usize {
        self.velocity_mass.rows()
    }

    /// Number of pressure DoFs in the blocks.
    pub fn n_pressure_dofs(&self) -> usize {
        self.pressure_mass.rows()
    }

    /// Saddle-point operator `[A + C, -B^T; B, 0]`.
    ///
    /// The sign convention matches
    /// [`StokesBlocks::saddle_point_matrix`](crate::integrators::StokesBlocks):
    /// the pressure test function enters the continuity row with a plus sign
    /// and the momentum pressure term is `-B^T`. In the Stokes limit
    /// (`C = 0`) the result is exactly the Stokes saddle operator.
    pub fn saddle_point_matrix(&self) -> LocalMatrix<T> {
        let n_velocity = self.n_velocity_dofs();
        let n_pressure = self.n_pressure_dofs();
        let mut matrix = LocalMatrix::zero(n_velocity + n_pressure, n_velocity + n_pressure);
        for i in 0..n_velocity {
            for j in 0..n_velocity {
                matrix[(i, j)] = self.velocity_laplacian[(i, j)] + self.convection[(i, j)];
            }
            for k in 0..n_pressure {
                matrix[(i, n_velocity + k)] = -self.continuity_transpose[(i, k)];
            }
        }
        for k in 0..n_pressure {
            for j in 0..n_velocity {
                matrix[(n_velocity + k, j)] = self.continuity[(k, j)];
            }
        }
        matrix
    }

    /// Newton tangent `[νA + C + C', -B^T; -B, 0]` of the residual with
    /// `r_u = νA u + C(u)u - B^T p` and `r_p = -B u`.
    ///
    /// In the Stokes limit (`C = C' = 0`) the matrix is symmetric with a zero
    /// pressure-pressure block. `viscosity` must be finite and non-negative.
    pub fn newton_tangent_matrix(&self, viscosity: T) -> Result<LocalMatrix<T>> {
        if !viscosity.is_finite() || viscosity < T::zero() {
            return Err(error(
                "NavierStokesBlocks requires a finite non-negative viscosity",
            ));
        }
        let n_velocity = self.n_velocity_dofs();
        let n_pressure = self.n_pressure_dofs();
        let mut matrix = LocalMatrix::zero(n_velocity + n_pressure, n_velocity + n_pressure);
        for i in 0..n_velocity {
            for j in 0..n_velocity {
                matrix[(i, j)] =
                    viscosity * self.velocity_laplacian[(i, j)] + self.convection_tangent[(i, j)];
            }
            for k in 0..n_pressure {
                matrix[(i, n_velocity + k)] = -self.continuity_transpose[(i, k)];
            }
        }
        for k in 0..n_pressure {
            for j in 0..n_velocity {
                matrix[(n_velocity + k, j)] = -self.continuity[(k, j)];
            }
        }
        Ok(matrix)
    }

    /// Effective Newton matrix of one implicit time step,
    /// `[a0 M_u + b0 (νA + C'), -b0 B^T; -b0 B, 0]`, with
    /// `a0 = scheme.mass_coefficients()[0]` and
    /// `b0 = scheme.operator_weights()[0]`.
    ///
    /// The old-level contributions to the right-hand side are obtained from
    /// the remaining mass and operator weights, applied by the caller to the
    /// blocks of the previous levels.
    pub fn time_step_matrix(&self, scheme: &TimeScheme<T>, viscosity: T) -> Result<LocalMatrix<T>> {
        let mass = scheme.mass_coefficients();
        let operator = scheme.operator_weights();
        let mut matrix = self.newton_tangent_matrix(viscosity)?;
        matrix.scale(operator[0]);
        let n_velocity = self.n_velocity_dofs();
        for i in 0..n_velocity {
            for j in 0..n_velocity {
                matrix[(i, j)] += mass[0] * self.velocity_mass[(i, j)];
            }
        }
        Ok(matrix)
    }
}

/// Element-level Newton system of the coupled Navier-Stokes residual.
///
/// `residual` and `tangent` use the local DoF ordering of the element; for an
/// [`FESystem`] the velocity block precedes the pressure block.
#[derive(Debug, Clone, PartialEq)]
pub struct NewtonSystem<T = f64> {
    n_velocity: usize,
    n_pressure: usize,
    residual: Vec<T>,
    tangent: LocalMatrix<T>,
}

impl<T: Scalar> NewtonSystem<T> {
    /// Number of velocity DoFs.
    pub fn n_velocity_dofs(&self) -> usize {
        self.n_velocity
    }

    /// Number of pressure DoFs.
    pub fn n_pressure_dofs(&self) -> usize {
        self.n_pressure
    }

    /// Full residual in local DoF order.
    pub fn residual(&self) -> &[T] {
        &self.residual
    }

    /// Full tangent in local DoF order.
    pub fn tangent(&self) -> &LocalMatrix<T> {
        &self.tangent
    }

    /// Velocity part of the residual.
    pub fn residual_velocity(&self) -> &[T] {
        &self.residual[..self.n_velocity]
    }

    /// Pressure part of the residual.
    pub fn residual_pressure(&self) -> &[T] {
        &self.residual[self.n_velocity..]
    }
}

/// Local velocity and pressure DoF indices of a Taylor-Hood system.
struct BlockDofs {
    velocity: Vec<usize>,
    pressure: Vec<usize>,
}

/// Collect the block DoF indices, requiring `(velocity^DIM, pressure)`.
fn block_dofs<const DIM: usize, T: Scalar>(fe: &FESystem<DIM, T>) -> Result<BlockDofs> {
    if fe.n_blocks() != 2 {
        return Err(error(
            "NavierStokesCoupledIntegrator requires a two-block FESystem (velocity, pressure)",
        ));
    }
    if fe.block_multiplicity(0) != DIM {
        return Err(error(
            "NavierStokesCoupledIntegrator velocity block must have DIM copies",
        ));
    }
    if fe.block_multiplicity(1) != 1 {
        return Err(error(
            "NavierStokesCoupledIntegrator pressure block must have one copy",
        ));
    }
    if fe.block_element(0).n_components() != 1 || fe.block_element(1).n_components() != 1 {
        return Err(error(
            "NavierStokesCoupledIntegrator requires scalar base elements for both blocks",
        ));
    }

    let mut velocity = Vec::new();
    let mut pressure = Vec::new();
    for i in 0..fe.n_dofs_per_cell() {
        match fe.dof_block(i) {
            0 => velocity.push(i),
            1 => pressure.push(i),
            _ => {
                return Err(error(
                    "NavierStokesCoupledIntegrator FESystem block index out of range",
                ));
            }
        }
    }
    if velocity.is_empty() || pressure.is_empty() {
        return Err(error(
            "NavierStokesCoupledIntegrator requires non-empty velocity and pressure spaces",
        ));
    }
    Ok(BlockDofs { velocity, pressure })
}

/// Restrict `full` to the given row and column indices.
fn restrict<T: Scalar>(full: &LocalMatrix<T>, rows: &[usize], cols: &[usize]) -> LocalMatrix<T> {
    let mut out = LocalMatrix::zero(rows.len(), cols.len());
    for (a, &i) in rows.iter().enumerate() {
        for (b, &j) in cols.iter().enumerate() {
            out[(a, b)] = full[(i, j)];
        }
    }
    out
}

/// Velocity field `u_h(x_q) = Σ_k values[k] φ_k(x_q)` at every quadrature
/// point.
///
/// Uses the fallible [`FEValues`] accessors so a missing `VALUES` flag or an
/// out-of-range component is reported as an error instead of a panic.
fn velocity_at<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
    values: &[T],
) -> Result<Vec<Tensor1<DIM, T>>> {
    let view = fe_values.try_vector(0)?;
    let mut velocity_at_q = Vec::with_capacity(fe_values.n_quadrature_points());
    for q in 0..fe_values.n_quadrature_points() {
        let mut velocity = Tensor1::zero();
        for (k, &value) in values.iter().enumerate() {
            velocity = velocity + view.try_value(k, q)? * value;
        }
        velocity_at_q.push(velocity);
    }
    Ok(velocity_at_q)
}

/// Local integrator for the coupled unsteady incompressible Navier-Stokes
/// operator on Taylor-Hood elements.
///
/// The expected element is [`FESystem::taylor_hood`]: a two-block system
/// `[(FeQ<DIM>(p), DIM), (FeQ<DIM>(p - 1), 1)]`. Inf-sup stability of the
/// degree pair remains the caller's responsibility.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct NavierStokesCoupledIntegrator;

impl NavierStokesCoupledIntegrator {
    /// Update flags required by the coupled cell kernels: `VALUES`,
    /// `GRADIENTS`, and `JXW`.
    pub const REQUIRED_FLAGS: UpdateFlags = UpdateFlags::VALUES
        .union(UpdateFlags::GRADIENTS)
        .union(UpdateFlags::JXW);

    fn validate_flags(flags: UpdateFlags) -> Result<()> {
        if !flags.contains(Self::REQUIRED_FLAGS) {
            return Err(error(
                "NavierStokesCoupledIntegrator requires UpdateFlags::VALUES | GRADIENTS | JXW",
            ));
        }
        Ok(())
    }

    /// Assemble the coupled blocks on `cell` for the local velocity-pressure
    /// DoF vector `values`.
    ///
    /// The advecting field is the velocity interpolated from `values`, so
    /// [`NavierStokesBlocks::convection_tangent`] is the full Newton tangent.
    /// `flags` must contain [`Self::REQUIRED_FLAGS`]. Returns an error for
    /// embedded cells (`SPACEDIM != DIM`), a non-Taylor-Hood element, missing
    /// flags, or a `values` vector that does not have one entry per local DoF.
    pub fn cell_blocks<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        mapping: &dyn Mapping<DIM, SPACEDIM, T>,
        fe: &FESystem<DIM, T>,
        quadrature: &Quadrature<DIM, T>,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        values: &[T],
        flags: UpdateFlags,
    ) -> Result<NavierStokesBlocks<T>> {
        if SPACEDIM != DIM {
            return Err(error(
                "NavierStokesCoupledIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        Self::validate_flags(flags)?;
        let dofs = block_dofs(fe)?;
        if values.len() != fe.n_dofs_per_cell() {
            return Err(error(
                "NavierStokesCoupledIntegrator values length must equal the number of local DoFs",
            ));
        }

        let mut fe_values = FEValues::new(mapping, fe, quadrature, flags)?;
        fe_values.reinit(cell)?;
        Self::collect_blocks(&fe_values, &dofs, values)
    }

    /// Assemble the primitive blocks from an already reinitialized
    /// [`FEValues`].
    ///
    /// `fe_values` must have been constructed with
    /// [`Self::REQUIRED_FLAGS`]; `dofs` must describe its Taylor-Hood block
    /// structure and `values` must have one entry per local DoF.
    fn collect_blocks<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        dofs: &BlockDofs,
        values: &[T],
    ) -> Result<NavierStokesBlocks<T>> {
        let mass = MassIntegrator::cell_matrix(fe_values)?;
        let diffusion = DiffusionIntegrator::cell_matrix(fe_values)?;
        let velocity = velocity_at(fe_values, values)?;
        let convection = AdvectionIntegrator::cell_matrix(fe_values, &velocity)?;
        let tangent = NavierStokesIntegrator::convection_tangent(fe_values, values)?;
        let residual = NavierStokesIntegrator::convection_residual(fe_values, values)?;
        let gradient = OseenIntegrator::pressure_gradient(fe_values, 0, DIM)?;
        let continuity_full = OseenIntegrator::continuity(fe_values, 0, DIM)?;

        let continuity = restrict(&continuity_full, &dofs.pressure, &dofs.velocity);
        Ok(NavierStokesBlocks {
            velocity_mass: restrict(&mass, &dofs.velocity, &dofs.velocity),
            pressure_mass: restrict(&mass, &dofs.pressure, &dofs.pressure),
            velocity_laplacian: restrict(&diffusion, &dofs.velocity, &dofs.velocity),
            convection: restrict(&convection, &dofs.velocity, &dofs.velocity),
            convection_tangent: restrict(&tangent, &dofs.velocity, &dofs.velocity),
            convection_residual: dofs.velocity.iter().map(|&i| residual[i]).collect(),
            pressure_gradient: restrict(&gradient, &dofs.velocity, &dofs.pressure),
            continuity_transpose: continuity.transpose(),
            continuity,
        })
    }

    /// Element-level Newton residual and tangent for the local
    /// velocity-pressure DoF vector `values`.
    ///
    /// With `u` and `p` the velocity and pressure interpolated from `values`,
    /// `w = u`, and `φ_i`/`q_k` the velocity/pressure test functions, the
    /// residual is
    ///
    /// ```text
    /// r_u,i = ∫ ν ∇u:∇φ_i + (w·∇u)·φ_i - p div φ_i
    /// r_p,k = -∫ q_k div u
    /// ```
    ///
    /// and the tangent is the Fréchet derivative at `values`:
    /// `[νA + C(w) + C'(u), -B^T; -B, 0]`. In the Stokes limit (`u = 0`) the
    /// tangent is symmetric with a zero pressure-pressure block.
    ///
    /// `fe_values` must have been constructed with
    /// [`Self::REQUIRED_FLAGS`] and belong to `fe`. `viscosity` must be finite
    /// and non-negative. Returns an error for embedded cells, missing update
    /// flags, a non-Taylor-Hood element, a mismatched `FEValues`, or a `values`
    /// vector of the wrong length.
    pub fn newton_system<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        fe_values: &FEValues<'_, DIM, SPACEDIM, T>,
        fe: &FESystem<DIM, T>,
        values: &[T],
        viscosity: T,
    ) -> Result<NewtonSystem<T>> {
        if SPACEDIM != DIM {
            return Err(error(
                "NavierStokesCoupledIntegrator requires SPACEDIM == DIM for physical gradients",
            ));
        }
        Self::validate_flags(fe_values.flags())?;
        if !viscosity.is_finite() || viscosity < T::zero() {
            return Err(error(
                "NavierStokesCoupledIntegrator requires a finite non-negative viscosity",
            ));
        }
        let dofs = block_dofs(fe)?;
        if fe_values.dofs_per_cell() != fe.n_dofs_per_cell()
            || fe_values.n_components() != fe.n_components()
        {
            return Err(error(
                "NavierStokesCoupledIntegrator FEValues does not match the given FESystem",
            ));
        }
        if values.len() != fe_values.dofs_per_cell() {
            return Err(error(
                "NavierStokesCoupledIntegrator values length must equal the number of local DoFs",
            ));
        }

        let blocks = Self::collect_blocks(fe_values, &dofs, values)?;
        let n_dofs = fe_values.dofs_per_cell();
        let n_velocity = dofs.velocity.len();
        let n_pressure = dofs.pressure.len();
        let velocity_values: Vec<T> = dofs.velocity.iter().map(|&i| values[i]).collect();
        let pressure_values: Vec<T> = dofs.pressure.iter().map(|&i| values[i]).collect();

        let laplacian_velocity = blocks.velocity_laplacian.matvec(&velocity_values)?;
        let convection_velocity = blocks.convection.matvec(&velocity_values)?;
        let pressure_gradient = blocks.continuity_transpose.matvec(&pressure_values)?;
        let continuity_velocity = blocks.continuity.matvec(&velocity_values)?;

        let mut residual = vec![T::zero(); n_dofs];
        for (a, &i) in dofs.velocity.iter().enumerate() {
            residual[i] =
                viscosity * laplacian_velocity[a] + convection_velocity[a] - pressure_gradient[a];
        }
        for (k, &i) in dofs.pressure.iter().enumerate() {
            residual[i] = -continuity_velocity[k];
        }

        let mut tangent = LocalMatrix::zero(n_dofs, n_dofs);
        for a in 0..n_velocity {
            for b in 0..n_velocity {
                tangent[(dofs.velocity[a], dofs.velocity[b])] = viscosity
                    * blocks.velocity_laplacian[(a, b)]
                    + blocks.convection_tangent[(a, b)];
            }
            for k in 0..n_pressure {
                tangent[(dofs.velocity[a], dofs.pressure[k])] =
                    -blocks.continuity_transpose[(a, k)];
                tangent[(dofs.pressure[k], dofs.velocity[a])] = -blocks.continuity[(k, a)];
            }
        }

        Ok(NewtonSystem {
            n_velocity,
            n_pressure,
            residual,
            tangent,
        })
    }
}
