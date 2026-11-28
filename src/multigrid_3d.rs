//! Geometric multigrid hierarchy, smoothers, V-cycle, and MG-PCG solver
//! for 3D Q1 Poisson on nested uniform hexahedral grids (`HexMesh::unit_cube`).
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::direct_solver::SkylineCholesky;
use crate::elliptic_hex::assemble_poisson_homogeneous;
use crate::hex::HexMesh;
use crate::lac::{CgOptions, CgReport, CooBuilder, CsrMatrix};
use crate::{error, Error, Result};

/// Configuration for [`GeometricMultigrid3d`] V-cycle smoothing and coarse solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Multigrid3dConfig {
    /// Number of pre-smoothing sweeps at each fine/intermediate level.
    pub pre_smoothing_steps: usize,
    /// Number of post-smoothing sweeps at each fine/intermediate level.
    pub post_smoothing_steps: usize,
    /// Relaxation parameter `omega` in `(0, 2)` for symmetric Gauss-Seidel (SSOR)
    /// smoothing (`1.0` corresponds to standard symmetric Gauss-Seidel).
    pub damping: f64,
    /// Coarse-grid solver tolerance (validated for finiteness and non-negativity).
    pub coarse_tol: f64,
    /// Coarse-grid maximum iteration budget (validated to be positive).
    pub coarse_max_iters: usize,
}

impl Default for Multigrid3dConfig {
    fn default() -> Self {
        Self {
            pre_smoothing_steps: 2,
            post_smoothing_steps: 2,
            damping: 1.0,
            coarse_tol: 1e-12,
            coarse_max_iters: 1000,
        }
    }
}

#[derive(Debug, Clone)]
struct LevelData3d {
    mesh: HexMesh,
    matrix: CsrMatrix,
    diagonal: Vec<f64>,
}

#[derive(Debug, Clone)]
struct TransferData3d {
    prolongation: CsrMatrix,
    restriction: CsrMatrix,
}

/// 3D geometric multigrid V-cycle hierarchy and MG-PCG preconditioner for
/// homogeneous Dirichlet Q1 Poisson on nested [`HexMesh::unit_cube`] grids.
#[derive(Debug, Clone)]
pub struct GeometricMultigrid3d {
    config: Multigrid3dConfig,
    levels: Vec<LevelData3d>,
    transfers: Vec<TransferData3d>,
    coarse_solver: SkylineCholesky,
}

impl GeometricMultigrid3d {
    /// Build a 3D geometric multigrid hierarchy on `[0, 1]^3` with `levels >= 2`
    /// nested uniform hexahedral grids where level `l` has `n = 2^(l + 1)`
    /// subdivisions per axis (coarsest `n = 2`, finest `n = 2^levels`).
    pub fn new_poisson_unit_cube(levels: usize, config: Multigrid3dConfig) -> Result<Self> {
        Self::from_base_n(2, levels, config)
    }

    /// Build a 3D geometric multigrid hierarchy on `[0, 1]^3` with `levels >= 2`
    /// nested uniform hexahedral grids starting from `n_coarse >= 1`
    /// subdivisions per axis at level `0` and doubling `n` at each finer level.
    pub fn from_base_n(n_coarse: usize, levels: usize, config: Multigrid3dConfig) -> Result<Self> {
        if n_coarse == 0 {
            return Err(error("n_coarse must be at least 1"));
        }
        if levels < 2 {
            return Err(error("levels must be at least 2"));
        }
        validate_config(&config)?;

        let mut sizes = Vec::with_capacity(levels);
        let mut n = n_coarse;
        for level in 0..levels {
            let side = n
                .checked_add(1)
                .ok_or_else(|| error("multigrid 3D mesh size overflow"))?;
            side.checked_mul(side)
                .and_then(|v| v.checked_mul(side))
                .ok_or_else(|| error("multigrid 3D vertex count overflow"))?;
            sizes.push(n);
            if level + 1 < levels {
                n = n
                    .checked_mul(2)
                    .ok_or_else(|| error("multigrid 3D subdivision overflow"))?;
            }
        }

        let mut level_data = Vec::with_capacity(levels);
        for &n_l in &sizes {
            let mesh = HexMesh::unit_cube(n_l)?;
            let (matrix, _) = assemble_poisson_homogeneous(&mesh, |_| 0.0)?;
            let diagonal = extract_positive_diagonal(&matrix)?;
            level_data.push(LevelData3d {
                mesh,
                matrix,
                diagonal,
            });
        }

        let mut transfers = Vec::with_capacity(levels - 1);
        for level in 0..(levels - 1) {
            let (prolongation, restriction) =
                build_prolongation_and_restriction_unit_cube(sizes[level], true)?;
            transfers.push(TransferData3d {
                prolongation,
                restriction,
            });
        }

        let coarse_solver = SkylineCholesky::factorize(&level_data[0].matrix)?;

        Ok(Self {
            config,
            levels: level_data,
            transfers,
            coarse_solver,
        })
    }

    /// Number of grid levels in the hierarchy.
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Multigrid configuration.
    pub fn config(&self) -> Multigrid3dConfig {
        self.config
    }

    /// Homogeneous Dirichlet Poisson matrix at the finest grid level.
    pub fn fine_matrix(&self) -> &CsrMatrix {
        &self.levels[self.levels.len() - 1].matrix
    }

    /// Hexahedral mesh at the finest grid level.
    pub fn fine_mesh(&self) -> &HexMesh {
        &self.levels[self.levels.len() - 1].mesh
    }

    /// Mesh at `level` (`0` is coarsest, `levels() - 1` is finest).
    pub fn level_mesh(&self, level: usize) -> Result<&HexMesh> {
        self.levels
            .get(level)
            .map(|data| &data.mesh)
            .ok_or_else(|| error("multigrid 3D level out of bounds"))
    }

    /// Homogeneous Dirichlet Poisson matrix at `level`.
    pub fn level_matrix(&self, level: usize) -> Result<&CsrMatrix> {
        self.levels
            .get(level)
            .map(|data| &data.matrix)
            .ok_or_else(|| error("multigrid 3D level out of bounds"))
    }

    /// Sparse Dirichlet-consistent trilinear prolongation operator `P` mapping
    /// `coarse_level` to `coarse_level + 1`.
    pub fn prolongation_matrix(&self, coarse_level: usize) -> Result<&CsrMatrix> {
        self.transfers
            .get(coarse_level)
            .map(|t| &t.prolongation)
            .ok_or_else(|| error("coarse level out of bounds for prolongation"))
    }

    /// Sparse restriction operator `R = P^T` mapping `coarse_level + 1` to
    /// `coarse_level`.
    pub fn restriction_matrix(&self, coarse_level: usize) -> Result<&CsrMatrix> {
        self.transfers
            .get(coarse_level)
            .map(|t| &t.restriction)
            .ok_or_else(|| error("coarse level out of bounds for restriction"))
    }

    /// Prolongate a coarse vector `v` from `coarse_level` to `coarse_level + 1`.
    pub fn prolongate(&self, coarse_level: usize, v: &[f64]) -> Result<Vec<f64>> {
        self.prolongation_matrix(coarse_level)?.mul(v)
    }

    /// Restrict a fine vector `v` from `coarse_level + 1` to `coarse_level`.
    pub fn restrict(&self, coarse_level: usize, v: &[f64]) -> Result<Vec<f64>> {
        self.restriction_matrix(coarse_level)?.mul(v)
    }

    /// Perform one symmetric V-cycle starting from a zero initial guess on the
    /// finest grid to approximately solve `A_fine x = rhs`.
    pub fn v_cycle(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let finest = self.levels.len() - 1;
        let mut x = vec![0.0; rhs.len()];
        self.v_cycle_from(finest, rhs, &mut x)?;
        Ok(x)
    }

    /// Apply this multigrid V-cycle as a linear preconditioner (`M^{-1} r`).
    pub fn apply(&self, r: &[f64]) -> Result<Vec<f64>> {
        self.v_cycle(r)
    }

    /// Perform one V-cycle at `level` updating `x` in place to approximately
    /// solve `A_level x = rhs`.
    pub fn v_cycle_from(&self, level: usize, rhs: &[f64], x: &mut [f64]) -> Result<()> {
        let data = self
            .levels
            .get(level)
            .ok_or_else(|| error("multigrid 3D level out of bounds"))?;
        let n = data.matrix.rows();
        if rhs.len() != n || x.len() != n {
            return Err(error("multigrid 3D vector dimension mismatch"));
        }
        if rhs.iter().any(|v| !v.is_finite()) || x.iter().any(|v| !v.is_finite()) {
            return Err(error("multigrid 3D vectors must be finite"));
        }

        if level == 0 {
            let coarse_solution = self.coarse_solver.solve(rhs)?;
            x.copy_from_slice(&coarse_solution);
            return Ok(());
        }

        ssor_smooth_with_diagonal(
            &data.matrix,
            &data.diagonal,
            rhs,
            x,
            self.config.damping,
            self.config.pre_smoothing_steps,
        )?;

        let residual = compute_residual(&data.matrix, rhs, x)?;
        let coarse_rhs = self.transfers[level - 1].restriction.mul(&residual)?;
        let mut coarse_error = vec![0.0; coarse_rhs.len()];
        self.v_cycle_from(level - 1, &coarse_rhs, &mut coarse_error)?;

        let fine_correction = self.transfers[level - 1].prolongation.mul(&coarse_error)?;
        for (xi, &ci) in x.iter_mut().zip(fine_correction.iter()) {
            let updated = *xi + ci;
            if !updated.is_finite() {
                return Err(error("nonfinite multigrid 3D correction"));
            }
            *xi = updated;
        }

        ssor_smooth_with_diagonal(
            &data.matrix,
            &data.diagonal,
            rhs,
            x,
            self.config.damping,
            self.config.post_smoothing_steps,
        )?;
        Ok(())
    }

    /// Solve `A_fine x = rhs` from zero using Preconditioned Conjugate Gradient
    /// with one symmetric V-cycle (`self.apply`) as preconditioner.
    ///
    /// Requires equal positive pre- and post-smoothing steps so that the
    /// V-cycle preconditioner is symmetric positive definite.
    pub fn solve_pcg(&self, rhs: &[f64], options: CgOptions) -> Result<(Vec<f64>, CgReport)> {
        if self.config.pre_smoothing_steps == 0
            || self.config.pre_smoothing_steps != self.config.post_smoothing_steps
        {
            return Err(error(
                "MG-PCG requires equal positive pre- and post-smoothing steps",
            ));
        }

        let a = self.fine_matrix();
        if rhs.len() != a.rows() {
            return Err(error("CG dimension mismatch"));
        }
        if rhs.iter().any(|v| !v.is_finite())
            || !options.relative_tolerance.is_finite()
            || !options.absolute_tolerance.is_finite()
            || options.relative_tolerance < 0.0
            || options.absolute_tolerance < 0.0
        {
            return Err(error("invalid CG input or tolerance"));
        }

        let b_norm = l2_norm(rhs);
        if !b_norm.is_finite() {
            return Err(error("nonfinite right hand side norm"));
        }
        let threshold = options
            .absolute_tolerance
            .max(options.relative_tolerance * b_norm);
        if !threshold.is_finite() {
            return Err(error("nonfinite CG tolerance"));
        }

        let mut x = vec![0.0; rhs.len()];
        let mut r = rhs.to_vec();
        let initial_norm = l2_norm(&r);
        if !initial_norm.is_finite() {
            return Err(error("nonfinite initial CG residual"));
        }
        if initial_norm <= threshold {
            return Ok((
                x,
                CgReport {
                    iterations: 0,
                    residual_norm: initial_norm,
                },
            ));
        }

        let apply_preconditioner = |residual: &[f64]| -> Result<(Vec<f64>, f64)> {
            let z = self.apply(residual)?;
            let rho = dot(residual, &z);
            if !rho.is_finite() || rho <= 0.0 {
                return Err(error(
                    "CG breakdown: unrepresentable or nonpositive preconditioned residual",
                ));
            }
            Ok((z, rho))
        };

        let (mut p, mut rho) = apply_preconditioner(&r)?;
        for iteration in 1..=options.max_iterations {
            let ap = a.mul(&p)?;
            let curvature = dot(&p, &ap);
            if !curvature.is_finite() || curvature <= 0.0 {
                return Err(error("CG breakdown: nonpositive or nonfinite curvature"));
            }
            let alpha = rho / curvature;
            if !alpha.is_finite() {
                return Err(error("CG breakdown: nonfinite step"));
            }
            for i in 0..x.len() {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }

            let next = dot(&r, &r);
            if !next.is_finite() {
                return Err(error("CG breakdown: nonfinite residual"));
            }
            if next.sqrt() <= threshold {
                let true_r = compute_residual(a, rhs, &x)?;
                let actual = l2_norm(&true_r);
                if !actual.is_finite() {
                    return Err(error("CG breakdown: nonfinite true residual"));
                }
                if actual <= threshold {
                    return Ok((
                        x,
                        CgReport {
                            iterations: iteration,
                            residual_norm: actual,
                        },
                    ));
                }
                // Restart if roundoff made the recurrence optimistic.
                r = true_r;
                let (restarted_p, restarted_rho) = apply_preconditioner(&r)?;
                p = restarted_p;
                rho = restarted_rho;
                continue;
            }

            let (z, next_rho) = apply_preconditioner(&r)?;
            let beta = next_rho / rho;
            if !beta.is_finite() {
                return Err(error("CG breakdown: nonfinite direction coefficient"));
            }
            for i in 0..p.len() {
                p[i] = z[i] + beta * p[i];
            }
            rho = next_rho;
        }

        let residual = l2_norm(&compute_residual(a, rhs, &x)?);
        Err(Error(format!(
            "CG did not converge after {} iterations (residual {})",
            options.max_iterations, residual
        )))
    }
}

/// Build the Dirichlet-consistent 3D trilinear prolongation operator `P` from
/// `HexMesh::unit_cube(n_coarse)` to `HexMesh::unit_cube(2 * n_coarse)`.
///
/// Dimensions are `(2 * n_coarse + 1)^3 x (n_coarse + 1)^3` in the canonical
/// `(k * side + j) * side + i` vertex ordering of [`HexMesh::unit_cube`].
/// Rows corresponding to fine-grid boundary vertices are zeroed to preserve
/// homogeneous Dirichlet boundary conditions.
pub fn prolongation_matrix_unit_cube(n_coarse: usize) -> Result<CsrMatrix> {
    let (prolongation, _) = build_prolongation_and_restriction_unit_cube(n_coarse, true)?;
    Ok(prolongation)
}

/// Build the unconstrained 3D trilinear prolongation operator `P` from
/// `HexMesh::unit_cube(n_coarse)` to `HexMesh::unit_cube(2 * n_coarse)`,
/// interpolating on all fine vertices including the boundary.
pub fn prolongation_matrix_unit_cube_unconstrained(n_coarse: usize) -> Result<CsrMatrix> {
    let (prolongation, _) = build_prolongation_and_restriction_unit_cube(n_coarse, false)?;
    Ok(prolongation)
}

fn validate_config(config: &Multigrid3dConfig) -> Result<()> {
    if !config.damping.is_finite() || config.damping <= 0.0 || config.damping >= 2.0 {
        return Err(error(
            "multigrid 3D damping factor must be finite and in (0, 2)",
        ));
    }
    if !config.coarse_tol.is_finite() || config.coarse_tol < 0.0 {
        return Err(error(
            "multigrid 3D coarse tolerance must be finite and non-negative",
        ));
    }
    if config.coarse_max_iters == 0 {
        return Err(error(
            "multigrid 3D coarse max iterations must be at least 1",
        ));
    }
    Ok(())
}

fn axis_stencil(fine_coord: usize) -> ([(usize, f64); 2], usize) {
    let c = fine_coord / 2;
    if fine_coord % 2 == 0 {
        ([(c, 1.0), (0, 0.0)], 1)
    } else {
        ([(c, 0.5), (c + 1, 0.5)], 2)
    }
}

fn vertex_count_unit_cube(n: usize) -> Result<(usize, usize)> {
    let side = n
        .checked_add(1)
        .ok_or_else(|| error("multigrid 3D mesh size overflow"))?;
    let count = side
        .checked_mul(side)
        .and_then(|v| v.checked_mul(side))
        .ok_or_else(|| error("multigrid 3D vertex count overflow"))?;
    Ok((side, count))
}

fn build_prolongation_and_restriction_unit_cube(
    n_coarse: usize,
    zero_fine_boundary: bool,
) -> Result<(CsrMatrix, CsrMatrix)> {
    if n_coarse == 0 {
        return Err(error("n_coarse must be at least 1"));
    }
    let fine_n = n_coarse
        .checked_mul(2)
        .ok_or_else(|| error("multigrid 3D subdivision overflow"))?;
    let (coarse_side, n_coarse_verts) = vertex_count_unit_cube(n_coarse)?;
    let (fine_side, n_fine_verts) = vertex_count_unit_cube(fine_n)?;

    let mut p_builder = CooBuilder::new(n_fine_verts, n_coarse_verts);
    let mut r_builder = CooBuilder::new(n_coarse_verts, n_fine_verts);
    let coarse_idx = |i: usize, j: usize, k: usize| (k * coarse_side + j) * coarse_side + i;

    for kf in 0..fine_side {
        let z_bnd = kf == 0 || kf == fine_n;
        let (zs, z_len) = axis_stencil(kf);
        for jf in 0..fine_side {
            let y_bnd = jf == 0 || jf == fine_n;
            let (ys, y_len) = axis_stencil(jf);
            for if_ in 0..fine_side {
                if zero_fine_boundary && (z_bnd || y_bnd || if_ == 0 || if_ == fine_n) {
                    continue;
                }
                let fine_row = (kf * fine_side + jf) * fine_side + if_;
                let (xs, x_len) = axis_stencil(if_);
                for &(ck, wz) in &zs[..z_len] {
                    for &(cj, wy) in &ys[..y_len] {
                        let wyz = wy * wz;
                        for &(ci, wx) in &xs[..x_len] {
                            let weight = wx * wyz;
                            let col = coarse_idx(ci, cj, ck);
                            p_builder.add(fine_row, col, weight)?;
                            r_builder.add(col, fine_row, weight)?;
                        }
                    }
                }
            }
        }
    }

    Ok((p_builder.into_csr()?, r_builder.into_csr()?))
}

fn extract_positive_diagonal(a: &CsrMatrix) -> Result<Vec<f64>> {
    if a.rows() != a.cols() {
        return Err(error("multigrid 3D matrix must be square"));
    }
    let mut diagonal = Vec::with_capacity(a.rows());
    for row in 0..a.rows() {
        let mut diag = 0.0;
        for (col, val) in a.row_entries(row) {
            if col == row {
                diag = val;
                break;
            }
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(error(
                "multigrid 3D smoother diagonal must be finite and positive",
            ));
        }
        diagonal.push(diag);
    }
    Ok(diagonal)
}

fn ssor_row(
    a: &CsrMatrix,
    diagonal: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    omega: f64,
    row: usize,
) -> Result<()> {
    let mut ax_row = 0.0;
    for (col, val) in a.row_entries(row) {
        ax_row += val * x[col];
    }
    let updated = x[row] + omega * (rhs[row] - ax_row) / diagonal[row];
    if !updated.is_finite() {
        return Err(error("nonfinite SSOR smoother update"));
    }
    x[row] = updated;
    Ok(())
}

fn ssor_smooth_with_diagonal(
    a: &CsrMatrix,
    diagonal: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    omega: f64,
    steps: usize,
) -> Result<()> {
    let n = a.rows();
    for _ in 0..steps {
        for row in 0..n {
            ssor_row(a, diagonal, rhs, x, omega, row)?;
        }
        for row in (0..n).rev() {
            ssor_row(a, diagonal, rhs, x, omega, row)?;
        }
    }
    Ok(())
}

fn compute_residual(a: &CsrMatrix, rhs: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let ax = a.mul(x)?;
    let mut residual = Vec::with_capacity(rhs.len());
    for (&bi, &axi) in rhs.iter().zip(ax.iter()) {
        let diff = bi - axi;
        if !diff.is_finite() {
            return Err(error("nonfinite multigrid 3D residual"));
        }
        residual.push(diff);
    }
    Ok(residual)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}
