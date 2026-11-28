//! Geometric multigrid hierarchy, smoothers, V-cycle, and PCG solver for Q1 Poisson on the unit square.

use crate::lac::{conjugate_gradient, CgOptions, CgReport, CooBuilder, CsrMatrix};
use crate::quad::{assemble_poisson, QuadMesh};
use crate::{error, Error, Result};

/// Default relaxation weight `2 / 3` for [`damped_jacobi_smooth`].
pub const DEFAULT_JACOBI_OMEGA: f64 = 2.0 / 3.0;

#[derive(Debug, Clone)]
struct LevelData {
    mesh: QuadMesh,
    matrix: CsrMatrix,
}

#[derive(Debug, Clone)]
struct TransferData {
    prolongation: CsrMatrix,
    restriction: CsrMatrix,
}

/// Nested hierarchy of uniform unit-square Q1 meshes, Dirichlet stiffness matrices,
/// and sparse bilinear grid-transfer operators.
#[derive(Debug, Clone)]
pub struct QuadMultigridHierarchy {
    levels: Vec<LevelData>,
    transfers: Vec<TransferData>,
}

impl QuadMultigridHierarchy {
    /// Build a geometric multigrid hierarchy with `num_levels >= 2` nested unit-square
    /// Q1 meshes of subdivisions `n_l = base_n * 2^l` for `l = 0..num_levels`.
    ///
    /// At every level, the Q1 Poisson stiffness matrix is assembled and eliminated with
    /// homogeneous (`0.0`) Dirichlet boundary conditions on `mesh.boundary_vertices()`.
    /// Prolongation `P_l` uses bilinear interpolation from level `l` to level `l + 1`
    /// with rows zeroed on boundary vertices of level `l + 1` to preserve the
    /// homogeneous Dirichlet subspace, and restriction is its exact transpose `R_l = P_l^T`.
    pub fn new(base_n: usize, num_levels: usize) -> Result<Self> {
        if base_n == 0 {
            return Err(error("base_n must be at least 1"));
        }
        if num_levels < 2 {
            return Err(error("num_levels must be at least 2"));
        }

        let mut sizes = Vec::with_capacity(num_levels);
        let mut n = base_n;
        for level in 0..num_levels {
            let side = n
                .checked_add(1)
                .ok_or_else(|| error("multigrid mesh size overflow"))?;
            side.checked_mul(side)
                .ok_or_else(|| error("multigrid vertex count overflow"))?;
            sizes.push(n);
            if level + 1 < num_levels {
                n = n
                    .checked_mul(2)
                    .ok_or_else(|| error("multigrid subdivision overflow"))?;
            }
        }

        let mut levels = Vec::with_capacity(num_levels);
        for &n_l in &sizes {
            let mesh = QuadMesh::unit_square(n_l)?;
            let (raw_matrix, dummy_rhs) = assemble_poisson(&mesh, |_| 0.0)?;
            let constraints: Vec<(usize, f64)> = mesh
                .boundary_vertices()
                .iter()
                .map(|v| (v.0, 0.0))
                .collect();
            let (matrix, _) = raw_matrix.with_dirichlet(&dummy_rhs, &constraints)?;
            levels.push(LevelData { mesh, matrix });
        }

        let mut transfers = Vec::with_capacity(num_levels - 1);
        for level in 0..(num_levels - 1) {
            let (prolongation, restriction) =
                build_prolongation_and_restriction(sizes[level], &levels[level + 1].mesh)?;
            transfers.push(TransferData {
                prolongation,
                restriction,
            });
        }

        Ok(Self { levels, transfers })
    }

    /// Number of grid levels in the hierarchy.
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Mesh at the finest level (`num_levels() - 1`).
    pub fn finest_mesh(&self) -> &QuadMesh {
        &self.levels[self.levels.len() - 1].mesh
    }

    /// Mesh at the given `level` (`0` is coarsest, `num_levels() - 1` is finest).
    pub fn level_mesh(&self, level: usize) -> Result<&QuadMesh> {
        self.levels
            .get(level)
            .map(|data| &data.mesh)
            .ok_or_else(|| error("multigrid level out of bounds"))
    }

    /// Homogeneous Dirichlet stiffness matrix at `level`.
    pub fn level_matrix(&self, level: usize) -> Result<&CsrMatrix> {
        self.levels
            .get(level)
            .map(|data| &data.matrix)
            .ok_or_else(|| error("multigrid level out of bounds"))
    }

    /// Sparse prolongation operator `P_coarse_level` mapping level `coarse_level`
    /// to `coarse_level + 1`.
    pub fn prolongation_matrix(&self, coarse_level: usize) -> Result<&CsrMatrix> {
        self.transfers
            .get(coarse_level)
            .map(|t| &t.prolongation)
            .ok_or_else(|| error("coarse level out of bounds for prolongation"))
    }

    /// Sparse restriction operator `R_coarse_level = P_coarse_level^T` mapping
    /// level `coarse_level + 1` to `coarse_level`.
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

    /// Apply one multigrid V-cycle at `level` to approximately solve `A_level x = rhs`.
    ///
    /// Performs `pre_smooth` symmetric Gauss-Seidel sweeps, restricts `rhs - A_level x`,
    /// recurses down to level `0` (solved to `1e-14` relative tolerance with CG),
    /// adds the prolongated coarse correction, and performs `post_smooth` symmetric
    /// Gauss-Seidel sweeps.
    pub fn v_cycle(
        &self,
        level: usize,
        rhs: &[f64],
        x: &mut [f64],
        pre_smooth: usize,
        post_smooth: usize,
    ) -> Result<()> {
        let a = self.level_matrix(level)?;
        if rhs.len() != a.rows() || x.len() != a.rows() {
            return Err(error("multigrid vector dimension mismatch"));
        }
        if rhs.iter().any(|v| !v.is_finite()) || x.iter().any(|v| !v.is_finite()) {
            return Err(error("multigrid vectors must be finite"));
        }

        if level == 0 {
            let coarse_options = CgOptions {
                max_iterations: a.rows().saturating_mul(4).max(1000),
                relative_tolerance: 1e-14,
                absolute_tolerance: 0.0,
            };
            let (coarse_solution, _) = conjugate_gradient(a, rhs, coarse_options)?;
            x.copy_from_slice(&coarse_solution);
            return Ok(());
        }

        symmetric_gauss_seidel_smooth(a, rhs, x, pre_smooth)?;

        let residual = compute_residual(a, rhs, x)?;
        let coarse_rhs = self.restrict(level - 1, &residual)?;
        let mut coarse_error = vec![0.0; coarse_rhs.len()];
        self.v_cycle(
            level - 1,
            &coarse_rhs,
            &mut coarse_error,
            pre_smooth,
            post_smooth,
        )?;

        let fine_correction = self.prolongate(level - 1, &coarse_error)?;
        for (xi, &ci) in x.iter_mut().zip(fine_correction.iter()) {
            let updated = *xi + ci;
            if !updated.is_finite() {
                return Err(error("nonfinite multigrid correction"));
            }
            *xi = updated;
        }

        symmetric_gauss_seidel_smooth(a, rhs, x, post_smooth)?;
        Ok(())
    }

    /// Solve `A_finest x = rhs` from zero using Preconditioned Conjugate Gradient with
    /// one symmetric V-cycle (`pre_smooth = 1`, `post_smooth = 1`) as preconditioner.
    pub fn solve_pcg(&self, rhs: &[f64], options: CgOptions) -> Result<(Vec<f64>, CgReport)> {
        let finest = self.levels.len() - 1;
        let a = &self.levels[finest].matrix;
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
            let mut z = vec![0.0; residual.len()];
            self.v_cycle(finest, residual, &mut z, 1, 1)?;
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

/// Apply `steps` iterations of damped Jacobi smoothing `x <- x + omega * D^{-1} (rhs - A x)`.
///
/// The standard relaxation weight for 2D Q1 smoothing is [`DEFAULT_JACOBI_OMEGA`] (`2.0 / 3.0`).
pub fn damped_jacobi_smooth(
    a: &CsrMatrix,
    rhs: &[f64],
    x: &mut [f64],
    omega: f64,
    steps: usize,
) -> Result<()> {
    if !omega.is_finite() || omega <= 0.0 {
        return Err(error("Jacobi damping factor must be finite and positive"));
    }
    let diagonal = validate_smoother_inputs(a, rhs, x)?;
    if steps == 0 {
        return Ok(());
    }

    let n = a.rows();
    let mut next = vec![0.0; n];
    for _ in 0..steps {
        for (row, next_val) in next.iter_mut().enumerate() {
            let mut ax_row = 0.0;
            for (col, val) in a.row_entries(row) {
                ax_row += val * x[col];
            }
            let updated = x[row] + omega * (rhs[row] - ax_row) / diagonal[row];
            if !updated.is_finite() {
                return Err(error("nonfinite Jacobi smoother update"));
            }
            *next_val = updated;
        }
        x.copy_from_slice(&next);
    }
    Ok(())
}

/// Apply `steps` symmetric Gauss-Seidel iterations (each step runs a forward sweep
/// `0..n` followed by a backward sweep `(0..n).rev()`).
pub fn symmetric_gauss_seidel_smooth(
    a: &CsrMatrix,
    rhs: &[f64],
    x: &mut [f64],
    steps: usize,
) -> Result<()> {
    let diagonal = validate_smoother_inputs(a, rhs, x)?;
    let n = a.rows();
    for _ in 0..steps {
        for row in 0..n {
            gauss_seidel_row(a, &diagonal, rhs, x, row)?;
        }
        for row in (0..n).rev() {
            gauss_seidel_row(a, &diagonal, rhs, x, row)?;
        }
    }
    Ok(())
}

fn validate_smoother_inputs(a: &CsrMatrix, rhs: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    if a.rows() != a.cols() {
        return Err(error("smoother matrix must be square"));
    }
    if rhs.len() != a.rows() || x.len() != a.rows() {
        return Err(error("smoother vector dimension mismatch"));
    }
    if rhs.iter().any(|v| !v.is_finite()) || x.iter().any(|v| !v.is_finite()) {
        return Err(error("smoother vectors must be finite"));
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
            return Err(error("smoother diagonal must be finite and positive"));
        }
        diagonal.push(diag);
    }
    Ok(diagonal)
}

fn gauss_seidel_row(
    a: &CsrMatrix,
    diagonal: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    row: usize,
) -> Result<()> {
    let mut sum = rhs[row];
    for (col, val) in a.row_entries(row) {
        if col != row {
            sum -= val * x[col];
        }
    }
    let updated = sum / diagonal[row];
    if !updated.is_finite() {
        return Err(error("nonfinite Gauss-Seidel smoother update"));
    }
    x[row] = updated;
    Ok(())
}

fn build_prolongation_and_restriction(
    coarse_n: usize,
    fine_mesh: &QuadMesh,
) -> Result<(CsrMatrix, CsrMatrix)> {
    let fine_n = coarse_n
        .checked_mul(2)
        .ok_or_else(|| error("multigrid subdivision overflow"))?;
    let coarse_side = coarse_n
        .checked_add(1)
        .ok_or_else(|| error("multigrid mesh size overflow"))?;
    let fine_side = fine_n
        .checked_add(1)
        .ok_or_else(|| error("multigrid mesh size overflow"))?;
    let n_coarse = coarse_side
        .checked_mul(coarse_side)
        .ok_or_else(|| error("multigrid vertex count overflow"))?;
    let n_fine = fine_side
        .checked_mul(fine_side)
        .ok_or_else(|| error("multigrid vertex count overflow"))?;
    if fine_mesh.vertices().len() != n_fine {
        return Err(error("fine mesh vertex count does not match subdivision"));
    }

    let mut is_boundary = vec![false; n_fine];
    for &v in fine_mesh.boundary_vertices() {
        if v.0 >= n_fine {
            return Err(error("boundary vertex index out of bounds"));
        }
        is_boundary[v.0] = true;
    }

    let mut p_builder = CooBuilder::new(n_fine, n_coarse);
    let mut r_builder = CooBuilder::new(n_coarse, n_fine);
    let mut add_entry = |fine_row: usize, coarse_col: usize, weight: f64| -> Result<()> {
        p_builder.add(fine_row, coarse_col, weight)?;
        r_builder.add(coarse_col, fine_row, weight)
    };

    let coarse_idx = |i: usize, j: usize| j * coarse_side + i;
    for jf in 0..fine_side {
        for if_ in 0..fine_side {
            let fine_row = jf * fine_side + if_;
            if is_boundary[fine_row] {
                continue;
            }
            let ic = if_ / 2;
            let jc = jf / 2;
            match (if_ % 2, jf % 2) {
                (0, 0) => add_entry(fine_row, coarse_idx(ic, jc), 1.0)?,
                (1, 0) => {
                    add_entry(fine_row, coarse_idx(ic, jc), 0.5)?;
                    add_entry(fine_row, coarse_idx(ic + 1, jc), 0.5)?;
                }
                (0, 1) => {
                    add_entry(fine_row, coarse_idx(ic, jc), 0.5)?;
                    add_entry(fine_row, coarse_idx(ic, jc + 1), 0.5)?;
                }
                (1, 1) => {
                    add_entry(fine_row, coarse_idx(ic, jc), 0.25)?;
                    add_entry(fine_row, coarse_idx(ic + 1, jc), 0.25)?;
                    add_entry(fine_row, coarse_idx(ic, jc + 1), 0.25)?;
                    add_entry(fine_row, coarse_idx(ic + 1, jc + 1), 0.25)?;
                }
                _ => unreachable!(),
            }
        }
    }

    Ok((p_builder.into_csr()?, r_builder.into_csr()?))
}

fn compute_residual(a: &CsrMatrix, rhs: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let ax = a.mul(x)?;
    let mut residual = Vec::with_capacity(rhs.len());
    for (&bi, &axi) in rhs.iter().zip(ax.iter()) {
        let diff = bi - axi;
        if !diff.is_finite() {
            return Err(error("nonfinite multigrid residual"));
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
