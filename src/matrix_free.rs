//! Matrix-free operator evaluation and conjugate-gradient solvers for scalar
//! `Q_p` Poisson problems on conforming 2D quadrilateral meshes (`QuadMesh`).
//!
//! Conceptually aligned with deal.II's `MatrixFree` / `FEEvaluation` framework
//! (sum factorization on tensor-product elements), this module stores only
//! precomputed 1D reference tables and per-cell quadrature-point geometric
//! factors `G = det(J) * w_q * J^{-1} J^{-T}` (3 entries per quadrature point)
//! together with cell-to-DoF index lists, avoiding element stiffness matrices
//! and global sparse matrix storage.
//!
//! All algorithms are derived and implemented from first principles under
//! ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point2;
use crate::high_order::{gauss_legendre_1d, Lagrange1d, QuadDofHandler};
use crate::lac::{CgOptions, CgReport};
use crate::quad::{BilinearMap, QuadMesh};
use crate::{error, Result};

/// Reusable per-cell scratch buffers for sum-factorized operator evaluation.
struct ApplyScratch {
    u_loc: Vec<f64>,
    tx: Vec<f64>,
    dx: Vec<f64>,
    g_xi: Vec<f64>,
    g_eta: Vec<f64>,
}

impl ApplyScratch {
    fn new(n_local: usize, n_1d: usize, n_q: usize) -> Self {
        let mid = n_1d * n_q;
        let q_cell = n_q * n_q;
        Self {
            u_loc: vec![0.0; n_local],
            tx: vec![0.0; mid],
            dx: vec![0.0; mid],
            g_xi: vec![0.0; q_cell],
            g_eta: vec![0.0; q_cell],
        }
    }
}

/// Matrix-free scalar Laplace (Poisson stiffness) operator for `Q_p` (`p >= 1`)
/// on a conforming 2D quadrilateral mesh [`QuadMesh`].
///
/// Uses `(p + 1) x (p + 1)` Gauss-Legendre quadrature and sum factorization over
/// the tensor-product [`Lagrange1d::gauss_lobatto`] basis, matching
/// [`crate::high_order::assemble_poisson_quad_q`] on both affine and distorted
/// non-affine bilinear cells with `O(p^3)` work per cell in 2D.
#[derive(Debug, Clone)]
pub struct MatrixFreeLaplaceQuad {
    degree: usize,
    n_1d: usize,
    n_q: usize,
    n_dofs: usize,
    n_cells: usize,
    /// 1D shape values `l_i(x_q)` stored row-major as `[q * n_1d + i]`.
    shape: Vec<f64>,
    /// 1D shape derivatives `l_i'(x_q)` stored row-major as `[q * n_1d + i]`.
    grad: Vec<f64>,
    /// Per-cell, per-quadrature-point symmetric `2 x 2` geometric tensor
    /// `G = det(J) * w_q * J^{-1} J^{-T}` stored as `[g00, g01, g11]`.
    geom: Vec<[f64; 3]>,
    /// Flattened cell-to-DoF map of length `n_cells * (degree + 1)^2`.
    cell_dofs: Vec<usize>,
}

impl MatrixFreeLaplaceQuad {
    /// Precompute 1D reference tables, cell DoF lists, and per-cell symmetric
    /// geometric factors `G = det(J) * w_q * J^{-1} J^{-T}` for `(mesh, dofs)`.
    pub fn new(mesh: &QuadMesh, dofs: &QuadDofHandler) -> Result<Self> {
        let degree = dofs.fe().degree();
        let n_1d = degree
            .checked_add(1)
            .ok_or_else(|| error("polynomial degree overflow"))?;
        let n_q = n_1d;
        let n_local = n_1d
            .checked_mul(n_1d)
            .ok_or_else(|| error("local DoF count overflow"))?;
        let n_q_cell = n_q
            .checked_mul(n_q)
            .ok_or_else(|| error("quadrature point count overflow"))?;
        let n_cells = mesh.cells().len();
        if n_cells == 0 {
            return Err(error("mesh must contain at least one cell"));
        }
        if dofs.cell_dofs(n_cells).is_ok() {
            return Err(error("mesh and DoF handler cell counts do not match"));
        }
        let n_dofs = dofs.dof_count();
        if n_dofs < mesh.vertices().len() {
            return Err(error("DoF count is smaller than mesh vertex count"));
        }

        let geom_len = n_cells
            .checked_mul(n_q_cell)
            .ok_or_else(|| error("matrix-free geometry size overflow"))?;
        let cell_dofs_len = n_cells
            .checked_mul(n_local)
            .ok_or_else(|| error("matrix-free DoF index size overflow"))?;
        let table_len = n_q
            .checked_mul(n_1d)
            .ok_or_else(|| error("1D table size overflow"))?;

        let q1d = gauss_legendre_1d(n_q)?;
        let basis = Lagrange1d::gauss_lobatto(degree)?;

        let mut shape = Vec::with_capacity(table_len);
        let mut grad = Vec::with_capacity(table_len);
        for q in &q1d {
            let vals = basis.values(q.point);
            let derivs = basis.derivatives(q.point);
            if vals.len() != n_1d || derivs.len() != n_1d {
                return Err(error("1D basis table length mismatch"));
            }
            if vals.iter().any(|v| !v.is_finite()) || derivs.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite 1D basis evaluation"));
            }
            shape.extend_from_slice(&vals);
            grad.extend_from_slice(&derivs);
        }

        let mut geom = Vec::with_capacity(geom_len);
        let mut cell_dofs = Vec::with_capacity(cell_dofs_len);

        for (c_idx, cell) in mesh.cells().iter().enumerate() {
            let pts = [
                mesh.vertices()[cell[0].0],
                mesh.vertices()[cell[1].0],
                mesh.vertices()[cell[2].0],
                mesh.vertices()[cell[3].0],
            ];
            let _ = BilinearMap::new(pts)?;

            let local = dofs.cell_dofs(c_idx)?;
            if local.len() != n_local {
                return Err(error("cell DoF list length mismatch"));
            }
            if local.iter().any(|&d| d >= n_dofs) {
                return Err(error("cell DoF index out of bounds"));
            }
            if local[0] != cell[0].0
                || local[degree] != cell[1].0
                || local[n_local - 1] != cell[2].0
                || local[degree * n_1d] != cell[3].0
            {
                return Err(error("DoF handler does not match mesh cell topology"));
            }
            cell_dofs.extend_from_slice(local);

            for qy in &q1d {
                for qx in &q1d {
                    let j = bilinear_jacobian(&pts, qx.point, qy.point);
                    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                    if !det.is_finite() || det <= 0.0 {
                        return Err(error("invalid quadrilateral Jacobian"));
                    }
                    let factor = (qx.weight * qy.weight) / det;
                    let g00 = factor * (j[1][1] * j[1][1] + j[0][1] * j[0][1]);
                    let g01 = -factor * (j[1][1] * j[1][0] + j[0][1] * j[0][0]);
                    let g11 = factor * (j[1][0] * j[1][0] + j[0][0] * j[0][0]);
                    if !g00.is_finite() || !g01.is_finite() || !g11.is_finite() {
                        return Err(error("nonfinite geometric tensor"));
                    }
                    geom.push([g00, g01, g11]);
                }
            }
        }

        Ok(Self {
            degree,
            n_1d,
            n_q,
            n_dofs,
            n_cells,
            shape,
            grad,
            geom,
            cell_dofs,
        })
    }

    /// Polynomial degree `p` of the underlying `Q_p` finite element space.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Number of global degrees of freedom.
    pub fn n_dofs(&self) -> usize {
        self.n_dofs
    }

    /// Number of quadrilateral cells.
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Logical byte size of the stored per-cell geometric tensors (`G`) and
    /// cell-to-DoF index lists.
    ///
    /// Excludes struct headers, allocator metadata, vector excess capacity, and
    /// the small shared 1D reference tables.
    pub fn memory_bytes(&self) -> usize {
        let geom_bytes = self
            .geom
            .len()
            .saturating_mul(std::mem::size_of::<[f64; 3]>());
        let index_bytes = self
            .cell_dofs
            .len()
            .saturating_mul(std::mem::size_of::<usize>());
        geom_bytes.saturating_add(index_bytes)
    }

    /// Evaluate the matrix-free stiffness product `dst = K * src` via
    /// tensor-product sum factorization (`O(p^3)` per cell in 2D).
    ///
    /// Zeroes `dst` after validating slice lengths and finiteness of `src`.
    pub fn apply(&self, src: &[f64], dst: &mut [f64]) -> Result<()> {
        if src.len() != self.n_dofs || dst.len() != self.n_dofs {
            return Err(error("matrix-free operator/vector dimension mismatch"));
        }
        if src.iter().any(|v| !v.is_finite()) {
            return Err(error("matrix-free input vector must be finite"));
        }
        let mut scratch = ApplyScratch::new(self.n_1d * self.n_1d, self.n_1d, self.n_q);
        self.apply_with_scratch(src, dst, &mut scratch)
    }

    fn apply_with_scratch(
        &self,
        src: &[f64],
        dst: &mut [f64],
        scratch: &mut ApplyScratch,
    ) -> Result<()> {
        dst.fill(0.0);
        let m = self.n_1d;
        let n_q = self.n_q;
        let n_local = m * m;
        let n_q_cell = n_q * n_q;

        for c_idx in 0..self.n_cells {
            let local_dofs = &self.cell_dofs[c_idx * n_local..(c_idx + 1) * n_local];
            let cell_geom = &self.geom[c_idx * n_q_cell..(c_idx + 1) * n_q_cell];

            // Gather local DoFs: u_loc[iy * m + ix].
            for (k, &dof) in local_dofs.iter().enumerate() {
                scratch.u_loc[k] = src[dof];
            }

            // Forward 1D contraction along x: values and x-derivatives.
            for iy in 0..m {
                let u_row = &scratch.u_loc[iy * m..(iy + 1) * m];
                for qx in 0..n_q {
                    let shape_q = &self.shape[qx * m..(qx + 1) * m];
                    let grad_q = &self.grad[qx * m..(qx + 1) * m];
                    let mut val_x = 0.0;
                    let mut der_x = 0.0;
                    for ix in 0..m {
                        let u = u_row[ix];
                        val_x += shape_q[ix] * u;
                        der_x += grad_q[ix] * u;
                    }
                    scratch.tx[iy * n_q + qx] = val_x;
                    scratch.dx[iy * n_q + qx] = der_x;
                }
            }

            // Forward 1D contraction along y: reference gradients at quadrature points.
            for qy in 0..n_q {
                let shape_qy = &self.shape[qy * m..(qy + 1) * m];
                let grad_qy = &self.grad[qy * m..(qy + 1) * m];
                let g_xi_row = &mut scratch.g_xi[qy * n_q..(qy + 1) * n_q];
                let g_eta_row = &mut scratch.g_eta[qy * n_q..(qy + 1) * n_q];
                g_xi_row.fill(0.0);
                g_eta_row.fill(0.0);
                for iy in 0..m {
                    let sy = shape_qy[iy];
                    let dy = grad_qy[iy];
                    let dx_row = &scratch.dx[iy * n_q..(iy + 1) * n_q];
                    let tx_row = &scratch.tx[iy * n_q..(iy + 1) * n_q];
                    for qx in 0..n_q {
                        g_xi_row[qx] += sy * dx_row[qx];
                        g_eta_row[qx] += dy * tx_row[qx];
                    }
                }
            }

            // Apply symmetric 2x2 geometric factor G at each quadrature point.
            for q in 0..n_q_cell {
                let [g00, g01, g11] = cell_geom[q];
                let gx = scratch.g_xi[q];
                let gy = scratch.g_eta[q];
                scratch.g_xi[q] = g00 * gx + g01 * gy;
                scratch.g_eta[q] = g01 * gx + g11 * gy;
            }

            // Transposed 1D contraction along y.
            for iy in 0..m {
                let sx_row = &mut scratch.tx[iy * n_q..(iy + 1) * n_q];
                let sy_row = &mut scratch.dx[iy * n_q..(iy + 1) * n_q];
                sx_row.fill(0.0);
                sy_row.fill(0.0);
                for qy in 0..n_q {
                    let shape_qy_iy = self.shape[qy * m + iy];
                    let grad_qy_iy = self.grad[qy * m + iy];
                    let w_xi_row = &scratch.g_xi[qy * n_q..(qy + 1) * n_q];
                    let w_eta_row = &scratch.g_eta[qy * n_q..(qy + 1) * n_q];
                    for qx in 0..n_q {
                        sx_row[qx] += shape_qy_iy * w_xi_row[qx];
                        sy_row[qx] += grad_qy_iy * w_eta_row[qx];
                    }
                }
            }

            // Transposed 1D contraction along x and scatter-add to dst.
            for iy in 0..m {
                let sx_row = &scratch.tx[iy * n_q..(iy + 1) * n_q];
                let sy_row = &scratch.dx[iy * n_q..(iy + 1) * n_q];
                let dst_dofs = &local_dofs[iy * m..(iy + 1) * m];
                for ix in 0..m {
                    let mut sum = 0.0;
                    for qx in 0..n_q {
                        sum += self.grad[qx * m + ix] * sx_row[qx]
                            + self.shape[qx * m + ix] * sy_row[qx];
                    }
                    dst[dst_dofs[ix]] += sum;
                }
            }
        }

        if dst.iter().any(|v| !v.is_finite()) {
            return Err(error("nonfinite matrix-free operator product"));
        }
        Ok(())
    }

    /// Compute the exact unconstrained operator diagonal `diag(K)` matrix-free
    /// via tensor-product contractions (`O(p^3)` per cell).
    pub fn diagonal(&self) -> Vec<f64> {
        let m = self.n_1d;
        let n_q = self.n_q;
        let n_local = m * m;
        let n_q_cell = n_q * n_q;
        let mut diag = vec![0.0; self.n_dofs];
        let mut a00 = vec![0.0; n_q * m];
        let mut a01 = vec![0.0; n_q * m];
        let mut a11 = vec![0.0; n_q * m];

        for c_idx in 0..self.n_cells {
            let local_dofs = &self.cell_dofs[c_idx * n_local..(c_idx + 1) * n_local];
            let cell_geom = &self.geom[c_idx * n_q_cell..(c_idx + 1) * n_q_cell];

            // Contract squared and cross 1D x-basis terms against G over qx.
            for qy in 0..n_q {
                let row_off = qy * m;
                a00[row_off..row_off + m].fill(0.0);
                a01[row_off..row_off + m].fill(0.0);
                a11[row_off..row_off + m].fill(0.0);
                for qx in 0..n_q {
                    let [g00, g01, g11] = cell_geom[qy * n_q + qx];
                    let sx = &self.shape[qx * m..(qx + 1) * m];
                    let dx = &self.grad[qx * m..(qx + 1) * m];
                    for ix in 0..m {
                        let v = sx[ix];
                        let d = dx[ix];
                        a00[row_off + ix] += g00 * d * d;
                        a01[row_off + ix] += 2.0 * g01 * d * v;
                        a11[row_off + ix] += g11 * v * v;
                    }
                }
            }

            // Contract squared and cross 1D y-basis terms over qy and scatter-add.
            for iy in 0..m {
                let dst_dofs = &local_dofs[iy * m..(iy + 1) * m];
                for ix in 0..m {
                    let mut sum = 0.0;
                    for qy in 0..n_q {
                        let vy = self.shape[qy * m + iy];
                        let dy = self.grad[qy * m + iy];
                        let idx = qy * m + ix;
                        sum +=
                            (vy * vy) * a00[idx] + (vy * dy) * a01[idx] + (dy * dy) * a11[idx];
                    }
                    diag[dst_dofs[ix]] += sum;
                }
            }
        }
        diag
    }

    /// Solve the homogeneous Dirichlet Poisson system on this matrix-free
    /// operator using (preconditioned) conjugate gradients.
    ///
    /// Degrees of freedom listed in `constrained` are treated as homogeneous
    /// Dirichlet DoFs (`u[i] = 0`) by replacing their rows and columns with the
    /// identity (zeroing `constrained` entries before [`Self::apply`], setting
    /// `dst[i] = src[i]`, and zeroing `constrained` entries of `rhs`). Callers
    /// lift inhomogeneous Dirichlet values into the interior right-hand side
    /// before calling this solver.
    ///
    /// When `jacobi` is `true`, the exact matrix-free diagonal from
    /// [`Self::diagonal`] (with `1.0` on `constrained` DoFs) is used as a
    /// diagonal Jacobi preconditioner. Stopping criteria and breakdown/nonconvergence
    /// diagnostics match [`crate::lac::conjugate_gradient`].
    pub fn solve_cg(
        &self,
        rhs: &[f64],
        constrained: &[usize],
        options: CgOptions,
        jacobi: bool,
    ) -> Result<(Vec<f64>, CgReport)> {
        let n = self.n_dofs;
        if rhs.len() != n {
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

        let mut is_constrained = vec![false; n];
        for &idx in constrained {
            if idx >= n {
                return Err(error("constrained DoF index out of bounds"));
            }
            is_constrained[idx] = true;
        }

        let mut b_eff = rhs.to_vec();
        for (i, &mask) in is_constrained.iter().enumerate() {
            if mask {
                b_eff[i] = 0.0;
            }
        }

        let b_norm = vec_norm(&b_eff);
        if !b_norm.is_finite() {
            return Err(error("nonfinite right hand side norm"));
        }
        let threshold = options
            .absolute_tolerance
            .max(options.relative_tolerance * b_norm);
        if !threshold.is_finite() {
            return Err(error("nonfinite CG tolerance"));
        }

        let mut x = vec![0.0; n];
        let mut r = b_eff.clone();
        if b_norm <= threshold {
            return Ok((
                x,
                CgReport {
                    iterations: 0,
                    residual_norm: b_norm,
                },
            ));
        }

        let jacobi_diag = if jacobi {
            let mut diag = self.diagonal();
            for (i, &mask) in is_constrained.iter().enumerate() {
                if mask {
                    diag[i] = 1.0;
                }
            }
            if diag.iter().any(|&d| !d.is_finite() || d <= 0.0) {
                return Err(error("Jacobi diagonal must be finite and positive"));
            }
            Some(diag)
        } else {
            None
        };

        let mut z = vec![0.0; n];
        let mut rho = precondition_into(&r, jacobi_diag.as_deref(), &mut z)?;
        let mut p = z.clone();
        let mut ap = vec![0.0; n];
        let mut masked = vec![0.0; n];
        let mut true_r = vec![0.0; n];
        let mut scratch = ApplyScratch::new(self.n_1d * self.n_1d, self.n_1d, self.n_q);

        for iteration in 1..=options.max_iterations {
            self.apply_constrained(
                &p,
                &is_constrained,
                &mut masked,
                &mut ap,
                &mut scratch,
            )?;
            let curvature = dot(&p, &ap);
            if !curvature.is_finite() || curvature <= 0.0 {
                return Err(error("CG breakdown: nonpositive or nonfinite curvature"));
            }
            let alpha = rho / curvature;
            if !alpha.is_finite() {
                return Err(error("CG breakdown: nonfinite step"));
            }
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            let next = dot(&r, &r);
            if !next.is_finite() {
                return Err(error("CG breakdown: nonfinite residual"));
            }
            if next.sqrt() <= threshold {
                self.apply_constrained(
                    &x,
                    &is_constrained,
                    &mut masked,
                    &mut ap,
                    &mut scratch,
                )?;
                for i in 0..n {
                    true_r[i] = b_eff[i] - ap[i];
                }
                let actual = vec_norm(&true_r);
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
                r.copy_from_slice(&true_r);
                rho = precondition_into(&r, jacobi_diag.as_deref(), &mut z)?;
                p.copy_from_slice(&z);
                continue;
            }
            let next_rho = precondition_into(&r, jacobi_diag.as_deref(), &mut z)?;
            let beta = next_rho / rho;
            if !beta.is_finite() {
                return Err(error("CG breakdown: nonfinite direction coefficient"));
            }
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rho = next_rho;
        }

        self.apply_constrained(&x, &is_constrained, &mut masked, &mut ap, &mut scratch)?;
        for i in 0..n {
            true_r[i] = b_eff[i] - ap[i];
        }
        let residual = vec_norm(&true_r);
        Err(crate::Error(format!(
            "CG did not converge after {} iterations (residual {})",
            options.max_iterations, residual
        )))
    }

    fn apply_constrained(
        &self,
        src: &[f64],
        is_constrained: &[bool],
        masked: &mut [f64],
        dst: &mut [f64],
        scratch: &mut ApplyScratch,
    ) -> Result<()> {
        for (i, (&val, &mask)) in src.iter().zip(is_constrained.iter()).enumerate() {
            masked[i] = if mask { 0.0 } else { val };
        }
        self.apply_with_scratch(masked, dst, scratch)?;
        for (i, &mask) in is_constrained.iter().enumerate() {
            if mask {
                dst[i] = src[i];
            }
        }
        Ok(())
    }
}

fn bilinear_jacobian(points: &[Point2; 4], xi: f64, eta: f64) -> [[f64; 2]; 2] {
    let [a, b, c, d] = *points;
    [
        [
            (1.0 - eta) * (b.x - a.x) + eta * (c.x - d.x),
            (1.0 - xi) * (d.x - a.x) + xi * (c.x - b.x),
        ],
        [
            (1.0 - eta) * (b.y - a.y) + eta * (c.y - d.y),
            (1.0 - xi) * (d.y - a.y) + xi * (c.y - b.y),
        ],
    ]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn vec_norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn precondition_into(r: &[f64], jacobi_diag: Option<&[f64]>, z: &mut [f64]) -> Result<f64> {
    match jacobi_diag {
        Some(diag) => {
            for i in 0..r.len() {
                let val = r[i] / diag[i];
                if !val.is_finite() {
                    return Err(error("nonfinite Jacobi result"));
                }
                z[i] = val;
            }
        }
        None => z.copy_from_slice(r),
    }
    let rho = dot(r, z);
    if !rho.is_finite() || rho <= 0.0 {
        return Err(error(
            "CG breakdown: unrepresentable or nonpositive preconditioned residual",
        ));
    }
    Ok(rho)
}
