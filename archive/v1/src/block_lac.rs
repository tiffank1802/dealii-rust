//! Block linear algebra containers (`BlockVector`, `BlockCsrMatrix`),
//! right-preconditioned restarted GMRES, and a block-diagonal Schur-complement
//! preconditioner for 2D Taylor-Hood (`Q2`-`Q1`) Stokes systems.
//!
//! Inspired by deal.II's `BlockVector`, `BlockSparseMatrix`, and Step-22 Schur
//! complement preconditioning, implemented from first principles under ADR-0002
//! with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::algorithms::assemble_mass_quad_q;
use crate::base::Point2;
use crate::lac::{
    conjugate_gradient_jacobi, CgOptions, CooBuilder, CsrMatrix, JacobiPreconditioner,
};
use crate::quad::QuadMesh;
use crate::stokes::{
    apply_stokes_dirichlet, assemble_stokes_2d, KrylovOptions, KrylovReport, StokesDofHandler,
};
use crate::{error, Error, Result};

/// Block-partitioned vector storing contiguous `Vec<f64>` slices per block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockVector {
    blocks: Vec<Vec<f64>>,
}

impl BlockVector {
    /// Construct a block vector from an explicit list of block vectors.
    pub fn new(blocks: Vec<Vec<f64>>) -> Self {
        Self { blocks }
    }

    /// Construct a zero-initialized block vector with the given block sizes.
    pub fn zeros(sizes: &[usize]) -> Self {
        let blocks = sizes.iter().map(|&n| vec![0.0; n]).collect();
        Self { blocks }
    }

    /// Partition a flat slice into blocks with the given `sizes`.
    ///
    /// Rejects size overflows and mismatches between `sum(sizes)` and `flat.len()`.
    pub fn from_flat(sizes: &[usize], flat: &[f64]) -> Result<Self> {
        let mut total = 0usize;
        for &sz in sizes {
            total = total
                .checked_add(sz)
                .ok_or_else(|| error("block vector size overflow"))?;
        }
        if total != flat.len() {
            return Err(error("block vector flat slice length mismatch"));
        }

        let mut blocks = Vec::with_capacity(sizes.len());
        let mut offset = 0usize;
        for &sz in sizes {
            blocks.push(flat[offset..offset + sz].to_vec());
            offset += sz;
        }
        Ok(Self { blocks })
    }

    /// Concatenate all blocks into a single contiguous `Vec<f64>`.
    pub fn to_flat(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.total_len());
        for blk in &self.blocks {
            flat.extend_from_slice(blk);
        }
        flat
    }

    /// Number of blocks.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Borrow block `i` as an immutable slice.
    pub fn block(&self, i: usize) -> Result<&[f64]> {
        self.blocks
            .get(i)
            .map(|b| b.as_slice())
            .ok_or_else(|| error("block vector index out of bounds"))
    }

    /// Borrow block `i` as a mutable slice.
    pub fn block_mut(&mut self, i: usize) -> Result<&mut [f64]> {
        self.blocks
            .get_mut(i)
            .map(|b| b.as_mut_slice())
            .ok_or_else(|| error("block vector index out of bounds"))
    }

    /// Total number of scalar entries across all blocks.
    pub fn total_len(&self) -> usize {
        self.blocks.iter().map(|b| b.len()).sum()
    }

    /// Euclidean (`l2`) norm over all entries in all blocks.
    pub fn norm(&self) -> f64 {
        self.blocks
            .iter()
            .flat_map(|b| b.iter())
            .fold(0.0_f64, |acc, &x| acc.hypot(x))
    }
}

/// Block-partitioned sparse matrix stored as a 2D grid of `Option<CsrMatrix>` blocks.
///
/// `None` entries represent zero blocks of the corresponding `(row_sizes[r], col_sizes[c])`
/// dimensions.
#[derive(Debug, Clone)]
pub struct BlockCsrMatrix {
    row_sizes: Vec<usize>,
    col_sizes: Vec<usize>,
    blocks: Vec<Vec<Option<CsrMatrix>>>,
}

impl BlockCsrMatrix {
    /// Construct a block CSR matrix and validate all block grid and submatrix dimensions.
    pub fn new(
        row_sizes: Vec<usize>,
        col_sizes: Vec<usize>,
        blocks: Vec<Vec<Option<CsrMatrix>>>,
    ) -> Result<Self> {
        let mut total_rows = 0usize;
        for &r_sz in &row_sizes {
            total_rows = total_rows
                .checked_add(r_sz)
                .ok_or_else(|| error("block matrix row size overflow"))?;
        }
        let mut total_cols = 0usize;
        for &c_sz in &col_sizes {
            total_cols = total_cols
                .checked_add(c_sz)
                .ok_or_else(|| error("block matrix column size overflow"))?;
        }
        let _ = (total_rows, total_cols);

        if blocks.len() != row_sizes.len() {
            return Err(error("block matrix row count mismatch"));
        }
        for (r, row_blocks) in blocks.iter().enumerate() {
            if row_blocks.len() != col_sizes.len() {
                return Err(error("block matrix column count mismatch"));
            }
            for (c, maybe_mat) in row_blocks.iter().enumerate() {
                if let Some(mat) = maybe_mat {
                    if mat.rows() != row_sizes[r] || mat.cols() != col_sizes[c] {
                        return Err(error("block matrix entry dimension mismatch"));
                    }
                }
            }
        }

        Ok(Self {
            row_sizes,
            col_sizes,
            blocks,
        })
    }

    /// Number of block rows.
    pub fn n_block_rows(&self) -> usize {
        self.row_sizes.len()
    }

    /// Number of block columns.
    pub fn n_block_cols(&self) -> usize {
        self.col_sizes.len()
    }

    /// Row dimension of each block row.
    pub fn row_sizes(&self) -> &[usize] {
        &self.row_sizes
    }

    /// Column dimension of each block column.
    pub fn col_sizes(&self) -> &[usize] {
        &self.col_sizes
    }

    /// Borrow the `(row, col)` block, if present.
    pub fn block(&self, row: usize, col: usize) -> Result<Option<&CsrMatrix>> {
        let row_blocks = self
            .blocks
            .get(row)
            .ok_or_else(|| error("block matrix row index out of bounds"))?;
        row_blocks
            .get(col)
            .map(|opt| opt.as_ref())
            .ok_or_else(|| error("block matrix column index out of bounds"))
    }

    /// Compute the block matrix-vector product `y = A * x`.
    pub fn mul(&self, x: &BlockVector) -> Result<BlockVector> {
        if x.n_blocks() != self.col_sizes.len() {
            return Err(error("block matrix/vector block count mismatch"));
        }
        for (c, &expected_len) in self.col_sizes.iter().enumerate() {
            let blk = x.block(c)?;
            if blk.len() != expected_len {
                return Err(error("block matrix/vector block dimension mismatch"));
            }
            if blk.iter().any(|v| !v.is_finite()) {
                return Err(error("block vector must be finite"));
            }
        }

        let mut y = BlockVector::zeros(&self.row_sizes);
        for (r, row_blocks) in self.blocks.iter().enumerate() {
            let y_r = y.block_mut(r)?;
            for (c, maybe_mat) in row_blocks.iter().enumerate() {
                if let Some(mat) = maybe_mat {
                    let prod = mat.mul(x.block(c)?)?;
                    for (dst, &val) in y_r.iter_mut().zip(prod.iter()) {
                        *dst += val;
                    }
                }
            }
            if y_r.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite block matrix/vector product"));
            }
        }
        Ok(y)
    }

    /// Assemble all blocks into a single flat [`CsrMatrix`].
    pub fn to_flat_csr(&self) -> Result<CsrMatrix> {
        let mut row_offsets = Vec::with_capacity(self.row_sizes.len() + 1);
        row_offsets.push(0usize);
        let mut total_rows = 0usize;
        for &r_sz in &self.row_sizes {
            total_rows = total_rows
                .checked_add(r_sz)
                .ok_or_else(|| error("block matrix total row count overflow"))?;
            row_offsets.push(total_rows);
        }

        let mut col_offsets = Vec::with_capacity(self.col_sizes.len() + 1);
        col_offsets.push(0usize);
        let mut total_cols = 0usize;
        for &c_sz in &self.col_sizes {
            total_cols = total_cols
                .checked_add(c_sz)
                .ok_or_else(|| error("block matrix total column count overflow"))?;
            col_offsets.push(total_cols);
        }

        let mut coo = CooBuilder::new(total_rows, total_cols);
        for (r, row_blocks) in self.blocks.iter().enumerate() {
            let r_off = row_offsets[r];
            for (c, maybe_mat) in row_blocks.iter().enumerate() {
                if let Some(mat) = maybe_mat {
                    let c_off = col_offsets[c];
                    for local_row in 0..mat.rows() {
                        for (local_col, val) in mat.row_entries(local_row) {
                            coo.add(r_off + local_row, c_off + local_col, val)?;
                        }
                    }
                }
            }
        }
        coo.into_csr()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn true_residual(a: &CsrMatrix, rhs: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let ax = a.mul(x)?;
    let r: Vec<f64> = rhs.iter().zip(ax.iter()).map(|(bi, ai)| bi - ai).collect();
    if r.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite Krylov residual"));
    }
    Ok(r)
}

fn validate_gmres_inputs(
    a: &CsrMatrix,
    rhs: &[f64],
    restart: usize,
    options: KrylovOptions,
) -> Result<(f64, f64)> {
    if restart == 0 {
        return Err(error("GMRES restart must be at least 1"));
    }
    if a.rows() != a.cols() {
        return Err(error("GMRES matrix must be square"));
    }
    if a.rows() != rhs.len() {
        return Err(error("GMRES matrix/RHS dimension mismatch"));
    }
    if rhs.iter().any(|v| !v.is_finite())
        || !options.relative_tolerance.is_finite()
        || !options.absolute_tolerance.is_finite()
        || options.relative_tolerance < 0.0
        || options.absolute_tolerance < 0.0
    {
        return Err(error("invalid GMRES input or tolerance"));
    }
    let b_norm = norm(rhs);
    if !b_norm.is_finite() {
        return Err(error("nonfinite GMRES right hand side norm"));
    }
    let threshold = options
        .absolute_tolerance
        .max(options.relative_tolerance * b_norm);
    if !threshold.is_finite() {
        return Err(error("nonfinite GMRES stopping threshold"));
    }
    Ok((b_norm, threshold))
}

fn solve_right_preconditioned_least_squares(
    h_cols: &[Vec<f64>],
    g: &[f64],
    z_vecs: &[Vec<f64>],
    x: &[f64],
    k: usize,
) -> Result<Vec<f64>> {
    let mut y = vec![0.0; k];
    for row in (0..k).rev() {
        let mut sum = g[row];
        for col in (row + 1)..k {
            sum -= h_cols[col][row] * y[col];
        }
        let diag = h_cols[row][row];
        if !diag.is_finite() || diag == 0.0 {
            return Err(error("GMRES breakdown: singular upper-triangular factor"));
        }
        let val = sum / diag;
        if !val.is_finite() {
            return Err(error("GMRES breakdown: nonfinite least-squares weight"));
        }
        y[row] = val;
    }

    let mut x_cand = x.to_vec();
    for col in 0..k {
        let y_col = y[col];
        for (xi, &zi) in x_cand.iter_mut().zip(z_vecs[col].iter()) {
            *xi += y_col * zi;
        }
    }
    if x_cand.iter().any(|val| !val.is_finite()) {
        return Err(error("GMRES breakdown: nonfinite solution iterate"));
    }
    Ok(x_cand)
}

/// Solve a square linear system `Ax = rhs` from zero using right-preconditioned
/// restarted GMRES(`restart`), solving `A M^{-1} y = rhs` with `x = M^{-1} y`.
///
/// Uses Modified Gram-Schmidt Arnoldi with selective DGKS reorthogonalization,
/// Givens rotations for the upper-Hessenberg least-squares problem, and stores
/// `z_j = M^{-1} v_j` (flexible right-preconditioned update `x + sum_j y_j z_j`)
/// so the residual relation remains exact even with inner iterative preconditioners.
/// Convergence is verified against the true unpreconditioned residual `||rhs - Ax||`.
pub fn gmres_right_preconditioned<P>(
    a: &CsrMatrix,
    rhs: &[f64],
    precond: P,
    restart: usize,
    options: KrylovOptions,
) -> Result<(Vec<f64>, KrylovReport)>
where
    P: Fn(&[f64]) -> Result<Vec<f64>>,
{
    let (b_norm, threshold) = validate_gmres_inputs(a, rhs, restart, options)?;
    let n = rhs.len();
    let mut x = vec![0.0; n];
    if b_norm <= threshold {
        return Ok((
            x,
            KrylovReport {
                iterations: 0,
                residual_norm: b_norm,
            },
        ));
    }

    let m = restart.min(n);
    let mut total_iters = 0usize;

    while total_iters < options.max_iterations {
        let r = if total_iters == 0 {
            rhs.to_vec()
        } else {
            true_residual(a, rhs, &x)?
        };
        let beta = norm(&r);
        if !beta.is_finite() {
            return Err(error("GMRES breakdown: nonfinite cycle residual"));
        }
        if beta <= threshold {
            return Ok((
                x,
                KrylovReport {
                    iterations: total_iters,
                    residual_norm: beta,
                },
            ));
        }

        let k_max = m.min(options.max_iterations - total_iters);
        let mut v: Vec<Vec<f64>> = Vec::with_capacity(k_max + 1);
        let mut z_vecs: Vec<Vec<f64>> = Vec::with_capacity(k_max);
        let v0: Vec<f64> = r.iter().map(|&ri| ri / beta).collect();
        if v0.iter().any(|val| !val.is_finite()) {
            return Err(error("GMRES breakdown: nonfinite initial Arnoldi vector"));
        }
        v.push(v0);

        let mut h_cols: Vec<Vec<f64>> = Vec::with_capacity(k_max);
        let mut cs: Vec<f64> = Vec::with_capacity(k_max);
        let mut sn: Vec<f64> = Vec::with_capacity(k_max);
        let mut g = vec![0.0; k_max + 1];
        g[0] = beta;

        for j in 0..k_max {
            total_iters += 1;

            let z_j = precond(&v[j])?;
            if z_j.len() != n {
                return Err(error(
                    "GMRES preconditioner returned vector with wrong dimension",
                ));
            }
            if z_j.iter().any(|val| !val.is_finite()) {
                return Err(error("GMRES breakdown: nonfinite preconditioned vector"));
            }
            let mut w = a.mul(&z_j)?;
            z_vecs.push(z_j);

            let w_norm_before = norm(&w);
            if !w_norm_before.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi product"));
            }

            let mut h_col = vec![0.0; j + 2];
            for i in 0..=j {
                let hij = dot(&w, &v[i]);
                if !hij.is_finite() {
                    return Err(error("GMRES breakdown: nonfinite Arnoldi projection"));
                }
                h_col[i] = hij;
                for (wi, &vi) in w.iter_mut().zip(v[i].iter()) {
                    *wi -= hij * vi;
                }
            }
            let h_est = norm(&w);
            if !h_est.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi residual"));
            }
            if h_est < 0.7 * w_norm_before {
                for i in 0..=j {
                    let corr = dot(&w, &v[i]);
                    if !corr.is_finite() {
                        return Err(error("GMRES breakdown: nonfinite reorthogonalization"));
                    }
                    h_col[i] += corr;
                    for (wi, &vi) in w.iter_mut().zip(v[i].iter()) {
                        *wi -= corr * vi;
                    }
                }
            }

            let h_next = norm(&w);
            if !h_next.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi subdiagonal"));
            }
            h_col[j + 1] = h_next;
            if h_next > 0.0 {
                let v_next: Vec<f64> = w.iter().map(|&wi| wi / h_next).collect();
                if v_next.iter().any(|val| !val.is_finite()) {
                    return Err(error("GMRES breakdown: nonfinite Arnoldi basis vector"));
                }
                v.push(v_next);
            }

            for i in 0..j {
                let tmp = cs[i] * h_col[i] + sn[i] * h_col[i + 1];
                h_col[i + 1] = -sn[i] * h_col[i] + cs[i] * h_col[i + 1];
                h_col[i] = tmp;
            }

            let r_givens = h_col[j].hypot(h_col[j + 1]);
            if !r_givens.is_finite() || r_givens == 0.0 {
                return Err(error("GMRES breakdown: singular Hessenberg block"));
            }
            let c = h_col[j] / r_givens;
            let s = h_col[j + 1] / r_givens;
            h_col[j] = r_givens;
            h_col[j + 1] = 0.0;
            cs.push(c);
            sn.push(s);

            let gj = g[j];
            g[j] = c * gj;
            g[j + 1] = -s * gj;
            h_cols.push(h_col);

            let est_res = g[j + 1].abs();
            let hit_tol = est_res <= threshold;
            let hit_happy = h_next == 0.0;
            let end_of_cycle = j + 1 == k_max;

            if hit_tol || hit_happy || end_of_cycle {
                let x_cand =
                    solve_right_preconditioned_least_squares(&h_cols, &g, &z_vecs, &x, j + 1)?;
                let actual = norm(&true_residual(a, rhs, &x_cand)?);
                if !actual.is_finite() {
                    return Err(error("GMRES breakdown: nonfinite true residual"));
                }
                if actual <= threshold {
                    return Ok((
                        x_cand,
                        KrylovReport {
                            iterations: total_iters,
                            residual_norm: actual,
                        },
                    ));
                }
                x = x_cand;
                break;
            }
        }
    }

    let residual = norm(&true_residual(a, rhs, &x)?);
    Err(Error(format!(
        "GMRES did not converge after {} iterations (residual {})",
        options.max_iterations, residual
    )))
}

fn extract_leading_principal_block(a: &CsrMatrix, n: usize) -> Result<CsrMatrix> {
    if n > a.rows() || n > a.cols() {
        return Err(error("principal block dimension exceeds matrix size"));
    }
    let mut coo = CooBuilder::new(n, n);
    for row in 0..n {
        for (col, val) in a.row_entries(row) {
            if col < n {
                coo.add(row, col, val)?;
            }
        }
    }
    coo.into_csr()
}

/// Solve the 2D Taylor-Hood (`Q2`-`Q1`) Stokes problem on `mesh` using
/// right-preconditioned GMRES with a block-diagonal Schur-complement preconditioner
/// `M^{-1} = diag(A_u^{-1}, (nu^{-1} M_p)^{-1})`.
///
/// Here `A_u` is the Dirichlet-constrained velocity stiffness block (`nu * K_uu`)
/// and `M_p` is the pinned `Q1` pressure mass matrix (`M_p[0, 0] = 1` matching the
/// pressure pin in [`apply_stokes_dirichlet`], and `nu * M_p^{-1}` on the free
/// pressure space because the Schur complement `B A_u^{-1} B^T` scales as `1/nu * M_p`).
/// Both diagonal blocks are inverted via Jacobi-preconditioned conjugate gradients.
pub fn solve_stokes_schur_preconditioned<F, U>(
    mesh: &QuadMesh,
    dofs: &StokesDofHandler,
    viscosity: f64,
    body_force: F,
    velocity_bc: U,
    pressure_pin: f64,
    options: KrylovOptions,
) -> Result<(Vec<f64>, KrylovReport)>
where
    F: Fn(Point2) -> [f64; 2],
    U: Fn(Point2) -> [f64; 2],
{
    let (a_full, rhs_full) = assemble_stokes_2d(mesh, dofs, viscosity, body_force)?;
    let (a_bc, rhs_bc) =
        apply_stokes_dirichlet(&a_full, &rhs_full, dofs, velocity_bc, pressure_pin)?;

    let n_u = dofs.n_velocity_dofs();
    let n_p = dofs.n_pressure_dofs();

    // Velocity stiffness block with boundary rows/columns symmetrically eliminated.
    let a_u = extract_leading_principal_block(&a_bc, n_u)?;
    let jacobi_u = JacobiPreconditioner::new(&a_u)?;

    // Pressure Q1 mass matrix with pressure DoF 0 pinned consistently with apply_stokes_dirichlet.
    let m_p_raw = assemble_mass_quad_q(mesh, dofs.pressure_dofs())?;
    let zero_p_rhs = vec![0.0; n_p];
    let (m_p, _) = m_p_raw.with_dirichlet(&zero_p_rhs, &[(0, 0.0)])?;
    let jacobi_p = JacobiPreconditioner::new(&m_p)?;

    let cg_opts_u = CgOptions {
        max_iterations: n_u.saturating_mul(20).max(1000),
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-14,
    };
    let cg_opts_p = CgOptions {
        max_iterations: n_p.saturating_mul(20).max(1000),
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-14,
    };

    let precond = |v: &[f64]| -> Result<Vec<f64>> {
        if v.len() != n_u + n_p {
            return Err(error("Stokes preconditioner dimension mismatch"));
        }
        let v_u = &v[..n_u];
        let v_p = &v[n_u..];

        let (z_u, _) = conjugate_gradient_jacobi(&a_u, v_u, &jacobi_u, cg_opts_u)?;
        let (mut z_p, _) = conjugate_gradient_jacobi(&m_p, v_p, &jacobi_p, cg_opts_p)?;
        // Pinned DoF 0 has unit diagonal in both a_bc and m_p; free pressure DoFs
        // scale with viscosity since S = B A_u^{-1} B^T ~ (1/viscosity) M_p.
        for val in z_p.iter_mut().skip(1) {
            *val *= viscosity;
            if !val.is_finite() {
                return Err(error("nonfinite Schur pressure preconditioned entry"));
            }
        }

        let mut z = Vec::with_capacity(n_u + n_p);
        z.extend_from_slice(&z_u);
        z.extend_from_slice(&z_p);
        Ok(z)
    };

    let restart = dofs.total_dofs().min(100).max(1);
    gmres_right_preconditioned(&a_bc, &rhs_bc, precond, restart, options)
}
