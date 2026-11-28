//! Dimension-independent generic linear algebra abstractions and iterative
//! solvers (`v2::lac`), inspired by deal.II's `VectorSpace` / `LinearOperator`
//! / `SolverCG` / `SolverGMRES` / `SolverBiCGStab` architecture (ADR-0014).
//!
//! All algorithms and trait adapters are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::block_lac::BlockCsrMatrix;
use crate::direct_solver::SkylineCholesky;
use crate::lac::{CsrMatrix, JacobiPreconditioner};
use crate::matrix_free::MatrixFreeLaplaceQuad;
use crate::matrix_free_hex::MatrixFreeLaplaceHex;
use crate::multigrid::QuadMultigridHierarchy;
use crate::multigrid_3d::GeometricMultigrid3d;
use crate::stokes_3d::Stokes3dSchurPreconditioner;
use crate::{Error, Result, error};

/// Abstract vector space supporting inner products, norms, and linear
/// combinations required by Krylov subspace solvers.
pub trait VectorSpace: Clone {
    /// Total number of scalar degrees of freedom.
    fn len(&self) -> usize;

    /// Returns `true` when the vector has zero degrees of freedom.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Euclidean inner product `self^T * other`.
    fn dot(&self, other: &Self) -> f64;

    /// Euclidean (`l2`) norm `sqrt(self^T * self)`.
    fn norm2(&self) -> f64 {
        self.dot(self).sqrt()
    }

    /// In-place scaled vector addition: `self += alpha * x`.
    fn axpy(&mut self, alpha: f64, x: &Self);

    /// In-place scalar multiplication: `self *= alpha`.
    fn scale(&mut self, alpha: f64);

    /// Set all entries of `self` to `0.0`.
    fn assign_zero(&mut self);

    /// Allocate a zero-initialized vector with the same structure and dimension as `self`.
    fn zero_like(&self) -> Self;

    /// Returns `true` if every scalar entry is finite (`!is_nan() && !is_infinite()`).
    fn is_finite(&self) -> bool;
}

impl VectorSpace for Vec<f64> {
    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn dot(&self, other: &Self) -> f64 {
        assert_eq!(self.len(), other.len(), "vector dimension mismatch in dot");
        self.iter().zip(other.iter()).map(|(a, b)| a * b).sum()
    }

    fn norm2(&self) -> f64 {
        self.iter().fold(0.0_f64, |acc, &x| acc.hypot(x))
    }

    fn axpy(&mut self, alpha: f64, x: &Self) {
        assert_eq!(self.len(), x.len(), "vector dimension mismatch in axpy");
        for (dst, &src) in self.iter_mut().zip(x.iter()) {
            *dst += alpha * src;
        }
    }

    fn scale(&mut self, alpha: f64) {
        for v in self.iter_mut() {
            *v *= alpha;
        }
    }

    fn assign_zero(&mut self) {
        self.fill(0.0);
    }

    fn zero_like(&self) -> Self {
        vec![0.0; self.len()]
    }

    fn is_finite(&self) -> bool {
        self.iter().all(|v| v.is_finite())
    }
}

/// Block-partitioned vector storing contiguous `Vec<f64>` components per block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockVector {
    /// Individual block storage vectors.
    pub blocks: Vec<Vec<f64>>,
}

impl BlockVector {
    /// Construct a block vector from explicit per-block vectors.
    pub fn new(blocks: Vec<Vec<f64>>) -> Self {
        Self { blocks }
    }

    /// Construct a zero-initialized block vector with the given `block_sizes`.
    pub fn zeros(block_sizes: &[usize]) -> Self {
        let blocks = block_sizes.iter().map(|&n| vec![0.0; n]).collect();
        Self { blocks }
    }

    /// Partition a flat slice into blocks with the given `block_sizes`.
    ///
    /// Rejects size overflows and mismatches between `sum(block_sizes)` and `flat.len()`.
    pub fn from_flat(flat: &[f64], block_sizes: &[usize]) -> Result<Self> {
        let mut total = 0usize;
        for &sz in block_sizes {
            total = total
                .checked_add(sz)
                .ok_or_else(|| error("block vector size overflow"))?;
        }
        if total != flat.len() {
            return Err(error("block vector flat slice length mismatch"));
        }

        let mut blocks = Vec::with_capacity(block_sizes.len());
        let mut offset = 0usize;
        for &sz in block_sizes {
            blocks.push(flat[offset..offset + sz].to_vec());
            offset += sz;
        }
        Ok(Self { blocks })
    }

    /// Concatenate all blocks into a single contiguous `Vec<f64>`.
    pub fn to_flat(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.len());
        for blk in &self.blocks {
            flat.extend_from_slice(blk);
        }
        flat
    }

    /// Number of blocks.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Borrow block `i` as an immutable slice.
    pub fn block(&self, i: usize) -> &[f64] {
        &self.blocks[i]
    }

    /// Borrow block `i` as a mutable slice.
    pub fn block_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.blocks[i]
    }
}

impl VectorSpace for BlockVector {
    fn len(&self) -> usize {
        self.blocks.iter().map(Vec::len).sum()
    }

    fn dot(&self, other: &Self) -> f64 {
        assert_eq!(
            self.blocks.len(),
            other.blocks.len(),
            "block vector count mismatch in dot"
        );
        let mut acc = 0.0;
        for (a, b) in self.blocks.iter().zip(other.blocks.iter()) {
            assert_eq!(a.len(), b.len(), "block vector block size mismatch in dot");
            acc += a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum::<f64>();
        }
        acc
    }

    fn norm2(&self) -> f64 {
        self.blocks
            .iter()
            .flat_map(|b| b.iter())
            .fold(0.0_f64, |acc, &x| acc.hypot(x))
    }

    fn axpy(&mut self, alpha: f64, x: &Self) {
        assert_eq!(
            self.blocks.len(),
            x.blocks.len(),
            "block vector count mismatch in axpy"
        );
        for (dst_blk, src_blk) in self.blocks.iter_mut().zip(x.blocks.iter()) {
            assert_eq!(
                dst_blk.len(),
                src_blk.len(),
                "block vector block size mismatch in axpy"
            );
            for (dst, &src) in dst_blk.iter_mut().zip(src_blk.iter()) {
                *dst += alpha * src;
            }
        }
    }

    fn scale(&mut self, alpha: f64) {
        for blk in &mut self.blocks {
            for v in blk.iter_mut() {
                *v *= alpha;
            }
        }
    }

    fn assign_zero(&mut self) {
        for blk in &mut self.blocks {
            blk.fill(0.0);
        }
    }

    fn zero_like(&self) -> Self {
        Self {
            blocks: self.blocks.iter().map(|b| vec![0.0; b.len()]).collect(),
        }
    }

    fn is_finite(&self) -> bool {
        self.blocks.iter().all(|b| b.iter().all(|v| v.is_finite()))
    }
}

/// Abstract square linear operator `A: V -> V` acting on a [`VectorSpace`].
pub trait LinearOperator<V: VectorSpace> {
    /// Dimension of the domain/codomain vector space.
    fn dim(&self) -> usize;

    /// Compute `dst = A * src`, overwriting `dst`.
    fn vmult(&self, dst: &mut V, src: &V) -> Result<()>;
}

/// Abstract preconditioner `M^{-1}: V -> V` acting on a [`VectorSpace`].
pub trait Preconditioner<V: VectorSpace> {
    /// Apply `dst = M^{-1} * src`, overwriting `dst`.
    fn apply(&self, dst: &mut V, src: &V) -> Result<()>;
}

/// Identity preconditioner `M^{-1} = I`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IdentityPreconditioner;

impl<V: VectorSpace> Preconditioner<V> for IdentityPreconditioner {
    fn apply(&self, dst: &mut V, src: &V) -> Result<()> {
        if dst.len() != src.len() {
            return Err(error("identity preconditioner vector dimension mismatch"));
        }
        if !src.is_finite() {
            return Err(error("identity preconditioner input must be finite"));
        }
        dst.clone_from(src);
        Ok(())
    }
}

/// Block-diagonal preconditioner applying one `Vec<f64>` preconditioner per
/// block of a [`BlockVector`].
#[derive(Debug, Clone)]
pub struct BlockDiagonalPreconditioner<P> {
    /// Per-block preconditioners ordered to match `BlockVector::blocks`.
    pub blocks: Vec<P>,
}

impl<P> BlockDiagonalPreconditioner<P> {
    /// Construct a block-diagonal preconditioner from per-block preconditioners.
    pub fn new(blocks: Vec<P>) -> Self {
        Self { blocks }
    }
}

impl<P: Preconditioner<Vec<f64>>> Preconditioner<BlockVector> for BlockDiagonalPreconditioner<P> {
    fn apply(&self, dst: &mut BlockVector, src: &BlockVector) -> Result<()> {
        if src.num_blocks() != self.blocks.len() || dst.num_blocks() != self.blocks.len() {
            return Err(error("block preconditioner block count mismatch"));
        }
        for ((precond, dst_blk), src_blk) in self
            .blocks
            .iter()
            .zip(dst.blocks.iter_mut())
            .zip(src.blocks.iter())
        {
            precond.apply(dst_blk, src_blk)?;
        }
        Ok(())
    }
}

impl LinearOperator<Vec<f64>> for CsrMatrix {
    fn dim(&self) -> usize {
        self.rows()
    }

    fn vmult(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        if self.rows() != self.cols() {
            return Err(error("CSR linear operator requires a square matrix"));
        }
        let n = self.rows();
        if src.len() != n || dst.len() != n {
            return Err(error("CSR matrix/vector dimension mismatch"));
        }
        if !src.is_finite() {
            return Err(error("CSR operator input vector must be finite"));
        }
        for (row, output) in dst.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (col, val) in self.row_entries(row) {
                sum += val * src[col];
            }
            if !sum.is_finite() {
                return Err(error("nonfinite CSR matrix/vector product"));
            }
            *output = sum;
        }
        Ok(())
    }
}

impl LinearOperator<BlockVector> for BlockCsrMatrix {
    fn dim(&self) -> usize {
        self.row_sizes().iter().sum()
    }

    fn vmult(&self, dst: &mut BlockVector, src: &BlockVector) -> Result<()> {
        if self.n_block_rows() != self.n_block_cols() || self.row_sizes() != self.col_sizes() {
            return Err(error(
                "block linear operator requires square block dimensions",
            ));
        }
        let n_blocks = self.n_block_rows();
        if src.num_blocks() != n_blocks || dst.num_blocks() != n_blocks {
            return Err(error("block matrix/vector block count mismatch"));
        }
        for (i, &expected) in self.row_sizes().iter().enumerate() {
            if src.block(i).len() != expected || dst.block(i).len() != expected {
                return Err(error("block matrix/vector block dimension mismatch"));
            }
        }
        if !src.is_finite() {
            return Err(error("block operator input vector must be finite"));
        }

        dst.assign_zero();
        for r in 0..n_blocks {
            let y_r = dst.block_mut(r);
            for c in 0..n_blocks {
                if let Some(mat) = self.block(r, c)? {
                    let x_c = src.block(c);
                    for (row, output) in y_r.iter_mut().enumerate() {
                        let mut sum = 0.0;
                        for (col, val) in mat.row_entries(row) {
                            sum += val * x_c[col];
                        }
                        *output += sum;
                    }
                }
            }
            if y_r.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite block matrix/vector product"));
            }
        }
        Ok(())
    }
}

impl LinearOperator<Vec<f64>> for MatrixFreeLaplaceQuad {
    fn dim(&self) -> usize {
        self.n_dofs()
    }

    fn vmult(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        self.apply(src, dst)?;
        if !dst.is_finite() {
            return Err(error("nonfinite 2D matrix-free apply result"));
        }
        Ok(())
    }
}

impl LinearOperator<Vec<f64>> for MatrixFreeLaplaceHex {
    fn dim(&self) -> usize {
        self.n_dofs()
    }

    fn vmult(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        self.apply(src, dst)
    }
}

impl Preconditioner<Vec<f64>> for JacobiPreconditioner {
    fn apply(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        if dst.len() != src.len() {
            return Err(error("Jacobi preconditioner vector dimension mismatch"));
        }
        let z = JacobiPreconditioner::apply(self, src)?;
        dst.copy_from_slice(&z);
        Ok(())
    }
}

impl Preconditioner<Vec<f64>> for SkylineCholesky {
    fn apply(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        if dst.len() != src.len() {
            return Err(error(
                "SkylineCholesky preconditioner vector dimension mismatch",
            ));
        }
        let z = self.solve(src)?;
        dst.copy_from_slice(&z);
        Ok(())
    }
}

impl Preconditioner<Vec<f64>> for QuadMultigridHierarchy {
    fn apply(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        let finest = self.num_levels() - 1;
        let expected = self.level_matrix(finest)?.rows();
        if src.len() != expected || dst.len() != expected {
            return Err(error(
                "QuadMultigridHierarchy preconditioner dimension mismatch",
            ));
        }
        dst.fill(0.0);
        self.v_cycle(finest, src, dst, 1, 1)?;
        if !dst.is_finite() {
            return Err(error(
                "nonfinite QuadMultigridHierarchy preconditioner output",
            ));
        }
        Ok(())
    }
}

impl Preconditioner<Vec<f64>> for GeometricMultigrid3d {
    fn apply(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        let expected = self.fine_matrix().rows();
        if src.len() != expected || dst.len() != expected {
            return Err(error(
                "GeometricMultigrid3d preconditioner dimension mismatch",
            ));
        }
        let finest = self.levels() - 1;
        dst.fill(0.0);
        self.v_cycle_from(finest, src, dst)?;
        if !dst.is_finite() {
            return Err(error(
                "nonfinite GeometricMultigrid3d preconditioner output",
            ));
        }
        Ok(())
    }
}

impl Preconditioner<Vec<f64>> for Stokes3dSchurPreconditioner {
    fn apply(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        if dst.len() != src.len() {
            return Err(error(
                "Stokes3dSchurPreconditioner vector dimension mismatch",
            ));
        }
        let z = Stokes3dSchurPreconditioner::apply(self, src)?;
        dst.copy_from_slice(&z);
        Ok(())
    }
}

impl Preconditioner<BlockVector> for Stokes3dSchurPreconditioner {
    fn apply(&self, dst: &mut BlockVector, src: &BlockVector) -> Result<()> {
        if src.num_blocks() != dst.num_blocks()
            || src
                .blocks
                .iter()
                .zip(dst.blocks.iter())
                .any(|(s, d)| s.len() != d.len())
        {
            return Err(error(
                "Stokes3dSchurPreconditioner block structure mismatch",
            ));
        }
        let flat_src = src.to_flat();
        let z = Stokes3dSchurPreconditioner::apply(self, &flat_src)?;
        let mut offset = 0usize;
        for blk in &mut dst.blocks {
            let end = offset + blk.len();
            blk.copy_from_slice(&z[offset..end]);
            offset = end;
        }
        Ok(())
    }
}

/// Stopping control parameters for generic iterative linear solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverControl {
    /// Maximum number of solver iterations permitted.
    pub max_iters: usize,
    /// Target Euclidean residual norm `||b - A x||_2 <= tol`.
    pub tol: f64,
}

impl Default for SolverControl {
    fn default() -> Self {
        Self {
            max_iters: 1000,
            tol: 1e-10,
        }
    }
}

/// Convergence diagnostics returned by a generic iterative linear solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverResult {
    /// Number of iterations performed.
    pub iterations: usize,
    /// True residual norm `||b - A x||_2` at termination.
    pub residual_norm: f64,
}

fn validate_solver_inputs<V: VectorSpace, A: LinearOperator<V>>(
    a: &A,
    b: &V,
    x: &V,
    control: SolverControl,
) -> Result<()> {
    if control.max_iters == 0 {
        return Err(error("solver max_iters must be at least 1"));
    }
    if !control.tol.is_finite() || control.tol <= 0.0 {
        return Err(error("solver tolerance must be finite and positive"));
    }
    let n = a.dim();
    if b.len() != n || x.len() != n {
        return Err(error("solver operator/vector dimension mismatch"));
    }
    if !b.is_finite() || !x.is_finite() {
        return Err(error("solver input vectors must be finite"));
    }
    Ok(())
}

fn compute_true_residual<V: VectorSpace, A: LinearOperator<V>>(
    a: &A,
    b: &V,
    x: &V,
    ax_buf: &mut V,
) -> Result<V> {
    a.vmult(ax_buf, x)?;
    let mut r = b.clone();
    r.axpy(-1.0, ax_buf);
    if !r.is_finite() {
        return Err(error("nonfinite true residual"));
    }
    Ok(r)
}

/// Solve `A x = b` for a symmetric positive definite linear operator `A` using
/// preconditioned Conjugate Gradients (PCG), starting from initial guess `x`.
pub fn solve_cg<V, A, P>(
    a: &A,
    b: &V,
    x: &mut V,
    precond: &P,
    control: SolverControl,
) -> Result<SolverResult>
where
    V: VectorSpace,
    A: LinearOperator<V>,
    P: Preconditioner<V>,
{
    validate_solver_inputs(a, b, x, control)?;

    let mut ap = b.zero_like();
    let mut r = compute_true_residual(a, b, x, &mut ap)?;
    let init_norm = r.norm2();
    if !init_norm.is_finite() {
        return Err(error("nonfinite initial CG residual norm"));
    }
    if init_norm <= control.tol {
        return Ok(SolverResult {
            iterations: 0,
            residual_norm: init_norm,
        });
    }

    let mut z = b.zero_like();
    precond.apply(&mut z, &r)?;
    if !z.is_finite() {
        return Err(error("CG breakdown: nonfinite preconditioned residual"));
    }
    let mut rho = r.dot(&z);
    if !rho.is_finite() || rho <= 0.0 {
        return Err(error(
            "CG breakdown: nonpositive or nonfinite preconditioned residual",
        ));
    }
    let mut p = z.clone();

    for iteration in 1..=control.max_iters {
        a.vmult(&mut ap, &p)?;
        let curvature = p.dot(&ap);
        if !curvature.is_finite() || curvature <= 0.0 {
            return Err(error("CG breakdown: nonpositive or nonfinite curvature"));
        }
        let alpha = rho / curvature;
        if !alpha.is_finite() {
            return Err(error("CG breakdown: nonfinite step length"));
        }

        x.axpy(alpha, &p);
        r.axpy(-alpha, &ap);
        if !x.is_finite() || !r.is_finite() {
            return Err(error("CG breakdown: nonfinite iterate or residual"));
        }

        let r_norm = r.norm2();
        if !r_norm.is_finite() {
            return Err(error("CG breakdown: nonfinite residual norm"));
        }

        if r_norm <= control.tol {
            let true_r = compute_true_residual(a, b, x, &mut ap)?;
            let actual = true_r.norm2();
            if !actual.is_finite() {
                return Err(error("CG breakdown: nonfinite true residual norm"));
            }
            if actual <= control.tol {
                return Ok(SolverResult {
                    iterations: iteration,
                    residual_norm: actual,
                });
            }
            if iteration == control.max_iters {
                return Err(Error(format!(
                    "CG did not converge after {} iterations (residual {})",
                    control.max_iters, actual
                )));
            }
            // Refresh recurrence from the true residual if roundoff caused drift.
            r = true_r;
            precond.apply(&mut z, &r)?;
            if !z.is_finite() {
                return Err(error("CG breakdown: nonfinite preconditioned residual"));
            }
            let fresh_rho = r.dot(&z);
            if !fresh_rho.is_finite() || fresh_rho <= 0.0 {
                return Err(error(
                    "CG breakdown: nonpositive or nonfinite preconditioned residual",
                ));
            }
            rho = fresh_rho;
            p.clone_from(&z);
            continue;
        }

        if iteration == control.max_iters {
            break;
        }

        precond.apply(&mut z, &r)?;
        if !z.is_finite() {
            return Err(error("CG breakdown: nonfinite preconditioned residual"));
        }
        let rho_next = r.dot(&z);
        if !rho_next.is_finite() || rho_next <= 0.0 {
            return Err(error(
                "CG breakdown: nonpositive or nonfinite preconditioned residual",
            ));
        }
        let beta = rho_next / rho;
        if !beta.is_finite() {
            return Err(error("CG breakdown: nonfinite beta"));
        }
        p.scale(beta);
        p.axpy(1.0, &z);
        if !p.is_finite() {
            return Err(error("CG breakdown: nonfinite search direction"));
        }
        rho = rho_next;
    }

    let true_r = compute_true_residual(a, b, x, &mut ap)?;
    let actual = true_r.norm2();
    Err(Error(format!(
        "CG did not converge after {} iterations (residual {})",
        control.max_iters, actual
    )))
}

fn update_gmres_solution<V: VectorSpace>(
    h_cols: &[Vec<f64>],
    g: &[f64],
    z_vecs: &[V],
    x: &V,
    k: usize,
) -> Result<V> {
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

    let mut x_cand = x.clone();
    for (col, &y_col) in y.iter().enumerate() {
        x_cand.axpy(y_col, &z_vecs[col]);
    }
    if !x_cand.is_finite() {
        return Err(error("GMRES breakdown: nonfinite solution iterate"));
    }
    Ok(x_cand)
}

/// Solve `A x = b` using right-preconditioned restarted GMRES(`restart`)
/// with Modified Gram-Schmidt orthogonalization (with selective DGKS
/// reorthogonalization) and Givens rotations, starting from initial guess `x`.
pub fn solve_gmres<V, A, P>(
    a: &A,
    b: &V,
    x: &mut V,
    precond: &P,
    restart: usize,
    control: SolverControl,
) -> Result<SolverResult>
where
    V: VectorSpace,
    A: LinearOperator<V>,
    P: Preconditioner<V>,
{
    if restart == 0 {
        return Err(error("GMRES restart must be at least 1"));
    }
    validate_solver_inputs(a, b, x, control)?;

    let mut ax_buf = b.zero_like();
    let mut r = compute_true_residual(a, b, x, &mut ax_buf)?;
    let init_norm = r.norm2();
    if !init_norm.is_finite() {
        return Err(error("nonfinite initial GMRES residual norm"));
    }
    if init_norm <= control.tol {
        return Ok(SolverResult {
            iterations: 0,
            residual_norm: init_norm,
        });
    }

    let n = a.dim();
    let m = restart.min(n);
    let mut total_iters = 0usize;
    let mut w = b.zero_like();

    while total_iters < control.max_iters {
        let beta = r.norm2();
        if !beta.is_finite() {
            return Err(error("GMRES breakdown: nonfinite cycle residual norm"));
        }
        if beta <= control.tol {
            return Ok(SolverResult {
                iterations: total_iters,
                residual_norm: beta,
            });
        }

        let k_max = m.min(control.max_iters - total_iters);
        let mut v: Vec<V> = Vec::with_capacity(k_max + 1);
        let mut z_vecs: Vec<V> = Vec::with_capacity(k_max);
        let mut v0 = r.clone();
        v0.scale(1.0 / beta);
        if !v0.is_finite() {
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

            let mut z_j = b.zero_like();
            precond.apply(&mut z_j, &v[j])?;
            if !z_j.is_finite() {
                return Err(error("GMRES breakdown: nonfinite preconditioned vector"));
            }
            a.vmult(&mut w, &z_j)?;
            z_vecs.push(z_j);

            let w_norm_before = w.norm2();
            if !w_norm_before.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi product"));
            }

            let mut h_col = vec![0.0; j + 2];
            for (i, v_i) in v.iter().enumerate().take(j + 1) {
                let hij = w.dot(v_i);
                if !hij.is_finite() {
                    return Err(error("GMRES breakdown: nonfinite Arnoldi projection"));
                }
                h_col[i] = hij;
                w.axpy(-hij, v_i);
            }

            let h_est = w.norm2();
            if !h_est.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi residual"));
            }
            if h_est < 0.7 * w_norm_before {
                for (i, v_i) in v.iter().enumerate().take(j + 1) {
                    let corr = w.dot(v_i);
                    if !corr.is_finite() {
                        return Err(error("GMRES breakdown: nonfinite reorthogonalization"));
                    }
                    h_col[i] += corr;
                    w.axpy(-corr, v_i);
                }
            }

            let h_next = w.norm2();
            if !h_next.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi subdiagonal"));
            }
            h_col[j + 1] = h_next;
            if h_next > 0.0 {
                let mut v_next = w.clone();
                v_next.scale(1.0 / h_next);
                if !v_next.is_finite() {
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
            let hit_tol = est_res <= control.tol;
            let hit_happy = h_next == 0.0;
            let end_of_cycle = j + 1 == k_max;

            if hit_tol || hit_happy || end_of_cycle {
                let x_cand = update_gmres_solution(&h_cols, &g, &z_vecs, x, j + 1)?;
                let true_r = compute_true_residual(a, b, &x_cand, &mut ax_buf)?;
                let actual = true_r.norm2();
                if !actual.is_finite() {
                    return Err(error("GMRES breakdown: nonfinite true residual norm"));
                }
                *x = x_cand;
                if actual <= control.tol {
                    return Ok(SolverResult {
                        iterations: total_iters,
                        residual_norm: actual,
                    });
                }
                r = true_r;
                break;
            }
        }
    }

    let final_norm = r.norm2();
    Err(Error(format!(
        "GMRES did not converge after {} iterations (residual {})",
        control.max_iters, final_norm
    )))
}

/// Solve `A x = b` for a generally non-symmetric linear operator `A` using
/// right-preconditioned BiCGSTAB, starting from initial guess `x`.
pub fn solve_bicgstab<V, A, P>(
    a: &A,
    b: &V,
    x: &mut V,
    precond: &P,
    control: SolverControl,
) -> Result<SolverResult>
where
    V: VectorSpace,
    A: LinearOperator<V>,
    P: Preconditioner<V>,
{
    validate_solver_inputs(a, b, x, control)?;

    let mut ax_buf = b.zero_like();
    let mut r = compute_true_residual(a, b, x, &mut ax_buf)?;
    let init_norm = r.norm2();
    if !init_norm.is_finite() {
        return Err(error("nonfinite initial BiCGSTAB residual norm"));
    }
    if init_norm <= control.tol {
        return Ok(SolverResult {
            iterations: 0,
            residual_norm: init_norm,
        });
    }

    let mut r_hat = r.clone();
    let mut p = b.zero_like();
    let mut p_hat = b.zero_like();
    let mut s = b.zero_like();
    let mut s_hat = b.zero_like();
    let mut v = b.zero_like();
    let mut t = b.zero_like();
    let mut rho_prev = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut fresh_start = true;

    for iteration in 1..=control.max_iters {
        let rho = r_hat.dot(&r);
        if !rho.is_finite() || rho == 0.0 {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite rho"));
        }

        if fresh_start {
            p.clone_from(&r);
            fresh_start = false;
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            if !beta.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite beta"));
            }
            p.axpy(-omega, &v);
            p.scale(beta);
            p.axpy(1.0, &r);
            if !p.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite search direction"));
            }
        }

        precond.apply(&mut p_hat, &p)?;
        if !p_hat.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite preconditioned p"));
        }
        a.vmult(&mut v, &p_hat)?;
        let rv = r_hat.dot(&v);
        if !rv.is_finite() || rv == 0.0 {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite r_hat^T A p"));
        }
        alpha = rho / rv;
        if !alpha.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite alpha"));
        }

        s.clone_from(&r);
        s.axpy(-alpha, &v);
        if !s.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite half-step residual"));
        }
        let s_norm = s.norm2();
        if !s_norm.is_finite() {
            return Err(error(
                "BiCGSTAB breakdown: nonfinite half-step residual norm",
            ));
        }

        if s_norm <= control.tol {
            let mut x_cand = x.clone();
            x_cand.axpy(alpha, &p_hat);
            if !x_cand.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite half-step iterate"));
            }
            let true_r = compute_true_residual(a, b, &x_cand, &mut ax_buf)?;
            let actual = true_r.norm2();
            if !actual.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite true residual norm"));
            }
            if actual <= control.tol {
                *x = x_cand;
                return Ok(SolverResult {
                    iterations: iteration,
                    residual_norm: actual,
                });
            }
            *x = x_cand;
            r = true_r;
            r_hat.clone_from(&r);
            fresh_start = true;
            rho_prev = rho;
            continue;
        }

        precond.apply(&mut s_hat, &s)?;
        if !s_hat.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite preconditioned s"));
        }
        a.vmult(&mut t, &s_hat)?;
        let tt = t.dot(&t);
        let ts = t.dot(&s);
        if !tt.is_finite() || !ts.is_finite() || tt == 0.0 {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite t^T t"));
        }
        omega = ts / tt;
        if !omega.is_finite() || omega == 0.0 {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite omega"));
        }

        x.axpy(alpha, &p_hat);
        x.axpy(omega, &s_hat);
        if !x.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite solution iterate"));
        }
        r.clone_from(&s);
        r.axpy(-omega, &t);
        if !r.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite residual"));
        }
        let r_norm = r.norm2();
        if !r_norm.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite residual norm"));
        }

        if r_norm <= control.tol {
            let true_r = compute_true_residual(a, b, x, &mut ax_buf)?;
            let actual = true_r.norm2();
            if !actual.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite true residual norm"));
            }
            if actual <= control.tol {
                return Ok(SolverResult {
                    iterations: iteration,
                    residual_norm: actual,
                });
            }
            r = true_r;
            r_hat.clone_from(&r);
            fresh_start = true;
        }

        rho_prev = rho;
    }

    let true_r = compute_true_residual(a, b, x, &mut ax_buf)?;
    let actual = true_r.norm2();
    Err(Error(format!(
        "BiCGSTAB did not converge after {} iterations (residual {})",
        control.max_iters, actual
    )))
}
