#![forbid(unsafe_code)]

use super::vector::{BlockVector, VectorSpace};
use crate::block_lac::BlockCsrMatrix;
use crate::v2::base::Scalar;
use crate::direct_solver::SkylineCholesky;
use crate::lac::{CsrMatrix, JacobiPreconditioner};
use crate::matrix_free::MatrixFreeLaplaceQuad;
use crate::matrix_free_hex::MatrixFreeLaplaceHex;
use crate::multigrid::QuadMultigridHierarchy;
use crate::multigrid_3d::GeometricMultigrid3d;
use crate::stokes_3d::Stokes3dSchurPreconditioner;
use std::marker::PhantomData;
use crate::{Result, error};

/// Abstract square linear operator `A: V -> V` acting on a [`VectorSpace`].
pub trait LinearOperator<V: VectorSpace<T>, T: Scalar = f64> {
    /// Dimension of the domain/codomain vector space.
    fn dim(&self) -> usize;

    /// Compute `dst = A * src`, overwriting `dst`.
    fn vmult(&self, dst: &mut V, src: &V) -> Result<()>;
}

/// Abstract preconditioner `M^{-1}: V -> V` acting on a [`VectorSpace`].
pub trait Preconditioner<V: VectorSpace<T>, T: Scalar = f64> {
    /// Apply `dst = M^{-1} * src`, overwriting `dst`.
    fn apply(&self, dst: &mut V, src: &V) -> Result<()>;
}

/// Identity preconditioner `M^{-1} = I`, valid for every supported scalar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IdentityPreconditioner;

impl<V, T> Preconditioner<V, T> for IdentityPreconditioner
where
    T: Scalar,
    V: VectorSpace<T>,
{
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

/// Block-diagonal preconditioner applying one per-block preconditioner over
/// scalar `T` to a [`BlockVector`] (`f64` by default).
#[derive(Debug, Clone)]
pub struct BlockDiagonalPreconditioner<P, T = f64> {
    /// Per-block preconditioners ordered to match `BlockVector::blocks`.
    pub blocks: Vec<P>,
    scalar: PhantomData<fn() -> T>,
}

impl<P, T> BlockDiagonalPreconditioner<P, T> {
    /// Construct a block-diagonal preconditioner from per-block preconditioners.
    pub fn new(blocks: Vec<P>) -> Self {
        Self {
            blocks,
            scalar: PhantomData,
        }
    }
}

impl<P, T> Preconditioner<BlockVector<T>, T> for BlockDiagonalPreconditioner<P, T>
where
    T: Scalar,
    Vec<T>: VectorSpace<T>,
    P: Preconditioner<Vec<T>, T>,
{
    fn apply(&self, dst: &mut BlockVector<T>, src: &BlockVector<T>) -> Result<()> {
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

impl LinearOperator<Vec<f64>, f64> for CsrMatrix {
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

impl LinearOperator<BlockVector<f64>, f64> for BlockCsrMatrix {
    fn dim(&self) -> usize {
        self.row_sizes().iter().sum()
    }

    fn vmult(&self, dst: &mut BlockVector<f64>, src: &BlockVector<f64>) -> Result<()> {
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

impl LinearOperator<Vec<f64>, f64> for MatrixFreeLaplaceQuad {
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

impl LinearOperator<Vec<f64>, f64> for MatrixFreeLaplaceHex {
    fn dim(&self) -> usize {
        self.n_dofs()
    }

    fn vmult(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        self.apply(src, dst)
    }
}

impl Preconditioner<Vec<f64>, f64> for JacobiPreconditioner {
    fn apply(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        if dst.len() != src.len() {
            return Err(error("Jacobi preconditioner vector dimension mismatch"));
        }
        let z = JacobiPreconditioner::apply(self, src)?;
        dst.copy_from_slice(&z);
        Ok(())
    }
}

impl Preconditioner<Vec<f64>, f64> for SkylineCholesky {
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

impl Preconditioner<Vec<f64>, f64> for QuadMultigridHierarchy {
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

impl Preconditioner<Vec<f64>, f64> for GeometricMultigrid3d {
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

impl Preconditioner<Vec<f64>, f64> for Stokes3dSchurPreconditioner {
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

impl Preconditioner<BlockVector<f64>, f64> for Stokes3dSchurPreconditioner {
    fn apply(&self, dst: &mut BlockVector<f64>, src: &BlockVector<f64>) -> Result<()> {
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
