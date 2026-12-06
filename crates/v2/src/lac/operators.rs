#![forbid(unsafe_code)]

use super::sparse::SparseMatrix;
use super::vector::{BlockVector, VectorSpace};
use crate::base::Scalar;
use crate::{Result, error};
use std::marker::PhantomData;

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

impl LinearOperator<Vec<f64>, f64> for SparseMatrix {
    fn dim(&self) -> usize {
        self.rows()
    }

    fn vmult(&self, dst: &mut Vec<f64>, src: &Vec<f64>) -> Result<()> {
        if self.rows() != self.cols() {
            return Err(error("sparse linear operator requires a square matrix"));
        }
        let n = self.rows();
        if src.len() != n || dst.len() != n {
            return Err(error("sparse matrix/vector dimension mismatch"));
        }
        if !src.is_finite() {
            return Err(error("sparse operator input vector must be finite"));
        }
        for (row, output) in dst.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (col, val) in self.row_entries(row) {
                sum += val * src[col];
            }
            if !sum.is_finite() {
                return Err(error("nonfinite sparse matrix/vector product"));
            }
            *output = sum;
        }
        Ok(())
    }
}
