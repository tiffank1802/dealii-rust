#![forbid(unsafe_code)]

use crate::v2::base::Scalar;
use crate::v2::parallel::par_map_indexed;
use crate::{Result, error};

/// Abstract vector space supporting inner products, norms, and linear
/// combinations required by Krylov subspace solvers, over scalar `T`.
pub trait VectorSpace<T: Scalar = f64>: Clone {
    /// Total number of scalar degrees of freedom.
    fn len(&self) -> usize;

    /// Returns `true` when the vector has zero degrees of freedom.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Euclidean inner product `self^T * other`.
    fn dot(&self, other: &Self) -> T;

    /// Euclidean (`l2`) norm `sqrt(self^T * self)`.
    fn norm2(&self) -> T {
        self.dot(self).sqrt()
    }

    /// In-place scaled vector addition: `self += alpha * x`.
    fn axpy(&mut self, alpha: T, x: &Self);

    /// In-place scalar multiplication: `self *= alpha`.
    fn scale(&mut self, alpha: T);

    /// Set all entries of `self` to zero.
    fn assign_zero(&mut self);

    /// Allocate a zero-initialized vector with the same structure and dimension as `self`.
    fn zero_like(&self) -> Self;

    /// Returns `true` if every scalar entry is finite (`!is_nan() && !is_infinite()`).
    fn is_finite(&self) -> bool;
}

macro_rules! impl_vector_space_for_vec {
    ($scalar:ty) => {
        impl VectorSpace<$scalar> for Vec<$scalar> {
            fn len(&self) -> usize {
                Vec::len(self)
            }

            fn dot(&self, other: &Self) -> $scalar {
                assert_eq!(self.len(), other.len(), "vector dimension mismatch in dot");
                self.iter().zip(other.iter()).map(|(a, b)| a * b).sum()
            }

            fn norm2(&self) -> $scalar {
                self.iter().fold(
                    <$scalar as Scalar>::zero(),
                    |acc, &x| <$scalar as Scalar>::hypot(acc, x),
                )
            }

            fn axpy(&mut self, alpha: $scalar, x: &Self) {
                assert_eq!(self.len(), x.len(), "vector dimension mismatch in axpy");
                for (dst, &src) in self.iter_mut().zip(x.iter()) {
                    *dst += alpha * src;
                }
            }

            fn scale(&mut self, alpha: $scalar) {
                for v in self.iter_mut() {
                    *v *= alpha;
                }
            }

            fn assign_zero(&mut self) {
                self.fill(<$scalar as Scalar>::zero());
            }

            fn zero_like(&self) -> Self {
                vec![<$scalar as Scalar>::zero(); self.len()]
            }

            fn is_finite(&self) -> bool {
                self.iter().all(|v| <$scalar as Scalar>::is_finite(*v))
            }
        }
    };
}

impl_vector_space_for_vec!(f64);
impl_vector_space_for_vec!(f32);

/// Block-partitioned vector storing contiguous `Vec<T>` components per block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockVector<T = f64> {
    /// Individual block storage vectors.
    pub blocks: Vec<Vec<T>>,
}

impl<T: Scalar> BlockVector<T> {
    /// Construct a block vector from explicit per-block vectors.
    pub fn new(blocks: Vec<Vec<T>>) -> Self {
        Self { blocks }
    }

    /// Construct a zero-initialized block vector with the given `block_sizes`.
    pub fn zeros(block_sizes: &[usize]) -> Self {
        let blocks = block_sizes.iter().map(|&n| vec![T::zero(); n]).collect();
        Self { blocks }
    }

    /// Partition a flat slice into blocks with the given `block_sizes`.
    ///
    /// Rejects size overflows and mismatches between `sum(block_sizes)` and `flat.len()`.
    pub fn from_flat(flat: &[T], block_sizes: &[usize]) -> Result<Self> {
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

    /// Concatenate all blocks into a single contiguous `Vec<T>`.
    pub fn to_flat(&self) -> Vec<T> {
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
    pub fn block(&self, i: usize) -> &[T] {
        &self.blocks[i]
    }

    /// Borrow block `i` as a mutable slice.
    pub fn block_mut(&mut self, i: usize) -> &mut [T] {
        &mut self.blocks[i]
    }
}

impl<T: Scalar> VectorSpace<T> for BlockVector<T> {
    fn len(&self) -> usize {
        self.blocks.iter().map(Vec::len).sum()
    }

    fn dot(&self, other: &Self) -> T {
        assert_eq!(
            self.blocks.len(),
            other.blocks.len(),
            "block vector count mismatch in dot"
        );
        for (a, b) in self.blocks.iter().zip(other.blocks.iter()) {
            assert_eq!(a.len(), b.len(), "block vector block size mismatch in dot");
        }
        // Each worker computes its own block's products; the reduction happens
        // serially in block and entry order, so the bit pattern is frozen.
        let terms = par_map_indexed(self.blocks.len(), |block| {
            self.blocks[block]
                .iter()
                .zip(other.blocks[block].iter())
                .map(|(&x, &y)| x * y)
                .collect::<Vec<T>>()
        });
        terms
            .into_iter()
            .flatten()
            .fold(T::zero(), |sum, term| sum + term)
    }

    fn norm2(&self) -> T {
        self.blocks
            .iter()
            .flat_map(|b| b.iter())
            .fold(T::zero(), |acc, &x| T::hypot(acc, x))
    }

    fn axpy(&mut self, alpha: T, x: &Self) {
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
        }
        let updated = par_map_indexed(self.blocks.len(), |block| {
            self.blocks[block]
                .iter()
                .zip(x.blocks[block].iter())
                .map(|(&dst, &src)| dst + alpha * src)
                .collect::<Vec<T>>()
        });
        for (dst_blk, new_blk) in self.blocks.iter_mut().zip(updated) {
            for (dst, new) in dst_blk.iter_mut().zip(new_blk) {
                *dst = new;
            }
        }
    }

    fn scale(&mut self, alpha: T) {
        let scaled = par_map_indexed(self.blocks.len(), |block| {
            self.blocks[block]
                .iter()
                .map(|&value| value * alpha)
                .collect::<Vec<T>>()
        });
        for (blk, new_blk) in self.blocks.iter_mut().zip(scaled) {
            for (value, new) in blk.iter_mut().zip(new_blk) {
                *value = new;
            }
        }
    }

    fn assign_zero(&mut self) {
        for blk in &mut self.blocks {
            blk.fill(T::zero());
        }
    }

    fn zero_like(&self) -> Self {
        Self {
            blocks: self
                .blocks
                .iter()
                .map(|b| vec![T::zero(); b.len()])
                .collect(),
        }
    }

    fn is_finite(&self) -> bool {
        self.blocks
            .iter()
            .all(|b| b.iter().all(|v| T::is_finite(*v)))
    }
}
