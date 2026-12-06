#![forbid(unsafe_code)]

//! Distributed vectors with an owned local range and ghost entries.
//!
//! A [`DistributedVector`] stores the entries this rank owns as a contiguous
//! global range plus a value for every ghost index. Ghost values are filled by
//! [`compress`](DistributedVector::compress), which all-gathers the owned
//! values through the [`Communicator`] and copies each ghost entry from its
//! owner. The type implements [`VectorSpace`], so global inner products and
//! norms reduce over ranks while `axpy`, `scale`, and the other local
//! operations update owned and ghost entries alike.
//!
//! Global numbering is the Morton numbering of
//! [`CellPartition`](crate::distributed::CellPartition): rank `r` owns
//! `[offsets[r], offsets[r + 1])`, which makes the gathered buffers line up
//! with the global index space. Reductions are carried in `f64` (the
//! communicator's reduction type) and converted back to `T`, so `f32` vectors
//! keep `f64` accumulation accuracy in `dot` and `norm`.

use std::ops::Range;

use crate::base::Scalar;
use crate::lac::VectorSpace;
use crate::{Error, Result, error};

use super::communicator::{Communicator, MemoryCommunicator};
use super::partition::CellPartition;

/// Index sets of a distributed vector: owned range, ghost indices, and rank
/// offsets.
///
/// The layout is validated once at construction and then shared by every
/// vector of the same space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorLayout {
    n_global: usize,
    owned: Range<usize>,
    ghost_indices: Vec<usize>,
    rank_offsets: Vec<usize>,
}

impl VectorLayout {
    /// Build and validate a layout.
    ///
    /// `rank_offsets` is the global block boundary of every rank (`n_ranks + 1`
    /// non-decreasing entries from zero to `n_global`); `owned` must be exactly
    /// one rank block, and `ghost_indices` must be strictly ascending indices
    /// outside `owned`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] for empty or inconsistent rank offsets, an owned range
    /// that is not a rank block, or unsorted, duplicated, out-of-range, or
    /// owned ghost indices.
    pub fn new(
        n_global: usize,
        owned: Range<usize>,
        ghost_indices: Vec<usize>,
        rank_offsets: Vec<usize>,
    ) -> Result<Self> {
        if rank_offsets.len() < 2 {
            return Err(error("vector layout needs at least one rank"));
        }
        if rank_offsets[0] != 0 {
            return Err(error("rank offsets must start at zero"));
        }
        if rank_offsets.last() != Some(&n_global) {
            return Err(error("rank offsets must end at the global size"));
        }
        if rank_offsets.windows(2).any(|window| window[0] > window[1]) {
            return Err(error("rank offsets must be non-decreasing"));
        }
        if owned.start > owned.end || owned.end > n_global {
            return Err(error("owned range out of bounds"));
        }
        let is_rank_block = rank_offsets
            .windows(2)
            .any(|window| window[0] == owned.start && window[1] == owned.end);
        if !is_rank_block {
            return Err(error("owned range must be exactly one rank block"));
        }
        if ghost_indices
            .windows(2)
            .any(|window| window[0] >= window[1])
        {
            return Err(error("ghost indices must be strictly ascending"));
        }
        if ghost_indices.iter().any(|&ghost| ghost >= n_global) {
            return Err(error("ghost index out of bounds"));
        }
        if ghost_indices.iter().any(|ghost| owned.contains(ghost)) {
            return Err(error("ghost index must lie outside the owned range"));
        }
        Ok(Self {
            n_global,
            owned,
            ghost_indices,
            rank_offsets,
        })
    }

    /// Layout of the vector space on the cells of `partition` without ghosts.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `rank` is out of range.
    pub fn from_partition(partition: &CellPartition, rank: usize) -> Result<Self> {
        Self::new(
            partition.n_cells(),
            partition.rank_range(rank)?,
            Vec::new(),
            partition.offsets().to_vec(),
        )
    }

    /// Total number of global entries.
    pub fn n_global(&self) -> usize {
        self.n_global
    }

    /// Contiguous global range owned by this rank.
    pub fn owned_range(&self) -> Range<usize> {
        self.owned.clone()
    }

    /// Number of owned entries.
    pub fn owned_len(&self) -> usize {
        self.owned.end - self.owned.start
    }

    /// Ghost indices, strictly ascending and outside the owned range.
    pub fn ghost_indices(&self) -> &[usize] {
        &self.ghost_indices
    }

    /// Rank block boundaries (`n_ranks + 1` entries).
    pub fn rank_offsets(&self) -> &[usize] {
        &self.rank_offsets
    }

    /// Number of local entries: owned followed by ghosts.
    pub fn local_len(&self) -> usize {
        self.owned_len() + self.ghost_indices.len()
    }

    /// Global index of a local slot, or `None` when `local` is out of range.
    pub fn local_global_index(&self, local: usize) -> Option<usize> {
        if local < self.owned_len() {
            Some(self.owned.start + local)
        } else {
            self.ghost_indices.get(local - self.owned_len()).copied()
        }
    }

    /// Owning rank of a global index.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `global` is out of range.
    pub fn owner_rank(&self, global: usize) -> Result<usize> {
        if global >= self.n_global {
            return Err(Error(format!("global index {global} out of bounds")));
        }
        let index = self
            .rank_offsets
            .partition_point(|&offset| offset <= global);
        Ok(index - 1)
    }
}

/// A distributed vector with owned entries and ghost values.
///
/// The communicator is stored in the vector so the type can implement
/// [`VectorSpace`], whose `dot` has no communicator argument.
#[derive(Clone)]
pub struct DistributedVector<C: Communicator = MemoryCommunicator, T: Scalar = f64> {
    comm: C,
    layout: VectorLayout,
    owned: Vec<T>,
    ghosts: Vec<T>,
}

impl<C: Communicator, T: Scalar> DistributedVector<C, T> {
    /// Zero-initialized vector over `layout`.
    pub fn new(comm: C, layout: VectorLayout) -> Self {
        let owned = vec![T::zero(); layout.owned_len()];
        let ghosts = vec![T::zero(); layout.ghost_indices().len()];
        Self {
            comm,
            layout,
            owned,
            ghosts,
        }
    }

    /// Index sets of the vector.
    pub fn layout(&self) -> &VectorLayout {
        &self.layout
    }

    /// Communicator of the vector.
    pub fn communicator(&self) -> &C {
        &self.comm
    }

    /// Total number of global entries.
    pub fn n_global(&self) -> usize {
        self.layout.n_global()
    }

    /// Contiguous global range owned by this rank.
    pub fn owned_range(&self) -> Range<usize> {
        self.layout.owned_range()
    }

    /// Owned entries in ascending global order.
    pub fn owned(&self) -> &[T] {
        &self.owned
    }

    /// Mutable owned entries.
    pub fn owned_mut(&mut self) -> &mut [T] {
        &mut self.owned
    }

    /// Ghost indices, strictly ascending.
    pub fn ghost_indices(&self) -> &[usize] {
        self.layout.ghost_indices()
    }

    /// Ghost values, parallel to [`ghost_indices`](Self::ghost_indices).
    pub fn ghost_values(&self) -> &[T] {
        &self.ghosts
    }

    /// Number of local entries: owned followed by ghosts.
    pub fn local_len(&self) -> usize {
        self.layout.local_len()
    }

    /// Value of a local slot (owned entries first, then ghosts).
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `local` is out of range.
    pub fn local_element(&self, local: usize) -> Result<T> {
        if local < self.owned.len() {
            return Ok(self.owned[local]);
        }
        self.ghosts
            .get(local - self.owned.len())
            .copied()
            .ok_or_else(|| Error(format!("local index {local} out of bounds")))
    }

    /// Mutable value of a local slot (owned entries first, then ghosts).
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `local` is out of range.
    pub fn local_element_mut(&mut self, local: usize) -> Result<&mut T> {
        if local < self.owned.len() {
            return Ok(&mut self.owned[local]);
        }
        let ghost = local - self.owned.len();
        self.ghosts
            .get_mut(ghost)
            .ok_or_else(|| Error(format!("local index {local} out of bounds")))
    }

    /// Set the ghost value stored for `global_index`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `global_index` is not a ghost of this vector.
    pub fn set_ghost(&mut self, global_index: usize, value: T) -> Result<()> {
        let position = self
            .layout
            .ghost_indices()
            .binary_search(&global_index)
            .map_err(|_| Error(format!("global index {global_index} is not a ghost")))?;
        self.ghosts[position] = value;
        Ok(())
    }

    /// Ghost value stored for `global_index`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `global_index` is not a ghost of this vector.
    pub fn ghost_value(&self, global_index: usize) -> Result<T> {
        let position = self
            .layout
            .ghost_indices()
            .binary_search(&global_index)
            .map_err(|_| Error(format!("global index {global_index} is not a ghost")))?;
        Ok(self.ghosts[position])
    }

    /// Fill every ghost value from its owner through one all-gather.
    ///
    /// Owned values are gathered in rank order; each ghost entry is read from
    /// the buffer of the rank that owns its global index.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when a gathered buffer does not match the layout.
    pub fn compress(&mut self) -> Result<()> {
        let owned: Vec<f64> = self.owned.iter().map(|&value| value.to_f64()).collect();
        let gathered = self.comm.all_gather(&owned);
        let offsets = self.layout.rank_offsets();
        if gathered.len() != offsets.len() - 1 {
            return Err(error("all-gather returned the wrong number of buffers"));
        }
        for (rank, buffer) in gathered.iter().enumerate() {
            if buffer.len() != offsets[rank + 1] - offsets[rank] {
                return Err(error("all-gather buffer does not match the rank offsets"));
            }
        }
        for (slot, &global) in self.ghosts.iter_mut().zip(self.layout.ghost_indices()) {
            let owner = self.layout.owner_rank(global)?;
            let position = global - offsets[owner];
            *slot = T::from_f64(gathered[owner][position]);
        }
        Ok(())
    }

    /// Euclidean norm `sqrt(self^T * self)` with a global reduction.
    pub fn norm(&self) -> T {
        <Self as VectorSpace<T>>::norm2(self)
    }
}

impl<C: Communicator, T: Scalar> VectorSpace<T> for DistributedVector<C, T> {
    fn len(&self) -> usize {
        self.layout.n_global()
    }

    fn dot(&self, other: &Self) -> T {
        assert_eq!(
            self.layout, other.layout,
            "distributed vector layout mismatch in dot"
        );
        // Ghost entries duplicate values owned by another rank, so only the
        // owned entries enter the local product; the global sum counts every
        // entry exactly once.
        let local = self
            .owned
            .iter()
            .zip(other.owned.iter())
            .map(|(&left, &right)| left.to_f64() * right.to_f64())
            .sum::<f64>();
        T::from_f64(self.comm.sum(local))
    }

    fn norm2(&self) -> T {
        self.dot(self).sqrt()
    }

    fn axpy(&mut self, alpha: T, x: &Self) {
        assert_eq!(
            self.layout, x.layout,
            "distributed vector layout mismatch in axpy"
        );
        for (destination, &source) in self.owned.iter_mut().zip(x.owned.iter()) {
            *destination += alpha * source;
        }
        for (destination, &source) in self.ghosts.iter_mut().zip(x.ghosts.iter()) {
            *destination += alpha * source;
        }
    }

    fn scale(&mut self, alpha: T) {
        for value in self.owned.iter_mut().chain(self.ghosts.iter_mut()) {
            *value *= alpha;
        }
    }

    fn assign_zero(&mut self) {
        self.owned.fill(T::zero());
        self.ghosts.fill(T::zero());
    }

    fn zero_like(&self) -> Self {
        Self {
            comm: self.comm.clone(),
            layout: self.layout.clone(),
            owned: vec![T::zero(); self.owned.len()],
            ghosts: vec![T::zero(); self.ghosts.len()],
        }
    }

    fn is_finite(&self) -> bool {
        self.owned
            .iter()
            .chain(self.ghosts.iter())
            .all(|&value| value.is_finite())
    }
}
