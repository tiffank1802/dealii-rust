#![forbid(unsafe_code)]

//! One rank's view of a partitioned [`FlatTriangulation`].
//!
//! A [`DistributedTriangulation`] stores the active cells owned by this rank
//! plus one ghost layer: every off-rank active cell sharing a face with an
//! owned cell. Hanging interfaces are crossed in both directions through
//! [`FlatTriangulation::cell_neighbor_ids`], so a coarse cell sees its fine
//! neighbours and a fine cell sees the coarse neighbour above its subface.
//!
//! Cells are numbered globally along the Morton curve of the owning
//! [`CellPartition`], which makes every rank's owned cells a contiguous global
//! range `[offset, offset + n_owned)`. That is the numbering used by
//! [`DistributedVector`](crate::distributed::DistributedVector).
//!
//! The ghost layer mirrors deal.II's locally owned and ghost cells; cells
//! owned by other ranks and not adjacent to a local cell are simply absent
//! (deal.II calls them artificial).

use std::collections::{BTreeMap, BTreeSet};

use crate::grid::{CellId, FlatTriangulation};
use crate::{Error, Result, error};

use super::communicator::{Communicator, MemoryCommunicator};
use super::partition::CellPartition;
use super::vector::VectorLayout;

/// The cells of one rank: owned cells plus one ghost layer of face
/// neighbours.
///
/// # Local numbering
///
/// The local range concatenates owned cells (in Morton order, i.e. ascending
/// global id) followed by ghost cells in ascending active-cell index order.
/// Use [`local_index`](Self::local_index) and
/// [`local_global_id`](Self::local_global_id) to convert between local slots
/// and Morton global ids.
pub struct DistributedTriangulation<
    'a,
    const DIM: usize,
    const SPACEDIM: usize = DIM,
    T = f64,
    C: Communicator = MemoryCommunicator,
> {
    tria: &'a FlatTriangulation<DIM, SPACEDIM, T>,
    comm: C,
    partition: CellPartition,
    /// Active-cell indices owned by this rank, in Morton order.
    owned: Vec<usize>,
    /// Active-cell indices of the ghost layer, ascending.
    ghosts: Vec<usize>,
    /// Morton global id of every local slot.
    local_to_global: Vec<usize>,
    /// Reverse of `local_to_global`.
    global_to_local: BTreeMap<usize, usize>,
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T, C: Communicator>
    DistributedTriangulation<'a, DIM, SPACEDIM, T, C>
{
    /// Build the rank view from an existing partition.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the partition does not describe this
    /// triangulation or this communicator, or when a cell neighbour cannot be
    /// read.
    pub fn new(
        tria: &'a FlatTriangulation<DIM, SPACEDIM, T>,
        comm: C,
        partition: CellPartition,
    ) -> Result<Self> {
        if partition.n_cells() != tria.n_active_cells() {
            return Err(error("partition does not match the triangulation"));
        }
        if partition.n_ranks() != comm.size() {
            return Err(error(
                "partition and communicator have different rank counts",
            ));
        }
        let rank = comm.rank();
        let owned = partition.rank_cells(rank)?.to_vec();
        let owned_set: BTreeSet<usize> = owned.iter().copied().collect();
        let mut ghosts = BTreeSet::new();
        for &active in &owned {
            let id = CellId::from_index(active);
            for local_face in 0..2 * DIM {
                for neighbour in tria.cell_neighbor_ids(id, local_face)? {
                    let neighbour = neighbour.index();
                    if !owned_set.contains(&neighbour) {
                        ghosts.insert(neighbour);
                    }
                }
            }
        }
        let ghosts: Vec<usize> = ghosts.into_iter().collect();
        let mut local_to_global = Vec::with_capacity(owned.len() + ghosts.len());
        for &active in owned.iter().chain(ghosts.iter()) {
            local_to_global.push(partition.global_id(active)?);
        }
        let global_to_local = local_to_global
            .iter()
            .enumerate()
            .map(|(local, &global)| (global, local))
            .collect();
        Ok(Self {
            tria,
            comm,
            partition,
            owned,
            ghosts,
            local_to_global,
            global_to_local,
        })
    }
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T: crate::base::Scalar, C: Communicator>
    DistributedTriangulation<'a, DIM, SPACEDIM, T, C>
{
    /// Partition `tria` across the ranks of `comm` and build this rank's view.
    ///
    /// Every rank runs the same deterministic partitioner, so all ranks agree
    /// on the global numbering without communication.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when partitioning or the view construction fails.
    pub fn from_triangulation(
        tria: &'a FlatTriangulation<DIM, SPACEDIM, T>,
        comm: C,
    ) -> Result<Self> {
        let partition = CellPartition::from_triangulation(tria, comm.size())?;
        Self::new(tria, comm, partition)
    }
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T, C: Communicator>
    DistributedTriangulation<'a, DIM, SPACEDIM, T, C>
{
    /// Underlying triangulation.
    pub fn tria(&self) -> &'a FlatTriangulation<DIM, SPACEDIM, T> {
        self.tria
    }

    /// Communicator of this rank.
    pub fn communicator(&self) -> &C {
        &self.comm
    }

    /// Shared global partition.
    pub fn partition(&self) -> &CellPartition {
        &self.partition
    }

    /// Rank of this view.
    pub fn rank(&self) -> usize {
        self.comm.rank()
    }

    /// Number of ranks.
    pub fn n_ranks(&self) -> usize {
        self.comm.size()
    }

    /// Number of locally owned active cells.
    pub fn n_owned(&self) -> usize {
        self.owned.len()
    }

    /// Number of ghost active cells.
    pub fn n_ghosts(&self) -> usize {
        self.ghosts.len()
    }

    /// Number of local slots (owned followed by ghosts).
    pub fn n_local(&self) -> usize {
        self.owned.len() + self.ghosts.len()
    }

    /// Active-cell indices owned by this rank, in Morton order.
    pub fn owned_cells(&self) -> &[usize] {
        &self.owned
    }

    /// Active-cell indices of the ghost layer, ascending.
    pub fn ghost_cells(&self) -> &[usize] {
        &self.ghosts
    }

    /// Morton global id of every local slot.
    pub fn local_global_ids(&self) -> &[usize] {
        &self.local_to_global
    }

    /// Owning rank of an active cell.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the active-cell index is out of range.
    pub fn owner_of(&self, active_index: usize) -> Result<usize> {
        self.partition.owner_of(active_index)
    }

    /// Whether an active cell is owned by this rank.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the active-cell index is out of range.
    pub fn is_owned(&self, active_index: usize) -> Result<bool> {
        Ok(self.owner_of(active_index)? == self.rank())
    }

    /// Whether an active cell is a ghost of this rank.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the active-cell index is out of range.
    pub fn is_ghost(&self, active_index: usize) -> Result<bool> {
        if self.owner_of(active_index)? == self.rank() {
            return Ok(false);
        }
        Ok(self.local_index(active_index).is_some())
    }

    /// Local slot of an active cell, or `None` when it is neither owned nor a
    /// ghost of this rank.
    pub fn local_index(&self, active_index: usize) -> Option<usize> {
        let global = self.partition.global_id(active_index).ok()?;
        self.global_to_local.get(&global).copied()
    }

    /// Morton global id of a local slot.
    pub fn local_global_id(&self, local: usize) -> Option<usize> {
        self.local_to_global.get(local).copied()
    }

    /// Layout of a distributed vector on the cells of this view.
    ///
    /// The owned range is this rank's contiguous global block; ghost indices
    /// are the Morton ids of the ghost cells, sorted ascending.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the partition no longer matches the view.
    pub fn vector_layout(&self) -> Result<VectorLayout> {
        let mut ghost_indices: Vec<usize> = self
            .ghosts
            .iter()
            .map(|&active| self.partition.global_id(active))
            .collect::<Result<_>>()?;
        ghost_indices.sort_unstable();
        VectorLayout::new(
            self.partition.n_cells(),
            self.partition.rank_range(self.rank())?,
            ghost_indices,
            self.partition.offsets().to_vec(),
        )
    }

    /// Exchange owned cell values and return the ghost values in
    /// [`ghost_cells`](Self::ghost_cells) order.
    ///
    /// Every rank contributes its owned values in Morton order. The
    /// implementation performs one all-gather and then reads each ghost value
    /// from its owner's buffer; a production MPI backend would replace this
    /// with point-to-point neighbour exchange, but the observable result is
    /// the same.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `owned_values` does not have one entry per owned
    /// cell or a gathered buffer does not match the partition.
    pub fn ghost_exchange(&self, owned_values: &[f64]) -> Result<Vec<f64>> {
        if owned_values.len() != self.owned.len() {
            return Err(error("owned value count does not match owned cells"));
        }
        let gathered = self.comm.all_gather(owned_values);
        if gathered.len() != self.comm.size() {
            return Err(error("all-gather returned the wrong number of buffers"));
        }
        for (rank, buffer) in gathered.iter().enumerate() {
            if buffer.len() != self.partition.rank_range(rank)?.len() {
                return Err(error("all-gather buffer does not match the partition"));
            }
        }
        let mut ghost_values = Vec::with_capacity(self.ghosts.len());
        for &active in &self.ghosts {
            let global = self.partition.global_id(active)?;
            let owner = self.partition.owner_of_global(global)?;
            let offset = self.partition.rank_range(owner)?.start;
            let value = gathered[owner]
                .get(global - offset)
                .copied()
                .ok_or_else(|| {
                    Error(format!(
                        "ghost cell {active} has no value in its owner buffer"
                    ))
                })?;
            ghost_values.push(value);
        }
        Ok(ghost_values)
    }
}
