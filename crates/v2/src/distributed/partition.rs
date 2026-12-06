#![forbid(unsafe_code)]

//! Cell partitioning of a [`FlatTriangulation`] across ranks.
//!
//! Active cells are ordered along a Morton space-filling curve through their
//! centres and then cut into contiguous rank chunks. Morton order keeps
//! spatially close cells in the same chunk, so a rank owns a compact region
//! rather than a scattered set.
//!
//! # Determinism
//!
//! Each centre coordinate is normalized by the bounding box of all cell
//! centres and quantized to [`MORTON_BITS`] bits, rounding to the nearest
//! level. The curve interleaves the bits axis by axis, most significant bit
//! first. Cells whose quantized centres are identical have the same key and
//! are ordered by ascending active-cell index; this is the documented
//! tie-break. The resulting order is independent of rank count, so every rank
//! computes the same partition from the same mesh.
//!
//! Chunks are balanced to within one cell: with `n` cells and `p` ranks, the
//! first `n % p` ranks own `n / p + 1` cells and the rest own `n / p`. Ranks
//! beyond the cell count own nothing.

use std::ops::Range;

use crate::base::Scalar;
use crate::grid::FlatTriangulation;
use crate::{Error, Result, error};

/// Number of bits per coordinate used by the Morton curve.
///
/// 21 bits give a finest resolution of about one part in two million per axis,
/// enough to separate the centres of any realistic mesh while keeping the key
/// small.
pub const MORTON_BITS: u32 = 21;

const _: () = assert!(MORTON_BITS < u64::BITS);

/// Assignment of every active cell to exactly one rank.
///
/// The partition is plain data: it can be cloned and shared by all ranks, and
/// every rank derives the same global numbering from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellPartition {
    n_ranks: usize,
    n_cells: usize,
    /// Active-cell indices in Morton order.
    order: Vec<usize>,
    /// Morton (global) id of each active-cell index.
    global_id: Vec<usize>,
    /// Owning rank of each Morton (global) id.
    owner: Vec<usize>,
    /// First global id of every rank; `n_ranks + 1` entries.
    offsets: Vec<usize>,
}

impl CellPartition {
    /// Partition the active cells of `tria` across `n_ranks` ranks.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `n_ranks` is zero or the mesh geometry cannot be
    /// read.
    pub fn from_triangulation<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
        tria: &FlatTriangulation<DIM, SPACEDIM, T>,
        n_ranks: usize,
    ) -> Result<Self> {
        if n_ranks == 0 {
            return Err(error("partitioning needs at least one rank"));
        }
        let n_cells = tria.n_active_cells();
        let centres = cell_centres(tria)?;
        let (min, max) = bounding_box(&centres);
        let mut keyed: Vec<(Vec<u64>, usize)> = centres
            .iter()
            .enumerate()
            .map(|(active, centre)| (morton_key(centre, &min, &max), active))
            .collect();
        // Identical keys keep ascending active-cell index: the documented
        // deterministic tie-break.
        keyed.sort_by(|left, right| left.0.cmp(&right.0).then(left.1.cmp(&right.1)));
        let order: Vec<usize> = keyed.into_iter().map(|(_, active)| active).collect();
        let mut global_id = vec![0usize; n_cells];
        for (global, &active) in order.iter().enumerate() {
            global_id[active] = global;
        }
        let offsets = rank_offsets(n_cells, n_ranks);
        let mut owner = vec![0usize; n_cells];
        for rank in 0..n_ranks {
            owner[offsets[rank]..offsets[rank + 1]].fill(rank);
        }
        Ok(Self {
            n_ranks,
            n_cells,
            order,
            global_id,
            owner,
            offsets,
        })
    }

    /// Number of ranks.
    pub fn n_ranks(&self) -> usize {
        self.n_ranks
    }

    /// Number of active cells.
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Morton global ids owned by `rank`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `rank` is out of range.
    pub fn rank_range(&self, rank: usize) -> Result<Range<usize>> {
        let start = self
            .offsets
            .get(rank)
            .copied()
            .ok_or_else(|| Error(format!("rank {rank} out of bounds")))?;
        let end = self
            .offsets
            .get(rank + 1)
            .copied()
            .ok_or_else(|| Error(format!("rank {rank} out of bounds")))?;
        Ok(start..end)
    }

    /// Active-cell indices owned by `rank`, in Morton order.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `rank` is out of range.
    pub fn rank_cells(&self, rank: usize) -> Result<&[usize]> {
        let range = self.rank_range(rank)?;
        Ok(&self.order[range])
    }

    /// Morton global id of an active-cell index.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the active-cell index is out of range.
    pub fn global_id(&self, active_index: usize) -> Result<usize> {
        self.global_id
            .get(active_index)
            .copied()
            .ok_or_else(|| Error(format!("active cell {active_index} out of bounds")))
    }

    /// Active-cell index of a Morton global id.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the global id is out of range.
    pub fn active_index(&self, global_id: usize) -> Result<usize> {
        self.order
            .get(global_id)
            .copied()
            .ok_or_else(|| Error(format!("global cell {global_id} out of bounds")))
    }

    /// Owning rank of an active-cell index.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the active-cell index is out of range.
    pub fn owner_of(&self, active_index: usize) -> Result<usize> {
        self.owner_of_global(self.global_id(active_index)?)
    }

    /// Owning rank of a Morton global id.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when the global id is out of range.
    pub fn owner_of_global(&self, global_id: usize) -> Result<usize> {
        self.owner
            .get(global_id)
            .copied()
            .ok_or_else(|| Error(format!("global cell {global_id} out of bounds")))
    }

    /// First global id of every rank, with one trailing entry equal to
    /// [`n_cells`](Self::n_cells).
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }
}

/// Balanced rank offsets: earlier ranks receive the remainder.
fn rank_offsets(n_cells: usize, n_ranks: usize) -> Vec<usize> {
    let base = n_cells / n_ranks;
    let remainder = n_cells % n_ranks;
    let mut offsets = Vec::with_capacity(n_ranks + 1);
    offsets.push(0);
    for rank in 0..n_ranks {
        offsets.push(offsets[rank] + base + usize::from(rank < remainder));
    }
    offsets
}

/// Centre of every active cell, in active-cell index order.
fn cell_centres<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    tria: &FlatTriangulation<DIM, SPACEDIM, T>,
) -> Result<Vec<[f64; DIM]>> {
    let mut centres = Vec::with_capacity(tria.n_active_cells());
    for id in tria.active_cell_ids() {
        let geometry = tria.cell_geometry_at(id)?;
        let mut centre = [0.0; DIM];
        for vertex in &geometry.vertices {
            for (axis, slot) in centre.iter_mut().enumerate() {
                *slot += vertex.0[axis].to_f64();
            }
        }
        let count = geometry.vertices.len() as f64;
        for slot in &mut centre {
            *slot /= count;
        }
        centres.push(centre);
    }
    Ok(centres)
}

/// Per-axis bounding box of the cell centres.
fn bounding_box<const DIM: usize>(centres: &[[f64; DIM]]) -> ([f64; DIM], [f64; DIM]) {
    let mut min = [f64::INFINITY; DIM];
    let mut max = [f64::NEG_INFINITY; DIM];
    for centre in centres {
        for axis in 0..DIM {
            min[axis] = min[axis].min(centre[axis]);
            max[axis] = max[axis].max(centre[axis]);
        }
    }
    (min, max)
}

/// Quantize one centre coordinate to a `MORTON_BITS`-bit level.
fn quantize(value: f64, min: f64, max: f64) -> u64 {
    // Cell centres are finite, so a non-positive span is the only degenerate
    // case (all centres share one coordinate).
    if max <= min {
        return 0;
    }
    let levels = (1u64 << MORTON_BITS) - 1;
    let t = ((value - min) / (max - min)).clamp(0.0, 1.0);
    (t * levels as f64).round() as u64
}

/// Morton key of one centre: axis bits interleaved, most significant first.
///
/// The key is a fixed-length big-endian word vector, so ordinary
/// lexicographic comparison orders cells along the curve.
fn morton_key<const DIM: usize>(
    centre: &[f64; DIM],
    min: &[f64; DIM],
    max: &[f64; DIM],
) -> Vec<u64> {
    let quantized: Vec<u64> = (0..DIM)
        .map(|axis| quantize(centre[axis], min[axis], max[axis]))
        .collect();
    let total_bits = DIM * MORTON_BITS as usize;
    let mut key = vec![0u64; total_bits.div_ceil(64)];
    let mut position = 0usize;
    for bit in (0..MORTON_BITS).rev() {
        for &coordinate in &quantized {
            let word = position / 64;
            let offset = 63 - position % 64;
            key[word] |= ((coordinate >> bit) & 1) << offset;
            position += 1;
        }
    }
    key
}
