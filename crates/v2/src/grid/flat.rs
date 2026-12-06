#![forbid(unsafe_code)]

//! Concrete owning triangulation over hypercube cells (`v2::grid`).
//!
//! [`FlatTriangulation`] stores vertices, a flat cell hierarchy, and the faces
//! of the current active mesh. It complements the read-only [`Triangulation`]
//! trait with a minimal lifecycle: uniform and adaptive local refinement,
//! parent/child relations, face adjacency, and per-entity ids.
//!
//! # Conventions
//!
//! - Storage keeps a cell vertex at its `DIM`-bit hypercube index: bit `k` is
//!   `0` at the lower end and `1` at the upper end of axis `k`. Public
//!   accessors return the canonical local order described in
//!   [`crate::grid`] instead; the `local_*` helpers convert between the two.
//! - Isotropic refinement produces `2^DIM` children numbered like deal.II:
//!   child `c` is anchored at parent vertex `c`, and child `c`'s local vertex
//!   `v` sits at reference coordinate `(bit_k(c) + bit_k(v)) / 2` on axis `k`.
//! - Cells must form a conforming complex: every face is shared by at most two
//!   cells. Overlapping cells that do not share all their vertices are not
//!   detected.
//! - Local refinement keeps the mesh one-irregular in the deal.II sense: two
//!   active cells sharing part of a face never differ by more than one
//!   refinement level, so a line or face carries at most one hanging vertex per
//!   level. A coarse face keeps its own record while finer subfaces hang below
//!   it; the two sides are linked through [`FlatTriangulation::face_subface_ids`]
//!   and [`FlatTriangulation::face_superface_id`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

use crate::base::{Point, Scalar};
use crate::grid::{CellGeometry, FaceGeometry, Triangulation};
use crate::{Error, Result, error};

use super::ids::{CellId, FaceId, VertexId};
use super::ordering::{local_edge_vertices, local_face_storage_index, local_vertex_to_storage};

/// Owning, dimension-independent triangulation of hypercube cells with scalar
/// `T` (`f64` by default).
///
/// Vertices live in `SPACEDIM` ambient dimensions while cells, faces, and
/// refinement stay purely topological in `DIM` dimensions; `SPACEDIM = DIM` by
/// default. Vertex and cell storage is append-only, so [`VertexId`] and
/// [`CellId`] stay valid across refinement; [`FaceId`] is rebuilt by every
/// refinement. See [`VertexId`], [`CellId`], and [`FaceId`] for the exact
/// validity rules.
///
/// Construction validates the mesh and returns [`Err`] for malformed input.
/// [`refine_uniformly`](Self::refine_uniformly) refines every active cell and
/// keeps the mesh conforming; [`refine_cells`](Self::refine_cells) refines a
/// subset and keeps it one-irregular, producing hanging interfaces.
#[derive(Debug, Clone)]
pub struct FlatTriangulation<const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    vertices: Vec<Point<SPACEDIM, T>>,
    cells: Vec<CellRecord>,
    faces: Vec<FaceRecord>,
    active_cells: Vec<CellId>,
    cell_faces: Vec<Vec<FaceId>>,
    n_levels: usize,
    /// Lattice points already created by refinement, keyed by the sorted
    /// global ids of the vertices they average. Persisting this map lets a
    /// later refinement reuse a midpoint created by an earlier neighbor.
    vertex_lattice: BTreeMap<Vec<usize>, usize>,
}

/// One cell of the hierarchy: active while `children` is empty.
#[derive(Debug, Clone)]
struct CellRecord {
    level: usize,
    vertices: Vec<usize>,
    parent: Option<CellId>,
    children: Vec<CellId>,
    material_id: u32,
    subdomain_id: u32,
}

/// One codimension-1 face of the active mesh.
#[derive(Debug, Clone)]
struct FaceRecord {
    /// Global vertex ids in ascending order (canonical identity).
    vertices: Vec<usize>,
    /// Adjacent active cells that have this exact face: one for a boundary or
    /// hanging face, two otherwise.
    cells: Vec<CellId>,
    boundary_id: u32,
    /// Coarser face this record hangs below, set only for a hanging subface.
    superface: Option<FaceId>,
    /// Finer subfaces adjacent to exactly one active cell, in deterministic
    /// order. Empty when the face is not split or every subface is matched.
    subfaces: Vec<FaceId>,
    /// Whether finer faces exist in the hierarchy, matched or hanging.
    has_children: bool,
}

impl FaceRecord {
    /// A face is on the boundary when exactly one active cell touches it and
    /// neither a coarser nor a finer face continues the interface.
    fn is_boundary(&self) -> bool {
        self.cells.len() == 1 && !self.has_children && self.superface.is_none()
    }
}

/// Fully computed result of one refinement, applied only on success.
struct Refinement<const SPACEDIM: usize, T> {
    vertices: Vec<Point<SPACEDIM, T>>,
    lattice: Vec<(Vec<usize>, usize)>,
    cells: Vec<CellRecord>,
    active_cells: Vec<CellId>,
    parent_children: Vec<(CellId, Vec<CellId>)>,
    faces: Vec<FaceRecord>,
    cell_faces: Vec<Vec<FaceId>>,
    n_levels: usize,
    refined: Vec<CellId>,
}

impl<const DIM: usize, const SPACEDIM: usize, T> FlatTriangulation<DIM, SPACEDIM, T> {
    /// Total number of vertices.
    pub fn n_vertices(&self) -> usize {
        self.vertices.len()
    }

    /// Total number of cells, active and inactive.
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Number of active (leaf) cells.
    pub fn n_active_cells(&self) -> usize {
        self.active_cells.len()
    }

    /// Number of faces of the active mesh (interior faces counted once).
    pub fn n_faces(&self) -> usize {
        self.faces.len()
    }

    /// Number of refinement levels, i.e. one plus the maximum cell level.
    pub fn n_levels(&self) -> usize {
        self.n_levels
    }

    /// Id of vertex `id`, or an error when it is out of range.
    pub fn vertex_point(&self, id: VertexId) -> Result<&Point<SPACEDIM, T>> {
        self.vertices
            .get(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    /// Iterator over the ids of all active cells in deterministic order.
    pub fn active_cell_ids(&self) -> ActiveCellIds<'_> {
        ActiveCellIds {
            inner: self.active_cells.iter(),
        }
    }

    /// Iterator over every cell id, active or not, in storage order.
    pub fn cell_ids(&self) -> CellIds {
        CellIds {
            range: 0..self.cells.len(),
        }
    }

    /// Iterator over the ids of all cells on `level` (empty for unknown levels).
    pub fn cells_on_level(&self, level: usize) -> impl Iterator<Item = CellId> + '_ {
        self.cell_ids().filter(move |&id| {
            self.cells
                .get(id.index())
                .map(|cell| cell.level == level)
                .unwrap_or(false)
        })
    }

    /// Iterator over every face id of the active mesh.
    pub fn face_ids(&self) -> FaceIds<'_> {
        FaceIds {
            faces: &self.faces,
            next: 0,
            boundary_only: false,
        }
    }

    /// Iterator over the face ids adjacent to exactly one active cell.
    pub fn boundary_face_ids(&self) -> FaceIds<'_> {
        FaceIds {
            faces: &self.faces,
            next: 0,
            boundary_only: true,
        }
    }

    /// Refinement level of `id` (`0` for a coarse cell).
    pub fn cell_level(&self, id: CellId) -> Result<usize> {
        Ok(self.cell(id)?.level)
    }

    /// Global vertex ids of `id` in canonical local order (`2^DIM` entries).
    ///
    /// The canonical order is documented in [`crate::grid`]. Storage keeps
    /// hypercube bit order; use [`local_vertex_to_storage`] to convert.
    pub fn cell_vertex_ids(&self, id: CellId) -> Result<Vec<usize>> {
        let record = self.cell(id)?;
        Ok((0..record.vertices.len())
            .map(|local| record.vertices[local_vertex_to_storage::<DIM>(local)])
            .collect())
    }

    /// Whether `id` has no children, i.e. is a leaf of the hierarchy.
    pub fn cell_is_active(&self, id: CellId) -> Result<bool> {
        Ok(self.cell(id)?.children.is_empty())
    }

    /// Parent of `id`, or `None` for a coarse cell.
    pub fn cell_parent(&self, id: CellId) -> Result<Option<CellId>> {
        Ok(self.cell(id)?.parent)
    }

    /// Children of `id` (`2^DIM` entries after refinement, empty while active).
    pub fn cell_children(&self, id: CellId) -> Result<&[CellId]> {
        Ok(&self.cell(id)?.children)
    }

    /// Faces of active cell `id` in canonical local face order (`2 * DIM`
    /// entries). See [`crate::grid`] for the ordering.
    pub fn cell_face_ids(&self, id: CellId) -> Result<&[FaceId]> {
        if !self.cell_is_active(id)? {
            return Err(Error(format!("{id} is not active")));
        }
        self.cell_faces
            .get(id.index())
            .map(Vec::as_slice)
            .ok_or_else(|| Error(format!("{id} has no face storage")))
    }

    /// Face of active cell `id` at `local_face` (`0..2 * DIM`).
    pub fn cell_face_id(&self, id: CellId, local_face: usize) -> Result<FaceId> {
        self.cell_face_ids(id)?
            .get(local_face)
            .copied()
            .ok_or_else(|| {
                Error(format!(
                    "local face index {local_face} out of bounds for {id}"
                ))
            })
    }

    /// Material id of `id` (inherited by children on refinement).
    pub fn material_id(&self, id: CellId) -> Result<u32> {
        Ok(self.cell(id)?.material_id)
    }

    /// Set the material id of `id`.
    pub fn set_material_id(&mut self, id: CellId, value: u32) -> Result<()> {
        self.cell_mut(id)?.material_id = value;
        Ok(())
    }

    /// Subdomain id of `id` (inherited by children on refinement).
    pub fn subdomain_id(&self, id: CellId) -> Result<u32> {
        Ok(self.cell(id)?.subdomain_id)
    }

    /// Set the subdomain id of `id`.
    pub fn set_subdomain_id(&mut self, id: CellId, value: u32) -> Result<()> {
        self.cell_mut(id)?.subdomain_id = value;
        Ok(())
    }

    /// Global vertex ids of face `id` in ascending order.
    pub fn face_vertex_ids(&self, id: FaceId) -> Result<&[usize]> {
        Ok(&self.face(id)?.vertices)
    }

    /// Active cells that have face `id` exactly (one for a boundary or
    /// hanging face).
    ///
    /// Use [`face_neighbor_cell_ids`](Self::face_neighbor_cell_ids) to cross a
    /// hanging interface in both directions.
    pub fn face_cell_ids(&self, id: FaceId) -> Result<&[CellId]> {
        Ok(&self.face(id)?.cells)
    }

    /// Whether face `id` belongs to exactly one active cell and continues no
    /// interface in either direction.
    pub fn face_is_boundary(&self, id: FaceId) -> Result<bool> {
        Ok(self.face(id)?.is_boundary())
    }

    /// Whether face `id` has finer subfaces in the face hierarchy.
    ///
    /// This is `true` also when all subfaces are matched by active cells on
    /// both sides, in which case no hanging vertex remains.
    pub fn face_has_children(&self, id: FaceId) -> Result<bool> {
        Ok(self.face(id)?.has_children)
    }

    /// Hanging subfaces of face `id` in deterministic order.
    ///
    /// A hanging subface is a finer face adjacent to exactly one active cell:
    /// the coarse cell on the other side only sees `id`. Empty when `id` is not
    /// split or every finer face is matched by active cells on both sides.
    pub fn face_subface_ids(&self, id: FaceId) -> Result<&[FaceId]> {
        Ok(&self.face(id)?.subfaces)
    }

    /// Coarser superface of `id` when `id` is a hanging subface.
    pub fn face_superface_id(&self, id: FaceId) -> Result<Option<FaceId>> {
        Ok(self.face(id)?.superface)
    }

    /// Vertices of the hanging subfaces of `id` that do not belong to `id`.
    ///
    /// These are the hanging vertices a coarse face sees across a coarse-fine
    /// interface, in ascending vertex order. Empty for a conforming face.
    pub fn face_hanging_vertex_ids(&self, id: FaceId) -> Result<Vec<VertexId>> {
        let face = self.face(id)?;
        let own: BTreeSet<usize> = face.vertices.iter().copied().collect();
        let mut hanging = BTreeSet::new();
        for &subface in &face.subfaces {
            for &vertex in &self.face(subface)?.vertices {
                if !own.contains(&vertex) {
                    hanging.insert(vertex);
                }
            }
        }
        Ok(hanging.into_iter().map(VertexId::from_index).collect())
    }

    /// All active cells adjacent to face `id` across its interface, ascending.
    ///
    /// This extends [`face_cell_ids`](Self::face_cell_ids) with the coarse cell
    /// above a hanging subface and with the hanging fine cells below a coarse
    /// face. Cells already represented at a coarser level are not repeated.
    pub fn face_neighbor_cell_ids(&self, id: FaceId) -> Result<Vec<CellId>> {
        let face = self.face(id)?;
        let mut cells = face.cells.clone();
        if let Some(parent) = face.superface {
            cells.extend(self.face(parent)?.cells.iter().copied());
        }
        for &subface in &face.subfaces {
            cells.extend(self.face(subface)?.cells.iter().copied());
        }
        cells.sort_unstable();
        cells.dedup();
        Ok(cells)
    }

    /// Neighbor of active cell `id` across its local face `local_face`, or
    /// `None` when that face lies on the boundary.
    ///
    /// On a coarse-fine interface with several fine neighbors this returns the
    /// smallest neighbor id; use
    /// [`cell_neighbor_ids`](Self::cell_neighbor_ids) for the full relation.
    pub fn cell_neighbor(&self, id: CellId, local_face: usize) -> Result<Option<CellId>> {
        Ok(self.cell_neighbor_ids(id, local_face)?.into_iter().next())
    }

    /// All active cells sharing local face `local_face` of cell `id`, ascending.
    pub fn cell_neighbor_ids(&self, id: CellId, local_face: usize) -> Result<Vec<CellId>> {
        let mut cells = self.face_neighbor_cell_ids(self.cell_face_id(id, local_face)?)?;
        cells.retain(|&cell| cell != id);
        Ok(cells)
    }

    /// Boundary id of face `id` (`0` by default; only meaningful on boundary faces).
    pub fn boundary_id(&self, id: FaceId) -> Result<u32> {
        Ok(self.face(id)?.boundary_id)
    }

    /// Set the boundary id of face `id`.
    ///
    /// The value is only meaningful for boundary faces; it is propagated to
    /// child faces on refinement and dropped with interior faces.
    pub fn set_boundary_id(&mut self, id: FaceId, value: u32) -> Result<()> {
        self.face_mut(id)?.boundary_id = value;
        Ok(())
    }

    fn cell(&self, id: CellId) -> Result<&CellRecord> {
        self.cells
            .get(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    fn cell_mut(&mut self, id: CellId) -> Result<&mut CellRecord> {
        self.cells
            .get_mut(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    fn face(&self, id: FaceId) -> Result<&FaceRecord> {
        self.faces
            .get(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    fn face_mut(&mut self, id: FaceId) -> Result<&mut FaceRecord> {
        self.faces
            .get_mut(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    /// Map a zero-based active-cell index (legacy trait convention) to its id.
    fn active_cell(&self, index: usize) -> Result<CellId> {
        self.active_cells
            .get(index)
            .copied()
            .ok_or_else(|| error("active cell index out of bounds"))
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> FlatTriangulation<DIM, SPACEDIM, T> {
    /// Construct a triangulation from global vertices and hypercube cells.
    ///
    /// Each cell lists `2^DIM` distinct global vertex indices in hypercube
    /// storage order: bit `k` is the upper end of axis `k`. This is also the
    /// canonical deal.II local order exposed by the accessors (see
    /// [`crate::grid`]).
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `DIM` is `0` or not representable as a shift,
    /// `SPACEDIM < DIM`, no vertex or no cell is given, a coordinate is not
    /// finite, a cell does not have exactly `2^DIM` distinct in-range vertices,
    /// a cell is duplicated, a vertex is unused, or a face would be shared by
    /// more than two cells.
    pub fn new(vertices: Vec<Point<SPACEDIM, T>>, cells: Vec<Vec<usize>>) -> Result<Self> {
        if DIM == 0 || DIM >= usize::BITS as usize {
            return Err(error("flat triangulation requires 1 <= DIM < usize::BITS"));
        }
        if SPACEDIM < DIM {
            return Err(error("SPACEDIM must be at least DIM"));
        }
        if vertices.is_empty() || cells.is_empty() {
            return Err(error("flat triangulation requires vertices and cells"));
        }
        if vertices
            .iter()
            .any(|point| point.0.iter().any(|coordinate| !coordinate.is_finite()))
        {
            return Err(error("vertex coordinates must be finite"));
        }

        let vertices_per_cell = 1usize << DIM;
        let mut used = vec![false; vertices.len()];
        let mut unique_cells = BTreeSet::new();
        for cell in &cells {
            if cell.len() != vertices_per_cell {
                return Err(error("cell must have exactly 2^DIM vertices"));
            }
            let mut local = BTreeSet::new();
            for &vertex in cell {
                if vertex >= vertices.len() {
                    return Err(error("cell vertex index out of bounds"));
                }
                if !local.insert(vertex) {
                    return Err(error("cell has a repeated vertex"));
                }
                used[vertex] = true;
            }
            let mut key = cell.clone();
            key.sort_unstable();
            if !unique_cells.insert(key) {
                return Err(error("duplicate cell"));
            }
        }
        if used.iter().any(|&is_used| !is_used) {
            return Err(error("flat triangulation has unused vertices"));
        }

        let mut tria = Self {
            vertices,
            cells: Vec::with_capacity(cells.len()),
            faces: Vec::new(),
            active_cells: Vec::with_capacity(cells.len()),
            cell_faces: Vec::new(),
            n_levels: 1,
            vertex_lattice: BTreeMap::new(),
        };
        for cell_vertices in cells {
            let id = CellId::from_index(tria.cells.len());
            tria.cells.push(CellRecord {
                level: 0,
                vertices: cell_vertices,
                parent: None,
                children: Vec::new(),
                material_id: 0,
                subdomain_id: 0,
            });
            tria.active_cells.push(id);
        }

        let (faces, cell_faces) = {
            let cell_vertices: Vec<&[usize]> = tria
                .cells
                .iter()
                .map(|cell| cell.vertices.as_slice())
                .collect();
            tria.rebuild_faces(&tria.active_cells, &cell_vertices, &[], &BTreeMap::new())?
        };
        tria.faces = faces;
        tria.cell_faces = cell_faces;
        Ok(tria)
    }

    /// Build the single-cell unit hypercube `[0, 1]^DIM` embedded in the first
    /// `DIM` coordinates of `SPACEDIM`-dimensional space.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] for `DIM = 0`, `SPACEDIM < DIM`, or a `DIM` too large to
    /// represent `2^DIM` vertices.
    pub fn unit_hypercube() -> Result<Self> {
        if DIM == 0 {
            return Err(error("flat triangulation requires 1 <= DIM < usize::BITS"));
        }
        if SPACEDIM < DIM {
            return Err(error("SPACEDIM must be at least DIM"));
        }
        let n_vertices = 1usize
            .checked_shl(DIM as u32)
            .ok_or_else(|| error("DIM exceeds the usize range"))?;
        let mut vertices = Vec::with_capacity(n_vertices);
        for index in 0..n_vertices {
            let mut coordinates = [T::zero(); SPACEDIM];
            for (axis, slot) in coordinates.iter_mut().enumerate().take(DIM) {
                *slot = if (index >> axis) & 1 == 1 {
                    T::one()
                } else {
                    T::zero()
                };
            }
            vertices.push(Point(coordinates));
        }
        let cell = (0..n_vertices).collect();
        Self::new(vertices, vec![cell])
    }

    /// Copy of vertex `id` in ambient coordinates.
    pub fn vertex_coordinates(&self, id: VertexId) -> Result<Point<SPACEDIM, T>> {
        self.vertex_point(id).copied()
    }

    /// Geometry of cell `id` in canonical local vertex order.
    pub fn cell_geometry_at(&self, id: CellId) -> Result<CellGeometry<DIM, SPACEDIM, T>> {
        let record = self.cell(id)?;
        let vertex_ids: Vec<usize> = (0..record.vertices.len())
            .map(|local| record.vertices[local_vertex_to_storage::<DIM>(local)])
            .collect();
        let vertices = vertex_ids
            .iter()
            .map(|&vertex| {
                self.vertices
                    .get(vertex)
                    .copied()
                    .ok_or_else(|| error("cell vertex index out of bounds"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(CellGeometry {
            cell_index: id.index(),
            vertex_ids,
            vertices,
        })
    }

    /// Refine the given active cells once, keeping the mesh one-irregular.
    ///
    /// Only the marked cells are refined, but refinement is propagated to a
    /// neighbor when the marked cell is on a higher level than that neighbor:
    /// the neighbor would otherwise end up two levels below the new children,
    /// which puts a second hanging vertex on one face (a 2-irregular mesh).
    /// deal.II enforces the same rule in
    /// `Triangulation::prepare_coarsening_and_refinement`. Propagation repeats
    /// until every face joins active cells at most one level apart.
    ///
    /// Returns the ids of every refined cell (marks plus propagated cells) in
    /// ascending order.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when an id is out of range or refers to an inactive
    /// cell (already refined). The triangulation is unchanged on error.
    ///
    /// # Pending refinement
    ///
    /// There is no partially refined state: a cell is refined atomically into
    /// all `2^DIM` children, so a mark always applies to an active leaf and an
    /// inactive id is rejected. deal.II's pending-refinement notion is only
    /// needed for anisotropic or partial refinement, which this triangulation
    /// does not support.
    pub fn refine_cells(&mut self, cells: &[CellId]) -> Result<Vec<CellId>> {
        let mut marked = BTreeSet::new();
        for &id in cells {
            let record = self.cell(id)?;
            if !record.children.is_empty() {
                return Err(Error(format!("{id} is not active")));
            }
            marked.insert(id);
        }
        let refine = self.propagate_refinement(&marked)?;
        let refinement = self.compute_refinement(&refine)?;
        let refined = refinement.refined.clone();
        self.commit_refinement(refinement);
        Ok(refined)
    }

    /// Refine every active cell once, creating `2^DIM` children per cell.
    ///
    /// The operation is transactional: on error the triangulation is unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] on index/count overflow or when a midpoint is not finite.
    pub fn refine_uniformly(&mut self) -> Result<()> {
        let active = self.active_cells.clone();
        self.refine_cells(&active)?;
        Ok(())
    }

    /// Apply [`refine_uniformly`](Self::refine_uniformly) `times` times.
    pub fn refine_global(&mut self, times: usize) -> Result<()> {
        for _ in 0..times {
            self.refine_uniformly()?;
        }
        Ok(())
    }

    /// Extend `marked` until refining the result cannot create a 2-irregular
    /// face: a marked cell at level `L` forces every active neighbor below
    /// level `L` to refine as well.
    fn propagate_refinement(&self, marked: &BTreeSet<CellId>) -> Result<BTreeSet<CellId>> {
        let mut refine = marked.clone();
        if DIM <= 1 {
            // Hanging vertices do not exist on a 1D vertex face; deal.II
            // explicitly allows arbitrary level differences there.
            return Ok(refine);
        }
        loop {
            let mut add = Vec::new();
            for &cell in &refine {
                let level = self.cell(cell)?.level;
                for local in 0..2 * DIM {
                    let mut parent = self.face(self.cell_face_id(cell, local)?)?.superface;
                    while let Some(face_id) = parent {
                        let face = self.face(face_id)?;
                        for &neighbor in &face.cells {
                            if neighbor != cell
                                && self.cell(neighbor)?.level < level
                                && !refine.contains(&neighbor)
                            {
                                add.push(neighbor);
                            }
                        }
                        parent = face.superface;
                    }
                }
            }
            if add.is_empty() {
                break;
            }
            refine.extend(add);
        }
        Ok(refine)
    }

    fn compute_refinement(&self, refine: &BTreeSet<CellId>) -> Result<Refinement<SPACEDIM, T>> {
        let children_per_cell = 1usize
            .checked_shl(DIM as u32)
            .ok_or_else(|| error("DIM exceeds the usize range"))?;
        let vertices_per_cell = children_per_cell;
        let total_children = refine
            .len()
            .checked_mul(children_per_cell)
            .ok_or_else(|| error("refinement cell count overflow"))?;
        self.cells
            .len()
            .checked_add(total_children)
            .ok_or_else(|| error("refinement cell count overflow"))?;

        let mut new_vertices = Vec::new();
        let mut new_lattice = Vec::new();
        let mut new_cells = Vec::with_capacity(total_children);
        let mut new_active: Vec<CellId> = self
            .active_cells
            .iter()
            .copied()
            .filter(|cell| !refine.contains(cell))
            .collect();
        let mut parent_children = Vec::with_capacity(refine.len());
        let mut lattice = self.vertex_lattice.clone();
        let mut max_level = self.cells.iter().map(|cell| cell.level).max().unwrap_or(0);

        for &parent_id in refine {
            let parent = self.cell(parent_id)?;
            let parent_vertices = parent.vertices.clone();
            let parent_level = parent.level;
            let material_id = parent.material_id;
            let subdomain_id = parent.subdomain_id;

            let mut child_ids = Vec::with_capacity(children_per_cell);
            for child in 0..children_per_cell {
                let mut child_vertices = Vec::with_capacity(vertices_per_cell);
                for local in 0..vertices_per_cell {
                    let ancestors = lattice_ancestors(&parent_vertices, child, local, DIM);
                    let global = if ancestors.len() == 1 {
                        // A corner of the child is an existing parent vertex.
                        ancestors[0]
                    } else if let Some(&existing) = lattice.get(&ancestors) {
                        existing
                    } else {
                        let position = self.vertices.len() + new_vertices.len();
                        if position >= isize::MAX as usize {
                            return Err(error("refinement vertex count overflow"));
                        }
                        let mut coordinates = [T::zero(); SPACEDIM];
                        for &ancestor in &ancestors {
                            let point = self.vertices.get(ancestor).ok_or_else(|| {
                                error("vertex id out of bounds during refinement")
                            })?;
                            for (slot, &coordinate) in coordinates.iter_mut().zip(point.0.iter()) {
                                *slot += coordinate;
                            }
                        }
                        let count = T::from_f64(ancestors.len() as f64);
                        for slot in &mut coordinates {
                            *slot /= count;
                        }
                        if coordinates.iter().any(|coordinate| !coordinate.is_finite()) {
                            return Err(error(
                                "refinement produced a non-finite vertex coordinate",
                            ));
                        }
                        new_vertices.push(Point(coordinates));
                        lattice.insert(ancestors.clone(), position);
                        new_lattice.push((ancestors, position));
                        position
                    };
                    child_vertices.push(global);
                }
                let child_id = CellId::from_index(self.cells.len() + new_cells.len());
                new_cells.push(CellRecord {
                    level: parent_level + 1,
                    vertices: child_vertices,
                    parent: Some(parent_id),
                    children: Vec::new(),
                    material_id,
                    subdomain_id,
                });
                child_ids.push(child_id);
                new_active.push(child_id);
            }
            max_level = max_level.max(parent_level + 1);
            parent_children.push((parent_id, child_ids));
        }

        let (faces, cell_faces) = {
            let cell_vertices: Vec<&[usize]> = self
                .cells
                .iter()
                .map(|cell| cell.vertices.as_slice())
                .chain(new_cells.iter().map(|cell| cell.vertices.as_slice()))
                .collect();
            let pending: BTreeMap<CellId, Vec<CellId>> = parent_children.iter().cloned().collect();
            self.rebuild_faces(&new_active, &cell_vertices, &self.faces, &pending)?
        };

        Ok(Refinement {
            vertices: new_vertices,
            lattice: new_lattice,
            cells: new_cells,
            active_cells: new_active,
            parent_children,
            faces,
            cell_faces,
            n_levels: max_level + 1,
            refined: refine.iter().copied().collect(),
        })
    }

    fn commit_refinement(&mut self, refinement: Refinement<SPACEDIM, T>) {
        self.vertices.extend(refinement.vertices);
        for (ancestors, vertex) in refinement.lattice {
            self.vertex_lattice.insert(ancestors, vertex);
        }
        self.cells.extend(refinement.cells);
        for (parent, children) in refinement.parent_children {
            if let Some(record) = self.cells.get_mut(parent.index()) {
                record.children = children;
            }
        }
        self.active_cells = refinement.active_cells;
        self.faces = refinement.faces;
        self.cell_faces = refinement.cell_faces;
        self.n_levels = self.n_levels.max(refinement.n_levels);
    }

    /// Rebuild the face table of the active mesh, link coarse and fine faces
    /// through the cell hierarchy, and propagate boundary ids.
    ///
    /// `pending_children` holds the children created by the refinement being
    /// computed; stored children of older cells complete the hierarchy.
    fn rebuild_faces(
        &self,
        active_cells: &[CellId],
        cell_vertices: &[&[usize]],
        old_faces: &[FaceRecord],
        pending_children: &BTreeMap<CellId, Vec<CellId>>,
    ) -> Result<(Vec<FaceRecord>, Vec<Vec<FaceId>>)> {
        let mut faces: Vec<FaceRecord> = Vec::new();
        let mut lookup: BTreeMap<Vec<usize>, FaceId> = BTreeMap::new();
        let mut cell_faces: Vec<Vec<FaceId>> = vec![Vec::new(); cell_vertices.len()];

        for &cell in active_cells {
            let vertices = cell_vertices
                .get(cell.index())
                .copied()
                .ok_or_else(|| Error(format!("{cell} out of bounds while building faces")))?;
            let mut stored_faces = Vec::with_capacity(2 * DIM);
            for local in 0..2 * DIM {
                let face_vertices = sorted_local_face(vertices, local);
                let face_id = if let Some(&existing) = lookup.get(&face_vertices) {
                    let record = faces
                        .get_mut(existing.index())
                        .ok_or_else(|| Error(format!("{existing} out of bounds")))?;
                    if record.cells.len() >= 2 {
                        return Err(error("non-manifold face shared by more than two cells"));
                    }
                    record.cells.push(cell);
                    existing
                } else {
                    let id = FaceId::from_index(faces.len());
                    faces.push(FaceRecord {
                        vertices: face_vertices.clone(),
                        cells: vec![cell],
                        boundary_id: 0,
                        superface: None,
                        subfaces: Vec::new(),
                        has_children: false,
                    });
                    lookup.insert(face_vertices, id);
                    id
                };
                stored_faces.push(face_id);
            }
            // The face table is built in `2 * axis + side` storage order,
            // which is also the canonical deal.II face order; the conversion
            // keeps the two independent if either ever changes.
            let faces_of_cell = cell_faces
                .get_mut(cell.index())
                .ok_or_else(|| Error(format!("{cell} has no face storage")))?;
            for local in 0..2 * DIM {
                faces_of_cell.push(stored_faces[local_face_storage_index::<DIM>(local)]);
            }
        }

        // A refined cell splits each of its faces into the matching faces of
        // its children. Collecting this from every inactive cell rebuilds the
        // whole face hierarchy, including interfaces that were resolved on
        // both sides.
        let parent_children = self.split_faces(cell_vertices, pending_children)?;

        let mut hanging_subfaces: BTreeMap<FaceId, Vec<FaceId>> = BTreeMap::new();
        let mut superfaces: BTreeMap<FaceId, FaceId> = BTreeMap::new();
        let mut has_children: BTreeSet<FaceId> = BTreeSet::new();
        let mut parent_of: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();

        for (parent_key, children) in &parent_children {
            for child_key in children {
                parent_of
                    .entry(child_key.clone())
                    .or_insert_with(|| parent_key.clone());
            }
            let Some(&parent_id) = lookup.get(parent_key) else {
                continue;
            };
            has_children.insert(parent_id);
            for child_key in children {
                let Some(&child_id) = lookup.get(child_key) else {
                    continue;
                };
                if faces[child_id.index()].cells.len() == 1 {
                    hanging_subfaces
                        .entry(parent_id)
                        .or_default()
                        .push(child_id);
                    superfaces.insert(child_id, parent_id);
                }
            }
        }
        for (face_id, children) in hanging_subfaces {
            faces[face_id.index()].subfaces = children;
        }
        for (child_id, parent_id) in superfaces {
            faces[child_id.index()].superface = Some(parent_id);
        }
        for face_id in has_children {
            faces[face_id.index()].has_children = true;
        }

        // Boundary ids of refined boundary faces pass to the sub-faces that
        // lie inside them. A face keeps its id across refinement when its
        // vertex set survives; otherwise the id is inherited from the nearest
        // ancestor that was a boundary face before this refinement.
        if !old_faces.is_empty() {
            let old_boundary: BTreeMap<Vec<usize>, u32> = old_faces
                .iter()
                .filter(|face| face.is_boundary())
                .map(|face| (face.vertices.clone(), face.boundary_id))
                .collect();
            for face in &mut faces {
                if !face.is_boundary() {
                    continue;
                }
                let mut key = face.vertices.clone();
                loop {
                    if let Some(&boundary_id) = old_boundary.get(&key) {
                        face.boundary_id = boundary_id;
                        break;
                    }
                    match parent_of.get(&key) {
                        Some(parent) => key = parent.clone(),
                        None => break,
                    }
                }
            }
        }

        Ok((faces, cell_faces))
    }

    /// Faces split by every inactive cell, as parent vertex set to child
    /// vertex sets.
    ///
    /// In 1D a face is a vertex and the child correspondence crosses local
    /// face indices, while deal.II explicitly allows arbitrary level
    /// differences across a vertex, so no hierarchy is recorded.
    fn split_faces(
        &self,
        cell_vertices: &[&[usize]],
        pending_children: &BTreeMap<CellId, Vec<CellId>>,
    ) -> Result<BTreeMap<Vec<usize>, BTreeSet<Vec<usize>>>> {
        let mut parent_children: BTreeMap<Vec<usize>, BTreeSet<Vec<usize>>> = BTreeMap::new();
        if DIM < 2 {
            return Ok(parent_children);
        }
        for cell_index in 0..cell_vertices.len() {
            let id = CellId::from_index(cell_index);
            let children: &[CellId] = match pending_children.get(&id) {
                Some(children) => children.as_slice(),
                None => self
                    .cells
                    .get(cell_index)
                    .map(|record| record.children.as_slice())
                    .unwrap_or(&[]),
            };
            if children.is_empty() {
                continue;
            }
            let parent_vertices = cell_vertices
                .get(cell_index)
                .copied()
                .ok_or_else(|| Error(format!("{id} out of bounds while building faces")))?;
            for local in 0..2 * DIM {
                let axis = local / 2;
                let side = local % 2;
                let parent_key = sorted_local_face(parent_vertices, local);
                let entry = parent_children.entry(parent_key.clone()).or_default();
                for (child_local, &child) in children.iter().enumerate() {
                    if (child_local >> axis) & 1 != side {
                        continue;
                    }
                    let child_vertices =
                        cell_vertices.get(child.index()).copied().ok_or_else(|| {
                            Error(format!("{child} out of bounds while building faces"))
                        })?;
                    let child_key = sorted_local_face(child_vertices, local);
                    if child_key != parent_key {
                        entry.insert(child_key);
                    }
                }
            }
        }
        Ok(parent_children)
    }
}

/// Global vertex ids on local face `local_face` of a cell, in local order.
fn local_face_vertices(cell_vertices: &[usize], local_face: usize) -> Vec<usize> {
    let axis = local_face / 2;
    let side = local_face % 2;
    cell_vertices
        .iter()
        .enumerate()
        .filter(|(vertex, _)| ((vertex >> axis) & 1) == side)
        .map(|(_, &global)| global)
        .collect()
}

/// Global vertex ids on local face `local_face`, sorted ascending.
fn sorted_local_face(cell_vertices: &[usize], local_face: usize) -> Vec<usize> {
    let mut vertices = local_face_vertices(cell_vertices, local_face);
    vertices.sort_unstable();
    vertices
}

/// Parent vertices that define the lattice point of child `child` at local
/// vertex `local`: a vertex has one ancestor, an edge midpoint two, a face
/// center `2^(DIM-1)` and a cell center `2^DIM`.
fn lattice_ancestors(
    parent_vertices: &[usize],
    child: usize,
    local: usize,
    dim: usize,
) -> Vec<usize> {
    let mut ancestors = Vec::new();
    for (candidate, &global) in parent_vertices.iter().enumerate() {
        let mut matches = true;
        for axis in 0..dim {
            let digit = ((child >> axis) & 1) + ((local >> axis) & 1);
            let bit = (candidate >> axis) & 1;
            if (digit == 0 && bit != 0) || (digit == 2 && bit != 1) {
                matches = false;
                break;
            }
        }
        if matches {
            ancestors.push(global);
        }
    }
    ancestors.sort_unstable();
    ancestors
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> Triangulation<DIM, SPACEDIM, T>
    for FlatTriangulation<DIM, SPACEDIM, T>
{
    fn n_active_cells(&self) -> usize {
        self.active_cells.len()
    }

    fn n_vertices(&self) -> usize {
        self.vertices.len()
    }

    fn vertex(&self, id: usize) -> Result<Point<SPACEDIM, T>> {
        self.vertices
            .get(id)
            .copied()
            .ok_or_else(|| error("vertex index out of bounds"))
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<DIM, SPACEDIM, T>> {
        let id = self.active_cell(cell)?;
        let mut geometry = self.cell_geometry_at(id)?;
        geometry.cell_index = cell;
        Ok(geometry)
    }

    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>> {
        let id = self.active_cell(cell)?;
        let vertices = &self.cell(id)?.vertices;
        if DIM < 2 {
            return Ok(Vec::new());
        }
        let n_edges = DIM * (1 << (DIM - 1));
        let mut edges = Vec::with_capacity(n_edges);
        for edge in 0..n_edges {
            let [lower, upper] = local_edge_vertices::<DIM>(edge);
            edges.push([
                vertices[local_vertex_to_storage::<DIM>(lower)],
                vertices[local_vertex_to_storage::<DIM>(upper)],
            ]);
        }
        Ok(edges)
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<DIM, SPACEDIM, T>>> {
        let id = self.active_cell(cell)?;
        let mut faces = Vec::with_capacity(2 * DIM);
        for local in 0..2 * DIM {
            let face_id = self.cell_face_id(id, local)?;
            let record = self.face(face_id)?;
            faces.push(FaceGeometry::new(
                local,
                record.vertices.clone(),
                record.is_boundary(),
            ));
        }
        Ok(faces)
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<DIM, SPACEDIM, T>)> {
        let mut boundary = Vec::new();
        for (index, face) in self.faces.iter().enumerate() {
            if !face.is_boundary() {
                continue;
            }
            let cell = face.cells[0];
            let face_id = FaceId::from_index(index);
            let Some(local) = self
                .cell_faces
                .get(cell.index())
                .and_then(|faces| faces.iter().position(|&candidate| candidate == face_id))
            else {
                continue;
            };
            let Some(active_index) = self
                .active_cells
                .iter()
                .position(|&candidate| candidate == cell)
            else {
                continue;
            };
            boundary.push((
                active_index,
                FaceGeometry::new(local, face.vertices.clone(), true),
            ));
        }
        boundary
    }
}

/// Iterator over the ids of all active cells.
#[derive(Debug, Clone)]
pub struct ActiveCellIds<'a> {
    inner: std::slice::Iter<'a, CellId>,
}

impl Iterator for ActiveCellIds<'_> {
    type Item = CellId;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().copied()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl ExactSizeIterator for ActiveCellIds<'_> {}

/// Iterator over every cell id in storage order.
#[derive(Debug, Clone)]
pub struct CellIds {
    range: Range<usize>,
}

impl Iterator for CellIds {
    type Item = CellId;

    fn next(&mut self) -> Option<Self::Item> {
        self.range.next().map(CellId::from_index)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.range.size_hint()
    }
}

impl ExactSizeIterator for CellIds {}

/// Iterator over face ids, optionally restricted to boundary faces.
#[derive(Clone)]
pub struct FaceIds<'a> {
    faces: &'a [FaceRecord],
    next: usize,
    boundary_only: bool,
}

impl Iterator for FaceIds<'_> {
    type Item = FaceId;

    fn next(&mut self) -> Option<Self::Item> {
        while let Some(face) = self.faces.get(self.next) {
            let index = self.next;
            self.next += 1;
            if !self.boundary_only || face.is_boundary() {
                return Some(FaceId::from_index(index));
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.faces.len().saturating_sub(self.next)))
    }
}

impl fmt::Debug for FaceIds<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FaceIds")
            .field("next", &self.next)
            .field("remaining", &self.faces.len().saturating_sub(self.next))
            .field("boundary_only", &self.boundary_only)
            .finish()
    }
}
