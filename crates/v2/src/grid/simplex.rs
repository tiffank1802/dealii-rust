#![forbid(unsafe_code)]

//! Concrete owning triangulation over simplex cells (`v2::grid`).
//!
//! [`SimplexTriangulation`] stores vertices and a flat list of simplex cells
//! (triangles for `DIM = 2`, tetrahedra for `DIM = 3`) together with the
//! codimension-1 faces of the mesh. It implements the read-only
//! [`Triangulation`] trait and mirrors the id-based accessors of
//! [`FlatTriangulation`](crate::grid::FlatTriangulation), without refinement:
//! every cell is active and the mesh has a single level. The local ordering
//! and orientation conventions are documented on the type itself.

use std::collections::{BTreeMap, BTreeSet};

use crate::base::{Point, Scalar, TensorRect};
use crate::grid::{CellGeometry, FaceGeometry, Triangulation};
use crate::{Error, Result, error};

use super::ids::{CellId, FaceId, VertexId};

/// Local vertex pairs of every edge of the `dim`-dimensional reference simplex
/// in lexicographic order.
///
/// This is the edge numbering of `FeSimplex`: `(0,1), (0,2), ..., (dim-1,dim)`.
/// For `dim = 1` the single edge is the cell itself.
pub fn simplex_edge_vertices(dim: usize) -> Vec<[usize; 2]> {
    let mut edges = Vec::with_capacity(dim.saturating_mul(dim.saturating_add(1)) / 2);
    for a in 0..=dim {
        for b in (a + 1)..=dim {
            edges.push([a, b]);
        }
    }
    edges
}

/// Local vertices of codimension-1 face `face` of the `dim`-dimensional
/// reference simplex, ascending.
///
/// The `dim + 1` faces are the `dim`-vertex subsets of `0..=dim` in
/// lexicographic order, so face `k` omits vertex `dim - k`. Returns an empty
/// vector for an out-of-range face index.
pub fn simplex_face_vertices(dim: usize, face: usize) -> Vec<usize> {
    if face > dim {
        return Vec::new();
    }
    let omitted = dim - face;
    (0..=dim).filter(|&vertex| vertex != omitted).collect()
}

/// One active simplex cell: global vertex ids in canonical local order plus
/// the material and subdomain attributes of the flat triangulation API.
#[derive(Debug, Clone)]
struct SimplexCell {
    vertices: Vec<usize>,
    material_id: u32,
    subdomain_id: u32,
}

/// One codimension-1 face of the mesh.
#[derive(Debug, Clone)]
struct SimplexFace {
    /// Global vertex ids in ascending order (canonical identity).
    vertices: Vec<usize>,
    /// Adjacent active cells: one for a boundary face, two otherwise.
    cells: Vec<CellId>,
    boundary_id: u32,
}

impl SimplexFace {
    fn is_boundary(&self) -> bool {
        self.cells.len() == 1
    }
}

/// Owning triangulation of simplex cells with scalar `T` (`f64` by default).
///
/// Vertices live in `SPACEDIM` ambient dimensions; cells are `DIM`-simplices,
/// so a 2D mesh holds triangles and a 3D mesh holds tetrahedra. `SPACEDIM = DIM`
/// by default and may be larger for surface meshes.
///
/// # Conventions
///
/// - A cell lists `DIM + 1` global vertex ids in the canonical local order of
///   the reference simplex: local vertex `0` is the base and vertex `i` is the
///   `i`-th coordinate direction, exactly the reference numbering used by
///   [`FeSimplex`](crate::fe::FeSimplex).
/// - Entities are numbered lexicographically by their local vertex set: edges
///   are the pairs `(0,1), (0,2), ..., (DIM-1,DIM)` (see
///   [`simplex_edge_vertices`]) and codimension-1 faces are the `DIM`-vertex
///   subsets in lexicographic order (see [`simplex_face_vertices`]). In 2D face
///   `k` is therefore the same line as edge `k`, and the edge order matches
///   `FeSimplex`'s edge numbering.
/// - Cells are stored with positive orientation: when the affine Jacobian has
///   a negative determinant, the last two vertices are swapped during
///   construction. Embedded cells (`SPACEDIM > DIM`) have no orientation sign
///   and are stored unchanged, but must have a positive Gram determinant.
///
/// Construction validates the mesh and returns [`Err`] for malformed input.
/// There is no refinement yet: vertex and cell storage is append-only and
/// every cell is active, so [`VertexId`] and [`CellId`] stay valid for the
/// lifetime of the mesh while [`FaceId`] is scoped to the face table built by
/// the constructor.
#[derive(Debug, Clone)]
pub struct SimplexTriangulation<const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    vertices: Vec<Point<SPACEDIM, T>>,
    cells: Vec<SimplexCell>,
    faces: Vec<SimplexFace>,
    cell_faces: Vec<Vec<FaceId>>,
}

/// A 2D simplex mesh (triangles) embedded in `SPACEDIM` dimensions.
pub type TriangleMesh<const SPACEDIM: usize = 2, T = f64> = SimplexTriangulation<2, SPACEDIM, T>;

/// A 3D simplex mesh (tetrahedra) embedded in `SPACEDIM` dimensions.
pub type TetrahedronMesh<const SPACEDIM: usize = 3, T = f64> = SimplexTriangulation<3, SPACEDIM, T>;

impl<const DIM: usize, const SPACEDIM: usize, T> SimplexTriangulation<DIM, SPACEDIM, T> {
    /// Total number of vertices.
    pub fn n_vertices(&self) -> usize {
        self.vertices.len()
    }

    /// Total number of cells (all active).
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Number of active cells.
    pub fn n_active_cells(&self) -> usize {
        self.cells.len()
    }

    /// Number of codimension-1 faces of the mesh (interior faces counted once).
    pub fn n_faces(&self) -> usize {
        self.faces.len()
    }

    /// Number of refinement levels: always `1` until refinement exists.
    pub fn n_levels(&self) -> usize {
        1
    }

    /// Iterator over the ids of all active cells in storage order.
    pub fn active_cell_ids(&self) -> impl Iterator<Item = CellId> + '_ {
        (0..self.cells.len()).map(CellId::from_index)
    }

    /// Iterator over every cell id (all cells are active).
    pub fn cell_ids(&self) -> impl Iterator<Item = CellId> + '_ {
        self.active_cell_ids()
    }

    /// Iterator over every face id of the mesh.
    pub fn face_ids(&self) -> impl Iterator<Item = FaceId> + '_ {
        (0..self.faces.len()).map(FaceId::from_index)
    }

    /// Iterator over the face ids adjacent to exactly one cell.
    pub fn boundary_face_ids(&self) -> impl Iterator<Item = FaceId> + '_ {
        self.face_ids()
            .filter(|&face| self.faces[face.index()].is_boundary())
    }

    /// Point of vertex `id`, or an error when it is out of range.
    pub fn vertex_point(&self, id: VertexId) -> Result<&Point<SPACEDIM, T>> {
        self.vertices
            .get(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    /// Whether `id` is an active cell (any in-range id is).
    pub fn cell_is_active(&self, id: CellId) -> Result<bool> {
        self.cell(id).map(|_| true)
    }

    /// Global vertex ids of `id` in canonical local order (`DIM + 1` entries).
    pub fn cell_vertex_ids(&self, id: CellId) -> Result<&[usize]> {
        Ok(&self.cell(id)?.vertices)
    }

    /// Faces of cell `id` in canonical local face order (`DIM + 1` entries).
    pub fn cell_face_ids(&self, id: CellId) -> Result<&[FaceId]> {
        self.cell_faces
            .get(id.index())
            .map(Vec::as_slice)
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    /// Face of cell `id` at `local_face` (`0..=DIM`).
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

    /// Neighbor of cell `id` across its local face `local_face`, or `None` when
    /// that face lies on the boundary.
    pub fn cell_neighbor(&self, id: CellId, local_face: usize) -> Result<Option<CellId>> {
        Ok(self.cell_neighbor_ids(id, local_face)?.into_iter().next())
    }

    /// All cells sharing local face `local_face` of cell `id`, excluding `id`.
    pub fn cell_neighbor_ids(&self, id: CellId, local_face: usize) -> Result<Vec<CellId>> {
        let face = self.face(self.cell_face_id(id, local_face)?)?;
        Ok(face
            .cells
            .iter()
            .copied()
            .filter(|&cell| cell != id)
            .collect())
    }

    /// Material id of `id`.
    pub fn material_id(&self, id: CellId) -> Result<u32> {
        Ok(self.cell(id)?.material_id)
    }

    /// Set the material id of `id`.
    pub fn set_material_id(&mut self, id: CellId, value: u32) -> Result<()> {
        self.cell_mut(id)?.material_id = value;
        Ok(())
    }

    /// Subdomain id of `id`.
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

    /// Adjacent cells of face `id` (one for a boundary face, two otherwise).
    pub fn face_cell_ids(&self, id: FaceId) -> Result<&[CellId]> {
        Ok(&self.face(id)?.cells)
    }

    /// Whether face `id` is adjacent to exactly one cell.
    pub fn face_is_boundary(&self, id: FaceId) -> Result<bool> {
        Ok(self.face(id)?.is_boundary())
    }

    /// Boundary id of face `id` (`0` by default; meaningful on boundary faces).
    pub fn boundary_id(&self, id: FaceId) -> Result<u32> {
        Ok(self.face(id)?.boundary_id)
    }

    /// Set the boundary id of face `id`.
    pub fn set_boundary_id(&mut self, id: FaceId, value: u32) -> Result<()> {
        self.face_mut(id)?.boundary_id = value;
        Ok(())
    }

    fn cell(&self, id: CellId) -> Result<&SimplexCell> {
        self.cells
            .get(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    fn cell_mut(&mut self, id: CellId) -> Result<&mut SimplexCell> {
        self.cells
            .get_mut(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    fn face(&self, id: FaceId) -> Result<&SimplexFace> {
        self.faces
            .get(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }

    fn face_mut(&mut self, id: FaceId) -> Result<&mut SimplexFace> {
        self.faces
            .get_mut(id.index())
            .ok_or_else(|| Error(format!("{id} out of bounds")))
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> SimplexTriangulation<DIM, SPACEDIM, T> {
    /// Construct a triangulation from global vertices and simplex cells.
    ///
    /// Each cell lists `DIM + 1` distinct global vertex indices in canonical
    /// local order (see [`SimplexTriangulation`]). Negatively oriented cells
    /// are reordered to positive orientation.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when `DIM` is `0` or not representable as a shift,
    /// `SPACEDIM < DIM`, no vertex or no cell is given, a coordinate is not
    /// finite, a cell does not have exactly `DIM + 1` distinct in-range
    /// vertices, a cell is duplicated, a vertex is unused, a cell is
    /// degenerate (zero area/volume), or a face would be shared by more than
    /// two cells.
    pub fn new(vertices: Vec<Point<SPACEDIM, T>>, cells: Vec<Vec<usize>>) -> Result<Self> {
        if DIM == 0 || DIM >= usize::BITS as usize {
            return Err(error(
                "simplex triangulation requires 1 <= DIM < usize::BITS",
            ));
        }
        if SPACEDIM < DIM {
            return Err(error("SPACEDIM must be at least DIM"));
        }
        if vertices.is_empty() || cells.is_empty() {
            return Err(error("simplex triangulation requires vertices and cells"));
        }
        if vertices
            .iter()
            .any(|point| point.0.iter().any(|coordinate| !coordinate.is_finite()))
        {
            return Err(error("vertex coordinates must be finite"));
        }

        let vertices_per_cell = DIM + 1;
        let mut used = vec![false; vertices.len()];
        let mut unique_cells = BTreeSet::new();
        let mut stored = Vec::with_capacity(cells.len());
        for mut cell in cells {
            if cell.len() != vertices_per_cell {
                return Err(error("simplex cell must have exactly DIM + 1 vertices"));
            }
            let mut local = BTreeSet::new();
            for &vertex in &cell {
                if vertex >= vertices.len() {
                    return Err(error("cell vertex index out of bounds"));
                }
                if !local.insert(vertex) {
                    return Err(error("simplex cell has a repeated vertex"));
                }
                used[vertex] = true;
            }
            let mut key = cell.clone();
            key.sort_unstable();
            if !unique_cells.insert(key) {
                return Err(error("duplicate simplex cell"));
            }
            normalize_orientation::<DIM, SPACEDIM, T>(&vertices, &mut cell)?;
            stored.push(SimplexCell {
                vertices: cell,
                material_id: 0,
                subdomain_id: 0,
            });
        }
        if used.iter().any(|&is_used| !is_used) {
            return Err(error("simplex triangulation has unused vertices"));
        }

        let mut faces: Vec<SimplexFace> = Vec::new();
        let mut face_lookup: BTreeMap<Vec<usize>, FaceId> = BTreeMap::new();
        let mut cell_faces: Vec<Vec<FaceId>> = Vec::with_capacity(stored.len());
        for (cell_index, cell) in stored.iter().enumerate() {
            let cell_id = CellId::from_index(cell_index);
            let mut local_faces = Vec::with_capacity(vertices_per_cell);
            for local in 0..vertices_per_cell {
                let mut key: Vec<usize> = simplex_face_vertices(DIM, local)
                    .into_iter()
                    .map(|vertex| cell.vertices[vertex])
                    .collect();
                key.sort_unstable();
                let face_id = if let Some(&existing) = face_lookup.get(&key) {
                    let record = faces
                        .get_mut(existing.index())
                        .ok_or_else(|| Error(format!("{existing} out of bounds")))?;
                    if record.cells.len() >= 2 {
                        return Err(error("non-manifold face shared by more than two cells"));
                    }
                    record.cells.push(cell_id);
                    existing
                } else {
                    let id = FaceId::from_index(faces.len());
                    faces.push(SimplexFace {
                        vertices: key.clone(),
                        cells: vec![cell_id],
                        boundary_id: 0,
                    });
                    face_lookup.insert(key, id);
                    id
                };
                local_faces.push(face_id);
            }
            cell_faces.push(local_faces);
        }

        Ok(Self {
            vertices,
            cells: stored,
            faces,
            cell_faces,
        })
    }

    /// Build the single reference simplex `{xi >= 0, sum xi <= 1}` in the first
    /// `DIM` coordinates of `SPACEDIM`-dimensional space.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] for `DIM = 0`, `SPACEDIM < DIM`, or when the vertex
    /// index list overflows.
    pub fn unit_simplex() -> Result<Self> {
        if DIM == 0 {
            return Err(error(
                "simplex triangulation requires 1 <= DIM < usize::BITS",
            ));
        }
        if SPACEDIM < DIM {
            return Err(error("SPACEDIM must be at least DIM"));
        }
        let n_vertices = DIM
            .checked_add(1)
            .ok_or_else(|| error("simplex vertex count overflow"))?;
        let mut vertices = Vec::with_capacity(n_vertices);
        for index in 0..n_vertices {
            let mut coordinates = [T::zero(); SPACEDIM];
            if index > 0 {
                coordinates[index - 1] = T::one();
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
        let vertices = record
            .vertices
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
            vertex_ids: record.vertices.clone(),
            vertices,
        })
    }
}

/// Affine Jacobian `d x / d xi` of a simplex cell: column `k` is
/// `x[k+1] - x[0]`.
fn affine_jacobian<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    vertices: &[Point<SPACEDIM, T>],
    cell: &[usize],
) -> Result<TensorRect<SPACEDIM, DIM, T>> {
    let base = vertices
        .get(*cell.first().ok_or_else(|| error("simplex cell is empty"))?)
        .ok_or_else(|| error("cell vertex index out of bounds"))?;
    let mut data = [[T::zero(); DIM]; SPACEDIM];
    for column in 0..DIM {
        let vertex = vertices
            .get(cell[column + 1])
            .ok_or_else(|| error("cell vertex index out of bounds"))?;
        for row in 0..SPACEDIM {
            data[row][column] = vertex.0[row] - base.0[row];
        }
    }
    Ok(TensorRect(data))
}

/// Reject degenerate cells and make the affine Jacobian determinant positive.
///
/// Embedded cells have no orientation sign; their Gram determinant must be
/// positive instead.
fn normalize_orientation<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    vertices: &[Point<SPACEDIM, T>],
    cell: &mut [usize],
) -> Result<()> {
    let jacobian: TensorRect<SPACEDIM, DIM, T> = affine_jacobian(vertices, cell)?;
    if SPACEDIM == DIM {
        let square = jacobian
            .to_square_as::<DIM>()
            .ok_or_else(|| error("simplex Jacobian must be square"))?;
        let determinant = square.determinant();
        if !T::is_finite(determinant) || determinant == T::zero() {
            return Err(error("simplex cell is degenerate"));
        }
        if determinant < T::zero() {
            cell.swap(DIM - 1, DIM);
        }
    } else {
        let gram_determinant = jacobian.gram().determinant();
        if !T::is_finite(gram_determinant) || gram_determinant <= T::zero() {
            return Err(error("simplex cell is degenerate"));
        }
    }
    Ok(())
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> Triangulation<DIM, SPACEDIM, T>
    for SimplexTriangulation<DIM, SPACEDIM, T>
{
    fn n_active_cells(&self) -> usize {
        self.cells.len()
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
        let mut geometry = self.cell_geometry_at(CellId::from_index(cell))?;
        geometry.cell_index = cell;
        Ok(geometry)
    }

    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>> {
        let record = self
            .cells
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        Ok(simplex_edge_vertices(DIM)
            .into_iter()
            .map(|[lower, upper]| [record.vertices[lower], record.vertices[upper]])
            .collect())
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<DIM, SPACEDIM, T>>> {
        let id = CellId::from_index(cell);
        let faces = self.cell_face_ids(id)?.to_vec();
        faces
            .into_iter()
            .enumerate()
            .map(|(local, face_id)| {
                let record = self.face(face_id)?;
                Ok(FaceGeometry::new(
                    local,
                    record.vertices.clone(),
                    record.is_boundary(),
                ))
            })
            .collect()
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
            boundary.push((
                cell.index(),
                FaceGeometry::new(local, face.vertices.clone(), true),
            ));
        }
        boundary
    }
}
