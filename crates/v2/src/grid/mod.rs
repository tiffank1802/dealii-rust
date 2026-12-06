//! Dimension-independent mesh topology and geometry traits (`v2::grid`, ADR-0014).
//!
//! Defines [`Triangulation`], [`CellGeometry`], and [`FaceGeometry`] parameterized
//! by `const DIM: usize`, with an optional `const SPACEDIM: usize` for cells whose
//! vertices live in a larger ambient space (`SPACEDIM = DIM` by default), and an
//! optional scalar `T` (`f64` by default). Alongside them are the built-in 1D
//! [`LineMesh`], the hypercube [`FlatTriangulation`], and the simplex
//! [`SimplexTriangulation`] with their typed [`CellId`], [`FaceId`], and
//! [`VertexId`] handles.
//!
//! # Canonical local ordering
//!
//! Every public geometry accessor exposes the authentic deal.II 9.9
//! `GeometryInfo` local ordering, and the `local_*` helpers in this module
//! convert between it and the hypercube storage order:
//!
//! - Vertices are lexicographic with `x` fastest: in 2D `0 = (0, 0)`,
//!   `1 = (1, 0)`, `2 = (0, 1)`, `3 = (1, 1)`; in 3D the same rule extends to
//!   `z`; axes `>= 2` follow the plain bit rule.
//! - Faces are `2 * axis + side` (`side = 0` lower, `side = 1` upper). In 2D
//!   the lines therefore follow the normals `-x, +x, -y, +y`, matching
//!   `GeometryInfo<2>::line_to_cell_vertices = {{0, 2}, {1, 3}, {0, 1}, {2, 3}}`.
//! - Lines (edges) also follow `GeometryInfo`: in 2D the four lines above,
//!   each directed `[lower, upper]` along its free axis; in 3D they are
//!   face-major, all lines of `z = 0` in 2D order, then `z = 1`, then the
//!   vertical lines.
//!
//! [`FlatTriangulation`] keeps its internal storage in the same hypercube bit
//! order, so the vertex and face conversions are the identity; see
//! [`local_vertex_upper`] and the other conversion helpers.
//!
//! All types and algorithms are implemented from first principles under ADR-0002
//! with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::fmt;
use std::marker::PhantomData;

use crate::Result;
use crate::base::Point;

mod flat;
mod ids;
mod line;
mod ordering;
mod simplex;

pub use flat::*;
pub use ids::*;
pub use line::*;
pub use ordering::*;
pub use simplex::*;

/// Geometry and topology of a single active mesh cell in `DIM`-dimensional
/// reference space with vertices in `SPACEDIM`-dimensional physical space.
#[derive(Debug, Clone, PartialEq)]
pub struct CellGeometry<const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    /// Zero-based index of this cell in the triangulation.
    pub cell_index: usize,
    /// Global vertex indices in canonical local vertex order (`2^DIM` entries).
    /// See the [module documentation](self) for the exact ordering.
    pub vertex_ids: Vec<usize>,
    /// Physical coordinates of the cell vertices in canonical local order.
    pub vertices: Vec<Point<SPACEDIM, T>>,
}

/// Topology of a single codimension-1 face of a cell in `DIM`-dimensional space.
/// `SPACEDIM` is carried for API symmetry; face adjacency stays purely topological.
pub struct FaceGeometry<const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    /// Zero-based local face index within the owning cell (`2 * DIM` faces per cell).
    pub local_face: usize,
    /// Global vertex indices belonging to this face (`1` in 1D, `2` in 2D, `4` in 3D).
    pub vertex_ids: Vec<usize>,
    /// `true` if this face lies on the domain boundary (not shared by two cells).
    pub is_boundary: bool,
    scalar: PhantomData<fn() -> T>,
}

impl<const DIM: usize, const SPACEDIM: usize, T> Clone for FaceGeometry<DIM, SPACEDIM, T> {
    fn clone(&self) -> Self {
        Self {
            local_face: self.local_face,
            vertex_ids: self.vertex_ids.clone(),
            is_boundary: self.is_boundary,
            scalar: PhantomData,
        }
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> FaceGeometry<DIM, SPACEDIM, T> {
    /// Construct a codimension-1 face descriptor with scalar `T`.
    pub fn new(local_face: usize, vertex_ids: Vec<usize>, is_boundary: bool) -> Self {
        Self {
            local_face,
            vertex_ids,
            is_boundary,
            scalar: PhantomData,
        }
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> fmt::Debug for FaceGeometry<DIM, SPACEDIM, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FaceGeometry")
            .field("local_face", &self.local_face)
            .field("vertex_ids", &self.vertex_ids)
            .field("is_boundary", &self.is_boundary)
            .finish()
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> PartialEq for FaceGeometry<DIM, SPACEDIM, T> {
    fn eq(&self, other: &Self) -> bool {
        self.local_face == other.local_face
            && self.vertex_ids == other.vertex_ids
            && self.is_boundary == other.is_boundary
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> Eq for FaceGeometry<DIM, SPACEDIM, T> {}

/// Dimension-independent interface over conforming hypercube meshes (`DIM = 1, 2, 3`)
/// with scalar `T` (`f64` by default). Vertices live in `SPACEDIM` dimensions;
/// the default `SPACEDIM = DIM` keeps every existing implementation unchanged.
pub trait Triangulation<const DIM: usize, const SPACEDIM: usize = DIM, T = f64>:
    crate::parallel::ThreadSafe
{
    /// Total number of active cells in the triangulation.
    fn n_active_cells(&self) -> usize;

    /// Total number of vertices in the triangulation.
    fn n_vertices(&self) -> usize;

    /// Physical coordinates of vertex `id` in ambient space.
    fn vertex(&self, id: usize) -> Result<Point<SPACEDIM, T>>;

    /// Vertex indices and physical coordinates of `cell` in canonical local order.
    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<DIM, SPACEDIM, T>>;

    /// Canonical local-to-global edge vertex pairs of `cell`
    /// (`0` in 1D, `4` in 2D, `12` in 3D).
    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>>;

    /// Codimension-1 faces of `cell` in canonical local face order
    /// (`2` in 1D, `4` in 2D, `6` in 3D).
    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<DIM, SPACEDIM, T>>>;

    /// All boundary faces as `(cell_index, face)` pairs.
    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<DIM, SPACEDIM, T>)>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_mesh_unit_interval_topology() {
        let mesh = LineMesh::unit_interval(4).unwrap();
        assert_eq!(mesh.n_active_cells(), 4);
        assert_eq!(mesh.n_vertices(), 5);
        assert_eq!(mesh.vertex(0).unwrap(), Point([0.0]));
        assert_eq!(mesh.vertex(4).unwrap(), Point([1.0]));
        assert!(mesh.vertex(5).is_err());

        let geom = mesh.cell_geometry(1).unwrap();
        assert_eq!(geom.cell_index, 1);
        assert_eq!(geom.vertex_ids, vec![1, 2]);
        assert_eq!(geom.vertices, vec![Point([0.25]), Point([0.5])]);
        assert!(mesh.cell_edges(1).unwrap().is_empty());

        let faces0 = mesh.cell_faces(0).unwrap();
        assert_eq!(faces0.len(), 2);
        assert!(faces0[0].is_boundary);
        assert!(!faces0[1].is_boundary);

        let bfaces = mesh.boundary_faces();
        assert_eq!(bfaces.len(), 2);
        assert_eq!(bfaces[0].0, 0);
        assert_eq!(bfaces[0].1.local_face, 0);
        assert_eq!(bfaces[0].1.vertex_ids, vec![0]);
        assert_eq!(bfaces[1].0, 3);
        assert_eq!(bfaces[1].1.local_face, 1);
        assert_eq!(bfaces[1].1.vertex_ids, vec![4]);
    }

    #[test]
    fn line_mesh_validation_rejects_bad_inputs() {
        assert!(LineMesh::unit_interval(0).is_err());
        assert!(LineMesh::new(vec![], vec![]).is_err());
        assert!(LineMesh::new(vec![0.0, f64::NAN], vec![[0, 1]]).is_err());
        assert!(LineMesh::new(vec![1.0, 0.0], vec![[0, 1]]).is_err());
        assert!(LineMesh::new(vec![0.0, 0.5, 1.0], vec![[0, 1]]).is_err());
        assert!(LineMesh::new(vec![0.0, 0.5, 1.0], vec![[0, 1], [0, 2]]).is_err());
    }
}
