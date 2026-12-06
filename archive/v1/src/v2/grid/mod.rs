//! Dimension-independent mesh topology and geometry traits (`v2::grid`, ADR-0014).
//!
//! Defines [`Triangulation`], [`CellGeometry`], and [`FaceGeometry`] parameterized
//! by `const DIM: usize`, with an optional `const SPACEDIM: usize` for cells whose
//! vertices live in a larger ambient space (`SPACEDIM = DIM` by default), and an
//! optional scalar `T` (`f64` by default). Alongside them are the built-in 1D
//! [`LineMesh`] and adapters for
//! [`QuadMesh`](crate::quad::QuadMesh) (2D) and [`HexMesh`](crate::hex::HexMesh) (3D).
//!
//! All types and algorithms are implemented from first principles under ADR-0002
//! with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::fmt;
use std::marker::PhantomData;

use crate::Result;
use crate::v2::base::Point;

mod adapters;
mod line;

pub use line::*;
// The adapter module only contributes trait implementations, no named items.
#[allow(unused_imports)]
pub use adapters::*;

/// Geometry and topology of a single active mesh cell in `DIM`-dimensional
/// reference space with vertices in `SPACEDIM`-dimensional physical space.
#[derive(Debug, Clone, PartialEq)]
pub struct CellGeometry<const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    /// Zero-based index of this cell in the triangulation.
    pub cell_index: usize,
    /// Global vertex indices in canonical local vertex order (`2^DIM` entries).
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
    crate::v2::parallel::ThreadSafe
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
    use crate::hex::HexMesh;
    use crate::quad::QuadMesh;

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

    #[test]
    fn quad_mesh_triangulation_adapter() {
        let mesh = QuadMesh::unit_square(2).unwrap();
        assert_eq!(mesh.n_active_cells(), 4);
        assert_eq!(mesh.n_vertices(), 9);

        let geom = mesh.cell_geometry(0).unwrap();
        assert_eq!(geom.vertex_ids.len(), 4);
        assert_eq!(
            geom.vertices,
            vec![
                Point([0.0, 0.0]),
                Point([0.5, 0.0]),
                Point([0.5, 0.5]),
                Point([0.0, 0.5]),
            ]
        );
        let edges = mesh.cell_edges(0).unwrap();
        assert_eq!(edges.len(), 4);
        assert_eq!(edges[0], [geom.vertex_ids[0], geom.vertex_ids[1]]);
        assert_eq!(edges[1], [geom.vertex_ids[1], geom.vertex_ids[2]]);
        assert_eq!(edges[2], [geom.vertex_ids[2], geom.vertex_ids[3]]);
        assert_eq!(edges[3], [geom.vertex_ids[3], geom.vertex_ids[0]]);

        let faces = mesh.cell_faces(0).unwrap();
        assert_eq!(faces.len(), 4);
        assert!(faces[0].is_boundary);
        assert!(!faces[1].is_boundary);
        assert!(!faces[2].is_boundary);
        assert!(faces[3].is_boundary);

        assert_eq!(mesh.boundary_faces().len(), 8);
    }

    #[test]
    fn hex_mesh_triangulation_adapter() {
        let mesh = HexMesh::unit_cube(2).unwrap();
        assert_eq!(mesh.n_active_cells(), 8);
        assert_eq!(mesh.n_vertices(), 27);

        let geom = mesh.cell_geometry(0).unwrap();
        assert_eq!(geom.vertex_ids.len(), 8);
        assert_eq!(
            geom.vertices,
            vec![
                Point([0.0, 0.0, 0.0]),
                Point([0.5, 0.0, 0.0]),
                Point([0.5, 0.5, 0.0]),
                Point([0.0, 0.5, 0.0]),
                Point([0.0, 0.0, 0.5]),
                Point([0.5, 0.0, 0.5]),
                Point([0.5, 0.5, 0.5]),
                Point([0.0, 0.5, 0.5]),
            ]
        );
        assert_eq!(Triangulation::<3>::cell_edges(&mesh, 0).unwrap().len(), 12);

        let faces = Triangulation::<3>::cell_faces(&mesh, 0).unwrap();
        assert_eq!(faces.len(), 6);
        assert!(faces[0].is_boundary);
        assert!(!faces[1].is_boundary);
        assert!(faces[2].is_boundary);
        assert!(!faces[3].is_boundary);
        assert!(faces[4].is_boundary);
        assert!(!faces[5].is_boundary);

        let bfaces = Triangulation::<3>::boundary_faces(&mesh);
        assert_eq!(bfaces.len(), 24);
    }
}
