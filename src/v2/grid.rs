//! Dimension-independent mesh topology and geometry traits (`v2::grid`, ADR-0014).
//!
//! Defines [`Triangulation`], [`CellGeometry`], and [`FaceGeometry`] parameterized
//! by `const DIM: usize`, along with the built-in 1D [`LineMesh`] and adapters for
//! [`QuadMesh`](crate::quad::QuadMesh) (2D) and [`HexMesh`](crate::hex::HexMesh) (3D).
//!
//! All types and algorithms are implemented from first principles under ADR-0002
//! with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::hex::{HEX_EDGE_VERTICES, HEX_FACE_VERTICES, HexMesh};
use crate::quad::QuadMesh;
use crate::v2::base::Point;
use crate::{Result, error};
use std::collections::BTreeSet;

/// Local edge vertex pairs for a Q1 quadrilateral in `QuadMesh` CCW vertex order:
/// `0:(0,0), 1:(1,0), 2:(1,1), 3:(0,1)`.
const QUAD_EDGE_VERTICES: [[usize; 2]; 4] = [[0, 1], [1, 2], [2, 3], [3, 0]];

/// Geometry and topology of a single active mesh cell in `DIM`-dimensional space.
#[derive(Debug, Clone, PartialEq)]
pub struct CellGeometry<const DIM: usize> {
    /// Zero-based index of this cell in the triangulation.
    pub cell_index: usize,
    /// Global vertex indices in canonical local vertex order (`2^DIM` entries).
    pub vertex_ids: Vec<usize>,
    /// Physical coordinates of the cell vertices in canonical local order.
    pub vertices: Vec<Point<DIM>>,
}

/// Topology of a single codimension-1 face of a cell in `DIM`-dimensional space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaceGeometry<const DIM: usize> {
    /// Zero-based local face index within the owning cell (`2 * DIM` faces per cell).
    pub local_face: usize,
    /// Global vertex indices belonging to this face (`1` in 1D, `2` in 2D, `4` in 3D).
    pub vertex_ids: Vec<usize>,
    /// `true` if this face lies on the domain boundary (not shared by two cells).
    pub is_boundary: bool,
}

/// Dimension-independent interface over conforming hypercube meshes (`DIM = 1, 2, 3`).
pub trait Triangulation<const DIM: usize> {
    /// Total number of active cells in the triangulation.
    fn n_active_cells(&self) -> usize;

    /// Total number of vertices in the triangulation.
    fn n_vertices(&self) -> usize;

    /// Physical coordinates of vertex `id`.
    fn vertex(&self, id: usize) -> Result<Point<DIM>>;

    /// Vertex indices and physical coordinates of `cell` in canonical local order.
    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<DIM>>;

    /// Canonical local-to-global edge vertex pairs of `cell`
    /// (`0` in 1D, `4` in 2D, `12` in 3D).
    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>>;

    /// Codimension-1 faces of `cell` in canonical local face order
    /// (`2` in 1D, `4` in 2D, `6` in 3D).
    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<DIM>>>;

    /// All boundary faces as `(cell_index, face)` pairs.
    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<DIM>)>;
}

/// Immutable, conforming 1D mesh of positively oriented line segments.
#[derive(Debug, Clone, PartialEq)]
pub struct LineMesh {
    vertices: Vec<f64>,
    cells: Vec<[usize; 2]>,
    is_boundary_vertex: Vec<bool>,
}

impl LineMesh {
    /// Construct and validate a 1D line mesh from vertex coordinates and segment cells.
    ///
    /// Rejects empty inputs, non-finite coordinates, out-of-bounds or repeated vertex
    /// indices, non-positive segment lengths (`x[v1] <= x[v0]`), duplicate cells,
    /// unused vertices, and non-manifold or inconsistently oriented vertices.
    pub fn new(vertices: Vec<f64>, cells: Vec<[usize; 2]>) -> Result<Self> {
        if vertices.is_empty() || cells.is_empty() {
            return Err(error("1D mesh must contain vertices and cells"));
        }
        if vertices.iter().any(|x| !x.is_finite()) {
            return Err(error("1D mesh vertex coordinates must be finite"));
        }

        let n_verts = vertices.len();
        let mut counts = vec![0usize; n_verts];
        let mut left_counts = vec![0usize; n_verts];
        let mut right_counts = vec![0usize; n_verts];
        let mut unique_cells = BTreeSet::new();

        for &[v0, v1] in &cells {
            if v0 >= n_verts || v1 >= n_verts {
                return Err(error("1D cell vertex index out of bounds"));
            }
            if v0 == v1 {
                return Err(error("1D cell has repeated vertex"));
            }
            let dx = vertices[v1] - vertices[v0];
            if !dx.is_finite() || dx <= 0.0 {
                return Err(error("1D cell must have finite positive length"));
            }
            let key = if v0 < v1 { [v0, v1] } else { [v1, v0] };
            if !unique_cells.insert(key) {
                return Err(error("duplicate 1D cell"));
            }
            counts[v0] += 1;
            counts[v1] += 1;
            left_counts[v0] += 1;
            right_counts[v1] += 1;
            if counts[v0] > 2 || counts[v1] > 2 {
                return Err(error("non-manifold vertex in 1D mesh"));
            }
            if left_counts[v0] > 1 || right_counts[v1] > 1 {
                return Err(error("inconsistent orientation across shared 1D vertex"));
            }
        }

        if counts.iter().any(|&c| c == 0) {
            return Err(error("1D mesh has unused vertices"));
        }

        let is_boundary_vertex = counts.into_iter().map(|c| c == 1).collect();
        Ok(Self {
            vertices,
            cells,
            is_boundary_vertex,
        })
    }

    /// Build a uniform subdivision of the unit interval `[0, 1]` into `n` segments.
    pub fn unit_interval(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(error("subdivision count must be positive"));
        }
        let n_verts = n
            .checked_add(1)
            .ok_or_else(|| error("1D mesh size overflow"))?;
        let mut vertices = Vec::with_capacity(n_verts);
        for i in 0..n_verts {
            vertices.push(i as f64 / n as f64);
        }
        let mut cells = Vec::with_capacity(n);
        for i in 0..n {
            cells.push([i, i + 1]);
        }
        Self::new(vertices, cells)
    }

    /// Slice of 1D vertex coordinates.
    pub fn vertices(&self) -> &[f64] {
        &self.vertices
    }

    /// Slice of 1D cell vertex pairs `[left, right]`.
    pub fn cells(&self) -> &[[usize; 2]] {
        &self.cells
    }
}

impl Triangulation<1> for LineMesh {
    fn n_active_cells(&self) -> usize {
        self.cells.len()
    }

    fn n_vertices(&self) -> usize {
        self.vertices.len()
    }

    fn vertex(&self, id: usize) -> Result<Point<1>> {
        let &x = self
            .vertices
            .get(id)
            .ok_or_else(|| error("vertex index out of bounds"))?;
        Point::new([x])
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<1>> {
        let &[v0, v1] = self
            .cells
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        let p0 = self.vertex(v0)?;
        let p1 = self.vertex(v1)?;
        Ok(CellGeometry {
            cell_index: cell,
            vertex_ids: vec![v0, v1],
            vertices: vec![p0, p1],
        })
    }

    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>> {
        if cell >= self.cells.len() {
            return Err(error("cell index out of bounds"));
        }
        Ok(Vec::new())
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<1>>> {
        let &[v0, v1] = self
            .cells
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        Ok(vec![
            FaceGeometry {
                local_face: 0,
                vertex_ids: vec![v0],
                is_boundary: self.is_boundary_vertex[v0],
            },
            FaceGeometry {
                local_face: 1,
                vertex_ids: vec![v1],
                is_boundary: self.is_boundary_vertex[v1],
            },
        ])
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<1>)> {
        let mut out = Vec::new();
        for (cell_index, &[v0, v1]) in self.cells.iter().enumerate() {
            if self.is_boundary_vertex[v0] {
                out.push((
                    cell_index,
                    FaceGeometry {
                        local_face: 0,
                        vertex_ids: vec![v0],
                        is_boundary: true,
                    },
                ));
            }
            if self.is_boundary_vertex[v1] {
                out.push((
                    cell_index,
                    FaceGeometry {
                        local_face: 1,
                        vertex_ids: vec![v1],
                        is_boundary: true,
                    },
                ));
            }
        }
        out
    }
}

/// Canonical sorted vertex pair for undirected 2D edge matching.
const fn canonical_edge_key(a: usize, b: usize) -> [usize; 2] {
    if a < b { [a, b] } else { [b, a] }
}

/// Canonical sorted 4-vertex tuple for undirected 3D quad face matching.
fn canonical_quad_key(mut v: [usize; 4]) -> [usize; 4] {
    v.sort_unstable();
    v
}

impl Triangulation<2> for QuadMesh {
    fn n_active_cells(&self) -> usize {
        self.cells().len()
    }

    fn n_vertices(&self) -> usize {
        self.vertices().len()
    }

    fn vertex(&self, id: usize) -> Result<Point<2>> {
        self.vertices()
            .get(id)
            .copied()
            .map(Point::from)
            .ok_or_else(|| error("vertex index out of bounds"))
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<2>> {
        let c = self
            .cells()
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        let verts = self.vertices();
        let vertex_ids = c.iter().map(|v| v.0).collect();
        let vertices = c.iter().map(|v| Point::from(verts[v.0])).collect();
        Ok(CellGeometry {
            cell_index: cell,
            vertex_ids,
            vertices,
        })
    }

    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>> {
        let c = self
            .cells()
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        Ok(QUAD_EDGE_VERTICES
            .iter()
            .map(|&[a, b]| [c[a].0, c[b].0])
            .collect())
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<2>>> {
        let c = self
            .cells()
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        let boundary = self.boundary_edges();
        Ok(QUAD_EDGE_VERTICES
            .iter()
            .enumerate()
            .map(|(local_face, &[a, b])| {
                let va = c[a].0;
                let vb = c[b].0;
                let key = canonical_edge_key(va, vb);
                let is_boundary = boundary
                    .iter()
                    .any(|&[u, v]| canonical_edge_key(u.0, v.0) == key);
                FaceGeometry {
                    local_face,
                    vertex_ids: vec![va, vb],
                    is_boundary,
                }
            })
            .collect())
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<2>)> {
        let boundary_set: BTreeSet<[usize; 2]> = self
            .boundary_edges()
            .iter()
            .map(|&[u, v]| canonical_edge_key(u.0, v.0))
            .collect();
        let mut out = Vec::new();
        for (cell_index, c) in self.cells().iter().enumerate() {
            for (local_face, &[a, b]) in QUAD_EDGE_VERTICES.iter().enumerate() {
                let va = c[a].0;
                let vb = c[b].0;
                if boundary_set.contains(&canonical_edge_key(va, vb)) {
                    out.push((
                        cell_index,
                        FaceGeometry {
                            local_face,
                            vertex_ids: vec![va, vb],
                            is_boundary: true,
                        },
                    ));
                }
            }
        }
        out
    }
}

impl Triangulation<3> for HexMesh {
    fn n_active_cells(&self) -> usize {
        self.cells().len()
    }

    fn n_vertices(&self) -> usize {
        self.vertices().len()
    }

    fn vertex(&self, id: usize) -> Result<Point<3>> {
        self.vertices()
            .get(id)
            .copied()
            .map(Point::from)
            .ok_or_else(|| error("vertex index out of bounds"))
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<3>> {
        let c = self
            .cells()
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        let verts = self.vertices();
        let vertex_ids = c.iter().map(|v| v.0).collect();
        let vertices = c.iter().map(|v| Point::from(verts[v.0])).collect();
        Ok(CellGeometry {
            cell_index: cell,
            vertex_ids,
            vertices,
        })
    }

    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>> {
        let c = self
            .cells()
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        Ok(HEX_EDGE_VERTICES
            .iter()
            .map(|&[a, b]| [c[a].0, c[b].0])
            .collect())
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<3>>> {
        let c = self
            .cells()
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        let boundary = HexMesh::boundary_faces(self);
        Ok(HEX_FACE_VERTICES
            .iter()
            .enumerate()
            .map(|(local_face, &face)| {
                let ids = [c[face[0]].0, c[face[1]].0, c[face[2]].0, c[face[3]].0];
                let key = canonical_quad_key(ids);
                let is_boundary = boundary
                    .iter()
                    .any(|&bf| canonical_quad_key([bf[0].0, bf[1].0, bf[2].0, bf[3].0]) == key);
                FaceGeometry {
                    local_face,
                    vertex_ids: ids.to_vec(),
                    is_boundary,
                }
            })
            .collect())
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<3>)> {
        let boundary_set: BTreeSet<[usize; 4]> = HexMesh::boundary_faces(self)
            .iter()
            .map(|&bf| canonical_quad_key([bf[0].0, bf[1].0, bf[2].0, bf[3].0]))
            .collect();
        let mut out = Vec::new();
        for (cell_index, c) in self.cells().iter().enumerate() {
            for (local_face, &face) in HEX_FACE_VERTICES.iter().enumerate() {
                let ids = [c[face[0]].0, c[face[1]].0, c[face[2]].0, c[face[3]].0];
                if boundary_set.contains(&canonical_quad_key(ids)) {
                    out.push((
                        cell_index,
                        FaceGeometry {
                            local_face,
                            vertex_ids: ids.to_vec(),
                            is_boundary: true,
                        },
                    ));
                }
            }
        }
        out
    }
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
