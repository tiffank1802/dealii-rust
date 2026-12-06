#![forbid(unsafe_code)]

use crate::hex::{HEX_EDGE_VERTICES, HEX_FACE_VERTICES, HexMesh};
use crate::quad::QuadMesh;
use crate::v2::base::Point;
use crate::v2::grid::{CellGeometry, FaceGeometry, Triangulation};
use crate::{Result, error};
use std::collections::BTreeSet;
use std::marker::PhantomData;

/// Local edge vertex pairs for a Q1 quadrilateral in `QuadMesh` CCW vertex order:
/// `0:(0,0), 1:(1,0), 2:(1,1), 3:(0,1)`.
const QUAD_EDGE_VERTICES: [[usize; 2]; 4] = [[0, 1], [1, 2], [2, 3], [3, 0]];

/// Canonical sorted vertex pair for undirected 2D edge matching.
const fn canonical_edge_key(a: usize, b: usize) -> [usize; 2] {
    if a < b { [a, b] } else { [b, a] }
}

/// Canonical sorted 4-vertex tuple for undirected 3D quad face matching.
fn canonical_quad_key(mut v: [usize; 4]) -> [usize; 4] {
    v.sort_unstable();
    v
}

impl Triangulation<2, 2, f64> for QuadMesh {
    fn n_active_cells(&self) -> usize {
        self.cells().len()
    }

    fn n_vertices(&self) -> usize {
        self.vertices().len()
    }

    fn vertex(&self, id: usize) -> Result<Point<2, f64>> {
        self.vertices()
            .get(id)
            .copied()
            .map(Point::from)
            .ok_or_else(|| error("vertex index out of bounds"))
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<2, 2, f64>> {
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

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<2, 2, f64>>> {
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
                    scalar: PhantomData,
                }
            })
            .collect())
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<2, 2, f64>)> {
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
                            scalar: PhantomData,
                        },
                    ));
                }
            }
        }
        out
    }
}

impl Triangulation<3, 3, f64> for HexMesh {
    fn n_active_cells(&self) -> usize {
        self.cells().len()
    }

    fn n_vertices(&self) -> usize {
        self.vertices().len()
    }

    fn vertex(&self, id: usize) -> Result<Point<3, f64>> {
        self.vertices()
            .get(id)
            .copied()
            .map(Point::from)
            .ok_or_else(|| error("vertex index out of bounds"))
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<3, 3, f64>> {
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

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<3, 3, f64>>> {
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
                    scalar: PhantomData,
                }
            })
            .collect())
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<3, 3, f64>)> {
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
                            scalar: PhantomData,
                        },
                    ));
                }
            }
        }
        out
    }
}
