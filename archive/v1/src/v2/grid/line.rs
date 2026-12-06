#![forbid(unsafe_code)]

use crate::v2::base::Point;
use crate::v2::grid::{CellGeometry, FaceGeometry, Triangulation};
use crate::{Result, error};
use std::collections::BTreeSet;
use std::marker::PhantomData;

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

impl Triangulation<1, 1, f64> for LineMesh {
    fn n_active_cells(&self) -> usize {
        self.cells.len()
    }

    fn n_vertices(&self) -> usize {
        self.vertices.len()
    }

    fn vertex(&self, id: usize) -> Result<Point<1, f64>> {
        let &x = self
            .vertices
            .get(id)
            .ok_or_else(|| error("vertex index out of bounds"))?;
        Point::new([x])
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<1, 1, f64>> {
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

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<1, 1, f64>>> {
        let &[v0, v1] = self
            .cells
            .get(cell)
            .ok_or_else(|| error("cell index out of bounds"))?;
        Ok(vec![
            FaceGeometry {
                local_face: 0,
                vertex_ids: vec![v0],
                is_boundary: self.is_boundary_vertex[v0],
                scalar: PhantomData,
            },
            FaceGeometry {
                local_face: 1,
                vertex_ids: vec![v1],
                is_boundary: self.is_boundary_vertex[v1],
                scalar: PhantomData,
            },
        ])
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<1, 1, f64>)> {
        let mut out = Vec::new();
        for (cell_index, &[v0, v1]) in self.cells.iter().enumerate() {
            if self.is_boundary_vertex[v0] {
                out.push((
                    cell_index,
                    FaceGeometry {
                        local_face: 0,
                        vertex_ids: vec![v0],
                        is_boundary: true,
                        scalar: PhantomData,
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
                        scalar: PhantomData,
                    },
                ));
            }
        }
        out
    }
}
