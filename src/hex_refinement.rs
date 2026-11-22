//! One global conforming eight-child refinement of hex meshes (RFC-0007 / ADR-0010 D3).
//!
//! Splitting the reference cube at `ξ=η=ζ=½` creates 19 dyadic nodes per parent:
//! 12 edge midpoints, 6 face centres and 1 cell centre. Each octant is a child
//! Q1 hex whose eight nodes are taken in the canonical corner order of
//! [`crate::hex::REFERENCE_CORNERS`], so its faces are the same canonical faces
//! as the parent's (outward oriented by the common table) and no second mesh
//! view is hardcoded. Shared dyadic nodes are keyed by sorted parent corner
//! IDs and reused across neighbours.
//!
//! The face centre carries the four canonical face corners as provenance, and
//! the cell centre the eight parent corners. These are *interpolation values*
//! used by [`UniformRefinement::prolongate_q1`]; the cell centre is an ordinary
//! free interior DoF, never a slave. No hanging-node, local-refinement or
//! coarsening machinery exists here (plans 008/009).
//!
//! The refined mesh is validated by [`HexMesh::new`], including the sampled
//! Jacobian check. Geometric conformity and non-overlap of the parent mesh
//! remain caller obligations.

use std::collections::BTreeMap;

use crate::base::Point3;
use crate::grid::{CellId, VertexId};
use crate::hex::{HexMesh, HEX_EDGE_VERTICES, HEX_FACE_VERTICES, REFERENCE_CORNERS};
use crate::{error, Result};

/// Provenance of one appended dyadic vertex, in append order.
#[derive(Debug, Clone)]
enum DyadicOrigin {
    /// Half of the two canonical edge endpoints.
    Edge([VertexId; 2]),
    /// Quarter of the four canonical face corners.
    Face([VertexId; 4]),
    /// Eighth of the eight parent corners; an ordinary free interior DoF.
    Center([VertexId; 8]),
}

/// Reference corner 0/1 bits per axis.
fn corner_bits(reference: Point3) -> [usize; 3] {
    [
        reference.x as usize,
        reference.y as usize,
        reference.z as usize,
    ]
}

/// Dyadic slot index per axis: 0 at 0, 1 at ½, 2 at 1.
fn corner_slot(reference: Point3) -> [usize; 3] {
    let bits = corner_bits(reference);
    [2 * bits[0], 2 * bits[1], 2 * bits[2]]
}

fn edge_key(mut ids: [VertexId; 2]) -> [VertexId; 2] {
    ids.sort();
    ids
}

fn face_key(mut ids: [VertexId; 4]) -> [VertexId; 4] {
    ids.sort();
    ids
}

fn cell_key(mut ids: [VertexId; 8]) -> [VertexId; 8] {
    ids.sort();
    ids
}

/// Arithmetic mean of the given parent vertices, used for dyadic coordinates.
fn average(vertices: &[Point3], sources: &[VertexId]) -> Result<Point3> {
    let count = sources.len() as f64;
    let mut sum = [0.0; 3];
    for &id in sources {
        let point = vertices
            .get(id.0)
            .ok_or_else(|| error("refinement vertex index out of bounds"))?;
        sum[0] += point.x / count;
        sum[1] += point.y / count;
        sum[2] += point.z / count;
    }
    Point3::new(sum[0], sum[1], sum[2])
}

/// One global conforming eight-child refinement; original vertex indices are
/// retained and cell IDs are specific to the refined mesh. Only this single
/// level is represented: no tag propagation, hierarchy or local marks.
#[derive(Debug, Clone)]
pub struct UniformRefinement {
    mesh: HexMesh,
    original_vertices: usize,
    new_origins: Vec<DyadicOrigin>,
    cell_parents: Vec<CellId>,
    parent_cell_count: usize,
}

impl UniformRefinement {
    /// Refine every parent cell at `ξ=η=ζ=½`, sharing dyadic nodes across
    /// neighbours. The refined mesh is fully revalidated; overflow or invalid
    /// child geometry returns `Err`.
    pub fn new(parent: &HexMesh) -> Result<Self> {
        let parent_cell_count = parent.cells().len();
        let child_count = parent_cell_count
            .checked_mul(8)
            .ok_or_else(|| error("refinement size overflow"))?;
        let mut vertices = parent.vertices().to_vec();
        let original_vertices = vertices.len();
        let mut new_origins = Vec::new();
        let mut edge_midpoints = BTreeMap::new();
        let mut face_centres = BTreeMap::new();
        let mut cell_centres = BTreeMap::new();
        let mut cells = Vec::with_capacity(child_count);
        let mut cell_parents = Vec::with_capacity(child_count);

        for (parent_id, &cell) in parent.cells().iter().enumerate() {
            // dyadic[x][y][z] holds the vertex at (x/2, y/2, z/2).
            let mut dyadic = [[[VertexId(0); 3]; 3]; 3];

            for (local, &reference) in REFERENCE_CORNERS.iter().enumerate() {
                let slot = corner_slot(reference);
                dyadic[slot[0]][slot[1]][slot[2]] = cell[local];
            }

            for &edge in HEX_EDGE_VERTICES.iter() {
                let key = edge_key([cell[edge[0]], cell[edge[1]]]);
                let a = corner_slot(REFERENCE_CORNERS[edge[0]]);
                let b = corner_slot(REFERENCE_CORNERS[edge[1]]);
                let slot = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
                let id = match edge_midpoints.get(&key) {
                    Some(&id) => id,
                    None => {
                        let point = average(&vertices, &key)?;
                        let id = VertexId(vertices.len());
                        vertices.push(point);
                        new_origins.push(DyadicOrigin::Edge(key));
                        edge_midpoints.insert(key, id);
                        id
                    }
                };
                dyadic[slot[0]][slot[1]][slot[2]] = id;
            }

            for &face in HEX_FACE_VERTICES.iter() {
                let mut key = [VertexId(0); 4];
                let mut sum = [0usize; 3];
                for (i, &local) in face.iter().enumerate() {
                    key[i] = cell[local];
                    let slot = corner_slot(REFERENCE_CORNERS[local]);
                    for axis in 0..3 {
                        sum[axis] += slot[axis];
                    }
                }
                // A face has two varying axes (slots 0+2+0+2 = 4) and one
                // constant axis (0 or 8), so the integer mean is its slot.
                let slot = [sum[0] / 4, sum[1] / 4, sum[2] / 4];
                let key = face_key(key);
                let id = match face_centres.get(&key) {
                    Some(&id) => id,
                    None => {
                        let point = average(&vertices, &key)?;
                        let id = VertexId(vertices.len());
                        vertices.push(point);
                        new_origins.push(DyadicOrigin::Face(key));
                        face_centres.insert(key, id);
                        id
                    }
                };
                dyadic[slot[0]][slot[1]][slot[2]] = id;
            }

            let centre_key = cell_key(cell);
            let centre_id = match cell_centres.get(&centre_key) {
                Some(&id) => id,
                None => {
                    let point = average(&vertices, &centre_key)?;
                    let id = VertexId(vertices.len());
                    vertices.push(point);
                    new_origins.push(DyadicOrigin::Center(centre_key));
                    cell_centres.insert(centre_key, id);
                    id
                }
            };
            dyadic[1][1][1] = centre_id;

            // Child `k` is the octant adjacent to canonical parent corner `k`.
            // Its local corner `l` sits at dyadic slot bits(k) + bits(l).
            for child in 0..8 {
                let octant = corner_bits(REFERENCE_CORNERS[child]);
                let mut child_cell = [VertexId(0); 8];
                for (local, &reference) in REFERENCE_CORNERS.iter().enumerate() {
                    let bit = corner_bits(reference);
                    let slot = [octant[0] + bit[0], octant[1] + bit[1], octant[2] + bit[2]];
                    child_cell[local] = dyadic[slot[0]][slot[1]][slot[2]];
                }
                cells.push(child_cell);
                cell_parents.push(CellId(parent_id));
            }
        }

        let mesh = HexMesh::new(vertices, cells)?;
        Ok(Self {
            mesh,
            original_vertices,
            new_origins,
            cell_parents,
            parent_cell_count,
        })
    }

    /// The refined conforming mesh; its cell IDs differ from the parent's.
    pub fn mesh(&self) -> &HexMesh {
        &self.mesh
    }

    /// The eight children of a parent cell, in canonical octant order: the
    /// child adjacent to parent corner 0, 1, ..., 7.
    pub fn children(&self, parent: CellId) -> Result<[CellId; 8]> {
        if parent.0 >= self.parent_cell_count {
            return Err(error("cell index out of bounds"));
        }
        let first = parent
            .0
            .checked_mul(8)
            .ok_or_else(|| error("refinement size overflow"))?;
        let mut result = [CellId(0); 8];
        for (i, id) in result.iter_mut().enumerate() {
            *id = CellId(first + i);
        }
        Ok(result)
    }

    /// The parent cell of a refined cell.
    pub fn parent_cell(&self, child: CellId) -> Result<CellId> {
        self.cell_parents
            .get(child.0)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Prolong a continuous scalar Q1 nodal field onto the refined mesh by
    /// dyadic interpolation: ½ at edge midpoints, ¼ at face centres, ⅛ at the
    /// cell centre. On a trilinear cell the same reference Q1 field is
    /// represented on every child in exact arithmetic. The centre value is a
    /// starting interpolation value, not a constraint: no slave rule targets
    /// it. Inputs and outputs use their respective mesh's vertex order.
    pub fn prolongate_q1(&self, values: &[f64]) -> Result<Vec<f64>> {
        if values.len() != self.original_vertices || values.iter().any(|v| !v.is_finite()) {
            return Err(error("invalid parent Q1 field"));
        }
        // Origin IDs come from validated parent cells, so they index `values`.
        let mut result = values.to_vec();
        for origin in &self.new_origins {
            let value = match origin {
                DyadicOrigin::Edge(ids) => 0.5 * (values[ids[0].0] + values[ids[1].0]),
                DyadicOrigin::Face(ids) => {
                    0.25 * (values[ids[0].0]
                        + values[ids[1].0]
                        + values[ids[2].0]
                        + values[ids[3].0])
                }
                DyadicOrigin::Center(ids) => {
                    let mut sum = 0.0;
                    for id in ids.iter() {
                        sum += 0.125 * values[id.0];
                    }
                    sum
                }
            };
            if !value.is_finite() {
                return Err(error("nonfinite interpolated Q1 value"));
            }
            result.push(value);
        }
        Ok(result)
    }
}
