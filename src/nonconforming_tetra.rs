//! Tetrahedral P1 nonconforming topology seam (RFC-0005 §4, §6; ADR-0008).
//!
//! This additive module holds the tetra-specific mesh and hanging-node data
//! model. Cells are four-vertex active leaves and boundary faces are outward
//! oriented vertex triples. The frozen P1 triangle and Q1 quad paths, and the
//! conforming tetrahedral stack, stay unchanged.
//!
//! No `TetMesh` view is built over the active cell list: `TetMesh::new`
//! infers boundary faces from single face incidence, which would report a
//! coarse face at a hanging interface as exterior. Boundary geometry is
//! therefore reused from [`crate::tetra::BoundaryFaceGeometry`] instead of
//! being redefined here.

use crate::base::Point3;
use crate::constraints::AffineConstraints;
use crate::elliptic_tetra::{diffusion_reaction_p1, DiffusionTensor3};
use crate::grid::{CellId, VertexId};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::tetra::{AffineTet, BoundaryFaceId, TetMesh};
use crate::{error, Error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Relative tolerance for the affine-midpoint check in
/// [`NonconformingTetraMesh::validate`].
///
/// Both the parameter error `|t - 0.5|` and the normalized perpendicular
/// offset of the slave from the master line must be at most this value.
const MIDPOINT_TOLERANCE: f64 = 1e-12;

/// Return the canonical (sorted) key of an edge.
fn edge_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Return the canonical (sorted) key of a face.
fn face_key(mut face: [VertexId; 3]) -> [VertexId; 3] {
    face.sort();
    face
}

/// Check that `slave` is the affine midpoint of the segment `a`--`b`.
///
/// A hanging slave at `t != 0.5` would still receive the exact-looking
/// half-sum constraint, so both collinearity and the projected parameter are
/// checked. The perpendicular distance and the projection are normalized by
/// the squared master length; every intermediate value is finite-checked.
fn is_affine_midpoint(slave: Point3, a: Point3, b: Point3) -> bool {
    let d = [b.x - a.x, b.y - a.y, b.z - a.z];
    let w = [slave.x - a.x, slave.y - a.y, slave.z - a.z];
    if d.iter().chain(w.iter()).any(|value| !value.is_finite()) {
        return false;
    }
    let length2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if !length2.is_finite() || length2 <= 0.0 {
        return false;
    }
    let dot = w[0] * d[0] + w[1] * d[1] + w[2] * d[2];
    let cross = [
        d[1] * w[2] - d[2] * w[1],
        d[2] * w[0] - d[0] * w[2],
        d[0] * w[1] - d[1] * w[0],
    ];
    let perpendicular2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    if !dot.is_finite() || !perpendicular2.is_finite() {
        return false;
    }
    let t = dot / length2;
    let perpendicular = perpendicular2.sqrt() / length2;
    t.is_finite()
        && perpendicular.is_finite()
        && (t - 0.5).abs() <= MIDPOINT_TOLERANCE
        && perpendicular <= MIDPOINT_TOLERANCE
}

/// A two-master edge-midpoint DoF constrained to the average of its masters.
///
/// Eight-child red refinement creates only edge midpoints: there is no face
/// centroid and no interior node, so there is deliberately no `Face` variant
/// and no three-master shape (ADR-0008 D2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TetraHangingNode {
    /// The constrained (slave) vertex.
    pub vertex: VertexId,
    /// The two unconstrained (master) vertices, in no particular order.
    pub masters: [VertexId; 2],
}

/// Active-cell nonconforming tetrahedral mesh (RFC-0005 §4).
///
/// All typed IDs are index-based and valid only for this mesh instance.
/// `cells` holds the active leaves, `parent_cells` is parallel level-scoped
/// provenance (not a cell level), and `face_splits` is explicit canonical
/// face provenance: three split edges do not imply a split face. The split
/// maps and their inverse are checked reciprocally by [`validate`](Self::validate).
#[derive(Debug, Clone)]
pub struct NonconformingTetraMesh {
    /// All vertices: original vertices followed by edge midpoints.
    pub vertices: Vec<Point3>,
    /// Active (leaf) cells only, positively oriented.
    pub cells: Vec<[VertexId; 4]>,
    /// Per active cell, level-scoped provenance parallel to `cells`.
    pub parent_cells: Vec<CellId>,
    /// Canonical (sorted) split-edge key to its midpoint vertex.
    pub edge_splits: BTreeMap<(VertexId, VertexId), VertexId>,
    /// Per midpoint vertex, its two sorted master vertices; inverse of `edge_splits`.
    pub edge_midpoint_parents: BTreeMap<VertexId, (VertexId, VertexId)>,
    /// Canonical (sorted) keys of faces adjacent to a refined tetra.
    pub face_splits: BTreeSet<[VertexId; 3]>,
    /// Edge-midpoint slaves only; no face-centroid or interior rule exists.
    pub hanging: Vec<TetraHangingNode>,
    /// Outward-oriented exterior face triples.
    pub boundary_faces: Vec<[VertexId; 3]>,
    /// Unique exterior vertices.
    pub boundary_vertices: Vec<VertexId>,
    /// Count of level-0 vertices.
    pub original_vertices: usize,
}

impl NonconformingTetraMesh {
    /// Check the structural and geometric invariants documented on the mesh.
    ///
    /// Because all fields are public, later API entry points re-run this guard
    /// before deriving constraints or interfaces from it. Active cells must be
    /// non-empty, unique and pass [`AffineTet::new`]; split maps and their
    /// inverse must agree in both directions; a face split requires all three
    /// canonical edge splits (but not the converse); and every hanging slave
    /// must be a real affine midpoint present in both split maps, with its
    /// masters matching the recorded inverse. The hanging list must also equal
    /// the set re-derived from active cell edges and the split map, so neither
    /// a missing interface slave nor an extra one on a fully fine interface is
    /// accepted. Geometric conformity and nonoverlap remain caller obligations.
    pub fn validate(&self) -> Result<()> {
        let n = self.vertices.len();
        if self.original_vertices > n {
            return Err(error("original vertex count exceeds vertex list"));
        }
        if self.cells.is_empty() {
            return Err(error("mesh must contain cells"));
        }
        if self.parent_cells.len() != self.cells.len() {
            return Err(error("parent_cells is not parallel to cells"));
        }
        if self
            .vertices
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
        {
            return Err(error("nonfinite vertex coordinate"));
        }
        let in_range = |v: VertexId| v.0 < n;

        let mut unique_cells = BTreeSet::new();
        for cell in &self.cells {
            if cell.iter().any(|&v| !in_range(v)) {
                return Err(error("cell vertex id out of range"));
            }
            let mut sorted = *cell;
            sorted.sort();
            if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(error("repeated cell vertex"));
            }
            if !unique_cells.insert(sorted) {
                return Err(error("duplicate cell"));
            }
            // No TetMesh view: its inferred boundary would be wrong on a
            // hanging interface. The local affine check is the same guard.
            AffineTet::new([
                self.vertices[cell[0].0],
                self.vertices[cell[1].0],
                self.vertices[cell[2].0],
                self.vertices[cell[3].0],
            ])?;
        }

        // Forward direction: every forward split has exactly one inverse
        // entry whose masters are the same sorted key.
        let mut split_midpoints = BTreeSet::new();
        for (&(a, b), &mid) in &self.edge_splits {
            if a == b || a > b || !in_range(a) || !in_range(b) || !in_range(mid) {
                return Err(error("invalid canonical edge split"));
            }
            if mid == a || mid == b {
                return Err(error("edge split midpoint equals an endpoint"));
            }
            if self.edge_midpoint_parents.get(&mid) != Some(&(a, b)) {
                return Err(error("edge split midpoint has no matching parents"));
            }
            if !split_midpoints.insert(mid) {
                return Err(error("midpoint used by multiple edge splits"));
            }
        }
        // Reverse direction: a hand-built inverse entry without a forward
        // split must fail, and the stored masters must canonicalize to it.
        for (&mid, &(a, b)) in &self.edge_midpoint_parents {
            if a == b || !in_range(mid) || !in_range(a) || !in_range(b) {
                return Err(error("invalid midpoint parent ids"));
            }
            if self.edge_splits.get(&edge_key(a, b)) != Some(&mid) {
                return Err(error("midpoint parents disagree with edge splits"));
            }
        }

        // One direction only: three split edges do not imply a split face.
        for &face in &self.face_splits {
            if face_key(face) != face
                || face[0] == face[1]
                || face[0] == face[2]
                || face[1] == face[2]
                || face.iter().any(|&v| !in_range(v))
            {
                return Err(error("invalid canonical face split"));
            }
            for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[0], face[2])]
                .iter()
                .copied()
            {
                if !self.edge_splits.contains_key(&edge_key(a, b)) {
                    return Err(error("face split is missing a canonical edge split"));
                }
            }
        }

        let mut slaves = BTreeSet::new();
        for h in &self.hanging {
            if h.masters[0] == h.masters[1]
                || !in_range(h.vertex)
                || !in_range(h.masters[0])
                || !in_range(h.masters[1])
            {
                return Err(error("invalid hanging node ids"));
            }
            if !slaves.insert(h.vertex) {
                return Err(error("duplicate hanging node slave"));
            }
            if !split_midpoints.contains(&h.vertex) {
                return Err(error("hanging node is not a split midpoint"));
            }
            let parents = self
                .edge_midpoint_parents
                .get(&h.vertex)
                .ok_or_else(|| error("hanging node has no midpoint parents"))?;
            if edge_key(h.masters[0], h.masters[1]) != *parents {
                return Err(error("hanging node masters disagree with midpoint parents"));
            }
            if !is_affine_midpoint(
                self.vertices[h.vertex.0],
                self.vertices[h.masters[0].0],
                self.vertices[h.masters[1].0],
            ) {
                return Err(error(
                    "hanging node is not the affine midpoint of its masters",
                ));
            }
        }

        // Converse of the checks above: derive the required slaves exactly as
        // `refine`/`coarsen` do, from active cell edges and the split map. A
        // split key alone is not enough (three split edges may leave a face
        // unsplit), and no slave may be invented on a fully fine interface.
        // The per-entry loop already ties each stored master pair to the
        // reciprocal split maps, so comparing slave ids also compares masters.
        let expected: BTreeSet<VertexId> = discover_hanging(&self.cells, &self.edge_splits)?
            .into_iter()
            .map(|h| h.vertex)
            .collect();
        let actual: BTreeSet<VertexId> = self.hanging.iter().map(|h| h.vertex).collect();
        if expected.difference(&actual).next().is_some() {
            return Err(error("active interface midpoint is missing from hanging"));
        }
        if actual.difference(&expected).next().is_some() {
            return Err(error("hanging node is not an active interface midpoint"));
        }

        let mut unique_faces = BTreeSet::new();
        for &face in &self.boundary_faces {
            if face[0] == face[1]
                || face[0] == face[2]
                || face[1] == face[2]
                || face.iter().any(|&v| !in_range(v))
            {
                return Err(error("invalid boundary face ids"));
            }
            // Orientation may differ, but the same three vertices cannot
            // describe two exterior faces of one mesh.
            if !unique_faces.insert(face_key(face)) {
                return Err(error("duplicate boundary face"));
            }
        }
        if self.boundary_vertices.iter().any(|&v| !in_range(v)) {
            return Err(error("boundary vertex id out of range"));
        }
        // These public lists feed the example's Dirichlet set, so they must
        // describe the same boundary: a listed vertex must occur on an
        // exterior face, and every exterior-face vertex must be listed.
        let face_vertices: BTreeSet<VertexId> = self
            .boundary_faces
            .iter()
            .flat_map(|face| face.iter().copied())
            .collect();
        if self
            .boundary_vertices
            .iter()
            .any(|&v| !face_vertices.contains(&v))
        {
            return Err(error("boundary vertex is not on any boundary face"));
        }
        let listed_vertices: BTreeSet<VertexId> = self.boundary_vertices.iter().copied().collect();
        if face_vertices.difference(&listed_vertices).next().is_some() {
            return Err(error(
                "boundary face vertex is missing from boundary_vertices",
            ));
        }
        Ok(())
    }
}

/// Return the id of an edge midpoint, reusing an existing canonical split.
///
/// The forward and inverse split maps are updated together, so every midpoint
/// recorded here is a valid two-master hanging candidate. A pre-existing key
/// with a missing or mismatched inverse is rejected rather than duplicated.
fn midpoint_vertex(
    vertices: &mut Vec<Point3>,
    edge_splits: &mut BTreeMap<(VertexId, VertexId), VertexId>,
    midpoint_parents: &mut BTreeMap<VertexId, (VertexId, VertexId)>,
    a: VertexId,
    b: VertexId,
) -> Result<VertexId> {
    let key = edge_key(a, b);
    if let Some(&id) = edge_splits.get(&key) {
        if midpoint_parents.get(&id) != Some(&key) {
            return Err(error("edge split has no matching midpoint parents"));
        }
        return Ok(id);
    }
    let p = vertices
        .get(a.0)
        .ok_or_else(|| error("edge endpoint out of bounds"))?;
    let q = vertices
        .get(b.0)
        .ok_or_else(|| error("edge endpoint out of bounds"))?;
    let point = Point3::new(
        0.5 * p.x + 0.5 * q.x,
        0.5 * p.y + 0.5 * q.y,
        0.5 * p.z + 0.5 * q.z,
    )?;
    let _ = vertices
        .len()
        .checked_add(1)
        .ok_or_else(|| error("vertex index overflow"))?;
    let id = VertexId(vertices.len());
    vertices.push(point);
    midpoint_parents.insert(id, key);
    edge_splits.insert(key, id);
    Ok(id)
}

/// The six undirected edges of a tetrahedron, as canonical pairs.
fn cell_edges(cell: [VertexId; 4]) -> [(VertexId, VertexId); 6] {
    let [a, b, c, d] = cell;
    [
        edge_key(a, b),
        edge_key(a, c),
        edge_key(a, d),
        edge_key(b, c),
        edge_key(b, d),
        edge_key(c, d),
    ]
}

/// Select the shortest of the three octahedron diagonals, ties by local order.
///
/// Each option joins two *existing* opposite edge midpoints and lists the
/// four remaining midpoints in ring order. The choice mirrors
/// `src/tetra_refinement.rs:80-102` and never creates a new vertex.
fn shortest_diagonal(
    vertices: &[Point3],
    options: [(VertexId, VertexId, [VertexId; 4]); 3],
) -> Result<(VertexId, VertexId, [VertexId; 4])> {
    let length = |a: VertexId, b: VertexId| -> Result<f64> {
        let p = vertices
            .get(a.0)
            .ok_or_else(|| error("octahedron endpoint out of bounds"))?;
        let q = vertices
            .get(b.0)
            .ok_or_else(|| error("octahedron endpoint out of bounds"))?;
        Ok((p.x - q.x).hypot(p.y - q.y).hypot(p.z - q.z))
    };
    let mut selected = options[0];
    let mut shortest = length(selected.0, selected.1)?;
    for &choice in &options[1..] {
        let candidate = length(choice.0, choice.1)?;
        if candidate < shortest {
            selected = choice;
            shortest = candidate;
        }
    }
    if !shortest.is_finite() || shortest <= 0.0 {
        return Err(error("invalid octahedron diagonal"));
    }
    Ok(selected)
}

/// Return `cell` with positive orientation, or `Err` if neither order is valid.
fn oriented_child(vertices: &[Point3], mut cell: [VertexId; 4]) -> Result<[VertexId; 4]> {
    let child_points = |cell: [VertexId; 4]| -> Result<[Point3; 4]> {
        let points = cell.map(|v| {
            vertices
                .get(v.0)
                .copied()
                .ok_or_else(|| error("child vertex out of bounds"))
        });
        let [p, q, r, s] = points;
        Ok([p?, q?, r?, s?])
    };
    if AffineTet::new(child_points(cell)?).is_ok() {
        return Ok(cell);
    }
    cell.swap(0, 1);
    AffineTet::new(child_points(cell)?)?;
    Ok(cell)
}

/// Collect the two-master hanging rules on an interface edge and all its
/// deeper sub-edges (RFC-0001 §3).
///
/// The walk is iterative with a visited set: a level difference of *k* yields
/// a chain of midpoint keys, but deep chains cannot exhaust the stack and a
/// malformed split map cannot loop. A midpoint is emitted only for a key that
/// is actually present in `edge_splits`, so no face-centroid or interior slave
/// can be invented here. Masters may themselves be earlier slaves, which is
/// how chained averages arise without a new constraint shape.
fn collect_subedges(
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    hanging: &mut BTreeMap<VertexId, TetraHangingNode>,
    a: VertexId,
    b: VertexId,
) -> Result<()> {
    let mut pending = vec![(a, b)];
    let mut seen = BTreeSet::new();
    while let Some((x, y)) = pending.pop() {
        let (lo, hi) = edge_key(x, y);
        if !seen.insert((lo, hi)) {
            continue;
        }
        if let Some(&mid) = edge_splits.get(&(lo, hi)) {
            if mid == lo || mid == hi {
                continue;
            }
            let node = TetraHangingNode {
                vertex: mid,
                masters: [lo, hi],
            };
            match hanging.get(&mid) {
                Some(existing) if *existing != node => {
                    return Err(error("inconsistent hanging node masters"));
                }
                None => {
                    hanging.insert(mid, node);
                }
                _ => {}
            }
            pending.push((lo, mid));
            pending.push((mid, hi));
        }
    }
    Ok(())
}

/// Re-derive every hanging rule from the active cells and the cumulative split
/// map (RFC-0001 §3, RFC-0005 §4).
///
/// An active edge is a coarse/fine interface exactly when its canonical key is
/// split; no cell level is inferred from `parent_cells`. Roots are expanded by
/// [`collect_subedges`], so unbalanced chains of arbitrary depth are reused
/// recursively and terminate.
fn discover_hanging(
    cells: &[[VertexId; 4]],
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
) -> Result<Vec<TetraHangingNode>> {
    let mut roots = BTreeSet::new();
    for &cell in cells {
        for key in cell_edges(cell).iter().copied() {
            if edge_splits.contains_key(&key) {
                roots.insert(key);
            }
        }
    }
    let mut hanging = BTreeMap::new();
    for (a, b) in roots {
        collect_subedges(edge_splits, &mut hanging, a, b)?;
    }
    Ok(hanging.into_values().collect())
}

/// Derive the exterior sub-faces of a level iteratively (RFC-0005 §4).
///
/// Exterior faces keep the orientation inherited from their parent face; a
/// face listed in `face_splits` is split into the four midpoint-only triangles
/// of `src/tetra_refinement.rs:134`. Each sub-face is checked again so a face
/// refined at an earlier level and then split further on one side is expanded
/// until only leaf faces remain. The visited set bounds malformed split maps,
/// and sub-faces always use midpoints from `edge_splits`: no centroid is ever
/// created. Returns the oriented leaves, their parent face ids and the unique
/// exterior vertices.
fn split_boundary_faces(
    parent_boundary: &[[VertexId; 3]],
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    face_splits: &BTreeSet<[VertexId; 3]>,
) -> Result<(Vec<[VertexId; 3]>, Vec<BoundaryFaceId>, BTreeSet<VertexId>)> {
    let mut oriented = Vec::new();
    let mut parents = Vec::new();
    let mut boundary_set = BTreeSet::new();
    for (i, &face) in parent_boundary.iter().enumerate() {
        let parent = BoundaryFaceId(i);
        let mut pending = vec![face];
        let mut seen = BTreeSet::new();
        while let Some(current) = pending.pop() {
            let key = face_key(current);
            if !seen.insert(key) {
                continue;
            }
            if face_splits.contains(&key) {
                let ab = *edge_splits
                    .get(&edge_key(current[0], current[1]))
                    .ok_or_else(|| error("split boundary face is missing an edge midpoint"))?;
                let bc = *edge_splits
                    .get(&edge_key(current[1], current[2]))
                    .ok_or_else(|| error("split boundary face is missing an edge midpoint"))?;
                let ca = *edge_splits
                    .get(&edge_key(current[2], current[0]))
                    .ok_or_else(|| error("split boundary face is missing an edge midpoint"))?;
                if ab == bc || ab == ca || bc == ca {
                    return Err(error("degenerate split boundary face"));
                }
                pending.push([current[0], ab, ca]);
                pending.push([ab, current[1], bc]);
                pending.push([ca, bc, current[2]]);
                pending.push([ab, bc, ca]);
            } else {
                oriented.push(current);
                parents.push(parent);
                boundary_set.extend(current.iter().copied());
            }
        }
    }
    Ok((oriented, parents, boundary_set))
}

/// Rotate an oriented face so its smallest vertex id comes first.
///
/// Only cyclic rotations are allowed: reversing would flip the face normal and
/// silently change boundary orientation during coarsening.
fn rotate_face_min(face: [VertexId; 3]) -> [VertexId; 3] {
    if face[0] <= face[1] && face[0] <= face[2] {
        face
    } else if face[1] <= face[0] && face[1] <= face[2] {
        [face[1], face[2], face[0]]
    } else {
        [face[2], face[0], face[1]]
    }
}

/// Orient `target` like `reference` without changing its cyclic order.
///
/// Boundary faces keep their inherited outward normal across a coarsening, so
/// the ancestor of a sub-face must be rotated (never reversed) to match it.
fn orient_face_like(
    reference: [VertexId; 3],
    target: [VertexId; 3],
    vertices: &[Point3],
) -> Result<[VertexId; 3]> {
    let normal = |face: [VertexId; 3]| -> Result<[f64; 3]> {
        let point = |v: VertexId| -> Result<Point3> {
            vertices
                .get(v.0)
                .copied()
                .ok_or_else(|| error("boundary vertex out of bounds"))
        };
        let p = point(face[0])?;
        let q = point(face[1])?;
        let r = point(face[2])?;
        let u = [q.x - p.x, q.y - p.y, q.z - p.z];
        let w = [r.x - p.x, r.y - p.y, r.z - p.z];
        let n = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        if n.iter().any(|value| !value.is_finite()) || n[0] == 0.0 && n[1] == 0.0 && n[2] == 0.0 {
            return Err(error("degenerate boundary face during coarsening"));
        }
        Ok(n)
    };
    let original = normal(reference)?;
    let forward = normal(target)?;
    let backward = normal([target[0], target[2], target[1]])?;
    let dot = |n: [f64; 3]| -> Result<f64> {
        let value = original[0] * n[0] + original[1] * n[1] + original[2] * n[2];
        if !value.is_finite() {
            return Err(error("nonfinite boundary orientation check"));
        }
        Ok(value)
    };
    if dot(forward)? >= dot(backward)? {
        Ok(target)
    } else {
        Ok([target[0], target[2], target[1]])
    }
}

/// Collapse a current boundary sub-face to its ancestor at the coarsened level.
///
/// Only midpoints that the coarsening removes are expanded, recursively, into
/// their two masters from [`NonconformingTetraMesh::edge_midpoint_parents`].
/// Earlier-level midpoints stay: the result is the face of the restored parent
/// (or the unchanged face of a surviving cell). The expansion yields three
/// distinct ancestors; their cyclic order is chosen by comparing the face
/// normal with the original sub-face, so inherited outward orientation is kept
/// without inferring boundaries from active-cell incidence. All arithmetic is
/// finite-checked and a degenerate normal is an error.
fn collapse_boundary_face(
    face: [VertexId; 3],
    removed: &BTreeSet<VertexId>,
    midpoint_parents: &BTreeMap<VertexId, (VertexId, VertexId)>,
    vertices: &[Point3],
) -> Result<[VertexId; 3]> {
    let mut expanded = Vec::new();
    let mut dedup = BTreeSet::new();
    let mut visited = BTreeSet::new();
    for &v in face.iter() {
        let mut pending = vec![v];
        while let Some(v) = pending.pop() {
            if !removed.contains(&v) {
                if dedup.insert(v) {
                    expanded.push(v);
                }
                continue;
            }
            if !visited.insert(v) {
                continue;
            }
            let (a, b) = *midpoint_parents
                .get(&v)
                .ok_or_else(|| error("removed boundary midpoint has no parents"))?;
            pending.push(b);
            pending.push(a);
        }
    }
    if expanded.len() != 3 {
        return Err(error("boundary face collapse did not yield three vertices"));
    }
    orient_face_like(face, [expanded[0], expanded[1], expanded[2]], vertices)
}

/// Find the face of a restored parent that contains a boundary sub-face.
///
/// Every vertex of a sub-face descends from the three parent-face corners
/// through midpoint keys, so the transitive midpoint roots of the sub-face are
/// a subset of that parent face. Surviving midpoints shared with a fine
/// neighbour are expanded too: after the parent is restored they are no longer
/// part of its exterior face, even though their split keys must stay for the
/// neighbour. Earlier-level midpoint corners of the parent are handled by the
/// same closure. A face not owned by any restored parent keeps its current
/// level's ancestor and is handled by [`collapse_boundary_face`].
fn restored_parent_face(
    face: [VertexId; 3],
    parents: &BTreeMap<CellId, [VertexId; 4]>,
    midpoint_parents: &BTreeMap<VertexId, (VertexId, VertexId)>,
) -> Result<Option<[VertexId; 3]>> {
    let mut roots = BTreeSet::new();
    for &v in face.iter() {
        let mut pending = vec![v];
        let mut visited = BTreeSet::new();
        while let Some(v) = pending.pop() {
            if let Some(&(a, b)) = midpoint_parents.get(&v) {
                if visited.insert(v) {
                    pending.push(a);
                    pending.push(b);
                }
            } else {
                roots.insert(v);
            }
        }
    }
    for corners in parents.values() {
        let cell: BTreeSet<VertexId> = corners.iter().copied().collect();
        if !roots.iter().all(|v| cell.contains(v)) {
            continue;
        }
        let mut matching = Vec::new();
        for i in 0..4 {
            let candidate = [
                corners[(i + 1) % 4],
                corners[(i + 2) % 4],
                corners[(i + 3) % 4],
            ];
            let face_vertices: BTreeSet<VertexId> = candidate.iter().copied().collect();
            if roots.iter().all(|v| face_vertices.contains(v)) {
                matching.push(candidate);
            }
        }
        if matching.len() != 1 {
            return Err(error("ambiguous restored parent boundary face"));
        }
        return Ok(Some(matching[0]));
    }
    Ok(None)
}

/// Reconstruct the eight child vertex sets from a restored parent's provenance.
///
/// All six canonical edge midpoints must exist in `edge_splits`. The stored
/// octahedron diagonal is matched against the three choices used by
/// `src/tetra_refinement.rs:80-112`; the diagonal joins two already existing
/// edge midpoints, so no interior node has to be recovered. Coarsening compares
/// these sets with the active children before restoring the parent, catching
/// stale or missing provenance rather than silently rebuilding the wrong cell.
fn children_from_provenance(
    parent: [VertexId; 4],
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    diagonal: (VertexId, VertexId),
) -> Result<[[VertexId; 4]; 8]> {
    let [a, b, c, d] = parent;
    let midpoint = |x: VertexId, y: VertexId| -> Result<VertexId> {
        edge_splits
            .get(&edge_key(x, y))
            .copied()
            .ok_or_else(|| error("restored parent is missing an edge midpoint"))
    };
    let ab = midpoint(a, b)?;
    let ac = midpoint(a, c)?;
    let ad = midpoint(a, d)?;
    let bc = midpoint(b, c)?;
    let bd = midpoint(b, d)?;
    let cd = midpoint(c, d)?;
    let options = [
        ((ab, cd), [ac, ad, bd, bc]),
        ((ac, bd), [ab, ad, cd, bc]),
        ((ad, bc), [ab, ac, cd, bd]),
    ];
    let matched = options
        .iter()
        .find(|&&(ends, _)| ends == diagonal || (ends.0 == diagonal.1 && ends.1 == diagonal.0));
    let &(ends, ring) = matched.ok_or_else(|| error("octahedron diagonal provenance is stale"))?;
    let (e, f) = ends;
    Ok([
        [a, ab, ac, ad],
        [b, ab, bc, bd],
        [c, ac, bc, cd],
        [d, ad, bd, cd],
        [e, f, ring[0], ring[1]],
        [e, f, ring[1], ring[2]],
        [e, f, ring[2], ring[3]],
        [e, f, ring[3], ring[0]],
    ])
}

/// One local eight-child red-refinement transition (RFC-0005 §4, §6).
///
/// Marked active cells are replaced by exactly eight children: four corners
/// and four around a shortest diagonal of the central octahedron. Only the six
/// canonical edge midpoints are created — there is no interior node and no
/// face-centroid node (ADR-0008 D2). The resulting mesh is active-only and
/// carries explicit edge/face split provenance; all typed IDs are level-scoped
/// and stale after any structural change.
#[derive(Debug, Clone)]
pub struct NonconformingTetraRefinement {
    mesh: NonconformingTetraMesh,
    /// Sibling groups of this transition, keyed by the parent cell id in the
    /// previous level. Unmarked cells have no entry.
    children: BTreeMap<CellId, [CellId; 8]>,
    /// Oriented parent corners of each refined cell, for exact restoration.
    parent_vertices: BTreeMap<CellId, [VertexId; 4]>,
    /// Opposite midpoint pair joined by each octahedron diagonal.
    octahedron_diagonals: BTreeMap<CellId, (VertexId, VertexId)>,
    /// Midpoints newly introduced by each sibling group; a midpoint reused
    /// from an earlier level belongs to no group and must survive coarsening.
    introduced_midpoints: BTreeMap<CellId, BTreeSet<VertexId>>,
    /// Canonical face keys newly added to `face_splits` by each sibling group.
    /// A face split by an earlier level belongs to no group here and must
    /// survive coarsening, even if the same key is reintroduced by this level.
    introduced_face_splits: BTreeMap<CellId, BTreeSet<[VertexId; 3]>>,
    /// Oriented exterior faces of the previous level.
    oriented_boundary_faces: Vec<[VertexId; 3]>,
    /// Parent face id of each exterior face in the new level.
    parent_boundary_faces: Vec<BoundaryFaceId>,
    original_vertices: usize,
}

impl NonconformingTetraRefinement {
    /// Build the first transition from a conforming affine [`TetMesh`].
    ///
    /// Duplicate, out-of-range and empty markings are rejected. Every marked
    /// cell contributes exactly eight children; the six edge midpoints per
    /// cell are shared across refined neighbours through their canonical keys.
    /// Boundary faces are inherited from the parent's own oriented faces and
    /// geometry, never inferred from active-cell incidence. The result is
    /// validated before it is returned.
    pub fn new(parent: &TetMesh, marked: &[CellId]) -> Result<Self> {
        let mut boundary = Vec::with_capacity(parent.boundary_faces().len());
        for i in 0..parent.boundary_faces().len() {
            let face = BoundaryFaceId(i);
            boundary.push(parent.boundary_face_geometry(face)?.vertices);
        }
        Self::from_parts(
            parent.vertices(),
            parent.cells(),
            marked,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeSet::new(),
            &boundary,
            parent.vertices().len(),
        )
    }

    /// Add one refinement level, leaving this transition unchanged.
    ///
    /// Only the marked active cells are split into the same eight children as
    /// [`new`](Self::new), with a stored shortest octahedron diagonal per
    /// group. Canonical midpoint keys from earlier levels or refined neighbours
    /// are reused, so no edge ever receives a second midpoint and the forward
    /// and inverse split maps stay reciprocal. Explicit `face_splits` keys are
    /// preserved and extended from the four faces of each refined cell; three
    /// split edges alone never turn a face into a split face (RFC-0005 §3).
    ///
    /// Pre-existing hanging interfaces are walked iteratively with a visited
    /// set: an unbalanced chain of depth *k* recursively reuses its midpoint
    /// keys, terminates on malformed split maps and cannot exhaust the stack
    /// (RFC-0001 §3). Sub-faces are derived the same way from `edge_splits`.
    /// Every discovered slave is a real affine midpoint with exactly two
    /// masters; a master may be an earlier slave, producing chained averages
    /// without any new constraint type, three-master rule or `Face` variant.
    ///
    /// There is deliberately **no 2:1 neighbour balancing** (RFC-0001 §5,
    /// ADR-0004). On deep or branching unbalanced interfaces the two-master
    /// rules expand through `AffineConstraints::close`, and a row can widen
    /// beyond two entries: that constraint-row-fill and conditioning risk is
    /// documented in RFC-0001 §13 rather than hidden by neighbour expansion.
    /// One DoF per vertex, hanging midpoints included, remains the only
    /// numbering assumption; `DofHandler::from_vertex_count` is the sole seam.
    ///
    /// Empty, duplicate and out-of-range markings are rejected. The mesh is
    /// validated on entry and the candidate is validated again before return.
    ///
    /// # ID invalidation
    ///
    /// Cells and boundary faces are renumbered by the active-cell rebuild and
    /// new midpoints are appended, so **all** `VertexId`, `CellId`, `DofId` and
    /// `BoundaryFaceId` values from the input transition are stale afterwards
    /// (ADR-0003 §4). Callers must re-solve on the returned mesh instead of
    /// reusing IDs or solution vectors from the previous level.
    pub fn refine(&self, marked: &[CellId]) -> Result<Self> {
        self.mesh.validate()?;
        if self.parent_boundary_faces.len() != self.mesh.boundary_faces.len()
            || self.oriented_boundary_faces != self.mesh.boundary_faces
        {
            return Err(error("boundary provenance disagrees with mesh"));
        }
        for (&parent, group) in &self.children {
            for &child in group {
                if self.mesh.parent_cells.get(child.0) != Some(&parent) {
                    return Err(error("stale sibling group provenance"));
                }
            }
            if self.parent_vertices.get(&parent).is_none()
                || self.octahedron_diagonals.get(&parent).is_none()
                || self.introduced_face_splits.get(&parent).is_none()
            {
                return Err(error("sibling group is missing refinement provenance"));
            }
        }
        for mid in self.introduced_midpoints.values().flatten() {
            if !self.mesh.edge_midpoint_parents.contains_key(mid) {
                return Err(error("introduced midpoint missing from split provenance"));
            }
        }
        Self::from_parts(
            &self.mesh.vertices,
            &self.mesh.cells,
            marked,
            &self.mesh.edge_splits,
            &self.mesh.edge_midpoint_parents,
            &self.mesh.face_splits,
            &self.oriented_boundary_faces,
            self.original_vertices,
        )
    }

    /// Shared construction for the first and every later transition.
    ///
    /// The cumulative split maps and explicit face keys of the parent level are
    /// carried in, so midpoint reuse, chained hanging rules and recursive
    /// boundary sub-faces work identically at every level. All provenance is
    /// rebuilt for this transition only; earlier transitions stay immutable.
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        parent_vertices: &[Point3],
        parent_cells: &[[VertexId; 4]],
        marked: &[CellId],
        parent_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
        parent_midpoint_parents: &BTreeMap<VertexId, (VertexId, VertexId)>,
        parent_face_splits: &BTreeSet<[VertexId; 3]>,
        parent_boundary: &[[VertexId; 3]],
        original_vertices: usize,
    ) -> Result<Self> {
        if marked.is_empty() {
            return Err(error("empty refinement marking"));
        }
        if original_vertices > parent_vertices.len() {
            return Err(error("original vertex count exceeds vertex list"));
        }
        let mut marks = BTreeSet::new();
        for &id in marked {
            if !marks.insert(id) {
                return Err(error("duplicate marked cell"));
            }
            if id.0 >= parent_cells.len() {
                return Err(error("marked cell index out of bounds"));
            }
        }
        let extra_cells = marks
            .len()
            .checked_mul(7)
            .ok_or_else(|| error("refinement size overflow"))?;
        let cell_capacity = parent_cells
            .len()
            .checked_add(extra_cells)
            .ok_or_else(|| error("refinement size overflow"))?;
        let extra_vertices = marks
            .len()
            .checked_mul(6)
            .ok_or_else(|| error("refinement size overflow"))?;
        let vertex_capacity = parent_vertices
            .len()
            .checked_add(extra_vertices)
            .ok_or_else(|| error("refinement size overflow"))?;

        let mut vertices = Vec::with_capacity(vertex_capacity);
        vertices.extend_from_slice(parent_vertices);
        let mut edge_splits = parent_splits.clone();
        let mut midpoint_parents = parent_midpoint_parents.clone();
        let mut face_splits = parent_face_splits.clone();
        let mut cells = Vec::with_capacity(cell_capacity);
        let mut parent_cells_out = Vec::with_capacity(cell_capacity);
        let mut children = BTreeMap::new();
        let mut parent_vertices_out = BTreeMap::new();
        let mut octahedron_diagonals = BTreeMap::new();
        let mut introduced_midpoints = BTreeMap::new();
        let mut introduced_face_splits: BTreeMap<CellId, BTreeSet<[VertexId; 3]>> = BTreeMap::new();

        for (i, &cell) in parent_cells.iter().enumerate() {
            let parent_id = CellId(i);
            if !marks.contains(&parent_id) {
                cells.push(cell);
                parent_cells_out.push(parent_id);
                continue;
            }
            let [a, b, c, d] = cell;
            let mut introduced = BTreeSet::new();
            let mut midpoints = [VertexId(0); 6];
            for (slot, (x, y)) in cell_edges(cell).iter().copied().enumerate() {
                let reused = edge_splits.contains_key(&(x, y));
                midpoints[slot] =
                    midpoint_vertex(&mut vertices, &mut edge_splits, &mut midpoint_parents, x, y)?;
                if !reused {
                    introduced.insert(midpoints[slot]);
                }
            }
            let [ab, ac, ad, bc, bd, cd] = midpoints;
            let (e, f, ring) = shortest_diagonal(
                &vertices,
                [
                    (ab, cd, [ac, ad, bd, bc]),
                    (ac, bd, [ab, ad, cd, bc]),
                    (ad, bc, [ab, ac, cd, bd]),
                ],
            )?;
            octahedron_diagonals.insert(parent_id, (e, f));

            let start = cells.len();
            let _ = start
                .checked_add(7)
                .ok_or_else(|| error("cell index overflow"))?;
            for child in [
                [a, ab, ac, ad],
                [b, ab, bc, bd],
                [c, ac, bc, cd],
                [d, ad, bd, cd],
                [e, f, ring[0], ring[1]],
                [e, f, ring[1], ring[2]],
                [e, f, ring[2], ring[3]],
                [e, f, ring[3], ring[0]],
            ] {
                cells.push(oriented_child(&vertices, child)?);
                parent_cells_out.push(parent_id);
            }
            children.insert(
                parent_id,
                [
                    CellId(start),
                    CellId(start + 1),
                    CellId(start + 2),
                    CellId(start + 3),
                    CellId(start + 4),
                    CellId(start + 5),
                    CellId(start + 6),
                    CellId(start + 7),
                ],
            );
            parent_vertices_out.insert(parent_id, cell);
            introduced_midpoints.insert(parent_id, introduced);
            // Every face of a refined tetra is split. Sub-faces are derived
            // from the key and its three edge midpoints, never from a centroid.
            // Record ownership so coarsening can drop exactly these keys when
            // no surviving refined cell still needs the face split.
            for face in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
                let key = face_key(face);
                face_splits.insert(key);
                introduced_face_splits
                    .entry(parent_id)
                    .or_default()
                    .insert(key);
            }
        }

        // A split edge is a coarse/fine interface exactly when it is an edge of
        // an active cell. The iterative walk reuses all pre-existing split keys
        // and adds one two-master rule per interface sub-edge; midpoints shared
        // only by fine cells stay unconstrained.
        let hanging = discover_hanging(&cells, &edge_splits)?;

        // Exterior faces inherit both orientation and parent lineage. Split
        // faces expand iteratively into four midpoint-only sub-faces, including
        // faces split further at a later level.
        let (oriented_boundary_faces, parent_boundary_faces, boundary_set) =
            split_boundary_faces(parent_boundary, &edge_splits, &face_splits)?;

        let mesh = NonconformingTetraMesh {
            vertices,
            cells,
            parent_cells: parent_cells_out,
            edge_splits,
            edge_midpoint_parents: midpoint_parents,
            face_splits,
            hanging,
            boundary_faces: oriented_boundary_faces.clone(),
            boundary_vertices: boundary_set.into_iter().collect(),
            original_vertices,
        };
        mesh.validate()?;
        for (&id, group) in &children {
            for &child in group {
                if mesh.parent_cells.get(child.0) != Some(&id) {
                    return Err(error("sibling group disagrees with cell provenance"));
                }
            }
            if parent_vertices_out.get(&id).is_none()
                || octahedron_diagonals.get(&id).is_none()
                || introduced_face_splits.get(&id).is_none()
            {
                return Err(error("sibling group is missing refinement provenance"));
            }
        }
        for mid in introduced_midpoints.values().flatten() {
            if !mesh.edge_midpoint_parents.contains_key(mid) {
                return Err(error("introduced midpoint missing from split provenance"));
            }
        }
        if parent_boundary_faces.len() != oriented_boundary_faces.len() {
            return Err(error("boundary face provenance is not parallel"));
        }
        Ok(Self {
            mesh,
            children,
            parent_vertices: parent_vertices_out,
            octahedron_diagonals,
            introduced_midpoints,
            introduced_face_splits,
            oriented_boundary_faces,
            parent_boundary_faces,
            original_vertices,
        })
    }

    /// The refined-level mesh: active cells and cross-level split provenance.
    pub fn mesh(&self) -> &NonconformingTetraMesh {
        &self.mesh
    }

    /// The eight children of a refined parent, in construction order.
    ///
    /// Returns `Err` for a carried (unrefined) cell or an out-of-range id.
    pub fn children(&self, parent: CellId) -> Result<[CellId; 8]> {
        self.children
            .get(&parent)
            .copied()
            .ok_or_else(|| error("cell has no refined children"))
    }

    /// Parent id of an active cell, in the previous level's cell numbering.
    pub fn parent_cell(&self, child: CellId) -> Result<CellId> {
        self.mesh
            .parent_cells
            .get(child.0)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Parent boundary face of an exterior face in this level.
    pub fn parent_boundary_face(&self, child: BoundaryFaceId) -> Result<BoundaryFaceId> {
        self.parent_boundary_faces
            .get(child.0)
            .copied()
            .ok_or_else(|| error("boundary face index out of bounds"))
    }

    /// Build the two-master hanging rules of this level (RFC-0005 §3, §6).
    ///
    /// Every mesh field is public, so the full mesh guard is re-run first: a
    /// caller may have mutated split maps or a slave since validation. The
    /// local re-check below additionally requires reciprocal split maps in
    /// both directions and every slave to be a real midpoint with matching
    /// masters, so no rule can be derived from a half-populated map. Each slave
    /// gets exactly one `u_m = ½(u_a + u_b)` rule through the frozen
    /// [`AffineConstraints::add`]; duplicate slaves, out-of-range ids and
    /// nonfinite coefficients are surfaced as errors, never silently dropped.
    ///
    /// Flat tetra faces have no `ξη` cross term (`src/quad.rs:98-102` is the Q1
    /// contrast), so the two-master average is the exact affine P1 trace.
    /// Masters may themselves be slaves; [`AffineConstraints::close`] resolves
    /// those chains iteratively, so no weighted constraint type and no
    /// recursion is introduced here. Eight-child refinement creates only edge
    /// midpoints, so all four original corners stay free after `close` and no
    /// interior-DoF guard set is needed. A boundary vertex used as a slave is
    /// a solve-example caller guard (ADR-0007 D3), not a mesh invariant.
    pub fn hanging_constraints(&self) -> Result<AffineConstraints> {
        // Guard first: a previously validated mesh can have been mutated.
        self.mesh.validate()?;

        // Local re-guard: split maps must agree in both directions and each
        // slave must be a real midpoint with matching masters, even if the
        // mesh-level guard is later refactored.
        for (&(a, b), &mid) in &self.mesh.edge_splits {
            if self.mesh.edge_midpoint_parents.get(&mid) != Some(&(a, b)) {
                return Err(error("edge split has no matching midpoint parents"));
            }
        }
        for (&mid, &(a, b)) in &self.mesh.edge_midpoint_parents {
            if self.mesh.edge_splits.get(&edge_key(a, b)) != Some(&mid) {
                return Err(error("midpoint parents disagree with edge splits"));
            }
        }
        for h in &self.mesh.hanging {
            if self
                .mesh
                .edge_splits
                .get(&edge_key(h.masters[0], h.masters[1]))
                != Some(&h.vertex)
            {
                return Err(error("hanging node masters disagree with split maps"));
            }
        }

        let mut builder = AffineConstraints::new(self.mesh.vertices.len());
        for h in &self.mesh.hanging {
            builder.add(
                h.vertex.0,
                0.0,
                &[(h.masters[0].0, 0.5), (h.masters[1].0, 0.5)],
            )?;
        }
        Ok(builder)
    }

    /// Prolong a scalar P1 nodal field onto every vertex of this level.
    ///
    /// `values` is indexed by the full vertex list (one DoF per vertex,
    /// hanging midpoints included): coarse entries are copied to the result
    /// and each midpoint entry is replaced by the average of its two masters.
    /// A master may itself be a midpoint from an earlier level and may have a
    /// *higher* id than a midpoint it masters, so raw index order is not safe.
    /// Midpoints are resolved in topological order with an iterative visited
    /// set, mirroring [`AffineConstraints::close`]: a master is always resolved
    /// before its slave, a level-*k* chain transfers exactly by composition
    /// (`½(u_a + ½(u_a+u_b)) = 0.75u_a + 0.25u_b`) independently of the raw
    /// `hanging` order, and a cycle in the parent graph is an error.
    pub fn prolongate_p1(&self, values: &[f64]) -> Result<Vec<f64>> {
        self.mesh.validate()?;
        let n = self.mesh.vertices.len();
        if values.len() != n || values.iter().any(|v| !v.is_finite()) {
            return Err(error("invalid P1 nodal field for prolongation"));
        }
        let mut result = values.to_vec();

        // Only midpoint ids are unknown; original vertices keep their input
        // values. Dependencies are edges of the midpoint-parent graph.
        let midpoints: Vec<VertexId> = self.mesh.edge_midpoint_parents.keys().copied().collect();
        let midpoint_set: BTreeSet<VertexId> = midpoints.iter().copied().collect();
        let mut indegree: BTreeMap<VertexId, usize> = BTreeMap::new();
        let mut dependents: BTreeMap<VertexId, Vec<VertexId>> = BTreeMap::new();
        for &mid in &midpoints {
            let (a, b) = self.mesh.edge_midpoint_parents[&mid];
            let mut count = 0;
            for parent in [a, b] {
                if midpoint_set.contains(&parent) {
                    count += 1;
                    dependents.entry(parent).or_default().push(mid);
                }
            }
            indegree.insert(mid, count);
        }

        let mut ready: BTreeSet<VertexId> = midpoints
            .iter()
            .copied()
            .filter(|&mid| indegree[&mid] == 0)
            .collect();
        let mut resolved = 0usize;
        while let Some(&mid) = ready.iter().next() {
            ready.remove(&mid);
            let (a, b) = self.mesh.edge_midpoint_parents[&mid];
            let left = *result
                .get(a.0)
                .ok_or_else(|| error("midpoint master out of bounds"))?;
            let right = *result
                .get(b.0)
                .ok_or_else(|| error("midpoint master out of bounds"))?;
            let value = 0.5 * left + 0.5 * right;
            if !value.is_finite() {
                return Err(error("nonfinite interpolated P1 value"));
            }
            result[mid.0] = value;
            resolved += 1;
            for &next in dependents.get(&mid).into_iter().flatten() {
                let remaining = indegree
                    .get_mut(&next)
                    .ok_or_else(|| error("unknown midpoint dependency"))?;
                *remaining = remaining
                    .checked_sub(1)
                    .ok_or_else(|| error("invalid midpoint dependency count"))?;
                if *remaining == 0 {
                    ready.insert(next);
                }
            }
        }
        if resolved != midpoint_set.len() {
            return Err(error("cyclic midpoint parent graph in prolongation"));
        }
        Ok(result)
    }

    /// Restore the parents of fully marked sibling groups, one level per call.
    ///
    /// The mesh is validated at entry and an empty marking is `Err`. Active
    /// cells are grouped by their recorded previous-level parent: a group has
    /// either one carried cell or exactly eight children. A parent is restored
    /// only when all eight children are active and marked. A partial group, a
    /// marked child that was itself refined (and is therefore not active), a
    /// carried cell, or missing parent/diagonal/midpoint/face provenance is
    /// `Err` — this transition never coarsens silently or partially. The input
    /// is left unchanged and the result is validated before it is returned.
    ///
    /// Each restored parent's four corners and original orientation come from
    /// its stored provenance. The octahedron diagonal is checked against the
    /// three choices of `src/tetra_refinement.rs:80-112` and the eight
    /// reconstructed child vertex sets are compared with the active children:
    /// the diagonal joins two existing edge midpoints, so no interior node is
    /// invented.
    ///
    /// Only midpoints newly introduced by the restored groups are removal
    /// candidates. A candidate still used by a surviving cell (or needed by a
    /// retained split key) survives, as does every midpoint reused from an
    /// earlier level. Split keys referencing a removed midpoint are dropped in
    /// both directions and explicit `face_splits` keys are retained while a
    /// surviving refined cell or surviving boundary midpoint still needs them;
    /// no cell, hanging rule or split-map entry is left pointing at a removed
    /// midpoint. Hanging rules and exterior faces are re-derived from the
    /// surviving cells and split keys, never from the old hanging list.
    /// Exterior faces are collapsed through the removed midpoints with their
    /// inherited outward orientation; no `TetMesh::new` view is built over the
    /// active cells because it would infer false boundary faces. There is
    /// deliberately no 2:1 neighbour balancing.
    ///
    /// # ID invalidation
    ///
    /// Vertices are compacted and every map, set, sibling group and provenance
    /// entry is renumbered with the same vertex map, while cell and boundary
    /// face ids follow the rebuilt active-cell order. **All** `VertexId`,
    /// `CellId`, `DofId` and `BoundaryFaceId` values from the input are stale
    /// after this structural change (ADR-0003 §4); callers must discard marks,
    /// solution vectors and DoF numbering from the old mesh and re-solve on the
    /// returned mesh.
    pub fn coarsen(&self, marked: &[CellId]) -> Result<Self> {
        self.mesh.validate()?;
        if marked.is_empty() {
            return Err(error("empty coarsening marking"));
        }
        if self.original_vertices != self.mesh.original_vertices {
            return Err(error("original vertex provenance disagrees with mesh"));
        }
        if self.parent_boundary_faces.len() != self.oriented_boundary_faces.len()
            || self.oriented_boundary_faces != self.mesh.boundary_faces
        {
            return Err(error("boundary provenance disagrees with mesh"));
        }

        let mut marks = BTreeSet::new();
        for &id in marked {
            if !marks.insert(id) {
                return Err(error("duplicate marked cell"));
            }
            if id.0 >= self.mesh.cells.len() {
                return Err(error("marked cell index out of bounds"));
            }
        }

        // Group active cells by the previous level's parent id. A child that
        // was refined again is not active here, so a stale or partial group is
        // rejected by the size and id checks below.
        let mut groups: BTreeMap<CellId, Vec<CellId>> = BTreeMap::new();
        for (index, &parent) in self.mesh.parent_cells.iter().enumerate() {
            if parent.0 >= self.mesh.cells.len() {
                return Err(error("stale parent cell id"));
            }
            groups.entry(parent).or_default().push(CellId(index));
        }
        for (expected, (&parent, kids)) in groups.iter().enumerate() {
            if parent.0 != expected {
                return Err(error("noncontiguous parent cell ids"));
            }
            match self.children.get(&parent) {
                Some(children) => {
                    if kids.len() != 8 || kids.as_slice() != &children[..] {
                        return Err(error("sibling group does not match refinement provenance"));
                    }
                    if self.parent_vertices.get(&parent).is_none()
                        || self.octahedron_diagonals.get(&parent).is_none()
                        || self.introduced_midpoints.get(&parent).is_none()
                        || self.introduced_face_splits.get(&parent).is_none()
                    {
                        return Err(error("sibling group is missing refinement provenance"));
                    }
                }
                None => {
                    if kids.len() != 1 {
                        return Err(error("unexpected sibling group size"));
                    }
                }
            }
        }
        let mut provenance_keys = BTreeSet::new();
        provenance_keys.extend(self.parent_vertices.keys().copied());
        provenance_keys.extend(self.octahedron_diagonals.keys().copied());
        provenance_keys.extend(self.introduced_midpoints.keys().copied());
        provenance_keys.extend(self.introduced_face_splits.keys().copied());
        if provenance_keys
            .iter()
            .any(|parent| !self.children.contains_key(parent))
        {
            return Err(error("stale refinement provenance"));
        }
        if self
            .children
            .keys()
            .any(|parent| !groups.contains_key(parent))
        {
            return Err(error("stale sibling group provenance"));
        }

        let mut restore = BTreeSet::new();
        for &id in &marks {
            restore.insert(self.mesh.parent_cells[id.0]);
        }

        // Validate every group before removing anything, including the exact
        // octahedron layout recorded when the parent was refined.
        let mut parents: BTreeMap<CellId, [VertexId; 4]> = BTreeMap::new();
        for &parent in &restore {
            let kids = self
                .children
                .get(&parent)
                .ok_or_else(|| error("marked cell has no coarsenable sibling group"))?;
            for &kid in kids.iter() {
                if !marks.contains(&kid) {
                    return Err(error("partial sibling group"));
                }
            }
            let parent_cell = *self
                .parent_vertices
                .get(&parent)
                .ok_or_else(|| error("restored group has no parent vertices"))?;
            let diagonal = *self
                .octahedron_diagonals
                .get(&parent)
                .ok_or_else(|| error("restored group has no diagonal provenance"))?;
            let mut actual: Vec<BTreeSet<VertexId>> = Vec::with_capacity(8);
            for &kid in kids.iter() {
                let cell = self
                    .mesh
                    .cells
                    .get(kid.0)
                    .ok_or_else(|| error("marked cell has descendants"))?;
                actual.push(cell.iter().copied().collect());
            }
            for expected in children_from_provenance(parent_cell, &self.mesh.edge_splits, diagonal)?
            {
                let key: BTreeSet<VertexId> = expected.iter().copied().collect();
                let position = actual
                    .iter()
                    .position(|child| *child == key)
                    .ok_or_else(|| error("sibling children disagree with diagonal provenance"))?;
                actual.remove(position);
            }
            if !actual.is_empty() {
                return Err(error("unexpected extra sibling children"));
            }
            parents.insert(parent, parent_cell);
        }

        // Cells of the result in the old vertex index space. Restored parents
        // replace their eight children at the group's first position.
        let mut old_cells: Vec<[VertexId; 4]> = Vec::with_capacity(self.mesh.cells.len());
        let mut old_parents: Vec<CellId> = Vec::with_capacity(self.mesh.cells.len());
        let mut starts: BTreeMap<CellId, usize> = BTreeMap::new();
        for (&parent, kids) in &groups {
            let start = old_cells.len();
            let _ = start
                .checked_add(7)
                .ok_or_else(|| error("cell index overflow"))?;
            starts.insert(parent, start);
            if restore.contains(&parent) {
                old_cells.push(parents[&parent]);
                old_parents.push(parent);
            } else {
                for &kid in kids.iter() {
                    old_cells.push(
                        *self
                            .mesh
                            .cells
                            .get(kid.0)
                            .ok_or_else(|| error("stale child cell"))?,
                    );
                    old_parents.push(parent);
                }
            }
        }

        // Removal candidates come only from the restored groups' private
        // introduction provenance. A midpoint still used by a surviving cell
        // stays, so shared interface midpoints and earlier-level midpoints are
        // never removed by this call.
        let mut used = BTreeSet::new();
        for cell in &old_cells {
            used.extend(cell.iter().copied());
        }
        let mut candidates = BTreeSet::new();
        for &parent in &restore {
            let mids = self
                .introduced_midpoints
                .get(&parent)
                .ok_or_else(|| error("restored group has no midpoint provenance"))?;
            for &mid in mids {
                if !self.mesh.edge_midpoint_parents.contains_key(&mid) {
                    return Err(error("introduced midpoint missing from split provenance"));
                }
                candidates.insert(mid);
            }
        }
        let mut removed = BTreeSet::new();
        for mid in candidates {
            if !used.contains(&mid) {
                removed.insert(mid);
            }
        }
        // A midpoint orphaned by the restoration cannot keep its split key:
        // both sides of its edge are now equally coarse, so the key would
        // create a false hanging rule. Cascade every unused midpoint, exactly
        // as the P1/Q1 coarsening paths do; midpoints still used by a surviving
        // fine cell (including earlier-level ones) stay.
        for index in self.mesh.original_vertices..self.mesh.vertices.len() {
            let vertex = VertexId(index);
            if !used.contains(&vertex) && self.mesh.edge_midpoint_parents.contains_key(&vertex) {
                removed.insert(vertex);
            }
        }
        for &parent in &restore {
            for &mid in &self.introduced_midpoints[&parent] {
                if removed.contains(&mid) {
                    continue;
                }
                let (a, b) = self
                    .mesh
                    .edge_midpoint_parents
                    .get(&mid)
                    .ok_or_else(|| error("retained midpoint lost its parents"))?;
                if removed.contains(a) || removed.contains(b) {
                    return Err(error("retained midpoint depends on a removed midpoint"));
                }
            }
        }
        for cell in &old_cells {
            if cell.iter().any(|v| removed.contains(v)) {
                return Err(error("surviving cell references a removed midpoint"));
            }
        }

        // Compact vertices in their existing order; original vertices are
        // never removal candidates.
        let n_vertices = self
            .mesh
            .vertices
            .len()
            .checked_sub(removed.len())
            .ok_or_else(|| error("coarsening size underflow"))?;
        let mut remap = vec![None; self.mesh.vertices.len()];
        let mut vertices = Vec::with_capacity(n_vertices);
        for (index, &point) in self.mesh.vertices.iter().enumerate() {
            if !removed.contains(&VertexId(index)) {
                remap[index] = Some(VertexId(vertices.len()));
                vertices.push(point);
            }
        }
        for slot in remap.iter().take(self.mesh.original_vertices) {
            if slot.is_none() {
                return Err(error("original vertex removed by coarsening"));
            }
        }
        let renumber = |v: VertexId| -> Result<VertexId> {
            remap
                .get(v.0)
                .and_then(|slot| *slot)
                .ok_or_else(|| error("removed vertex in coarsened mesh"))
        };

        let mut cells = Vec::with_capacity(old_cells.len());
        for cell in &old_cells {
            cells.push([
                renumber(cell[0])?,
                renumber(cell[1])?,
                renumber(cell[2])?,
                renumber(cell[3])?,
            ]);
        }

        // Drop split keys that touch a removed vertex in either direction;
        // retain the reciprocal maps together so no half-constraint survives.
        let mut edge_splits = BTreeMap::new();
        for (&(a, b), &mid) in &self.mesh.edge_splits {
            if removed.contains(&a) || removed.contains(&b) || removed.contains(&mid) {
                continue;
            }
            edge_splits.insert(edge_key(renumber(a)?, renumber(b)?), renumber(mid)?);
        }
        let mut midpoint_parents = BTreeMap::new();
        for (&mid, &(a, b)) in &self.mesh.edge_midpoint_parents {
            if removed.contains(&mid) || removed.contains(&a) || removed.contains(&b) {
                continue;
            }
            midpoint_parents.insert(renumber(mid)?, (renumber(a)?, renumber(b)?));
        }
        for (&(a, b), &mid) in &edge_splits {
            if midpoint_parents.get(&mid) != Some(&(a, b)) {
                return Err(error("split midpoint lost its parent edge"));
            }
        }
        for (&mid, &key) in &midpoint_parents {
            if edge_splits.get(&key) != Some(&mid) {
                return Err(error("midpoint parents lost their edge split"));
            }
        }

        // Collapse current boundary sub-faces through the removed midpoints to
        // their coarsened-level ancestors, keeping orientation and the previous
        // level's face id. The new mesh never infers its boundary from cells.
        let mut collapsed: BTreeMap<[VertexId; 3], ([VertexId; 3], BoundaryFaceId)> =
            BTreeMap::new();
        for (index, &face) in self.oriented_boundary_faces.iter().enumerate() {
            let ancestor =
                match restored_parent_face(face, &parents, &self.mesh.edge_midpoint_parents)? {
                    Some(parent_face) => orient_face_like(face, parent_face, &self.mesh.vertices)?,
                    None => collapse_boundary_face(
                        face,
                        &removed,
                        &self.mesh.edge_midpoint_parents,
                        &self.mesh.vertices,
                    )?,
                };
            let parent_face = self
                .parent_boundary_faces
                .get(index)
                .copied()
                .ok_or_else(|| error("boundary face is missing its parent id"))?;
            let key = face_key(ancestor);
            match collapsed.get(&key) {
                Some((existing, existing_parent)) => {
                    if rotate_face_min(*existing) != rotate_face_min(ancestor)
                        || *existing_parent != parent_face
                    {
                        return Err(error("collapsed boundary faces disagree"));
                    }
                }
                None => {
                    collapsed.insert(key, (ancestor, parent_face));
                }
            }
        }
        let mut boundary_faces = Vec::with_capacity(collapsed.len());
        let mut parent_boundary_faces = Vec::with_capacity(collapsed.len());
        let mut boundary_set = BTreeSet::new();
        for (_, (face, parent_face)) in collapsed {
            let face = rotate_face_min(face);
            let new_face = [renumber(face[0])?, renumber(face[1])?, renumber(face[2])?];
            boundary_faces.push(new_face);
            parent_boundary_faces.push(parent_face);
            boundary_set.extend(new_face.iter().copied());
        }
        let oriented_boundary_faces = boundary_faces.clone();

        // Face splits are explicit and ownership-scoped: drop exactly the keys
        // introduced by restored groups when no surviving group or surviving
        // boundary midpoint still requires them, and drop any key whose three
        // canonical edges are no longer all split.
        let mut owners: BTreeMap<[VertexId; 3], BTreeSet<CellId>> = BTreeMap::new();
        for (&parent, faces) in &self.introduced_face_splits {
            for &face in faces {
                if !self.mesh.face_splits.contains(&face) {
                    return Err(error("face-split provenance is missing from the mesh"));
                }
                owners.entry(face).or_default().insert(parent);
            }
        }
        let mut face_splits = BTreeSet::new();
        for &old_face in &self.mesh.face_splits {
            let old_edges = [
                edge_key(old_face[0], old_face[1]),
                edge_key(old_face[1], old_face[2]),
                edge_key(old_face[2], old_face[0]),
            ];
            let mut used_on_boundary = false;
            for &key in old_edges.iter() {
                if let Some(&mid) = self.mesh.edge_splits.get(&key) {
                    if !removed.contains(&mid) {
                        let new_mid = renumber(mid)?;
                        if boundary_faces.iter().any(|face| face.contains(&new_mid)) {
                            used_on_boundary = true;
                        }
                    }
                }
            }
            let keep = match owners.get(&old_face) {
                None => true,
                Some(groups) => {
                    groups.iter().any(|parent| !restore.contains(parent)) || used_on_boundary
                }
            };
            if !keep {
                continue;
            }
            let new_face = [
                renumber(old_face[0])?,
                renumber(old_face[1])?,
                renumber(old_face[2])?,
            ];
            let edges_present = [
                edge_key(new_face[0], new_face[1]),
                edge_key(new_face[1], new_face[2]),
                edge_key(new_face[2], new_face[0]),
            ]
            .iter()
            .all(|key| edge_splits.contains_key(key));
            if edges_present {
                face_splits.insert(new_face);
            }
        }

        let hanging = discover_hanging(&cells, &edge_splits)?;

        // Rebuild only the sibling groups that survived: restored parents have
        // no children in this new transition and drop all of their provenance.
        let mut children = BTreeMap::new();
        let mut new_parent_vertices = BTreeMap::new();
        let mut new_diagonals = BTreeMap::new();
        let mut new_introduced_midpoints = BTreeMap::new();
        let mut new_introduced_face_splits = BTreeMap::new();
        for &parent in groups.keys() {
            if restore.contains(&parent) || !self.children.contains_key(&parent) {
                continue;
            }
            let start = starts[&parent];
            let _ = start
                .checked_add(7)
                .ok_or_else(|| error("cell index overflow"))?;
            children.insert(
                parent,
                [
                    CellId(start),
                    CellId(start + 1),
                    CellId(start + 2),
                    CellId(start + 3),
                    CellId(start + 4),
                    CellId(start + 5),
                    CellId(start + 6),
                    CellId(start + 7),
                ],
            );
            let corner = *self
                .parent_vertices
                .get(&parent)
                .ok_or_else(|| error("surviving group lost its parent vertices"))?;
            new_parent_vertices.insert(
                parent,
                [
                    renumber(corner[0])?,
                    renumber(corner[1])?,
                    renumber(corner[2])?,
                    renumber(corner[3])?,
                ],
            );
            let (e, f) = *self
                .octahedron_diagonals
                .get(&parent)
                .ok_or_else(|| error("surviving group lost its diagonal provenance"))?;
            new_diagonals.insert(parent, (renumber(e)?, renumber(f)?));
            let mids = self
                .introduced_midpoints
                .get(&parent)
                .ok_or_else(|| error("surviving group lost its midpoint provenance"))?;
            let kept_mids = mids
                .iter()
                .filter(|mid| !removed.contains(mid))
                .map(|&mid| renumber(mid))
                .collect::<Result<BTreeSet<_>>>()?;
            if !kept_mids.is_empty() {
                new_introduced_midpoints.insert(parent, kept_mids);
            }
            let faces = self
                .introduced_face_splits
                .get(&parent)
                .ok_or_else(|| error("surviving group lost its face-split provenance"))?;
            let kept_faces = faces
                .iter()
                .map(|face| Ok([renumber(face[0])?, renumber(face[1])?, renumber(face[2])?]))
                .collect::<Result<BTreeSet<_>>>()?;
            let retained = kept_faces
                .into_iter()
                .filter(|face| face_splits.contains(face))
                .collect::<BTreeSet<_>>();
            if !retained.is_empty() {
                new_introduced_face_splits.insert(parent, retained);
            }
        }

        let mesh = NonconformingTetraMesh {
            vertices,
            cells,
            parent_cells: old_parents,
            edge_splits,
            edge_midpoint_parents: midpoint_parents,
            face_splits,
            hanging,
            boundary_faces: boundary_faces.clone(),
            boundary_vertices: boundary_set.into_iter().collect(),
            original_vertices: self.original_vertices,
        };
        mesh.validate()?;
        if parent_boundary_faces.len() != boundary_faces.len() {
            return Err(error("boundary face provenance is not parallel"));
        }
        Ok(Self {
            mesh,
            children,
            parent_vertices: new_parent_vertices,
            octahedron_diagonals: new_diagonals,
            introduced_midpoints: new_introduced_midpoints,
            introduced_face_splits: new_introduced_face_splits,
            oriented_boundary_faces,
            parent_boundary_faces,
            original_vertices: self.original_vertices,
        })
    }

    /// Assemble the unconstrained P1 volume system for `-Δu = f` by summing
    /// local cell contributions over the active four-vertex tetrahedra.
    ///
    /// Apply [`hanging_constraints`](Self::hanging_constraints) plus boundary
    /// rules and condense before solving; no boundary condition is imposed
    /// here. There is one DoF per vertex, hanging midpoints included:
    /// `DofHandler::from_vertex_count(n)` is the only numbering seam, so no
    /// cell-connectivity accessor is needed. The mesh guard is re-run at entry
    /// because every mesh field is public and may have been mutated.
    ///
    /// Each cell is delegated to the frozen
    /// [`diffusion_reaction_p1`](crate::elliptic_tetra::diffusion_reaction_p1)
    /// with identity diffusion, zero reaction and the caller's source; that
    /// integrator samples the source with `tetra_degree_5()`. No quadrature
    /// table is added here. Only volume terms are assembled: Neumann loads and
    /// Dirichlet values stay with the caller through `AffineConstraints` and
    /// `condense`. No conforming `TetMesh` view is built over the active cells,
    /// since its inferred boundary would treat hanging coarse faces as
    /// exterior. The returned matrix is not checked for positive definiteness.
    pub fn assemble_poisson<F: Fn(Point3) -> f64>(
        &self,
        source: F,
    ) -> Result<(CsrMatrix, Vec<f64>)> {
        self.mesh.validate()?;
        let n = self.mesh.vertices.len();
        // Guard the square index space before using vertex ids as matrix ids.
        let _ = n
            .checked_mul(n)
            .ok_or_else(|| error("system dimension overflow"))?;
        let mut matrix = CooBuilder::new(n, n);
        let mut rhs: Vec<f64> = vec![0.0; n];

        for (i, cell) in self.mesh.cells.iter().enumerate() {
            let points = cell.map(|v| {
                self.mesh
                    .vertices
                    .get(v.0)
                    .copied()
                    .ok_or_else(|| error("cell vertex out of bounds"))
            });
            let [p, q, r, s] = points;
            let local = diffusion_reaction_p1(
                [p?, q?, r?, s?],
                |_| DiffusionTensor3::identity(),
                |_| 0.0,
                &source,
            )
            .map_err(|e| Error(format!("cell {}: {}", i, e)))?;
            // `LocalSystem` has fixed 4x4 and 4-element shapes, so the only
            // dynamic dimensions to check are the accumulated system ones.
            for a in 0..4 {
                let row = cell[a].0;
                let accumulated = *rhs
                    .get(row)
                    .ok_or_else(|| error("right hand side index out of bounds"))?
                    + local.rhs[a];
                if !accumulated.is_finite() {
                    return Err(error("nonfinite assembled right hand side"));
                }
                rhs[row] = accumulated;
                for b in 0..4 {
                    // `CooBuilder::add` rejects out-of-range ids and nonfinite
                    // entries; its COO merge finite-checks accumulated values.
                    matrix.add(row, cell[b].0, local.matrix[a][b])?;
                }
            }
        }

        let matrix = matrix.into_csr()?;
        if matrix.rows() != n || matrix.cols() != n || rhs.len() != n {
            return Err(error("assembled system dimension mismatch"));
        }
        Ok((matrix, rhs))
    }
}

/// Root-level transition view used by [`NonconformingTetraRefinementHistory::refine`]
/// while the history is still at level zero.
///
/// A bare [`NonconformingTetraMesh`] carries the mesh-level fields but not the
/// level-scoped provenance that [`NonconformingTetraRefinement::refine`] reads:
/// oriented exterior faces and sibling groups. At a history root, unmarked
/// cells have no sibling-group entry, so every provenance map that describes a
/// marked cell is empty. Boundary faces are checked for an incident active
/// cell and keep the outward orientation stored in the mesh. `coarsen` is never
/// called on this view: the history removes levels by popping, not by mesh
/// coarsening.
fn root_transition(mesh: &NonconformingTetraMesh) -> Result<NonconformingTetraRefinement> {
    let mut oriented_boundary_faces = Vec::with_capacity(mesh.boundary_faces.len());
    for &face in &mesh.boundary_faces {
        let incident = mesh.cells.iter().any(|cell| {
            let [a, b, c, d] = *cell;
            [[a, b, c], [a, b, d], [a, c, d], [b, c, d]]
                .iter()
                .any(|candidate| face_key(*candidate) == face_key(face))
        });
        if !incident {
            return Err(error("boundary face has no incident active cell"));
        }
        // The mesh already stores outward-oriented faces. An incident cell's
        // own face order is arbitrary and must not flip that orientation.
        oriented_boundary_faces.push(face);
    }
    let parent_boundary_faces = (0..mesh.boundary_faces.len()).map(BoundaryFaceId).collect();
    Ok(NonconformingTetraRefinement {
        mesh: mesh.clone(),
        children: BTreeMap::new(),
        parent_vertices: BTreeMap::new(),
        octahedron_diagonals: BTreeMap::new(),
        introduced_midpoints: BTreeMap::new(),
        introduced_face_splits: BTreeMap::new(),
        oriented_boundary_faces,
        parent_boundary_faces,
        // Every vertex present in the base mesh predates this history, including
        // midpoints from earlier refinement cycles. Coarsening a stored level
        // must never remove one of them.
        original_vertices: mesh.vertices.len(),
    })
}

/// A stack of nonconforming transitions retaining every tetrahedral mesh level
/// (RFC-0005 §6; mirror of the frozen P1 history).
///
/// Each level is stored as a full [`NonconformingTetraRefinement`] transition,
/// so level-scoped provenance (sibling groups, boundary ancestry, midpoint
/// parents, octahedron diagonals) stays with its own level. [`mesh`](Self::mesh)
/// and [`mesh_at`](Self::mesh_at) expose only read-only mesh views; no mutable
/// mesh or transition is handed out, and no `TetMesh` view is built over a
/// nonconforming cell list.
///
/// [`refine`](Self::refine) builds the next transition off to the side and
/// commits it only after it has been validated, so an empty selection or a
/// failed candidate leaves the history unchanged. Successive levels stay
/// distinguishable because empty markings are rejected.
/// [`coarsen_last`](Self::coarsen_last) removes the entire latest level; it is
/// not selective element coarsening and cannot remove the base level. IDs,
/// vertex fields and constraints belong to their level and must not be reused
/// at another level.
#[derive(Debug, Clone)]
pub struct NonconformingTetraRefinementHistory {
    base: NonconformingTetraMesh,
    transitions: Vec<NonconformingTetraRefinement>,
}

impl NonconformingTetraRefinementHistory {
    /// Start with a root-level (level zero) mesh. Geometric conformity and
    /// nonoverlap remain caller obligations, as for [`TetMesh`]. Structural
    /// invariants are checked in debug builds; use [`try_new`](Self::try_new)
    /// for untrusted input.
    pub fn new(mesh: NonconformingTetraMesh) -> Self {
        debug_assert!(mesh.validate().is_ok(), "invalid NonconformingTetraMesh");
        Self {
            base: mesh,
            transitions: Vec::new(),
        }
    }

    /// Fallible constructor for a root-level (level zero) mesh: checks the
    /// structural invariants documented on [`NonconformingTetraMesh`] before
    /// storing it. An empty or otherwise invalid mesh is rejected; geometric
    /// conformity is still a caller obligation.
    pub fn try_new(mesh: NonconformingTetraMesh) -> Result<Self> {
        mesh.validate()?;
        Ok(Self {
            base: mesh,
            transitions: Vec::new(),
        })
    }

    /// Index of the current level; the mesh passed to [`new`](Self::new) is
    /// level zero.
    pub fn level(&self) -> usize {
        self.transitions.len()
    }

    /// Mesh at the current level. IDs are meaningful only at this level.
    pub fn mesh(&self) -> &NonconformingTetraMesh {
        self.transitions
            .last()
            .map_or(&self.base, NonconformingTetraRefinement::mesh)
    }

    /// Mesh at a retained level, from zero through [`level`](Self::level).
    /// Out-of-range levels return `Err` rather than panicking.
    pub fn mesh_at(&self, level: usize) -> Result<&NonconformingTetraMesh> {
        if level == 0 {
            return Ok(&self.base);
        }
        self.transitions
            .get(level - 1)
            .map(NonconformingTetraRefinement::mesh)
            .ok_or_else(|| error("refinement level out of bounds"))
    }

    /// Refine the current level, appending the resulting transition. The
    /// current mesh is validated on entry, an empty selection is rejected, and
    /// the candidate is built before it is committed, so errors leave the
    /// history unchanged. At level zero the base mesh is wrapped in a root
    /// transition with empty sibling provenance.
    pub fn refine(&mut self, marked: &[CellId]) -> Result<()> {
        self.mesh().validate()?;
        if marked.is_empty() {
            return Err(error("cannot append an empty refinement"));
        }
        let next = match self.transitions.last() {
            Some(current) => current.refine(marked)?,
            None => root_transition(&self.base)?.refine(marked)?,
        };
        self.transitions.push(next);
        Ok(())
    }

    /// Remove the entire latest refinement level. Popping the last transition
    /// leaves every earlier level byte-unchanged; at level zero there is no
    /// transition to remove, so this returns `Err` and the history is unchanged.
    /// Sibling groups were guarded all-or-nothing when that level was built.
    pub fn coarsen_last(&mut self) -> Result<()> {
        if self.transitions.pop().is_none() {
            return Err(error("cannot coarsen the base level"));
        }
        Ok(())
    }
}
