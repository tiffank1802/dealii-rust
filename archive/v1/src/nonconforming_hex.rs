//! Hexahedral Q1 nonconforming topology data model and validation
//! (RFC-0007 §3, §5, §6; ADR-0010 D4, D5, D7).
//!
//! This additive, private module holds the hex-specific mesh and hanging-node
//! data model. Cells are eight-vertex active leaves; a split edge carries a
//! two-master midpoint, a split face carries a four-master centre, and the
//! interior cell centre is an ordinary free DoF that is never a slave.
//!
//! All typed IDs are index-based and level-scoped: they are valid only for the
//! mesh instance they came from. Because every mesh field is public,
//! [`NonconformingHexMesh::validate`] checks both directions of every
//! cross-field relation and re-derives the required slave set from the active
//! cells and split keys. Every later public entry point re-runs it.
//!
//! No [`HexMesh`](crate::hex::HexMesh) view is built over an active cell list:
//! its inferred boundary would be wrong on a hanging interface. Cell geometry
//! is validated directly with the plan-007 sampled [`TrilinearHex`] check, with
//! no new public geometry seam.
//!
//! Geometric conformity, non-overlap and caller refinement marks remain caller
//! obligations, exactly as for [`crate::hex::HexMesh`].

#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::constraints::AffineConstraints;
use crate::dofs::DofHandler;
use crate::elliptic_hex::poisson_q1;
use crate::grid::{CellId, VertexId};
use crate::hex::{HexMesh, TrilinearHex, HEX_EDGE_VERTICES, HEX_FACE_VERTICES, REFERENCE_CORNERS};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::{error, Error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Tolerance for the geometric midpoint and face-centre guards in
/// [`NonconformingHexMesh::validate`].
///
/// The edge parameter error, normalized perpendicular offset and normalized
/// face-centre offset must all be at most this value. It is a relative
/// tolerance, so a slave at `t = 0.4` or a two-corner face average is rejected
/// while round-off in a dyadic average is accepted.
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
fn face_key(mut face: [VertexId; 4]) -> [VertexId; 4] {
    face.sort();
    face
}

fn is_finite(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

fn distance2(a: Point3, b: Point3) -> f64 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    dx * dx + dy * dy + dz * dz
}

/// True when `slave` is the true affine midpoint of the segment `a`--`b`.
///
/// Both the projected parameter and the normalized perpendicular offset are
/// checked: a slave at `t != 0.5` would otherwise still receive the exact
/// looking half-sum constraint. All intermediate arithmetic is finite-checked.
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

/// Value of the Q1 face map at reference `(½,½)`: the arithmetic mean of the
/// four canonical face corners. On a general bilinear face this is the correct
/// four-master rule; a two-corner average differs and leaves a C0 crack that an
/// affine patch would hide (`a + c = b + d`).
fn face_reference_centre(corners: [Point3; 4]) -> Result<Point3> {
    let mut sum = [0.0; 3];
    for point in corners.iter() {
        sum[0] += point.x / 4.0;
        sum[1] += point.y / 4.0;
        sum[2] += point.z / 4.0;
    }
    Point3::new(sum[0], sum[1], sum[2])
}

/// True when `slave` sits at reference `(½,½)` of the Q1 face determined by
/// `corners`. The check is geometric (through the four-corner face map), not a
/// coordinate-proximity heuristic: the offset from the four-corner mean is
/// compared with the face's largest corner distance. A master set of the wrong
/// shape, a two-corner average or a slave at `t = 0.4` all fail it.
fn is_face_centre(slave: Point3, corners: [Point3; 4]) -> bool {
    if !is_finite(slave) || corners.iter().any(|point| !is_finite(*point)) {
        return false;
    }
    let mut scale2 = 0.0_f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let squared = distance2(corners[i], corners[j]);
            if !squared.is_finite() {
                return false;
            }
            scale2 = scale2.max(squared);
        }
    }
    if !scale2.is_finite() || scale2 <= 0.0 {
        return false;
    }
    let expected = match face_reference_centre(corners) {
        Ok(point) => point,
        Err(_) => return false,
    };
    let offset = distance2(slave, expected).sqrt();
    offset.is_finite() && offset <= MIDPOINT_TOLERANCE * scale2.sqrt()
}

/// Masters of a hex hanging DoF. There is deliberately no `Center` variant:
/// the cell centre is an interior DoF and must never be constrained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HexMasters {
    /// The two canonical endpoints of a split edge, in sorted order.
    Edge([VertexId; 2]),
    /// The four canonical corners of a split face, in sorted order.
    Face([VertexId; 4]),
}

/// A constrained (slave) DoF on a split edge or face.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HexHangingNode {
    /// The constrained vertex.
    pub vertex: VertexId,
    /// Its masters: two edge endpoints or four face corners.
    pub masters: HexMasters,
}

/// Active-cell nonconforming hexahedral mesh (RFC-0007 §5).
///
/// `cells` holds the active leaves and `parent_cells` is parallel, level-scoped
/// provenance. `edge_splits`/`face_splits` use canonical sorted keys; the two
/// inverse maps record each midpoint's endpoints and each face centre's four
/// corners. The split maps and their inverses are checked reciprocally, and the
/// `hanging` list must equal the set re-derived from active cells and split
/// keys, by [`validate`](Self::validate).
///
/// The private `center_vertices` set records interior vertices introduced by
/// eight-child refinement. It is exposed read-only through
/// [`center_vertices`](Self::center_vertices) so validation (and, later,
/// constraint construction) can reject any rule targeting a cell centre.
#[derive(Debug, Clone)]
pub struct NonconformingHexMesh {
    /// All vertices: originals, edge midpoints, face centres and cell centres.
    pub vertices: Vec<Point3>,
    /// Active (leaf) cells only, in canonical eight-vertex order.
    pub cells: Vec<[VertexId; 8]>,
    /// Per active cell, level-scoped provenance parallel to `cells`.
    pub parent_cells: Vec<CellId>,
    /// Canonical (sorted) split-edge key to its midpoint vertex.
    pub edge_splits: BTreeMap<(VertexId, VertexId), VertexId>,
    /// Per midpoint vertex, its two sorted endpoints; inverse of `edge_splits`.
    pub edge_midpoint_parents: BTreeMap<VertexId, (VertexId, VertexId)>,
    /// Canonical (sorted) keys of faces adjacent to a refined cell.
    pub face_splits: BTreeSet<[VertexId; 4]>,
    /// Per face centre, its four corners in cyclic Q1 order; inverse of
    /// `face_splits`. Cyclic order is required to identify the face's four
    /// edges for the split-implication guard; use `face_key` for identity.
    pub face_centre_parents: BTreeMap<VertexId, [VertexId; 4]>,
    /// Two-master edge and four-master face slaves; cell centres never appear.
    pub hanging: Vec<HexHangingNode>,
    /// Outward-oriented exterior face quads.
    pub boundary_faces: Vec<[VertexId; 4]>,
    /// Unique exterior vertices.
    pub boundary_vertices: Vec<VertexId>,
    /// Count of level-0 vertices.
    pub original_vertices: usize,
    /// Interior cell centres of eight-child refined cells, never slaves.
    center_vertices: BTreeSet<VertexId>,
}

impl NonconformingHexMesh {
    /// Read-only view of the interior cell-centre vertices.
    ///
    /// These are ordinary free interior DoFs. A hanging rule whose slave lies
    /// in this set is rejected by [`validate`](Self::validate).
    pub fn center_vertices(&self) -> &BTreeSet<VertexId> {
        &self.center_vertices
    }

    /// Check the structural and geometric invariants documented on the mesh.
    ///
    /// Rejects empty or nonparallel cell/provenance lists, nonfinite
    /// coordinates, out-of-range or repeated IDs, duplicate cells, any active
    /// cell that fails the plan-007 sampled [`TrilinearHex`] check, noncanonical
    /// or degenerate split keys, split maps that disagree in either direction,
    /// a split face missing any of its four canonical edge splits (the
    /// four-split-edges-without-face-split non-converse is legal), and hanging
    /// rules that are not genuine two-master midpoints or four-master face
    /// centres of recorded splits. Any rule targeting a cell centre is an
    /// error, checked before the geometric guards.
    ///
    /// Converse of the per-entry checks: the required slave set is re-derived
    /// from active cells and split keys with the same walk refine/coarsen use,
    /// and must equal `hanging` exactly, with distinct errors in each direction.
    /// The boundary-face and boundary-vertex lists must be set-equal both ways.
    /// Geometric conformity and nonoverlap remain caller obligations.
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
        if self.vertices.iter().any(|point| !is_finite(*point)) {
            return Err(error("nonfinite vertex coordinate"));
        }
        // Guard derived size arithmetic before walking caller-built input.
        let _ = self
            .cells
            .len()
            .checked_mul(8)
            .ok_or_else(|| error("cell vertex count overflow"))?;
        let _ = n
            .checked_add(self.hanging.len())
            .ok_or_else(|| error("mesh id count overflow"))?;
        let in_range = |v: VertexId| v.0 < n;

        // Active cells: unique, in range, and accepted by the plan-007 sampled
        // geometry guard. No new geometry seam and no HexMesh view is used.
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
            let points = [
                self.vertices[cell[0].0],
                self.vertices[cell[1].0],
                self.vertices[cell[2].0],
                self.vertices[cell[3].0],
                self.vertices[cell[4].0],
                self.vertices[cell[5].0],
                self.vertices[cell[6].0],
                self.vertices[cell[7].0],
            ];
            TrilinearHex::new(points)?;
        }

        for &centre in &self.center_vertices {
            if !in_range(centre) {
                return Err(error("cell centre id out of range"));
            }
        }

        // Edge splits, forward direction.
        let mut split_midpoints = BTreeSet::new();
        for (&(a, b), &mid) in &self.edge_splits {
            if a == b || a > b || !in_range(a) || !in_range(b) || !in_range(mid) {
                return Err(error("invalid canonical edge split"));
            }
            if mid == a || mid == b {
                return Err(error("edge split midpoint equals an endpoint"));
            }
            if self.center_vertices.contains(&mid) || self.face_centre_parents.contains_key(&mid) {
                return Err(error("edge split midpoint is a face or cell centre"));
            }
            if self.edge_midpoint_parents.get(&mid) != Some(&(a, b)) {
                return Err(error("edge split midpoint has no matching parents"));
            }
            if !split_midpoints.insert(mid) {
                return Err(error("midpoint used by multiple edge splits"));
            }
        }
        // Edge splits, reverse direction.
        for (&mid, &(a, b)) in &self.edge_midpoint_parents {
            if a == b || a > b || !in_range(mid) || !in_range(a) || !in_range(b) {
                return Err(error("invalid midpoint parent ids"));
            }
            if self.center_vertices.contains(&mid) || self.face_centre_parents.contains_key(&mid) {
                return Err(error("edge midpoint parent is a face or cell centre"));
            }
            if self.edge_splits.get(&edge_key(a, b)) != Some(&mid) {
                return Err(error("midpoint parents disagree with edge splits"));
            }
        }

        // Face centres, forward direction: build the key -> centre and
        // key -> cyclic-corners lookups used by the guard and the derive walk.
        // The inverse stores cyclic corners; `face_key` canonicalizes identity.
        let mut face_centre_by_key = BTreeMap::new();
        let mut cyclic_by_key = BTreeMap::new();
        let mut split_centres = BTreeSet::new();
        for (&centre, &corners) in &self.face_centre_parents {
            let key = face_key(corners);
            if !in_range(centre)
                || corners.contains(&centre)
                || corners.iter().any(|&v| !in_range(v))
            {
                return Err(error("invalid face centre corners"));
            }
            let mut sorted = corners;
            sorted.sort();
            if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(error("face centre has repeated corners"));
            }
            if self.center_vertices.contains(&centre)
                || self.edge_midpoint_parents.contains_key(&centre)
            {
                return Err(error("face centre is an edge midpoint or cell centre"));
            }
            if !self.face_splits.contains(&key) {
                return Err(error("face centre has no matching face split"));
            }
            if !split_centres.insert(centre) {
                return Err(error("face centre used by multiple face splits"));
            }
            if face_centre_by_key.insert(key, centre).is_some()
                || cyclic_by_key.insert(key, corners).is_some()
            {
                return Err(error("two face centres share one face key"));
            }
        }
        // Face splits, reverse direction: every key has exactly one recorded
        // centre. Cyclic order identifies the face's four *real* edges (a
        // sorted key does not), so the four-edge implication is checked here.
        // The converse (four split edges without a face split) stays legal.
        for &face in &self.face_splits {
            if face_key(face) != face || face.iter().any(|&v| !in_range(v)) {
                return Err(error("invalid canonical face split"));
            }
            let mut sorted = face;
            sorted.sort();
            if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(error("face split has repeated corners"));
            }
            let cyclic = *cyclic_by_key
                .get(&face)
                .ok_or_else(|| error("face split has no recorded centre"))?;
            for i in 0..4 {
                if !self
                    .edge_splits
                    .contains_key(&edge_key(cyclic[i], cyclic[(i + 1) % 4]))
                {
                    return Err(error("face split is missing a canonical edge split"));
                }
            }
        }

        // Per-rule guards. The centre guard runs first so any cell-centre rule
        // is an error before geometry or duplicate checks.
        let mut slaves = BTreeSet::new();
        for hanging in &self.hanging {
            if self.center_vertices.contains(&hanging.vertex) {
                return Err(error("cell centre cannot be a hanging node slave"));
            }
            if !in_range(hanging.vertex) {
                return Err(error("hanging node id out of range"));
            }
            if !slaves.insert(hanging.vertex) {
                return Err(error("duplicate hanging node slave"));
            }
            match hanging.masters {
                HexMasters::Edge([a, b]) => {
                    if a == b || a > b || !in_range(a) || !in_range(b) {
                        return Err(error("invalid edge master ids"));
                    }
                    if self.edge_splits.get(&(a, b)) != Some(&hanging.vertex) {
                        return Err(error("edge slave is not the recorded split midpoint"));
                    }
                    if self.edge_midpoint_parents.get(&hanging.vertex) != Some(&(a, b)) {
                        return Err(error("edge slave masters disagree with midpoint parents"));
                    }
                    if !is_affine_midpoint(
                        self.vertices[hanging.vertex.0],
                        self.vertices[a.0],
                        self.vertices[b.0],
                    ) {
                        return Err(error(
                            "edge slave is not the true affine midpoint of its masters",
                        ));
                    }
                }
                HexMasters::Face(corners) => {
                    if face_key(corners) != corners || corners.iter().any(|&v| !in_range(v)) {
                        return Err(error("invalid face master ids"));
                    }
                    if corners.windows(2).any(|pair| pair[0] == pair[1]) {
                        return Err(error("face slave has repeated masters"));
                    }
                    if self
                        .face_centre_parents
                        .get(&hanging.vertex)
                        .map(|recorded| face_key(*recorded))
                        != Some(corners)
                    {
                        return Err(error(
                            "face slave masters disagree with face centre parents",
                        ));
                    }
                    if face_centre_by_key.get(&corners) != Some(&hanging.vertex) {
                        return Err(error("face slave is not the recorded face centre"));
                    }
                    let points = [
                        self.vertices[corners[0].0],
                        self.vertices[corners[1].0],
                        self.vertices[corners[2].0],
                        self.vertices[corners[3].0],
                    ];
                    if !is_face_centre(self.vertices[hanging.vertex.0], points) {
                        return Err(error(
                            "face slave is not at reference (1/2,1/2) of its face",
                        ));
                    }
                }
            }
        }

        // Reverse direction of the cross-field relation: re-derive the exact
        // slave set and compare both ways with distinct errors.
        let derived = discover_hanging(&self.cells, &self.edge_splits, &face_centre_by_key)?;
        let actual: BTreeMap<VertexId, HexMasters> = self
            .hanging
            .iter()
            .map(|hanging| (hanging.vertex, hanging.masters))
            .collect();
        for vertex in derived.keys() {
            if !actual.contains_key(vertex) {
                return Err(error("active interface slave is missing from hanging"));
            }
        }
        for vertex in actual.keys() {
            if !derived.contains_key(vertex) {
                return Err(error("hanging node is not an active interface slave"));
            }
        }
        for (vertex, masters) in &derived {
            if actual.get(vertex) != Some(masters) {
                return Err(error("hanging node masters disagree with derived topology"));
            }
        }

        // Boundary faces and boundary vertices must describe the same boundary
        // in both directions; these lists feed the later Dirichlet set.
        let mut unique_faces = BTreeSet::new();
        for &face in &self.boundary_faces {
            let mut sorted = face;
            sorted.sort();
            if sorted.windows(2).any(|pair| pair[0] == pair[1])
                || face.iter().any(|&v| !in_range(v))
            {
                return Err(error("invalid boundary face ids"));
            }
            if !unique_faces.insert(face_key(face)) {
                return Err(error("duplicate boundary face"));
            }
        }
        let expected_boundary =
            derive_boundary_faces(&self.cells, &self.edge_splits, &face_centre_by_key)?;
        for key in &unique_faces {
            if !expected_boundary.contains(key) {
                return Err(error(
                    "boundary face is not an exterior face of an active cell",
                ));
            }
        }
        for key in &expected_boundary {
            if !unique_faces.contains(key) {
                return Err(error(
                    "exterior face of an active cell is missing from boundary_faces",
                ));
            }
        }
        if self.boundary_vertices.iter().any(|&v| !in_range(v)) {
            return Err(error("boundary vertex id out of range"));
        }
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
        let listed: BTreeSet<VertexId> = self.boundary_vertices.iter().copied().collect();
        if listed.len() != self.boundary_vertices.len() {
            return Err(error("duplicate boundary vertex"));
        }
        if face_vertices.difference(&listed).next().is_some() {
            return Err(error(
                "boundary face vertex is missing from boundary_vertices",
            ));
        }
        Ok(())
    }
}

/// Collect the two-master rules on a split edge and all its deeper sub-edges.
///
/// The walk is iterative with a visited set: a level difference of *k* yields
/// a chain of midpoint keys, but deep chains cannot exhaust the stack and a
/// malformed split map cannot loop. A midpoint is emitted only for a key
/// actually present in `edge_splits`, so no face centre or cell centre is ever
/// invented here. Masters may themselves be earlier slaves, which is how
/// chained averages arise without a new constraint shape.
fn collect_subedges(
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    hanging: &mut BTreeMap<VertexId, HexMasters>,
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
            let masters = HexMasters::Edge([lo, hi]);
            match hanging.get(&mid) {
                Some(existing) if *existing != masters => {
                    return Err(error("inconsistent hanging node masters"));
                }
                None => {
                    hanging.insert(mid, masters);
                }
                _ => {}
            }
            pending.push((lo, mid));
            pending.push((mid, hi));
        }
    }
    Ok(())
}

/// Return the four Q1 sub-faces of a split face in cyclic order, derived from
/// its four cyclic corners, the four canonical edge midpoints and its centre.
/// The same decomposition is used by the future sub-face interface walk.
fn split_face(
    cyclic: [VertexId; 4],
    centre: VertexId,
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
) -> Result<[[VertexId; 4]; 4]> {
    let mut mid = [VertexId(0); 4];
    for i in 0..4 {
        mid[i] = *edge_splits
            .get(&edge_key(cyclic[i], cyclic[(i + 1) % 4]))
            .ok_or_else(|| error("split face is missing a canonical edge split"))?;
    }
    let [c0, c1, c2, c3] = cyclic;
    let [m0, m1, m2, m3] = mid;
    Ok([
        [c0, m0, centre, m3],
        [m0, c1, m1, centre],
        [centre, m1, c2, m2],
        [m3, centre, m2, c3],
    ])
}

/// Re-derive every hanging rule from the active cells and the cumulative split
/// maps. This is the walk refine/coarsen reuse: a split edge on an active cell
/// is a coarse/fine interface (expanded recursively for unbalanced chains), and
/// a split face on an active cell is a one-sided split face whose Q1 sub-faces
/// are walked so deeper face-centre chains are emitted too. A visited set
/// bounds malformed split maps. No slave is invented on a fully fine interface.
fn discover_hanging(
    cells: &[[VertexId; 8]],
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    face_centre_by_key: &BTreeMap<[VertexId; 4], VertexId>,
) -> Result<BTreeMap<VertexId, HexMasters>> {
    let mut hanging = BTreeMap::new();

    let mut edge_roots = BTreeSet::new();
    for cell in cells {
        for local in HEX_EDGE_VERTICES.iter() {
            let key = edge_key(cell[local[0]], cell[local[1]]);
            if edge_splits.contains_key(&key) {
                edge_roots.insert(key);
            }
        }
    }
    for (a, b) in edge_roots {
        collect_subedges(edge_splits, &mut hanging, a, b)?;
    }

    let mut pending = Vec::new();
    for cell in cells {
        for local in HEX_FACE_VERTICES.iter() {
            let cyclic = [
                cell[local[0]],
                cell[local[1]],
                cell[local[2]],
                cell[local[3]],
            ];
            if face_centre_by_key.contains_key(&face_key(cyclic)) {
                pending.push(cyclic);
            }
        }
    }
    let mut seen = BTreeSet::new();
    while let Some(cyclic) = pending.pop() {
        let key = face_key(cyclic);
        if !seen.insert(key) {
            continue;
        }
        let centre = *face_centre_by_key
            .get(&key)
            .ok_or_else(|| error("split face centre missing"))?;
        match hanging.get(&centre) {
            Some(HexMasters::Face(existing)) if *existing == key => {}
            Some(_) => return Err(error("inconsistent face slave masters")),
            None => {
                hanging.insert(centre, HexMasters::Face(key));
            }
        }
        for sub in split_face(cyclic, centre, edge_splits)?.iter() {
            for i in 0..4 {
                collect_subedges(edge_splits, &mut hanging, sub[i], sub[(i + 1) % 4])?;
            }
            if face_centre_by_key.contains_key(&face_key(*sub)) {
                pending.push(*sub);
            }
        }
    }
    Ok(hanging)
}

/// Derive the exact set of exterior boundary faces from active cells and split
/// faces: active cell faces with multiplicity 1 that are neither a coarse
/// hanging face nor a fine sub-face on a coarse/fine interface.
fn derive_boundary_faces(
    cells: &[[VertexId; 8]],
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    face_centre_by_key: &BTreeMap<[VertexId; 4], VertexId>,
) -> Result<BTreeSet<[VertexId; 4]>> {
    let mut face_counts: BTreeMap<[VertexId; 4], usize> = BTreeMap::new();
    let mut pending = Vec::new();
    for cell in cells {
        for local in HEX_FACE_VERTICES.iter() {
            let cyclic = [
                cell[local[0]],
                cell[local[1]],
                cell[local[2]],
                cell[local[3]],
            ];
            let key = face_key(cyclic);
            *face_counts.entry(key).or_insert(0) += 1;
            if face_centre_by_key.contains_key(&key) {
                pending.push(cyclic);
            }
        }
    }
    let mut interface_faces = BTreeSet::new();
    let mut seen_splits = BTreeSet::new();
    while let Some(cyclic) = pending.pop() {
        let key = face_key(cyclic);
        if !seen_splits.insert(key) {
            continue;
        }
        interface_faces.insert(key);
        let centre = *face_centre_by_key
            .get(&key)
            .ok_or_else(|| error("split face centre missing"))?;
        for sub in split_face(cyclic, centre, edge_splits)?.iter() {
            let sub_key = face_key(*sub);
            interface_faces.insert(sub_key);
            if face_centre_by_key.contains_key(&sub_key) {
                pending.push(*sub);
            }
        }
    }
    Ok(face_counts
        .into_iter()
        .filter(|(key, count)| *count == 1 && !interface_faces.contains(key))
        .map(|(key, _)| key)
        .collect())
}

/// Reference corner 0/1 bits per axis, matching the plan-007 dyadic split.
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

/// Return the midpoint vertex of a canonical edge, creating it together with
/// its reciprocal split entries once. Refined neighbours reuse the same vertex
/// through the canonical key, so an edge never receives a second midpoint.
fn midpoint_vertex(
    vertices: &mut Vec<Point3>,
    edge_splits: &mut BTreeMap<(VertexId, VertexId), VertexId>,
    edge_midpoint_parents: &mut BTreeMap<VertexId, (VertexId, VertexId)>,
    a: VertexId,
    b: VertexId,
) -> Result<VertexId> {
    let key = edge_key(a, b);
    if let Some(&id) = edge_splits.get(&key) {
        if edge_midpoint_parents.get(&id) != Some(&key) {
            return Err(error("edge split has no matching midpoint parents"));
        }
        return Ok(id);
    }
    let point = average(vertices, &[key.0, key.1])?;
    let _ = vertices
        .len()
        .checked_add(1)
        .ok_or_else(|| error("vertex index overflow"))?;
    let id = VertexId(vertices.len());
    vertices.push(point);
    edge_midpoint_parents.insert(id, key);
    edge_splits.insert(key, id);
    Ok(id)
}

/// Return the centre vertex of a canonical face, creating it together with its
/// reciprocal split entries once. `cyclic` is the face's Q1 cyclic corner order;
/// the inverse keeps that order while identity uses the canonical sorted key.
fn face_centre_vertex(
    vertices: &mut Vec<Point3>,
    face_centre_by_key: &mut BTreeMap<[VertexId; 4], VertexId>,
    face_splits: &mut BTreeSet<[VertexId; 4]>,
    face_centre_parents: &mut BTreeMap<VertexId, [VertexId; 4]>,
    cyclic: [VertexId; 4],
) -> Result<VertexId> {
    let key = face_key(cyclic);
    if let Some(&id) = face_centre_by_key.get(&key) {
        if face_centre_parents
            .get(&id)
            .map(|corners| face_key(*corners))
            != Some(key)
        {
            return Err(error("face split has no matching centre parents"));
        }
        face_splits.insert(key);
        return Ok(id);
    }
    let point = average(vertices, &key)?;
    let _ = vertices
        .len()
        .checked_add(1)
        .ok_or_else(|| error("vertex index overflow"))?;
    let id = VertexId(vertices.len());
    vertices.push(point);
    face_centre_by_key.insert(key, id);
    face_splits.insert(key);
    face_centre_parents.insert(id, cyclic);
    Ok(id)
}

/// Derive the exterior sub-faces of the refined level iteratively.
///
/// Parent boundary faces inherit their orientation; a parent face whose key is
/// in `face_splits` expands into the four Q1 sub-faces built from its cyclic
/// corners, four edge midpoints and centre ([`split_face`]). Each sub-face is
/// checked again so a deeper split terminates too. The visited set bounds
/// malformed split maps. Returns the outward leaf faces and their unique
/// vertices; the boundary is never inferred from active-cell incidence.
fn split_boundary_faces(
    parent_boundary: &[[VertexId; 4]],
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    face_splits: &BTreeSet<[VertexId; 4]>,
    face_centre_by_key: &BTreeMap<[VertexId; 4], VertexId>,
) -> Result<(Vec<[VertexId; 4]>, BTreeSet<VertexId>)> {
    let mut oriented = Vec::new();
    let mut boundary_set = BTreeSet::new();
    for &face in parent_boundary.iter() {
        let mut pending = vec![face];
        let mut seen = BTreeSet::new();
        while let Some(current) = pending.pop() {
            let key = face_key(current);
            if !seen.insert(key) {
                continue;
            }
            if face_splits.contains(&key) {
                let centre = *face_centre_by_key
                    .get(&key)
                    .ok_or_else(|| error("split boundary face has no centre"))?;
                for sub in split_face(current, centre, edge_splits)?.iter() {
                    pending.push(*sub);
                }
            } else {
                oriented.push(current);
                boundary_set.extend(current.iter().copied());
            }
        }
    }
    Ok((oriented, boundary_set))
}

/// Collapse the four Q1 sub-faces of a restored parent's split boundary face
/// back to that parent face, keeping the outward orientation of
/// `HEX_FACE_VERTICES`. A split face that is interior (one-sided against a
/// surviving neighbour) is not in `boundary` and is skipped. Sub-faces are
/// matched by canonical key, so a face's cyclic rotation does not matter.
///
/// Every currently split boundary face is expanded exactly one level: a deeper
/// split below a restored parent would mean that parent still has descendants,
/// which `coarsen` rejects before this helper runs.
fn collapse_parent_boundary(
    boundary: &[[VertexId; 4]],
    parents: &BTreeMap<CellId, [VertexId; 8]>,
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    face_splits: &BTreeSet<[VertexId; 4]>,
    face_centre_by_key: &BTreeMap<[VertexId; 4], VertexId>,
) -> Result<Vec<[VertexId; 4]>> {
    let mut consumed = BTreeSet::new();
    let mut collapsed = Vec::new();
    for cell in parents.values() {
        for &local in HEX_FACE_VERTICES.iter() {
            let cyclic = [
                cell[local[0]],
                cell[local[1]],
                cell[local[2]],
                cell[local[3]],
            ];
            let key = face_key(cyclic);
            if !face_splits.contains(&key) {
                continue;
            }
            let centre = *face_centre_by_key
                .get(&key)
                .ok_or_else(|| error("restored boundary face has no centre"))?;
            let subs = split_face(cyclic, centre, edge_splits)?;
            let mut present = 0;
            for sub in subs.iter() {
                let sub_key = face_key(*sub);
                if boundary.iter().any(|face| face_key(*face) == sub_key) {
                    present += 1;
                    consumed.insert(sub_key);
                }
            }
            if present == 0 {
                continue;
            }
            if present != 4 {
                return Err(error("restored boundary face has a partial split"));
            }
            collapsed.push(cyclic);
        }
    }
    let mut result = Vec::with_capacity(boundary.len() + collapsed.len());
    for &face in boundary.iter() {
        if !consumed.contains(&face_key(face)) {
            result.push(face);
        }
    }
    result.extend(collapsed);
    Ok(result)
}

/// One local eight-child refinement transition: the first from a conforming
/// [`HexMesh`], every later one from the previous transition's active mesh.
///
/// Every marked parent is split at ξ=η=ζ=½ into eight Q1 hexes using 19 dyadic
/// vertices: 12 edge midpoints, 6 face centres and one interior cell centre.
/// Midpoints and face centres are shared across refined neighbours by canonical
/// key; the cell centre is unique per parent and registered as a free interior
/// DoF. Edge and face splits are stored canonically with reciprocal inverse
/// maps, and the face-centre inverse keeps its corners in Q1 cyclic order so the
/// four-edge split implication stays correct. Hanging rules and boundary
/// sub-faces are re-derived by the same iterative walks [`validate`] uses, and
/// the candidate mesh is validated before it is returned.
///
/// Cell and vertex IDs are index-based and level-scoped: they are stale after
/// any structural change. No [`HexMesh`] view is built over the active cell
/// list, and no new quadrature, geometry seam or typed ID is introduced.
#[derive(Debug, Clone)]
pub struct NonconformingHexRefinement {
    mesh: NonconformingHexMesh,
    /// Sibling groups of this transition, keyed by the marked parent cell id
    /// in the previous level. Unmarked cells have no entry.
    children: BTreeMap<CellId, [CellId; 8]>,
}

impl NonconformingHexRefinement {
    /// Build the first local refinement from a conforming [`HexMesh`].
    ///
    /// Duplicate, out-of-range and empty markings are rejected. Each marked
    /// cell contributes exactly eight children and 19 dyadic vertices; shared
    /// midpoints and face centres are reused by canonical key. The result is
    /// validated before it is returned.
    pub fn new(parent: &HexMesh, marked: &[CellId]) -> Result<Self> {
        let no_edge_splits = BTreeMap::new();
        let no_midpoint_parents = BTreeMap::new();
        let no_face_splits = BTreeSet::new();
        let no_centre_parents = BTreeMap::new();
        let no_center_vertices = BTreeSet::new();
        Self::from_parts(
            parent.vertices(),
            parent.cells(),
            marked,
            &no_edge_splits,
            &no_midpoint_parents,
            &no_face_splits,
            &no_centre_parents,
            &no_center_vertices,
            parent.boundary_faces(),
            parent.vertices().len(),
        )
    }

    /// Add one refinement level, leaving this transition unchanged.
    ///
    /// Only the marked active cells are split into the same eight dyadic
    /// children as [`new`](Self::new). Cumulative split maps and explicit face
    /// keys are carried in, so midpoints, face centres and their reciprocals
    /// are reused by canonical key across levels; four split edges alone never
    /// create a `face_splits` entry. Unbalanced chains are allowed, with no 2:1
    /// neighbour balancing (RFC-0001 §5, ADR-0008 D4).
    ///
    /// Hanging rules are re-derived with the same iterative visited-set walk
    /// [`validate`](NonconformingHexMesh::validate) uses: one two-master rule
    /// per split edge with an active coarse owner and one four-master rule per
    /// one-sided split face. Chained quarter points are ordinary split keys
    /// whose masters may be earlier slaves; `AffineConstraints::close`
    /// resolves them later (step 6). Deep chains terminate and malformed split
    /// maps cannot loop.
    ///
    /// The current mesh is validated on entry, markings are checked, and the
    /// candidate is validated again before it is returned. A failure therefore
    /// leaves the receiver unchanged: this method only borrows it and returns
    /// a new transition. Empty, duplicate and out-of-range marks are rejected.
    ///
    /// # ID invalidation
    ///
    /// All `VertexId` and `CellId` values are index-based and level-scoped
    /// (ADR-0003 §4). Active cells are renumbered, new vertices are appended and
    /// both `children` and `parent_cells` are rebuilt for this level, so every
    /// ID from the input transition is stale after a successful call.
    pub fn refine(&self, marked: &[CellId]) -> Result<Self> {
        self.mesh.validate()?;
        for (&parent, group) in &self.children {
            for &child in group.iter() {
                if self.mesh.parent_cells.get(child.0) != Some(&parent) {
                    return Err(error("stale sibling group provenance"));
                }
            }
        }
        Self::from_parts(
            &self.mesh.vertices,
            &self.mesh.cells,
            marked,
            &self.mesh.edge_splits,
            &self.mesh.edge_midpoint_parents,
            &self.mesh.face_splits,
            &self.mesh.face_centre_parents,
            &self.mesh.center_vertices,
            &self.mesh.boundary_faces,
            self.mesh.original_vertices,
        )
    }

    /// Restore marked parents from complete eight-child sibling groups.
    ///
    /// Marked cells are active children of this transition. A parent is
    /// restored only when all eight of its recorded children are marked, are
    /// still active, and have no descendants of their own. A partial group, a
    /// refined child, duplicate or out-of-range marks, or an empty marking are
    /// all rejected. The receiver is only borrowed: a candidate is built and
    /// validated before a new transition is returned, so a failure leaves it
    /// unchanged.
    ///
    /// Provenance is cleaned for the restored groups. Vertices that no
    /// surviving active cell uses (the restored parent's edge midpoints, face
    /// centres and interior cell centre) are removed unless a surviving
    /// neighbour still shares them; split keys touching a removed vertex are
    /// dropped in both directions, and hanging rules and exterior faces are
    /// re-derived from the surviving cells and split keys. Split keys whose
    /// interface is still needed keep their reciprocal maps and their slaves.
    /// The cell centre of every restored parent is removed from the private
    /// free-interior set; it is never a slave (ADR-0010 D3).
    ///
    /// # ID invalidation
    ///
    /// Vertices are compacted in their old order and cells are renumbered by
    /// the rebuilt active-cell list, with every map, sibling group and
    /// provenance entry remapped (ADR-0003 §4). All `VertexId` and `CellId`
    /// values held before this call are stale afterwards.
    pub fn coarsen(&self, marked: &[CellId]) -> Result<Self> {
        self.mesh.validate()?;
        if marked.is_empty() {
            return Err(error("empty coarsening marking"));
        }
        // Every sibling group must still correspond to active cells before any
        // candidate is built: a stale group cannot be coarsened safely.
        for (&parent, group) in &self.children {
            for &child in group.iter() {
                if self.mesh.parent_cells.get(child.0) != Some(&parent) {
                    return Err(error("stale sibling group provenance"));
                }
            }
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

        // Group active cells by their level-scoped parent id and check the
        // group sizes against this transition's refinement provenance.
        let mut groups: BTreeMap<CellId, Vec<CellId>> = BTreeMap::new();
        for (index, &parent) in self.mesh.parent_cells.iter().enumerate() {
            groups.entry(parent).or_default().push(CellId(index));
        }
        for (&parent, kids) in &groups {
            match self.children.get(&parent) {
                Some(expected) => {
                    if kids.len() != 8 || kids.as_slice() != &expected[..] {
                        return Err(error("sibling group does not match refinement provenance"));
                    }
                }
                None => {
                    if kids.len() != 1 {
                        return Err(error("unexpected sibling group size"));
                    }
                }
            }
        }
        if self
            .children
            .keys()
            .any(|parent| !groups.contains_key(parent))
        {
            return Err(error("stale sibling group provenance"));
        }

        // Each mark must be one child of a coarsenable group, and the entire
        // group must be marked. A child that is itself a refined parent has
        // descendants and cannot be replaced by its grandparent here.
        let mut restore = BTreeSet::new();
        for &id in &marks {
            let parent = self.mesh.parent_cells[id.0];
            let kids = self
                .children
                .get(&parent)
                .ok_or_else(|| error("marked cell has no coarsenable sibling group"))?;
            if !kids.contains(&id) {
                return Err(error("marked cell is not a child of its parent group"));
            }
            for &kid in kids.iter() {
                if !marks.contains(&kid) {
                    return Err(error("partial sibling group"));
                }
                // A refined child is no longer active at its own index, so an
                // out-of-range or non-matching child means it has descendants.
                // Group ids and child ids share one index space, so testing
                // `children` keys here would falsely reject same-level groups.
                if kid.0 >= self.mesh.cells.len() {
                    return Err(error("child has descendants"));
                }
                if self.mesh.parent_cells.get(kid.0) != Some(&parent) {
                    return Err(error("stale child cell in sibling group"));
                }
            }
            restore.insert(parent);
        }

        // The dyadic split places parent corner `o` at local vertex `o` of
        // child `o`, so the eight corners of a restored parent are recovered
        // exactly without a new geometry seam. The reconstructed cell is
        // checked by the plan-007 sampled geometry guard.
        let mut parents: BTreeMap<CellId, [VertexId; 8]> = BTreeMap::new();
        for &parent in &restore {
            let kids = &self.children[&parent];
            let mut cell = [VertexId(0); 8];
            for (local, &kid) in kids.iter().enumerate() {
                let child = self
                    .mesh
                    .cells
                    .get(kid.0)
                    .ok_or_else(|| error("marked child cell out of bounds"))?;
                cell[local] = child[local];
            }
            let points = cell.map(|v| self.mesh.vertices[v.0]);
            TrilinearHex::new(points)?;
            parents.insert(parent, cell);
        }

        // Candidate active cells, still in the old vertex index space: a
        // restored parent replaces its eight children at the group's first
        // position; all other groups are carried over unchanged.
        let extra = restore
            .len()
            .checked_mul(7)
            .ok_or_else(|| error("coarsening size overflow"))?;
        let reduced = self
            .mesh
            .cells
            .len()
            .checked_sub(extra)
            .ok_or_else(|| error("coarsening size underflow"))?;
        let mut old_cells = Vec::with_capacity(reduced);
        let mut old_parents = Vec::with_capacity(reduced);
        let mut starts: BTreeMap<CellId, usize> = BTreeMap::new();
        for (&parent, kids) in &groups {
            let start = old_cells.len();
            starts.insert(parent, start);
            if restore.contains(&parent) {
                old_cells.push(parents[&parent]);
                old_parents.push(parent);
            } else {
                for &kid in kids.iter() {
                    old_cells.push(self.mesh.cells[kid.0]);
                    old_parents.push(parent);
                }
            }
        }
        if old_cells.len() != reduced {
            return Err(error("coarsened cell count mismatch"));
        }

        // Only non-original midpoint, face-centre and interior-centre vertices
        // that no surviving cell uses are removal candidates; a midpoint or
        // centre still shared by a surviving neighbour stays with its rule.
        let mut used = BTreeSet::new();
        for cell in &old_cells {
            used.extend(cell.iter().copied());
        }
        let mut removed = BTreeSet::new();
        for index in self.mesh.original_vertices..self.mesh.vertices.len() {
            let vertex = VertexId(index);
            if !used.contains(&vertex)
                && (self.mesh.edge_midpoint_parents.contains_key(&vertex)
                    || self.mesh.face_centre_parents.contains_key(&vertex)
                    || self.mesh.center_vertices.contains(&vertex))
            {
                removed.insert(vertex);
            }
        }
        // A split key that survives needs every vertex it references. Keep an
        // otherwise-unused endpoint or corner when its midpoint or centre
        // survives, and repeat so a retained deeper midpoint keeps its own
        // parents. This reaches a fixpoint because the removed set only shrinks.
        loop {
            let mut changed = false;
            for (&(a, b), &mid) in &self.mesh.edge_splits {
                if removed.contains(&mid) {
                    continue;
                }
                if removed.contains(&a) {
                    removed.remove(&a);
                    changed = true;
                }
                if removed.contains(&b) {
                    removed.remove(&b);
                    changed = true;
                }
            }
            for (&centre, &corners) in &self.mesh.face_centre_parents {
                if removed.contains(&centre) {
                    continue;
                }
                for &corner in corners.iter() {
                    if removed.contains(&corner) {
                        removed.remove(&corner);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Drop split keys whose midpoint or centre was removed, in both
        // directions, and reject any surviving one-sided reference.
        let mut old_face_centre_by_key = BTreeMap::new();
        for (&centre, &corners) in &self.mesh.face_centre_parents {
            old_face_centre_by_key.insert(face_key(corners), centre);
        }
        let mut edge_splits = BTreeMap::new();
        for (&(a, b), &mid) in &self.mesh.edge_splits {
            if removed.contains(&a) || removed.contains(&b) || removed.contains(&mid) {
                continue;
            }
            edge_splits.insert((a, b), mid);
        }
        let mut edge_midpoint_parents = BTreeMap::new();
        for (&mid, &(a, b)) in &self.mesh.edge_midpoint_parents {
            if removed.contains(&mid) || removed.contains(&a) || removed.contains(&b) {
                continue;
            }
            edge_midpoint_parents.insert(mid, (a, b));
        }
        for (&(a, b), &mid) in &edge_splits {
            if edge_midpoint_parents.get(&mid) != Some(&(a, b)) {
                return Err(error("split midpoint lost its parent edge"));
            }
        }
        for (&mid, &key) in &edge_midpoint_parents {
            if edge_splits.get(&key) != Some(&mid) {
                return Err(error("midpoint parents lost their edge split"));
            }
        }
        let mut face_splits = BTreeSet::new();
        for &face in &self.mesh.face_splits {
            if face.iter().any(|&v| removed.contains(&v)) {
                continue;
            }
            match old_face_centre_by_key.get(&face) {
                Some(&centre) if !removed.contains(&centre) => {
                    face_splits.insert(face);
                }
                Some(_) => {}
                None => return Err(error("face split has no recorded centre")),
            }
        }
        let mut face_centre_parents = BTreeMap::new();
        for (&centre, &corners) in &self.mesh.face_centre_parents {
            if removed.contains(&centre) || corners.iter().any(|&v| removed.contains(&v)) {
                continue;
            }
            face_centre_parents.insert(centre, corners);
        }
        for &face in &face_splits {
            if !face_centre_parents
                .iter()
                .any(|(_, corners)| face_key(*corners) == face)
            {
                return Err(error("face split lost its centre parents"));
            }
        }
        for (_, &corners) in &face_centre_parents {
            if !face_splits.contains(&face_key(corners)) {
                return Err(error("face centre parents lost their face split"));
            }
        }

        // Collapse split boundary sub-faces before the key cleanup above is
        // applied to the vertex numbering: the restored parent's faces and
        // their midpoints still use the old ids here.
        let old_boundary = collapse_parent_boundary(
            &self.mesh.boundary_faces,
            &parents,
            &self.mesh.edge_splits,
            &self.mesh.face_splits,
            &old_face_centre_by_key,
        )?;

        let new_count = self
            .mesh
            .vertices
            .len()
            .checked_sub(removed.len())
            .ok_or_else(|| error("coarsening size underflow"))?;
        let mut remap = vec![None; self.mesh.vertices.len()];
        let mut vertices = Vec::with_capacity(new_count);
        for (index, &point) in self.mesh.vertices.iter().enumerate() {
            if removed.contains(&VertexId(index)) {
                continue;
            }
            remap[index] = Some(VertexId(vertices.len()));
            vertices.push(point);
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
                renumber(cell[4])?,
                renumber(cell[5])?,
                renumber(cell[6])?,
                renumber(cell[7])?,
            ]);
        }
        let mut new_edge_splits = BTreeMap::new();
        for (&(a, b), &mid) in &edge_splits {
            new_edge_splits.insert((renumber(a)?, renumber(b)?), renumber(mid)?);
        }
        let mut new_edge_midpoint_parents = BTreeMap::new();
        for (&mid, &(a, b)) in &edge_midpoint_parents {
            new_edge_midpoint_parents.insert(renumber(mid)?, (renumber(a)?, renumber(b)?));
        }
        let mut new_face_splits = BTreeSet::new();
        for &face in &face_splits {
            new_face_splits.insert([
                renumber(face[0])?,
                renumber(face[1])?,
                renumber(face[2])?,
                renumber(face[3])?,
            ]);
        }
        let mut new_face_centre_parents = BTreeMap::new();
        for (&centre, &corners) in &face_centre_parents {
            new_face_centre_parents.insert(
                renumber(centre)?,
                [
                    renumber(corners[0])?,
                    renumber(corners[1])?,
                    renumber(corners[2])?,
                    renumber(corners[3])?,
                ],
            );
        }
        let mut center_vertices = BTreeSet::new();
        for &centre in &self.mesh.center_vertices {
            if !removed.contains(&centre) {
                center_vertices.insert(renumber(centre)?);
            }
        }
        let mut boundary_faces = Vec::with_capacity(old_boundary.len());
        let mut boundary_set = BTreeSet::new();
        for face in &old_boundary {
            let new_face = [
                renumber(face[0])?,
                renumber(face[1])?,
                renumber(face[2])?,
                renumber(face[3])?,
            ];
            boundary_faces.push(new_face);
            boundary_set.extend(new_face.iter().copied());
        }

        let mut new_face_centre_by_key = BTreeMap::new();
        for (&centre, &corners) in &new_face_centre_parents {
            if new_face_centre_by_key
                .insert(face_key(corners), centre)
                .is_some()
            {
                return Err(error("two face centres share one face key"));
            }
        }
        let hanging = discover_hanging(&cells, &new_edge_splits, &new_face_centre_by_key)?
            .into_iter()
            .map(|(vertex, masters)| HexHangingNode { vertex, masters })
            .collect();

        // Only sibling groups that survived keep an entry; their cell ids are
        // rebuilt from the candidate's active-cell order. Restored parents have
        // no children and drop all provenance for this level.
        let mut children = BTreeMap::new();
        for (&parent, _) in groups.iter() {
            if restore.contains(&parent) || !self.children.contains_key(&parent) {
                continue;
            }
            let start = *starts
                .get(&parent)
                .ok_or_else(|| error("surviving group has no cell start"))?;
            let _ = start
                .checked_add(8)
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
        }

        let mesh = NonconformingHexMesh {
            vertices,
            cells,
            parent_cells: old_parents,
            edge_splits: new_edge_splits,
            edge_midpoint_parents: new_edge_midpoint_parents,
            face_splits: new_face_splits,
            face_centre_parents: new_face_centre_parents,
            hanging,
            boundary_faces,
            boundary_vertices: boundary_set.into_iter().collect(),
            original_vertices: self.mesh.original_vertices,
            center_vertices,
        };
        mesh.validate()?;
        Ok(Self { mesh, children })
    }

    /// Shared construction for the first and every later transition.
    ///
    /// Parent split maps, explicit face keys, centre-vertex provenance and the
    /// oriented boundary are carried in so canonical reuse, chained hanging
    /// rules and recursive boundary sub-faces work identically at each level.
    /// All sibling provenance is rebuilt for this transition only.
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        parent_vertices: &[Point3],
        parent_cells: &[[VertexId; 8]],
        marked: &[CellId],
        parent_edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
        parent_edge_midpoint_parents: &BTreeMap<VertexId, (VertexId, VertexId)>,
        parent_face_splits: &BTreeSet<[VertexId; 4]>,
        parent_face_centre_parents: &BTreeMap<VertexId, [VertexId; 4]>,
        parent_center_vertices: &BTreeSet<VertexId>,
        parent_boundary: &[[VertexId; 4]],
        original_vertices: usize,
    ) -> Result<Self> {
        if marked.is_empty() {
            return Err(error("empty refinement marking"));
        }
        if original_vertices > parent_vertices.len() {
            return Err(error("original vertex count exceeds vertex list"));
        }
        let parent_cell_count = parent_cells.len();
        let mut marks = BTreeSet::new();
        for &id in marked {
            if !marks.insert(id) {
                return Err(error("duplicate marked cell"));
            }
            if id.0 >= parent_cell_count {
                return Err(error("marked cell index out of bounds"));
            }
        }

        let extra_cells = marks
            .len()
            .checked_mul(7)
            .ok_or_else(|| error("refinement size overflow"))?;
        let cell_capacity = parent_cell_count
            .checked_add(extra_cells)
            .ok_or_else(|| error("refinement size overflow"))?;
        let extra_vertices = marks
            .len()
            .checked_mul(19)
            .ok_or_else(|| error("refinement size overflow"))?;
        let vertex_capacity = parent_vertices
            .len()
            .checked_add(extra_vertices)
            .ok_or_else(|| error("refinement size overflow"))?;

        let mut vertices = Vec::with_capacity(vertex_capacity);
        vertices.extend_from_slice(parent_vertices);

        // Carry every cumulative key and reciprocal map. The key -> centre
        // lookup is rebuilt from the cyclic inverse so existing face centres
        // are reused rather than duplicated at a later level.
        let mut edge_splits = parent_edge_splits.clone();
        let mut edge_midpoint_parents = parent_edge_midpoint_parents.clone();
        let mut face_splits = parent_face_splits.clone();
        let mut face_centre_parents = parent_face_centre_parents.clone();
        let mut face_centre_by_key = BTreeMap::new();
        for (&centre, &corners) in &face_centre_parents {
            if face_centre_by_key
                .insert(face_key(corners), centre)
                .is_some()
            {
                return Err(error("two face centres share one face key"));
            }
        }
        let mut center_vertices = parent_center_vertices.clone();

        let mut cells = Vec::with_capacity(cell_capacity);
        let mut cell_parents = Vec::with_capacity(cell_capacity);
        let mut children = BTreeMap::new();

        for (index, &cell) in parent_cells.iter().enumerate() {
            let parent_id = CellId(index);
            if !marks.contains(&parent_id) {
                cells.push(cell);
                cell_parents.push(parent_id);
                continue;
            }

            // dyadic[x][y][z] holds the vertex at (x/2, y/2, z/2).
            let mut dyadic = [[[VertexId(0); 3]; 3]; 3];
            for (local, &reference) in REFERENCE_CORNERS.iter().enumerate() {
                let slot = corner_slot(reference);
                dyadic[slot[0]][slot[1]][slot[2]] = cell[local];
            }

            for &edge in HEX_EDGE_VERTICES.iter() {
                let a = cell[edge[0]];
                let b = cell[edge[1]];
                let id = midpoint_vertex(
                    &mut vertices,
                    &mut edge_splits,
                    &mut edge_midpoint_parents,
                    a,
                    b,
                )?;
                let sa = corner_slot(REFERENCE_CORNERS[edge[0]]);
                let sb = corner_slot(REFERENCE_CORNERS[edge[1]]);
                let slot = [
                    (sa[0] + sb[0]) / 2,
                    (sa[1] + sb[1]) / 2,
                    (sa[2] + sb[2]) / 2,
                ];
                dyadic[slot[0]][slot[1]][slot[2]] = id;
            }

            for &face in HEX_FACE_VERTICES.iter() {
                let cyclic = [cell[face[0]], cell[face[1]], cell[face[2]], cell[face[3]]];
                let id = face_centre_vertex(
                    &mut vertices,
                    &mut face_centre_by_key,
                    &mut face_splits,
                    &mut face_centre_parents,
                    cyclic,
                )?;
                let mut sum = [0usize; 3];
                for &local in face.iter() {
                    let slot = corner_slot(REFERENCE_CORNERS[local]);
                    for axis in 0..3 {
                        sum[axis] += slot[axis];
                    }
                }
                // A face has two varying axes (slots 0+2+0+2 = 4) and one
                // constant axis (0 or 8), so the integer mean is its slot.
                let slot = [sum[0] / 4, sum[1] / 4, sum[2] / 4];
                dyadic[slot[0]][slot[1]][slot[2]] = id;
            }

            // The cell centre is an ordinary free interior DoF, never a slave.
            // Its dyadic coordinate is the eighth-corner mean; it is unique to
            // this parent, so it is never reused across neighbours.
            let mut centre_key = cell;
            centre_key.sort();
            let _ = vertices
                .len()
                .checked_add(1)
                .ok_or_else(|| error("vertex index overflow"))?;
            let centre_id = VertexId(vertices.len());
            let centre_point = average(&vertices, &centre_key)?;
            vertices.push(centre_point);
            center_vertices.insert(centre_id);
            dyadic[1][1][1] = centre_id;

            // Child k is the octant adjacent to parent corner k. Its local
            // corner l sits at dyadic slot bits(k) + bits(l).
            let start = cells.len();
            let _ = start
                .checked_add(8)
                .ok_or_else(|| error("cell index overflow"))?;
            let mut group = [CellId(0); 8];
            for (child, &reference) in REFERENCE_CORNERS.iter().enumerate() {
                let octant = corner_bits(reference);
                let mut child_cell = [VertexId(0); 8];
                for (local, &local_reference) in REFERENCE_CORNERS.iter().enumerate() {
                    let bit = corner_bits(local_reference);
                    let slot = [octant[0] + bit[0], octant[1] + bit[1], octant[2] + bit[2]];
                    child_cell[local] = dyadic[slot[0]][slot[1]][slot[2]];
                }
                cells.push(child_cell);
                cell_parents.push(parent_id);
                group[child] = CellId(start + child);
            }
            children.insert(parent_id, group);
        }

        // Re-derive the exact slave set with the same walk validate uses.
        let hanging = discover_hanging(&cells, &edge_splits, &face_centre_by_key)?
            .into_iter()
            .map(|(vertex, masters)| HexHangingNode { vertex, masters })
            .collect();

        // Exterior faces inherit orientation and expand only where a parent
        // boundary face was split; never infer them from active-cell incidence.
        let (boundary_faces, boundary_vertices) = split_boundary_faces(
            parent_boundary,
            &edge_splits,
            &face_splits,
            &face_centre_by_key,
        )?;

        let mesh = NonconformingHexMesh {
            vertices,
            cells,
            parent_cells: cell_parents,
            edge_splits,
            edge_midpoint_parents,
            face_splits,
            face_centre_parents,
            hanging,
            boundary_faces,
            boundary_vertices: boundary_vertices.into_iter().collect(),
            original_vertices,
            center_vertices,
        };
        mesh.validate()?;
        Ok(Self { mesh, children })
    }

    /// Build the hanging rules of this level without touching the frozen
    /// constraint module (RFC-0007 §3 guards 1, 2, 5, 6, 9; ADR-0010 D3, D4).
    ///
    /// A split edge contributes one rule `u_m = ½(u_a + u_b)` using its two
    /// recorded canonical endpoints. A one-sided split face contributes exactly
    /// one rule `u_f = ¼(u_a + u_b + u_c + u_d)` using its four recorded distinct
    /// corners at reference `(½,½)`: a two-corner face rule is the primary
    /// silent-wrong path and is rejected. Both rules go through the unchanged
    /// [`AffineConstraints::add`], and masters may themselves be slaves because
    /// [`AffineConstraints::close`] develops chains in topological order.
    ///
    /// The mesh fields are public, so `validate` is re-run first and the split
    /// maps, slave geometry and required slave set are then re-derived locally:
    /// reciprocal edge/face maps, four real face edges, true affine midpoints,
    /// four-corner face centres, duplicate slaves and the cached `hanging` list
    /// are all re-checked rather than trusted. A cell centre never receives a
    /// rule and stays in [`free_dofs`](crate::constraints::ClosedConstraints::free_dofs)
    /// after closing.
    pub fn hanging_constraints(&self) -> Result<AffineConstraints> {
        self.mesh.validate()?;

        let point = |id: VertexId| -> Result<Point3> {
            self.mesh
                .vertices
                .get(id.0)
                .copied()
                .ok_or_else(|| error("constraint master vertex id out of bounds"))
        };

        // Locally rebuild the face key -> centre lookup and require reciprocal
        // split maps. The cyclic inverse identifies the four real face edges;
        // a canonical sorted key alone cannot.
        let mut face_centre_by_key = BTreeMap::new();
        for (&centre, &corners) in &self.mesh.face_centre_parents {
            let key = face_key(corners);
            if !self.mesh.face_splits.contains(&key) {
                return Err(error("face centre has no matching face split"));
            }
            if face_centre_by_key.insert(key, centre).is_some() {
                return Err(error("two face centres share one face key"));
            }
            for i in 0..4 {
                let edge = edge_key(corners[i], corners[(i + 1) % 4]);
                if !self.mesh.edge_splits.contains_key(&edge) {
                    return Err(error("face split is missing a canonical edge split"));
                }
            }
        }
        for &face in &self.mesh.face_splits {
            if !face_centre_by_key.contains_key(&face) {
                return Err(error("face split has no recorded centre"));
            }
        }
        for (&(a, b), &mid) in &self.mesh.edge_splits {
            if self.mesh.edge_midpoint_parents.get(&mid) != Some(&(a, b)) {
                return Err(error("edge split has no matching midpoint parents"));
            }
            if self.mesh.center_vertices.contains(&mid)
                || self.mesh.face_centre_parents.contains_key(&mid)
            {
                return Err(error("edge split midpoint is a face or cell centre"));
            }
            if !is_affine_midpoint(point(mid)?, point(a)?, point(b)?) {
                return Err(error(
                    "edge slave is not the true affine midpoint of its masters",
                ));
            }
        }
        for (&mid, &(a, b)) in &self.mesh.edge_midpoint_parents {
            if self.mesh.edge_splits.get(&edge_key(a, b)) != Some(&mid) {
                return Err(error("midpoint parents disagree with edge splits"));
            }
        }

        // Re-check every cached rule independently, then compare it with the
        // slave set re-derived from active cells and the locally rebuilt maps.
        let mut actual = BTreeMap::new();
        for hanging in &self.mesh.hanging {
            if self.mesh.center_vertices.contains(&hanging.vertex) {
                return Err(error("cell centre cannot be a hanging node slave"));
            }
            if actual.insert(hanging.vertex, hanging.masters).is_some() {
                return Err(error("duplicate hanging node slave"));
            }
            match hanging.masters {
                HexMasters::Edge([a, b]) => {
                    if self.mesh.edge_splits.get(&edge_key(a, b)) != Some(&hanging.vertex) {
                        return Err(error("edge slave is not the recorded split midpoint"));
                    }
                    if self.mesh.edge_midpoint_parents.get(&hanging.vertex) != Some(&(a, b)) {
                        return Err(error("edge slave masters disagree with midpoint parents"));
                    }
                    if !is_affine_midpoint(point(hanging.vertex)?, point(a)?, point(b)?) {
                        return Err(error(
                            "edge slave is not the true affine midpoint of its masters",
                        ));
                    }
                }
                HexMasters::Face(corners) => {
                    if face_key(corners) != corners {
                        return Err(error("face slave masters are not canonical"));
                    }
                    if corners.windows(2).any(|pair| pair[0] == pair[1]) {
                        return Err(error("face slave has repeated masters"));
                    }
                    let recorded = self
                        .mesh
                        .face_centre_parents
                        .get(&hanging.vertex)
                        .ok_or_else(|| error("face slave has no recorded corners"))?;
                    if face_key(*recorded) != corners {
                        return Err(error(
                            "face slave masters disagree with face centre parents",
                        ));
                    }
                    if face_centre_by_key.get(&corners) != Some(&hanging.vertex) {
                        return Err(error("face slave is not the recorded face centre"));
                    }
                    let mut points = [point(corners[0])?; 4];
                    for (slot, &id) in corners.iter().enumerate() {
                        points[slot] = point(id)?;
                    }
                    if !is_face_centre(point(hanging.vertex)?, points) {
                        return Err(error(
                            "face slave is not at reference (1/2,1/2) of its face",
                        ));
                    }
                }
            }
        }
        let derived = discover_hanging(
            &self.mesh.cells,
            &self.mesh.edge_splits,
            &face_centre_by_key,
        )?;
        for vertex in derived.keys() {
            if !actual.contains_key(vertex) {
                return Err(error("active interface slave is missing from hanging"));
            }
        }
        for vertex in actual.keys() {
            if !derived.contains_key(vertex) {
                return Err(error("hanging node is not an active interface slave"));
            }
        }
        for (vertex, masters) in &derived {
            if actual.get(vertex) != Some(masters) {
                return Err(error("hanging node masters disagree with derived topology"));
            }
        }

        let mut builder = AffineConstraints::new(self.mesh.vertices.len());
        for (&vertex, masters) in &derived {
            if self.mesh.center_vertices.contains(&vertex) {
                return Err(error("cell centre cannot be a hanging node slave"));
            }
            let terms: Vec<(usize, f64)> = match *masters {
                HexMasters::Edge([a, b]) => vec![(a.0, 0.5), (b.0, 0.5)],
                HexMasters::Face([a, b, c, d]) => {
                    vec![(a.0, 0.25), (b.0, 0.25), (c.0, 0.25), (d.0, 0.25)]
                }
            };
            if terms.iter().any(|&(_, weight)| !weight.is_finite()) {
                return Err(error("nonfinite constraint coefficient"));
            }
            builder.add(vertex.0, 0.0, &terms)?;
        }
        Ok(builder)
    }

    /// Prolong a scalar Q1 nodal field onto this level (RFC-0007 §5, §6).
    ///
    /// `values` has one entry per vertex of this mesh: masters keep their input
    /// values, split edges take the affine average of their two masters and
    /// split faces the four-corner mean. A master may itself be a slave, so the
    /// rules are resolved in topological order with an iterative visited set,
    /// exactly like [`AffineConstraints::close`], independently of vertex index
    /// order; a cycle is an error. On a trilinearly mapped cell the resulting
    /// nodal field reproduces the parent Q1 trace exactly at every fine Gauss
    /// point.
    ///
    /// Cell centres are *starting* interpolation values supplied in `values`
    /// (for example from conforming prolongation). They are copied through
    /// untouched: they are free interior DoFs and never constrained, so a
    /// later solve may change them. Nonfinite input or computed values are `Err`.
    pub fn prolongate_q1(&self, values: &[f64]) -> Result<Vec<f64>> {
        self.mesh.validate()?;
        let n = self.mesh.vertices.len();
        if values.len() != n || values.iter().any(|value| !value.is_finite()) {
            return Err(error("invalid parent Q1 field for prolongation"));
        }
        let mut result = values.to_vec();

        // Every split midpoint and face centre is unknown; the remaining
        // vertices (including cell centres) keep their starting values.
        let mut slaves = BTreeSet::new();
        for &mid in self.mesh.edge_midpoint_parents.keys() {
            if mid.0 >= n || !slaves.insert(mid) {
                return Err(error("invalid edge midpoint in prolongation"));
            }
        }
        for &centre in self.mesh.face_centre_parents.keys() {
            if centre.0 >= n || !slaves.insert(centre) {
                return Err(error("invalid face centre in prolongation"));
            }
        }

        let mut indegree: BTreeMap<VertexId, usize> = BTreeMap::new();
        let mut dependents: BTreeMap<VertexId, Vec<VertexId>> = BTreeMap::new();
        for &id in &slaves {
            let masters: Vec<VertexId> =
                if let Some(&(a, b)) = self.mesh.edge_midpoint_parents.get(&id) {
                    vec![a, b]
                } else if let Some(&corners) = self.mesh.face_centre_parents.get(&id) {
                    corners.to_vec()
                } else {
                    return Err(error("slave has no recorded masters in prolongation"));
                };
            let mut count = 0;
            for master in masters {
                if slaves.contains(&master) {
                    count += 1;
                    dependents.entry(master).or_default().push(id);
                }
            }
            indegree.insert(id, count);
        }

        let mut ready: BTreeSet<VertexId> = slaves
            .iter()
            .copied()
            .filter(|id| indegree[id] == 0)
            .collect();
        let mut resolved = 0usize;
        while let Some(&id) = ready.iter().next() {
            ready.remove(&id);
            let value = if let Some(&(a, b)) = self.mesh.edge_midpoint_parents.get(&id) {
                0.5 * result[a.0] + 0.5 * result[b.0]
            } else {
                let corners =
                    self.mesh.face_centre_parents.get(&id).ok_or_else(|| {
                        error("face centre has no recorded corners in prolongation")
                    })?;
                let mut sum = 0.0;
                for &corner in corners.iter() {
                    sum += 0.25 * result[corner.0];
                }
                sum
            };
            if !value.is_finite() {
                return Err(error("nonfinite interpolated Q1 value"));
            }
            result[id.0] = value;
            resolved += 1;
            for &next in dependents.get(&id).into_iter().flatten() {
                let remaining = indegree
                    .get_mut(&next)
                    .ok_or_else(|| error("unknown prolongation dependency"))?;
                *remaining = (*remaining)
                    .checked_sub(1)
                    .ok_or_else(|| error("invalid prolongation dependency count"))?;
                if *remaining == 0 {
                    ready.insert(next);
                }
            }
        }
        if resolved != slaves.len() || result.iter().any(|value| !value.is_finite()) {
            return Err(error(
                "cyclic slave parent graph or nonfinite prolonged Q1 field",
            ));
        }
        Ok(result)
    }

    /// The refined-level mesh: active cells with cross-level split provenance.
    pub fn mesh(&self) -> &NonconformingHexMesh {
        &self.mesh
    }

    /// The eight children of a refined parent, in canonical octant order:
    /// adjacent to parent corner 0, 1, ..., 7.
    ///
    /// Returns `Err` for an unrefined or out-of-range parent id.
    pub fn children(&self, parent: CellId) -> Result<[CellId; 8]> {
        self.children
            .get(&parent)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// The level-scoped parent of an active cell.
    ///
    /// A refined child maps to its marked parent; an unrefined cell maps to
    /// itself. Returns `Err` for an out-of-range id.
    pub fn parent_cell(&self, child: CellId) -> Result<CellId> {
        self.mesh
            .parent_cells
            .get(child.0)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Assemble the unconstrained Q1 Poisson volume system `-Δu = f` on the
    /// active eight-vertex cells (RFC-0007 §6; ADR-0010 D5).
    ///
    /// One DoF per vertex — including hanging edge/face nodes and interior
    /// cell centres — is numbered through [`DofHandler::from_vertex_count`] as
    /// the sole count-only seam; no connectivity accessor and no [`HexMesh`]
    /// view is used. The mesh guard is re-run at entry because every mesh field
    /// is public and may have been mutated.
    ///
    /// Each active cell delegates to [`poisson_q1`] (which reuses
    /// [`TrilinearHex`], [`crate::hex::shape_values`],
    /// [`crate::hex::reference_gradients`], and
    /// [`crate::quadrature::hex_degree_5`] with identity diffusion and zero
    /// reaction). Only volume terms are assembled: hanging rules and Dirichlet
    /// boundary values stay with the caller in a single [`AffineConstraints`]
    /// builder (`hanging_constraints` first, then Dirichlet on non-slave
    /// boundary vertices, then `close`, `condense`, solver, and `reconstruct`).
    /// The returned matrix is not checked for positive definiteness.
    pub fn assemble_poisson<F: Fn(Point3) -> f64>(
        &self,
        source: F,
    ) -> Result<(CsrMatrix, Vec<f64>)> {
        self.mesh.validate()?;
        let dofs = DofHandler::from_vertex_count(self.mesh.vertices.len());
        let n = dofs.count();
        // Guard the square index space before using vertex ids as matrix ids.
        let _ = n
            .checked_mul(n)
            .ok_or_else(|| error("system dimension overflow"))?;
        let mut matrix = CooBuilder::new(n, n);
        let mut rhs: Vec<f64> = vec![0.0; n];

        for (i, cell) in self.mesh.cells.iter().enumerate() {
            let mut points = [Point3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }; 8];
            for (slot, &vertex) in cell.iter().enumerate() {
                points[slot] = self
                    .mesh
                    .vertices
                    .get(vertex.0)
                    .copied()
                    .ok_or_else(|| error("cell vertex out of bounds"))?;
            }
            let local = poisson_q1(points, |p| source(p))
                .map_err(|e| Error(format!("cell {}: {}", i, e)))?;
            for r in 0..8 {
                let row = cell[r].0;
                let accumulated = *rhs
                    .get(row)
                    .ok_or_else(|| error("right hand side index out of bounds"))?
                    + local.rhs[r];
                if !accumulated.is_finite() {
                    return Err(error("nonfinite assembled right hand side"));
                }
                rhs[row] = accumulated;
                for c in 0..8 {
                    matrix.add(row, cell[c].0, local.matrix[r][c])?;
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

/// Wrap a caller-supplied base mesh as a level-zero transition.
///
/// A history root has no sibling groups: every active cell is an independent
/// parent when the first transition is appended. The mesh is cloned so later
/// levels never share storage with the base level.
fn root_transition(mesh: &NonconformingHexMesh) -> Result<NonconformingHexRefinement> {
    mesh.validate()?;
    Ok(NonconformingHexRefinement {
        mesh: mesh.clone(),
        children: BTreeMap::new(),
    })
}

/// A stack of nonconforming transitions retaining every hexahedral mesh level
/// (RFC-0007 §6; mirror of the tetrahedral history).
///
/// Each level is stored as a full [`NonconformingHexRefinement`] transition with
/// its own [`NonconformingHexMesh`], so level-scoped provenance (sibling groups,
/// parent cells, split maps and hanging rules) stays with its own level.
/// [`mesh`](Self::mesh) and [`mesh_at`](Self::mesh_at) expose read-only views;
/// no mutable mesh or transition is handed out, and no [`HexMesh`] view is built
/// over a nonconforming cell list.
///
/// [`refine`](Self::refine) builds the next transition off to the side and
/// commits it only after validation, so empty markings, stale ids and other
/// rejected candidates leave the history unchanged. Successive levels stay
/// distinguishable because empty markings are rejected.
/// [`coarsen_last`](Self::coarsen_last) removes the entire latest level; it is
/// not selective element coarsening and cannot remove the base level.
///
/// All `CellId` and `VertexId` values are index-based and level-scoped
/// (ADR-0003 §4). Marks passed to [`refine`](Self::refine) must come from the
/// current level's [`mesh`](Self::mesh); ids retained from an older level are
/// stale and must never be reused for a new transition.
#[derive(Debug, Clone)]
pub struct NonconformingHexRefinementHistory {
    base: NonconformingHexMesh,
    transitions: Vec<NonconformingHexRefinement>,
}

impl NonconformingHexRefinementHistory {
    /// Start at level zero with a caller-supplied mesh. Geometric conformity
    /// and nonoverlap remain caller obligations, as for [`HexMesh`]. Structural
    /// invariants are checked in debug builds; use [`try_new`](Self::try_new)
    /// for untrusted input.
    pub fn new(mesh: NonconformingHexMesh) -> Self {
        debug_assert!(mesh.validate().is_ok(), "invalid NonconformingHexMesh");
        Self {
            base: mesh,
            transitions: Vec::new(),
        }
    }

    /// Fallible constructor for a level-zero mesh: checks the structural
    /// invariants documented on [`NonconformingHexMesh`] before storing it.
    /// An empty or otherwise invalid mesh is rejected; geometric conformity is
    /// still a caller obligation.
    pub fn try_new(mesh: NonconformingHexMesh) -> Result<Self> {
        mesh.validate()?;
        Ok(Self {
            base: mesh,
            transitions: Vec::new(),
        })
    }

    /// Index of the current level; the mesh passed to [`new`](Self::new) is
    /// level zero.
    pub fn level(&self) -> usize {
        debug_assert!(self.mesh().validate().is_ok(), "invalid hex mesh level");
        self.transitions.len()
    }

    /// Mesh at the current level. Ids are meaningful only at this level.
    pub fn mesh(&self) -> &NonconformingHexMesh {
        let mesh = self
            .transitions
            .last()
            .map_or(&self.base, NonconformingHexRefinement::mesh);
        debug_assert!(mesh.validate().is_ok(), "invalid hex mesh level");
        mesh
    }

    /// Mesh at a retained level, from zero through [`level`](Self::level).
    /// Out-of-range levels return `Err` rather than panicking, and every stored
    /// level is revalidated before it is returned.
    pub fn mesh_at(&self, level: usize) -> Result<&NonconformingHexMesh> {
        self.mesh().validate()?;
        let mesh = if level == 0 {
            &self.base
        } else {
            self.transitions
                .get(level - 1)
                .map(NonconformingHexRefinement::mesh)
                .ok_or_else(|| error("refinement level out of bounds"))?
        };
        mesh.validate()?;
        Ok(mesh)
    }

    /// Refine the current level, appending the resulting transition. The
    /// current mesh is validated on entry, an empty selection is rejected, and
    /// the candidate is built and validated before it is committed, so errors
    /// leave the history unchanged. At level zero the base mesh is wrapped in a
    /// root transition with empty sibling provenance.
    ///
    /// Marks must be current-level [`CellId`]s. After a successful call every
    /// old-level id is stale (ADR-0003 §4).
    pub fn refine(&mut self, marked: &[CellId]) -> Result<()> {
        self.mesh().validate()?;
        if marked.is_empty() {
            return Err(error("cannot append an empty refinement"));
        }
        let next = match self.transitions.last() {
            Some(current) => current.refine(marked)?,
            None => root_transition(&self.base)?.refine(marked)?,
        };
        next.mesh().validate()?;
        self.transitions.push(next);
        Ok(())
    }

    /// Remove the entire latest refinement level. The current mesh is
    /// validated on entry; popping the last transition leaves every earlier
    /// level byte-unchanged. At level zero there is no transition to remove, so
    /// this returns `Err` and the history is unchanged. Sibling groups were
    /// guarded all-or-nothing when that level was built.
    pub fn coarsen_last(&mut self) -> Result<()> {
        self.mesh().validate()?;
        if self.transitions.pop().is_none() {
            return Err(error("cannot coarsen the base level"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod constraint_and_prolongation_tests {
    use super::*;
    use crate::hex::UniformRefinement;
    use crate::quadrature::hex_degree_5;

    fn warp(x: f64, y: f64, z: f64) -> Point3 {
        Point3 {
            x: x + 0.05 * y * z,
            y: y + 0.1 * x * z,
            z: z + 0.15 * x * y,
        }
    }

    fn warped_2x2x2_hex_mesh() -> HexMesh {
        let mut vertices = Vec::new();
        for k in 0..3 {
            for j in 0..3 {
                for i in 0..3 {
                    vertices.push(warp(i as f64, j as f64, k as f64));
                }
            }
        }
        let index = |i: usize, j: usize, k: usize| VertexId((k * 3 + j) * 3 + i);
        let mut cells = Vec::new();
        for k in 0..2 {
            for j in 0..2 {
                for i in 0..2 {
                    cells.push([
                        index(i, j, k),
                        index(i + 1, j, k),
                        index(i + 1, j + 1, k),
                        index(i, j + 1, k),
                        index(i, j, k + 1),
                        index(i + 1, j, k + 1),
                        index(i + 1, j + 1, k + 1),
                        index(i, j + 1, k + 1),
                    ]);
                }
            }
        }
        HexMesh::new(vertices, cells).unwrap()
    }

    fn check_rule(closed: &crate::constraints::ClosedConstraints, mesh: &NonconformingHexMesh) {
        let values = closed
            .reconstruct(&vec![1.25; closed.free_dofs().len()])
            .unwrap();
        for h in &mesh.hanging {
            match h.masters {
                HexMasters::Edge([a, b]) => {
                    assert!((values[h.vertex.0] - 0.5 * (values[a.0] + values[b.0])).abs() < 1e-12);
                }
                HexMasters::Face([a, b, c, d]) => {
                    let mean = 0.25 * (values[a.0] + values[b.0] + values[c.0] + values[d.0]);
                    assert!((values[h.vertex.0] - mean).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn warped_face_four_master_trace_and_chain() {
        let mesh = warped_2x2x2_hex_mesh();
        let r = NonconformingHexRefinement::new(&mesh, &[CellId(1)]).unwrap();
        let faces: Vec<_> = r
            .mesh()
            .hanging
            .iter()
            .filter(|h| matches!(h.masters, HexMasters::Face(_)))
            .collect();
        assert!(!faces.is_empty(), "expected a split-face slave");
        for h in &faces {
            if let HexMasters::Face(corners) = h.masters {
                assert_eq!(corners.len(), 4);
                let mut sorted = corners;
                sorted.sort();
                assert!(sorted.windows(2).all(|pair| pair[0] != pair[1]));
            }
        }
        let centre = *r.mesh().center_vertices().iter().next().unwrap();
        assert!(!r.mesh().hanging.iter().any(|h| h.vertex == centre));

        let closed = r.hanging_constraints().unwrap().close().unwrap();
        assert!(closed.free_dofs().contains(&centre.0));
        check_rule(&closed, r.mesh());

        // Crafted vector: four-corner mean differs from any two-corner mean.
        let masters = match faces[0].masters {
            HexMasters::Face(c) => c,
            _ => unreachable!(),
        };
        let crafted = [0.0_f64, 1.0, 2.0, 10.0];
        let mut reduced = vec![0.0; closed.free_dofs().len()];
        for (slot, &id) in masters.iter().enumerate() {
            if let Some(index) = closed.free_dofs().iter().position(|&d| d == id.0) {
                reduced[index] = crafted[slot];
            }
        }
        let values = closed.reconstruct(&reduced).unwrap();
        let face_mean = crafted.iter().sum::<f64>() / 4.0;
        assert!((values[faces[0].vertex.0] - face_mean).abs() < 1e-12);
        let two_corner_mean = 0.5 * (crafted[0] + crafted[2]);
        assert!((face_mean - two_corner_mean).abs() > 1.0);

        // Unbalanced chain: refine a child on the shared face and check every
        // original rule still holds after close(), including chained slaves.
        let child = r.children(CellId(1)).unwrap()[1];
        let chain = r.refine(&[child]).unwrap();
        let closed_chain = chain.hanging_constraints().unwrap().close().unwrap();
        check_rule(&closed_chain, chain.mesh());
        assert!(chain
            .mesh()
            .hanging
            .iter()
            .any(|h| matches!(h.masters, HexMasters::Edge([a, b]) if chain.mesh().edge_midpoint_parents.contains_key(&a) || chain.mesh().edge_midpoint_parents.contains_key(&b))));

        // Caller-mutated cached hanging is caught locally.
        let mut mutated = chain.mesh().clone();
        mutated.hanging.clear();
        let bad = NonconformingHexRefinement {
            mesh: mutated,
            children: chain.children.clone(),
        };
        assert!(bad.hanging_constraints().is_err());
    }

    #[test]
    fn prolongate_q1_exact_on_warped_cell() {
        let mut vertices = Vec::new();
        for &corner in REFERENCE_CORNERS.iter() {
            vertices.push(warp(corner.x, corner.y, corner.z));
        }
        let cell = [
            VertexId(0),
            VertexId(1),
            VertexId(2),
            VertexId(3),
            VertexId(4),
            VertexId(5),
            VertexId(6),
            VertexId(7),
        ];
        let parent = HexMesh::new(vertices, vec![cell]).unwrap();
        let conforming = UniformRefinement::new(&parent).unwrap();
        let r = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
        assert_eq!(conforming.mesh().vertices(), r.mesh().vertices.as_slice());

        let g = |p: Point3| 1.0 + p.x + 2.0 * p.y - 3.0 * p.z + 4.0 * p.x * p.y * p.z;
        let mut references = vec![None; conforming.mesh().vertices().len()];
        let groups = conforming.children(CellId(0)).unwrap();
        for (octant, &kid) in groups.iter().enumerate() {
            let bits = corner_bits(REFERENCE_CORNERS[octant]);
            let child = conforming.mesh().cells()[kid.0];
            for (local, &vertex) in child.iter().enumerate() {
                let bit = corner_bits(REFERENCE_CORNERS[local]);
                references[vertex.0] = Some(Point3 {
                    x: (bits[0] + bit[0]) as f64 / 2.0,
                    y: (bits[1] + bit[1]) as f64 / 2.0,
                    z: (bits[2] + bit[2]) as f64 / 2.0,
                });
            }
        }
        let values: Vec<f64> = references
            .iter()
            .map(|reference| g(reference.unwrap()))
            .collect();
        let prolonged = r.prolongate_q1(&values).unwrap();
        assert_eq!(prolonged.len(), r.mesh().vertices.len());

        let children = r.children(CellId(0)).unwrap();
        for (octant, &kid) in children.iter().enumerate() {
            let bits = corner_bits(REFERENCE_CORNERS[octant]);
            let active = &r.mesh().cells[kid.0];
            let points = active.map(|v| r.mesh().vertices[v.0]);
            let fine = TrilinearHex::new(points).unwrap();
            for qp in hex_degree_5().iter() {
                let parent_ref = Point3 {
                    x: (bits[0] as f64 + qp.point.x) / 2.0,
                    y: (bits[1] as f64 + qp.point.y) / 2.0,
                    z: (bits[2] as f64 + qp.point.z) / 2.0,
                };
                let shape = crate::hex::shape_values(qp.point);
                let mut trace = 0.0;
                for i in 0..8 {
                    trace += shape[i] * prolonged[active[i].0];
                }
                assert!((trace - g(parent_ref)).abs() < 1e-12);
                let _ = &fine;
            }
        }
    }

    #[test]
    fn two_level_unbalanced_face_constrains_interior_cross_edges_and_validate_guards() {
        // Two warped hexes sharing the x = 1 face: refine cell 0 to level 1,
        // then refine all four level-1 children touching the shared face to
        // level 2 while leaving cell 1 unrefined. None of the four level-1
        // interior cross-edges `(mid_i, face_centre)` belongs to an active
        // cell, yet their midpoints must all appear in `hanging`.
        let mut vertices = Vec::new();
        for k in 0..2 {
            for j in 0..2 {
                for i in 0..3 {
                    vertices.push(warp(i as f64, j as f64, k as f64));
                }
            }
        }
        let idx = |i: usize, j: usize, k: usize| VertexId((k * 2 + j) * 3 + i);
        let cells = vec![
            [
                idx(0, 0, 0),
                idx(1, 0, 0),
                idx(1, 1, 0),
                idx(0, 1, 0),
                idx(0, 0, 1),
                idx(1, 0, 1),
                idx(1, 1, 1),
                idx(0, 1, 1),
            ],
            [
                idx(1, 0, 0),
                idx(2, 0, 0),
                idx(2, 1, 0),
                idx(1, 1, 0),
                idx(1, 0, 1),
                idx(2, 0, 1),
                idx(2, 1, 1),
                idx(1, 1, 1),
            ],
        ];
        let parent = HexMesh::new(vertices, cells).unwrap();
        let level1 = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
        let shared_face = [idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1), idx(1, 0, 1)];
        let face_centre = level1
            .mesh()
            .face_centre_parents
            .iter()
            .find_map(|(&c, &corners)| (face_key(corners) == face_key(shared_face)).then_some(c))
            .unwrap();
        let edge_mids: Vec<VertexId> = (0..4)
            .map(|i| level1.mesh().edge_splits[&edge_key(shared_face[i], shared_face[(i + 1) % 4])])
            .collect();

        // Octants 1, 2, 5, 6 of CellId(0) are the four children on xi = 1.
        let children = level1.children(CellId(0)).unwrap();
        let level2 = level1
            .refine(&[children[1], children[2], children[5], children[6]])
            .unwrap();
        let mesh2 = level2.mesh();
        mesh2.validate().unwrap();

        for &mid in &edge_mids {
            let cross_mid = mesh2.edge_splits[&edge_key(mid, face_centre)];
            assert!(
                mesh2.hanging.iter().any(|h| h.vertex == cross_mid
                    && h.masters
                        == HexMasters::Edge([
                            edge_key(mid, face_centre).0,
                            edge_key(mid, face_centre).1
                        ])),
                "interior cross-edge midpoint {:?} must be a hanging slave",
                cross_mid
            );
        }

        let closed = level2.hanging_constraints().unwrap().close().unwrap();
        check_rule(&closed, mesh2);

        // Validate guards for out-of-range / self-corner face centre and
        // duplicate boundary_vertices.
        let mut bad_centre_oob = mesh2.clone();
        bad_centre_oob
            .face_centre_parents
            .insert(VertexId(mesh2.vertices.len() + 5), shared_face);
        assert!(bad_centre_oob.validate().is_err());

        let mut bad_centre_self = mesh2.clone();
        bad_centre_self
            .face_centre_parents
            .insert(shared_face[0], shared_face);
        assert!(bad_centre_self.validate().is_err());

        let mut dup_bv = mesh2.clone();
        let first_bv = dup_bv.boundary_vertices[0];
        dup_bv.boundary_vertices.push(first_bv);
        assert!(dup_bv.validate().is_err());
    }
}

#[cfg(test)]
mod assembly_tests {
    use super::*;
    use crate::lac::{conjugate_gradient, CgOptions};

    fn grid_mesh(nx: usize, ny: usize, nz: usize, warped: bool) -> HexMesh {
        let mut vertices = Vec::new();
        for k in 0..=nz {
            for j in 0..=ny {
                for i in 0..=nx {
                    let x = i as f64;
                    let y = j as f64;
                    let z = k as f64;
                    let point = if warped {
                        Point3 {
                            x: x + 0.04 * y * z,
                            y: y + 0.06 * x * z,
                            z: z + 0.08 * x * y,
                        }
                    } else {
                        Point3 { x, y, z }
                    };
                    vertices.push(point);
                }
            }
        }
        let stride_y = nx + 1;
        let stride_z = (nx + 1) * (ny + 1);
        let idx = |i: usize, j: usize, k: usize| VertexId(k * stride_z + j * stride_y + i);
        let mut cells = Vec::new();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    cells.push([
                        idx(i, j, k),
                        idx(i + 1, j, k),
                        idx(i + 1, j + 1, k),
                        idx(i, j + 1, k),
                        idx(i, j, k + 1),
                        idx(i + 1, j, k + 1),
                        idx(i + 1, j + 1, k + 1),
                        idx(i, j + 1, k + 1),
                    ]);
                }
            }
        }
        HexMesh::new(vertices, cells).unwrap()
    }

    fn check_hanging_rules(mesh: &NonconformingHexMesh, u: &[f64]) {
        for h in &mesh.hanging {
            match h.masters {
                HexMasters::Edge([a, b]) => {
                    let expected = 0.5 * (u[a.0] + u[b.0]);
                    assert!(
                        (u[h.vertex.0] - expected).abs() < 1e-10,
                        "edge slave {:?} violated two-master rule: {} vs {}",
                        h.vertex,
                        u[h.vertex.0],
                        expected
                    );
                }
                HexMasters::Face([a, b, c, d]) => {
                    let expected = 0.25 * (u[a.0] + u[b.0] + u[c.0] + u[d.0]);
                    assert!(
                        (u[h.vertex.0] - expected).abs() < 1e-10,
                        "face slave {:?} violated four-master rule: {} vs {}",
                        h.vertex,
                        u[h.vertex.0],
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn assemble_poisson_is_square_finite_and_rejects_nonfinite_source() {
        let base = grid_mesh(3, 3, 3, true);
        let center_cell = CellId(13);
        let level = NonconformingHexRefinement::new(&base, &[center_cell]).unwrap();
        let n = level.mesh().vertices.len();

        let source = |p: Point3| 1.0 + p.x - 0.5 * p.y + 0.25 * p.z;
        let (matrix, rhs) = level.assemble_poisson(source).unwrap();
        assert_eq!(matrix.rows(), n);
        assert_eq!(matrix.cols(), n);
        assert_eq!(rhs.len(), n);
        assert!(rhs.iter().all(|v| v.is_finite()));
        for row in 0..n {
            for (_, val) in matrix.row_entries(row) {
                assert!(val.is_finite());
            }
        }

        // Nonfinite source samples are rejected.
        assert!(level.assemble_poisson(|_| f64::NAN).is_err());
        assert!(level.assemble_poisson(|_| f64::INFINITY).is_err());
        assert!(level.assemble_poisson(|_| f64::NEG_INFINITY).is_err());

        // Re-validates mesh at entry: caller-mutated hanging list is rejected.
        let mut mutated = level.mesh().clone();
        mutated.hanging.clear();
        let bad = NonconformingHexRefinement {
            mesh: mutated,
            children: level.children.clone(),
        };
        assert!(bad.assemble_poisson(|_| 1.0).is_err());
    }

    #[test]
    fn one_builder_constrained_solve_reproduces_manufactured_and_keeps_centre_free() {
        // 3x3x3 warped mesh with the interior centre cell refined: all 12 edge
        // midpoints and 6 face centres are interior hanging slaves, the cell
        // centre is a free interior DoF, and no boundary vertex is a slave.
        let base = grid_mesh(3, 3, 3, true);
        let level = NonconformingHexRefinement::new(&base, &[CellId(13)]).unwrap();
        let mesh = level.mesh();
        assert_eq!(mesh.center_vertices().len(), 1);
        let centre = *mesh.center_vertices().iter().next().unwrap();

        let exact = |p: Point3| 1.25 + 2.0 * p.x - 1.5 * p.y + 0.75 * p.z;
        let (matrix, rhs) = level.assemble_poisson(|_| 0.0).unwrap();
        assert_eq!(matrix.rows(), mesh.vertices.len());
        assert_eq!(matrix.cols(), mesh.vertices.len());
        assert_eq!(rhs.len(), mesh.vertices.len());

        // One-builder ADR-0007 D3 order: hanging rules first, then Dirichlet on
        // boundary vertices, then close -> condense -> CG -> reconstruct.
        let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
        let mut builder = level.hanging_constraints().unwrap();
        for &vertex in &mesh.boundary_vertices {
            assert!(
                !slaves.contains(&vertex),
                "interior refinement must not make boundary vertex {:?} a slave",
                vertex
            );
            builder
                .add(vertex.0, exact(mesh.vertices[vertex.0]), &[])
                .unwrap();
        }
        let closed = builder.close().unwrap();
        assert!(
            closed.free_dofs().contains(&centre.0),
            "interior cell centre must remain a free DoF"
        );
        for &slave in &slaves {
            assert!(!closed.free_dofs().contains(&slave.0));
        }

        let (reduced_matrix, reduced_rhs) = closed.condense(&matrix, &rhs).unwrap();
        let options = CgOptions {
            relative_tolerance: 1e-12,
            absolute_tolerance: 1e-13,
            ..CgOptions::default()
        };
        let (reduced, _report) =
            conjugate_gradient(&reduced_matrix, &reduced_rhs, options).unwrap();
        let u = closed.reconstruct(&reduced).unwrap();

        check_hanging_rules(mesh, &u);
        for (i, &point) in mesh.vertices.iter().enumerate() {
            assert!(
                (u[i] - exact(point)).abs() < 1e-10,
                "vertex {} mismatch: {} vs {}",
                i,
                u[i],
                exact(point)
            );
        }
        assert!((u[centre.0] - exact(mesh.vertices[centre.0])).abs() < 1e-10);
    }

    #[test]
    fn assemble_poisson_rhs_preserves_partition_of_unity_and_nonzero_source_solve() {
        // On [0,3]^3 with the interior cell refined, sum_i rhs[i] = integral f dV
        // regardless of hanging nodes, and a nonzero-source solve satisfies
        // every two-master edge and four-master face rule.
        let base = grid_mesh(3, 3, 3, false);
        let level = NonconformingHexRefinement::new(&base, &[CellId(13)]).unwrap();
        let mesh = level.mesh();

        let source = |p: Point3| 1.0 + p.x + 2.0 * p.y + 3.0 * p.z;
        let (matrix, rhs) = level.assemble_poisson(source).unwrap();
        let total_load: f64 = rhs.iter().sum();
        // Domain [0,3]^3 has volume 27 and average (1 + 1.5 + 3 + 4.5) = 10.
        assert!((total_load - 270.0).abs() < 1e-10);

        let mut builder = level.hanging_constraints().unwrap();
        for &vertex in &mesh.boundary_vertices {
            let p = mesh.vertices[vertex.0];
            builder.add(vertex.0, p.x + p.y + p.z, &[]).unwrap();
        }
        let closed = builder.close().unwrap();
        let centre = *mesh.center_vertices().iter().next().unwrap();
        assert!(closed.free_dofs().contains(&centre.0));

        let (reduced_matrix, reduced_rhs) = closed.condense(&matrix, &rhs).unwrap();
        let (reduced, _report) =
            conjugate_gradient(&reduced_matrix, &reduced_rhs, CgOptions::default()).unwrap();
        let u = closed.reconstruct(&reduced).unwrap();
        check_hanging_rules(mesh, &u);
    }

    #[test]
    fn boundary_vertex_used_as_hanging_slave_errors_before_dirichlet_insertion() {
        // In a 2x1x1 hex mesh with cell 0 refined, edge midpoints on the shared
        // interface x=1 that lie on the outer surface are boundary vertices AND
        // hanging slaves. Attempting to add Dirichlet rules directly on all
        // boundary vertices must fail before adding a duplicate rule.
        let base = grid_mesh(2, 1, 1, false);
        let level = NonconformingHexRefinement::new(&base, &[CellId(0)]).unwrap();
        let mesh = level.mesh();
        let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
        let overlap: Vec<VertexId> = mesh
            .boundary_vertices
            .iter()
            .copied()
            .filter(|v| slaves.contains(v))
            .collect();
        assert!(!overlap.is_empty());

        let mut builder = level.hanging_constraints().unwrap();
        let mut check_before_dirichlet = || -> Result<()> {
            for &vertex in &mesh.boundary_vertices {
                if slaves.contains(&vertex) {
                    return Err(error("boundary vertex is a hanging slave"));
                }
            }
            for &vertex in &mesh.boundary_vertices {
                builder.add(vertex.0, 0.0, &[])?;
            }
            Ok(())
        };
        assert!(check_before_dirichlet().is_err());
        assert_eq!(
            builder.close().unwrap().free_dofs().len(),
            mesh.vertices.len() - slaves.len()
        );

        // Adding directly into the builder also fails with duplicate slave error.
        let mut raw_builder = level.hanging_constraints().unwrap();
        assert!(raw_builder.add(overlap[0].0, 0.0, &[]).is_err());
    }
}
