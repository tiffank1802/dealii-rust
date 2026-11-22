//! Q1 nonconforming topology seam (RFC-0003).
//!
//! This module holds the quad-specific mesh and hanging-node data model. It is
//! additive: the frozen P1 nonconforming types in
//! [`crate::nonconforming_refinement`] and all conforming Q1 paths stay
//! unchanged. Cells are four-vertex, active-only quadrilaterals; edge splits
//! use canonical keys and are shared across levels.
//!
//! The center vertex of a red-refined quad is an ordinary interior DoF. It is
//! recorded privately on the mesh and is never allowed to be a constraint
//! slave: imposing a four-master center average would lock the children back
//! to the parent bilinear polynomial while returning plausible numbers.

use crate::base::Point2;
use crate::constraints::AffineConstraints;
use crate::dofs::DofHandler;
use crate::elliptic_quad::diffusion_reaction_q1;
use crate::grid::{BoundaryEdgeId, CellId, VertexId};
use crate::integrators::DiffusionTensor;
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::{BilinearMap, QuadMesh};
use crate::{error, Error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Relative tolerance for the affine-midpoint check in
/// [`NonconformingQuadMesh::validate`].
///
/// The parameter error `|t - 0.5|` and the normalized perpendicular offset of
/// the slave from the master line must both be at most this value.
const MIDPOINT_TOLERANCE: f64 = 1e-12;

/// Return the canonical (sorted) key of an edge.
fn edge_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Check that `slave` is the affine midpoint of the segment `a`--`b`.
///
/// For a straight Q1 edge the trace is affine in arclength, so the only
/// admissible slave position is `t = 0.5`. Non-midpoint slaves are rejected
/// rather than silently receiving the exact-looking half-sum constraint.
/// Both the projected parameter and the perpendicular offset are checked, each
/// against [`MIDPOINT_TOLERANCE`]; all intermediate arithmetic is finite-checked.
fn is_affine_midpoint(slave: Point2, a: Point2, b: Point2) -> bool {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let wx = slave.x - a.x;
    let wy = slave.y - a.y;
    let length2 = dx * dx + dy * dy;
    if !dx.is_finite() || !dy.is_finite() || !wx.is_finite() || !wy.is_finite() {
        return false;
    }
    if !length2.is_finite() || length2 <= 0.0 {
        return false;
    }
    let dot = wx * dx + wy * dy;
    let cross = dx * wy - dy * wx;
    if !dot.is_finite() || !cross.is_finite() {
        return false;
    }
    let t = dot / length2;
    t.is_finite()
        && (t - 0.5).abs() <= MIDPOINT_TOLERANCE
        && (cross / length2).abs() <= MIDPOINT_TOLERANCE
}

/// Affine midpoint of a straight Q1 edge, with finite-checked arithmetic.
fn midpoint_of(a: Point2, b: Point2) -> Result<Point2> {
    let x = 0.5 * a.x + 0.5 * b.x;
    let y = 0.5 * a.y + 0.5 * b.y;
    if !x.is_finite() || !y.is_finite() {
        return Err(error("nonfinite edge midpoint"));
    }
    Point2::new(x, y)
}

/// Mean of four coordinates, each weighted by one quarter.
fn quarter_mean(values: [f64; 4]) -> Result<f64> {
    let mut sum = 0.0f64;
    for &value in values.iter() {
        sum += 0.25 * value;
    }
    if !sum.is_finite() {
        return Err(error("nonfinite refinement center"));
    }
    Ok(sum)
}

/// Reference-center point of a Q1 cell: `F(0.5, 0.5)`, equal to the mean of
/// the four corners because every Q1 shape value there is one quarter.
fn center_of(points: [Point2; 4]) -> Result<Point2> {
    Point2::new(
        quarter_mean([points[0].x, points[1].x, points[2].x, points[3].x])?,
        quarter_mean([points[0].y, points[1].y, points[2].y, points[3].y])?,
    )
}

/// Append a vertex and return its index, guarding index arithmetic.
fn push_vertex(vertices: &mut Vec<Point2>, point: Point2) -> Result<VertexId> {
    let index = vertices.len();
    let _ = index
        .checked_add(1)
        .ok_or_else(|| error("vertex index overflow"))?;
    vertices.push(point);
    Ok(VertexId(index))
}

/// Validate the local topology of an active four-vertex cell list.
///
/// [`QuadMesh::new`] would also infer boundary edges from singly incident
/// edges, which is wrong on a hanging interface: the coarse cell's full edge
/// has one incident cell even though it is interior. This check keeps the
/// geometry, vertex-use and shared-orientation guards without building or
/// exposing a `QuadMesh` view of a nonconforming cell list (RFC-0003 §6).
fn check_cell_topology(vertices: &[Point2], cells: &[[VertexId; 4]]) -> Result<()> {
    if vertices.is_empty() || cells.is_empty() {
        return Err(error("mesh must contain vertices and cells"));
    }
    if vertices
        .iter()
        .any(|p| !p.x.is_finite() || !p.y.is_finite())
    {
        return Err(error("mesh coordinates must be finite"));
    }
    let mut used = vec![false; vertices.len()];
    let mut unique = BTreeSet::new();
    let mut edges = BTreeMap::<(VertexId, VertexId), (usize, [VertexId; 2])>::new();
    for cell in cells {
        if cell.iter().any(|&v| v.0 >= vertices.len()) {
            return Err(error("cell vertex index out of bounds"));
        }
        let mut sorted = *cell;
        sorted.sort();
        if sorted.windows(2).any(|p| p[0] == p[1]) {
            return Err(error("repeated cell vertex"));
        }
        if !unique.insert(sorted) {
            return Err(error("duplicate cell"));
        }
        BilinearMap::new([
            vertices[cell[0].0],
            vertices[cell[1].0],
            vertices[cell[2].0],
            vertices[cell[3].0],
        ])?;
        for &v in cell.iter() {
            used[v.0] = true;
        }
        for i in 0..4 {
            let a = cell[i];
            let b = cell[(i + 1) % 4];
            let (count, first) = edges.entry(edge_key(a, b)).or_insert((0, [a, b]));
            *count += 1;
            if *count > 2 {
                return Err(error("non-manifold edge"));
            }
            if *count == 2 && *first == [a, b] {
                return Err(error("inconsistent orientation across shared edge"));
            }
        }
    }
    if used.iter().any(|flag| !flag) {
        return Err(error("mesh has unused vertices"));
    }
    Ok(())
}

/// Walk the split sub-edges of an interface edge iteratively (RFC-0001 §2).
///
/// One hanging node is emitted per split sub-edge key found in `edge_splits`,
/// so a level difference of `k` yields a chain of two-master rules. The visited
/// set prevents cycles in malformed split maps. A center is never emitted as a
/// slave: it is an interior DoF, not a hanging midpoint.
fn collect_subedges(
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    centers: &BTreeSet<VertexId>,
    hanging: &mut BTreeMap<VertexId, QuadHangingNode>,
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
            if centers.contains(&mid) {
                return Err(error("center vertex cannot be a hanging node slave"));
            }
            if mid == lo || mid == hi {
                continue;
            }
            let node = QuadHangingNode {
                vertex: mid,
                masters: [lo, hi],
            };
            if let Some(existing) = hanging.get(&mid) {
                if *existing != node {
                    return Err(error("inconsistent hanging node masters"));
                }
            } else {
                hanging.insert(mid, node);
            }
            pending.push((lo, mid));
            pending.push((mid, hi));
        }
    }
    Ok(())
}

/// Recompute hanging nodes from the active cells and the cumulative split map
/// (RFC-0003 §4). An active edge is a coarse/fine interface iff its canonical
/// key is split; no level is inferred from `parent_cells`. Splitting an edge on
/// both sides drops its rule, while a deeper split on one side adds chained
/// sub-edge rules.
fn discover_hanging(
    cells: &[[VertexId; 4]],
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    centers: &BTreeSet<VertexId>,
) -> Result<Vec<QuadHangingNode>> {
    let mut active_edges = BTreeSet::new();
    for cell in cells.iter() {
        for j in 0..4 {
            active_edges.insert(edge_key(cell[j], cell[(j + 1) % 4]));
        }
    }
    let mut hanging = BTreeMap::new();
    let roots: Vec<(VertexId, VertexId)> = active_edges
        .into_iter()
        .filter(|key| edge_splits.contains_key(key))
        .collect();
    for (a, b) in roots {
        collect_subedges(edge_splits, centers, &mut hanging, a, b)?;
    }
    Ok(hanging.into_values().collect())
}

/// A two-master edge-midpoint DoF constrained to the average of its masters.
///
/// There is deliberately no center variant and no four-master shape: a center
/// vertex is an ordinary interior DoF and must never be a constraint slave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuadHangingNode {
    /// The constrained (slave) vertex.
    pub vertex: VertexId,
    /// The two unconstrained (master) vertices, in no particular order.
    pub masters: [VertexId; 2],
}

/// Active-cell nonconforming quadrilateral mesh (RFC-0003 §4).
///
/// All typed IDs are index-based and valid only for this mesh instance; they
/// are invalidated by refinement, coarsening or renumbering. `cells` holds the
/// active leaves only, and `parent_cells` is parallel level-scoped provenance,
/// not a self-parent pointer. `edge_splits` is the single source of truth for
/// split edges and uses canonical sorted keys; `midpoint_parents` is its
/// inverse by master pair. `hanging` contains edge midpoints only.
///
/// The private `center_vertices` set records interior vertices introduced by
/// red refinement. It is exposed read-only through
/// [`center_vertices`](Self::center_vertices) so that
/// [`validate`](Self::validate) and, later, constraint construction can reject
/// any rule that tries to constrain a center.
#[derive(Debug, Clone)]
pub struct NonconformingQuadMesh {
    /// All vertices: original, edge midpoints and refinement centers.
    pub vertices: Vec<Point2>,
    /// Active (leaf) cells only, in counterclockwise vertex order.
    pub cells: Vec<[VertexId; 4]>,
    /// Per active cell, level-scoped provenance parallel to `cells`.
    pub parent_cells: Vec<CellId>,
    /// Canonical (sorted) split-edge key to its midpoint vertex.
    pub edge_splits: BTreeMap<(VertexId, VertexId), VertexId>,
    /// Per midpoint vertex, its two master vertices; inverse of `edge_splits`.
    pub midpoint_parents: BTreeMap<VertexId, (VertexId, VertexId)>,
    /// Edge-midpoint slaves only; center vertices are never listed here.
    pub hanging: Vec<QuadHangingNode>,
    /// Interior centers of red-refined quads, private for the validation guard.
    center_vertices: BTreeSet<VertexId>,
    /// Exterior edge vertex pairs in canonical order.
    pub boundary_edges: Vec<[VertexId; 2]>,
    /// Unique exterior vertices.
    pub boundary_vertices: Vec<VertexId>,
    /// Count of level-0 vertices.
    pub original_vertices: usize,
}

impl NonconformingQuadMesh {
    /// Read-only view of the interior center vertices.
    ///
    /// These are ordinary interior DoFs. A hanging rule whose slave appears in
    /// this set is rejected by [`validate`](Self::validate).
    pub fn center_vertices(&self) -> &BTreeSet<VertexId> {
        &self.center_vertices
    }

    /// Check the structural and geometric invariants of this mesh.
    ///
    /// Rejects an empty cell list, nonfinite coordinates, out-of-range or
    /// repeated IDs, nonparallel `parent_cells`, duplicate cells, noncanonical
    /// or degenerate split keys, split maps that disagree in either direction,
    /// a center used as a split midpoint, active cells that fail
    /// [`BilinearMap::new`], and hanging slaves that are not affine midpoints
    /// of their two masters and split midpoints of the mesh.
    ///
    /// The primary guard runs first for every hanging rule: any slave listed in
    /// the private `center_vertices` set is an error, including a second
    /// hand-injected rule targeting the same center. Global conformity and
    /// nonoverlap remain caller obligations, as for [`crate::grid::Mesh2`].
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
            .any(|p| !p.x.is_finite() || !p.y.is_finite())
        {
            return Err(error("nonfinite vertex coordinate"));
        }
        // Guard derived size arithmetic before walking the mesh. Keeping the
        // counts checked avoids overflow on adversarial caller-built input.
        let _cell_vertex_slots = self
            .cells
            .len()
            .checked_mul(4)
            .ok_or_else(|| error("cell vertex count overflow"))?;
        let _ = self
            .vertices
            .len()
            .checked_add(self.hanging.len())
            .ok_or_else(|| error("mesh id count overflow"))?;

        let in_range = |v: VertexId| v.0 < n;

        let mut unique_cells = BTreeSet::new();
        for cell in &self.cells {
            if cell.iter().any(|&v| !in_range(v)) {
                return Err(error("cell vertex id out of range"));
            }
            let mut sorted = *cell;
            sorted.sort();
            if sorted.windows(2).any(|p| p[0] == p[1]) {
                return Err(error("repeated cell vertex"));
            }
            if !unique_cells.insert(sorted) {
                return Err(error("duplicate cell"));
            }
            BilinearMap::new([
                self.vertices[cell[0].0],
                self.vertices[cell[1].0],
                self.vertices[cell[2].0],
                self.vertices[cell[3].0],
            ])?;
        }

        let mut split_midpoints = BTreeSet::new();
        for (&(a, b), &mid) in &self.edge_splits {
            if a == b || a > b || !in_range(a) || !in_range(b) || !in_range(mid) {
                return Err(error("invalid canonical edge split"));
            }
            if mid == a || mid == b {
                return Err(error("edge split midpoint equals an endpoint"));
            }
            if self.center_vertices.contains(&mid) {
                return Err(error("center vertex cannot be an edge split"));
            }
            if self.midpoint_parents.get(&mid) != Some(&(a, b)) {
                return Err(error("edge split midpoint has no matching parents"));
            }
            split_midpoints.insert(mid);
        }
        for (&mid, &(a, b)) in &self.midpoint_parents {
            if a == b || !in_range(mid) || !in_range(a) || !in_range(b) {
                return Err(error("invalid midpoint parent ids"));
            }
            if self.edge_splits.get(&edge_key(a, b)) != Some(&mid) {
                return Err(error("midpoint parents disagree with edge splits"));
            }
        }
        for &center in &self.center_vertices {
            if !in_range(center) {
                return Err(error("center vertex id out of range"));
            }
        }

        let mut slaves = BTreeSet::new();
        for h in &self.hanging {
            // Primary guard: a center is an interior DoF, never a slave. Check
            // before geometry or duplicate checks so any center rule is Err.
            if self.center_vertices.contains(&h.vertex) {
                return Err(error("center vertex cannot be a hanging node slave"));
            }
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

        for edge in &self.boundary_edges {
            if edge[0] == edge[1] || !in_range(edge[0]) || !in_range(edge[1]) {
                return Err(error("invalid boundary edge ids"));
            }
        }
        if self.boundary_vertices.iter().any(|&v| !in_range(v)) {
            return Err(error("boundary vertex id out of range"));
        }
        Ok(())
    }
}

/// One red-refinement transition from a conforming Q1 mesh (RFC-0003 §4, §6).
///
/// Marked active cells are replaced by exactly four children around their
/// reference center; unmarked cells are carried unchanged. Every split edge
/// uses a canonical key reused across levels, so an unbalanced neighbour chain
/// shares midpoint vertices recursively without any 2:1 balancing. The center
/// is an ordinary interior DoF and is recorded only as transition provenance
/// and in the mesh-level guard set; it is never added to `hanging`.
///
/// All typed IDs are index-based and level-scoped. They are invalidated by
/// [`refine`](Self::refine), [`coarsen`](Self::coarsen) and any other structural
/// change; use only the IDs exposed by the returned transition.
#[derive(Debug, Clone)]
pub struct NonconformingQuadRefinement {
    mesh: NonconformingQuadMesh,
    /// Sibling groups of this transition, keyed by the parent cell id in the
    /// previous level. Carried cells have no entry.
    children: BTreeMap<CellId, [CellId; 4]>,
    /// Interior centers introduced here, keyed by parent cell id. This is
    /// private provenance for restoring parents in a later transition.
    introduced_centers: BTreeMap<CellId, VertexId>,
    /// Edge midpoints newly introduced by each sibling group of this
    /// transition, keyed by parent cell id. A midpoint reused from a prior
    /// `edge_splits` key belongs to no group here and must survive the
    /// coarsening of any single neighbouring group.
    introduced_midpoints: BTreeMap<CellId, BTreeSet<VertexId>>,
    /// Oriented exterior edges of the previous level, carried so boundary
    /// splits inherit their orientation rather than being inferred from the
    /// nonconforming cell list.
    oriented_boundary_edges: Vec<[VertexId; 2]>,
    original_vertices: usize,
}

impl NonconformingQuadRefinement {
    /// Build the first transition from a conforming convex `QuadMesh`.
    ///
    /// Duplicate, out-of-range or empty markings are rejected. The parent must
    /// satisfy the `QuadMesh` preconditions (conforming, nonoverlapping, convex
    /// cells); geometry and split-map consistency of the result are checked
    /// before it is returned.
    pub fn new(parent: &QuadMesh, marked: &[CellId]) -> Result<Self> {
        let mut boundary = Vec::with_capacity(parent.boundary_edges().len());
        for i in 0..parent.boundary_edges().len() {
            boundary.push(parent.boundary_edge_geometry(BoundaryEdgeId(i))?.vertices);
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
    /// Each marked active cell becomes four children in reference order
    /// (bottom-left, bottom-right, top-right, top-left), mirroring
    /// [`crate::quad::QuadMesh`] uniform refinement locally. Edge midpoints are
    /// looked up in the cumulative split map first, so reused keys keep their
    /// indices. Hanging nodes are recomputed from the new active edges; an
    /// interface becomes conforming again once both sides are refined.
    pub fn refine(&self, marked: &[CellId]) -> Result<Self> {
        self.mesh.validate()?;
        if self
            .introduced_centers
            .values()
            .any(|center| !self.mesh.center_vertices.contains(center))
        {
            return Err(error("transition center missing from mesh guard set"));
        }
        if self
            .introduced_midpoints
            .values()
            .flatten()
            .any(|mid| !self.mesh.midpoint_parents.contains_key(mid))
        {
            return Err(error("transition midpoint missing from split provenance"));
        }
        Self::from_parts(
            &self.mesh.vertices,
            &self.mesh.cells,
            marked,
            &self.mesh.edge_splits,
            &self.mesh.midpoint_parents,
            &self.mesh.center_vertices,
            &self.oriented_boundary_edges,
            self.original_vertices,
        )
    }

    /// Restore the parents of fully marked sibling groups, one level per call.
    ///
    /// A parent is restored only when all four of its children from the last
    /// refinement are active and marked. Partial groups, carried cells, empty
    /// or duplicate markings and stale provenance are `Err`; a marked child
    /// with descendants is not active in this level and therefore cannot form
    /// a complete group. The input transition is left unchanged and a new one
    /// is returned, so callers can keep every previous level for history.
    ///
    /// The restored parent's interior center is removed from the guard set and
    /// from the private provenance maps. Its four edge midpoints are removed
    /// only when no surviving active cell uses them: a midpoint on a shared
    /// interface with a surviving fine neighbour is retained, its canonical
    /// split key survives, and the hanging rule is re-derived by the iterative
    /// interface walk. No 2:1 neighbour balancing is performed. A surviving
    /// cell or split-map entry that would reference a removed vertex is an
    /// `Err`; hanging rules are recomputed, so rules for removed midpoints
    /// disappear with them instead of dangling.
    ///
    /// # ID invalidation
    ///
    /// Vertices are compacted in their original order after removal, so
    /// **all** `VertexId`, `CellId`, `DofId` and `BoundaryEdgeId` values from
    /// the input are invalidated by this structural change (ADR-0003 §4).
    /// Surviving `edge_splits`, `midpoint_parents`, center sets and boundary
    /// data are renumbered with the same vertex map; there is no automatic
    /// remapping for caller-held IDs, and callers must re-solve on the new
    /// mesh instead of reusing a solution vector.
    pub fn coarsen(&self, marked: &[CellId]) -> Result<Self> {
        self.mesh.validate()?;
        if marked.is_empty() {
            return Err(error("empty coarsening marking"));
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

        // Active cells are grouped by the parent cell id recorded in the last
        // transition: one carried cell or the four children of a refined
        // group. This also verifies that no child with descendants is mistaken
        // for an active sibling.
        let mut group_of = Vec::with_capacity(self.mesh.cells.len());
        let mut groups: BTreeMap<CellId, Vec<CellId>> = BTreeMap::new();
        for (index, &parent) in self.mesh.parent_cells.iter().enumerate() {
            let kid = CellId(index);
            group_of.push(parent);
            groups.entry(parent).or_default().push(kid);
        }
        for (expected_parent, (parent, kids)) in groups.iter().enumerate() {
            if parent.0 != expected_parent {
                return Err(error("noncontiguous parent cell ids"));
            }
            match self.children.get(parent) {
                Some(children) => {
                    if kids.len() != 4 || kids.as_slice() != &children[..] {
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
        if self.children.keys().any(|p| !groups.contains_key(p)) {
            return Err(error("stale refinement provenance"));
        }

        let mut restore = BTreeSet::new();
        for &id in &marks {
            restore.insert(group_of[id.0]);
        }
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
        }

        // Rebuild each restored parent from the canonical child layout
        // [a, ab, center, da], [ab, b, bc, center], [center, bc, c, cd],
        // [da, center, cd, d], checking that the provenance still matches the
        // mesh before removing anything.
        let mut parents: BTreeMap<CellId, [VertexId; 4]> = BTreeMap::new();
        let mut removed = BTreeSet::new();
        for &parent in &restore {
            let kids = &self.children[&parent];
            let first = self.mesh.cells[kids[0].0];
            let second = self.mesh.cells[kids[1].0];
            let third = self.mesh.cells[kids[2].0];
            let fourth = self.mesh.cells[kids[3].0];
            let a = first[0];
            let b = second[1];
            let c = third[2];
            let d = fourth[3];
            let mut corners = BTreeSet::new();
            for &v in [a, b, c, d].iter() {
                if !corners.insert(v) {
                    return Err(error("inconsistent sibling corners"));
                }
            }
            let center = *self
                .introduced_centers
                .get(&parent)
                .ok_or_else(|| error("restored group has no center provenance"))?;
            if !self.mesh.center_vertices.contains(&center) {
                return Err(error("restored group center missing from mesh"));
            }
            let ab = *self
                .mesh
                .edge_splits
                .get(&edge_key(a, b))
                .ok_or_else(|| error("missing sibling edge split"))?;
            let bc = *self
                .mesh
                .edge_splits
                .get(&edge_key(b, c))
                .ok_or_else(|| error("missing sibling edge split"))?;
            let cd = *self
                .mesh
                .edge_splits
                .get(&edge_key(c, d))
                .ok_or_else(|| error("missing sibling edge split"))?;
            let da = *self
                .mesh
                .edge_splits
                .get(&edge_key(d, a))
                .ok_or_else(|| error("missing sibling edge split"))?;
            let expected = [
                [a, ab, center, da],
                [ab, b, bc, center],
                [center, bc, c, cd],
                [da, center, cd, d],
            ];
            if [first, second, third, fourth] != expected {
                return Err(error("inconsistent sibling group geometry"));
            }
            removed.insert(center);
            if let Some(mids) = self.introduced_midpoints.get(&parent) {
                removed.extend(mids.iter().copied());
            }
            parents.insert(parent, [a, b, c, d]);
        }

        // Cells and parent ids of the result, still in the old vertex space.
        let mut old_cells: Vec<[VertexId; 4]> = Vec::with_capacity(self.mesh.cells.len());
        let mut old_parents: Vec<CellId> = Vec::with_capacity(self.mesh.cells.len());
        let mut starts: BTreeMap<CellId, usize> = BTreeMap::new();
        for (&parent, kids) in &groups {
            let start = old_cells.len();
            let _ = start
                .checked_add(3)
                .ok_or_else(|| error("cell index overflow"))?;
            starts.insert(parent, start);
            if restore.contains(&parent) {
                old_cells.push(parents[&parent]);
                old_parents.push(parent);
            } else {
                for &kid in kids {
                    old_cells.push(self.mesh.cells[kid.0]);
                    old_parents.push(parent);
                }
            }
        }

        // A center disappears with its whole group. A candidate midpoint is
        // kept when a surviving cell still uses it, including chained
        // midpoints reached through a fine neighbour's interface walk.
        let mut used = BTreeSet::new();
        for cell in &old_cells {
            for &v in cell.iter() {
                used.insert(v);
            }
        }
        for &parent in &restore {
            let center = *self
                .introduced_centers
                .get(&parent)
                .ok_or_else(|| error("restored group has no center provenance"))?;
            if used.contains(&center) {
                return Err(error("surviving cell references a removed center"));
            }
        }
        let mut candidates = BTreeSet::new();
        for &parent in &restore {
            if let Some(mids) = self.introduced_midpoints.get(&parent) {
                candidates.extend(mids.iter().copied());
            }
        }
        for mid in candidates {
            if used.contains(&mid) {
                removed.remove(&mid);
            } else {
                removed.insert(mid);
            }
        }
        // `QuadMesh::new` rejects unused vertices: cascade to every other
        // orphaned midpoint, and reject orphans that are original vertices or
        // centers of groups that were not restored.
        for i in 0..self.mesh.vertices.len() {
            let v = VertexId(i);
            if used.contains(&v) {
                continue;
            }
            if i < self.mesh.original_vertices {
                return Err(error("unused original vertex after coarsening"));
            }
            if self.mesh.midpoint_parents.contains_key(&v) {
                removed.insert(v);
            } else if !self.mesh.center_vertices.contains(&v) || !removed.contains(&v) {
                return Err(error("unusable vertex after coarsening"));
            }
        }

        for (index, cell) in self.mesh.cells.iter().enumerate() {
            if marks.contains(&CellId(index)) {
                continue;
            }
            for &v in cell.iter() {
                if removed.contains(&v) {
                    return Err(error("surviving cell references a removed midpoint"));
                }
            }
        }
        // Input hanging rules for a removed midpoint are obsolete: the coarse
        // cell that owned the interface has just been restored. They are not
        // carried over; the rules are re-derived below from surviving splits.

        // Compact the survivors, preserving their original order so original
        // vertex ids keep their indices (ADR-0003 §4).
        let n_vertices = self
            .mesh
            .vertices
            .len()
            .checked_sub(removed.len())
            .ok_or_else(|| error("coarsening size underflow"))?;
        let mut remap = vec![None; self.mesh.vertices.len()];
        let mut vertices = Vec::with_capacity(n_vertices);
        for (i, &point) in self.mesh.vertices.iter().enumerate() {
            if !removed.contains(&VertexId(i)) {
                remap[i] = Some(VertexId(vertices.len()));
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
        let mut children = BTreeMap::new();
        for (&parent, kids) in &groups {
            if restore.contains(&parent) || kids.len() != 4 {
                continue;
            }
            let start = starts[&parent];
            let _ = start
                .checked_add(3)
                .ok_or_else(|| error("cell index overflow"))?;
            children.insert(
                parent,
                [
                    CellId(start),
                    CellId(start + 1),
                    CellId(start + 2),
                    CellId(start + 3),
                ],
            );
        }

        // Drop split keys whose midpoint or endpoints were removed; rederive
        // hanging nodes afterwards so retained cascade keys become rules again.
        let mut edge_splits = BTreeMap::new();
        for (&(a, b), &mid) in &self.mesh.edge_splits {
            if removed.contains(&a) || removed.contains(&b) || removed.contains(&mid) {
                continue;
            }
            edge_splits.insert(edge_key(renumber(a)?, renumber(b)?), renumber(mid)?);
        }
        let mut midpoint_parents = BTreeMap::new();
        for (&mid, &(a, b)) in &self.mesh.midpoint_parents {
            if removed.contains(&mid) || removed.contains(&a) || removed.contains(&b) {
                continue;
            }
            midpoint_parents.insert(renumber(mid)?, (renumber(a)?, renumber(b)?));
        }
        for (&key, &mid) in &edge_splits {
            if midpoint_parents.get(&mid) != Some(&key) {
                return Err(error("split midpoint lost its parent edge"));
            }
        }

        let mut introduced_centers = BTreeMap::new();
        for (&parent, &center) in &self.introduced_centers {
            if restore.contains(&parent) {
                continue;
            }
            if !children.contains_key(&parent) {
                return Err(error("stale center provenance"));
            }
            if removed.contains(&center) {
                return Err(error("surviving center removed by coarsening"));
            }
            introduced_centers.insert(parent, renumber(center)?);
        }
        let mut introduced_midpoints: BTreeMap<CellId, BTreeSet<VertexId>> = BTreeMap::new();
        for (&parent, mids) in &self.introduced_midpoints {
            if restore.contains(&parent) {
                continue;
            }
            if !children.contains_key(&parent) {
                return Err(error("stale midpoint provenance"));
            }
            let kept = mids
                .iter()
                .filter(|mid| !removed.contains(mid))
                .map(|&mid| renumber(mid))
                .collect::<Result<BTreeSet<_>>>()?;
            if !kept.is_empty() {
                introduced_midpoints.insert(parent, kept);
            }
        }
        let mut center_vertices = BTreeSet::new();
        for &center in &self.mesh.center_vertices {
            if !removed.contains(&center) {
                center_vertices.insert(renumber(center)?);
            }
        }
        if introduced_centers
            .values()
            .any(|center| !center_vertices.contains(center))
        {
            return Err(error("center provenance missing from mesh"));
        }
        let hanging = discover_hanging(&cells, &edge_splits, &center_vertices)?;

        // Collapse boundary half-edges whose shared midpoint was excised,
        // keeping the inherited orientation of the surviving parent edge.
        let mut boundary = BTreeMap::<(VertexId, VertexId), [VertexId; 2]>::new();
        for &[x, y] in self.oriented_boundary_edges.iter() {
            let (ox, oy) = if removed.contains(&x) && removed.contains(&y) {
                continue;
            } else if removed.contains(&x) {
                let (a, b) = *self
                    .mesh
                    .midpoint_parents
                    .get(&x)
                    .ok_or_else(|| error("removed boundary vertex is not a midpoint"))?;
                let other = if a == y {
                    b
                } else if b == y {
                    a
                } else {
                    return Err(error("inconsistent boundary midpoint"));
                };
                (other, y)
            } else if removed.contains(&y) {
                let (a, b) = *self
                    .mesh
                    .midpoint_parents
                    .get(&y)
                    .ok_or_else(|| error("removed boundary vertex is not a midpoint"))?;
                let other = if a == x {
                    b
                } else if b == x {
                    a
                } else {
                    return Err(error("inconsistent boundary midpoint"));
                };
                (x, other)
            } else {
                (x, y)
            };
            if removed.contains(&ox) || removed.contains(&oy) {
                return Err(error("nested removed boundary midpoint"));
            }
            let nx = renumber(ox)?;
            let ny = renumber(oy)?;
            boundary.entry(edge_key(nx, ny)).or_insert([nx, ny]);
        }
        let mut boundary_edges = Vec::new();
        let mut oriented_boundary_edges = Vec::new();
        let mut boundary_vertices = BTreeSet::new();
        for ((a, b), oriented) in boundary {
            boundary_edges.push([a, b]);
            oriented_boundary_edges.push(oriented);
            boundary_vertices.insert(oriented[0]);
            boundary_vertices.insert(oriented[1]);
        }
        let boundary_vertices: Vec<VertexId> = boundary_vertices.into_iter().collect();

        check_cell_topology(&vertices, &cells)?;
        let mesh = NonconformingQuadMesh {
            vertices,
            cells,
            parent_cells: old_parents,
            edge_splits,
            midpoint_parents,
            hanging,
            center_vertices,
            boundary_edges,
            boundary_vertices,
            original_vertices: self.mesh.original_vertices,
        };
        mesh.validate()?;
        Ok(Self {
            mesh,
            children,
            introduced_centers,
            introduced_midpoints,
            oriented_boundary_edges,
            original_vertices: self.mesh.original_vertices,
        })
    }

    /// The refined-level mesh: active cells and cross-level split provenance.
    pub fn mesh(&self) -> &NonconformingQuadMesh {
        &self.mesh
    }

    /// The four children of a refined parent, in reference order.
    ///
    /// Returns `Err` for a carried (unrefined) cell or an out-of-range id.
    pub fn children(&self, parent: CellId) -> Result<[CellId; 4]> {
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

    /// Build the edge-midpoint hanging rules `u_m = 0.5 u_a + 0.5 u_b`.
    ///
    /// The returned builder can be extended with Dirichlet or other compatible
    /// rules and then closed with [`AffineConstraints::close`]. Chained
    /// midpoint rules on unbalanced interfaces are expanded iteratively there:
    /// a quarter-point slave reduces to `0.75 u_a + 0.25 u_b` without any new
    /// weighted constraint type. On branching chains `close` can widen a row
    /// beyond two terms; that expansion is frozen algebra (RFC-0003 §8 /
    /// ADR-0006). Interior centers get no rule at all, so they
    /// remain in [`free_dofs`](crate::constraints::ClosedConstraints::free_dofs)
    /// after closing: they are the DoFs that genuinely enrich the refined
    /// space.
    ///
    /// The full mesh guard is re-run here because the mesh fields are public
    /// and may have been mutated since construction. A center as slave is
    /// rejected even for a hand-injected rule, as is non-midpoint hanging
    /// geometry. Only the two-master shape exists; a center cannot be routed
    /// through a four-master rule because there is no such variant.
    ///
    /// [`AffineConstraints::add`] rejects duplicate slaves, out-of-range ids
    /// and non-finite coefficients, so malformed rules fail here rather than
    /// during closing.
    pub fn hanging_constraints(&self) -> Result<AffineConstraints> {
        // Guard first: a previously validated mesh can have been mutated.
        self.mesh.validate()?;

        // Repeat the primary guard locally so constraint construction is safe
        // even if the mesh-level guard is later refactored. Centers are free
        // interior DoFs, never slaves, and must not leak through split keys.
        if self
            .mesh
            .hanging
            .iter()
            .any(|h| self.mesh.center_vertices.contains(&h.vertex))
        {
            return Err(error("center vertex cannot be a hanging node slave"));
        }
        if self
            .mesh
            .edge_splits
            .values()
            .any(|mid| self.mesh.center_vertices.contains(mid))
        {
            return Err(error("center vertex cannot be an edge split"));
        }

        let mut builder = AffineConstraints::new(self.mesh.vertices.len());
        for h in self.mesh.hanging.iter() {
            builder.add(
                h.vertex.0,
                0.0,
                &[(h.masters[0].0, 0.5), (h.masters[1].0, 0.5)],
            )?;
        }
        Ok(builder)
    }

    /// Prolong a scalar Q1 nodal field from this transition's parent to its
    /// refined mesh (RFC-0003 §6).
    ///
    /// The input is indexed by the parent vertices: the vertices of this mesh
    /// that were not introduced by this transition, in ascending vertex order.
    /// A newly split edge takes the affine average of its two masters and each
    /// newly introduced interior center takes the bilinear interpolation
    /// `0.25 * sum of four corners`. Midpoints shared by two sibling groups are
    /// deduplicated.
    ///
    /// A center value is an interpolation here only. After a solve the center
    /// is a free interior DoF and may differ from that mean;
    /// [`hanging_constraints`](Self::hanging_constraints) never constrains it.
    pub fn prolongate_q1(&self, values: &[f64]) -> Result<Vec<f64>> {
        self.mesh.validate()?;

        // Only vertices introduced by this transition need interpolation. A
        // midpoint shared by two marked parents is recorded in both groups but
        // exists once in the vertex list, hence the set union.
        let n = self.mesh.vertices.len();
        let mut introduced = BTreeSet::new();
        for mids in self.introduced_midpoints.values() {
            for &mid in mids.iter() {
                if mid.0 >= n {
                    return Err(error("introduced midpoint id out of range"));
                }
                introduced.insert(mid);
            }
        }
        for &center in self.introduced_centers.values() {
            if center.0 >= n {
                return Err(error("introduced center id out of range"));
            }
            if !introduced.insert(center) {
                return Err(error("introduced center shares a vertex id"));
            }
        }
        let parent_count = n
            .checked_sub(introduced.len())
            .ok_or_else(|| error("invalid introduced vertex count"))?;
        if values.len() != parent_count || values.iter().any(|v| !v.is_finite()) {
            return Err(error("invalid parent Q1 field"));
        }

        // Parent vertices keep their relative order under coarsening compaction,
        // so the i-th vertex not introduced here corresponds to `values[i]`.
        let mut result = vec![0.0; n];
        let mut filled = vec![false; n];
        for (slot, id) in (0..n)
            .filter(|i| !introduced.contains(&VertexId(*i)))
            .enumerate()
        {
            result[id] = values[slot];
            filled[id] = true;
        }

        // Masters are numbered before the midpoints they introduce, so an
        // ascending pass resolves both single splits and unbalanced chains.
        let mut mids: Vec<VertexId> = introduced
            .iter()
            .copied()
            .filter(|v| self.mesh.midpoint_parents.contains_key(v))
            .collect();
        mids.sort_unstable();
        for mid in mids {
            let (a, b) = self.mesh.midpoint_parents[&mid];
            if !filled[a.0] || !filled[b.0] {
                return Err(error("unresolved midpoint master in prolongation"));
            }
            let value = 0.5 * result[a.0] + 0.5 * result[b.0];
            if !value.is_finite() {
                return Err(error("nonfinite interpolated Q1 value"));
            }
            result[mid.0] = value;
            filled[mid.0] = true;
        }

        // The four parent corners are recovered from the child layout
        // [a, ab, center, da], [ab, b, bc, center], [center, bc, c, cd],
        // [da, center, cd, d], which survives coarsening with the provenance.
        let cell = |id: CellId| -> Result<[VertexId; 4]> {
            self.mesh
                .cells
                .get(id.0)
                .copied()
                .ok_or_else(|| error("child cell index out of bounds"))
        };
        for (&parent, &center) in self.introduced_centers.iter() {
            let kids = self
                .children
                .get(&parent)
                .ok_or_else(|| error("refined cell has no children"))?;
            let corners = [
                cell(kids[0])?[0],
                cell(kids[1])?[1],
                cell(kids[2])?[2],
                cell(kids[3])?[3],
            ];
            let mut corner_values = [0.0; 4];
            for (slot, &v) in corners.iter().enumerate() {
                if !filled[v.0] {
                    return Err(error("unresolved center corner in prolongation"));
                }
                corner_values[slot] = result[v.0];
            }
            let value = quarter_mean(corner_values)?;
            result[center.0] = value;
            filled[center.0] = true;
        }
        if filled.iter().any(|ok| !ok) || result.iter().any(|v| !v.is_finite()) {
            return Err(error("incomplete or nonfinite prolonged Q1 field"));
        }
        Ok(result)
    }

    /// Assemble the unconstrained Q1 Poisson volume system `-Δu = f` on the
    /// active four-vertex cells (RFC-0003 §6).
    ///
    /// One DoF per vertex — including hanging midpoints and refinement centers
    /// — is numbered through [`DofHandler::from_vertex_count`]. Cell entries
    /// use the mesh's `VertexId`s directly, so no connectivity accessor or
    /// `QuadMesh` view is required. Diffusion is the identity tensor, reaction
    /// is zero, and `source` is sampled by the frozen degree-five Q1 integrator.
    ///
    /// No Neumann or Dirichlet terms are assembled: apply hanging rules from
    /// [`hanging_constraints`](Self::hanging_constraints) and boundary values
    /// through [`CsrMatrix::with_dirichlet`] before solving. Coercivity and SPD
    /// are not verified here.
    pub fn assemble_poisson<F: Fn(Point2) -> f64>(
        &self,
        source: F,
    ) -> Result<(CsrMatrix, Vec<f64>)> {
        self.mesh.validate()?;
        let dofs = DofHandler::from_vertex_count(self.mesh.vertices.len());
        let n = dofs.count();
        let mut matrix = CooBuilder::new(n, n);
        let mut rhs = vec![0.0; n];
        for (i, cell) in self.mesh.cells.iter().enumerate() {
            let points = [
                self.mesh.vertices[cell[0].0],
                self.mesh.vertices[cell[1].0],
                self.mesh.vertices[cell[2].0],
                self.mesh.vertices[cell[3].0],
            ];
            let local = diffusion_reaction_q1(
                points,
                |_| DiffusionTensor::identity(),
                |_| 0.0,
                |p| source(p),
            )
            .map_err(|e| Error(format!("cell {}: {}", i, e)))?;
            for r in 0..4 {
                rhs[cell[r].0] += local.rhs[r];
                if !rhs[cell[r].0].is_finite() {
                    return Err(error("nonfinite assembled right hand side"));
                }
                for c in 0..4 {
                    matrix.add(cell[r].0, cell[c].0, local.matrix[r][c])?;
                }
            }
        }
        Ok((matrix.into_csr()?, rhs))
    }

    /// Shared construction for the first and all later transitions.
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        parent_vertices: &[Point2],
        parent_cells: &[[VertexId; 4]],
        marked: &[CellId],
        parent_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
        parent_midpoint_parents: &BTreeMap<VertexId, (VertexId, VertexId)>,
        parent_centers: &BTreeSet<VertexId>,
        parent_boundary: &[[VertexId; 2]],
        original_vertices: usize,
    ) -> Result<Self> {
        if marked.is_empty() {
            return Err(error("empty refinement marking"));
        }
        if original_vertices > parent_vertices.len() {
            return Err(error("original vertex count exceeds vertex list"));
        }
        let mut marks = BTreeSet::new();
        let mut split = BTreeSet::new();
        for &id in marked {
            if !marks.insert(id) {
                return Err(error("duplicate marked cell"));
            }
            let cell = parent_cells
                .get(id.0)
                .ok_or_else(|| error("marked cell index out of bounds"))?;
            if cell.iter().any(|&v| v.0 >= parent_vertices.len()) {
                return Err(error("cell vertex id out of bounds"));
            }
            for j in 0..4 {
                split.insert(edge_key(cell[j], cell[(j + 1) % 4]));
            }
        }
        let cell_capacity = parent_cells
            .len()
            .checked_mul(4)
            .ok_or_else(|| error("refinement size overflow"))?;

        let mut vertices = parent_vertices.to_vec();
        let mut edge_splits = parent_splits.clone();
        let mut midpoint_parents = parent_midpoint_parents.clone();
        let mut center_vertices = parent_centers.clone();
        // Split maps are public and caller-mutable: never let a center leak
        // into them, as it would silently become a slave on an interface.
        if edge_splits.values().any(|v| center_vertices.contains(v)) {
            return Err(error("center vertex cannot be an edge split"));
        }

        for (a, b) in split {
            if edge_splits.contains_key(&(a, b)) {
                continue;
            }
            let point = midpoint_of(vertices[a.0], vertices[b.0])?;
            let id = push_vertex(&mut vertices, point)?;
            midpoint_parents.insert(id, (a, b));
            edge_splits.insert((a, b), id);
        }

        let mut cells = Vec::with_capacity(cell_capacity);
        let mut cell_parents = Vec::with_capacity(cell_capacity);
        let mut children = BTreeMap::new();
        let mut introduced_centers = BTreeMap::new();
        let mut introduced_midpoints: BTreeMap<CellId, BTreeSet<VertexId>> = BTreeMap::new();
        for (i, &cell) in parent_cells.iter().enumerate() {
            if !marks.contains(&CellId(i)) {
                cells.push(cell);
                cell_parents.push(CellId(i));
                continue;
            }
            let [a, b, c, d] = cell;
            let ab = *edge_splits
                .get(&edge_key(a, b))
                .ok_or_else(|| error("missing edge split"))?;
            let bc = *edge_splits
                .get(&edge_key(b, c))
                .ok_or_else(|| error("missing edge split"))?;
            let cd = *edge_splits
                .get(&edge_key(c, d))
                .ok_or_else(|| error("missing edge split"))?;
            let da = *edge_splits
                .get(&edge_key(d, a))
                .ok_or_else(|| error("missing edge split"))?;

            // Only keys absent from the previous split map are newly owned by
            // this group. A midpoint shared with a neighbour refined at an
            // earlier level is reused and belongs to no group here.
            let entry = introduced_midpoints.entry(CellId(i)).or_default();
            for (x, y, mid) in [(a, b, ab), (b, c, bc), (c, d, cd), (d, a, da)] {
                if !parent_splits.contains_key(&edge_key(x, y)) {
                    entry.insert(mid);
                }
            }

            let corners = [vertices[a.0], vertices[b.0], vertices[c.0], vertices[d.0]];
            let center = push_vertex(&mut vertices, center_of(corners)?)?;
            center_vertices.insert(center);
            introduced_centers.insert(CellId(i), center);

            let start = cells.len();
            let _ = start
                .checked_add(3)
                .ok_or_else(|| error("cell index overflow"))?;
            cells.extend_from_slice(&[
                [a, ab, center, da],
                [ab, b, bc, center],
                [center, bc, c, cd],
                [da, center, cd, d],
            ]);
            for _ in 0..4 {
                cell_parents.push(CellId(i));
            }
            children.insert(
                CellId(i),
                [
                    CellId(start),
                    CellId(start + 1),
                    CellId(start + 2),
                    CellId(start + 3),
                ],
            );
        }

        // Exterior edges inherit their parent orientation. A split boundary
        // edge contributes both oriented half-edges, including nested splits
        // introduced at later levels.
        let mut oriented_boundary_edges = Vec::new();
        let mut boundary_edges = Vec::new();
        let mut boundary_set = BTreeSet::new();
        for &[x, y] in parent_boundary.iter() {
            let halves: Vec<[VertexId; 2]> = match edge_splits.get(&edge_key(x, y)) {
                Some(&mid) => vec![[x, mid], [mid, y]],
                None => vec![[x, y]],
            };
            for oriented in halves {
                let (lo, hi) = edge_key(oriented[0], oriented[1]);
                oriented_boundary_edges.push(oriented);
                boundary_edges.push([lo, hi]);
                boundary_set.insert(lo);
                boundary_set.insert(hi);
            }
        }
        let boundary_vertices = boundary_set.into_iter().collect();

        let hanging = discover_hanging(&cells, &edge_splits, &center_vertices)?;

        // Check local cell geometry, vertex use and shared-edge orientation
        // without deriving boundary edges from hanging interfaces.
        check_cell_topology(&vertices, &cells)?;
        let mesh = NonconformingQuadMesh {
            vertices,
            cells,
            parent_cells: cell_parents,
            edge_splits,
            midpoint_parents,
            hanging,
            center_vertices,
            boundary_edges,
            boundary_vertices,
            original_vertices,
        };
        mesh.validate()?;
        Ok(Self {
            mesh,
            children,
            introduced_centers,
            introduced_midpoints,
            oriented_boundary_edges,
            original_vertices,
        })
    }
}

/// Root-level transition view used by [`NonconformingQuadRefinementHistory::refine`].
///
/// A bare [`NonconformingQuadMesh`] carries the mesh-level fields but not the
/// level-scoped transition provenance that [`NonconformingQuadRefinement::refine`]
/// reads: oriented exterior edges and sibling groups. At a history root the
/// exterior orientation is recovered from the incident active cell. There are
/// no sibling groups and no centers or midpoints introduced by this view: the
/// base mesh guard set and split maps are carried as they are. The history
/// removes levels by popping, never by coarsening this view.
fn root_transition(mesh: &NonconformingQuadMesh) -> Result<NonconformingQuadRefinement> {
    let mut oriented_boundary_edges = Vec::with_capacity(mesh.boundary_edges.len());
    for &[a, b] in &mesh.boundary_edges {
        let oriented = mesh
            .cells
            .iter()
            .find_map(|cell| {
                [
                    (cell[0], cell[1]),
                    (cell[1], cell[2]),
                    (cell[2], cell[3]),
                    (cell[3], cell[0]),
                ]
                .iter()
                .copied()
                .find(|&(x, y)| edge_key(x, y) == edge_key(a, b))
            })
            .ok_or_else(|| error("boundary edge has no incident active cell"))?;
        oriented_boundary_edges.push([oriented.0, oriented.1]);
    }
    Ok(NonconformingQuadRefinement {
        mesh: mesh.clone(),
        children: BTreeMap::new(),
        introduced_centers: BTreeMap::new(),
        introduced_midpoints: BTreeMap::new(),
        oriented_boundary_edges,
        original_vertices: mesh.original_vertices,
    })
}

/// A stack of Q1 nonconforming transitions retaining every mesh level
/// (RFC-0003 §6).
///
/// Mirrors the frozen P1 history
/// ([`crate::nonconforming_refinement::NonconformingRefinementHistory`]): the
/// base mesh is level zero and each refinement appends one
/// [`NonconformingQuadRefinement`]. Every level owns its mesh, center guard
/// set, hanging rules and split provenance, so older levels stay independently
/// valid and no mutable state is shared between levels.
///
/// [`mesh`](Self::mesh) and [`mesh_at`](Self::mesh_at) expose only the
/// [`NonconformingQuadMesh`] view; no mutable mesh or transition leaks out.
/// There is deliberately no `QuadMesh` view of a nonconforming cell list:
/// `QuadMesh::new` would infer false boundary edges from hanging interfaces.
///
/// [`refine`](Self::refine) validates the candidate transition before pushing
/// it, so a failure leaves the history unchanged.
/// [`coarsen_last`](Self::coarsen_last) removes the entire latest level — it is
/// not selective cell coarsening and cannot remove the base level. IDs, vertex
/// fields and constraints belong to their own level and must not be reused at
/// another level, even for carried cells.
#[derive(Debug, Clone)]
pub struct NonconformingQuadRefinementHistory {
    base: NonconformingQuadMesh,
    transitions: Vec<NonconformingQuadRefinement>,
}

impl NonconformingQuadRefinementHistory {
    /// Start with a root-level (level zero) mesh. Geometric conformity and
    /// nonoverlap remain caller obligations, as for [`QuadMesh`]. Structural
    /// invariants are checked in debug builds; use [`try_new`](Self::try_new)
    /// for untrusted input.
    pub fn new(mesh: NonconformingQuadMesh) -> Self {
        debug_assert!(mesh.validate().is_ok(), "invalid NonconformingQuadMesh");
        Self {
            base: mesh,
            transitions: Vec::new(),
        }
    }

    /// Fallible constructor for a root-level (level zero) mesh: checks the
    /// structural invariants documented on [`NonconformingQuadMesh`] before
    /// storing it. Geometric conformity is still a caller obligation.
    pub fn try_new(mesh: NonconformingQuadMesh) -> Result<Self> {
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
    pub fn mesh(&self) -> &NonconformingQuadMesh {
        self.transitions
            .last()
            .map_or(&self.base, NonconformingQuadRefinement::mesh)
    }

    /// Mesh at a retained level, from zero through [`level`](Self::level).
    /// Out-of-range levels return an error rather than panicking.
    pub fn mesh_at(&self, level: usize) -> Result<&NonconformingQuadMesh> {
        if level == 0 {
            return Ok(&self.base);
        }
        self.transitions
            .get(level - 1)
            .map(NonconformingQuadRefinement::mesh)
            .ok_or_else(|| error("refinement level out of bounds"))
    }

    /// Refine the current level, appending one transition on success. Errors —
    /// including an empty selection or invalid candidate provenance — leave
    /// the history unchanged.
    pub fn refine(&mut self, marked: &[CellId]) -> Result<()> {
        self.mesh().validate()?;
        if marked.is_empty() {
            return Err(error("cannot append an empty refinement"));
        }
        // The candidate is built from shared references before any mutation:
        // a failed refinement cannot leave a partially stored level behind.
        let next = match self.transitions.last() {
            Some(current) => current.refine(marked)?,
            None => root_transition(&self.base)?.refine(marked)?,
        };
        self.transitions.push(next);
        Ok(())
    }

    /// Remove the entire latest refinement level. Errors at level zero leave
    /// the history unchanged. Retained old fields are caller-managed.
    pub fn coarsen_last(&mut self) -> Result<()> {
        if self.transitions.is_empty() {
            return Err(error("cannot coarsen the base level"));
        }
        // Validate the candidate first so a failure cannot pop a level.
        let candidate = self.level() - 1;
        self.mesh_at(candidate)?.validate()?;
        self.transitions.pop();
        Ok(())
    }
}
