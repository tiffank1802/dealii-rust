//! Estimator-driven tetrahedral P1 adaptive loop (RFC-0006 / ADR-0009).
//!
//! This additive example demonstrates solve -> estimate -> `mark_bulk` ->
//! `edge_closed_marks` -> refine with ONE `AffineConstraints` builder. The
//! builder receives hanging rules first, Dirichlet values on boundary vertices
//! that are not slaves second, and is closed once before condensation, CG and
//! reconstruction (ADR-0007 D3). A 3D boundary midpoint can be both a hanging
//! slave and a boundary vertex, so marks are edge-closed instead of relaxing
//! the Dirichlet guard: every active cell sharing an edge with the exterior
//! boundary or a boundary-rooted split chain is refined too, leaving no
//! boundary vertex as a slave.
//!
//! The manufactured solution is `u = x² + 2y² + 3z²` with `f = -12`; its
//! Dirichlet trace is sampled pointwise at every boundary vertex. Each cycle
//! solves, estimates, marks with the frozen `mark_bulk`, edge-closes the marks
//! and refines them; `CellId`s are level-scoped and are discarded after every
//! structural change (ADR-0003 §4). `filter_interior` remains available for the
//! boundary-slave decision test; it is not the convergence-loop policy.
//!
//! Usage: `cargo run --offline --example poisson_tetra_nonconforming_adaptive_estimator [n]`
//! where `n` is the number of parent subdivisions per side (default 4).
use dealii_rust::Error;
use dealii_rust::{
    base::Point3,
    estimator::{mark_bulk, poisson_dirichlet_nonconforming_tetra},
    grid::{
        CellId, NonconformingTetraMesh, NonconformingTetraRefinement, TetraHangingNode, VertexId,
    },
    lac::{conjugate_gradient, CgOptions},
    quadrature::tetra_degree_5,
    tetra::{self, AffineTet, TetMesh},
};
use std::collections::BTreeSet;

const THETA: f64 = 1.0;
const MAX_ESTIMATOR_CYCLES: usize = 3;

/// Manufactured solution with a quadratic, non-homogeneous Dirichlet trace.
pub fn exact(p: Point3) -> f64 {
    p.x * p.x + 2.0 * p.y * p.y + 3.0 * p.z * p.z
}

/// Constant source `-Δu` for `u = x² + 2y² + 3z²`.
pub fn source(_p: Point3) -> f64 {
    -12.0
}

/// Strictly interior active cells, from which refinement marks are drawn.
pub fn interior_cells(vertices: &[Point3], cells: &[[VertexId; 4]]) -> Vec<CellId> {
    cells
        .iter()
        .enumerate()
        .filter(|(_, cell)| {
            cell.iter().all(|&vertex| {
                let p = vertices[vertex.0];
                p.x > 0.0 && p.x < 1.0 && p.y > 0.0 && p.y < 1.0 && p.z > 0.0 && p.z < 1.0
            })
        })
        .map(|(index, _)| CellId(index))
        .collect()
}

/// Keep only marked cells whose four vertices are strictly interior.
///
/// This is the boundary-slave decision (RFC-0006 §5(a)): a boundary-adjacent
/// candidate is dropped rather than relaxing Dirichlet on a boundary slave.
/// `limit` caps the retained marks so a cycle can be kept small.
pub fn filter_interior(
    mesh: &NonconformingTetraMesh,
    marked: Vec<CellId>,
    limit: usize,
) -> Vec<CellId> {
    let allowed: std::collections::BTreeSet<CellId> = interior_cells(&mesh.vertices, &mesh.cells)
        .into_iter()
        .collect();
    marked
        .into_iter()
        .filter(|id| allowed.contains(id))
        .take(limit)
        .collect()
}

fn canonical_edge(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn face_edges(face: [VertexId; 3]) -> [(VertexId, VertexId); 3] {
    [
        canonical_edge(face[0], face[1]),
        canonical_edge(face[1], face[2]),
        canonical_edge(face[0], face[2]),
    ]
}

fn cell_edges(cell: [VertexId; 4]) -> [(VertexId, VertexId); 6] {
    let [a, b, c, d] = cell;
    [
        canonical_edge(a, b),
        canonical_edge(a, c),
        canonical_edge(a, d),
        canonical_edge(b, c),
        canonical_edge(b, d),
        canonical_edge(c, d),
    ]
}

/// Edges whose split midpoint lies on the boundary, now or at an earlier level.
///
/// Exterior-face edges are current boundary edges. A boundary vertex may itself
/// be an older midpoint, so its `edge_midpoint_parents` ancestry is walked as
/// well: every ancestor split key can still back an active coarse edge and
/// would otherwise leave that boundary vertex a hanging slave.
fn critical_edges(mesh: &NonconformingTetraMesh) -> BTreeSet<(VertexId, VertexId)> {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let mut critical = BTreeSet::new();
    for &face in &mesh.boundary_faces {
        for edge in face_edges(face) {
            critical.insert(edge);
        }
    }
    let mut pending: Vec<VertexId> = boundary.into_iter().collect();
    let mut seen = BTreeSet::new();
    while let Some(vertex) = pending.pop() {
        if !seen.insert(vertex) {
            continue;
        }
        if let Some(&(a, b)) = mesh.edge_midpoint_parents.get(&vertex) {
            let key = canonical_edge(a, b);
            if mesh.edge_splits.contains_key(&key) {
                critical.insert(key);
            }
            if mesh.edge_midpoint_parents.contains_key(&a) {
                pending.push(a);
            }
            if mesh.edge_midpoint_parents.contains_key(&b) {
                pending.push(b);
            }
        }
    }
    critical
}

/// Edge-closed refinement marks (RFC-0006 §5(a), ADR-0009 D3).
///
/// The returned set contains the seeds plus every active cell sharing an edge
/// with a critical boundary edge. One pass is sufficient: a newly split
/// boundary edge is already critical, and a new interior midpoint is not a
/// boundary vertex. The strict ADR-0007 D3 solve guard is unchanged.
pub fn edge_closed_marks(mesh: &NonconformingTetraMesh, seeds: &[CellId]) -> Vec<CellId> {
    let critical = critical_edges(mesh);
    let mut marks: BTreeSet<CellId> = seeds.iter().copied().collect();
    for (index, &cell) in mesh.cells.iter().enumerate() {
        if cell_edges(cell).iter().any(|edge| critical.contains(edge)) {
            marks.insert(CellId(index));
        }
    }
    marks.into_iter().collect()
}

/// Assert the invariant that keeps the strict D3 guard legal after refinement.
pub fn assert_no_boundary_slaves(mesh: &NonconformingTetraMesh) {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let slaves: Vec<VertexId> = mesh
        .hanging
        .iter()
        .map(|node| node.vertex)
        .filter(|vertex| boundary.contains(vertex))
        .collect();
    assert!(
        slaves.is_empty(),
        "edge closure failed: boundary vertices are hanging slaves: {:?}",
        slaves
    );
}

/// One solved level: reconstructed vector plus finite solve diagnostics.
pub struct SolveResult {
    pub u: Vec<f64>,
    pub free_dofs: usize,
    pub iterations: usize,
    pub residual: f64,
    /// Number of Dirichlet rules actually passed to `builder.add`. This is the
    /// test-visible counting path: it is incremented at the call site so a
    /// retained boundary vertex receives exactly one rule (ADR-0007 D3).
    pub dirichlet_rules: usize,
}

/// Assemble, guard, solve and reconstruct one active mesh with one builder.
///
/// `hanging` is the effective hanging list inspected by the boundary-slave
/// guard. Pass `&[]` to use the refinement's own validated list; a caller that
/// mutated a clone of the public mesh may pass that clone's `hanging` slice so
/// the guard inspects the same data. No constraint rule is added or dropped by
/// this parameter: the single builder still comes from `hanging_constraints()`.
pub fn solve(
    refinement: &NonconformingTetraRefinement,
    hanging: &[TetraHangingNode],
) -> Result<SolveResult, Box<dyn std::error::Error>> {
    let mesh = refinement.mesh();
    let (a, b) = refinement.assemble_poisson(source)?;
    let mut builder = refinement.hanging_constraints()?;

    let effective: &[TetraHangingNode] = if hanging.is_empty() {
        &mesh.hanging
    } else {
        hanging
    };
    // ADR-0007 D3: reject a boundary slave BEFORE adding any Dirichlet rule.
    // Dropping the rule changes the boundary-value problem; adding a second
    // rule would duplicate the slave.
    for &vertex in &mesh.boundary_vertices {
        if effective.iter().any(|h| h.vertex == vertex) {
            return Err(format!("boundary vertex {} is a hanging slave", vertex.0).into());
        }
    }
    let mut dirichlet_rules = 0usize;
    for &vertex in &mesh.boundary_vertices {
        builder.add(vertex.0, exact(mesh.vertices[vertex.0]), &[])?;
        dirichlet_rules += 1;
    }

    let closed = builder.close()?;
    let free_dofs = closed.free_dofs().len();
    let (a_r, b_r) = closed.condense(&a, &b)?;
    let (reduced, iterations, residual) = if free_dofs == 0 {
        (Vec::new(), 0, 0.0)
    } else {
        let options = CgOptions {
            relative_tolerance: 1e-12,
            absolute_tolerance: 1e-13,
            ..CgOptions::default()
        };
        let (values, report) = conjugate_gradient(&a_r, &b_r, options)?;
        (values, report.iterations, report.residual_norm)
    };
    let u = closed.reconstruct(&reduced)?;
    if u.len() != mesh.vertices.len() || u.iter().any(|value| !value.is_finite()) {
        return Err(Error("invalid reconstructed solution".into()).into());
    }
    Ok(SolveResult {
        u,
        free_dofs,
        iterations,
        residual,
        dirichlet_rules,
    })
}

/// Discrete L2 error by direct degree-five tetrahedral quadrature.
///
/// Only `tetra_degree_5()`, `AffineTet::map` and `tetra::shape_values` are used;
/// no field interpolation helper participates (RFC-0006 §4).
pub fn l2_error(
    mesh: &NonconformingTetraMesh,
    u: &[f64],
) -> Result<f64, Box<dyn std::error::Error>> {
    let quadrature = tetra_degree_5();
    let mut l2_squared = 0.0;
    for &cell in &mesh.cells {
        let points = cell.map(|v| {
            mesh.vertices
                .get(v.0)
                .copied()
                .ok_or_else(|| Error("cell vertex out of bounds".into()))
        });
        let [p, q, r, s] = points;
        let map = AffineTet::new([p?, q?, r?, s?])?;
        for sample in &quadrature {
            let physical = map.map(sample.point)?;
            let mut value = 0.0;
            for (j, &vertex) in cell.iter().enumerate() {
                value += tetra::shape_values(sample.point)[j] * u[vertex.0];
            }
            let difference = value - exact(physical);
            l2_squared += sample.weight * map.determinant() * difference * difference;
        }
    }
    let l2 = l2_squared.sqrt();
    if !l2.is_finite() {
        return Err(Error("nonfinite L2 diagnostic".into()).into());
    }
    Ok(l2)
}

/// Check that the indicator is `CellId`-aligned and finite before marking.
pub fn check_estimate(
    mesh: &NonconformingTetraMesh,
    indicators: &[f64],
    global: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    if indicators.len() != mesh.cells.len() {
        return Err(Error("indicators are not aligned with cells".into()).into());
    }
    if global.is_finite() && global >= 0.0 && indicators.iter().all(|x| x.is_finite() && *x >= 0.0)
    {
        return Ok(());
    }
    Err(Error("nonfinite tetrahedral estimator output".into()).into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n: usize = std::env::args().nth(1).map_or(Ok(4), |s| s.parse())?;
    let parent = TetMesh::unit_cube(n)?;
    let initial = interior_cells(parent.vertices(), parent.cells());
    if initial.is_empty() {
        return Err("no interior parent cell available for the initial mark".into());
    }
    // Seed the WHOLE interior patch in one call so internal faces have two
    // refined owners from the start; later cycles derive their marks from the
    // estimator and edge-close them (no mark cap).
    let mut refinement = NonconformingTetraRefinement::new(&parent, &initial)?;

    println!(
        "estimator-driven tetra loop: theta={} max_estimator_cycles={}",
        THETA, MAX_ESTIMATOR_CYCLES
    );
    let mut previous_l2 = None;
    for cycle in 0..=MAX_ESTIMATOR_CYCLES {
        let solved = solve(&refinement, &[])?;
        let l2 = l2_error(refinement.mesh(), &solved.u)?;
        let ratio = previous_l2.map(|previous: f64| l2 / previous);
        println!(
            "cycle {}: cells={} vertices={} hanging={} free={} cg_iterations={} cg_residual={:.3e} L2={:.12e}{}",
            cycle,
            refinement.mesh().cells.len(),
            refinement.mesh().vertices.len(),
            refinement.mesh().hanging.len(),
            solved.free_dofs,
            solved.iterations,
            solved.residual,
            l2,
            ratio.map_or(String::new(), |r| format!(" ratio={:.6}", r))
        );
        previous_l2 = Some(l2);
        if cycle == MAX_ESTIMATOR_CYCLES {
            break;
        }

        let eta = poisson_dirichlet_nonconforming_tetra(refinement.mesh(), &solved.u, source)?;
        check_estimate(
            refinement.mesh(),
            &eta.cell_indicators,
            eta.global_indicator,
        )?;
        let bulk = mark_bulk(&eta.cell_indicators, THETA)?;
        let marked = edge_closed_marks(refinement.mesh(), &bulk);
        if marked.is_empty() {
            return Err("estimator-driven tetra loop produced no edge-closed mark".into());
        }
        // CellIds are level-scoped and stale after the structural change
        // (ADR-0003 §4): the next cycle re-solves on the returned mesh.
        refinement = refinement.refine(&marked)?;
        assert_no_boundary_slaves(refinement.mesh());
        drop(marked);
    }
    Ok(())
}
