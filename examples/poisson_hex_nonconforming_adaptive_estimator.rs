//! Estimator-driven hexahedral Q1 adaptive loop (RFC-0008 / ADR-0011).
//!
//! Demonstrates solve -> `poisson_dirichlet_nonconforming_hex` -> `mark_bulk`
//! -> `boundary_closed_marks` -> refine with ONE `AffineConstraints` builder.
//! The strict ADR-0007 D3 boundary-slave guard is enforced before any Dirichlet
//! rule is added; boundary marks are admitted only under boundary edge-closure
//! so `hanging ∩ boundary_vertices = ∅`.
//!
//! Usage: `cargo run --offline --example poisson_hex_nonconforming_adaptive_estimator [n]`
//! where `n` is the number of parent subdivisions per side (default 3).
use dealii_rust::{
    base::Point3,
    estimator::{mark_bulk, poisson_dirichlet_nonconforming_hex},
    grid::{CellId, HexHangingNode, NonconformingHexMesh, NonconformingHexRefinement, VertexId},
    hex::{self, HexMesh, TrilinearHex, HEX_EDGE_VERTICES},
    lac::{conjugate_gradient, CgOptions},
    quadrature::hex_degree_5,
    Error,
};
use std::collections::BTreeSet;

#[allow(dead_code)]
const THETA: f64 = 0.6;
#[allow(dead_code)]
const MAX_ESTIMATOR_CYCLES: usize = 2;

/// Manufactured solution with varying Laplacian `f = -Δu` and homogeneous
/// Dirichlet trace on `(0, 1)^3`.
pub fn exact(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin()
}

/// Varying source `-Δu = 3 π² sin(πx) sin(πy) sin(πz)`.
pub fn source(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    3.0 * pi * pi * exact(p)
}

fn canonical_edge(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn hex_cell_edges(cell: [VertexId; 8]) -> [(VertexId, VertexId); 12] {
    let mut edges = [(VertexId(0), VertexId(0)); 12];
    for (slot, &[i, j]) in HEX_EDGE_VERTICES.iter().enumerate() {
        edges[slot] = canonical_edge(cell[i], cell[j]);
    }
    edges
}

/// Strictly interior active cells.
pub fn interior_cells(mesh: &NonconformingHexMesh) -> Vec<CellId> {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    mesh.cells
        .iter()
        .enumerate()
        .filter(|(_, cell)| cell.iter().all(|v| !boundary.contains(v)))
        .map(|(i, _)| CellId(i))
        .collect()
}

/// Keep only marked cells whose eight vertices are strictly interior.
#[allow(dead_code)]
pub fn filter_interior(
    mesh: &NonconformingHexMesh,
    marked: Vec<CellId>,
    limit: usize,
) -> Vec<CellId> {
    let allowed: BTreeSet<CellId> = interior_cells(mesh).into_iter().collect();
    marked
        .into_iter()
        .filter(|id| allowed.contains(id))
        .take(limit)
        .collect()
}

fn critical_boundary_edges(mesh: &NonconformingHexMesh) -> BTreeSet<(VertexId, VertexId)> {
    let mut critical = BTreeSet::new();
    for &face in &mesh.boundary_faces {
        for i in 0..4 {
            critical.insert(canonical_edge(face[i], face[(i + 1) % 4]));
        }
    }
    let mut pending: Vec<VertexId> = mesh.boundary_vertices.clone();
    let mut seen = BTreeSet::new();
    while let Some(v) = pending.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(&(a, b)) = mesh.edge_midpoint_parents.get(&v) {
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

/// Boundary edge-closed refinement marks (RFC-0008 / ADR-0011 D3).
///
/// Whenever a marked cell touches a critical boundary edge, every other active
/// cell sharing that critical boundary edge is added until fixed point. This
/// keeps `hanging ∩ boundary_vertices = ∅` while leaving interior-only marks
/// untouched.
pub fn boundary_closed_marks(mesh: &NonconformingHexMesh, seeds: &[CellId]) -> Vec<CellId> {
    let critical = critical_boundary_edges(mesh);
    let mut marks: BTreeSet<CellId> = seeds.iter().copied().collect();
    loop {
        let mut active_touched = BTreeSet::new();
        for &cid in &marks {
            if let Some(&cell) = mesh.cells.get(cid.0) {
                for edge in hex_cell_edges(cell) {
                    if critical.contains(&edge) {
                        active_touched.insert(edge);
                    }
                }
            }
        }
        let before = marks.len();
        for (idx, &cell) in mesh.cells.iter().enumerate() {
            if hex_cell_edges(cell)
                .iter()
                .any(|edge| active_touched.contains(edge))
            {
                marks.insert(CellId(idx));
            }
        }
        if marks.len() == before {
            break;
        }
    }
    marks.into_iter().collect()
}

/// Assert the ADR-0007 D3 invariant: no boundary vertex is a hanging slave.
pub fn assert_no_boundary_slaves(mesh: &NonconformingHexMesh) {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let slaves: Vec<VertexId> = mesh
        .hanging
        .iter()
        .map(|h| h.vertex)
        .filter(|v| boundary.contains(v))
        .collect();
    assert!(
        slaves.is_empty(),
        "boundary vertices {:?} are hanging slaves",
        slaves
    );
}

/// Direct `hex_degree_5()` L2 error against `exact`.
#[allow(dead_code)]
pub fn l2_error(mesh: &NonconformingHexMesh, u: &[f64]) -> Result<f64, Error> {
    let quad = hex_degree_5();
    let mut sum = 0.0;
    for cell in &mesh.cells {
        let map = TrilinearHex::new(cell.map(|v| mesh.vertices[v.0]))?;
        for qp in quad.iter() {
            let phys = map.map(qp.point)?;
            let det = map.determinant(qp.point)?;
            let shapes = hex::shape_values(qp.point);
            let mut uh = 0.0;
            for i in 0..8 {
                uh += shapes[i] * u[cell[i].0];
            }
            let diff = uh - exact(phys);
            sum += qp.weight * det * diff * diff;
        }
    }
    Ok(sum.sqrt())
}

/// Solve one active hex mesh with the strict ADR-0007 D3 boundary-slave guard.
pub fn solve_and_guard(
    refinement: &NonconformingHexRefinement,
    hanging_override: &[HexHangingNode],
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mesh = refinement.mesh();
    let (a, b) = refinement.assemble_poisson(source)?;
    let mut builder = refinement.hanging_constraints()?;

    let effective = if hanging_override.is_empty() {
        mesh.hanging.as_slice()
    } else {
        hanging_override
    };
    let slaves: BTreeSet<VertexId> = effective.iter().map(|h| h.vertex).collect();
    for &bv in &mesh.boundary_vertices {
        if slaves.contains(&bv) {
            return Err(format!(
                "boundary vertex {} is a hanging slave; refusing to drop or duplicate its Dirichlet rule (ADR-0007 D3)",
                bv.0
            )
            .into());
        }
    }
    for &bv in &mesh.boundary_vertices {
        builder.add(bv.0, exact(mesh.vertices[bv.0]), &[])?;
    }
    let closed = builder.close()?;
    let (a_red, b_red) = closed.condense(&a, &b)?;
    let options = CgOptions {
        max_iterations: (a_red.rows() * 20).max(500),
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-14,
    };
    let (reduced, _report) = conjugate_gradient(&a_red, &b_red, options)?;
    let u = closed.reconstruct(&reduced)?;
    Ok(u)
}

#[allow(dead_code)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let parent = HexMesh::unit_cube(n)?;
    let all_parent: Vec<CellId> = (0..parent.cells().len()).map(CellId).collect();
    let mut level = NonconformingHexRefinement::new(&parent, &all_parent)?;

    for cycle in 0..=MAX_ESTIMATOR_CYCLES {
        let u = solve_and_guard(&level, &[])?;
        let estimate = poisson_dirichlet_nonconforming_hex(level.mesh(), &u, source)?;
        let l2 = l2_error(level.mesh(), &u)?;
        println!(
            "cycle {}: cells={} vertices={} hanging={} global_eta={:.4e} L2={:.4e}",
            cycle,
            level.mesh().cells.len(),
            level.mesh().vertices.len(),
            level.mesh().hanging.len(),
            estimate.global_indicator,
            l2
        );
        if cycle == MAX_ESTIMATOR_CYCLES {
            break;
        }
        let raw_marks = mark_bulk(&estimate.cell_indicators, THETA)?;
        let closed_marks = boundary_closed_marks(level.mesh(), &raw_marks);
        level = level.refine(&closed_marks)?;
        assert_no_boundary_slaves(level.mesh());
    }
    Ok(())
}
