//! Refine-only adaptive hexahedral Q1 Poisson solve with hanging-node constraints.
//!
//! This additive example follows RFC-0007 §2, §6 and ADR-0007 D3 / ADR-0010 D5:
//! one `AffineConstraints` builder receives the two-master edge and
//! four-master face hanging rules first, then Dirichlet fixed values sampled
//! from the exact solution, and is closed exactly once before condensation, CG
//! and reconstruction. The loop marks a few interior cells directly; a
//! hexahedral residual estimator is deliberately absent in plan 008.
//!
//! Fixed parameters for this demonstration (not inferred from the mesh):
//!   local refinement cycles = 3
//!   cells marked per cycle  = 2 interior cells
//!
//! The marks are restricted to cells with all eight vertices strictly inside
//! the unit cube `(0, 1)^3`. Unlike in 2D, a 3D boundary edge or face can remain
//! active in an unrefined neighbour; refining only one incident cell would make
//! the new edge midpoint or face centre both a hanging slave and a boundary
//! vertex, which the ADR-0007 D3 guard must reject. Interior marks demonstrate
//! local refinement without constructing that intersection.
//!
//! Usage: `cargo run --offline --example poisson_hex_nonconforming_adaptive [n]`
//! where `n` is the number of parent subdivisions per side (default 4).
//!
//! Only refinement is driven here. Coarsening requires all eight active
//! siblings and no descendants (RFC-0001 §8, RFC-0007 §5), so the example
//! reports a coarsen-guard rejection instead of attempting one.
use dealii_rust::Error;
use dealii_rust::{
    base::Point3,
    grid::{CellId, HexHangingNode, NonconformingHexMesh, NonconformingHexRefinement, VertexId},
    hex::{self, HexMesh, TrilinearHex},
    lac::{conjugate_gradient, CgOptions},
    quadrature::hex_degree_5,
};

#[allow(dead_code)]
const MAX_REFINEMENTS: usize = 3;

/// Manufactured solution with homogeneous Dirichlet data on the unit cube.
fn exact(p: Point3) -> f64 {
    p.x * (1.0 - p.x) * p.y * (1.0 - p.y) * p.z * (1.0 - p.z)
}

/// Exact gradient of the manufactured solution.
fn gradient(p: Point3) -> [f64; 3] {
    let gx = p.x * (1.0 - p.x);
    let gy = p.y * (1.0 - p.y);
    let gz = p.z * (1.0 - p.z);
    [
        (1.0 - 2.0 * p.x) * gy * gz,
        gx * (1.0 - 2.0 * p.y) * gz,
        gx * gy * (1.0 - 2.0 * p.z),
    ]
}

/// Source `-Δu` for the manufactured solution: for `u = gx·gy·gz` with
/// `g''(t) = -2`, `-Δu = 2(gy·gz + gx·gz + gx·gy)`.
fn source(p: Point3) -> f64 {
    let gx = p.x * (1.0 - p.x);
    let gy = p.y * (1.0 - p.y);
    let gz = p.z * (1.0 - p.z);
    2.0 * (gy * gz + gx * gz + gx * gy)
}

/// Select up to `limit` active cells whose eight vertices are strictly interior.
///
/// Splitting an interior cell cannot place a new edge midpoint or face centre
/// on the domain boundary, so these marks are compatible with the ADR-0007 D3
/// boundary-slave guard. Refining a cell touching the cube boundary without
/// edge- and face-closed neighbours is not: a boundary edge or face may stay
/// active in an unrefined neighbour, making the split vertex both a slave and
/// a boundary vertex.
#[allow(dead_code)]
fn interior_marks(vertices: &[Point3], cells: &[[VertexId; 8]], limit: usize) -> Vec<CellId> {
    cells
        .iter()
        .enumerate()
        .filter(|(_, cell)| {
            cell.iter().all(|&vertex| {
                let p = vertices[vertex.0];
                p.x > 0.0 && p.x < 1.0 && p.y > 0.0 && p.y < 1.0 && p.z > 0.0 && p.z < 1.0
            })
        })
        .take(limit)
        .map(|(index, _)| CellId(index))
        .collect()
}

/// Diagnostics of one solved level.
#[derive(Debug, Clone, Copy)]
pub struct CycleResult {
    /// Discrete L2 error against the manufactured solution.
    pub l2: f64,
    /// Discrete H1-seminorm error against the manufactured solution.
    pub h1: f64,
    /// Number of unconstrained degrees of freedom after `close`.
    pub free_dofs: usize,
    /// Conjugate-gradient iteration count.
    pub iterations: usize,
    /// Recalculated CG residual norm.
    pub residual: f64,
}

/// Cofactor matrix `C` of `j`, so `j.inverse().transpose() = C / det(j)`
/// when `j` has physical rows `(x, y, z)` and reference columns `(ξ, η, ζ)`.
fn cofactors(j: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [
            j[1][1] * j[2][2] - j[1][2] * j[2][1],
            j[1][2] * j[2][0] - j[1][0] * j[2][2],
            j[1][0] * j[2][1] - j[1][1] * j[2][0],
        ],
        [
            j[0][2] * j[2][1] - j[0][1] * j[2][2],
            j[0][0] * j[2][2] - j[0][2] * j[2][0],
            j[0][1] * j[2][0] - j[0][0] * j[2][1],
        ],
        [
            j[0][1] * j[1][2] - j[0][2] * j[1][1],
            j[0][2] * j[1][0] - j[0][0] * j[1][2],
            j[0][0] * j[1][1] - j[0][1] * j[1][0],
        ],
    ]
}

/// Solve `Jᵀ ∇_x N_i = ∇_ξ N_i` for each physical Q1 gradient.
fn physical_gradients(
    jacobian: &[[f64; 3]; 3],
    determinant: f64,
    reference: [[f64; 3]; 8],
) -> Result<[[f64; 3]; 8], Box<dyn std::error::Error>> {
    let cofactor = cofactors(jacobian);
    let mut physical = [[0.0; 3]; 8];
    for i in 0..8 {
        for axis in 0..3 {
            let value = (cofactor[axis][0] * reference[i][0]
                + cofactor[axis][1] * reference[i][1]
                + cofactor[axis][2] * reference[i][2])
                / determinant;
            if !value.is_finite() {
                return Err(Error("nonfinite physical Q1 gradient".into()).into());
            }
            physical[i][axis] = value;
        }
    }
    Ok(physical)
}

/// Direct cell-wise L2 and H1 diagnostics by hexahedral quadrature.
///
/// Only the frozen degree-five tensor rule, [`TrilinearHex`],
/// [`hex::shape_values`], [`hex::reference_gradients`] and cofactor-based
/// physical gradients are used; no field helper and no estimator participates.
/// `u` is indexed by the full vertex list, as returned by
/// `ClosedConstraints::reconstruct`.
fn diagnostics(
    mesh: &NonconformingHexMesh,
    u: &[f64],
) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let quadrature = hex_degree_5();
    let mut l2_squared = 0.0;
    let mut h1_squared = 0.0;
    for &cell in &mesh.cells {
        let mut points = [Point3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }; 8];
        let mut u_cell = [0.0; 8];
        for j in 0..8 {
            points[j] = *mesh
                .vertices
                .get(cell[j].0)
                .ok_or_else(|| Error("cell vertex out of bounds".into()))?;
            let value = *u
                .get(cell[j].0)
                .ok_or_else(|| Error("solution vertex out of bounds".into()))?;
            if !value.is_finite() {
                return Err(Error("nonfinite reconstructed solution".into()).into());
            }
            u_cell[j] = value;
        }
        let map = TrilinearHex::new(points)?;
        for sample in &quadrature {
            if !sample.weight.is_finite() || sample.weight <= 0.0 {
                return Err(Error("invalid quadrature weight".into()).into());
            }
            let physical = map.map(sample.point)?;
            let determinant = map.determinant(sample.point)?;
            if !determinant.is_finite() || determinant <= 0.0 {
                return Err(
                    Error("nonfinite or non-positive hex Jacobian determinant".into()).into(),
                );
            }
            let weight = sample.weight * determinant;
            if !weight.is_finite() || weight <= 0.0 {
                return Err(Error("invalid quadrature weight".into()).into());
            }
            let shapes = hex::shape_values(sample.point);
            let jacobian = map.jacobian(sample.point)?;
            let gradients = physical_gradients(
                &jacobian,
                determinant,
                hex::reference_gradients(sample.point),
            )?;
            let mut u_h = 0.0;
            let mut u_gradient = [0.0; 3];
            for j in 0..8 {
                u_h += shapes[j] * u_cell[j];
                for k in 0..3 {
                    u_gradient[k] += u_cell[j] * gradients[j][k];
                }
            }
            let value_error = u_h - exact(physical);
            l2_squared += weight * value_error * value_error;
            let exact_gradient = gradient(physical);
            let mut gradient_error = 0.0;
            for k in 0..3 {
                let difference = u_gradient[k] - exact_gradient[k];
                gradient_error += difference * difference;
            }
            h1_squared += weight * gradient_error;
        }
    }
    let l2 = l2_squared.sqrt();
    let h1 = h1_squared.sqrt();
    if !l2.is_finite() || !h1.is_finite() {
        return Err(Error("nonfinite hexahedral diagnostics".into()).into());
    }
    Ok((l2, h1))
}

/// Assemble, guard, solve and measure one active mesh (RFC-0007 §6, ADR-0007 D3).
///
/// `hanging` is the effective hanging list checked by the boundary-slave guard.
/// Pass `&[]` to use the refinement's own validated list; a caller that mutated
/// a clone of the public mesh may pass that clone's `hanging` slice so the guard
/// inspects the same data. It never adds or drops a constraint rule: the single
/// builder still comes from `hanging_constraints()`, and the guard runs before
/// any Dirichlet rule is added. The integration test suite includes this file
/// as a module and calls this function with a boundary vertex injected as a
/// slave.
pub fn solve_and_guard(
    refinement: &NonconformingHexRefinement,
    hanging: &[HexHangingNode],
) -> Result<CycleResult, Box<dyn std::error::Error>> {
    let mesh = refinement.mesh();

    let (a, b) = refinement.assemble_poisson(source)?;
    // The single builder owns both hanging and Dirichlet rules, so `close`
    // expands constrained master chains once, in the original index space.
    let mut builder = refinement.hanging_constraints()?; // re-runs mesh.validate()

    // Caller guard (RFC-0007 §6 / ADR-0007 D3 / ADR-0010 D5): in 3D a boundary
    // edge or face can stay active in an unrefined neighbour, so even a library
    // mesh can have a boundary midpoint or face centre in `hanging`; the public
    // fields allow mutation too. Reject the intersection BEFORE adding any
    // Dirichlet rule. Dropping the rule would change the boundary-value
    // problem; adding it would be a duplicate slave.
    let effective: &[HexHangingNode] = if hanging.is_empty() {
        &mesh.hanging
    } else {
        hanging
    };
    for &vertex in &mesh.boundary_vertices {
        if effective.iter().any(|h| h.vertex == vertex) {
            return Err(format!("boundary vertex {} is a hanging slave", vertex.0).into());
        }
    }
    // No `interpolate_boundary` helper exists here: sample the exact solution
    // directly at the boundary vertex coordinates.
    for &vertex in &mesh.boundary_vertices {
        builder.add(vertex.0, exact(mesh.vertices[vertex.0]), &[])?;
    }

    let closed = builder.close()?;
    let free_dofs = closed.free_dofs().len();
    let (a_r, b_r) = closed.condense(&a, &b)?;
    let (reduced, iterations, residual) = if closed.free_dofs().is_empty() {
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
    let (l2, h1) = diagnostics(mesh, &u)?;

    Ok(CycleResult {
        l2,
        h1,
        free_dofs,
        iterations,
        residual,
    })
}

/// Show why the loop never coarsens: a single low-error cell cannot restore a
/// parent. `coarsen` needs all eight active siblings and no descendants
/// (RFC-0001 §8, RFC-0007 §5); an indicator can supply neither.
#[allow(dead_code)]
fn report_coarsen_guard(refinement: &NonconformingHexRefinement) {
    let mut single_child: Option<Vec<CellId>> = None;
    for index in 0..refinement.mesh().cells.len() {
        let child = CellId(index);
        if let Ok(parent) = refinement.parent_cell(child) {
            if let Ok(children) = refinement.children(parent) {
                single_child = Some(vec![children[0]]);
                break;
            }
        }
    }
    match single_child {
        None => println!("coarsen guard: no refined sibling group available to probe"),
        Some(mark) => match refinement.coarsen(&mark) {
            Ok(_) => println!("coarsen guard: a single-child mark was unexpectedly accepted"),
            Err(err) => println!(
                "coarsen guard rejected a single-child mark: {} -- eight active siblings and no descendants are required (RFC-0001 §8)",
                err
            ),
        },
    }
}

#[allow(dead_code)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n: usize = std::env::args().nth(1).map_or(Ok(4), |s| s.parse())?;
    let parent = HexMesh::unit_cube(n)?;
    // `new` rejects an empty mark: pick one real interior parent cell, then
    // mark active interior cells directly in every later cycle (no estimator
    // in this plan). `n >= 4` guarantees such a cell in `HexMesh::unit_cube`.
    let initial = interior_marks(parent.vertices(), parent.cells(), 1);
    if initial.is_empty() {
        return Err("no interior parent cell available for the initial mark".into());
    }
    let mut refinement = NonconformingHexRefinement::new(&parent, &initial)?;

    println!(
        "adaptive hex loop: max_refinements={} parent_cells={}",
        MAX_REFINEMENTS,
        parent.cells().len()
    );
    for cycle in 0..=MAX_REFINEMENTS {
        let result = solve_and_guard(&refinement, &[])?;
        println!(
            "cycle {}: cells={} vertices={} hanging={} free={} cg_iterations={} cg_residual={:.3e} L2={:.3e} H1={:.3e}",
            cycle,
            refinement.mesh().cells.len(),
            refinement.mesh().vertices.len(),
            refinement.mesh().hanging.len(),
            result.free_dofs,
            result.iterations,
            result.residual,
            result.l2,
            result.h1
        );
        if cycle == MAX_REFINEMENTS {
            break;
        }
        // A few cells in the current index space. Every CellId is level-scoped
        // and stale after the structural change (ADR-0003 §4), so the marks are
        // discarded and the next cycle re-solves on the returned mesh.
        let marked = interior_marks(&refinement.mesh().vertices, &refinement.mesh().cells, 2);
        if marked.is_empty() {
            println!("adaptive hex loop stopped: no interior cells left to mark");
            break;
        }
        refinement = refinement.refine(&marked)?;
        drop(marked);
    }
    report_coarsen_guard(&refinement);
    Ok(())
}
