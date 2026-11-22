//! Refine-only adaptive Q1 Poisson solve with hanging-node constraints.
//!
//! This additive example follows RFC-0004 §5–§6 / ADR-0007 D3: one
//! `AffineConstraints` builder receives the hanging rules first, then Dirichlet
//! fixed values sampled from the exact solution, and is closed exactly once
//! before condensation, CG and reconstruction. The residual indicator is
//! evaluated on that reconstructed vector and drives Dörfler bulk marking.
//!
//! Fixed parameters for this demonstration (not inferred from the mesh):
//!   bulk fraction theta       = 0.30
//!   global indicator target   = 0.02
//!   maximum refinement cycles = 4
//!
//! Usage: `cargo run --offline --example poisson_q1_nonconforming_adaptive [n]`
//! where `n` is the number of parent Q1 cells per side (default 2).
//!
//! Only refinement is indicator-driven. Coarsening requires structural guards
//! (all four siblings active, no descendants, no surviving midpoint references)
//! that a scalar indicator cannot supply, so the example reports a
//! coarsen-guard rejection instead of attempting indicator-driven coarsening.
use dealii_rust::{
    base::Point2,
    estimator::{mark_bulk, poisson_dirichlet_nonconforming_q1, ResidualEstimate},
    grid::{CellId, NonconformingQuadRefinement},
    lac::{conjugate_gradient, CgOptions},
    quad::QuadMesh,
};

const THETA: f64 = 0.3;
const TOLERANCE: f64 = 0.02;
const MAX_CYCLES: usize = 4;

/// Manufactured solution with homogeneous Dirichlet data on the unit square.
fn exact(p: Point2) -> f64 {
    (p.x * (1.0 - p.x)) * (p.y * (1.0 - p.y))
}

/// Source `-Δu` for the manufactured solution: with `g(t) = t(1-t)`,
/// `u = g(x)g(y)` and `g'' = -2`, so `-Δu = 2(g(x) + g(y))`.
fn source(p: Point2) -> f64 {
    2.0 * (p.x * (1.0 - p.x) + p.y * (1.0 - p.y))
}

struct CycleResult {
    estimate: ResidualEstimate,
    free_dofs: usize,
    iterations: usize,
    residual: f64,
}

/// One full solve and estimate on the current mesh (RFC-0004 §5).
///
/// The source closure is supplied again to the estimator because the assembled
/// load holds `∫ f φᵢ`, not the `∫ f²` used by the volume indicator.
fn solve_and_estimate(
    transition: &NonconformingQuadRefinement,
) -> Result<CycleResult, Box<dyn std::error::Error>> {
    let mesh = transition.mesh();

    let (a, b) = transition.assemble_poisson(source)?;
    // The single builder owns both hanging and Dirichlet rules, so `close`
    // expands constrained master chains once, in the original index space.
    let mut builder = transition.hanging_constraints()?; // re-runs mesh.validate()

    // Caller guard (RFC-0004 §5 / ADR-0007 D3): library meshes cannot put a
    // boundary vertex in `hanging`, but the mesh fields are public. Reject the
    // intersection BEFORE adding any Dirichlet rule. Dropping the rule would
    // change the boundary-value problem; adding it would be a duplicate slave.
    for &vertex in &mesh.boundary_vertices {
        if mesh.hanging.iter().any(|h| h.vertex == vertex) {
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
    let estimate = poisson_dirichlet_nonconforming_q1(mesh, &u, source)?;

    Ok(CycleResult {
        estimate,
        free_dofs,
        iterations,
        residual,
    })
}

/// Show why the loop never coarsens: a single low-indicator cell is not enough
/// to restore a parent. `coarsen` needs all four active siblings and no
/// descendants; an indicator can supply neither (RFC-0001 §8, RFC-0004 §6).
fn report_coarsen_guard(transition: &NonconformingQuadRefinement) {
    let mut single_child: Option<Vec<CellId>> = None;
    for index in 0..transition.mesh().cells.len() {
        let child = CellId(index);
        if let Ok(parent) = transition.parent_cell(child) {
            if let Ok(children) = transition.children(parent) {
                single_child = Some(vec![children[0]]);
                break;
            }
        }
    }
    match single_child {
        None => println!("coarsen guard: no refined sibling group available to probe"),
        Some(mark) => match transition.coarsen(&mark) {
            Ok(_) => println!("coarsen guard: a single-child mark was unexpectedly accepted"),
            Err(err) => println!(
                "coarsen guard rejected a single-child mark: {} -- an indicator cannot supply four active siblings or prove no descendants (RFC-0001 §8)",
                err
            ),
        },
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n: usize = std::env::args().nth(1).map_or(Ok(2), |s| s.parse())?;
    let parent = QuadMesh::unit_square(n)?;
    // `new` rejects an empty mark: seed one cell, then let the estimator drive
    // every subsequent structural change.
    let mut transition = NonconformingQuadRefinement::new(&parent, &[CellId(0)])?;

    println!(
        "adaptive Q1 loop: theta={} tolerance={} max_cycles={} parent_cells={}",
        THETA,
        TOLERANCE,
        MAX_CYCLES,
        parent.cells().len()
    );
    let mut stop_reason = "cycle budget exhausted";
    for cycle in 0..MAX_CYCLES {
        let result = solve_and_estimate(&transition)?;
        let estimate = result.estimate;
        let max_cell = estimate
            .cell_indicators
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        if !estimate.global_indicator.is_finite() || !max_cell.is_finite() {
            return Err("nonfinite residual indicator".into());
        }
        let marked = mark_bulk(&estimate.cell_indicators, THETA)?;
        println!(
            "cycle {}: eta={:.6} max_cell_eta={:.6} marked={} cells={} vertices={} free={} cg_iterations={} cg_residual={:.3e}",
            cycle,
            estimate.global_indicator,
            max_cell,
            marked.len(),
            transition.mesh().cells.len(),
            transition.mesh().vertices.len(),
            result.free_dofs,
            result.iterations,
            result.residual
        );
        if marked.is_empty() {
            stop_reason = "empty mark";
            break;
        }
        if estimate.global_indicator <= TOLERANCE {
            stop_reason = "tolerance reached";
            break;
        }
        transition = transition.refine(&marked)?;
        // Every CellId above belongs to the old index space and is stale after
        // refinement (ADR-0003 §4); discard the marks and re-solve from scratch.
        drop(marked);
    }
    println!("adaptive Q1 loop stopped: {}", stop_reason);
    report_coarsen_guard(&transition);
    Ok(())
}
