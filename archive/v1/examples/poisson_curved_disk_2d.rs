//! Curved-boundary Poisson solver demonstration (`MappingQ2d` on a quarter
//! annulus).
//!
//! Demonstrates:
//! 1. Area accuracy comparison for `Q1`, `Q2`, and `Q3` curved mappings on a
//!    quarter annulus.
//! 2. Isoparametric `Q2` and `Q3` Poisson convergence for
//!    `u(x, y) = (x^2 + y^2 - r_inner^2) * (r_outer^2 - x^2 - y^2)`
//!    (vanishing identically on the inner and outer circular arcs).
//!
//! Usage: `cargo run --offline --example poisson_curved_disk_2d`
use dealii_rust::{
    base::Point2,
    high_order::QuadDofHandler,
    lac::{conjugate_gradient, CgOptions},
    mapping_q::{
        assemble_poisson_curved_quad, curved_dof_points, curved_quad_errors, CurvedQuadMesh,
    },
};

const R_INNER: f64 = 1.0;
const R_OUTER: f64 = 2.0;

fn exact(p: Point2) -> f64 {
    let r2 = p.x * p.x + p.y * p.y;
    (r2 - R_INNER * R_INNER) * (R_OUTER * R_OUTER - r2)
}

fn exact_grad(p: Point2) -> [f64; 2] {
    let r2 = p.x * p.x + p.y * p.y;
    let factor = 2.0 * ((R_INNER * R_INNER + R_OUTER * R_OUTER) - 2.0 * r2);
    [factor * p.x, factor * p.y]
}

fn source(p: Point2) -> f64 {
    let r2 = p.x * p.x + p.y * p.y;
    16.0 * r2 - 4.0 * (R_INNER * R_INNER + R_OUTER * R_OUTER)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let exact_area = std::f64::consts::FRAC_PI_4 * (R_OUTER * R_OUTER - R_INNER * R_INNER);

    println!("=== Quarter-annulus area accuracy (2x4 grid, exact = {exact_area:.12}) ===");
    for map_degree in 1..=3 {
        let curved = CurvedQuadMesh::quarter_annulus(2, 4, R_INNER, R_OUTER, map_degree)?;
        let area = curved.total_area()?;
        let err = (area - exact_area).abs();
        println!("Q{map_degree} mapping: area={area:.12}, abs_err={err:.4e}");
    }

    println!("\n=== Isoparametric Poisson -Δu = f on quarter annulus ===");
    for degree in [2, 3] {
        let mut prev_l2 = None;
        let mut prev_h1 = None;
        for (n_r, n_theta) in [(2, 4), (4, 8)] {
            let curved = CurvedQuadMesh::quarter_annulus(n_r, n_theta, R_INNER, R_OUTER, degree)?;
            let dofs = QuadDofHandler::new(curved.mesh(), degree)?;
            let dof_pts = curved_dof_points(&curved, &dofs)?;
            let (a, b) = assemble_poisson_curved_quad(&curved, &dofs, source)?;
            let dirichlet: Vec<(usize, f64)> = dofs
                .boundary_dofs()
                .iter()
                .map(|&d| (d, exact(dof_pts[d])))
                .collect();
            let (a, b) = a.with_dirichlet(&b, &dirichlet)?;
            let (u, report) = conjugate_gradient(
                &a,
                &b,
                CgOptions {
                    max_iterations: (dofs.dof_count() * 20).max(1000),
                    relative_tolerance: 1e-13,
                    absolute_tolerance: 1e-15,
                },
            )?;
            let (l2, h1) = curved_quad_errors(&curved, &dofs, &u, exact, exact_grad)?;
            let l2_ratio = prev_l2.map(|p: f64| p / l2);
            let h1_ratio = prev_h1.map(|p: f64| p / h1);
            match (l2_ratio, h1_ratio) {
                (Some(lr), Some(hr)) => println!(
                    "Q{degree} ({n_r}x{n_theta}, dofs={:4}, iters={:4}): L2={l2:.4e} (ratio={lr:.2}x), H1={h1:.4e} (ratio={hr:.2}x)",
                    dofs.dof_count(),
                    report.iterations
                ),
                _ => println!(
                    "Q{degree} ({n_r}x{n_theta}, dofs={:4}, iters={:4}): L2={l2:.4e}, H1={h1:.4e}",
                    dofs.dof_count(),
                    report.iterations
                ),
            }
            prev_l2 = Some(l2);
            prev_h1 = Some(h1);
        }
    }

    Ok(())
}
