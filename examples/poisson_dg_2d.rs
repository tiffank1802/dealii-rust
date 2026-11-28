//! Discontinuous Galerkin (SIPG) 2D Poisson solver demonstration for `Q1..Q3`.
//!
//! Solves `-Δu = f` on the unit square with Nitsche weak Dirichlet boundary
//! conditions for `u(x, y) = sin(pi x) sin(pi y)` on `QuadMesh::unit_square(4)`
//! using Symmetric Interior Penalty Galerkin (`penalty = 10 * (p + 1)^2`) and
//! unpreconditioned conjugate gradients.
//!
//! Usage: `cargo run --offline --example poisson_dg_2d`
use dealii_rust::{
    base::Point2,
    dg::{assemble_poisson_dg_quad, dg_quad_errors, DgQuadDofHandler},
    lac::{conjugate_gradient, CgOptions},
    quad::QuadMesh,
};

fn exact(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin()
}

fn exact_grad(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [
        pi * (pi * p.x).cos() * (pi * p.y).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).cos(),
    ]
}

fn source(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    2.0 * pi * pi * exact(p)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== 2D Quad SIPG DG p-convergence on fixed 4x4 mesh ===");
    let mesh = QuadMesh::unit_square(4)?;

    for degree in 1..=3 {
        let dofs = DgQuadDofHandler::new(&mesh, degree)?;
        let penalty = 10.0 * ((degree + 1) as f64).powi(2);
        let (a, b) = assemble_poisson_dg_quad(&mesh, &dofs, penalty, source, exact)?;
        let (u, report) = conjugate_gradient(
            &a,
            &b,
            CgOptions {
                max_iterations: (dofs.dof_count() * 20).max(1000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (l2, h1) = dg_quad_errors(&mesh, &dofs, &u, exact, exact_grad)?;
        println!(
            "Q{}: dofs={:4} iters={:4} L2={:.4e} broken_H1={:.4e}",
            degree,
            dofs.dof_count(),
            report.iterations,
            l2,
            h1
        );
    }

    Ok(())
}
