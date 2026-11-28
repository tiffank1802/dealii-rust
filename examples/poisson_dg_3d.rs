//! Discontinuous Galerkin (SIPG) 3D Poisson solver demonstration for `Q1` and `Q2`.
//!
//! Solves `-Δu = 3 pi^2 sin(pi x) sin(pi y) sin(pi z)` on `HexMesh::unit_cube(2)`
//! with Nitsche weak Dirichlet boundary conditions using Symmetric Interior
//! Penalty Galerkin (`penalty = 10.0`) and unpreconditioned conjugate gradients.
//!
//! Usage: `cargo run --offline --example poisson_dg_3d`
use dealii_rust::{
    base::Point3,
    dg_hex::{assemble_poisson_dg_3d, dg_3d_errors, DgHexDofHandler},
    hex::HexMesh,
    lac::{conjugate_gradient, CgOptions},
};

fn exact(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin()
}

fn exact_grad(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    [
        pi * (pi * p.x).cos() * (pi * p.y).sin() * (pi * p.z).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).cos() * (pi * p.z).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).cos(),
    ]
}

fn source(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    3.0 * pi * pi * exact(p)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== 3D Hex SIPG DG p-convergence on fixed 2x2x2 mesh ===");
    let mesh = HexMesh::unit_cube(2)?;
    let penalty = 10.0;

    for degree in 1..=2 {
        let dofs = DgHexDofHandler::new(&mesh, degree)?;
        let (a, b) = assemble_poisson_dg_3d(&mesh, &dofs, penalty, source, exact)?;
        let (u, report) = conjugate_gradient(
            &a,
            &b,
            CgOptions {
                max_iterations: (dofs.dof_count() * 20).max(2000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (l2, h1) = dg_3d_errors(&mesh, &dofs, &u, exact, exact_grad)?;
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
