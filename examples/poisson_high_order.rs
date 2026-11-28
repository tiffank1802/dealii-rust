//! Higher-order Poisson solver demonstration (`Q_p` 2D/3D and `P_p` 2D,
//! RFC-0009 / ADR-0012).
//!
//! Demonstrates:
//! 1. Spectral `p`-convergence on a fixed 4x4 `QuadMesh` for `Q1..Q4`.
//! 2. `h`-convergence for `P2` and `P3` on `Mesh2`.
//! 3. 3D `Q2` Poisson solve on `HexMesh`.
//!
//! Usage: `cargo run --offline --example poisson_high_order`
use dealii_rust::{
    base::{Point2, Point3},
    grid::Mesh2,
    hex::HexMesh,
    high_order::{
        assemble_poisson_hex_q, assemble_poisson_quad_q, assemble_poisson_tri_p, hex_q_errors,
        quad_q_errors, tri_p_errors, HexDofHandler, QuadDofHandler, TriangleDofHandler,
    },
    lac::{conjugate_gradient, CgOptions},
    quad::QuadMesh,
};

fn exact_2d(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin()
}

fn grad_2d(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [
        pi * (pi * p.x).cos() * (pi * p.y).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).cos(),
    ]
}

fn source_2d(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    2.0 * pi * pi * exact_2d(p)
}

fn exact_3d(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin()
}

fn grad_3d(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    [
        pi * (pi * p.x).cos() * (pi * p.y).sin() * (pi * p.z).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).cos() * (pi * p.z).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).cos(),
    ]
}

fn source_3d(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    3.0 * pi * pi * exact_3d(p)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== 2D Quad Q_p spectral p-convergence on fixed 4x4 mesh ===");
    let quad_mesh = QuadMesh::unit_square(4)?;
    for degree in 1..=4 {
        let dofs = QuadDofHandler::new(&quad_mesh, degree)?;
        let (a, b) = assemble_poisson_quad_q(&quad_mesh, &dofs, source_2d)?;
        let dirichlet: Vec<(usize, f64)> = dofs
            .boundary_dofs()
            .iter()
            .map(|&d| (d, exact_2d(dofs.dof_points()[d])))
            .collect();
        let (a, b) = a.with_dirichlet(&b, &dirichlet)?;
        let (u, report) = conjugate_gradient(
            &a,
            &b,
            CgOptions {
                max_iterations: (dofs.dof_count() * 10).max(500),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (l2, h1) = quad_q_errors(&quad_mesh, &dofs, &u, exact_2d, grad_2d)?;
        println!(
            "Q{}: dofs={:4} iters={:4} L2={:.4e} H1={:.4e}",
            degree,
            dofs.dof_count(),
            report.iterations,
            l2,
            h1
        );
    }

    println!("\n=== 2D Triangle P2 & P3 h-convergence ===");
    for degree in [2, 3] {
        for n in [2, 4] {
            let tri_mesh = Mesh2::unit_square(n)?;
            let dofs = TriangleDofHandler::new(&tri_mesh, degree)?;
            let (a, b) = assemble_poisson_tri_p(&tri_mesh, &dofs, source_2d)?;
            let dirichlet: Vec<(usize, f64)> = dofs
                .boundary_dofs()
                .iter()
                .map(|&d| (d, exact_2d(dofs.dof_points()[d])))
                .collect();
            let (a, b) = a.with_dirichlet(&b, &dirichlet)?;
            let (u, _) = conjugate_gradient(
                &a,
                &b,
                CgOptions {
                    max_iterations: (dofs.dof_count() * 10).max(500),
                    relative_tolerance: 1e-13,
                    absolute_tolerance: 1e-15,
                },
            )?;
            let (l2, h1) = tri_p_errors(&tri_mesh, &dofs, &u, exact_2d, grad_2d)?;
            println!(
                "P{} (n={}): dofs={:4} L2={:.4e} H1={:.4e}",
                degree,
                n,
                dofs.dof_count(),
                l2,
                h1
            );
        }
    }

    println!("\n=== 3D Hex Q2 solve on 2x2x2 and 3x3x3 meshes ===");
    for n in [2, 3] {
        let hex_mesh = HexMesh::unit_cube(n)?;
        let dofs = HexDofHandler::new(&hex_mesh, 2)?;
        let (a, b) = assemble_poisson_hex_q(&hex_mesh, &dofs, source_3d)?;
        let dirichlet: Vec<(usize, f64)> = dofs
            .boundary_dofs()
            .iter()
            .map(|&d| (d, exact_3d(dofs.dof_points()[d])))
            .collect();
        let (a, b) = a.with_dirichlet(&b, &dirichlet)?;
        let (u, report) = conjugate_gradient(
            &a,
            &b,
            CgOptions {
                max_iterations: (dofs.dof_count() * 10).max(1000),
                relative_tolerance: 1e-12,
                absolute_tolerance: 1e-14,
            },
        )?;
        let (l2, h1) = hex_q_errors(&hex_mesh, &dofs, &u, exact_3d, grad_3d)?;
        println!(
            "Hex Q2 (n={}): dofs={:4} iters={:4} L2={:.4e} H1={:.4e}",
            n,
            dofs.dof_count(),
            report.iterations,
            l2,
            h1
        );
    }

    Ok(())
}
