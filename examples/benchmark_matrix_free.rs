//! Sequential benchmark comparing matrix-free sum-factorized `Q_p` Laplace
//! operators (`MatrixFreeLaplaceQuad`, `MatrixFreeLaplaceHex`) against
//! assembled CSR (`assemble_poisson_quad_q`, `assemble_poisson_hex_q`).
//!
//! Usage: `cargo run --release --offline --example benchmark_matrix_free`
use dealii_rust::{
    base::{Point2, Point3},
    hex::HexMesh,
    high_order::{assemble_poisson_hex_q, assemble_poisson_quad_q, HexDofHandler, QuadDofHandler},
    lac::{conjugate_gradient, CgOptions},
    matrix_free::MatrixFreeLaplaceQuad,
    matrix_free_hex::MatrixFreeLaplaceHex,
    quad::QuadMesh,
};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pi = std::f64::consts::PI;
    let opts = CgOptions {
        max_iterations: 5000,
        relative_tolerance: 1e-10,
        absolute_tolerance: 1e-12,
    };

    println!("=== 2D Quad Q_p: Assembled CSR vs Matrix-Free (8x8 mesh) ===");
    let quad_mesh = QuadMesh::unit_square(8)?;
    let source_2d = |p: Point2| 2.0 * pi * pi * (pi * p.x).sin() * (pi * p.y).sin();
    for degree in 1..=4 {
        let dofs = QuadDofHandler::new(&quad_mesh, degree)?;
        let t0 = Instant::now();
        let (a, b) = assemble_poisson_quad_q(&quad_mesh, &dofs, source_2d)?;
        let bc: Vec<(usize, f64)> = dofs.boundary_dofs().iter().map(|&d| (d, 0.0)).collect();
        let (a_bc, b_bc) = a.with_dirichlet(&b, &bc)?;
        let (_, rep_csr) = conjugate_gradient(&a_bc, &b_bc, opts)?;
        let t_csr = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let mf = MatrixFreeLaplaceQuad::new(&quad_mesh, &dofs)?;
        let (_, rep_mf) = mf.solve_cg(&b, dofs.boundary_dofs(), opts, true)?;
        let t_mf = t1.elapsed().as_secs_f64() * 1e3;

        println!(
            "2D Q{}: dofs={:4} | CSR: {:7.2}ms ({:4} iters, {:7} B) | MF-Jacobi: {:7.2}ms ({:4} iters, {:7} B)",
            degree,
            dofs.dof_count(),
            t_csr,
            rep_csr.iterations,
            a.logical_storage_bytes(),
            t_mf,
            rep_mf.iterations,
            mf.memory_bytes()
        );
    }

    println!("\n=== 3D Hex Q_p: Assembled CSR vs Matrix-Free (3x3x3 mesh) ===");
    let hex_mesh = HexMesh::unit_cube(3)?;
    let source_3d =
        |p: Point3| 3.0 * pi * pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin();
    for degree in 1..=3 {
        let dofs = HexDofHandler::new(&hex_mesh, degree)?;
        let t0 = Instant::now();
        let (a, b) = assemble_poisson_hex_q(&hex_mesh, &dofs, source_3d)?;
        let bc: Vec<(usize, f64)> = dofs.boundary_dofs().iter().map(|&d| (d, 0.0)).collect();
        let (a_bc, b_bc) = a.with_dirichlet(&b, &bc)?;
        let (_, rep_csr) = conjugate_gradient(&a_bc, &b_bc, opts)?;
        let t_csr = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let mf = MatrixFreeLaplaceHex::new(&hex_mesh, &dofs)?;
        let (_, rep_mf) = mf.solve_cg(&b, dofs.boundary_dofs(), opts, true)?;
        let t_mf = t1.elapsed().as_secs_f64() * 1e3;

        println!(
            "3D Q{}: dofs={:4} | CSR: {:7.2}ms ({:4} iters, {:8} B) | MF-Jacobi: {:7.2}ms ({:4} iters, {:8} B)",
            degree,
            dofs.dof_count(),
            t_csr,
            rep_csr.iterations,
            a.logical_storage_bytes(),
            t_mf,
            rep_mf.iterations,
            mf.memory_bytes()
        );
    }
    Ok(())
}
