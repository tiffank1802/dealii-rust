//! 2D linear elasticity demonstration on `QuadMesh` (`Q1` and `Q2`).
//!
//! Solves the isotropic Navier-Lamé system with a smooth manufactured
//! displacement field on `QuadMesh::unit_square(4)` for polynomial degrees
//! `Q1` and `Q2`, printing total vector DoFs, CG iterations, and vector
//! `L2` / `H1`-seminorm errors.
//!
//! Usage: `cargo run --offline --example elasticity_2d`
use dealii_rust::{
    base::Point2,
    fe_system::{
        assemble_elasticity_2d, elasticity_2d_errors, LameParameters, VectorQuadDofHandler,
    },
    lac::{conjugate_gradient, CgOptions},
    quad::QuadMesh,
};

fn exact_displacement(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [
        (pi * p.x).sin() * (pi * p.y).sin(),
        (pi * p.x).sin() * (pi * p.y).cos(),
    ]
}

fn exact_gradient(p: Point2) -> [[f64; 2]; 2] {
    let pi = std::f64::consts::PI;
    let sx = (pi * p.x).sin();
    let cx = (pi * p.x).cos();
    let sy = (pi * p.y).sin();
    let cy = (pi * p.y).cos();
    [[pi * cx * sy, pi * sx * cy], [pi * cx * cy, -pi * sx * sy]]
}

fn body_force(p: Point2, lame: LameParameters) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    let pi2 = pi * pi;
    let sx = (pi * p.x).sin();
    let cx = (pi * p.x).cos();
    let sy = (pi * p.y).sin();
    let cy = (pi * p.y).cos();
    let a = lame.lambda + 3.0 * lame.mu;
    let b = lame.lambda + lame.mu;
    [pi2 * sy * (a * sx + b * cx), pi2 * cy * (a * sx - b * cx)]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = QuadMesh::unit_square(4)?;
    let lame = LameParameters::from_young_poisson(10.0, 0.3)?;

    println!(
        "=== 2D Linear Elasticity on 4x4 QuadMesh (lambda={:.4}, mu={:.4}) ===",
        lame.lambda, lame.mu
    );

    for degree in [1usize, 2usize].iter().copied() {
        let dofs = VectorQuadDofHandler::new(&mesh, degree, 2)?;
        let (a, b) = assemble_elasticity_2d(&mesh, &dofs, lame, |p| body_force(p, lame))?;
        let dirichlet: Vec<(usize, f64)> = dofs
            .all_boundary_dofs()
            .into_iter()
            .map(|(gdof, comp)| {
                let pt = dofs.scalar_dofs().dof_points()[gdof / dofs.n_components()];
                (gdof, exact_displacement(pt)[comp])
            })
            .collect();
        let (a, b) = a.with_dirichlet(&b, &dirichlet)?;
        let (u, report) = conjugate_gradient(
            &a,
            &b,
            CgOptions {
                max_iterations: (dofs.dof_count() * 10).max(2000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (l2, h1) = elasticity_2d_errors(&mesh, &dofs, &u, exact_displacement, exact_gradient)?;
        println!(
            "Q{}: dofs={:4} iters={:4} L2={:.4e} H1={:.4e}",
            degree,
            dofs.dof_count(),
            report.iterations,
            l2,
            h1
        );
    }

    Ok(())
}
