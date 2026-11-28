//! 3D linear elasticity demonstration on `HexMesh` (`Q1` and `Q2`).
//!
//! Solves the isotropic Navier-Lamé system with a smooth manufactured
//! displacement field on `HexMesh::unit_cube(2)` for polynomial degrees
//! `Q1` and `Q2`, printing total vector DoFs, CG iterations, and vector
//! `L2` / `H1`-seminorm errors.
//!
//! Usage: `cargo run --offline --example elasticity_3d`
use dealii_rust::{
    base::Point3,
    fe_system::LameParameters,
    fe_system_3d::{assemble_elasticity_3d, elasticity_3d_errors, VectorHexDofHandler},
    hex::HexMesh,
    lac::{conjugate_gradient, CgOptions},
};

fn exact_displacement(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    let sx = (pi * p.x).sin();
    let cx = (pi * p.x).cos();
    let sy = (pi * p.y).sin();
    let cy = (pi * p.y).cos();
    let sz = (pi * p.z).sin();
    [sx * sy * sz, sx * cy * sz, cx * sy * sz]
}

fn exact_gradient(p: Point3) -> [[f64; 3]; 3] {
    let pi = std::f64::consts::PI;
    let sx = (pi * p.x).sin();
    let cx = (pi * p.x).cos();
    let sy = (pi * p.y).sin();
    let cy = (pi * p.y).cos();
    let sz = (pi * p.z).sin();
    let cz = (pi * p.z).cos();
    [
        [pi * cx * sy * sz, pi * sx * cy * sz, pi * sx * sy * cz],
        [pi * cx * cy * sz, -pi * sx * sy * sz, pi * sx * cy * cz],
        [-pi * sx * sy * sz, pi * cx * cy * sz, pi * cx * sy * cz],
    ]
}

fn body_force(p: Point3, lame: LameParameters) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    let pi2 = pi * pi;
    let sx = (pi * p.x).sin();
    let cx = (pi * p.x).cos();
    let sy = (pi * p.y).sin();
    let cy = (pi * p.y).cos();
    let sz = (pi * p.z).sin();
    let cz = (pi * p.z).cos();
    let a = lame.lambda + 4.0 * lame.mu;
    let b = lame.lambda + lame.mu;
    [
        pi2 * sy * (a * sx * sz + b * (cx * sz + sx * cz)),
        pi2 * cy * (a * sx * sz - b * cx * (sz + cz)),
        pi2 * sy * (a * cx * sz + b * (sx - cx) * cz),
    ]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = HexMesh::unit_cube(2)?;
    let lame = LameParameters::from_young_poisson(10.0, 0.3)?;

    println!(
        "=== 3D Linear Elasticity on 2x2x2 HexMesh (lambda={:.4}, mu={:.4}) ===",
        lame.lambda, lame.mu
    );

    for degree in [1usize, 2usize].iter().copied() {
        let dofs = VectorHexDofHandler::new(&mesh, degree, 3)?;
        let (a, b) = assemble_elasticity_3d(&mesh, &dofs, lame, |p| body_force(p, lame))?;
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
        let (l2, h1) = elasticity_3d_errors(&mesh, &dofs, &u, exact_displacement, exact_gradient)?;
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
