//! 3D lowest-order `H(curl)` Nédélec (`ND0`) Maxwell curl-curl demonstration on `HexMesh`.
//!
//! Solves `curl (curl E) + alpha E = f` on the unit cube with tangential
//! boundary condition `E x n = g x n` on `dOmega` for the manufactured solution
//!
//! ```text
//! E(x, y, z) = (sin(pi y) + sin(pi z), sin(pi z) + sin(pi x), sin(pi x) + sin(pi y)),
//! curl E     = pi * (cos(pi y) - cos(pi z), cos(pi z) - cos(pi x), cos(pi x) - cos(pi y)),
//! f          = (pi^2 + alpha) * E,
//! ```
//!
//! with `alpha = 1.0` on `HexMesh::unit_cube(2)` and `HexMesh::unit_cube(4)` using
//! conjugate gradients, reporting DoFs, CG iterations, `E` L2 error, and `H(curl)`
//! seminorm error.
//!
//! Usage: `cargo run --offline --example maxwell_3d`
use dealii_rust::{
    base::Point3,
    hex::HexMesh,
    lac::{conjugate_gradient, CgOptions},
    nedelec_3d::{
        apply_tangential_dirichlet_3d, assemble_maxwell_3d, maxwell_3d_errors, Nedelec3dDofHandler,
    },
};

const ALPHA: f64 = 1.0;

fn exact_e(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    [
        (pi * p.y).sin() + (pi * p.z).sin(),
        (pi * p.z).sin() + (pi * p.x).sin(),
        (pi * p.x).sin() + (pi * p.y).sin(),
    ]
}

fn exact_curl(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    [
        pi * ((pi * p.y).cos() - (pi * p.z).cos()),
        pi * ((pi * p.z).cos() - (pi * p.x).cos()),
        pi * ((pi * p.x).cos() - (pi * p.y).cos()),
    ]
}

fn rhs_f(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    let scale = pi * pi + ALPHA;
    let e = exact_e(p);
    [scale * e[0], scale * e[1], scale * e[2]]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== 3D Maxwell (ND0) on unit cube (alpha = {}) ===", ALPHA);

    for &n in &[2usize, 4usize] {
        let mesh = HexMesh::unit_cube(n)?;
        let dofs = Nedelec3dDofHandler::new(&mesh)?;
        let (a, rhs) = assemble_maxwell_3d(&mesh, &dofs, ALPHA, rhs_f)?;
        let (a_bc, rhs_bc) = apply_tangential_dirichlet_3d(&mesh, &dofs, &a, &rhs, exact_e)?;

        let (sol, report) = conjugate_gradient(
            &a_bc,
            &rhs_bc,
            CgOptions {
                max_iterations: (dofs.dof_count() * 10).max(2000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (l2_err, curl_err) = maxwell_3d_errors(&mesh, &dofs, &sol, exact_e, exact_curl)?;
        println!(
            "n={}: dofs={:3} iters={:3} res={:.2e} E_L2={:.4e} curl_L2={:.4e}",
            n,
            dofs.dof_count(),
            report.iterations,
            report.residual_norm,
            l2_err,
            curl_err
        );
    }

    Ok(())
}
