//! 2D Taylor-Hood (`Q2`-`Q1`) Stokes flow demonstration on `QuadMesh`.
//!
//! Solves the steady incompressible Stokes equations with a smooth,
//! divergence-free manufactured solution on `QuadMesh::unit_square(2)` and
//! `QuadMesh::unit_square(4)` using GMRES, printing velocity `L2`, velocity
//! `H1`-seminorm, and pressure `L2` errors.
//!
//! Usage: `cargo run --offline --example stokes_2d`
use dealii_rust::{
    base::Point2,
    quad::QuadMesh,
    stokes::{
        apply_stokes_dirichlet, assemble_stokes_2d, gmres, stokes_2d_errors, KrylovOptions,
        StokesDofHandler,
    },
};

fn exact_velocity(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [(pi * p.y).sin(), (pi * p.x).sin()]
}

fn exact_grad_u(p: Point2) -> [[f64; 2]; 2] {
    let pi = std::f64::consts::PI;
    [[0.0, pi * (pi * p.y).cos()], [pi * (pi * p.x).cos(), 0.0]]
}

fn exact_pressure(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).cos() * (pi * p.y).cos()
}

fn body_force(p: Point2, viscosity: f64) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    let pi2 = pi * pi;
    let sx = (pi * p.x).sin();
    let cx = (pi * p.x).cos();
    let sy = (pi * p.y).sin();
    let cy = (pi * p.y).cos();
    [
        viscosity * pi2 * sy - pi * sx * cy,
        viscosity * pi2 * sx - pi * cx * sy,
    ]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let viscosity = 1.0;
    println!(
        "=== 2D Taylor-Hood (Q2-Q1) Stokes on unit square (nu={:.2}) ===",
        viscosity
    );

    for n in [2usize, 4usize].iter().copied() {
        let mesh = QuadMesh::unit_square(n)?;
        let dofs = StokesDofHandler::new(&mesh)?;
        let (a, rhs) = assemble_stokes_2d(&mesh, &dofs, viscosity, |pt| body_force(pt, viscosity))?;
        let pin_point = dofs.pressure_dofs().dof_points()[0];
        let pin_value = exact_pressure(pin_point);
        let (a_bc, rhs_bc) = apply_stokes_dirichlet(&a, &rhs, &dofs, exact_velocity, pin_value)?;
        let (sol, report) = gmres(
            &a_bc,
            &rhs_bc,
            dofs.total_dofs(),
            KrylovOptions {
                max_iterations: (dofs.total_dofs() * 10).max(2000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (vel_l2, vel_h1, pres_l2) = stokes_2d_errors(
            &mesh,
            &dofs,
            &sol,
            exact_velocity,
            exact_grad_u,
            exact_pressure,
        )?;
        println!(
            "n={}: u_dofs={:3} p_dofs={:2} iters={:3} res={:.2e} vel_L2={:.4e} vel_H1={:.4e} p_L2={:.4e}",
            n,
            dofs.n_velocity_dofs(),
            dofs.n_pressure_dofs(),
            report.iterations,
            report.residual_norm,
            vel_l2,
            vel_h1,
            pres_l2
        );
    }

    Ok(())
}
