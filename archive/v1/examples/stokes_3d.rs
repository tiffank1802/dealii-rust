//! 3D Taylor-Hood (`Q2`-`Q1`) Stokes flow demonstration on `HexMesh`.
//!
//! Solves the steady incompressible Stokes equations on `HexMesh::unit_cube(2)`
//! using block-triangular Schur-complement preconditioned GMRES for:
//! 1. An exact polynomial solution (`Q2` velocity, `Q1` pressure).
//! 2. A smooth divergence-free trigonometric velocity/pressure field.
//!
//! Usage: `cargo run --offline --example stokes_3d`
use dealii_rust::{
    base::Point3,
    hex::HexMesh,
    stokes_3d::{
        apply_stokes_dirichlet_3d, assemble_pressure_mass_3d, assemble_stokes_3d,
        solve_stokes_3d_schur, stokes_3d_errors, Stokes3dDofHandler,
    },
};

fn run_case<F, U, GU, P>(
    label: &str,
    mesh: &HexMesh,
    dofs: &Stokes3dDofHandler,
    viscosity: f64,
    body_force: F,
    exact_u: U,
    exact_grad_u: GU,
    exact_p: P,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: Fn(Point3) -> [f64; 3],
    U: Fn(Point3) -> [f64; 3],
    GU: Fn(Point3) -> [[f64; 3]; 3],
    P: Fn(Point3) -> f64,
{
    let (a, rhs) = assemble_stokes_3d(mesh, dofs, viscosity, body_force)?;
    let pin_point = dofs.pressure_dofs().dof_points()[0];
    let pin_value = exact_p(pin_point);
    let (a_bc, rhs_bc) = apply_stokes_dirichlet_3d(&a, &rhs, dofs, &exact_u, pin_value)?;
    let m_p = assemble_pressure_mass_3d(mesh, dofs)?;
    let (sol, iters, res) =
        solve_stokes_3d_schur(&a_bc, &rhs_bc, dofs, viscosity, &m_p, 1e-11, 200)?;
    let (vel_l2, vel_h1, pres_l2) =
        stokes_3d_errors(mesh, dofs, &sol, exact_u, exact_grad_u, exact_p)?;

    println!(
        "{}: u_dofs={} p_dofs={} total_dofs={} iters={:2} res={:.2e} vel_L2={:.4e} vel_H1={:.4e} pres_L2={:.4e}",
        label,
        dofs.velocity_dof_count(),
        dofs.pressure_dof_count(),
        dofs.total_dof_count(),
        iters,
        res,
        vel_l2,
        vel_h1,
        pres_l2
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = HexMesh::unit_cube(2)?;
    let dofs = Stokes3dDofHandler::new(&mesh)?;
    let viscosity = 1.25;

    println!(
        "=== 3D Taylor-Hood (Q2-Q1) Stokes on 2x2x2 unit cube (nu={:.2}) ===",
        viscosity
    );

    // Case 1: divergence-free quadratic velocity + linear pressure (exact in Q2-Q1).
    let quad_u = |p: Point3| -> [f64; 3] {
        [
            p.y * p.y + p.z * p.z,
            p.z * p.z + p.x * p.x,
            p.x * p.x + p.y * p.y,
        ]
    };
    let quad_grad_u = |p: Point3| -> [[f64; 3]; 3] {
        [
            [0.0, 2.0 * p.y, 2.0 * p.z],
            [2.0 * p.x, 0.0, 2.0 * p.z],
            [2.0 * p.x, 2.0 * p.y, 0.0],
        ]
    };
    let lin_p = |p: Point3| -> f64 { p.x + p.y - 2.0 * p.z };
    let quad_force = |_: Point3| -> [f64; 3] {
        [
            -4.0 * viscosity + 1.0,
            -4.0 * viscosity + 1.0,
            -4.0 * viscosity - 2.0,
        ]
    };
    run_case(
        "quadratic-linear",
        &mesh,
        &dofs,
        viscosity,
        quad_force,
        quad_u,
        quad_grad_u,
        lin_p,
    )?;

    // Case 2: smooth divergence-free 3D trigonometric field.
    let pi = std::f64::consts::PI;
    let trig_u = |p: Point3| -> [f64; 3] {
        [
            (pi * p.y).sin() * (pi * p.z).sin(),
            (pi * p.z).sin() * (pi * p.x).sin(),
            (pi * p.x).sin() * (pi * p.y).sin(),
        ]
    };
    let trig_grad_u = |p: Point3| -> [[f64; 3]; 3] {
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        let sz = (pi * p.z).sin();
        let cz = (pi * p.z).cos();
        [
            [0.0, pi * cy * sz, pi * sy * cz],
            [pi * sz * cx, 0.0, pi * cz * sx],
            [pi * cx * sy, pi * sx * cy, 0.0],
        ]
    };
    let trig_p = |p: Point3| -> f64 { (pi * p.x).cos() * (pi * p.y).cos() * (pi * p.z).cos() };
    let trig_force = |p: Point3| -> [f64; 3] {
        let pi2 = pi * pi;
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        let sz = (pi * p.z).sin();
        let cz = (pi * p.z).cos();
        [
            2.0 * viscosity * pi2 * sy * sz - pi * sx * cy * cz,
            2.0 * viscosity * pi2 * sz * sx - pi * cx * sy * cz,
            2.0 * viscosity * pi2 * sx * sy - pi * cx * cy * sz,
        ]
    };
    run_case(
        "trig-smooth     ",
        &mesh,
        &dofs,
        viscosity,
        trig_force,
        trig_u,
        trig_grad_u,
        trig_p,
    )?;

    Ok(())
}
