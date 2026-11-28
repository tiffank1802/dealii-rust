//! 2D standing wave equation `u_tt - Delta u = 0` on the unit square `[0, 1]^2`
//! solved with `Q2` finite elements and the energy-conserving average-acceleration
//! Newmark-beta integrator (`beta = 0.25, gamma = 0.5`).
//!
//! Initial conditions:
//! - `u(x, y, 0) = sin(pi x) sin(pi y)`
//! - `u_t(x, y, 0) = 0`
//! - `u = 0` on `dOmega`
//!
//! Exact analytical solution:
//! `u(x, y, t) = cos(sqrt(2) pi t) sin(pi x) sin(pi y)`.
//!
//! Usage: `cargo run --offline --example wave_newmark_2d`

use std::f64::consts::PI;

use dealii_rust::{
    base::Point2,
    eigensolver::assemble_mass_quad_high_order,
    high_order::{assemble_poisson_quad_q, quad_q_errors, QuadDofHandler},
    quad::QuadMesh,
    time_stepping::{newmark_wave_integrate, wave_energy, NewmarkConfig},
};

fn sin_mode(p: Point2) -> f64 {
    (PI * p.x).sin() * (PI * p.y).sin()
}

fn sin_mode_grad(p: Point2) -> [f64; 2] {
    [
        PI * (PI * p.x).cos() * (PI * p.y).sin(),
        PI * (PI * p.x).sin() * (PI * p.y).cos(),
    ]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = QuadMesh::unit_square(8)?;
    let dofs = QuadDofHandler::new(&mesh, 2)?;
    let n_dofs = dofs.dof_count();

    let (stiffness, _) = assemble_poisson_quad_q(&mesh, &dofs, |_| 0.0)?;
    let mass = assemble_mass_quad_high_order(&mesh, &dofs)?;

    let mut u0: Vec<f64> = dofs.dof_points().iter().copied().map(sin_mode).collect();
    for &d in dofs.boundary_dofs() {
        u0[d] = 0.0;
    }
    let v0 = vec![0.0; n_dofs];

    let e0 = wave_energy(&mass, &stiffness, &u0, &v0)?;
    let omega = std::f64::consts::SQRT_2 * PI;
    let t_end = 1.0;
    let n_steps = 200;
    let dt = t_end / (n_steps as f64);

    let state = newmark_wave_integrate(
        &mass,
        &stiffness,
        dofs.boundary_dofs(),
        NewmarkConfig::default(),
        0.0,
        t_end,
        n_steps,
        &u0,
        &v0,
        |_| Ok(vec![0.0; n_dofs]),
        |_, _| Ok(0.0),
    )?;

    let e_final = wave_energy(&mass, &stiffness, &state.u, &state.v)?;
    let energy_drift = (e_final - e0).abs();
    let rel_energy_drift = energy_drift / e0;

    let time_factor = (omega * t_end).cos();
    let exact_u = |p: Point2| time_factor * sin_mode(p);
    let exact_grad = |p: Point2| {
        let g = sin_mode_grad(p);
        [time_factor * g[0], time_factor * g[1]]
    };
    let (l2_err, h1_err) = quad_q_errors(&mesh, &dofs, &state.u, exact_u, exact_grad)?;

    println!(
        "2D Wave Equation (Q2 on unit_square(8), {} DoFs, dt={:.4}, {} steps)",
        n_dofs, dt, n_steps
    );
    println!("  Initial energy:   {:.15}", e0);
    println!("  Final energy:     {:.15}", e_final);
    println!(
        "  Energy drift:     {:.3e} (relative: {:.3e})",
        energy_drift, rel_energy_drift
    );
    println!("  Final L2 error:   {:.6e}", l2_err);
    println!("  Final H1 error:   {:.6e}", h1_err);

    Ok(())
}
