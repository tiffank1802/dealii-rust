//! Nonlinear cubic Poisson (Newton) and unsteady heat equation (`theta`-method)
//! demonstrations on 2D quadrilateral `Q_p` elements.
//!
//! Usage: `cargo run --offline --example nonlinear_and_heat_2d`
use dealii_rust::{
    algorithms::{
        solve_heat_quad_theta, solve_nonlinear_poisson_quad, NewtonOptions, ThetaOptions,
    },
    base::Point2,
    high_order::{quad_q_errors, QuadDofHandler},
    quad::QuadMesh,
};

fn sin_product(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin()
}

fn sin_product_grad(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [
        pi * (pi * p.x).cos() * (pi * p.y).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).cos(),
    ]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pi = std::f64::consts::PI;

    println!("=== Part 1: Nonlinear Poisson (-Delta u + 5 u^3 = f) with Q2 on unit_square(4) ===");
    let mesh_nl = QuadMesh::unit_square(4)?;
    let dofs_nl = QuadDofHandler::new(&mesh_nl, 2)?;
    let alpha = 5.0;
    let source_nl = |p: Point2| {
        let u = sin_product(p);
        2.0 * pi * pi * u + alpha * u * u * u
    };
    let (u_nl, report_nl) = solve_nonlinear_poisson_quad(
        &mesh_nl,
        2,
        alpha,
        source_nl,
        sin_product,
        NewtonOptions {
            max_iterations: 25,
            residual_tolerance: 1e-12,
            step_tolerance: 1e-12,
            max_line_search: 12,
        },
    )?;
    let (l2_nl, h1_nl) = quad_q_errors(&mesh_nl, &dofs_nl, &u_nl, sin_product, sin_product_grad)?;
    println!(
        "Newton converged in {} iterations: residual={:.4e}, L2={:.4e}, H1={:.4e}",
        report_nl.iterations, report_nl.residual_norm, l2_nl, h1_nl
    );

    println!(
        "\n=== Part 2: Unsteady Heat (u_t - Delta u = f, u = exp(-t) sin(pi x) sin(pi y)) ==="
    );
    let mesh_heat = QuadMesh::unit_square(8)?;
    let heat_degree = 4;
    let dofs_heat = QuadDofHandler::new(&mesh_heat, heat_degree)?;
    let final_time: f64 = 1.0;

    let initial = |p: Point2| sin_product(p);
    let source_heat = |p: Point2, t: f64| (2.0 * pi * pi - 1.0) * (-t).exp() * sin_product(p);
    let dirichlet_heat = |p: Point2, t: f64| (-t).exp() * sin_product(p);
    let exact_final = |p: Point2| (-final_time).exp() * sin_product(p);
    let exact_final_grad = |p: Point2| {
        let g = sin_product_grad(p);
        let scale = (-final_time).exp();
        [scale * g[0], scale * g[1]]
    };

    for (name, theta) in [("Backward Euler", 1.0), ("Crank-Nicolson", 0.5)] {
        let mut prev_l2: Option<f64> = None;
        println!("\n{} (theta = {:.1}):", name, theta);
        for (dt, num_steps) in [(0.1, 10usize), (0.05, 20usize)] {
            let (u_heat, report_heat) = solve_heat_quad_theta(
                &mesh_heat,
                heat_degree,
                ThetaOptions {
                    theta,
                    dt,
                    num_steps,
                },
                initial,
                source_heat,
                dirichlet_heat,
            )?;
            let (l2, _) = quad_q_errors(
                &mesh_heat,
                &dofs_heat,
                &u_heat,
                exact_final,
                exact_final_grad,
            )?;
            if let Some(prev) = prev_l2 {
                println!(
                    "  dt={:.2} steps={:2} t_final={:.2} cg_iters={:4} L2={:.4e} ratio={:.3}",
                    dt,
                    report_heat.steps,
                    report_heat.final_time,
                    report_heat.total_cg_iterations,
                    l2,
                    prev / l2
                );
            } else {
                println!(
                    "  dt={:.2} steps={:2} t_final={:.2} cg_iters={:4} L2={:.4e}",
                    dt,
                    report_heat.steps,
                    report_heat.final_time,
                    report_heat.total_cg_iterations,
                    l2
                );
            }
            prev_l2 = Some(l2);
        }
    }

    Ok(())
}
