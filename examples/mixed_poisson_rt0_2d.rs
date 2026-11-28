//! 2D lowest-order Raviart-Thomas (`RT0`–`DG0`) mixed Poisson demonstration on `Mesh2`.
//!
//! Solves `sigma + grad u = 0`, `div sigma = f` on the unit square with
//! Dirichlet boundary condition `u = g` on `dOmega` for the manufactured
//! solution `u(x, y) = sin(pi x) sin(pi y)` on `Mesh2::unit_square(n)` for
//! `n = 2, 4, 8` using restarted GMRES, reporting `u` L2 error, `sigma` L2
//! error, and the maximum cellwise flux conservation residual.
//!
//! Usage: `cargo run --offline --example mixed_poisson_rt0_2d`
use dealii_rust::{
    base::Point2,
    fe::AffineTriangle,
    grid::{CellId, Mesh2},
    quadrature::{line_degree_5, triangle_degree_5},
    raviart_thomas::{assemble_mixed_poisson_rt0, rt0_errors, Rt0DofHandler},
    stokes::{gmres, KrylovOptions},
};

fn exact_u(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin()
}

fn exact_sigma(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [
        -pi * (pi * p.x).cos() * (pi * p.y).sin(),
        -pi * (pi * p.x).sin() * (pi * p.y).cos(),
    ]
}

fn source_f(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    2.0 * pi * pi * (pi * p.x).sin() * (pi * p.y).sin()
}

fn max_cellwise_conservation_error(
    mesh: &Mesh2,
    dofs: &Rt0DofHandler,
    sol: &[f64],
) -> Result<f64, Box<dyn std::error::Error>> {
    let tri_quad = triangle_degree_5();
    let line_quad = line_degree_5();
    let mut max_err = 0.0_f64;

    for cell_idx in 0..mesh.cells().len() {
        let cell_id = CellId(cell_idx);
        let pts = mesh.cell_points(cell_id)?;
        let mapping = AffineTriangle::new(pts)?;
        let det = mapping.determinant();

        let mut rhs_int = 0.0;
        for q in &tri_quad {
            let x = mapping.map(q.point);
            rhs_int += det * q.weight * source_f(x);
        }

        let mut boundary_flux = 0.0;
        for e in 0..3 {
            let a = pts[(e + 1) % 3];
            let b = pts[(e + 2) % 3];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len = dx.hypot(dy);
            let normal = [dy / len, -dx / len];
            let mut edge_int = 0.0;
            for q in &line_quad {
                let x = Point2 {
                    x: a.x + q.point * dx,
                    y: a.y + q.point * dy,
                };
                let flux = dofs.eval_flux(mesh, cell_id, sol, x)?;
                edge_int += q.weight * (flux[0] * normal[0] + flux[1] * normal[1]);
            }
            boundary_flux += len * edge_int;
        }

        max_err = max_err.max((boundary_flux - rhs_int).abs());
    }
    Ok(max_err)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== 2D Mixed Poisson (RT0-DG0) on unit square ===");

    for n in [2usize, 4usize, 8usize].iter().copied() {
        let mesh = Mesh2::unit_square(n)?;
        let dofs = Rt0DofHandler::new(&mesh)?;
        let (a, rhs) = assemble_mixed_poisson_rt0(&mesh, &dofs, source_f, exact_u)?;
        let (sol, report) = gmres(
            &a,
            &rhs,
            dofs.total_dofs(),
            KrylovOptions {
                max_iterations: (dofs.total_dofs() * 10).max(2000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (u_l2, sigma_l2) = rt0_errors(&mesh, &dofs, &sol, exact_u, exact_sigma)?;
        let mass_err = max_cellwise_conservation_error(&mesh, &dofs, &sol)?;
        println!(
            "n={}: flux_dofs={:3} p_dofs={:3} iters={:3} res={:.2e} u_L2={:.4e} sigma_L2={:.4e} mass_err={:.2e}",
            n,
            dofs.n_flux_dofs(),
            dofs.n_pressure_dofs(),
            report.iterations,
            report.residual_norm,
            u_l2,
            sigma_l2,
            mass_err
        );
    }

    Ok(())
}
