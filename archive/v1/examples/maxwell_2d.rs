//! 2D lowest-order `H(curl)` Nédélec (`ND0`) Maxwell curl-curl demonstration on `Mesh2`.
//!
//! Solves `curl (curl E) + kappa E = J` on the unit square with tangential
//! boundary condition `E . t = g_t` on `dOmega` for the manufactured solution
//! `E(x, y) = (sin(pi y), sin(pi x))`, `curl E = pi * (cos(pi x) - cos(pi y))`,
//! and `kappa = 1.0` on `Mesh2::unit_square(n)` for `n = 2, 4, 8` using
//! conjugate gradients, reporting `E` L2 error and `curl E` L2 error.
//!
//! Usage: `cargo run --offline --example maxwell_2d`
use dealii_rust::{
    base::Point2,
    grid::Mesh2,
    lac::{conjugate_gradient, CgOptions},
    nedelec::{
        assemble_maxwell_nd0, interpolate_tangential_boundary, nd0_errors, Nedelec0DofHandler,
    },
};

const KAPPA: f64 = 1.0;

fn exact_e(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [(pi * p.y).sin(), (pi * p.x).sin()]
}

fn exact_curl(p: Point2) -> f64 {
    let pi = std::f64::consts::PI;
    pi * ((pi * p.x).cos() - (pi * p.y).cos())
}

fn rhs_j(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    let scale = pi * pi + KAPPA;
    [scale * (pi * p.y).sin(), scale * (pi * p.x).sin()]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "=== 2D Maxwell (ND0) on unit square (kappa = {}) ===",
        KAPPA
    );

    for n in [2usize, 4usize, 8usize].iter().copied() {
        let mesh = Mesh2::unit_square(n)?;
        let dofs = Nedelec0DofHandler::new(&mesh)?;
        let (a, rhs) = assemble_maxwell_nd0(&mesh, &dofs, KAPPA, rhs_j)?;
        let bc = interpolate_tangential_boundary(&mesh, &dofs, exact_e)?;
        let (a_bc, rhs_bc) = a.with_dirichlet(&rhs, &bc)?;

        let (sol, report) = conjugate_gradient(
            &a_bc,
            &rhs_bc,
            CgOptions {
                max_iterations: (dofs.n_dofs() * 10).max(2000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (l2_err, curl_err) = nd0_errors(&mesh, &dofs, &sol, exact_e, exact_curl)?;
        println!(
            "n={}: dofs={:3} iters={:3} res={:.2e} E_L2={:.4e} curl_L2={:.4e}",
            n,
            dofs.n_dofs(),
            report.iterations,
            report.residual_norm,
            l2_err,
            curl_err
        );
    }

    Ok(())
}
