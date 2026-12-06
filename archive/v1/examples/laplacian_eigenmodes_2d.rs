//! 2D Dirichlet Laplacian eigenmodes on the unit square `[0, 1]^2` using `Q2`
//! finite elements and the generalized SPD eigensolver.
//!
//! Computes the first 6 eigenvalues of `-Delta u = lambda u` with homogeneous
//! Dirichlet boundary conditions on `QuadMesh::unit_square(8)` and compares
//! them against the analytical spectrum `pi^2 * (m^2 + n^2)`:
//! `2 pi^2, 5 pi^2, 5 pi^2, 8 pi^2, 10 pi^2, 10 pi^2`.
//!
//! Usage: `cargo run --offline --example laplacian_eigenmodes_2d`

use std::f64::consts::PI;

use dealii_rust::{
    eigensolver::{
        assemble_mass_quad_high_order, restrict_to_interior, solve_generalized_shift_invert,
        solve_generalized_smallest, EigenConfig,
    },
    high_order::{assemble_poisson_quad_q, QuadDofHandler},
    quad::QuadMesh,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = QuadMesh::unit_square(8)?;
    let dofs = QuadDofHandler::new(&mesh, 2)?;
    let (a_full, _) = assemble_poisson_quad_q(&mesh, &dofs, |_| 0.0)?;
    let m_full = assemble_mass_quad_high_order(&mesh, &dofs)?;
    let (a_int, m_int, interior_map) =
        restrict_to_interior(&a_full, &m_full, dofs.boundary_dofs())?;

    println!(
        "2D Dirichlet Laplacian Q2 eigenproblem on unit_square(8): {} total DoFs, {} interior DoFs",
        dofs.dof_count(),
        interior_map.len()
    );

    let config = EigenConfig {
        num_eigenvalues: 6,
        max_iters: 400,
        tol: 1e-11,
        subspace_size: Some(24),
    };
    let pairs = solve_generalized_smallest(&a_int, &m_int, &config)?;

    let pi2 = PI * PI;
    let exact = [
        ("1, 1", 2.0 * pi2),
        ("1, 2", 5.0 * pi2),
        ("2, 1", 5.0 * pi2),
        ("2, 2", 8.0 * pi2),
        ("1, 3", 10.0 * pi2),
        ("3, 1", 10.0 * pi2),
    ];

    println!(
        "{:>4}  {:>6}  {:>14}  {:>14}  {:>11}  {:>11}",
        "mode", "(m,n)", "computed", "exact", "rel_err", "residual"
    );
    for (idx, (pair, (label, lam_exact))) in pairs.iter().zip(exact.iter()).enumerate() {
        let rel_err = (pair.eigenvalue - lam_exact).abs() / lam_exact;
        println!(
            "{:>4}  ({:>4})  {:>14.8}  {:>14.8}  {:>11.3e}  {:>11.3e}",
            idx + 1,
            label,
            pair.eigenvalue,
            lam_exact,
            rel_err,
            pair.residual_norm
        );
    }

    // Also demonstrate shift-invert around 9 * pi^2 (captures 8 pi^2 and 10 pi^2).
    let shift = 9.0 * pi2;
    let si_config = EigenConfig {
        num_eigenvalues: 3,
        max_iters: 300,
        tol: 1e-11,
        subspace_size: Some(18),
    };
    let si_pairs = solve_generalized_shift_invert(&a_int, &m_int, shift, &si_config)?;
    println!(
        "\nShift-invert eigenmodes nearest to 9 * pi^2 ({:.6}):",
        shift
    );
    for (i, p) in si_pairs.iter().enumerate() {
        println!(
            "  mode {}: lambda = {:.8} (lambda / pi^2 = {:.6}), residual = {:.3e}",
            i + 1,
            p.eigenvalue,
            p.eigenvalue / pi2,
            p.residual_norm
        );
    }

    Ok(())
}
