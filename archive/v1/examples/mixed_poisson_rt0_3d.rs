//! 3D lowest-order Raviart-Thomas (`RT0`–`DG0`) mixed Poisson demonstration on `HexMesh`.
//!
//! Solves `u + grad p = 0`, `div u = f` on the unit cube with natural pressure
//! boundary condition `p = g` on `dOmega` for the manufactured solution
//! `p(x, y, z) = sin(pi x) sin(pi y) sin(pi z)` on `HexMesh::unit_cube(n)` for
//! `n = 2, 4` using direct LU factorization ([`lu_solve`]), reporting DoF
//! counts, `u` L2 error, `p` L2 error, and the maximum cellwise mass-conservation
//! residual `|int_K (div u - f)|`.
//!
//! Usage: `cargo run --offline --example mixed_poisson_rt0_3d`
use dealii_rust::{
    base::Point3,
    direct_solver::lu_solve,
    grid::CellId,
    hex::HexMesh,
    high_order::gauss_legendre_1d,
    raviart_thomas_3d::{assemble_mixed_poisson_3d, mixed_poisson_3d_errors, Rt0HexDofHandler},
};

fn exact_p(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin()
}

fn exact_u(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    [
        -pi * (pi * p.x).cos() * (pi * p.y).sin() * (pi * p.z).sin(),
        -pi * (pi * p.x).sin() * (pi * p.y).cos() * (pi * p.z).sin(),
        -pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).cos(),
    ]
}

fn source_f(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    3.0 * pi * pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin()
}

fn max_cellwise_conservation_residual(
    mesh: &HexMesh,
    dofs: &Rt0HexDofHandler,
    sol: &[f64],
) -> Result<f64, Box<dyn std::error::Error>> {
    let q1d = gauss_legendre_1d(3)?;
    let mut max_err = 0.0_f64;

    for cell_idx in 0..mesh.cells().len() {
        let hex = mesh.hex(CellId(cell_idx))?;
        let mut f_int = 0.0;
        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3 {
                        x: qx.point,
                        y: qy.point,
                        z: qz.point,
                    };
                    let det = hex.determinant(ref_pt)?;
                    let phys_pt = hex.map(ref_pt)?;
                    f_int += det * qx.weight * qy.weight * qz.weight * source_f(phys_pt);
                }
            }
        }
        let div_int = dofs.cell_net_flux(cell_idx, sol)?;
        max_err = max_err.max((div_int - f_int).abs());
    }
    Ok(max_err)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== 3D Mixed Poisson (RT0-DG0) on unit cube ===");

    for &n in &[2usize, 4usize] {
        let mesh = HexMesh::unit_cube(n)?;
        let dofs = Rt0HexDofHandler::new(&mesh)?;
        let (a, rhs) = assemble_mixed_poisson_3d(&mesh, &dofs, source_f, exact_p)?;
        let sol = lu_solve(&a, &rhs)?;
        let (u_l2, p_l2) = mixed_poisson_3d_errors(&mesh, &dofs, &sol, exact_u, exact_p)?;
        let mass_err = max_cellwise_conservation_residual(&mesh, &dofs, &sol)?;
        println!(
            "n={}: u_dofs={:3} p_dofs={:3} total_dofs={:3} u_L2={:.4e} p_L2={:.4e} mass_err={:.2e}",
            n,
            dofs.velocity_dof_count(),
            dofs.pressure_dof_count(),
            dofs.total_dof_count(),
            u_l2,
            p_l2,
            mass_err
        );
    }

    Ok(())
}
