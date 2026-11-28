//! Curved-boundary 3D Poisson solver demonstration (`MappingQ3d` and
//! `SphericalManifold3d` on a 1/8th spherical shell).
//!
//! Demonstrates:
//! 1. Volume convergence for `Q1`, `Q2`, and `Q3` isoparametric mappings on a
//!    coarse `2x2x2` (per cubed-sphere patch) octant shell `r in [1.0, 2.0]`.
//! 2. Isoparametric `Q1`, `Q2`, and `Q3` Poisson accuracy for the harmonic
//!    radial field `u(x, y, z) = 1 / r` (`-Delta u = 0`).
//!
//! Usage: `cargo run --offline --example poisson_curved_shell_3d`
use dealii_rust::{
    base::Point3,
    high_order::HexDofHandler,
    lac::{conjugate_gradient_jacobi, CgOptions, JacobiPreconditioner},
    mapping_q_3d::{
        apply_curved_dirichlet_3d, assemble_poisson_curved_3d, poisson_curved_3d_errors,
        spherical_octant_shell_hex_mesh, MappingQ3d, SphericalManifold3d,
    },
};
use std::f64::consts::PI;

const R_INNER: f64 = 1.0;
const R_OUTER: f64 = 2.0;

fn radius(p: Point3) -> f64 {
    (p.x * p.x + p.y * p.y + p.z * p.z).sqrt()
}

fn exact_u(p: Point3) -> f64 {
    1.0 / radius(p)
}

fn exact_grad(p: Point3) -> [f64; 3] {
    let r = radius(p);
    let inv_r3 = 1.0 / (r * r * r);
    [-p.x * inv_r3, -p.y * inv_r3, -p.z * inv_r3]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let exact_volume = (1.0 / 8.0) * (4.0 / 3.0) * PI * (R_OUTER.powi(3) - R_INNER.powi(3));
    let mesh = spherical_octant_shell_hex_mesh(R_INNER, R_OUTER, 2, 2)?;
    let manifold = SphericalManifold3d::new(Point3::new(0.0, 0.0, 0.0)?)?;

    println!(
        "=== Spherical octant shell (r in [{}, {}], {} hex cells, exact volume = {:.12}) ===",
        R_INNER,
        R_OUTER,
        mesh.cells().len(),
        exact_volume
    );

    for degree in 1..=3 {
        let mapping = MappingQ3d::new_from_manifold(&mesh, degree, &manifold)?;
        let vol = mapping.mesh_volume()?;
        let vol_err = (vol - exact_volume).abs();

        let dofs = HexDofHandler::new(&mesh, degree)?;
        let (matrix, rhs) = assemble_poisson_curved_3d(&mesh, &dofs, &mapping, |_| 0.0)?;
        let (matrix, rhs) = apply_curved_dirichlet_3d(&dofs, &mapping, &matrix, &rhs, exact_u)?;
        let jacobi = JacobiPreconditioner::new(&matrix)?;
        let (solution, report) = conjugate_gradient_jacobi(
            &matrix,
            &rhs,
            &jacobi,
            CgOptions {
                max_iterations: (dofs.dof_count() * 20).max(2000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )?;
        let (l2_err, h1_err) =
            poisson_curved_3d_errors(&mesh, &dofs, &mapping, &solution, exact_u, exact_grad)?;

        println!(
            "Q{} (dofs={:4}, iters={:4}): vol={:.12} (vol_err={:.4e}), L2={:.4e}, H1={:.4e}",
            degree,
            dofs.dof_count(),
            report.iterations,
            vol,
            vol_err,
            l2_err,
            h1_err
        );
    }

    Ok(())
}
