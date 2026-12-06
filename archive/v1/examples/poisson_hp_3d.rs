//! Variable-order `hp` Poisson demonstration on a 3D `HexMesh`.
//!
//! Solves `-Δu = f` for `u = sin(pi x) sin(pi y) sin(pi z)` on `HexMesh::unit_cube(2)`,
//! comparing Uniform `Q1`, Mixed `hp` `Q1/Q2/Q3`, and Uniform `Q3` with exact `C^0`
//! edge and face conformity enforced via `AffineConstraints`.
//!
//! Usage: `cargo run --offline --example poisson_hp_3d`
use dealii_rust::{
    base::Point3,
    hex::HexMesh,
    hp_hex::{assemble_poisson_hp_hex, hp_hex_errors, HpHexDofHandler},
    lac::{conjugate_gradient, CgOptions},
};

fn exact(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin()
}

fn grad(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    [
        pi * (pi * p.x).cos() * (pi * p.y).sin() * (pi * p.z).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).cos() * (pi * p.z).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).cos(),
    ]
}

fn source(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    3.0 * pi * pi * exact(p)
}

fn solve_hp(
    mesh: &HexMesh,
    degrees: Vec<usize>,
) -> Result<(usize, usize, usize, f64, f64), Box<dyn std::error::Error>> {
    let dofs = HpHexDofHandler::new(mesh, degrees)?;
    let (a, b) = assemble_poisson_hp_hex(mesh, &dofs, source)?;
    let mut constraints = dofs.hp_constraints()?;
    for &bd in dofs.boundary_dofs() {
        constraints.add(bd, exact(dofs.dof_points()[bd]), &[])?;
    }
    let closed = constraints.close()?;
    let free_count = closed.free_dofs().len();
    let (a_red, b_red) = closed.condense(&a, &b)?;
    let (y, _) = conjugate_gradient(
        &a_red,
        &b_red,
        CgOptions {
            max_iterations: (a_red.rows() * 20).max(2000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )?;
    let u = closed.reconstruct(&y)?;
    let (l2, h1) = hp_hex_errors(mesh, &dofs, &u, exact, grad)?;
    Ok((dofs.dof_count(), free_count, dofs.hp_slave_count(), l2, h1))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mesh = HexMesh::unit_cube(2)?;
    let n_cells = mesh.cells().len();

    // Uniform Q1 baseline
    let (d1, f1, s1, l2_1, h1_1) = solve_hp(&mesh, vec![1; n_cells])?;
    println!(
        "Uniform Q1:        dofs={:4} free={:4} hp_slaves={:3} L2={:.4e} H1={:.4e}",
        d1, f1, s1, l2_1, h1_1
    );

    // Mixed hp Q1/Q2/Q3 graded by distance from (0.25, 0.25, 0.25)
    let mut mixed = Vec::with_capacity(n_cells);
    for cell in mesh.cells() {
        let cx = 0.125 * cell.iter().map(|v| mesh.vertices()[v.0].x).sum::<f64>();
        let cy = 0.125 * cell.iter().map(|v| mesh.vertices()[v.0].y).sum::<f64>();
        let cz = 0.125 * cell.iter().map(|v| mesh.vertices()[v.0].z).sum::<f64>();
        let dx = cx - 0.25;
        let dy = cy - 0.25;
        let dz = cz - 0.25;
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let deg = if dist < 0.55 {
            3
        } else if dist < 0.75 {
            2
        } else {
            1
        };
        mixed.push(deg);
    }
    let (dh, fh, sh, l2_h, h1_h) = solve_hp(&mesh, mixed)?;
    println!(
        "Mixed hp Q1/Q2/Q3: dofs={:4} free={:4} hp_slaves={:3} L2={:.4e} H1={:.4e}",
        dh, fh, sh, l2_h, h1_h
    );

    // Uniform Q3 reference
    let (d3, f3, s3, l2_3, h1_3) = solve_hp(&mesh, vec![3; n_cells])?;
    println!(
        "Uniform Q3:        dofs={:4} free={:4} hp_slaves={:3} L2={:.4e} H1={:.4e}",
        d3, f3, s3, l2_3, h1_3
    );

    Ok(())
}
