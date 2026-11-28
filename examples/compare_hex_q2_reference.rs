#![forbid(unsafe_code)]
//! Compare a deal.II 3D hexahedral Q2 Poisson reference file against
//! `dealii_rust::high_order`.

use dealii_rust::{
    base::Point3,
    hex::HexMesh,
    high_order::{assemble_poisson_hex_q, hex_q_errors, HexDofHandler},
    lac::{conjugate_gradient, CgOptions},
};
use std::{env, fs};

const TOLERANCE: f64 = 1e-10;

fn exact_3d(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin()
}

fn grad_3d(p: Point3) -> [f64; 3] {
    let pi = std::f64::consts::PI;
    [
        pi * (pi * p.x).cos() * (pi * p.y).sin() * (pi * p.z).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).cos() * (pi * p.z).sin(),
        pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).cos(),
    ]
}

fn source_3d(p: Point3) -> f64 {
    let pi = std::f64::consts::PI;
    3.0 * pi * pi * exact_3d(p)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args()
        .nth(1)
        .ok_or("usage: compare_hex_q2_reference <reference-file>")?;
    let text = fs::read_to_string(path)?;
    let numbers: Vec<f64> = text
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<_, _>>()?;
    if numbers.len() != 8 || numbers.iter().any(|x| !x.is_finite()) {
        return Err("expected 8 finite numbers".into());
    }

    let mesh = HexMesh::unit_cube(2)?;
    let dofs = HexDofHandler::new(&mesh, 2)?;
    let n_dofs = dofs.dof_count();
    let n_boundary_dofs = dofs.boundary_dofs().len();

    let (stiffness, rhs) = assemble_poisson_hex_q(&mesh, &dofs, source_3d)?;

    let mut stiffness_trace = 0.0_f64;
    let mut frob_sq = 0.0_f64;
    for i in 0..n_dofs {
        stiffness_trace += stiffness.get(i, i)?;
        for j in 0..n_dofs {
            let v = stiffness.get(i, j)?;
            frob_sq += v * v;
        }
    }
    let stiffness_frobenius = frob_sq.sqrt();
    let rhs_l2_norm = rhs.iter().map(|&v| v * v).sum::<f64>().sqrt();

    let dirichlet: Vec<(usize, f64)> = dofs.boundary_dofs().iter().map(|&d| (d, 0.0)).collect();
    let (a_bc, b_bc) = stiffness.with_dirichlet(&rhs, &dirichlet)?;
    let (u, _) = conjugate_gradient(
        &a_bc,
        &b_bc,
        CgOptions {
            max_iterations: (n_dofs * 10).max(1000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )?;

    let (l2_error, h1_seminorm_error) = hex_q_errors(&mesh, &dofs, &u, exact_3d, grad_3d)?;

    let center_dof = dofs
        .dof_points()
        .iter()
        .position(|p| {
            (p.x - 0.5).abs() < 1e-12 && (p.y - 0.5).abs() < 1e-12 && (p.z - 0.5).abs() < 1e-12
        })
        .ok_or("center DoF (0.5, 0.5, 0.5) not found")?;
    let u_center = u[center_dof];

    let diffs = [
        (n_dofs as f64 - numbers[0]).abs(),
        (n_boundary_dofs as f64 - numbers[1]).abs(),
        (stiffness_trace - numbers[2]).abs(),
        (stiffness_frobenius - numbers[3]).abs(),
        (rhs_l2_norm - numbers[4]).abs(),
        (l2_error - numbers[5]).abs(),
        (h1_seminorm_error - numbers[6]).abs(),
        (u_center - numbers[7]).abs(),
    ];

    println!(
        "max_abs: n_dofs={:.3e} n_boundary_dofs={:.3e} stiffness_trace={:.3e} stiffness_frobenius={:.3e} rhs_l2_norm={:.3e} L2_error={:.3e} H1_seminorm={:.3e} u_center={:.3e}",
        diffs[0], diffs[1], diffs[2], diffs[3], diffs[4], diffs[5], diffs[6], diffs[7]
    );

    if diffs.iter().any(|&d| !d.is_finite() || d > TOLERANCE) {
        return Err("reference comparison exceeds 1e-10".into());
    }
    Ok(())
}
