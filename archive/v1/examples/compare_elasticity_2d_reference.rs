//! Compare a deal.II 2D Q2 linear elasticity reference file against `dealii_rust::fe_system`.
#![forbid(unsafe_code)]

use dealii_rust::{
    base::Point2,
    fe_system::{
        assemble_elasticity_2d, elasticity_2d_errors, LameParameters, VectorQuadDofHandler,
    },
    lac::{conjugate_gradient, CgOptions, CsrMatrix},
    quad::QuadMesh,
};
use std::{env, error::Error, fs};

const TOLERANCE: f64 = 1e-10;

fn exact_displacement(p: Point2) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    [
        (pi * p.x).sin() * (pi * p.y).sin(),
        (pi * p.x).sin() * (pi * p.y).cos(),
    ]
}

fn exact_gradient(p: Point2) -> [[f64; 2]; 2] {
    let pi = std::f64::consts::PI;
    let sx = (pi * p.x).sin();
    let cx = (pi * p.x).cos();
    let sy = (pi * p.y).sin();
    let cy = (pi * p.y).cos();
    [[pi * cx * sy, pi * sx * cy], [pi * cx * cy, -pi * sx * sy]]
}

fn body_force(p: Point2, lame: LameParameters) -> [f64; 2] {
    let pi = std::f64::consts::PI;
    let pi2 = pi * pi;
    let sx = (pi * p.x).sin();
    let cx = (pi * p.x).cos();
    let sy = (pi * p.y).sin();
    let cy = (pi * p.y).cos();
    let a = lame.lambda + 3.0 * lame.mu;
    let b = lame.lambda + lame.mu;
    [pi2 * sy * (a * sx + b * cx), pi2 * cy * (a * sx - b * cx)]
}

fn matrix_trace_and_frobenius(a: &CsrMatrix) -> Result<(f64, f64), Box<dyn Error>> {
    let mut trace = 0.0_f64;
    let mut frob = 0.0_f64;
    for i in 0..a.rows() {
        trace += a.get(i, i)?;
        for j in 0..a.cols() {
            frob = frob.hypot(a.get(i, j)?);
        }
    }
    if !trace.is_finite() || !frob.is_finite() {
        return Err("nonfinite matrix trace or Frobenius norm".into());
    }
    Ok((trace, frob))
}

fn vector_l2_norm(v: &[f64]) -> Result<f64, Box<dyn Error>> {
    let norm = v.iter().fold(0.0_f64, |acc, &x| acc.hypot(x));
    if !norm.is_finite() {
        return Err("nonfinite vector norm".into());
    }
    Ok(norm)
}

fn center_displacement(dofs: &VectorQuadDofHandler, u: &[f64]) -> Result<[f64; 2], Box<dyn Error>> {
    let mut found = None;
    for (s, pt) in dofs.scalar_dofs().dof_points().iter().enumerate() {
        if (pt.x - 0.5).abs() < 1e-12 && (pt.y - 0.5).abs() < 1e-12 {
            if found.is_some() {
                return Err("duplicate support point at (0.5, 0.5)".into());
            }
            found = Some([u[2 * s], u[2 * s + 1]]);
        }
    }
    found.ok_or_else(|| "missing support point at (0.5, 0.5)".into())
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = env::args()
        .nth(1)
        .ok_or("usage: compare_elasticity_2d_reference <reference-file>")?;
    let text = fs::read_to_string(path)?;
    let numbers: Vec<f64> = text
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<_, _>>()?;
    if numbers.len() != 8 || numbers.iter().any(|x| !x.is_finite()) {
        return Err("expected 8 finite numbers".into());
    }

    let mesh = QuadMesh::unit_square(4)?;
    let lame = LameParameters::from_young_poisson(10.0, 0.3)?;
    let dofs = VectorQuadDofHandler::new(&mesh, 2, 2)?;
    let (a, b) = assemble_elasticity_2d(&mesh, &dofs, lame, |p| body_force(p, lame))?;

    let (stiffness_trace, stiffness_frobenius) = matrix_trace_and_frobenius(&a)?;
    let rhs_l2_norm = vector_l2_norm(&b)?;

    let dirichlet: Vec<(usize, f64)> = dofs
        .all_boundary_dofs()
        .into_iter()
        .map(|(gdof, comp)| {
            let pt = dofs.scalar_dofs().dof_points()[gdof / dofs.n_components()];
            (gdof, exact_displacement(pt)[comp])
        })
        .collect();
    let (a_bc, b_bc) = a.with_dirichlet(&b, &dirichlet)?;
    let (u, _) = conjugate_gradient(
        &a_bc,
        &b_bc,
        CgOptions {
            max_iterations: (dofs.dof_count() * 10).max(2000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )?;

    let (l2_error, h1_error) =
        elasticity_2d_errors(&mesh, &dofs, &u, exact_displacement, exact_gradient)?;
    let center = center_displacement(&dofs, &u)?;

    let actual = [
        dofs.dof_count() as f64,
        stiffness_trace,
        stiffness_frobenius,
        rhs_l2_norm,
        l2_error,
        h1_error,
        center[0],
        center[1],
    ];
    let diffs: Vec<f64> = actual
        .iter()
        .zip(numbers.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .collect();

    println!(
        "max_abs: n_dofs={:.3e} trace={:.3e} frobenius={:.3e} rhs_norm={:.3e} L2_error={:.3e} H1_error={:.3e} ux_center={:.3e} uy_center={:.3e}",
        diffs[0], diffs[1], diffs[2], diffs[3], diffs[4], diffs[5], diffs[6], diffs[7]
    );
    if diffs.iter().any(|&v| !v.is_finite() || v > TOLERANCE) {
        return Err("reference comparison exceeds 1e-10".into());
    }
    Ok(())
}
