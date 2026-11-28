//! Compare unpreconditioned CG and geometric multigrid-PCG on 2D Q1 Poisson.
use dealii_rust::{
    base::Point2,
    lac::{conjugate_gradient, CgOptions},
    multigrid::QuadMultigridHierarchy,
    quad,
};
use std::f64::consts::PI;

fn exact(p: Point2) -> f64 {
    (PI * p.x).sin() * (PI * p.y).sin()
}

fn gradient(p: Point2) -> [f64; 2] {
    [
        PI * (PI * p.x).cos() * (PI * p.y).sin(),
        PI * (PI * p.x).sin() * (PI * p.y).cos(),
    ]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base_n = 2;
    let options = CgOptions::default();

    for num_levels in [3, 4, 5] {
        let n = base_n << (num_levels - 1);
        let hierarchy = QuadMultigridHierarchy::new(base_n, num_levels)?;
        let mesh = hierarchy.finest_mesh();
        let (matrix, rhs) = quad::assemble_poisson(mesh, |p| 2.0 * PI * PI * exact(p))?;
        let constraints: Vec<(usize, f64)> = mesh
            .boundary_vertices()
            .iter()
            .map(|v| (v.0, 0.0))
            .collect();
        let (matrix, rhs) = matrix.with_dirichlet(&rhs, &constraints)?;

        let (cg_sol, cg_report) = conjugate_gradient(&matrix, &rhs, options)?;
        let (mg_sol, mg_report) = hierarchy.solve_pcg(&rhs, options)?;
        let (cg_l2, _) = quad::errors(mesh, &cg_sol, exact, gradient)?;
        let (mg_l2, mg_h1) = quad::errors(mesh, &mg_sol, exact, gradient)?;
        let max_diff = cg_sol
            .iter()
            .zip(&mg_sol)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));

        println!(
            "n={} levels={} vertices={} cells={} CG_iters={} MG_PCG_iters={} CG_L2={:.3e} MG_L2={:.3e} MG_H1={:.3e} max_diff={:.3e}",
            n,
            num_levels,
            mesh.vertices().len(),
            mesh.cells().len(),
            cg_report.iterations,
            mg_report.iterations,
            cg_l2,
            mg_l2,
            mg_h1,
            max_diff
        );
    }

    Ok(())
}
