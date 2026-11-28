//! Compare unpreconditioned CG, Jacobi-PCG, and 3D geometric multigrid-PCG
//! on 3D Q1 Poisson on `HexMesh::unit_cube(4)` and `HexMesh::unit_cube(8)`.

use dealii_rust::{
    base::Point3,
    elliptic_hex::assemble_poisson_homogeneous,
    grid::CellId,
    hex::{self, HexMesh},
    lac::{conjugate_gradient, conjugate_gradient_jacobi, CgOptions, JacobiPreconditioner},
    multigrid_3d::{GeometricMultigrid3d, Multigrid3dConfig},
    quadrature::hex_degree_5,
};

fn exact(p: Point3) -> f64 {
    let bx = p.x * (1.0 - p.x);
    let by = p.y * (1.0 - p.y);
    let bz = p.z * (1.0 - p.z);
    bx * by * bz * (1.0 + p.x + 2.0 * p.y + 3.0 * p.z)
}

fn source(p: Point3) -> f64 {
    let bx = p.x * (1.0 - p.x);
    let by = p.y * (1.0 - p.y);
    let bz = p.z * (1.0 - p.z);
    let dbx = 1.0 - 2.0 * p.x;
    let dby = 1.0 - 2.0 * p.y;
    let dbz = 1.0 - 2.0 * p.z;
    let w = 1.0 + p.x + 2.0 * p.y + 3.0 * p.z;
    let u_xx = by * bz * (-2.0 * w + 2.0 * dbx);
    let u_yy = bx * bz * (-2.0 * w + 4.0 * dby);
    let u_zz = bx * by * (-2.0 * w + 6.0 * dbz);
    -(u_xx + u_yy + u_zz)
}

fn l2_error_hex<F>(
    mesh: &HexMesh,
    solution: &[f64],
    exact_fn: F,
) -> Result<f64, Box<dyn std::error::Error>>
where
    F: Fn(Point3) -> f64,
{
    let mut l2_sq = 0.0;
    for (cell_idx, cell) in mesh.cells().iter().enumerate() {
        let hex = mesh.hex(CellId(cell_idx))?;
        for q in hex_degree_5().iter() {
            let p = hex.map(q.point)?;
            let det = hex.determinant(q.point)?;
            let shape = hex::shape_values(q.point);
            let mut uh = 0.0;
            for i in 0..8 {
                uh += shape[i] * solution[cell[i].0];
            }
            let diff = uh - exact_fn(p);
            l2_sq += diff * diff * q.weight * det;
        }
    }
    Ok(l2_sq.sqrt())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = CgOptions::default();
    let config = Multigrid3dConfig::default();

    for &(levels, n) in &[(2usize, 4usize), (3usize, 8usize)] {
        let mg = GeometricMultigrid3d::new_poisson_unit_cube(levels, config)?;
        let mesh = mg.fine_mesh();
        let (matrix, rhs) = assemble_poisson_homogeneous(mesh, source)?;

        let (cg_sol, cg_report) = conjugate_gradient(&matrix, &rhs, options)?;
        let jacobi = JacobiPreconditioner::new(&matrix)?;
        let (jac_sol, jac_report) = conjugate_gradient_jacobi(&matrix, &rhs, &jacobi, options)?;
        let (mg_sol, mg_report) = mg.solve_pcg(&rhs, options)?;

        let cg_l2 = l2_error_hex(mesh, &cg_sol, exact)?;
        let jac_l2 = l2_error_hex(mesh, &jac_sol, exact)?;
        let mg_l2 = l2_error_hex(mesh, &mg_sol, exact)?;

        println!(
            "n={} levels={} dofs={} cells={} | CG: iters={} L2={:.3e} | Jacobi-PCG: iters={} L2={:.3e} | MG-PCG: iters={} L2={:.3e}",
            n,
            mg.levels(),
            matrix.rows(),
            mesh.cells().len(),
            cg_report.iterations,
            cg_l2,
            jac_report.iterations,
            jac_l2,
            mg_report.iterations,
            mg_l2
        );
    }

    Ok(())
}
