//! Contract and convergence tests for `stokes`: non-symmetric Krylov solvers
//! (`bicgstab`, `gmres`) and 2D Taylor-Hood (`Q2`-`Q1`) Stokes on `QuadMesh`.
use dealii_rust::{
    base::Point2,
    grid::VertexId,
    lac::{CooBuilder, CsrMatrix},
    quad::QuadMesh,
    stokes::{
        apply_stokes_dirichlet, assemble_stokes_2d, bicgstab, gmres, stokes_2d_errors,
        KrylovOptions, StokesDofHandler,
    },
};

fn dense_csr(rows: &[&[f64]]) -> CsrMatrix {
    let n = rows.len();
    let m = rows.first().map_or(0, |r| r.len());
    let mut builder = CooBuilder::new(n, m);
    for (i, row) in rows.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            if val != 0.0 {
                builder.add(i, j, val).unwrap();
            }
        }
    }
    builder.into_csr().unwrap()
}

fn assert_matrix_symmetric(a: &CsrMatrix, tol: f64) {
    assert_eq!(a.rows(), a.cols());
    for i in 0..a.rows() {
        for j in (i + 1)..a.cols() {
            let aij = a.get(i, j).unwrap();
            let aji = a.get(j, i).unwrap();
            assert!(
                (aij - aji).abs() <= tol,
                "matrix asymmetry at ({}, {}): {} vs {}",
                i,
                j,
                aij,
                aji
            );
        }
    }
}

fn solve_stokes_with_gmres<F, U>(
    mesh: &QuadMesh,
    viscosity: f64,
    body_force: F,
    exact_u: U,
    pressure_pin_value: f64,
) -> (StokesDofHandler, Vec<f64>)
where
    F: Fn(Point2) -> [f64; 2],
    U: Fn(Point2) -> [f64; 2],
{
    let dofs = StokesDofHandler::new(mesh).unwrap();
    let (a, rhs) = assemble_stokes_2d(mesh, &dofs, viscosity, body_force).unwrap();
    assert_matrix_symmetric(&a, 1e-13);

    let (a_bc, rhs_bc) =
        apply_stokes_dirichlet(&a, &rhs, &dofs, exact_u, pressure_pin_value).unwrap();
    assert_matrix_symmetric(&a_bc, 1e-13);

    let (sol, report) = gmres(
        &a_bc,
        &rhs_bc,
        dofs.total_dofs(),
        KrylovOptions {
            max_iterations: (dofs.total_dofs() * 10).max(2000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    assert!(
        report.residual_norm < 1e-11,
        "GMRES residual too large: {}",
        report.residual_norm
    );
    (dofs, sol)
}

#[test]
fn bicgstab_and_gmres_solve_nonsymmetric_and_reject_invalid_inputs() {
    // Genuinely non-symmetric matrix (A != A^T).
    let a = dense_csr(&[
        &[4.0, -1.0, 0.5, 0.0],
        &[1.5, 5.0, -1.0, 0.25],
        &[-0.5, 2.0, 6.0, -1.5],
        &[0.0, -0.5, 1.0, 3.5],
    ]);
    assert!((a.get(0, 1).unwrap() - a.get(1, 0).unwrap()).abs() > 1.0);

    let x_exact = [1.0, -2.0, 0.5, 3.0];
    let rhs = a.mul(&x_exact).unwrap();
    let opts = KrylovOptions {
        max_iterations: 200,
        relative_tolerance: 1e-13,
        absolute_tolerance: 1e-15,
    };

    let (x_bi, rep_bi) = bicgstab(&a, &rhs, opts).unwrap();
    assert!(rep_bi.residual_norm < 1e-11);
    for (got, exp) in x_bi.iter().zip(x_exact.iter()) {
        assert!((got - exp).abs() < 1e-11, "BiCGSTAB: {} != {}", got, exp);
    }

    // Exercise restarted GMRES(2) and full-subspace GMRES(10).
    for restart in [2usize, 10usize].iter().copied() {
        let (x_gm, rep_gm) = gmres(&a, &rhs, restart, opts).unwrap();
        assert!(rep_gm.residual_norm < 1e-11);
        for (got, exp) in x_gm.iter().zip(x_exact.iter()) {
            assert!(
                (got - exp).abs() < 1e-11,
                "GMRES({}): {} != {}",
                restart,
                got,
                exp
            );
        }
    }

    // Zero right-hand side converges in zero iterations.
    let (z_bi, zrep_bi) = bicgstab(&a, &[0.0; 4], opts).unwrap();
    assert_eq!(zrep_bi.iterations, 0);
    assert_eq!(z_bi, vec![0.0; 4]);
    let (z_gm, zrep_gm) = gmres(&a, &[0.0; 4], 2, opts).unwrap();
    assert_eq!(zrep_gm.iterations, 0);
    assert_eq!(z_gm, vec![0.0; 4]);

    // Skew-symmetric matrix: GMRES solves it while unpreconditioned BiCGSTAB hits
    // orthogonal breakdown (r_hat^T A r_0 == 0).
    let skew = dense_csr(&[&[0.0, 1.0], &[-1.0, 0.0]]);
    let (x_skew, _) = gmres(&skew, &[1.0, 0.0], 2, opts).unwrap();
    assert!(x_skew[0].abs() < 1e-11);
    assert!((x_skew[1] - 1.0).abs() < 1e-11);
    assert!(bicgstab(&skew, &[1.0, 0.0], opts).is_err());

    // Singular inconsistent system fails cleanly in both solvers.
    let singular = dense_csr(&[&[1.0, 0.0], &[0.0, 0.0]]);
    assert!(bicgstab(&singular, &[1.0, 1.0], opts).is_err());
    assert!(gmres(&singular, &[1.0, 1.0], 2, opts).is_err());

    // Invalid inputs: rectangular matrix, RHS mismatch, NaN/Inf, negative tol, zero restart, zero budget.
    let mut rect = CooBuilder::new(2, 3);
    rect.add(0, 0, 1.0).unwrap();
    let rect = rect.into_csr().unwrap();
    assert!(bicgstab(&rect, &[1.0, 0.0], opts).is_err());
    assert!(gmres(&rect, &[1.0, 0.0], 2, opts).is_err());

    assert!(bicgstab(&a, &[1.0, 2.0], opts).is_err());
    assert!(gmres(&a, &[1.0, 2.0], 2, opts).is_err());

    assert!(bicgstab(&a, &[1.0, f64::NAN, 0.0, 0.0], opts).is_err());
    assert!(gmres(&a, &[1.0, f64::INFINITY, 0.0, 0.0], 2, opts).is_err());

    let bad_rel = KrylovOptions {
        relative_tolerance: -1e-6,
        ..opts
    };
    let bad_abs = KrylovOptions {
        absolute_tolerance: f64::NAN,
        ..opts
    };
    assert!(bicgstab(&a, &rhs, bad_rel).is_err());
    assert!(gmres(&a, &rhs, 2, bad_rel).is_err());
    assert!(bicgstab(&a, &rhs, bad_abs).is_err());
    assert!(gmres(&a, &rhs, 2, bad_abs).is_err());

    assert!(gmres(&a, &rhs, 0, opts).is_err());
    assert!(gmres(&a, &[0.0; 4], 0, opts).is_err());

    let no_budget = KrylovOptions {
        max_iterations: 0,
        ..opts
    };
    assert!(bicgstab(&a, &rhs, no_budget).is_err());
    assert!(gmres(&a, &rhs, 2, no_budget).is_err());
}

#[test]
fn stokes_q2_q1_reproduces_quadratic_velocity_and_linear_pressure_exactly() {
    let mesh = QuadMesh::unit_square(2).unwrap();
    let viscosity = 1.3;

    // Divergence-free quadratic velocity u = (y^2, x^2), linear pressure p = x - y + 0.5.
    let exact_u = |p: Point2| -> [f64; 2] { [p.y * p.y, p.x * p.x] };
    let exact_grad_u = |p: Point2| -> [[f64; 2]; 2] { [[0.0, 2.0 * p.y], [2.0 * p.x, 0.0]] };
    let exact_p = |p: Point2| -> f64 { p.x - p.y + 0.5 };
    let body_force = |_: Point2| -> [f64; 2] { [-2.0 * viscosity + 1.0, -2.0 * viscosity - 1.0] };

    let dofs_preview = StokesDofHandler::new(&mesh).unwrap();
    let pin_val = exact_p(dofs_preview.pressure_dofs().dof_points()[0]);
    let (dofs, sol) = solve_stokes_with_gmres(&mesh, viscosity, body_force, exact_u, pin_val);

    let (vel_l2, vel_h1, pres_l2) =
        stokes_2d_errors(&mesh, &dofs, &sol, exact_u, exact_grad_u, exact_p).unwrap();
    assert!(
        vel_l2 < 1e-10,
        "Q2-Q1 must reproduce quadratic velocity in L2: {}",
        vel_l2
    );
    assert!(
        vel_h1 < 1e-9,
        "Q2-Q1 must reproduce quadratic velocity gradient in H1: {}",
        vel_h1
    );
    assert!(
        pres_l2 < 1e-10,
        "Q2-Q1 must reproduce linear pressure in L2: {}",
        pres_l2
    );
}

#[test]
fn stokes_q2_q1_converges_on_smooth_divergence_free_flow() {
    let viscosity = 1.0;
    let pi = std::f64::consts::PI;

    let exact_u = |p: Point2| -> [f64; 2] { [(pi * p.y).sin(), (pi * p.x).sin()] };
    let exact_grad_u = |p: Point2| -> [[f64; 2]; 2] {
        [[0.0, pi * (pi * p.y).cos()], [pi * (pi * p.x).cos(), 0.0]]
    };
    let exact_p = |p: Point2| -> f64 { (pi * p.x).cos() * (pi * p.y).cos() };
    let body_force = |p: Point2| -> [f64; 2] {
        let pi2 = pi * pi;
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        [
            viscosity * pi2 * sy - pi * sx * cy,
            viscosity * pi2 * sx - pi * cx * sy,
        ]
    };

    let solve_errors = |n: usize| -> (f64, f64, f64) {
        let mesh = QuadMesh::unit_square(n).unwrap();
        let dofs_preview = StokesDofHandler::new(&mesh).unwrap();
        let pin_val = exact_p(dofs_preview.pressure_dofs().dof_points()[0]);
        let (dofs, sol) = solve_stokes_with_gmres(&mesh, viscosity, body_force, exact_u, pin_val);
        stokes_2d_errors(&mesh, &dofs, &sol, exact_u, exact_grad_u, exact_p).unwrap()
    };

    let (u_l2_2, u_h1_2, p_l2_2) = solve_errors(2);
    let (u_l2_4, u_h1_4, p_l2_4) = solve_errors(4);

    let u_l2_ratio = u_l2_2 / u_l2_4;
    let u_h1_ratio = u_h1_2 / u_h1_4;
    let p_l2_ratio = p_l2_2 / p_l2_4;

    assert!(
        u_l2_ratio > 6.0,
        "velocity L2 ratio expected > 6x, got {} ({} -> {})",
        u_l2_ratio,
        u_l2_2,
        u_l2_4
    );
    assert!(
        u_h1_ratio > 3.5,
        "velocity H1 ratio expected > 3.5x, got {} ({} -> {})",
        u_h1_ratio,
        u_h1_2,
        u_h1_4
    );
    assert!(
        p_l2_ratio > 3.5,
        "pressure L2 ratio expected > 3.5x, got {} ({} -> {})",
        p_l2_ratio,
        p_l2_2,
        p_l2_4
    );
}

#[test]
fn stokes_rejects_nonpositive_viscosity() {
    let mesh = QuadMesh::unit_square(2).unwrap();
    let dofs = StokesDofHandler::new(&mesh).unwrap();

    for bad_nu in [
        0.0,
        -1.0,
        -1e-12,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ]
    .iter()
    .copied()
    {
        assert!(assemble_stokes_2d(&mesh, &dofs, bad_nu, |_| [0.0, 0.0]).is_err());
    }

    // Also verify mesh mismatch and nonfinite callback / solution rejections.
    let other_mesh = QuadMesh::unit_square(3).unwrap();
    assert!(assemble_stokes_2d(&other_mesh, &dofs, 1.0, |_| [0.0, 0.0]).is_err());
    assert!(assemble_stokes_2d(&mesh, &dofs, 1.0, |_| [f64::NAN, 0.0]).is_err());

    let (a, rhs) = assemble_stokes_2d(&mesh, &dofs, 1.0, |_| [0.0, 0.0]).unwrap();
    assert!(apply_stokes_dirichlet(&a, &rhs, &dofs, |_| [0.0, 0.0], f64::NAN).is_err());
    assert!(apply_stokes_dirichlet(&a, &rhs, &dofs, |_| [f64::INFINITY, 0.0], 0.0).is_err());
    assert!(apply_stokes_dirichlet(&a, &[0.0; 4], &dofs, |_| [0.0, 0.0], 0.0).is_err());

    let sol = vec![0.0; dofs.total_dofs()];
    assert!(stokes_2d_errors(
        &other_mesh,
        &dofs,
        &sol,
        |_| [0.0, 0.0],
        |_| [[0.0; 2]; 2],
        |_| 0.0
    )
    .is_err());
    assert!(stokes_2d_errors(
        &mesh,
        &dofs,
        &[0.0],
        |_| [0.0, 0.0],
        |_| [[0.0; 2]; 2],
        |_| 0.0
    )
    .is_err());
    assert!(stokes_2d_errors(
        &mesh,
        &dofs,
        &sol,
        |_| [0.0, 0.0],
        |_| [[0.0; 2]; 2],
        |_| f64::NAN
    )
    .is_err());
}

#[test]
fn stokes_dof_handler_and_distorted_mesh_linear_flow() {
    let p2 = |x: f64, y: f64| Point2::new(x, y).unwrap();
    let vertices = vec![
        p2(0.0, 0.0),
        p2(0.52, 0.0),
        p2(1.0, 0.0),
        p2(0.0, 0.48),
        p2(0.55, 0.44),
        p2(1.0, 0.53),
        p2(0.0, 1.0),
        p2(0.46, 1.0),
        p2(1.0, 1.0),
    ];
    let cells = vec![
        [VertexId(0), VertexId(1), VertexId(4), VertexId(3)],
        [VertexId(1), VertexId(2), VertexId(5), VertexId(4)],
        [VertexId(3), VertexId(4), VertexId(7), VertexId(6)],
        [VertexId(4), VertexId(5), VertexId(8), VertexId(7)],
    ];
    let mesh = QuadMesh::new(vertices, cells).unwrap();

    let dofs_check = StokesDofHandler::new(&mesh).unwrap();
    assert_eq!(dofs_check.n_velocity_dofs(), 50);
    assert_eq!(dofs_check.n_pressure_dofs(), 9);
    assert_eq!(dofs_check.total_dofs(), 59);
    assert_eq!(
        dofs_check.velocity_dofs().dof_count(),
        dofs_check.n_velocity_dofs()
    );
    assert_eq!(
        dofs_check.pressure_dofs().dof_count(),
        dofs_check.n_pressure_dofs()
    );

    // Divergence-free affine velocity u = (2y - x, 3x + y), constant pressure p = 2.5.
    let exact_u = |p: Point2| -> [f64; 2] { [2.0 * p.y - p.x, 3.0 * p.x + p.y] };
    let exact_grad_u = |_: Point2| -> [[f64; 2]; 2] { [[-1.0, 2.0], [3.0, 1.0]] };
    let exact_p = |_: Point2| -> f64 { 2.5 };

    let (dofs, sol) = solve_stokes_with_gmres(&mesh, 0.8, |_| [0.0, 0.0], exact_u, 2.5);
    let (vel_l2, vel_h1, pres_l2) =
        stokes_2d_errors(&mesh, &dofs, &sol, exact_u, exact_grad_u, exact_p).unwrap();
    assert!(vel_l2 < 1e-11, "distorted vel_L2={}", vel_l2);
    assert!(vel_h1 < 1e-10, "distorted vel_H1={}", vel_h1);
    assert!(pres_l2 < 1e-11, "distorted pres_L2={}", pres_l2);
}
