use dealii_rust::base::Point3;
use dealii_rust::block_lac::BlockCsrMatrix;
use dealii_rust::direct_solver::SkylineCholesky;
use dealii_rust::elliptic_hex::assemble_poisson_homogeneous;
use dealii_rust::high_order::QuadDofHandler;
use dealii_rust::lac::{CooBuilder, CsrMatrix, JacobiPreconditioner};
use dealii_rust::matrix_free::MatrixFreeLaplaceQuad;
use dealii_rust::multigrid_3d::{GeometricMultigrid3d, Multigrid3dConfig};
use dealii_rust::quad::QuadMesh;
use dealii_rust::v2::lac::{
    BlockDiagonalPreconditioner, BlockVector, IdentityPreconditioner, LinearOperator,
    SolverControl, VectorSpace, solve_bicgstab, solve_cg, solve_gmres,
};

fn dense_csr(rows: &[&[f64]]) -> CsrMatrix {
    let n = rows.len();
    let m = rows.first().map_or(0, |r| r.len());
    let mut coo = CooBuilder::new(n, m);
    for (i, row) in rows.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            if val != 0.0 {
                coo.add(i, j, val).unwrap();
            }
        }
    }
    coo.into_csr().unwrap()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn poisson_3d_source(p: Point3) -> f64 {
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

#[test]
fn generic_cg_works_with_csr_matrix_free_cholesky_and_multigrid() {
    let control = SolverControl {
        max_iters: 2000,
        tol: 1e-10,
    };

    // 1. SPD CsrMatrix with Identity, Jacobi, and SkylineCholesky preconditioners.
    let n = 12usize;
    let mut coo = CooBuilder::new(n, n);
    for i in 0..n {
        let diag = 4.0 + 0.5 * (i as f64);
        coo.add(i, i, diag).unwrap();
        if i + 1 < n {
            coo.add(i, i + 1, -1.0).unwrap();
            coo.add(i + 1, i, -1.0).unwrap();
        }
    }
    let a = coo.into_csr().unwrap();
    let x_exact: Vec<f64> = (0..n).map(|i| ((i + 1) as f64) * 0.25).collect();
    let mut b = vec![0.0; n];
    a.vmult(&mut b, &x_exact).unwrap();

    let mut x_id = vec![0.0; n];
    let res_id = solve_cg(&a, &b, &mut x_id, &IdentityPreconditioner, control).unwrap();
    assert!(res_id.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_id, &x_exact) < 1e-9);

    let jacobi = JacobiPreconditioner::new(&a).unwrap();
    let mut x_jac = vec![0.0; n];
    let res_jac = solve_cg(&a, &b, &mut x_jac, &jacobi, control).unwrap();
    assert!(res_jac.residual_norm <= control.tol);
    assert!(res_jac.iterations <= res_id.iterations);
    assert!(max_abs_diff(&x_jac, &x_exact) < 1e-9);

    let chol = SkylineCholesky::factorize(&a).unwrap();
    let mut x_chol = vec![0.0; n];
    let res_chol = solve_cg(&a, &b, &mut x_chol, &chol, control).unwrap();
    assert_eq!(res_chol.iterations, 1);
    assert!(res_chol.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_chol, &x_exact) < 1e-11);

    // 2. CsrMatrix + GeometricMultigrid3d: mesh-independent iteration count.
    let mut mg_iters = Vec::new();
    for &levels in &[2usize, 3usize] {
        let mg = GeometricMultigrid3d::new_poisson_unit_cube(levels, Multigrid3dConfig::default())
            .unwrap();
        let (a_3d, rhs_3d) =
            assemble_poisson_homogeneous(mg.fine_mesh(), poisson_3d_source).unwrap();
        let mut x_mg = vec![0.0; a_3d.dim()];
        let res_mg = solve_cg(&a_3d, &rhs_3d, &mut x_mg, &mg, control).unwrap();
        assert!(res_mg.residual_norm <= control.tol);
        assert!(
            res_mg.iterations <= 12,
            "3D MG-PCG at levels={levels} took {} iterations (expected <= 12)",
            res_mg.iterations
        );
        mg_iters.push(res_mg.iterations);

        if levels == 3 {
            let mut x_unprec = vec![0.0; a_3d.dim()];
            let res_unprec = solve_cg(
                &a_3d,
                &rhs_3d,
                &mut x_unprec,
                &IdentityPreconditioner,
                control,
            )
            .unwrap();
            assert!(
                res_mg.iterations < res_unprec.iterations,
                "3D MG-PCG ({}) should take fewer iterations than unpreconditioned CG ({})",
                res_mg.iterations,
                res_unprec.iterations
            );
            assert!(max_abs_diff(&x_mg, &x_unprec) < 1e-8);
        }
    }
    assert!(
        mg_iters[0].abs_diff(mg_iters[1]) <= 3,
        "MG-PCG iteration count should be mesh-independent: {:?}",
        mg_iters
    );

    // 3. MatrixFreeLaplaceQuad + IdentityPreconditioner.
    let mesh = QuadMesh::unit_square(2).unwrap();
    let dofs = QuadDofHandler::new(&mesh, 2).unwrap();
    let mf = MatrixFreeLaplaceQuad::new(&mesh, &dofs).unwrap();
    let n_mf = mf.dim();
    let mut x_mf_exact: Vec<f64> = (0..n_mf).map(|i| ((i + 1) as f64 * 0.7).sin()).collect();
    let mean = x_mf_exact.iter().sum::<f64>() / (n_mf as f64);
    for v in &mut x_mf_exact {
        *v -= mean;
    }
    let mut b_mf = vec![0.0; n_mf];
    mf.vmult(&mut b_mf, &x_mf_exact).unwrap();

    let mut x_mf = vec![0.0; n_mf];
    let res_mf = solve_cg(&mf, &b_mf, &mut x_mf, &IdentityPreconditioner, control).unwrap();
    assert!(res_mf.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_mf, &x_mf_exact) < 1e-8);
}

#[test]
fn generic_gmres_and_bicgstab_solve_nonsymmetric_and_block_systems() {
    let control = SolverControl {
        max_iters: 500,
        tol: 1e-10,
    };

    // 1. Non-symmetric diagonally dominant CsrMatrix (convection-diffusion style).
    let n = 8usize;
    let mut coo = CooBuilder::new(n, n);
    for i in 0..n {
        coo.add(i, i, 4.0).unwrap();
        if i > 0 {
            coo.add(i, i - 1, -1.5).unwrap();
        }
        if i + 1 < n {
            coo.add(i, i + 1, -0.5).unwrap();
        }
    }
    coo.add(0, n - 1, 0.25).unwrap();
    coo.add(n - 1, 0, -0.25).unwrap();
    let a = coo.into_csr().unwrap();
    let jacobi = JacobiPreconditioner::new(&a).unwrap();

    let x_exact: Vec<f64> = (0..n).map(|i| 1.0 + 0.3 * (i as f64)).collect();
    let mut b = vec![0.0; n];
    a.vmult(&mut b, &x_exact).unwrap();

    let mut x_gmres = vec![0.0; n];
    let res_gmres = solve_gmres(&a, &b, &mut x_gmres, &IdentityPreconditioner, 4, control).unwrap();
    assert!(res_gmres.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_gmres, &x_exact) < 1e-9);

    let mut x_gmres_jac = vec![0.0; n];
    let res_gmres_jac = solve_gmres(&a, &b, &mut x_gmres_jac, &jacobi, 4, control).unwrap();
    assert!(res_gmres_jac.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_gmres_jac, &x_exact) < 1e-9);

    let mut x_bicg = vec![0.0; n];
    let res_bicg = solve_bicgstab(&a, &b, &mut x_bicg, &IdentityPreconditioner, control).unwrap();
    assert!(res_bicg.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_bicg, &x_exact) < 1e-9);

    let mut x_bicg_jac = vec![0.0; n];
    let res_bicg_jac = solve_bicgstab(&a, &b, &mut x_bicg_jac, &jacobi, control).unwrap();
    assert!(res_bicg_jac.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_bicg_jac, &x_exact) < 1e-9);

    // 2. Non-symmetric 2x2 BlockCsrMatrix with BlockVector.
    let a00 = dense_csr(&[&[5.0, -1.0, 0.2], &[0.5, 4.5, -0.8], &[-0.3, 0.4, 6.0]]);
    let a01 = dense_csr(&[&[0.5, -0.2], &[0.1, 0.4], &[-0.3, 0.25]]);
    let a10 = dense_csr(&[&[-0.4, 0.2, 0.1], &[0.3, -0.5, 0.2]]);
    let a11 = dense_csr(&[&[4.0, -0.7], &[0.6, 3.5]]);

    let block_precond = BlockDiagonalPreconditioner::new(vec![
        JacobiPreconditioner::new(&a00).unwrap(),
        JacobiPreconditioner::new(&a11).unwrap(),
    ]);
    let block_mat = BlockCsrMatrix::new(
        vec![3, 2],
        vec![3, 2],
        vec![vec![Some(a00), Some(a01)], vec![Some(a10), Some(a11)]],
    )
    .unwrap();
    assert_eq!(block_mat.dim(), 5);

    let mut x_blk_exact = BlockVector::from_flat(&[1.0, -0.5, 2.0, 0.75, -1.25], &[3, 2]).unwrap();
    assert_eq!(x_blk_exact.num_blocks(), 2);
    assert_eq!(x_blk_exact.block(0), &[1.0, -0.5, 2.0]);
    assert_eq!(x_blk_exact.block(1), &[0.75, -1.25]);
    x_blk_exact.block_mut(1)[0] = 0.75;
    assert_eq!(
        x_blk_exact,
        BlockVector::new(vec![vec![1.0, -0.5, 2.0], vec![0.75, -1.25]])
    );
    assert_eq!(x_blk_exact.to_flat(), vec![1.0, -0.5, 2.0, 0.75, -1.25]);

    let mut b_blk = BlockVector::zeros(&[3, 2]);
    block_mat.vmult(&mut b_blk, &x_blk_exact).unwrap();

    let mut x_blk_gmres = b_blk.zero_like();
    let res_blk_gmres = solve_gmres(
        &block_mat,
        &b_blk,
        &mut x_blk_gmres,
        &IdentityPreconditioner,
        3,
        control,
    )
    .unwrap();
    assert!(res_blk_gmres.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_blk_gmres.to_flat(), &x_blk_exact.to_flat()) < 1e-9);

    let mut x_blk_precond = b_blk.zero_like();
    let res_blk_precond = solve_gmres(
        &block_mat,
        &b_blk,
        &mut x_blk_precond,
        &block_precond,
        3,
        control,
    )
    .unwrap();
    assert!(res_blk_precond.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_blk_precond.to_flat(), &x_blk_exact.to_flat()) < 1e-9);

    let mut x_blk_bicg = b_blk.zero_like();
    let res_blk_bicg = solve_bicgstab(
        &block_mat,
        &b_blk,
        &mut x_blk_bicg,
        &IdentityPreconditioner,
        control,
    )
    .unwrap();
    assert!(res_blk_bicg.residual_norm <= control.tol);
    assert!(max_abs_diff(&x_blk_bicg.to_flat(), &x_blk_exact.to_flat()) < 1e-9);
}

#[test]
fn generic_solvers_reject_invalid_inputs() {
    let a = dense_csr(&[&[4.0, -1.0], &[-1.0, 4.0]]);
    let b = vec![1.0, 2.0];

    // Bad tolerance values.
    for &bad_tol in &[-1e-6, 0.0, f64::NAN, f64::INFINITY] {
        let ctrl = SolverControl {
            max_iters: 100,
            tol: bad_tol,
        };
        let mut x = vec![0.0; 2];
        assert!(solve_cg(&a, &b, &mut x, &IdentityPreconditioner, ctrl).is_err());
        assert!(solve_gmres(&a, &b, &mut x, &IdentityPreconditioner, 2, ctrl).is_err());
        assert!(solve_bicgstab(&a, &b, &mut x, &IdentityPreconditioner, ctrl).is_err());
    }

    // max_iters == 0.
    let zero_iters = SolverControl {
        max_iters: 0,
        tol: 1e-10,
    };
    let mut x = vec![0.0; 2];
    assert!(solve_cg(&a, &b, &mut x, &IdentityPreconditioner, zero_iters).is_err());
    assert!(solve_gmres(&a, &b, &mut x, &IdentityPreconditioner, 2, zero_iters).is_err());
    assert!(solve_bicgstab(&a, &b, &mut x, &IdentityPreconditioner, zero_iters).is_err());

    // GMRES restart == 0.
    let valid_ctrl = SolverControl::default();
    assert!(solve_gmres(&a, &b, &mut x, &IdentityPreconditioner, 0, valid_ctrl).is_err());

    // Dimension mismatches (RHS length, X length, rectangular CSR matrix, BlockVector).
    let bad_b = vec![1.0, 2.0, 3.0];
    assert!(solve_cg(&a, &bad_b, &mut x, &IdentityPreconditioner, valid_ctrl).is_err());
    assert!(solve_gmres(&a, &bad_b, &mut x, &IdentityPreconditioner, 2, valid_ctrl).is_err());
    assert!(solve_bicgstab(&a, &bad_b, &mut x, &IdentityPreconditioner, valid_ctrl).is_err());

    let mut bad_x = vec![0.0; 3];
    assert!(solve_cg(&a, &b, &mut bad_x, &IdentityPreconditioner, valid_ctrl).is_err());
    assert!(solve_gmres(&a, &b, &mut bad_x, &IdentityPreconditioner, 2, valid_ctrl).is_err());
    assert!(solve_bicgstab(&a, &b, &mut bad_x, &IdentityPreconditioner, valid_ctrl).is_err());

    let rect = dense_csr(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]);
    assert!(solve_cg(&rect, &b, &mut x, &IdentityPreconditioner, valid_ctrl).is_err());
    assert!(solve_gmres(&rect, &b, &mut x, &IdentityPreconditioner, 2, valid_ctrl).is_err());
    assert!(solve_bicgstab(&rect, &b, &mut x, &IdentityPreconditioner, valid_ctrl).is_err());

    assert!(BlockVector::from_flat(&[1.0, 2.0], &[1, 2]).is_err());
    assert!(BlockVector::from_flat(&[1.0, 2.0], &[usize::MAX, 1]).is_err());

    // Non-finite RHS and non-finite initial guess.
    for &bad_val in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let nan_b = vec![bad_val, 1.0];
        let mut x_ok = vec![0.0; 2];
        assert!(solve_cg(&a, &nan_b, &mut x_ok, &IdentityPreconditioner, valid_ctrl).is_err());
        assert!(
            solve_gmres(
                &a,
                &nan_b,
                &mut x_ok,
                &IdentityPreconditioner,
                2,
                valid_ctrl
            )
            .is_err()
        );
        assert!(
            solve_bicgstab(&a, &nan_b, &mut x_ok, &IdentityPreconditioner, valid_ctrl).is_err()
        );

        let mut bad_init = vec![bad_val, 0.0];
        assert!(solve_cg(&a, &b, &mut bad_init, &IdentityPreconditioner, valid_ctrl).is_err());
        assert!(
            solve_gmres(
                &a,
                &b,
                &mut bad_init,
                &IdentityPreconditioner,
                2,
                valid_ctrl
            )
            .is_err()
        );
        assert!(
            solve_bicgstab(&a, &b, &mut bad_init, &IdentityPreconditioner, valid_ctrl).is_err()
        );
    }
}
