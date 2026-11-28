//! Contract and performance tests for `block_lac`: `BlockVector`,
//! `BlockCsrMatrix`, right-preconditioned GMRES, and the Taylor-Hood Stokes
//! Schur-complement preconditioner.
use dealii_rust::{
    base::Point2,
    block_lac::{
        gmres_right_preconditioned, solve_stokes_schur_preconditioned, BlockCsrMatrix, BlockVector,
    },
    lac::{CooBuilder, CsrMatrix, JacobiPreconditioner},
    quad::QuadMesh,
    stokes::{
        apply_stokes_dirichlet, assemble_stokes_2d, gmres, stokes_2d_errors, KrylovOptions,
        StokesDofHandler,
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

#[test]
fn block_matrix_and_vector_operations_match_flat_csr() {
    let mut bv = BlockVector::zeros(&[2, 3]);
    assert_eq!(bv.n_blocks(), 2);
    assert_eq!(bv.total_len(), 5);
    assert_eq!(bv.norm(), 0.0);

    bv.block_mut(0).unwrap().copy_from_slice(&[1.5, -2.0]);
    bv.block_mut(1).unwrap().copy_from_slice(&[0.5, 3.0, -1.0]);
    assert_eq!(bv.block(0).unwrap(), &[1.5, -2.0]);
    assert_eq!(bv.block(1).unwrap(), &[0.5, 3.0, -1.0]);
    assert!(bv.block(2).is_err());
    assert!(bv.block_mut(2).is_err());

    let flat = bv.to_flat();
    assert_eq!(flat, vec![1.5, -2.0, 0.5, 3.0, -1.0]);
    let reconstructed = BlockVector::from_flat(&[2, 3], &flat).unwrap();
    assert_eq!(reconstructed, bv);
    assert_eq!(
        BlockVector::new(vec![vec![1.5, -2.0], vec![0.5, 3.0, -1.0]]),
        bv
    );

    let expected_norm = (1.5_f64 * 1.5 + 4.0 + 0.25 + 9.0 + 1.0).sqrt();
    assert!((bv.norm() - expected_norm).abs() < 1e-13);

    // BlockVector::from_flat validates total length and overflow.
    assert!(BlockVector::from_flat(&[2, 2], &flat).is_err());
    assert!(BlockVector::from_flat(&[usize::MAX, 1], &flat).is_err());

    // Build a 2x2 block matrix with one None (zero) off-diagonal block.
    let a00 = dense_csr(&[&[4.0, -1.0], &[0.5, 3.0]]);
    let a01 = dense_csr(&[&[1.0, 0.0, -2.0], &[0.0, 2.5, 1.0]]);
    let a11 = dense_csr(&[&[5.0, 1.0, 0.0], &[-1.0, 4.0, 0.5], &[0.0, -0.5, 2.0]]);

    let block_mat = BlockCsrMatrix::new(
        vec![2, 3],
        vec![2, 3],
        vec![vec![Some(a00), Some(a01)], vec![None, Some(a11)]],
    )
    .unwrap();
    assert_eq!(block_mat.n_block_rows(), 2);
    assert_eq!(block_mat.n_block_cols(), 2);
    assert_eq!(block_mat.row_sizes(), &[2, 3]);
    assert_eq!(block_mat.col_sizes(), &[2, 3]);
    assert!(block_mat.block(1, 0).unwrap().is_none());
    assert!(block_mat.block(0, 1).unwrap().is_some());
    assert!(block_mat.block(2, 0).is_err());

    let y_block = block_mat.mul(&bv).unwrap();
    let flat_csr = block_mat.to_flat_csr().unwrap();
    assert_eq!(flat_csr.rows(), 5);
    assert_eq!(flat_csr.cols(), 5);
    let y_flat = flat_csr.mul(&flat).unwrap();

    assert_eq!(y_block.total_len(), y_flat.len());
    for (got, exp) in y_block.to_flat().iter().zip(y_flat.iter()) {
        assert!((got - exp).abs() < 1e-13, "{} != {}", got, exp);
    }

    // Rectangular block matrix (2x3 blocks) with empty/None blocks also matches flat CSR.
    let b02 = dense_csr(&[&[2.0], &[-3.0]]);
    let b10 = dense_csr(&[&[1.0, 4.0]]);
    let rect_block = BlockCsrMatrix::new(
        vec![2, 1],
        vec![2, 0, 1],
        vec![vec![None, None, Some(b02)], vec![Some(b10), None, None]],
    )
    .unwrap();
    let x_rect = BlockVector::new(vec![vec![2.0, -1.0], vec![], vec![5.0]]);
    let yr_block = rect_block.mul(&x_rect).unwrap();
    let yr_flat = rect_block
        .to_flat_csr()
        .unwrap()
        .mul(&x_rect.to_flat())
        .unwrap();
    assert_eq!(yr_block.to_flat(), yr_flat);
}

#[test]
fn block_matrix_rejects_mismatched_dimensions() {
    let m2x2 = dense_csr(&[&[1.0, 0.0], &[0.0, 2.0]]);
    let m2x3 = dense_csr(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]);

    // Block grid row count mismatch.
    assert!(BlockCsrMatrix::new(vec![2, 2], vec![2], vec![vec![Some(m2x2.clone())]]).is_err());

    // Block grid column count mismatch.
    assert!(BlockCsrMatrix::new(vec![2], vec![2, 2], vec![vec![Some(m2x2.clone())]]).is_err());

    // Submatrix row dimension mismatch.
    assert!(BlockCsrMatrix::new(vec![3], vec![2], vec![vec![Some(m2x2.clone())]]).is_err());

    // Submatrix column dimension mismatch.
    assert!(BlockCsrMatrix::new(vec![2], vec![2], vec![vec![Some(m2x3)]]).is_err());

    // Size overflow in row_sizes or col_sizes.
    assert!(
        BlockCsrMatrix::new(vec![usize::MAX, 1], vec![2], vec![vec![None], vec![None]]).is_err()
    );

    // Multiplication dimension and finiteness checks.
    let valid = BlockCsrMatrix::new(
        vec![2, 2],
        vec![2, 2],
        vec![vec![Some(m2x2.clone()), None], vec![None, Some(m2x2)]],
    )
    .unwrap();

    // Wrong block count.
    assert!(valid.mul(&BlockVector::zeros(&[4])).is_err());
    // Wrong block length.
    assert!(valid.mul(&BlockVector::zeros(&[2, 3])).is_err());
    // Non-finite entry (even when multiplied against a None block).
    assert!(valid
        .mul(&BlockVector::new(vec![vec![f64::NAN, 0.0], vec![0.0, 0.0]]))
        .is_err());
}

#[test]
fn right_preconditioned_gmres_matches_unpreconditioned_on_nonsymmetric() {
    // Non-symmetric 6x6 matrix with heterogeneous diagonal scaling.
    let a = dense_csr(&[
        &[100.0, -15.0, 2.0, 0.0, 0.0, 1.0],
        &[8.0, 50.0, -5.0, 1.0, 0.0, 0.0],
        &[-1.0, 6.0, 20.0, -3.0, 0.5, 0.0],
        &[0.0, -2.0, 4.0, 12.0, -1.5, 0.25],
        &[0.0, 0.0, -1.0, 3.0, 8.0, -2.0],
        &[-0.5, 0.0, 0.0, -1.0, 2.5, 6.0],
    ]);
    let x_exact = [1.0, -2.0, 0.5, 3.0, -1.25, 2.5];
    let rhs = a.mul(&x_exact).unwrap();

    let opts = KrylovOptions {
        max_iterations: 200,
        relative_tolerance: 1e-13,
        absolute_tolerance: 1e-15,
    };

    let (x_unprec, rep_unprec) = gmres(&a, &rhs, 6, opts).unwrap();
    assert!(rep_unprec.residual_norm < 1e-11);

    // Right-precondition with exact Jacobi M^{-1} = diag(A)^{-1}.
    let jacobi = JacobiPreconditioner::new(&a).unwrap();
    for restart in [2usize, 6usize].iter().copied() {
        let (x_prec, rep_prec) =
            gmres_right_preconditioned(&a, &rhs, |v| jacobi.apply(v), restart, opts).unwrap();
        assert!(
            rep_prec.residual_norm < 1e-11,
            "restart {} residual too large: {}",
            restart,
            rep_prec.residual_norm
        );
        for (i, ((&gp, &gu), &ge)) in x_prec
            .iter()
            .zip(x_unprec.iter())
            .zip(x_exact.iter())
            .enumerate()
        {
            assert!(
                (gp - gu).abs() < 1e-11,
                "entry {} mismatch vs unpreconditioned: {} vs {}",
                i,
                gp,
                gu
            );
            assert!(
                (gp - ge).abs() < 1e-11,
                "entry {} mismatch vs exact: {} vs {}",
                i,
                gp,
                ge
            );
        }
    }

    // Zero RHS converges immediately in 0 iterations.
    let (x_zero, rep_zero) =
        gmres_right_preconditioned(&a, &[0.0; 6], |v| jacobi.apply(v), 3, opts).unwrap();
    assert_eq!(rep_zero.iterations, 0);
    assert_eq!(rep_zero.residual_norm, 0.0);
    assert_eq!(x_zero, vec![0.0; 6]);

    // Invalid inputs and broken preconditioners fail cleanly.
    assert!(gmres_right_preconditioned(&a, &rhs, |v| jacobi.apply(v), 0, opts).is_err());
    assert!(gmres_right_preconditioned(&a, &[1.0, 2.0], |v| jacobi.apply(v), 2, opts).is_err());
    assert!(gmres_right_preconditioned(&a, &rhs, |_| Ok(vec![1.0; 3]), 2, opts).is_err());
    assert!(gmres_right_preconditioned(&a, &rhs, |_| Ok(vec![f64::NAN; 6]), 2, opts).is_err());
}

#[test]
fn stokes_schur_preconditioner_beats_unpreconditioned_gmres_and_matches_solution() {
    let mesh = QuadMesh::unit_square(4).unwrap();
    let dofs = StokesDofHandler::new(&mesh).unwrap();
    let viscosity = 1.0;
    let pi = std::f64::consts::PI;

    let exact_u = |p: Point2| -> [f64; 2] { [(pi * p.y).sin(), (pi * p.x).sin()] };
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
    let pressure_pin = exact_p(dofs.pressure_dofs().dof_points()[0]);

    let (a, rhs) = assemble_stokes_2d(&mesh, &dofs, viscosity, body_force).unwrap();
    let (a_bc, rhs_bc) = apply_stokes_dirichlet(&a, &rhs, &dofs, exact_u, pressure_pin).unwrap();

    let opts = KrylovOptions {
        max_iterations: (dofs.total_dofs() * 20).max(2000),
        relative_tolerance: 1e-11,
        absolute_tolerance: 1e-13,
    };

    let (sol_unprec, rep_unprec) = gmres(&a_bc, &rhs_bc, dofs.total_dofs(), opts).unwrap();
    let (sol_schur, rep_schur) = solve_stokes_schur_preconditioned(
        &mesh,
        &dofs,
        viscosity,
        body_force,
        exact_u,
        pressure_pin,
        opts,
    )
    .unwrap();

    assert!(
        rep_schur.residual_norm <= 1e-10,
        "Schur GMRES residual too large: {}",
        rep_schur.residual_norm
    );
    assert!(
        rep_schur.iterations < 35,
        "expected Schur-preconditioned GMRES < 35 iterations, got {}",
        rep_schur.iterations
    );
    assert!(
        rep_unprec.iterations > 90,
        "expected unpreconditioned GMRES > 90 iterations, got {}",
        rep_unprec.iterations
    );

    let max_diff = sol_schur
        .iter()
        .zip(sol_unprec.iter())
        .map(|(a_i, b_i)| (a_i - b_i).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-9,
        "Schur solution differs from unpreconditioned GMRES by {}",
        max_diff
    );
}

#[test]
fn stokes_schur_preconditioner_scales_across_viscosity_and_mesh_refinement() {
    let pi = std::f64::consts::PI;
    let exact_u = |p: Point2| -> [f64; 2] { [(pi * p.y).sin(), (pi * p.x).sin()] };
    let exact_grad_u = |p: Point2| -> [[f64; 2]; 2] {
        [[0.0, pi * (pi * p.y).cos()], [pi * (pi * p.x).cos(), 0.0]]
    };
    let exact_p = |p: Point2| -> f64 { (pi * p.x).cos() * (pi * p.y).cos() };

    let solve_case = |n: usize, viscosity: f64| -> (f64, f64, usize) {
        let mesh = QuadMesh::unit_square(n).unwrap();
        let dofs = StokesDofHandler::new(&mesh).unwrap();
        let pressure_pin = exact_p(dofs.pressure_dofs().dof_points()[0]);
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

        let opts = KrylovOptions {
            max_iterations: 200,
            relative_tolerance: 1e-11,
            absolute_tolerance: 1e-13,
        };
        let (sol, rep) = solve_stokes_schur_preconditioned(
            &mesh,
            &dofs,
            viscosity,
            body_force,
            exact_u,
            pressure_pin,
            opts,
        )
        .unwrap();
        assert!(
            rep.residual_norm <= 1e-10,
            "n={}, nu={}: residual={}",
            n,
            viscosity,
            rep.residual_norm
        );
        let (vel_l2, _, pres_l2) =
            stokes_2d_errors(&mesh, &dofs, &sol, exact_u, exact_grad_u, exact_p).unwrap();
        (vel_l2, pres_l2, rep.iterations)
    };

    let (u2_low, p2_low, it2_low) = solve_case(2, 0.05);
    let (u4_low, p4_low, it4_low) = solve_case(4, 0.05);
    let (u2_high, p2_high, it2_high) = solve_case(2, 15.0);
    let (u4_high, p4_high, it4_high) = solve_case(4, 15.0);

    for &(label, iters) in &[
        ("n=2, nu=0.05", it2_low),
        ("n=4, nu=0.05", it4_low),
        ("n=2, nu=15.0", it2_high),
        ("n=4, nu=15.0", it4_high),
    ] {
        assert!(
            iters < 35,
            "{}: expected < 35 iterations, got {}",
            label,
            iters
        );
    }
    assert!(
        u2_low / u4_low > 6.0,
        "expected Q2 velocity convergence > 6x at nu=0.05, got {} -> {}",
        u2_low,
        u4_low
    );
    assert!(
        p2_low / p4_low > 3.5,
        "expected Q1 pressure convergence > 3.5x at nu=0.05, got {} -> {}",
        p2_low,
        p4_low
    );
    assert!(
        u2_high / u4_high > 6.0,
        "expected Q2 velocity convergence > 6x at nu=15.0, got {} -> {}",
        u2_high,
        u4_high
    );
    assert!(
        p2_high / p4_high > 3.5,
        "expected Q1 pressure convergence > 3.5x at nu=15.0, got {} -> {}",
        p2_high,
        p4_high
    );
}
