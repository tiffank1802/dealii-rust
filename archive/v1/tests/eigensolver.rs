//! Integration tests for `eigensolver`: dense symmetric tridiagonal QR,
//! standard symmetric Lanczos with full reorthogonalization, generalized SPD
//! FEM eigensolver (`A u = lambda M u`), shift-invert interior eigensolver,
//! high-order `Q_p` mass assembly, and interior Dirichlet restriction.

use std::f64::consts::PI;

use dealii_rust::{
    eigensolver::{
        assemble_mass_quad_high_order, lanczos_smallest_largest, restrict_to_interior,
        solve_generalized_shift_invert, solve_generalized_smallest, symmetric_tridiagonal_eigen,
        EigenConfig,
    },
    high_order::{assemble_poisson_quad_q, QuadDofHandler},
    lac::{CooBuilder, CsrMatrix},
    quad::QuadMesh,
};

fn build_1d_laplacian(n: usize) -> CsrMatrix {
    let mut coo = CooBuilder::new(n, n);
    for i in 0..n {
        coo.add(i, i, 2.0).unwrap();
        if i + 1 < n {
            coo.add(i, i + 1, -1.0).unwrap();
            coo.add(i + 1, i, -1.0).unwrap();
        }
    }
    coo.into_csr().unwrap()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn assert_m_orthonormal(vecs: &[Vec<f64>], m: &CsrMatrix, tol: f64) {
    for (i, vi) in vecs.iter().enumerate() {
        let mvi = m.mul(vi).unwrap();
        for (j, vj) in vecs.iter().enumerate() {
            let inner = dot(vj, &mvi);
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (inner - expected).abs() < tol,
                "M-inner product ({}, {}) = {:.6e}, expected {}",
                i,
                j,
                inner,
                expected
            );
        }
    }
}

#[test]
fn symmetric_tridiagonal_qr_achieves_machine_precision() {
    let n = 25;
    let diag = vec![2.0; n];
    let off_diag = vec![-1.0; n - 1];
    let (evals, evecs) = symmetric_tridiagonal_eigen(&diag, &off_diag).unwrap();
    assert_eq!(evals.len(), n);
    assert_eq!(evecs.len(), n);

    for (idx, &lam) in evals.iter().enumerate() {
        let k = (idx + 1) as f64;
        let exact = 2.0 - 2.0 * (k * PI / ((n + 1) as f64)).cos();
        assert!(
            (lam - exact).abs() < 1e-13,
            "tridiagonal eigenvalue {} mismatch: got {}, exact {}",
            idx,
            lam,
            exact
        );
    }

    for i in 0..n {
        for j in 0..n {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot(&evecs[i], &evecs[j]) - expected).abs() < 1e-13,
                "tridiagonal eigenvectors ({}, {}) not orthonormal",
                i,
                j
            );
        }
    }
}

#[test]
fn lanczos_recovers_extremal_eigenvalues_of_symmetric_matrix() {
    let n = 40;
    let a = build_1d_laplacian(n);
    let exact_all: Vec<f64> = (1..=n)
        .map(|k| 2.0 - 2.0 * ((k as f64) * PI / ((n + 1) as f64)).cos())
        .collect();

    let k = 4;
    let config = EigenConfig {
        num_eigenvalues: k,
        max_iters: 400,
        tol: 1e-12,
        subspace_size: Some(25),
    };

    let smallest = lanczos_smallest_largest(&a, &config, true).unwrap();
    assert_eq!(smallest.len(), k);
    for i in 0..k {
        assert!(
            (smallest[i].eigenvalue - exact_all[i]).abs() < 1e-11,
            "smallest[{}] = {}, exact = {}",
            i,
            smallest[i].eigenvalue,
            exact_all[i]
        );
        assert!(smallest[i].residual_norm < 1e-11);
        assert!((l2_norm(&smallest[i].eigenvector) - 1.0).abs() < 1e-12);
    }

    let largest = lanczos_smallest_largest(&a, &config, false).unwrap();
    assert_eq!(largest.len(), k);
    for i in 0..k {
        let exact = exact_all[n - k + i];
        assert!(
            (largest[i].eigenvalue - exact).abs() < 1e-11,
            "largest[{}] = {}, exact = {}",
            i,
            largest[i].eigenvalue,
            exact
        );
        assert!(largest[i].residual_norm < 1e-11);
        assert!((l2_norm(&largest[i].eigenvector) - 1.0).abs() < 1e-12);
    }
}

#[test]
fn generalized_eigensolver_matches_2d_dirichlet_laplacian_spectrum() {
    let pi2 = PI * PI;
    let exact = [2.0 * pi2, 5.0 * pi2, 5.0 * pi2, 8.0 * pi2];

    let solve_for_mesh = |n_sub: usize| -> (Vec<f64>, CsrMatrix, Vec<Vec<f64>>, Vec<f64>) {
        let mesh = QuadMesh::unit_square(n_sub).unwrap();
        let dofs = QuadDofHandler::new(&mesh, 2).unwrap();
        let (a_full, _) = assemble_poisson_quad_q(&mesh, &dofs, |_| 0.0).unwrap();
        let m_full = assemble_mass_quad_high_order(&mesh, &dofs).unwrap();
        let (a_int, m_int, _) =
            restrict_to_interior(&a_full, &m_full, dofs.boundary_dofs()).unwrap();

        let config = EigenConfig {
            num_eigenvalues: 4,
            max_iters: 400,
            tol: 1e-11,
            subspace_size: Some(20),
        };
        let pairs = solve_generalized_smallest(&a_int, &m_int, &config).unwrap();
        let evals = pairs.iter().map(|p| p.eigenvalue).collect();
        let evecs = pairs.iter().map(|p| p.eigenvector.clone()).collect();
        let res = pairs.iter().map(|p| p.residual_norm).collect();
        (evals, m_int, evecs, res)
    };

    // On 6x6 Q2, exact FEM discretization error for 8*pi^2 is ~1.58e-3.
    let (evals_6, m_6, evecs_6, res_6) = solve_for_mesh(6);
    for i in 0..4 {
        let rel_err = (evals_6[i] - exact[i]).abs() / exact[i];
        assert!(
            rel_err < 2e-3,
            "unit_square(6) mode {}: got {}, exact {}, rel_err {}",
            i,
            evals_6[i],
            exact[i],
            rel_err
        );
        assert!(res_6[i] < 1e-10, "mode {} residual = {}", i, res_6[i]);
    }
    assert_m_orthonormal(&evecs_6, &m_6, 1e-11);

    // On 8x8 Q2, all 4 modes match analytical spectrum well within < 1e-3 relative error.
    let (evals_8, m_8, evecs_8, res_8) = solve_for_mesh(8);
    for i in 0..4 {
        let rel_err = (evals_8[i] - exact[i]).abs() / exact[i];
        assert!(
            rel_err < 1e-3,
            "unit_square(8) mode {}: got {}, exact {}, rel_err {}",
            i,
            evals_8[i],
            exact[i],
            rel_err
        );
        assert!(res_8[i] < 1e-10, "mode {} residual = {}", i, res_8[i]);
    }
    assert_m_orthonormal(&evecs_8, &m_8, 1e-11);
}

#[test]
fn shift_invert_finds_interior_eigenvalues_near_target_shift() {
    let mesh = QuadMesh::unit_square(8).unwrap();
    let dofs = QuadDofHandler::new(&mesh, 2).unwrap();
    let (a_full, _) = assemble_poisson_quad_q(&mesh, &dofs, |_| 0.0).unwrap();
    let m_full = assemble_mass_quad_high_order(&mesh, &dofs).unwrap();
    let (a_int, m_int, _) = restrict_to_interior(&a_full, &m_full, dofs.boundary_dofs()).unwrap();

    let pi2 = PI * PI;
    let shift = 9.0 * pi2;
    let config = EigenConfig {
        num_eigenvalues: 3,
        max_iters: 300,
        tol: 1e-11,
        subspace_size: Some(18),
    };
    let pairs = solve_generalized_shift_invert(&a_int, &m_int, shift, &config).unwrap();
    assert_eq!(pairs.len(), 3);

    let expected = [8.0 * pi2, 10.0 * pi2, 10.0 * pi2];
    for (i, (pair, &lam_exact)) in pairs.iter().zip(expected.iter()).enumerate() {
        let rel_err = (pair.eigenvalue - lam_exact).abs() / lam_exact;
        assert!(
            rel_err < 3e-3,
            "shift-invert mode {}: got {}, exact {}, rel_err {}",
            i,
            pair.eigenvalue,
            lam_exact,
            rel_err
        );
        assert!(pair.residual_norm < 1e-10);
    }

    let evecs: Vec<Vec<f64>> = pairs.iter().map(|p| p.eigenvector.clone()).collect();
    assert_m_orthonormal(&evecs, &m_int, 1e-11);

    // Also verify shift == 0.0 path delegates cleanly via SkylineCholesky.
    let zero_shift_cfg = EigenConfig {
        num_eigenvalues: 1,
        max_iters: 200,
        tol: 1e-11,
        subspace_size: Some(14),
    };
    let smallest = solve_generalized_shift_invert(&a_int, &m_int, 0.0, &zero_shift_cfg).unwrap();
    assert!((smallest[0].eigenvalue - 2.0 * pi2).abs() / (2.0 * pi2) < 1e-4);
}

#[test]
fn eigensolver_rejects_invalid_inputs() {
    let a = build_1d_laplacian(5);
    let m = {
        let mut coo = CooBuilder::new(5, 5);
        for i in 0..5 {
            coo.add(i, i, 1.0).unwrap();
        }
        coo.into_csr().unwrap()
    };

    // Invalid EigenConfig parameters.
    assert!(lanczos_smallest_largest(
        &a,
        &EigenConfig {
            num_eigenvalues: 0,
            max_iters: 50,
            tol: 1e-10,
            subspace_size: None,
        },
        true
    )
    .is_err());

    assert!(lanczos_smallest_largest(
        &a,
        &EigenConfig {
            num_eigenvalues: 6,
            max_iters: 50,
            tol: 1e-10,
            subspace_size: None,
        },
        true
    )
    .is_err());

    assert!(lanczos_smallest_largest(
        &a,
        &EigenConfig {
            num_eigenvalues: 2,
            max_iters: 0,
            tol: 1e-10,
            subspace_size: None,
        },
        true
    )
    .is_err());

    assert!(lanczos_smallest_largest(
        &a,
        &EigenConfig {
            num_eigenvalues: 2,
            max_iters: 50,
            tol: 0.0,
            subspace_size: None,
        },
        true
    )
    .is_err());

    assert!(lanczos_smallest_largest(
        &a,
        &EigenConfig {
            num_eigenvalues: 2,
            max_iters: 50,
            tol: f64::NAN,
            subspace_size: None,
        },
        true
    )
    .is_err());

    assert!(lanczos_smallest_largest(
        &a,
        &EigenConfig {
            num_eigenvalues: 3,
            max_iters: 50,
            tol: 1e-10,
            subspace_size: Some(2),
        },
        true
    )
    .is_err());

    // Non-square and non-symmetric matrices.
    let rect = CooBuilder::new(2, 3).into_csr().unwrap();
    let cfg1 = EigenConfig {
        num_eigenvalues: 1,
        max_iters: 20,
        tol: 1e-10,
        subspace_size: None,
    };
    assert!(lanczos_smallest_largest(&rect, &cfg1, true).is_err());

    let mut non_sym_coo = CooBuilder::new(3, 3);
    for i in 0..3 {
        non_sym_coo.add(i, i, 2.0).unwrap();
    }
    non_sym_coo.add(0, 1, 1.0).unwrap();
    let non_sym = non_sym_coo.into_csr().unwrap();
    assert!(lanczos_smallest_largest(&non_sym, &cfg1, true).is_err());

    // Dimension mismatch and non-positive-definite mass matrix.
    let m_wrong = CooBuilder::new(4, 4).into_csr().unwrap();
    assert!(solve_generalized_smallest(&a, &m_wrong, &cfg1).is_err());
    assert!(restrict_to_interior(&a, &m_wrong, &[]).is_err());
    assert!(restrict_to_interior(&a, &m, &[5]).is_err());

    let mut bad_m_coo = CooBuilder::new(5, 5);
    for i in 0..5 {
        bad_m_coo
            .add(i, i, if i == 2 { -1.0 } else { 1.0 })
            .unwrap();
    }
    let bad_m = bad_m_coo.into_csr().unwrap();
    assert!(solve_generalized_smallest(&a, &bad_m, &cfg1).is_err());

    // Non-finite shift and mismatched tridiagonal lengths.
    assert!(solve_generalized_shift_invert(&a, &m, f64::NAN, &cfg1).is_err());
    assert!(solve_generalized_shift_invert(&a, &m, f64::INFINITY, &cfg1).is_err());
    assert!(symmetric_tridiagonal_eigen(&[1.0, 2.0], &[]).is_err());
    assert!(symmetric_tridiagonal_eigen(&[1.0, f64::NAN], &[0.5]).is_err());
}
