//! Integration tests for `direct_solver`: Reverse Cuthill-McKee (RCM)
//! bandwidth reduction, skyline SPD Cholesky (`L L^T`), and general pivoted
//! banded/dense LU (`lu_solve`) on Poisson and Taylor-Hood Stokes systems.

use std::f64::consts::PI;

use dealii_rust::{
    base::Point2,
    direct_solver::{
        bandwidth, cholesky_solve, cuthill_mckee_permutation, lu_solve, permute_csr,
        permute_vector, unpermute_vector, SkylineCholesky,
    },
    elliptic_hex::assemble_poisson_homogeneous as assemble_hex_poisson_homogeneous,
    hex::HexMesh,
    high_order::{assemble_poisson_quad_q, QuadDofHandler},
    lac::{conjugate_gradient, CgOptions, CooBuilder, CsrMatrix},
    quad::{assemble_poisson as assemble_quad_poisson, QuadMesh},
    stokes::{apply_stokes_dirichlet, assemble_stokes_2d, stokes_2d_errors, StokesDofHandler},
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

fn l2_norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn residual_norm(a: &CsrMatrix, x: &[f64], b: &[f64]) -> f64 {
    let ax = a.mul(x).unwrap();
    let diff: Vec<f64> = b.iter().zip(ax.iter()).map(|(bi, ai)| bi - ai).collect();
    l2_norm(&diff)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()))
}

fn deterministic_shuffle_perm(n: usize, seed: u64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    let mut state = seed;
    for i in (1..n).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let j = (state as usize) % (i + 1);
        p.swap(i, j);
    }
    p
}

fn assert_valid_permutation(perm: &[usize], n: usize) {
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];
    for &idx in perm {
        assert!(idx < n, "permutation index {} out of bounds {}", idx, n);
        assert!(!seen[idx], "duplicate permutation index {}", idx);
        seen[idx] = true;
    }
}

#[test]
fn rcm_reduces_bandwidth_and_preserves_matrix_action() {
    let mesh = QuadMesh::unit_square(6).unwrap();

    // Test both Q1 and Q2 Poisson matrices under random DoF permutations.
    let (a_q1_raw, rhs_q1_raw) = assemble_quad_poisson(&mesh, |_| 1.0).unwrap();
    let q1_bc: Vec<(usize, f64)> = mesh
        .boundary_vertices()
        .iter()
        .map(|v| (v.0, 0.0))
        .collect();
    let (a_q1, _) = a_q1_raw.with_dirichlet(&rhs_q1_raw, &q1_bc).unwrap();

    let q2_dofs = QuadDofHandler::new(&mesh, 2).unwrap();
    let (a_q2_raw, rhs_q2_raw) = assemble_poisson_quad_q(&mesh, &q2_dofs, |_| 1.0).unwrap();
    let q2_bc: Vec<(usize, f64)> = q2_dofs.boundary_dofs().iter().map(|&d| (d, 0.0)).collect();
    let (a_q2, _) = a_q2_raw.with_dirichlet(&rhs_q2_raw, &q2_bc).unwrap();

    for (label, base_matrix, seed) in [
        ("Q1", &a_q1, 0x9E37_79B9_7F4A_7C15),
        ("Q2", &a_q2, 0xD1B5_4A32_D192_ED03),
    ] {
        let n = base_matrix.rows();
        let scramble = deterministic_shuffle_perm(n, seed);
        let a_scrambled = permute_csr(base_matrix, &scramble).unwrap();
        let bw_before = bandwidth(&a_scrambled);

        let rcm_perm = cuthill_mckee_permutation(&a_scrambled).unwrap();
        assert_valid_permutation(&rcm_perm, n);

        let a_rcm = permute_csr(&a_scrambled, &rcm_perm).unwrap();
        let bw_after = bandwidth(&a_rcm);
        assert!(
            bw_after < bw_before,
            "{} RCM did not reduce bandwidth: before={}, after={}",
            label,
            bw_before,
            bw_after
        );

        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5).collect();
        let ax = a_scrambled.mul(&x).unwrap();
        let p_ax = permute_vector(&ax, &rcm_perm).unwrap();
        let px = permute_vector(&x, &rcm_perm).unwrap();
        let pap_px = a_rcm.mul(&px).unwrap();

        let action_diff = max_abs_diff(&p_ax, &pap_px);
        assert!(
            action_diff < 1e-13,
            "{} P(Ax) != (P A P^T)(Px): max diff = {}",
            label,
            action_diff
        );

        let x_roundtrip = unpermute_vector(&px, &rcm_perm).unwrap();
        assert_eq!(x_roundtrip, x);
    }

    // Disconnected graph: two 4-node paths scrambled together + an isolated node.
    let disc = dense_csr(&[
        &[4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        &[0.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        &[0.0, 1.0, 0.0, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0],
        &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 4.0, 0.0],
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
    ]);
    let disc_perm = cuthill_mckee_permutation(&disc).unwrap();
    assert_valid_permutation(&disc_perm, disc.rows());
    let disc_rcm = permute_csr(&disc, &disc_perm).unwrap();
    assert!(bandwidth(&disc_rcm) < bandwidth(&disc));
}

#[test]
fn skyline_cholesky_solves_2d_and_3d_poisson_to_machine_precision() {
    let cg_opts = CgOptions {
        max_iterations: 10_000,
        relative_tolerance: 1e-14,
        absolute_tolerance: 1e-14,
    };

    // 2D Poisson on QuadMesh::unit_square(6)
    let mesh2 = QuadMesh::unit_square(6).unwrap();
    let (a2_raw, b2_raw) = assemble_quad_poisson(&mesh2, |p| {
        2.0 * PI * PI * (PI * p.x).sin() * (PI * p.y).sin()
    })
    .unwrap();
    let bc2: Vec<(usize, f64)> = mesh2
        .boundary_vertices()
        .iter()
        .map(|v| (v.0, 0.0))
        .collect();
    let (a2, b2) = a2_raw.with_dirichlet(&b2_raw, &bc2).unwrap();

    let chol2 = SkylineCholesky::factorize(&a2).unwrap();
    assert!(chol2.profile_entries() >= a2.rows());
    assert!(chol2.profile_entries() <= a2.rows() * (a2.rows() + 1) / 2);

    let x2_chol = chol2.solve(&b2).unwrap();
    let res2 = residual_norm(&a2, &x2_chol, &b2);
    assert!(res2 < 1e-12, "2D Cholesky residual too large: {}", res2);

    let x2_conv = cholesky_solve(&a2, &b2).unwrap();
    assert!(max_abs_diff(&x2_chol, &x2_conv) < 1e-14);

    let (x2_cg, _) = conjugate_gradient(&a2, &b2, cg_opts).unwrap();
    let diff2 = max_abs_diff(&x2_chol, &x2_cg);
    assert!(
        diff2 < 1e-11,
        "2D Cholesky vs CG difference too large: {}",
        diff2
    );

    // 3D Poisson on HexMesh::unit_cube(2)
    let mesh3 = HexMesh::unit_cube(2).unwrap();
    let (a3, b3) = assemble_hex_poisson_homogeneous(&mesh3, |p| {
        3.0 * PI * PI * (PI * p.x).sin() * (PI * p.y).sin() * (PI * p.z).sin()
    })
    .unwrap();

    let chol3 = SkylineCholesky::factorize(&a3).unwrap();
    assert!(chol3.profile_entries() >= a3.rows());
    let x3_chol = chol3.solve(&b3).unwrap();
    let res3 = residual_norm(&a3, &x3_chol, &b3);
    assert!(res3 < 1e-12, "3D Cholesky residual too large: {}", res3);

    let (x3_cg, _) = conjugate_gradient(&a3, &b3, cg_opts).unwrap();
    let diff3 = max_abs_diff(&x3_chol, &x3_cg);
    assert!(
        diff3 < 1e-11,
        "3D Cholesky vs CG difference too large: {}",
        diff3
    );
}

#[test]
fn lu_solve_handles_nonsymmetric_and_indefinite_stokes_saddle_point() {
    // 1. Small dense non-symmetric matrix
    let a_dense_ns = dense_csr(&[&[0.0, 2.0, -1.0], &[3.0, 1.0, 4.0], &[1.0, -2.0, 2.0]]);
    let x_true_small = [1.5, -2.0, 3.25];
    let b_small = a_dense_ns.mul(&x_true_small).unwrap();
    let x_small = lu_solve(&a_dense_ns, &b_small).unwrap();
    assert!(max_abs_diff(&x_small, &x_true_small) < 1e-13);
    assert!(residual_norm(&a_dense_ns, &x_small, &b_small) < 1e-13);

    // 2. Banded non-symmetric convection-diffusion-like tridiagonal system (triggers banded path)
    let n_band = 32;
    let mut coo = CooBuilder::new(n_band, n_band);
    for i in 0..n_band {
        coo.add(i, i, 4.0).unwrap();
        if i > 0 {
            coo.add(i, i - 1, -2.2).unwrap();
        }
        if i + 1 < n_band {
            coo.add(i, i + 1, -0.5).unwrap();
        }
    }
    let a_band_ns = coo.into_csr().unwrap();
    let x_true_band: Vec<f64> = (0..n_band).map(|i| ((i as f64) * 0.25).cos()).collect();
    let b_band = a_band_ns.mul(&x_true_band).unwrap();
    let x_band = lu_solve(&a_band_ns, &b_band).unwrap();
    assert!(max_abs_diff(&x_band, &x_true_band) < 1e-13);
    assert!(residual_norm(&a_band_ns, &x_band, &b_band) < 1e-13);

    // 3. Indefinite 2D Taylor-Hood (Q2-Q1) Stokes saddle-point system
    let mesh = QuadMesh::unit_square(4).unwrap();
    let viscosity = 1.3;
    let exact_u = |p: Point2| -> [f64; 2] { [p.y * p.y, p.x * p.x] };
    let exact_grad_u = |p: Point2| -> [[f64; 2]; 2] { [[0.0, 2.0 * p.y], [2.0 * p.x, 0.0]] };
    let exact_p = |p: Point2| -> f64 { p.x - p.y + 0.5 };
    let body_force = |_: Point2| -> [f64; 2] { [-2.0 * viscosity + 1.0, -2.0 * viscosity - 1.0] };

    let dofs = StokesDofHandler::new(&mesh).unwrap();
    let (a_stokes, rhs_stokes) = assemble_stokes_2d(&mesh, &dofs, viscosity, body_force).unwrap();
    let pin_val = exact_p(dofs.pressure_dofs().dof_points()[0]);
    let (a_bc, rhs_bc) =
        apply_stokes_dirichlet(&a_stokes, &rhs_stokes, &dofs, exact_u, pin_val).unwrap();

    // Saddle-point system is symmetric indefinite, so Cholesky must reject it.
    assert!(SkylineCholesky::factorize(&a_bc).is_err());

    let sol = lu_solve(&a_bc, &rhs_bc).unwrap();
    let stokes_res = residual_norm(&a_bc, &sol, &rhs_bc);
    assert!(
        stokes_res < 1e-12,
        "Stokes LU residual too large: {}",
        stokes_res
    );

    let (vel_l2, vel_h1, pres_l2) =
        stokes_2d_errors(&mesh, &dofs, &sol, exact_u, exact_grad_u, exact_p).unwrap();
    assert!(vel_l2 < 1e-12, "Stokes velocity L2 error: {}", vel_l2);
    assert!(vel_h1 < 1e-11, "Stokes velocity H1 error: {}", vel_h1);
    assert!(pres_l2 < 1e-11, "Stokes pressure L2 error: {}", pres_l2);
}

#[test]
fn direct_solvers_reject_singular_non_spd_and_bad_dimensions() {
    // Rectangular matrix rejections
    let mut rect_coo = CooBuilder::new(2, 3);
    rect_coo.add(0, 0, 2.0).unwrap();
    rect_coo.add(1, 1, 2.0).unwrap();
    let rect = rect_coo.into_csr().unwrap();
    assert!(cuthill_mckee_permutation(&rect).is_err());
    assert!(permute_csr(&rect, &[0, 1]).is_err());
    assert!(SkylineCholesky::factorize(&rect).is_err());
    assert!(cholesky_solve(&rect, &[1.0, 1.0]).is_err());
    assert!(lu_solve(&rect, &[1.0, 1.0]).is_err());

    // Bad permutations
    let id2 = dense_csr(&[&[1.0, 0.0], &[0.0, 1.0]]);
    assert!(permute_csr(&id2, &[0]).is_err());
    assert!(permute_csr(&id2, &[0, 2]).is_err());
    assert!(permute_csr(&id2, &[0, 0]).is_err());
    assert!(permute_vector(&[1.0, 2.0], &[0]).is_err());
    assert!(permute_vector(&[1.0, 2.0], &[1, 1]).is_err());
    assert!(unpermute_vector(&[1.0, 2.0], &[0, 3]).is_err());

    // RHS dimension mismatches and non-finite entries
    let chol = SkylineCholesky::factorize(&id2).unwrap();
    assert!(chol.solve(&[1.0]).is_err());
    assert!(chol.solve(&[1.0, f64::NAN]).is_err());
    assert!(cholesky_solve(&id2, &[1.0, 2.0, 3.0]).is_err());
    assert!(lu_solve(&id2, &[1.0]).is_err());
    assert!(lu_solve(&id2, &[1.0, f64::INFINITY]).is_err());

    // Non-symmetric rejected by Cholesky, accepted by LU
    let nonsym = dense_csr(&[&[2.0, 1.0], &[0.0, 2.0]]);
    assert!(SkylineCholesky::factorize(&nonsym).is_err());
    assert!(lu_solve(&nonsym, &[3.0, 2.0]).is_ok());

    // Symmetric indefinite / negative diagonal rejected by Cholesky
    let indef = dense_csr(&[&[1.0, 2.0], &[2.0, 1.0]]);
    assert!(SkylineCholesky::factorize(&indef).is_err());
    let neg_diag = dense_csr(&[&[2.0, 0.0], &[0.0, -1.0]]);
    assert!(SkylineCholesky::factorize(&neg_diag).is_err());

    // Singular matrices rejected by both Cholesky and LU
    let singular_sym = dense_csr(&[&[1.0, 1.0], &[1.0, 1.0]]);
    assert!(SkylineCholesky::factorize(&singular_sym).is_err());
    assert!(lu_solve(&singular_sym, &[2.0, 2.0]).is_err());

    let zero_row = dense_csr(&[&[1.0, 0.0], &[0.0, 0.0]]);
    assert!(SkylineCholesky::factorize(&zero_row).is_err());
    assert!(lu_solve(&zero_row, &[1.0, 0.0]).is_err());

    // Banded singular matrix (n > 3 * b + 1) rejected by LU
    let mut sing_band = CooBuilder::new(10, 10);
    for i in 0..9 {
        sing_band.add(i, i, 2.0).unwrap();
    }
    let sing_band = sing_band.into_csr().unwrap();
    assert!(lu_solve(&sing_band, &[1.0; 10]).is_err());

    // Unpinned Stokes system has constant-pressure nullspace -> singular -> rejected by LU
    let mesh = QuadMesh::unit_square(2).unwrap();
    let dofs = StokesDofHandler::new(&mesh).unwrap();
    let (a_unpinned, rhs_unpinned) = assemble_stokes_2d(&mesh, &dofs, 1.0, |_| [0.0, 0.0]).unwrap();
    assert!(lu_solve(&a_unpinned, &rhs_unpinned).is_err());
}
