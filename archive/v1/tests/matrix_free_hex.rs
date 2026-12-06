//! Integration tests for the 3D matrix-free `Q_p` hexahedral Laplace operator.
use dealii_rust::{
    base::Point3,
    hex::HexMesh,
    high_order::{assemble_poisson_hex_q, hex_q_errors, HexDofHandler},
    lac::{conjugate_gradient, CgOptions},
    matrix_free_hex::MatrixFreeLaplaceHex,
};

fn warped_2x2x2_mesh() -> HexMesh {
    let base = HexMesh::unit_cube(2).unwrap();
    let vertices = base
        .vertices()
        .iter()
        .map(|p| Point3 {
            x: p.x + 0.05 * p.y * p.z,
            y: p.y + 0.1 * p.x * p.z,
            z: p.z + 0.15 * p.x * p.y,
        })
        .collect();
    HexMesh::new(vertices, base.cells().to_vec()).unwrap()
}

fn pseudo_random_vector(len: usize, seed_init: u64) -> Vec<f64> {
    let mut state = seed_init;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        out.push(2.0 * unit - 1.0);
    }
    out
}

#[test]
fn matrix_free_hex_rejects_invalid_lengths() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let dofs = HexDofHandler::new(&mesh, 2).unwrap();
    let mf = MatrixFreeLaplaceHex::new(&mesh, &dofs).unwrap();
    let n = mf.n_dofs();

    // Mismatched mesh and DoF handler
    let small_mesh = HexMesh::unit_cube(1).unwrap();
    let small_dofs = HexDofHandler::new(&small_mesh, 2).unwrap();
    assert!(MatrixFreeLaplaceHex::new(&mesh, &small_dofs).is_err());
    assert!(MatrixFreeLaplaceHex::new(&small_mesh, &dofs).is_err());

    // Wrong src/dst lengths in apply
    let valid_src = vec![1.0; n];
    let mut valid_dst = vec![0.0; n];
    let mut short_dst = vec![0.0; n - 1];
    let mut long_dst = vec![0.0; n + 1];
    assert!(mf.apply(&valid_src[..n - 1], &mut valid_dst).is_err());
    assert!(mf.apply(&vec![1.0; n + 1], &mut valid_dst).is_err());
    assert!(mf.apply(&valid_src, &mut short_dst).is_err());
    assert!(mf.apply(&valid_src, &mut long_dst).is_err());

    // Non-finite src in apply
    let mut nan_src = valid_src.clone();
    nan_src[0] = f64::NAN;
    assert!(mf.apply(&nan_src, &mut valid_dst).is_err());
    let mut inf_src = valid_src.clone();
    inf_src[n - 1] = f64::INFINITY;
    assert!(mf.apply(&inf_src, &mut valid_dst).is_err());

    // Invalid inputs to solve_cg
    let rhs = vec![1.0; n];
    assert!(mf
        .solve_cg(
            &rhs[..n - 1],
            dofs.boundary_dofs(),
            CgOptions::default(),
            false
        )
        .is_err());
    assert!(mf
        .solve_cg(
            &vec![1.0; n + 1],
            dofs.boundary_dofs(),
            CgOptions::default(),
            true
        )
        .is_err());

    let mut bad_rhs = rhs.clone();
    bad_rhs[3] = f64::NAN;
    assert!(mf
        .solve_cg(&bad_rhs, dofs.boundary_dofs(), CgOptions::default(), false)
        .is_err());

    assert!(mf
        .solve_cg(&rhs, &[n], CgOptions::default(), false)
        .is_err());

    let neg_tol = CgOptions {
        relative_tolerance: -1e-6,
        ..CgOptions::default()
    };
    assert!(mf
        .solve_cg(&rhs, dofs.boundary_dofs(), neg_tol, false)
        .is_err());

    let nan_tol = CgOptions {
        absolute_tolerance: f64::NAN,
        ..CgOptions::default()
    };
    assert!(mf
        .solve_cg(&rhs, dofs.boundary_dofs(), nan_tol, true)
        .is_err());

    let zero_iter = CgOptions {
        max_iterations: 0,
        ..CgOptions::default()
    };
    let nonconv = mf
        .solve_cg(&rhs, dofs.boundary_dofs(), zero_iter, true)
        .unwrap_err();
    assert!(nonconv.0.contains("did not converge"));
}

#[test]
fn matrix_free_hex_apply_matches_assembled_matrix() {
    let cube = HexMesh::unit_cube(2).unwrap();
    let warped = warped_2x2x2_mesh();

    for (label, mesh) in [("unit_cube_2", &cube), ("warped_2x2x2", &warped)].iter() {
        for degree in 1..=3 {
            let dofs = HexDofHandler::new(mesh, degree).unwrap();
            let mf = MatrixFreeLaplaceHex::new(mesh, &dofs).unwrap();
            let (a, _) = assemble_poisson_hex_q(mesh, &dofs, |_| 0.0).unwrap();

            assert_eq!(mf.n_dofs(), dofs.dof_count());
            assert_eq!(mf.n_cells(), mesh.cells().len());
            assert!(mf.memory_bytes() > 0);

            let x = pseudo_random_vector(dofs.dof_count(), 0x5EED_0000 + degree as u64);
            let y_ref = a.mul(&x).unwrap();

            // Pre-fill dst with non-zero sentinel values to verify dst is zeroed first.
            let mut y_mf = vec![987.654; dofs.dof_count()];
            mf.apply(&x, &mut y_mf).unwrap();

            let max_ref = y_ref.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let max_diff = y_mf
                .iter()
                .zip(y_ref.iter())
                .fold(0.0_f64, |acc, (&ym, &yr)| acc.max((ym - yr).abs()));
            let rel_diff = max_diff / max_ref.max(1.0);
            assert!(
                rel_diff < 1e-12,
                "{} Q{}: rel_diff={} (max_diff={}, max_ref={})",
                label,
                degree,
                rel_diff,
                max_diff,
                max_ref
            );
        }
    }
}

#[test]
fn matrix_free_hex_diagonal_matches_assembled_diagonal() {
    let cube = HexMesh::unit_cube(2).unwrap();
    let warped = warped_2x2x2_mesh();

    for (label, mesh) in [("unit_cube_2", &cube), ("warped_2x2x2", &warped)].iter() {
        for degree in 1..=3 {
            let dofs = HexDofHandler::new(mesh, degree).unwrap();
            let mf = MatrixFreeLaplaceHex::new(mesh, &dofs).unwrap();
            let (a, _) = assemble_poisson_hex_q(mesh, &dofs, |_| 0.0).unwrap();

            let diag_mf = mf.diagonal();
            assert_eq!(diag_mf.len(), dofs.dof_count());

            let mut max_diag = 0.0_f64;
            let mut max_diff = 0.0_f64;
            for i in 0..dofs.dof_count() {
                let d_ref = a.get(i, i).unwrap();
                assert!(
                    diag_mf[i].is_finite() && diag_mf[i] > 0.0,
                    "{} Q{} dof {} non-positive diagonal {}",
                    label,
                    degree,
                    i,
                    diag_mf[i]
                );
                max_diag = max_diag.max(d_ref.abs());
                max_diff = max_diff.max((diag_mf[i] - d_ref).abs());
            }
            let rel_diff = max_diff / max_diag.max(1.0);
            assert!(
                rel_diff < 1e-12,
                "{} Q{}: diagonal rel_diff={} (max_diff={}, max_diag={})",
                label,
                degree,
                rel_diff,
                max_diff,
                max_diag
            );
        }
    }
}

#[test]
fn matrix_free_hex_cg_solves_poisson_and_matches_assembled_solution() {
    let mesh = HexMesh::unit_cube(3).unwrap();
    let dofs = HexDofHandler::new(&mesh, 2).unwrap();
    let mf = MatrixFreeLaplaceHex::new(&mesh, &dofs).unwrap();

    let pi = std::f64::consts::PI;
    let exact = |p: Point3| (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin();
    let exact_grad = |p: Point3| {
        [
            pi * (pi * p.x).cos() * (pi * p.y).sin() * (pi * p.z).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).cos() * (pi * p.z).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).cos(),
        ]
    };
    let source = |p: Point3| 3.0 * pi * pi * exact(p);

    let (a, rhs) = assemble_poisson_hex_q(&mesh, &dofs, source).unwrap();
    let bc: Vec<(usize, f64)> = dofs.boundary_dofs().iter().map(|&d| (d, 0.0)).collect();
    let (a_dir, b_dir) = a.with_dirichlet(&rhs, &bc).unwrap();

    let options = CgOptions {
        max_iterations: 4000,
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-14,
    };

    let (u_assembled, _) = conjugate_gradient(&a_dir, &b_dir, options).unwrap();
    let (u_plain, report_plain) = mf
        .solve_cg(&rhs, dofs.boundary_dofs(), options, false)
        .unwrap();
    let (u_jacobi, report_jacobi) = mf
        .solve_cg(&rhs, dofs.boundary_dofs(), options, true)
        .unwrap();

    assert!(report_plain.iterations > 0);
    assert!(
        report_jacobi.iterations <= report_plain.iterations,
        "Jacobi PCG iterations ({}) exceeded plain CG ({})",
        report_jacobi.iterations,
        report_plain.iterations
    );

    for &b_dof in dofs.boundary_dofs() {
        assert_eq!(u_plain[b_dof], 0.0);
        assert_eq!(u_jacobi[b_dof], 0.0);
    }

    let diff_plain = u_plain
        .iter()
        .zip(u_assembled.iter())
        .fold(0.0_f64, |acc, (&um, &ua)| acc.max((um - ua).abs()));
    let diff_jacobi = u_jacobi
        .iter()
        .zip(u_assembled.iter())
        .fold(0.0_f64, |acc, (&um, &ua)| acc.max((um - ua).abs()));
    assert!(
        diff_plain < 1e-9,
        "plain CG max diff vs assembled = {}",
        diff_plain
    );
    assert!(
        diff_jacobi < 1e-9,
        "Jacobi CG max diff vs assembled = {}",
        diff_jacobi
    );

    let (l2_err, _) = hex_q_errors(&mesh, &dofs, &u_jacobi, exact, exact_grad).unwrap();
    assert!(l2_err < 1e-2, "Q2 L2 error too large: {}", l2_err);
    assert!(
        mf.memory_bytes() < a.logical_storage_bytes() as usize,
        "expected matrix-free Q2 storage ({}) < CSR ({})",
        mf.memory_bytes(),
        a.logical_storage_bytes()
    );
}

#[test]
fn matrix_free_hex_cg_lifted_inhomogeneous_warped_and_zero_rhs() {
    let mesh = warped_2x2x2_mesh();
    let dofs = HexDofHandler::new(&mesh, 2).unwrap();
    let mf = MatrixFreeLaplaceHex::new(&mesh, &dofs).unwrap();

    // Linear harmonic solution u = 1.5*x - 0.75*y + 2.0*z + 0.5 is in the
    // isoparametric Q_p space of a trilinearly mapped mesh.
    let exact = |p: Point3| 1.5 * p.x - 0.75 * p.y + 2.0 * p.z + 0.5;
    let exact_grad = |_p: Point3| [1.5, -0.75, 2.0];
    let (_, rhs) = assemble_poisson_hex_q(&mesh, &dofs, |_| 0.0).unwrap();

    // Lift inhomogeneous boundary values g_ext and solve homogeneous A_c u_0 = rhs - K g_ext.
    let mut g_ext = vec![0.0; dofs.dof_count()];
    for &b_dof in dofs.boundary_dofs() {
        g_ext[b_dof] = exact(dofs.dof_points()[b_dof]);
    }
    let mut kg = vec![0.0; dofs.dof_count()];
    mf.apply(&g_ext, &mut kg).unwrap();
    let lifted_rhs: Vec<f64> = rhs.iter().zip(kg.iter()).map(|(b, k)| b - k).collect();

    let options = CgOptions {
        max_iterations: 2000,
        relative_tolerance: 1e-13,
        absolute_tolerance: 1e-15,
    };
    let (u0, _) = mf
        .solve_cg(&lifted_rhs, dofs.boundary_dofs(), options, true)
        .unwrap();
    let u: Vec<f64> = u0.iter().zip(g_ext.iter()).map(|(a, b)| a + b).collect();

    let (l2, h1) = hex_q_errors(&mesh, &dofs, &u, exact, exact_grad).unwrap();
    assert!(l2 < 1e-11, "warped linear L2={}", l2);
    assert!(h1 < 1e-10, "warped linear H1={}", h1);

    // Zero constrained RHS returns zero solution in 0 iterations.
    let mut zero_interior_rhs = vec![0.0; dofs.dof_count()];
    for &b_dof in dofs.boundary_dofs() {
        zero_interior_rhs[b_dof] = 123.0;
    }
    let (u_zero, report_zero) = mf
        .solve_cg(&zero_interior_rhs, dofs.boundary_dofs(), options, true)
        .unwrap();
    assert_eq!(report_zero.iterations, 0);
    assert_eq!(report_zero.residual_norm, 0.0);
    assert!(u_zero.iter().all(|&v| v == 0.0));
}
