use dealii_rust::{
    base::Point2,
    lac::{conjugate_gradient, CgOptions, CooBuilder, CsrMatrix},
    multigrid::{
        damped_jacobi_smooth, symmetric_gauss_seidel_smooth, QuadMultigridHierarchy,
        DEFAULT_JACOBI_OMEGA,
    },
    quad,
};

fn exact(p: Point2) -> f64 {
    let bx = p.x * (1.0 - p.x);
    let by = p.y * (1.0 - p.y);
    bx * by * (1.0 + p.x + 2.0 * p.y)
}

fn gradient(p: Point2) -> [f64; 2] {
    let bx = p.x * (1.0 - p.x);
    let by = p.y * (1.0 - p.y);
    let dbx = 1.0 - 2.0 * p.x;
    let dby = 1.0 - 2.0 * p.y;
    let w = 1.0 + p.x + 2.0 * p.y;
    [by * (dbx * w + bx), bx * (dby * w + 2.0 * by)]
}

fn source(p: Point2) -> f64 {
    let bx = p.x * (1.0 - p.x);
    let by = p.y * (1.0 - p.y);
    let dbx = 1.0 - 2.0 * p.x;
    let dby = 1.0 - 2.0 * p.y;
    let w = 1.0 + p.x + 2.0 * p.y;
    let u_xx = by * (-2.0 * w + 2.0 * dbx);
    let u_yy = bx * (-2.0 * w + 4.0 * dby);
    -(u_xx + u_yy)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn true_residual_norm(a: &CsrMatrix, rhs: &[f64], x: &[f64]) -> f64 {
    let ax = a.mul(x).unwrap();
    let res: Vec<f64> = rhs.iter().zip(ax.iter()).map(|(b, ax)| b - ax).collect();
    l2_norm(&res)
}

fn assemble_homogeneous_dirichlet_poisson(
    hierarchy: &QuadMultigridHierarchy,
) -> (CsrMatrix, Vec<f64>) {
    let mesh = hierarchy.finest_mesh();
    let (matrix, rhs) = quad::assemble_poisson(mesh, source).unwrap();
    let constraints: Vec<(usize, f64)> = mesh
        .boundary_vertices()
        .iter()
        .map(|v| (v.0, 0.0))
        .collect();
    matrix.with_dirichlet(&rhs, &constraints).unwrap()
}

#[test]
fn multigrid_rejects_invalid_hierarchy_params() {
    assert!(QuadMultigridHierarchy::new(0, 2).is_err());
    assert!(QuadMultigridHierarchy::new(0, 4).is_err());
    assert!(QuadMultigridHierarchy::new(2, 0).is_err());
    assert!(QuadMultigridHierarchy::new(2, 1).is_err());
    assert!(QuadMultigridHierarchy::new(1, 100).is_err());
    assert!(QuadMultigridHierarchy::new(usize::MAX, 2).is_err());
    assert!(QuadMultigridHierarchy::new(usize::MAX / 4 + 1, 3).is_err());

    let mg = QuadMultigridHierarchy::new(2, 3).unwrap();
    assert_eq!(mg.num_levels(), 3);
    assert!(mg.level_matrix(3).is_err());
    assert!(mg.level_mesh(3).is_err());
    assert!(mg.prolongate(2, &vec![0.0; 81]).is_err());
    assert!(mg.restrict(2, &vec![0.0; 81]).is_err());
    assert!(mg.prolongate(0, &[0.0]).is_err());
    assert!(mg.restrict(0, &[0.0]).is_err());
    assert!(mg.prolongate(0, &vec![f64::NAN; 9]).is_err());
    assert!(mg.restrict(0, &vec![f64::INFINITY; 25]).is_err());

    let mut x = vec![0.0; 81];
    assert!(mg.v_cycle(3, &vec![0.0; 81], &mut x, 1, 1).is_err());
    assert!(mg.v_cycle(2, &vec![0.0; 25], &mut x, 1, 1).is_err());
    assert!(mg.v_cycle(2, &vec![0.0; 81], &mut [0.0; 25], 1, 1).is_err());
    assert!(mg.v_cycle(2, &vec![f64::NAN; 81], &mut x, 1, 1).is_err());
    x[0] = f64::NAN;
    assert!(mg.v_cycle(2, &vec![0.0; 81], &mut x, 1, 1).is_err());
}

#[test]
fn prolongation_is_exact_on_bilinear_and_restriction_is_transpose() {
    let mg = QuadMultigridHierarchy::new(2, 4).unwrap();

    for level in 0..(mg.num_levels() - 1) {
        let coarse_mesh = mg.level_mesh(level).unwrap();
        let fine_mesh = mg.level_mesh(level + 1).unwrap();
        let n_coarse = coarse_mesh.vertices().len();
        let n_fine = fine_mesh.vertices().len();

        // Adjointness: <P x, y> == <x, R y> for arbitrary vectors.
        let x: Vec<f64> = (0..n_coarse)
            .map(|i| ((i as f64) * 0.37 + 0.5).sin())
            .collect();
        let y: Vec<f64> = (0..n_fine)
            .map(|i| ((i as f64) * 0.23 - 0.8).cos())
            .collect();
        let px = mg.prolongate(level, &x).unwrap();
        let ry = mg.restrict(level, &y).unwrap();
        let lhs = dot(&px, &y);
        let rhs = dot(&x, &ry);
        assert!(
            (lhs - rhs).abs() < 1e-13,
            "level {}: <P x, y> = {} != <x, R y> = {}",
            level,
            lhs,
            rhs
        );

        // General bilinear field: exact on all interior fine vertices, zero on boundary.
        let bilinear = |p: Point2| 1.2 + 2.3 * p.x - 0.7 * p.y + 4.1 * p.x * p.y;
        let x_bilinear: Vec<f64> = coarse_mesh
            .vertices()
            .iter()
            .map(|&p| bilinear(p))
            .collect();
        let p_bilinear = mg.prolongate(level, &x_bilinear).unwrap();
        let mut is_fine_boundary = vec![false; n_fine];
        for &v in fine_mesh.boundary_vertices() {
            is_fine_boundary[v.0] = true;
        }
        for (idx, &pt) in fine_mesh.vertices().iter().enumerate() {
            if is_fine_boundary[idx] {
                assert!(
                    p_bilinear[idx].abs() < 1e-15,
                    "boundary row {} was not zeroed: {}",
                    idx,
                    p_bilinear[idx]
                );
            } else {
                assert!(
                    (p_bilinear[idx] - bilinear(pt)).abs() < 1e-13,
                    "interior vertex {} mismatch: {} vs {}",
                    idx,
                    p_bilinear[idx],
                    bilinear(pt)
                );
            }
        }

        // Homogeneous-Dirichlet coarse Q1 field: preserves boundary zeros and exact Q1 energy.
        let mut is_coarse_boundary = vec![false; n_coarse];
        for &v in coarse_mesh.boundary_vertices() {
            is_coarse_boundary[v.0] = true;
        }
        let x_zero_bc: Vec<f64> = coarse_mesh
            .vertices()
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                if is_coarse_boundary[i] {
                    0.0
                } else {
                    (1.3 * p.x - 0.7 * p.y).sin() + 0.5
                }
            })
            .collect();
        let p_zero_bc = mg.prolongate(level, &x_zero_bc).unwrap();
        for &v in fine_mesh.boundary_vertices() {
            assert_eq!(p_zero_bc[v.0], 0.0);
        }
        let a_coarse = mg.level_matrix(level).unwrap();
        let a_fine = mg.level_matrix(level + 1).unwrap();
        let energy_coarse = dot(&x_zero_bc, &a_coarse.mul(&x_zero_bc).unwrap());
        let energy_fine = dot(&p_zero_bc, &a_fine.mul(&p_zero_bc).unwrap());
        assert!(
            (energy_coarse - energy_fine).abs() < 1e-12,
            "level {} Q1 energy mismatch: coarse={} fine={}",
            level,
            energy_coarse,
            energy_fine
        );
    }

    // Exact coarse tent function on level 0 (n=2 -> n=4) matches analytically on all vertices.
    let mut tent_coarse = vec![0.0; 9];
    tent_coarse[4] = 3.5;
    let tent_fine = mg.prolongate(0, &tent_coarse).unwrap();
    for (idx, &pt) in mg.level_mesh(1).unwrap().vertices().iter().enumerate() {
        let expected = 3.5 * (1.0 - (2.0 * pt.x - 1.0).abs()) * (1.0 - (2.0 * pt.y - 1.0).abs());
        assert!(
            (tent_fine[idx] - expected).abs() < 1e-14,
            "tent mismatch at vertex {}: {} vs {}",
            idx,
            tent_fine[idx],
            expected
        );
    }
}

#[test]
fn v_cycle_reduces_residual_monotonically() {
    let mg = QuadMultigridHierarchy::new(2, 4).unwrap();
    let finest = mg.num_levels() - 1;
    let (a, rhs) = assemble_homogeneous_dirichlet_poisson(&mg);

    let mut x = vec![0.0; rhs.len()];
    let mut prev_res = true_residual_norm(&a, &rhs, &x);
    let initial_res = prev_res;

    for cycle in 1..=6 {
        mg.v_cycle(finest, &rhs, &mut x, 1, 1).unwrap();
        let res = true_residual_norm(&a, &rhs, &x);
        assert!(
            res < prev_res * 0.15,
            "cycle {} did not contract residual strongly: prev={} curr={}",
            cycle,
            prev_res,
            res
        );
        prev_res = res;
    }
    assert!(prev_res < initial_res * 1e-8);

    // Also verify monotonic residual contraction from an arbitrary initial guess and rough RHS.
    let rough_rhs: Vec<f64> = (0..rhs.len()).map(|i| ((i as f64) * 1.13).sin()).collect();
    let mut rough_x: Vec<f64> = (0..rhs.len())
        .map(|i| 0.4 * ((i as f64) * 0.71).cos())
        .collect();
    let mut prev_rough = true_residual_norm(&a, &rough_rhs, &rough_x);
    for cycle in 1..=5 {
        mg.v_cycle(finest, &rough_rhs, &mut rough_x, 1, 1).unwrap();
        let res = true_residual_norm(&a, &rough_rhs, &rough_x);
        assert!(
            res < prev_rough * 0.15,
            "rough cycle {} did not contract residual: prev={} curr={}",
            cycle,
            prev_rough,
            res
        );
        prev_rough = res;
    }
}

#[test]
fn multigrid_pcg_achieves_h_independent_iterations_and_matches_cg() {
    let options = CgOptions {
        max_iterations: 10000,
        relative_tolerance: 1e-10,
        absolute_tolerance: 1e-12,
    };

    let mut prev_l2: Option<f64> = None;
    for &(num_levels, n) in &[(3usize, 8usize), (4, 16), (5, 32)] {
        let mg = QuadMultigridHierarchy::new(2, num_levels).unwrap();
        assert_eq!(mg.finest_mesh().cells().len(), n * n);

        let (a, rhs) = assemble_homogeneous_dirichlet_poisson(&mg);
        let (cg_sol, cg_report) = conjugate_gradient(&a, &rhs, options).unwrap();
        let (mg_sol, mg_report) = mg.solve_pcg(&rhs, options).unwrap();

        assert!(
            mg_report.iterations <= 12,
            "n={} took {} PCG iterations (expected <= 12)",
            n,
            mg_report.iterations
        );
        assert!(
            mg_report.iterations <= cg_report.iterations,
            "n={}: MG-PCG ({}) should not exceed CG ({})",
            n,
            mg_report.iterations,
            cg_report.iterations
        );
        if n >= 16 {
            assert!(
                mg_report.iterations < cg_report.iterations,
                "n={}: MG-PCG ({}) should beat unpreconditioned CG ({})",
                n,
                mg_report.iterations,
                cg_report.iterations
            );
        }

        let max_diff = cg_sol
            .iter()
            .zip(&mg_sol)
            .fold(0.0_f64, |m, (c, p)| m.max((c - p).abs()));
        assert!(
            max_diff < 1e-8,
            "n={}: MG-PCG vs CG max difference {}",
            n,
            max_diff
        );

        let actual_res = true_residual_norm(&a, &rhs, &mg_sol);
        assert!(
            (mg_report.residual_norm - actual_res).abs() < 1e-13,
            "reported residual {} != true residual {}",
            mg_report.residual_norm,
            actual_res
        );

        let (l2, h1) = quad::errors(mg.finest_mesh(), &mg_sol, exact, gradient).unwrap();
        assert!(h1.is_finite() && h1 > 0.0);
        if let Some(coarse_l2) = prev_l2 {
            let ratio = coarse_l2 / l2;
            assert!(
                ratio > 3.5,
                "n={}: expected O(h^2) L2 convergence ratio > 3.5, got {}",
                n,
                ratio
            );
        }
        prev_l2 = Some(l2);
        if n == 32 {
            assert!(l2 < 2e-3, "n=32 L2 error too large: {}", l2);
        }
    }
}

#[test]
fn smoothers_reduce_error_and_reject_invalid_inputs() {
    let mg = QuadMultigridHierarchy::new(2, 3).unwrap();
    let (a, rhs) = assemble_homogeneous_dirichlet_poisson(&mg);
    let n = rhs.len();

    let mut x_jacobi = vec![0.0; n];
    let r0 = true_residual_norm(&a, &rhs, &x_jacobi);
    damped_jacobi_smooth(&a, &rhs, &mut x_jacobi, DEFAULT_JACOBI_OMEGA, 5).unwrap();
    let r_jacobi = true_residual_norm(&a, &rhs, &x_jacobi);
    assert!(r_jacobi < r0);

    let mut x_sgs = vec![0.0; n];
    symmetric_gauss_seidel_smooth(&a, &rhs, &mut x_sgs, 3).unwrap();
    let r_sgs = true_residual_norm(&a, &rhs, &x_sgs);
    assert!(r_sgs < r0);

    // Zero smoothing steps validates inputs and preserves x.
    let snapshot = x_sgs.clone();
    damped_jacobi_smooth(&a, &rhs, &mut x_sgs, DEFAULT_JACOBI_OMEGA, 0).unwrap();
    symmetric_gauss_seidel_smooth(&a, &rhs, &mut x_sgs, 0).unwrap();
    assert_eq!(x_sgs, snapshot);

    // Error handling checks.
    assert!(damped_jacobi_smooth(&a, &rhs, &mut x_jacobi, 0.0, 1).is_err());
    assert!(damped_jacobi_smooth(&a, &rhs, &mut x_jacobi, -0.5, 1).is_err());
    assert!(damped_jacobi_smooth(&a, &rhs, &mut x_jacobi, f64::NAN, 1).is_err());
    assert!(damped_jacobi_smooth(&a, &[0.0], &mut x_jacobi, DEFAULT_JACOBI_OMEGA, 1).is_err());
    assert!(symmetric_gauss_seidel_smooth(&a, &rhs, &mut [0.0], 1).is_err());

    let mut rect_builder = CooBuilder::new(2, 3);
    rect_builder.add(0, 0, 1.0).unwrap();
    let rect = rect_builder.into_csr().unwrap();
    assert!(damped_jacobi_smooth(&rect, &[1.0, 2.0], &mut [0.0, 0.0], 0.5, 1).is_err());
    assert!(symmetric_gauss_seidel_smooth(&rect, &[1.0, 2.0], &mut [0.0, 0.0], 1).is_err());

    let mut bad_diag_builder = CooBuilder::new(2, 2);
    bad_diag_builder.add(0, 0, 2.0).unwrap();
    bad_diag_builder.add(1, 1, 0.0).unwrap();
    let bad_diag = bad_diag_builder.into_csr().unwrap();
    assert!(damped_jacobi_smooth(&bad_diag, &[1.0, 1.0], &mut [0.0, 0.0], 0.5, 1).is_err());
    assert!(symmetric_gauss_seidel_smooth(&bad_diag, &[1.0, 1.0], &mut [0.0, 0.0], 1).is_err());
}

#[test]
fn v_cycle_preconditioner_is_symmetric_positive_definite() {
    let mg = QuadMultigridHierarchy::new(2, 4).unwrap();
    let finest = mg.num_levels() - 1;
    let n = mg.finest_mesh().vertices().len();

    let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41 + 0.2).sin()).collect();
    let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.63 - 0.5).cos()).collect();
    let mut bu = vec![0.0; n];
    let mut bv = vec![0.0; n];
    mg.v_cycle(finest, &u, &mut bu, 1, 1).unwrap();
    mg.v_cycle(finest, &v, &mut bv, 1, 1).unwrap();

    let u_bv = dot(&u, &bv);
    let bu_v = dot(&bu, &v);
    assert!(
        (u_bv - bu_v).abs() < 1e-13,
        "V-cycle operator is not symmetric: <u, Bv>={} != <Bu, v>={}",
        u_bv,
        bu_v
    );
    assert!(dot(&u, &bu) > 0.0);
    assert!(dot(&v, &bv) > 0.0);
}

#[test]
fn solve_pcg_handles_zero_rhs_and_rejects_invalid_inputs() {
    let mg = QuadMultigridHierarchy::new(2, 3).unwrap();
    let n = mg.finest_mesh().vertices().len();
    let zero_rhs = vec![0.0; n];
    let (sol, report) = mg.solve_pcg(&zero_rhs, CgOptions::default()).unwrap();
    assert_eq!(sol, zero_rhs);
    assert_eq!(report.iterations, 0);
    assert_eq!(report.residual_norm, 0.0);

    assert!(mg.solve_pcg(&[1.0], CgOptions::default()).is_err());
    assert!(mg
        .solve_pcg(&vec![f64::NAN; n], CgOptions::default())
        .is_err());
    assert!(mg
        .solve_pcg(
            &vec![1.0; n],
            CgOptions {
                relative_tolerance: -1e-6,
                ..CgOptions::default()
            }
        )
        .is_err());
    assert!(mg
        .solve_pcg(
            &vec![1.0; n],
            CgOptions {
                max_iterations: 0,
                ..CgOptions::default()
            }
        )
        .is_err());
}
