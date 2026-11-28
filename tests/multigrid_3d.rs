use dealii_rust::{
    base::Point3,
    elliptic_hex::assemble_poisson_homogeneous,
    grid::CellId,
    hex::{self, HexMesh},
    lac::{conjugate_gradient, CgOptions, CsrMatrix},
    multigrid_3d::{
        prolongation_matrix_unit_cube, prolongation_matrix_unit_cube_unconstrained,
        GeometricMultigrid3d, Multigrid3dConfig,
    },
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

fn l2_error_hex<F: Fn(Point3) -> f64>(mesh: &HexMesh, solution: &[f64], exact_fn: F) -> f64 {
    let mut l2_sq = 0.0;
    for (cell_idx, cell) in mesh.cells().iter().enumerate() {
        let cell_hex = mesh.hex(CellId(cell_idx)).unwrap();
        for q in hex_degree_5().iter() {
            let p = cell_hex.map(q.point).unwrap();
            let det = cell_hex.determinant(q.point).unwrap();
            let shape = hex::shape_values(q.point);
            let mut uh = 0.0;
            for i in 0..8 {
                uh += shape[i] * solution[cell[i].0];
            }
            let diff = uh - exact_fn(p);
            l2_sq += diff * diff * q.weight * det;
        }
    }
    l2_sq.sqrt()
}

#[test]
fn multigrid_3d_prolongation_reproduces_linear_functions_and_galerkin_energy() {
    let p_2_to_4 = prolongation_matrix_unit_cube(2).unwrap();
    assert_eq!(p_2_to_4.rows(), 125);
    assert_eq!(p_2_to_4.cols(), 27);

    let p_4_to_8 = prolongation_matrix_unit_cube(4).unwrap();
    assert_eq!(p_4_to_8.rows(), 729);
    assert_eq!(p_4_to_8.cols(), 125);

    let mg = GeometricMultigrid3d::new_poisson_unit_cube(3, Multigrid3dConfig::default()).unwrap();
    let trilinear = |p: Point3| {
        1.2 + 2.3 * p.x - 0.7 * p.y + 4.1 * p.z + 0.5 * p.x * p.y - 0.3 * p.y * p.z
            + 0.9 * p.x * p.z
            + 0.2 * p.x * p.y * p.z
    };

    // Unconstrained prolongation reproduces trilinear functions on all vertices including boundary.
    let coarse_0 = mg.level_mesh(0).unwrap();
    let fine_1 = mg.level_mesh(1).unwrap();
    let p_unconstrained = prolongation_matrix_unit_cube_unconstrained(2).unwrap();
    let x_coarse_tri: Vec<f64> = coarse_0.vertices().iter().map(|&p| trilinear(p)).collect();
    let x_fine_unconstrained = p_unconstrained.mul(&x_coarse_tri).unwrap();
    for (idx, &pt) in fine_1.vertices().iter().enumerate() {
        assert!(
            (x_fine_unconstrained[idx] - trilinear(pt)).abs() < 1e-13,
            "unconstrained vertex {} mismatch: {} vs {}",
            idx,
            x_fine_unconstrained[idx],
            trilinear(pt)
        );
    }

    for level in 0..(mg.levels() - 1) {
        let coarse_mesh = mg.level_mesh(level).unwrap();
        let fine_mesh = mg.level_mesh(level + 1).unwrap();
        let n_coarse = coarse_mesh.vertices().len();
        let n_fine = fine_mesh.vertices().len();

        // Adjointness: <P x, y> == <x, R y>.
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

        // Dirichlet-consistent prolongation reproduces linear/trilinear functions
        // on all interior fine vertices and zeroes boundary rows.
        let x_tri: Vec<f64> = coarse_mesh
            .vertices()
            .iter()
            .map(|&p| trilinear(p))
            .collect();
        let p_tri = mg.prolongate(level, &x_tri).unwrap();
        let mut is_fine_boundary = vec![false; n_fine];
        for &v in fine_mesh.boundary_vertices() {
            is_fine_boundary[v.0] = true;
        }
        for (idx, &pt) in fine_mesh.vertices().iter().enumerate() {
            if is_fine_boundary[idx] {
                assert!(
                    p_tri[idx].abs() < 1e-15,
                    "boundary row {} was not zeroed: {}",
                    idx,
                    p_tri[idx]
                );
            } else {
                assert!(
                    (p_tri[idx] - trilinear(pt)).abs() < 1e-13,
                    "interior vertex {} mismatch: {} vs {}",
                    idx,
                    p_tri[idx],
                    trilinear(pt)
                );
            }
        }

        // Galerkin energy preservation on the homogeneous Dirichlet subspace:
        // <x_c, A_c x_c> == <P x_c, A_f P x_c>.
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
                    (1.3 * p.x - 0.7 * p.y + 0.5 * p.z).sin() + 0.4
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
            "level {} Q1 Galerkin energy mismatch: coarse={} fine={}",
            level,
            energy_coarse,
            energy_fine
        );
    }

    // Coarse tent function on level 0 (n=2 -> n=4): vertex (1, 1, 1) is index 13.
    let mut tent_coarse = vec![0.0; 27];
    tent_coarse[13] = 3.5;
    let tent_fine = mg.prolongate(0, &tent_coarse).unwrap();
    for (idx, &pt) in mg.level_mesh(1).unwrap().vertices().iter().enumerate() {
        let expected = 3.5
            * (1.0 - (2.0 * pt.x - 1.0).abs())
            * (1.0 - (2.0 * pt.y - 1.0).abs())
            * (1.0 - (2.0 * pt.z - 1.0).abs());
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
fn multigrid_3d_v_cycle_is_symmetric_and_spd() {
    let mg = GeometricMultigrid3d::new_poisson_unit_cube(3, Multigrid3dConfig::default()).unwrap();
    let n = mg.fine_matrix().rows();

    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41 + 0.2).sin()).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.63 - 0.5).cos()).collect();

    let mx = mg.v_cycle(&x).unwrap();
    let my = mg.apply(&y).unwrap();

    let lhs = dot(&mx, &y);
    let rhs = dot(&x, &my);
    assert!(
        (lhs - rhs).abs() < 1e-12,
        "V-cycle operator is not symmetric: <M^-1 x, y>={} != <x, M^-1 y>={}",
        lhs,
        rhs
    );

    let x_mx = dot(&mx, &x);
    let y_my = dot(&my, &y);
    assert!(x_mx > 0.0, "expected <M^-1 x, x> > 0, got {}", x_mx);
    assert!(y_my > 0.0, "expected <M^-1 y, y> > 0, got {}", y_my);

    // Also verify symmetry and positivity on strictly interior vectors.
    let mut is_boundary = vec![false; n];
    for &v in mg.fine_mesh().boundary_vertices() {
        is_boundary[v.0] = true;
    }
    let x_int: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| if is_boundary[i] { 0.0 } else { v })
        .collect();
    let y_int: Vec<f64> = y
        .iter()
        .enumerate()
        .map(|(i, &v)| if is_boundary[i] { 0.0 } else { v })
        .collect();
    let mx_int = mg.v_cycle(&x_int).unwrap();
    let my_int = mg.v_cycle(&y_int).unwrap();
    assert!((dot(&mx_int, &y_int) - dot(&x_int, &my_int)).abs() < 1e-12);
    assert!(dot(&mx_int, &x_int) > 0.0);
    assert!(dot(&my_int, &y_int) > 0.0);
}

#[test]
fn multigrid_3d_pcg_achieves_mesh_independent_iterations() {
    let options = CgOptions {
        max_iterations: 10000,
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-14,
    };

    let mut prev_l2: Option<f64> = None;
    for &(levels, n) in &[(2usize, 4usize), (3usize, 8usize)] {
        let mg = GeometricMultigrid3d::new_poisson_unit_cube(levels, Multigrid3dConfig::default())
            .unwrap();
        assert_eq!(mg.levels(), levels);
        assert_eq!(mg.fine_mesh().cells().len(), n * n * n);

        let (a, rhs) = assemble_poisson_homogeneous(mg.fine_mesh(), source).unwrap();
        assert_eq!(a.rows(), mg.fine_matrix().rows());
        assert_eq!(a.cols(), mg.fine_matrix().cols());

        let (cg_sol, cg_report) = conjugate_gradient(&a, &rhs, options).unwrap();
        let (mg_sol, mg_report) = mg.solve_pcg(&rhs, options).unwrap();

        assert!(
            mg_report.iterations <= 12,
            "n={} took {} MG-PCG iterations (expected <= 12)",
            n,
            mg_report.iterations
        );
        if n == 8 {
            assert!(
                mg_report.iterations < cg_report.iterations,
                "n=8: MG-PCG ({}) should take fewer iterations than unpreconditioned CG ({})",
                mg_report.iterations,
                cg_report.iterations
            );
        }

        let max_diff = cg_sol
            .iter()
            .zip(&mg_sol)
            .fold(0.0_f64, |m, (c, p)| m.max((c - p).abs()));
        assert!(
            max_diff < 1e-10,
            "n={}: MG-PCG vs CG max difference {}",
            n,
            max_diff
        );

        let actual_res = true_residual_norm(&a, &rhs, &mg_sol);
        assert!(
            (mg_report.residual_norm - actual_res).abs() < 1e-12,
            "reported residual {} != true residual {}",
            mg_report.residual_norm,
            actual_res
        );

        let l2 = l2_error_hex(mg.fine_mesh(), &mg_sol, exact);
        assert!(l2.is_finite() && l2 > 0.0);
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
    }
}

#[test]
fn multigrid_3d_rejects_invalid_inputs() {
    let cfg = Multigrid3dConfig::default();

    // Invalid hierarchy parameters and overflows.
    assert!(GeometricMultigrid3d::new_poisson_unit_cube(0, cfg).is_err());
    assert!(GeometricMultigrid3d::new_poisson_unit_cube(1, cfg).is_err());
    assert!(GeometricMultigrid3d::from_base_n(0, 2, cfg).is_err());
    assert!(GeometricMultigrid3d::from_base_n(2, 1, cfg).is_err());
    assert!(GeometricMultigrid3d::from_base_n(1, 100, cfg).is_err());
    assert!(GeometricMultigrid3d::from_base_n(usize::MAX, 2, cfg).is_err());

    assert!(prolongation_matrix_unit_cube(0).is_err());
    assert!(prolongation_matrix_unit_cube(usize::MAX).is_err());
    assert!(prolongation_matrix_unit_cube_unconstrained(0).is_err());

    // Invalid config parameters.
    assert!(GeometricMultigrid3d::new_poisson_unit_cube(
        2,
        Multigrid3dConfig {
            damping: 0.0,
            ..cfg
        }
    )
    .is_err());
    assert!(GeometricMultigrid3d::new_poisson_unit_cube(
        2,
        Multigrid3dConfig {
            damping: 2.0,
            ..cfg
        }
    )
    .is_err());
    assert!(GeometricMultigrid3d::new_poisson_unit_cube(
        2,
        Multigrid3dConfig {
            damping: f64::NAN,
            ..cfg
        }
    )
    .is_err());
    assert!(GeometricMultigrid3d::new_poisson_unit_cube(
        2,
        Multigrid3dConfig {
            coarse_tol: -1e-6,
            ..cfg
        }
    )
    .is_err());
    assert!(GeometricMultigrid3d::new_poisson_unit_cube(
        2,
        Multigrid3dConfig {
            coarse_tol: f64::INFINITY,
            ..cfg
        }
    )
    .is_err());
    assert!(GeometricMultigrid3d::new_poisson_unit_cube(
        2,
        Multigrid3dConfig {
            coarse_max_iters: 0,
            ..cfg
        }
    )
    .is_err());

    // Invalid level queries and vector inputs on a valid hierarchy.
    let mg = GeometricMultigrid3d::new_poisson_unit_cube(2, cfg).unwrap();
    let n_fine = mg.fine_matrix().rows();
    assert_eq!(n_fine, 125);
    assert!(mg.level_mesh(2).is_err());
    assert!(mg.level_matrix(2).is_err());
    assert!(mg.prolongation_matrix(1).is_err());
    assert!(mg.restriction_matrix(1).is_err());
    assert!(mg.prolongate(1, &vec![0.0; 125]).is_err());
    assert!(mg.restrict(1, &vec![0.0; 125]).is_err());
    assert!(mg.prolongate(0, &[0.0]).is_err());
    assert!(mg.restrict(0, &[0.0]).is_err());
    assert!(mg.prolongate(0, &vec![f64::NAN; 27]).is_err());
    assert!(mg.restrict(0, &vec![f64::INFINITY; 125]).is_err());

    assert!(mg.v_cycle(&[0.0; 10]).is_err());
    assert!(mg.v_cycle(&vec![f64::NAN; n_fine]).is_err());
    assert!(mg.apply(&[0.0; 10]).is_err());
    assert!(mg.apply(&vec![f64::INFINITY; n_fine]).is_err());

    let mut x = vec![0.0; n_fine];
    assert!(mg.v_cycle_from(2, &vec![0.0; n_fine], &mut x).is_err());
    assert!(mg.v_cycle_from(1, &[0.0; 27], &mut x).is_err());
    assert!(mg
        .v_cycle_from(1, &vec![0.0; n_fine], &mut [0.0; 27])
        .is_err());
    x[0] = f64::NAN;
    assert!(mg.v_cycle_from(1, &vec![0.0; n_fine], &mut x).is_err());

    assert!(mg.solve_pcg(&[1.0], CgOptions::default()).is_err());
    assert!(mg
        .solve_pcg(&vec![f64::NAN; n_fine], CgOptions::default())
        .is_err());
    assert!(mg
        .solve_pcg(
            &vec![1.0; n_fine],
            CgOptions {
                relative_tolerance: -1e-6,
                ..CgOptions::default()
            }
        )
        .is_err());
    assert!(mg
        .solve_pcg(
            &vec![1.0; n_fine],
            CgOptions {
                max_iterations: 0,
                ..CgOptions::default()
            }
        )
        .is_err());

    // Non-symmetric smoothing config must be rejected by solve_pcg.
    let asym_mg = GeometricMultigrid3d::new_poisson_unit_cube(
        2,
        Multigrid3dConfig {
            pre_smoothing_steps: 2,
            post_smoothing_steps: 1,
            ..cfg
        },
    )
    .unwrap();
    assert!(asym_mg
        .solve_pcg(&vec![1.0; n_fine], CgOptions::default())
        .is_err());
}
