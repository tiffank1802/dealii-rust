//! Contract and convergence tests for higher-order scalar Lagrange finite
//! elements (`FE_Q(p)` 2D/3D and `FE_SimplexP(p)` 2D/3D, RFC-0009 / ADR-0012).
use dealii_rust::{
    base::{Point2, Point3},
    grid::Mesh2,
    hex::HexMesh,
    high_order::{
        assemble_poisson_hex_q, assemble_poisson_quad_q, assemble_poisson_tet_p,
        assemble_poisson_tri_p, gauss_legendre_1d, gauss_lobatto_1d, hex_q_errors, quad_q_errors,
        tet_p_errors, tri_p_errors, FeQ2d, FeQ3d, FeSimplexP2d, FeSimplexP3d, HexDofHandler,
        QuadDofHandler, TetDofHandler, TriangleDofHandler,
    },
    lac::{conjugate_gradient, CgOptions},
    quad::QuadMesh,
    tetra::TetMesh,
};

fn p2(x: f64, y: f64) -> Point2 {
    Point2::new(x, y).unwrap()
}

fn p3(x: f64, y: f64, z: f64) -> Point3 {
    Point3::new(x, y, z).unwrap()
}

#[test]
fn gauss_legendre_and_lobatto_integrate_monomials_exactly() {
    assert!(gauss_legendre_1d(0).is_err());
    assert!(gauss_lobatto_1d(1).is_err());

    for n in 1..=7 {
        let q = gauss_legendre_1d(n).unwrap();
        assert_eq!(q.len(), n);
        // Exact up to degree 2n - 1
        for deg in 0..=(2 * n - 1) {
            let approx: f64 = q
                .iter()
                .map(|pt| pt.weight * pt.point.powi(deg as i32))
                .sum();
            let exact = 1.0 / (deg as f64 + 1.0);
            assert!(
                (approx - exact).abs() < 1e-13,
                "GL({}) deg {}: {} vs {}",
                n,
                deg,
                approx,
                exact
            );
        }
    }

    for n in 2..=7 {
        let q = gauss_lobatto_1d(n).unwrap();
        assert_eq!(q.len(), n);
        assert_eq!(q[0].point, 0.0);
        assert_eq!(q[n - 1].point, 1.0);
        // Symmetric nodes
        for k in 0..n {
            assert!((q[k].point + q[n - 1 - k].point - 1.0).abs() < 1e-14);
        }
        // Exact up to degree 2n - 3
        for deg in 0..=(2 * n - 3) {
            let approx: f64 = q
                .iter()
                .map(|pt| pt.weight * pt.point.powi(deg as i32))
                .sum();
            let exact = 1.0 / (deg as f64 + 1.0);
            assert!(
                (approx - exact).abs() < 1e-13,
                "GLL({}) deg {}: {} vs {}",
                n,
                deg,
                approx,
                exact
            );
        }
    }
}

#[test]
fn fe_q_2d_and_3d_nodality_partition_of_unity_and_gradients() {
    assert!(FeQ2d::new(0).is_err());
    assert!(FeQ3d::new(0).is_err());

    let eps = 1e-6;
    for deg in 1..=4 {
        let fe = FeQ2d::new(deg).unwrap();
        assert_eq!(fe.dof_count(), (deg + 1) * (deg + 1));
        for (i, &sp) in fe.support_points().iter().enumerate() {
            let vals = fe.shape_values(sp);
            for (j, &v) in vals.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-13);
            }
        }
        let sample = p2(0.37, 0.61);
        let vals = fe.shape_values(sample);
        assert!((vals.iter().sum::<f64>() - 1.0).abs() < 1e-13);
        let grads = fe.reference_gradients(sample);
        let gsum_x: f64 = grads.iter().map(|g| g[0]).sum();
        let gsum_y: f64 = grads.iter().map(|g| g[1]).sum();
        assert!(gsum_x.abs() < 1e-12 && gsum_y.abs() < 1e-12);
        // Finite-difference check
        let vx_p = fe.shape_values(p2(sample.x + eps, sample.y));
        let vx_m = fe.shape_values(p2(sample.x - eps, sample.y));
        let vy_p = fe.shape_values(p2(sample.x, sample.y + eps));
        let vy_m = fe.shape_values(p2(sample.x, sample.y - eps));
        for i in 0..fe.dof_count() {
            let fd_x = (vx_p[i] - vx_m[i]) / (2.0 * eps);
            let fd_y = (vy_p[i] - vy_m[i]) / (2.0 * eps);
            assert!((grads[i][0] - fd_x).abs() < 1e-7);
            assert!((grads[i][1] - fd_y).abs() < 1e-7);
        }
    }

    for deg in 1..=3 {
        let fe = FeQ3d::new(deg).unwrap();
        assert_eq!(fe.dof_count(), (deg + 1).pow(3));
        for (i, &sp) in fe.support_points().iter().enumerate() {
            let vals = fe.shape_values(sp);
            for (j, &v) in vals.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-13);
            }
        }
        let sample = p3(0.29, 0.53, 0.71);
        let vals = fe.shape_values(sample);
        assert!((vals.iter().sum::<f64>() - 1.0).abs() < 1e-13);
        let grads = fe.reference_gradients(sample);
        for d in 0..3 {
            let gsum: f64 = grads.iter().map(|g| g[d]).sum();
            assert!(gsum.abs() < 1e-12);
        }
    }
}

#[test]
fn fe_simplex_p_2d_and_3d_nodality_partition_of_unity_and_gradients() {
    assert!(FeSimplexP2d::new(0).is_err());
    assert!(FeSimplexP2d::new(4).is_err());
    assert!(FeSimplexP3d::new(0).is_err());
    assert!(FeSimplexP3d::new(4).is_err());

    let eps = 1e-6;
    for (deg, count) in [(1, 3), (2, 6), (3, 10)] {
        let fe = FeSimplexP2d::new(deg).unwrap();
        assert_eq!(fe.dof_count(), count);
        for (i, &sp) in fe.support_points().iter().enumerate() {
            let vals = fe.shape_values(sp);
            for (j, &v) in vals.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-13);
            }
        }
        let sample = p2(0.23, 0.41);
        assert!((fe.shape_values(sample).iter().sum::<f64>() - 1.0).abs() < 1e-13);
        let grads = fe.reference_gradients(sample);
        let vx_p = fe.shape_values(p2(sample.x + eps, sample.y));
        let vx_m = fe.shape_values(p2(sample.x - eps, sample.y));
        let vy_p = fe.shape_values(p2(sample.x, sample.y + eps));
        let vy_m = fe.shape_values(p2(sample.x, sample.y - eps));
        for i in 0..count {
            assert!((grads[i][0] - (vx_p[i] - vx_m[i]) / (2.0 * eps)).abs() < 1e-7);
            assert!((grads[i][1] - (vy_p[i] - vy_m[i]) / (2.0 * eps)).abs() < 1e-7);
        }
    }

    for (deg, count) in [(1, 4), (2, 10), (3, 20)] {
        let fe = FeSimplexP3d::new(deg).unwrap();
        assert_eq!(fe.dof_count(), count);
        for (i, &sp) in fe.support_points().iter().enumerate() {
            let vals = fe.shape_values(sp);
            for (j, &v) in vals.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-13);
            }
        }
        let sample = p3(0.19, 0.27, 0.31);
        assert!((fe.shape_values(sample).iter().sum::<f64>() - 1.0).abs() < 1e-13);
        let grads = fe.reference_gradients(sample);
        let vx_p = fe.shape_values(p3(sample.x + eps, sample.y, sample.z));
        let vx_m = fe.shape_values(p3(sample.x - eps, sample.y, sample.z));
        let vy_p = fe.shape_values(p3(sample.x, sample.y + eps, sample.z));
        let vy_m = fe.shape_values(p3(sample.x, sample.y - eps, sample.z));
        let vz_p = fe.shape_values(p3(sample.x, sample.y, sample.z + eps));
        let vz_m = fe.shape_values(p3(sample.x, sample.y, sample.z - eps));
        for i in 0..count {
            assert!((grads[i][0] - (vx_p[i] - vx_m[i]) / (2.0 * eps)).abs() < 1e-7);
            assert!((grads[i][1] - (vy_p[i] - vy_m[i]) / (2.0 * eps)).abs() < 1e-7);
            assert!((grads[i][2] - (vz_p[i] - vz_m[i]) / (2.0 * eps)).abs() < 1e-7);
        }
    }
}

#[test]
fn quad_q_patch_reproduction_and_spectral_p_convergence() {
    let mesh = QuadMesh::unit_square(3).unwrap();

    // Exact reproduction of degree-3 polynomial u = x^3 - 2 x^2 y + y^3 with Q3
    let u_poly = |p: Point2| p.x.powi(3) - 2.0 * p.x * p.x * p.y + p.y.powi(3);
    let g_poly = |p: Point2| {
        [
            3.0 * p.x * p.x - 4.0 * p.x * p.y,
            -2.0 * p.x * p.x + 3.0 * p.y * p.y,
        ]
    };
    let f_poly = |p: Point2| -(6.0 * p.x - 4.0 * p.y + 6.0 * p.y);

    let dofs = QuadDofHandler::new(&mesh, 3).unwrap();
    let (a, b) = assemble_poisson_quad_q(&mesh, &dofs, f_poly).unwrap();
    let dirichlet: Vec<(usize, f64)> = dofs
        .boundary_dofs()
        .iter()
        .map(|&d| (d, u_poly(dofs.dof_points()[d])))
        .collect();
    let (a, b) = a.with_dirichlet(&b, &dirichlet).unwrap();
    let (u, _) = conjugate_gradient(
        &a,
        &b,
        CgOptions {
            max_iterations: 2000,
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    let (l2, h1) = quad_q_errors(&mesh, &dofs, &u, u_poly, g_poly).unwrap();
    assert!(l2 < 1e-11, "Q3 must reproduce cubic exactly: L2={}", l2);
    assert!(h1 < 1e-10, "Q3 must reproduce cubic gradient: H1={}", h1);

    // Spectral p-convergence on sin(pi x) sin(pi y)
    let pi = std::f64::consts::PI;
    let exact = |p: Point2| (pi * p.x).sin() * (pi * p.y).sin();
    let grad = |p: Point2| {
        [
            pi * (pi * p.x).cos() * (pi * p.y).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).cos(),
        ]
    };
    let source = |p: Point2| 2.0 * pi * pi * exact(p);
    let mut prev_l2 = f64::INFINITY;
    for deg in 1..=4 {
        let dh = QuadDofHandler::new(&mesh, deg).unwrap();
        let (a, b) = assemble_poisson_quad_q(&mesh, &dh, source).unwrap();
        let bc: Vec<(usize, f64)> = dh
            .boundary_dofs()
            .iter()
            .map(|&d| (d, exact(dh.dof_points()[d])))
            .collect();
        let (a, b) = a.with_dirichlet(&b, &bc).unwrap();
        let (sol, _) = conjugate_gradient(
            &a,
            &b,
            CgOptions {
                max_iterations: 4000,
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )
        .unwrap();
        let (err_l2, _) = quad_q_errors(&mesh, &dh, &sol, exact, grad).unwrap();
        assert!(
            err_l2 < 0.1 * prev_l2,
            "Q{} L2={} vs prev={}",
            deg,
            err_l2,
            prev_l2
        );
        prev_l2 = err_l2;
    }
    assert!(prev_l2 < 2e-5, "Q4 on 3x3 mesh L2={}", prev_l2);
}

#[test]
fn tri_p2_and_p3_patch_reproduction_and_higher_order_convergence() {
    let mesh = Mesh2::unit_square(3).unwrap();

    // P3 reproduces degree-3 polynomial exactly
    let u_poly = |p: Point2| p.x.powi(3) - 2.0 * p.x * p.x * p.y + p.y.powi(3);
    let g_poly = |p: Point2| {
        [
            3.0 * p.x * p.x - 4.0 * p.x * p.y,
            -2.0 * p.x * p.x + 3.0 * p.y * p.y,
        ]
    };
    let f_poly = |p: Point2| -(6.0 * p.x + 2.0 * p.y);

    let dofs3 = TriangleDofHandler::new(&mesh, 3).unwrap();
    let (a, b) = assemble_poisson_tri_p(&mesh, &dofs3, f_poly).unwrap();
    let bc: Vec<(usize, f64)> = dofs3
        .boundary_dofs()
        .iter()
        .map(|&d| (d, u_poly(dofs3.dof_points()[d])))
        .collect();
    let (a, b) = a.with_dirichlet(&b, &bc).unwrap();
    let (u, _) = conjugate_gradient(
        &a,
        &b,
        CgOptions {
            max_iterations: 2000,
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    let (l2, h1) = tri_p_errors(&mesh, &dofs3, &u, u_poly, g_poly).unwrap();
    assert!(l2 < 1e-11, "P3 must reproduce cubic exactly: L2={}", l2);
    assert!(h1 < 1e-10, "P3 must reproduce cubic gradient: H1={}", h1);

    // P2 h-convergence rate: L2 ~ O(h^3) (ratio ~ 8), H1 ~ O(h^2) (ratio ~ 4)
    let pi = std::f64::consts::PI;
    let exact = |p: Point2| (pi * p.x).sin() * (pi * p.y).sin();
    let grad = |p: Point2| {
        [
            pi * (pi * p.x).cos() * (pi * p.y).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).cos(),
        ]
    };
    let source = |p: Point2| 2.0 * pi * pi * exact(p);

    let solve_p2 = |n: usize| -> (f64, f64) {
        let m = Mesh2::unit_square(n).unwrap();
        let dh = TriangleDofHandler::new(&m, 2).unwrap();
        let (a, b) = assemble_poisson_tri_p(&m, &dh, source).unwrap();
        let bc: Vec<(usize, f64)> = dh
            .boundary_dofs()
            .iter()
            .map(|&d| (d, exact(dh.dof_points()[d])))
            .collect();
        let (a, b) = a.with_dirichlet(&b, &bc).unwrap();
        let (sol, _) = conjugate_gradient(
            &a,
            &b,
            CgOptions {
                max_iterations: 4000,
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )
        .unwrap();
        tri_p_errors(&m, &dh, &sol, exact, grad).unwrap()
    };
    let (l2_2, h1_2) = solve_p2(2);
    let (l2_4, h1_4) = solve_p2(4);
    assert!(
        l2_2 / l2_4 > 6.5,
        "P2 L2 ratio expected ~8, got {}",
        l2_2 / l2_4
    );
    assert!(
        h1_2 / h1_4 > 3.5,
        "P2 H1 ratio expected ~4, got {}",
        h1_2 / h1_4
    );
}

#[test]
fn hex_q2_and_q3_patch_reproduction_and_3d_convergence() {
    let mesh = HexMesh::unit_cube(2).unwrap();

    // Q2 reproduces quadratic u = x^2 + 2y^2 + 3z^2 - xy + yz exactly
    let u_poly = |p: Point3| p.x * p.x + 2.0 * p.y * p.y + 3.0 * p.z * p.z - p.x * p.y + p.y * p.z;
    let g_poly = |p: Point3| [2.0 * p.x - p.y, 4.0 * p.y - p.x + p.z, 6.0 * p.z + p.y];
    let f_poly = |_p: Point3| -12.0;

    let dofs2 = HexDofHandler::new(&mesh, 2).unwrap();
    let (a, b) = assemble_poisson_hex_q(&mesh, &dofs2, f_poly).unwrap();
    let bc: Vec<(usize, f64)> = dofs2
        .boundary_dofs()
        .iter()
        .map(|&d| (d, u_poly(dofs2.dof_points()[d])))
        .collect();
    let (a, b) = a.with_dirichlet(&b, &bc).unwrap();
    let (u, _) = conjugate_gradient(
        &a,
        &b,
        CgOptions {
            max_iterations: 2000,
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    let (l2, h1) = hex_q_errors(&mesh, &dofs2, &u, u_poly, g_poly).unwrap();
    assert!(
        l2 < 1e-11,
        "Hex Q2 must reproduce quadratic exactly: L2={}",
        l2
    );
    assert!(
        h1 < 1e-10,
        "Hex Q2 must reproduce quadratic gradient: H1={}",
        h1
    );

    // Q3 on 2x2x2 cube reproduces cubic x^3 + y^3 + z^3 exactly (exercises 3D
    // shared face interior DoFs with orientation alignment!)
    let u_cub = |p: Point3| p.x.powi(3) + p.y.powi(3) + p.z.powi(3);
    let g_cub = |p: Point3| [3.0 * p.x * p.x, 3.0 * p.y * p.y, 3.0 * p.z * p.z];
    let f_cub = |p: Point3| -6.0 * (p.x + p.y + p.z);

    let dofs3 = HexDofHandler::new(&mesh, 3).unwrap();
    let (a3, b3) = assemble_poisson_hex_q(&mesh, &dofs3, f_cub).unwrap();
    let bc3: Vec<(usize, f64)> = dofs3
        .boundary_dofs()
        .iter()
        .map(|&d| (d, u_cub(dofs3.dof_points()[d])))
        .collect();
    let (a3, b3) = a3.with_dirichlet(&b3, &bc3).unwrap();
    let (u3, _) = conjugate_gradient(
        &a3,
        &b3,
        CgOptions {
            max_iterations: 3000,
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    let (l2_3, h1_3) = hex_q_errors(&mesh, &dofs3, &u3, u_cub, g_cub).unwrap();
    assert!(
        l2_3 < 1e-10,
        "Hex Q3 must reproduce cubic exactly: L2={}",
        l2_3
    );
    assert!(
        h1_3 < 1e-9,
        "Hex Q3 must reproduce cubic gradient: H1={}",
        h1_3
    );
}

#[test]
fn tet_p2_and_p3_patch_reproduction() {
    let mesh = TetMesh::unit_cube(2).unwrap();

    // P2 reproduces quadratic u = x^2 + 2y^2 + 3z^2 - xy + yz exactly
    let u_q = |p: Point3| p.x * p.x + 2.0 * p.y * p.y + 3.0 * p.z * p.z - p.x * p.y + p.y * p.z;
    let g_q = |p: Point3| [2.0 * p.x - p.y, 4.0 * p.y - p.x + p.z, 6.0 * p.z + p.y];
    let f_q = |_p: Point3| -12.0;

    let dofs2 = TetDofHandler::new(&mesh, 2).unwrap();
    let (a2, b2) = assemble_poisson_tet_p(&mesh, &dofs2, f_q).unwrap();
    let bc2: Vec<(usize, f64)> = dofs2
        .boundary_dofs()
        .iter()
        .map(|&d| (d, u_q(dofs2.dof_points()[d])))
        .collect();
    let (a2, b2) = a2.with_dirichlet(&b2, &bc2).unwrap();
    let (u2, _) = conjugate_gradient(
        &a2,
        &b2,
        CgOptions {
            max_iterations: 2000,
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    let (l2_2, h1_2) = tet_p_errors(&mesh, &dofs2, &u2, u_q, g_q).unwrap();
    assert!(l2_2 < 1e-11, "Tet P2 must reproduce quadratic: L2={}", l2_2);
    assert!(
        h1_2 < 1e-10,
        "Tet P2 must reproduce quadratic grad: H1={}",
        h1_2
    );

    // P3 reproduces cubic u = x^3 + y^3 + z^3 - x^2 y exactly (exercises face-centre DoFs!)
    let u_c = |p: Point3| p.x.powi(3) + p.y.powi(3) + p.z.powi(3) - p.x * p.x * p.y;
    let g_c = |p: Point3| {
        [
            3.0 * p.x * p.x - 2.0 * p.x * p.y,
            3.0 * p.y * p.y - p.x * p.x,
            3.0 * p.z * p.z,
        ]
    };
    let f_c = |p: Point3| -(6.0 * p.x + 6.0 * p.y + 6.0 * p.z - 2.0 * p.y);

    let dofs3 = TetDofHandler::new(&mesh, 3).unwrap();
    let (a3, b3) = assemble_poisson_tet_p(&mesh, &dofs3, f_c).unwrap();
    let bc3: Vec<(usize, f64)> = dofs3
        .boundary_dofs()
        .iter()
        .map(|&d| (d, u_c(dofs3.dof_points()[d])))
        .collect();
    let (a3, b3) = a3.with_dirichlet(&b3, &bc3).unwrap();
    let (u3, _) = conjugate_gradient(
        &a3,
        &b3,
        CgOptions {
            max_iterations: 4000,
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    let (l2_3, h1_3) = tet_p_errors(&mesh, &dofs3, &u3, u_c, g_c).unwrap();
    assert!(l2_3 < 1e-10, "Tet P3 must reproduce cubic: L2={}", l2_3);
    assert!(h1_3 < 1e-9, "Tet P3 must reproduce cubic grad: H1={}", h1_3);
}
