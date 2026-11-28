use dealii_rust::{
    base::Point3,
    grid::{CellId, VertexId},
    hex::HexMesh,
    high_order::{FeQ3d, HexDofHandler},
    lac::{conjugate_gradient_jacobi, CgOptions, CooBuilder, JacobiPreconditioner},
    mapping_q_3d::{
        apply_curved_dirichlet_3d, assemble_poisson_curved_3d, curved_dof_points_3d,
        poisson_curved_3d_errors, spherical_octant_shell_hex_mesh, CylindricalManifold3d,
        FlatManifold3d, Manifold3d, MappingQ3d, SphericalManifold3d,
    },
};
use std::f64::consts::PI;

fn radius(p: Point3) -> f64 {
    (p.x * p.x + p.y * p.y + p.z * p.z).sqrt()
}

fn harmonic_u(p: Point3) -> f64 {
    1.0 / radius(p)
}

fn harmonic_grad(p: Point3) -> [f64; 3] {
    let r = radius(p);
    let inv_r3 = 1.0 / (r * r * r);
    [-p.x * inv_r3, -p.y * inv_r3, -p.z * inv_r3]
}

#[test]
fn mapping_q_3d_spherical_shell_volume_converges_with_degree() {
    let r_in: f64 = 1.0;
    let r_out: f64 = 2.0;
    let exact_volume = (1.0 / 8.0) * (4.0 / 3.0) * PI * (r_out.powi(3) - r_in.powi(3));

    let mesh = spherical_octant_shell_hex_mesh(r_in, r_out, 2, 2).unwrap();
    let manifold = SphericalManifold3d {
        center: Point3::new(0.0, 0.0, 0.0).unwrap(),
    };

    let m1 = MappingQ3d::new_from_manifold(&mesh, 1, &manifold).unwrap();
    let m2 = MappingQ3d::new_from_manifold(&mesh, 2, &manifold).unwrap();
    let m3 = MappingQ3d::new_from_manifold(&mesh, 3, &manifold).unwrap();

    let err1 = (m1.mesh_volume().unwrap() - exact_volume).abs();
    let err2 = (m2.mesh_volume().unwrap() - exact_volume).abs();
    let err3 = (m3.mesh_volume().unwrap() - exact_volume).abs();

    assert!(
        err3 < 3e-5,
        "Q3 spherical octant shell volume error too large: {}",
        err3
    );
    assert!(
        err2 < err1 * 0.05,
        "Q2 volume error ({}) should dramatically beat Q1 ({})",
        err2,
        err1
    );
    assert!(
        err3 < err2 * 0.05,
        "Q3 volume error ({}) should dramatically beat Q2 ({})",
        err3,
        err2
    );
}

#[test]
fn mapping_q_3d_flat_manifold_matches_trilinear_hex() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let flat = FlatManifold3d;
    assert_eq!(
        flat.project_point(Point3 {
            x: 1.2,
            y: -0.5,
            z: 3.0
        }),
        Point3 {
            x: 1.2,
            y: -0.5,
            z: 3.0
        }
    );

    let m1 = MappingQ3d::new_from_manifold(&mesh, 1, &flat).unwrap();
    let m2 = MappingQ3d::new_from_manifold(&mesh, 2, &flat).unwrap();

    assert_eq!(m1.degree(), 1);
    assert_eq!(m2.degree(), 2);
    assert_eq!(m1.cell_count(), mesh.cells().len());
    assert_eq!(m2.cell_count(), mesh.cells().len());
    assert!((m1.mesh_volume().unwrap() - 1.0).abs() < 1e-13);
    assert!((m2.mesh_volume().unwrap() - 1.0).abs() < 1e-13);

    let xi = Point3::new(0.25, 0.6, 0.85).unwrap();
    for c in 0..mesh.cells().len() {
        let hex = mesh.hex(CellId(c)).unwrap();
        let p_hex = hex.map(xi).unwrap();
        let j_hex = hex.jacobian(xi).unwrap();

        for mapping in [&m1, &m2] {
            let p_map = mapping.transform_point(c, xi).unwrap();
            assert!((p_map.x - p_hex.x).abs() < 1e-13);
            assert!((p_map.y - p_hex.y).abs() < 1e-13);
            assert!((p_map.z - p_hex.z).abs() < 1e-13);

            let j_map = mapping.jacobian(c, xi).unwrap();
            for row in 0..3 {
                for col in 0..3 {
                    assert!((j_map[row][col] - j_hex[row][col]).abs() < 1e-13);
                }
            }

            let (det, inv) = mapping.jacobian_det_and_inv(c, xi).unwrap();
            assert!((det - 0.125).abs() < 1e-13);
            for row in 0..3 {
                for col in 0..3 {
                    let prod = j_map[row][0] * inv[0][col]
                        + j_map[row][1] * inv[1][col]
                        + j_map[row][2] * inv[2][col];
                    let expected = if row == col { 1.0 } else { 0.0 };
                    assert!((prod - expected).abs() < 1e-12);
                }
            }
        }
    }

    // Also test a warped (non-affine) trilinear hex with FlatManifold3d Q2.
    let warped_vertices = vec![
        Point3::new(0.0, 0.0, 0.0).unwrap(),
        Point3::new(1.2, 0.1, 0.0).unwrap(),
        Point3::new(1.1, 1.3, 0.2).unwrap(),
        Point3::new(0.0, 1.0, 0.1).unwrap(),
        Point3::new(0.1, 0.0, 1.1).unwrap(),
        Point3::new(1.3, 0.2, 1.0).unwrap(),
        Point3::new(1.0, 1.1, 1.4).unwrap(),
        Point3::new(0.0, 1.2, 1.2).unwrap(),
    ];
    let warped_mesh = HexMesh::new(
        warped_vertices,
        vec![[
            VertexId(0),
            VertexId(1),
            VertexId(2),
            VertexId(3),
            VertexId(4),
            VertexId(5),
            VertexId(6),
            VertexId(7),
        ]],
    )
    .unwrap();
    let warped_map = MappingQ3d::new_from_manifold(&warped_mesh, 2, &flat).unwrap();
    let hex0 = warped_mesh.hex(CellId(0)).unwrap();
    let p_hex = hex0.map(xi).unwrap();
    let p_map = warped_map.transform_point(0, xi).unwrap();
    assert!((p_map.x - p_hex.x).abs() < 1e-13);
    assert!((p_map.y - p_hex.y).abs() < 1e-13);
    assert!((p_map.z - p_hex.z).abs() < 1e-13);
}

#[test]
fn mapping_q_3d_curved_poisson_converges_high_order() {
    let mesh = spherical_octant_shell_hex_mesh(1.0, 2.0, 2, 2).unwrap();
    let manifold = SphericalManifold3d {
        center: Point3::new(0.0, 0.0, 0.0).unwrap(),
    };

    let solve_degree = |degree: usize| -> (f64, f64) {
        let mapping = MappingQ3d::new_from_manifold(&mesh, degree, &manifold).unwrap();
        let dofs = HexDofHandler::new(&mesh, degree).unwrap();
        let (a, b) = assemble_poisson_curved_3d(&mesh, &dofs, &mapping, |_| 0.0).unwrap();
        let (a, b) = apply_curved_dirichlet_3d(&dofs, &mapping, &a, &b, harmonic_u).unwrap();
        let jacobi = JacobiPreconditioner::new(&a).unwrap();
        let (u, _) = conjugate_gradient_jacobi(
            &a,
            &b,
            &jacobi,
            CgOptions {
                max_iterations: (dofs.dof_count() * 20).max(2000),
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )
        .unwrap();
        poisson_curved_3d_errors(&mesh, &dofs, &mapping, &u, harmonic_u, harmonic_grad).unwrap()
    };

    let (l2_q1, h1_q1) = solve_degree(1);
    let (l2_q2, h1_q2) = solve_degree(2);
    let (l2_q3, h1_q3) = solve_degree(3);

    assert!(
        l2_q2 < l2_q1 * 0.25,
        "Q2 L2 error ({:.4e}) should dramatically outperform Q1 ({:.4e})",
        l2_q2,
        l2_q1
    );
    assert!(
        l2_q3 < l2_q2 * 0.25,
        "Q3 L2 error ({:.4e}) should dramatically outperform Q2 ({:.4e})",
        l2_q3,
        l2_q2
    );
    assert!(
        h1_q2 < h1_q1 * 0.35,
        "Q2 H1 error ({:.4e}) should dramatically outperform Q1 ({:.4e})",
        h1_q2,
        h1_q1
    );
    assert!(
        h1_q3 < h1_q2 * 0.35,
        "Q3 H1 error ({:.4e}) should dramatically outperform Q2 ({:.4e})",
        h1_q3,
        h1_q2
    );
    assert!(
        l2_q3 < 1e-3,
        "Q3 L2 error unexpectedly large: {:.4e}",
        l2_q3
    );
    assert!(
        h1_q3 < 1e-2,
        "Q3 H1 error unexpectedly large: {:.4e}",
        h1_q3
    );
}

#[test]
fn mapping_q_3d_rejects_invalid_inputs() {
    let flat = FlatManifold3d;
    let p0 = Point3::new(1.0, 0.0, 0.0).unwrap();
    let p1 = Point3::new(0.0, 1.0, 0.0).unwrap();

    // Manifold3d intermediate_point rejections.
    assert!(flat.intermediate_point(&[], &[]).is_err());
    assert!(flat.intermediate_point(&[p0, p1], &[1.0]).is_err());
    assert!(flat.intermediate_point(&[p0, p1], &[0.0, 0.0]).is_err());
    assert!(flat.intermediate_point(&[p0, p1], &[1.0, -1.0]).is_err());
    assert!(flat
        .intermediate_point(&[p0, p1], &[0.5, f64::NAN])
        .is_err());
    assert!(flat
        .intermediate_point(
            &[
                Point3 {
                    x: f64::NAN,
                    y: 0.0,
                    z: 0.0
                },
                p1
            ],
            &[0.5, 0.5]
        )
        .is_err());

    assert!(SphericalManifold3d::new(Point3 {
        x: f64::INFINITY,
        y: 0.0,
        z: 0.0
    })
    .is_err());
    let sphere = SphericalManifold3d::new(Point3::new(0.0, 0.0, 0.0).unwrap()).unwrap();
    // Point at center (< 1e-14).
    assert!(sphere
        .intermediate_point(&[Point3::new(0.0, 0.0, 0.0).unwrap(), p0], &[0.5, 0.5])
        .is_err());
    assert!(sphere
        .intermediate_point(&[Point3::new(1e-15, 0.0, 0.0).unwrap(), p0], &[0.5, 0.5])
        .is_err());
    // Antipodal cancellation.
    assert!(sphere
        .intermediate_point(&[p0, Point3::new(-1.0, 0.0, 0.0).unwrap()], &[0.5, 0.5])
        .is_err());

    // CylindricalManifold3d invalid inputs.
    assert!(
        CylindricalManifold3d::new(Point3::new(0.0, 0.0, 0.0).unwrap(), [0.0, 0.0, 0.0]).is_err()
    );
    assert!(
        CylindricalManifold3d::new(Point3::new(0.0, 0.0, 0.0).unwrap(), [f64::NAN, 0.0, 1.0])
            .is_err()
    );
    let cyl =
        CylindricalManifold3d::new(Point3::new(0.0, 0.0, 0.0).unwrap(), [0.0, 0.0, 1.0]).unwrap();
    assert!(cyl
        .intermediate_point(&[p0, Point3::new(-1.0, 0.0, 0.0).unwrap()], &[0.5, 0.5])
        .is_err());

    // spherical_octant_shell_hex_mesh invalid inputs.
    assert!(spherical_octant_shell_hex_mesh(1.0, 2.0, 0, 2).is_err());
    assert!(spherical_octant_shell_hex_mesh(1.0, 2.0, 2, 0).is_err());
    assert!(spherical_octant_shell_hex_mesh(0.0, 2.0, 2, 2).is_err());
    assert!(spherical_octant_shell_hex_mesh(-1.0, 2.0, 2, 2).is_err());
    assert!(spherical_octant_shell_hex_mesh(2.0, 1.0, 2, 2).is_err());
    assert!(spherical_octant_shell_hex_mesh(1.0, f64::NAN, 2, 2).is_err());

    // MappingQ3d invalid inputs.
    let cube = HexMesh::unit_cube(1).unwrap();
    assert!(MappingQ3d::new_from_manifold(&cube, 0, &flat).is_err());
    assert!(MappingQ3d::new(1, vec![]).is_err());
    assert!(MappingQ3d::new(2, vec![vec![p0; 8]]).is_err());

    // Inverted Q1 hex control points.
    let fe1 = FeQ3d::new(1).unwrap();
    let mut inverted_q1: Vec<Point3> = fe1.support_points().to_vec();
    for pt in &mut inverted_q1 {
        pt.z = 1.0 - pt.z;
    }
    assert!(MappingQ3d::new(1, vec![inverted_q1]).is_err());

    let map1 = MappingQ3d::new_from_manifold(&cube, 1, &flat).unwrap();
    let xi = Point3::new(0.5, 0.5, 0.5).unwrap();
    assert!(map1.cell_support_points(1).is_err());
    assert!(map1.transform_point(1, xi).is_err());
    assert!(map1.jacobian(1, xi).is_err());
    assert!(map1.jacobian_det_and_inv(1, xi).is_err());
    assert!(map1
        .transform_point(
            0,
            Point3 {
                x: f64::NAN,
                y: 0.0,
                z: 0.0
            }
        )
        .is_err());

    // Solver / error / Dirichlet mismatches.
    let cube2 = HexMesh::unit_cube(2).unwrap();
    let dofs1 = HexDofHandler::new(&cube, 1).unwrap();
    let dofs2 = HexDofHandler::new(&cube2, 1).unwrap();
    assert!(assemble_poisson_curved_3d(&cube2, &dofs1, &map1, |_| 0.0).is_err());
    assert!(assemble_poisson_curved_3d(&cube, &dofs2, &map1, |_| 0.0).is_err());
    assert!(assemble_poisson_curved_3d(&cube, &dofs1, &map1, |_| f64::NAN).is_err());

    let (mat, rhs) = assemble_poisson_curved_3d(&cube, &dofs1, &map1, |_| 1.0).unwrap();
    assert!(apply_curved_dirichlet_3d(&dofs2, &map1, &mat, &rhs, |_| 0.0).is_err());
    assert!(apply_curved_dirichlet_3d(&dofs1, &map1, &mat, &rhs, |_| f64::INFINITY).is_err());
    let wrong_mat = CooBuilder::new(2, 2).into_csr().unwrap();
    assert!(apply_curved_dirichlet_3d(&dofs1, &map1, &wrong_mat, &[0.0, 0.0], |_| 0.0).is_err());

    let sol = vec![0.0; dofs1.dof_count()];
    assert!(
        poisson_curved_3d_errors(&cube, &dofs1, &map1, &[0.0], harmonic_u, harmonic_grad).is_err()
    );
    assert!(poisson_curved_3d_errors(
        &cube,
        &dofs1,
        &map1,
        &vec![f64::NAN; dofs1.dof_count()],
        harmonic_u,
        harmonic_grad
    )
    .is_err());
    assert!(
        poisson_curved_3d_errors(&cube2, &dofs1, &map1, &sol, harmonic_u, harmonic_grad).is_err()
    );
}

#[test]
fn mapping_q_3d_cylindrical_manifold_mixed_degree_and_physical_gradients() {
    let cyl =
        CylindricalManifold3d::new(Point3::new(1.0, -1.0, 0.0).unwrap(), [0.0, 0.0, 2.0]).unwrap();
    let a = Point3::new(3.0, -1.0, 1.0).unwrap(); // r=2, theta=0, z=1
    let b = Point3::new(1.0, 1.0, 3.0).unwrap(); // r=2, theta=pi/2, z=3
    let mid = cyl.intermediate_point(&[a, b], &[0.5, 0.5]).unwrap();
    let r_mid = (mid.x - 1.0).hypot(mid.y - (-1.0));
    assert!((r_mid - 2.0).abs() < 1e-13);
    assert!((mid.z - 2.0).abs() < 1e-13);
    assert!((mid.x - (1.0 + 2.0_f64.sqrt())).abs() < 1e-13);
    assert!((mid.y - (-1.0 + 2.0_f64.sqrt())).abs() < 1e-13);

    // Mixed FE/mapping degrees: Q2 DoFs on Q3 spherical mapping.
    let mesh = spherical_octant_shell_hex_mesh(1.0, 2.0, 1, 2).unwrap();
    let sphere = SphericalManifold3d::new(Point3::new(0.0, 0.0, 0.0).unwrap()).unwrap();
    let map_q3 = MappingQ3d::new_from_manifold(&mesh, 3, &sphere).unwrap();
    let dofs_q2 = HexDofHandler::new(&mesh, 2).unwrap();
    let pts = curved_dof_points_3d(&dofs_q2, &map_q3).unwrap();
    assert_eq!(pts.len(), dofs_q2.dof_count());

    // Physical gradients reproduce exact constant gradient of linear physical field f(x, y, z) = 3x - 2y + 5z.
    let fe2 = FeQ3d::new(2).unwrap();
    let xi = Point3::new(0.3, 0.4, 0.7).unwrap();
    let nodal_vals: Vec<f64> = fe2
        .support_points()
        .iter()
        .map(|&rp| {
            let p = map_q3.transform_point(0, rp).unwrap();
            3.0 * p.x - 2.0 * p.y + 5.0 * p.z
        })
        .collect();
    let pgrads = map_q3.physical_gradients(0, &fe2, xi).unwrap();
    let mut grad = [0.0; 3];
    for (u, g) in nodal_vals.iter().zip(pgrads.iter()) {
        grad[0] += u * g[0];
        grad[1] += u * g[1];
        grad[2] += u * g[2];
    }
    // Note: Q2 reproduces linear fields only up to the Q3->Q2 geometry difference,
    // while FeQ3d(3) on MappingQ3d(3) reproduces linear physical fields to machine precision!
    let fe3 = FeQ3d::new(3).unwrap();
    let nodal_vals_q3: Vec<f64> = fe3
        .support_points()
        .iter()
        .map(|&rp| {
            let p = map_q3.transform_point(0, rp).unwrap();
            3.0 * p.x - 2.0 * p.y + 5.0 * p.z
        })
        .collect();
    let pgrads_q3 = map_q3.physical_gradients(0, &fe3, xi).unwrap();
    let mut grad_q3 = [0.0; 3];
    for (u, g) in nodal_vals_q3.iter().zip(pgrads_q3.iter()) {
        grad_q3[0] += u * g[0];
        grad_q3[1] += u * g[1];
        grad_q3[2] += u * g[2];
    }
    assert!((grad_q3[0] - 3.0).abs() < 1e-11);
    assert!((grad_q3[1] - (-2.0)).abs() < 1e-11);
    assert!((grad_q3[2] - 5.0).abs() < 1e-11);
    assert!((grad[0] - 3.0).abs() < 5e-2);
}
