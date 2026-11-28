//! Contract and convergence tests for `fe_system_3d`: `VectorHexDofHandler`,
//! 3D Lamé validation, and 3D linear elasticity on `HexMesh`.
use dealii_rust::{
    base::Point3,
    fe_system::LameParameters,
    fe_system_3d::{
        assemble_elasticity_3d, elasticity_3d_errors, validate_lame_3d, VectorHexDofHandler,
    },
    hex::HexMesh,
    lac::{conjugate_gradient, CgOptions, CsrMatrix},
};

fn warped_2x2x2_hex_mesh() -> HexMesh {
    let base = HexMesh::unit_cube(2).unwrap();
    let vertices = base
        .vertices()
        .iter()
        .map(|p| Point3 {
            x: p.x + 0.05 * p.y * p.z,
            y: p.y + 0.10 * p.x * p.z,
            z: p.z + 0.15 * p.x * p.y,
        })
        .collect();
    HexMesh::new(vertices, base.cells().to_vec()).unwrap()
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

fn solve_elasticity_3d_dirichlet<F, B>(
    mesh: &HexMesh,
    degree: usize,
    lame: LameParameters,
    body_force: B,
    boundary_value: F,
) -> (VectorHexDofHandler, Vec<f64>)
where
    F: Fn(Point3) -> [f64; 3],
    B: Fn(Point3) -> [f64; 3],
{
    let dofs = VectorHexDofHandler::new(mesh, degree, 3).unwrap();
    let (a, b) = assemble_elasticity_3d(mesh, &dofs, lame, body_force).unwrap();
    if a.rows() <= 500 {
        assert_matrix_symmetric(&a, 1e-12);
    }

    let dirichlet: Vec<(usize, f64)> = dofs
        .all_boundary_dofs()
        .into_iter()
        .map(|(gdof, comp)| {
            let pt = dofs.scalar_dofs().dof_points()[gdof / dofs.n_components()];
            (gdof, boundary_value(pt)[comp])
        })
        .collect();
    let (a_bc, b_bc) = a.with_dirichlet(&b, &dirichlet).unwrap();
    let (u, _) = conjugate_gradient(
        &a_bc,
        &b_bc,
        CgOptions {
            max_iterations: (dofs.dof_count() * 10).max(2000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    (dofs, u)
}

#[test]
fn elasticity_3d_rejects_invalid_inputs() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    assert!(VectorHexDofHandler::new(&mesh, 1, 0).is_err());
    assert!(VectorHexDofHandler::new(&mesh, 0, 3).is_err());

    let dofs1 = VectorHexDofHandler::new(&mesh, 1, 1).unwrap();
    let dofs2 = VectorHexDofHandler::new(&mesh, 1, 2).unwrap();
    let dofs3 = VectorHexDofHandler::new(&mesh, 1, 3).unwrap();
    assert!(dofs3.cell_dofs(mesh.cells().len()).is_err());

    let lame = LameParameters::new(1.0, 1.0).unwrap();
    assert!(assemble_elasticity_3d(&mesh, &dofs1, lame, |_| [0.0; 3]).is_err());
    assert!(assemble_elasticity_3d(&mesh, &dofs2, lame, |_| [0.0; 3]).is_err());

    // 3D coercivity checks: mu > 0 and 3 * lambda + 2 * mu > 0.
    // Note that lambda = -0.8, mu = 1.0 passes 2D (lambda + mu = 0.2 > 0)
    // yet must fail 3D (3 * lambda + 2 * mu = -0.4 <= 0).
    let bad_lames = [
        LameParameters {
            lambda: 1.0,
            mu: 0.0,
        },
        LameParameters {
            lambda: 1.0,
            mu: -0.5,
        },
        LameParameters {
            lambda: -0.8,
            mu: 1.0,
        },
        LameParameters {
            lambda: -2.0 / 3.0,
            mu: 1.0,
        },
        LameParameters {
            lambda: f64::NAN,
            mu: 1.0,
        },
        LameParameters {
            lambda: 1.0,
            mu: f64::INFINITY,
        },
        LameParameters {
            lambda: 0.0,
            mu: f64::MAX,
        },
    ];
    for &bad in &bad_lames {
        assert!(validate_lame_3d(bad).is_err());
        assert!(assemble_elasticity_3d(&mesh, &dofs3, bad, |_| [0.0; 3]).is_err());
    }
    // Negative lambda within 3D bulk stability (3 * (-0.5) + 2 * 1.0 = 0.5 > 0) is valid.
    assert!(validate_lame_3d(LameParameters {
        lambda: -0.5,
        mu: 1.0
    })
    .is_ok());

    // Mismatched mesh and nonfinite body force.
    let other_mesh = HexMesh::unit_cube(1).unwrap();
    assert!(assemble_elasticity_3d(&other_mesh, &dofs3, lame, |_| [0.0; 3]).is_err());
    assert!(assemble_elasticity_3d(&mesh, &dofs3, lame, |_| [0.0, f64::NAN, 0.0]).is_err());

    // Error evaluation rejections.
    let u = vec![0.0; dofs3.dof_count()];
    assert!(elasticity_3d_errors(
        &mesh,
        &dofs2,
        &vec![0.0; dofs2.dof_count()],
        |_| [0.0; 3],
        |_| [[0.0; 3]; 3]
    )
    .is_err());
    assert!(
        elasticity_3d_errors(&other_mesh, &dofs3, &u, |_| [0.0; 3], |_| [[0.0; 3]; 3]).is_err()
    );
    assert!(elasticity_3d_errors(&mesh, &dofs3, &[0.0], |_| [0.0; 3], |_| [[0.0; 3]; 3]).is_err());
    let mut bad_u = u.clone();
    bad_u[0] = f64::INFINITY;
    assert!(elasticity_3d_errors(&mesh, &dofs3, &bad_u, |_| [0.0; 3], |_| [[0.0; 3]; 3]).is_err());
    assert!(elasticity_3d_errors(
        &mesh,
        &dofs3,
        &u,
        |_| [0.0, 0.0, f64::NAN],
        |_| [[0.0; 3]; 3]
    )
    .is_err());
    assert!(elasticity_3d_errors(
        &mesh,
        &dofs3,
        &u,
        |_| [0.0; 3],
        |_| [[0.0, 0.0, 0.0], [0.0, f64::NAN, 0.0], [0.0, 0.0, 0.0]]
    )
    .is_err());
}

#[test]
fn vector_hex_dof_handler_interleaving_and_boundary_maps() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let dofs = VectorHexDofHandler::new(&mesh, 2, 3).unwrap();
    assert_eq!(dofs.n_components(), 3);
    assert_eq!(dofs.dof_count(), dofs.scalar_dofs().dof_count() * 3);

    for c in 0..mesh.cells().len() {
        let sc = dofs.scalar_dofs().cell_dofs(c).unwrap();
        let vc = dofs.cell_dofs(c).unwrap();
        assert_eq!(vc.len(), sc.len() * 3);
        for (i, &s) in sc.iter().enumerate() {
            for comp in 0..3 {
                assert_eq!(vc[i * 3 + comp], s * 3 + comp);
            }
        }
    }

    assert!(dofs.boundary_dofs_for_component(3).is_empty());
    let all = dofs.all_boundary_dofs();
    assert_eq!(all.len(), dofs.scalar_dofs().boundary_dofs().len() * 3);
    for comp in 0..3 {
        let for_comp = dofs.boundary_dofs_for_component(comp);
        let filtered: Vec<usize> = all
            .iter()
            .filter(|&&(_, c)| c == comp)
            .map(|&(d, _)| d)
            .collect();
        assert_eq!(for_comp, filtered);
    }
    assert!(all.windows(2).all(|w| w[0].0 < w[1].0));
}

#[test]
fn elasticity_3d_all_six_rigid_body_modes_have_zero_strain_energy() {
    let lame = LameParameters::new(1.7, 1.2).unwrap();
    let meshes = [HexMesh::unit_cube(2).unwrap(), warped_2x2x2_hex_mesh()];

    let modes: [(&str, fn(Point3) -> [f64; 3]); 7] = [
        ("translation_x", |_| [1.0, 0.0, 0.0]),
        ("translation_y", |_| [0.0, 1.0, 0.0]),
        ("translation_z", |_| [0.0, 0.0, 1.0]),
        ("rotation_x", |p| [0.0, -p.z, p.y]),
        ("rotation_y", |p| [p.z, 0.0, -p.x]),
        ("rotation_z", |p| [-p.y, p.x, 0.0]),
        ("combined_rigid_body", |p| {
            [
                0.4 + 0.8 * p.z - 1.2 * p.y,
                -0.3 - 0.5 * p.z + 1.2 * p.x,
                0.6 + 0.5 * p.y - 0.8 * p.x,
            ]
        }),
    ];

    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        for degree in [1usize, 2usize].iter().copied() {
            let dofs = VectorHexDofHandler::new(mesh, degree, 3).unwrap();
            let (a, rhs) = assemble_elasticity_3d(mesh, &dofs, lame, |_| [0.0; 3]).unwrap();
            assert!(rhs.iter().all(|&v| v == 0.0));
            assert_matrix_symmetric(&a, 1e-12);

            let n_scalar = dofs.scalar_dofs().dof_count();
            for &(name, mode) in &modes {
                let mut u = vec![0.0; dofs.dof_count()];
                for s in 0..n_scalar {
                    let v = mode(dofs.scalar_dofs().dof_points()[s]);
                    u[3 * s] = v[0];
                    u[3 * s + 1] = v[1];
                    u[3 * s + 2] = v[2];
                }
                let au = a.mul(&u).unwrap();
                let energy: f64 = u.iter().zip(&au).map(|(ui, aui)| ui * aui).sum();
                let max_res = au.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
                assert!(
                    energy.abs() < 1e-11,
                    "mesh {} Q{} mode {} strain energy too large: {}",
                    mesh_idx,
                    degree,
                    name,
                    energy
                );
                assert!(
                    max_res < 1e-11,
                    "mesh {} Q{} mode {} residual too large: {}",
                    mesh_idx,
                    degree,
                    name,
                    max_res
                );
            }
        }
    }
}

#[test]
fn elasticity_3d_q2_reproduces_quadratic_displacement_exactly() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let lame = LameParameters::new(1.5, 0.8).unwrap();

    // u_0 = x^2 - 2xy + 3yz + z^2 + x - y + 0.5z + 0.25
    // u_1 = 2x^2 + xy - y^2 + xz - 2z^2 - x + 2y - z + 0.1
    // u_2 = -x^2 + 2xz + y^2 - 3yz + 2z^2 + 0.5x - y + 3z - 0.5
    let exact = |p: Point3| -> [f64; 3] {
        [
            p.x * p.x - 2.0 * p.x * p.y + 3.0 * p.y * p.z + p.z * p.z + p.x - p.y
                + 0.5 * p.z
                + 0.25,
            2.0 * p.x * p.x + p.x * p.y - p.y * p.y + p.x * p.z - 2.0 * p.z * p.z - p.x + 2.0 * p.y
                - p.z
                + 0.1,
            -p.x * p.x + 2.0 * p.x * p.z + p.y * p.y - 3.0 * p.y * p.z
                + 2.0 * p.z * p.z
                + 0.5 * p.x
                - p.y
                + 3.0 * p.z
                - 0.5,
        ]
    };
    let exact_grad = |p: Point3| -> [[f64; 3]; 3] {
        [
            [
                2.0 * p.x - 2.0 * p.y + 1.0,
                -2.0 * p.x + 3.0 * p.z - 1.0,
                3.0 * p.y + 2.0 * p.z + 0.5,
            ],
            [
                4.0 * p.x + p.y + p.z - 1.0,
                p.x - 2.0 * p.y + 2.0,
                p.x - 4.0 * p.z - 1.0,
            ],
            [
                -2.0 * p.x + 2.0 * p.z + 0.5,
                2.0 * p.y - 3.0 * p.z - 1.0,
                2.0 * p.x - 3.0 * p.y + 4.0 * p.z + 3.0,
            ],
        ]
    };
    // -div(sigma(u)) = -mu * laplacian(u) - (lambda + mu) * grad(div(u))
    // laplacian(u) = (4, -2, 4), div(u) = 5x - 7y + 4z + 6 => grad(div(u)) = (5, -7, 4)
    let f = [
        -(5.0 * lame.lambda + 9.0 * lame.mu),
        7.0 * lame.lambda + 9.0 * lame.mu,
        -(4.0 * lame.lambda + 8.0 * lame.mu),
    ];

    let (dofs, u) = solve_elasticity_3d_dirichlet(&mesh, 2, lame, |_| f, exact);
    let (l2, h1) = elasticity_3d_errors(&mesh, &dofs, &u, exact, exact_grad).unwrap();
    assert!(
        l2 < 1e-10,
        "Q2 must reproduce 3D quadratic displacement: L2={}",
        l2
    );
    assert!(
        h1 < 1e-9,
        "Q2 must reproduce 3D quadratic gradient: H1={}",
        h1
    );
}

#[test]
fn elasticity_3d_q1_and_q2_converge_under_refinement() {
    let lame = LameParameters::from_young_poisson(10.0, 0.3).unwrap();
    let pi = std::f64::consts::PI;

    let exact = |p: Point3| -> [f64; 3] {
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        let sz = (pi * p.z).sin();
        [sx * sy * sz, sx * cy * sz, cx * sy * sz]
    };
    let exact_grad = |p: Point3| -> [[f64; 3]; 3] {
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        let sz = (pi * p.z).sin();
        let cz = (pi * p.z).cos();
        [
            [pi * cx * sy * sz, pi * sx * cy * sz, pi * sx * sy * cz],
            [pi * cx * cy * sz, -pi * sx * sy * sz, pi * sx * cy * cz],
            [-pi * sx * sy * sz, pi * cx * cy * sz, pi * cx * sy * cz],
        ]
    };
    let body_force = |p: Point3| -> [f64; 3] {
        let pi2 = pi * pi;
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        let sz = (pi * p.z).sin();
        let cz = (pi * p.z).cos();
        let a = lame.lambda + 4.0 * lame.mu;
        let b = lame.lambda + lame.mu;
        [
            pi2 * sy * (a * sx * sz + b * (cx * sz + sx * cz)),
            pi2 * cy * (a * sx * sz - b * cx * (sz + cz)),
            pi2 * sy * (a * cx * sz + b * (sx - cx) * cz),
        ]
    };

    let solve_errors = |degree: usize, n: usize| -> (f64, f64) {
        let mesh = HexMesh::unit_cube(n).unwrap();
        let (dofs, u) = solve_elasticity_3d_dirichlet(&mesh, degree, lame, body_force, exact);
        elasticity_3d_errors(&mesh, &dofs, &u, exact, exact_grad).unwrap()
    };

    let (q1_l2_4, q1_h1_4) = solve_errors(1, 4);
    let (q1_l2_8, q1_h1_8) = solve_errors(1, 8);
    let q1_l2_ratio = q1_l2_4 / q1_l2_8;
    let q1_h1_ratio = q1_h1_4 / q1_h1_8;
    assert!(
        q1_l2_ratio > 3.5 && q1_l2_ratio < 4.7,
        "Q1 L2 convergence ratio expected ~4, got {} ({} -> {})",
        q1_l2_ratio,
        q1_l2_4,
        q1_l2_8
    );
    assert!(
        q1_h1_ratio > 1.7 && q1_h1_ratio < 2.3,
        "Q1 H1 convergence ratio expected ~2, got {} ({} -> {})",
        q1_h1_ratio,
        q1_h1_4,
        q1_h1_8
    );

    let (q2_l2_2, q2_h1_2) = solve_errors(2, 2);
    let (q2_l2_4, q2_h1_4) = solve_errors(2, 4);
    let q2_l2_ratio = q2_l2_2 / q2_l2_4;
    let q2_h1_ratio = q2_h1_2 / q2_h1_4;
    assert!(
        q2_l2_ratio > 6.5 && q2_l2_ratio < 9.5,
        "Q2 L2 convergence ratio expected ~8, got {} ({} -> {})",
        q2_l2_ratio,
        q2_l2_2,
        q2_l2_4
    );
    assert!(
        q2_h1_ratio > 3.5 && q2_h1_ratio < 4.6,
        "Q2 H1 convergence ratio expected ~4, got {} ({} -> {})",
        q2_h1_ratio,
        q2_h1_2,
        q2_h1_4
    );
}
