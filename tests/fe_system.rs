//! Contract and convergence tests for `fe_system`: `VectorQuadDofHandler`,
//! `LameParameters`, and 2D linear elasticity on `QuadMesh`.
use dealii_rust::{
    base::Point2,
    fe_system::{
        assemble_elasticity_2d, elasticity_2d_errors, LameParameters, VectorQuadDofHandler,
    },
    grid::VertexId,
    lac::{conjugate_gradient, CgOptions, CsrMatrix},
    quad::QuadMesh,
};

fn p2(x: f64, y: f64) -> Point2 {
    Point2::new(x, y).unwrap()
}

fn distorted_2x2_quad_mesh() -> QuadMesh {
    let vertices = vec![
        p2(0.0, 0.0),
        p2(0.52, 0.0),
        p2(1.0, 0.0),
        p2(0.0, 0.48),
        p2(0.55, 0.44),
        p2(1.0, 0.53),
        p2(0.0, 1.0),
        p2(0.46, 1.0),
        p2(1.0, 1.0),
    ];
    let cells = vec![
        [VertexId(0), VertexId(1), VertexId(4), VertexId(3)],
        [VertexId(1), VertexId(2), VertexId(5), VertexId(4)],
        [VertexId(3), VertexId(4), VertexId(7), VertexId(6)],
        [VertexId(4), VertexId(5), VertexId(8), VertexId(7)],
    ];
    QuadMesh::new(vertices, cells).unwrap()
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

fn solve_elasticity_dirichlet<F, B>(
    mesh: &QuadMesh,
    degree: usize,
    lame: LameParameters,
    body_force: B,
    boundary_value: F,
) -> (VectorQuadDofHandler, Vec<f64>)
where
    F: Fn(Point2) -> [f64; 2],
    B: Fn(Point2) -> [f64; 2],
{
    let dofs = VectorQuadDofHandler::new(mesh, degree, 2).unwrap();
    let (a, b) = assemble_elasticity_2d(mesh, &dofs, lame, body_force).unwrap();
    assert_matrix_symmetric(&a, 1e-13);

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
fn elasticity_rejects_invalid_lame_and_components() {
    // LameParameters::new validation
    assert!(LameParameters::new(1.0, 0.0).is_err());
    assert!(LameParameters::new(1.0, -0.5).is_err());
    assert!(LameParameters::new(-1.0, 1.0).is_err());
    assert!(LameParameters::new(-2.0, 1.0).is_err());
    assert!(LameParameters::new(f64::NAN, 1.0).is_err());
    assert!(LameParameters::new(1.0, f64::NAN).is_err());
    assert!(LameParameters::new(f64::INFINITY, 1.0).is_err());
    assert!(LameParameters::new(1.0, f64::NEG_INFINITY).is_err());
    assert!(LameParameters::new(f64::MAX, f64::MAX).is_err());
    // Negative lambda is valid in 2D as long as mu > 0 and lambda + mu > 0.
    assert!(LameParameters::new(-0.25, 1.0).is_ok());

    // LameParameters::from_young_poisson validation
    assert!(LameParameters::from_young_poisson(0.0, 0.25).is_err());
    assert!(LameParameters::from_young_poisson(-10.0, 0.25).is_err());
    assert!(LameParameters::from_young_poisson(f64::NAN, 0.25).is_err());
    assert!(LameParameters::from_young_poisson(f64::INFINITY, 0.25).is_err());
    assert!(LameParameters::from_young_poisson(10.0, -1.0).is_err());
    assert!(LameParameters::from_young_poisson(10.0, -1.2).is_err());
    assert!(LameParameters::from_young_poisson(10.0, 0.5).is_err());
    assert!(LameParameters::from_young_poisson(10.0, 0.6).is_err());
    assert!(LameParameters::from_young_poisson(10.0, f64::NAN).is_err());

    let yp = LameParameters::from_young_poisson(10.0, 0.25).unwrap();
    assert!((yp.mu - 4.0).abs() < 1e-14);
    assert!((yp.lambda - 4.0).abs() < 1e-14);
    assert!(LameParameters::from_young_poisson(10.0, -0.5).is_ok());

    let mesh = QuadMesh::unit_square(2).unwrap();
    assert!(VectorQuadDofHandler::new(&mesh, 1, 0).is_err());
    assert!(VectorQuadDofHandler::new(&mesh, 0, 2).is_err());

    let lame = LameParameters::new(1.0, 1.0).unwrap();
    let dofs1 = VectorQuadDofHandler::new(&mesh, 1, 1).unwrap();
    let dofs3 = VectorQuadDofHandler::new(&mesh, 1, 3).unwrap();
    assert!(assemble_elasticity_2d(&mesh, &dofs1, lame, |_| [0.0, 0.0]).is_err());
    assert!(assemble_elasticity_2d(&mesh, &dofs3, lame, |_| [0.0, 0.0]).is_err());

    let dofs2 = VectorQuadDofHandler::new(&mesh, 1, 2).unwrap();
    // Bypass LameParameters::new via pub fields to verify assembler validation.
    let bad_lame_sum = LameParameters {
        lambda: -2.0,
        mu: 1.0,
    };
    let bad_lame_mu = LameParameters {
        lambda: 1.0,
        mu: 0.0,
    };
    let overflow_lame = LameParameters {
        lambda: 0.0,
        mu: f64::MAX,
    };
    assert!(assemble_elasticity_2d(&mesh, &dofs2, bad_lame_sum, |_| [0.0, 0.0]).is_err());
    assert!(assemble_elasticity_2d(&mesh, &dofs2, bad_lame_mu, |_| [0.0, 0.0]).is_err());
    assert!(assemble_elasticity_2d(&mesh, &dofs2, overflow_lame, |_| [0.0, 0.0]).is_err());

    // Mismatched mesh and nonfinite body force.
    let other_mesh = QuadMesh::unit_square(3).unwrap();
    assert!(assemble_elasticity_2d(&other_mesh, &dofs2, lame, |_| [0.0, 0.0]).is_err());
    assert!(assemble_elasticity_2d(&mesh, &dofs2, lame, |_| [f64::NAN, 0.0]).is_err());

    // Error evaluation rejections.
    let u = vec![0.0; dofs2.dof_count()];
    assert!(elasticity_2d_errors(
        &mesh,
        &dofs1,
        &vec![0.0; dofs1.dof_count()],
        |_| [0.0; 2],
        |_| [[0.0; 2]; 2]
    )
    .is_err());
    assert!(
        elasticity_2d_errors(&other_mesh, &dofs2, &u, |_| [0.0; 2], |_| [[0.0; 2]; 2]).is_err()
    );
    assert!(elasticity_2d_errors(&mesh, &dofs2, &[0.0], |_| [0.0; 2], |_| [[0.0; 2]; 2]).is_err());
    let mut bad_u = u.clone();
    bad_u[0] = f64::INFINITY;
    assert!(elasticity_2d_errors(&mesh, &dofs2, &bad_u, |_| [0.0; 2], |_| [[0.0; 2]; 2]).is_err());
    assert!(
        elasticity_2d_errors(&mesh, &dofs2, &u, |_| [f64::NAN, 0.0], |_| [[0.0; 2]; 2]).is_err()
    );
    assert!(elasticity_2d_errors(
        &mesh,
        &dofs2,
        &u,
        |_| [0.0; 2],
        |_| [[0.0, f64::NAN], [0.0, 0.0]]
    )
    .is_err());
}

#[test]
fn vector_dof_handler_interleaving_and_boundary_maps() {
    let mesh = QuadMesh::unit_square(2).unwrap();
    let dofs = VectorQuadDofHandler::new(&mesh, 2, 3).unwrap();
    assert_eq!(dofs.n_components(), 3);
    assert_eq!(dofs.dof_count(), dofs.scalar_dofs().dof_count() * 3);
    assert!(dofs.cell_dofs(mesh.cells().len()).is_err());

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
fn elasticity_rigid_body_modes_have_zero_strain_energy() {
    let lame = LameParameters::new(1.7, 1.2).unwrap();
    let meshes = [QuadMesh::unit_square(3).unwrap(), distorted_2x2_quad_mesh()];

    let modes: [(&str, fn(Point2) -> [f64; 2]); 4] = [
        ("translation_x", |_| [1.0, 0.0]),
        ("translation_y", |_| [0.0, 1.0]),
        ("rotation", |p| [-p.y, p.x]),
        ("combined_rigid_body", |p| {
            [0.5 - 1.5 * p.y, -0.3 + 1.5 * p.x]
        }),
    ];

    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        for degree in [1usize, 2usize, 3usize].iter().copied() {
            let dofs = VectorQuadDofHandler::new(mesh, degree, 2).unwrap();
            let (a, rhs) = assemble_elasticity_2d(mesh, &dofs, lame, |_| [0.0, 0.0]).unwrap();
            assert!(rhs.iter().all(|&v| v == 0.0));
            assert_matrix_symmetric(&a, 1e-13);

            let n_scalar = dofs.scalar_dofs().dof_count();
            for &(name, mode) in &modes {
                let mut u = vec![0.0; dofs.dof_count()];
                for s in 0..n_scalar {
                    let v = mode(dofs.scalar_dofs().dof_points()[s]);
                    u[2 * s] = v[0];
                    u[2 * s + 1] = v[1];
                }
                let au = a.mul(&u).unwrap();
                let energy: f64 = u.iter().zip(&au).map(|(ui, aui)| ui * aui).sum();
                let max_res = au.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
                assert!(
                    energy.abs() < 1e-12,
                    "mesh {} Q{} mode {} strain energy too large: {}",
                    mesh_idx,
                    degree,
                    name,
                    energy
                );
                assert!(
                    max_res < 1e-12,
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
fn elasticity_q2_reproduces_quadratic_displacement_exactly() {
    let mesh = QuadMesh::unit_square(3).unwrap();
    let lame = LameParameters::new(1.5, 0.8).unwrap();

    // u_x = x^2 - 2xy + 3y^2 + x - y + 0.5
    // u_y = 2x^2 + xy - y^2 - 2x + 3y - 0.25
    let exact = |p: Point2| -> [f64; 2] {
        [
            p.x * p.x - 2.0 * p.x * p.y + 3.0 * p.y * p.y + p.x - p.y + 0.5,
            2.0 * p.x * p.x + p.x * p.y - p.y * p.y - 2.0 * p.x + 3.0 * p.y - 0.25,
        ]
    };
    let exact_grad = |p: Point2| -> [[f64; 2]; 2] {
        [
            [2.0 * p.x - 2.0 * p.y + 1.0, -2.0 * p.x + 6.0 * p.y - 1.0],
            [4.0 * p.x + p.y - 2.0, p.x - 2.0 * p.y + 3.0],
        ]
    };
    // -div(sigma(u)):
    // f_x = -(3 * lambda + 11 * mu), f_y = 4 * lambda + 2 * mu
    let fx = -(3.0 * lame.lambda + 11.0 * lame.mu);
    let fy = 4.0 * lame.lambda + 2.0 * lame.mu;

    let (dofs, u) = solve_elasticity_dirichlet(&mesh, 2, lame, |_| [fx, fy], exact);
    let (l2, h1) = elasticity_2d_errors(&mesh, &dofs, &u, exact, exact_grad).unwrap();
    assert!(
        l2 < 1e-11,
        "Q2 must reproduce quadratic vector displacement: L2={}",
        l2
    );
    assert!(
        h1 < 1e-10,
        "Q2 must reproduce quadratic vector gradient: H1={}",
        h1
    );
}

#[test]
fn elasticity_q1_and_q2_converge_at_expected_rates() {
    let lame = LameParameters::from_young_poisson(10.0, 0.3).unwrap();
    let pi = std::f64::consts::PI;

    let exact = |p: Point2| -> [f64; 2] {
        [
            (pi * p.x).sin() * (pi * p.y).sin(),
            (pi * p.x).sin() * (pi * p.y).cos(),
        ]
    };
    let exact_grad = |p: Point2| -> [[f64; 2]; 2] {
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        [[pi * cx * sy, pi * sx * cy], [pi * cx * cy, -pi * sx * sy]]
    };
    let body_force = |p: Point2| -> [f64; 2] {
        let pi2 = pi * pi;
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        let a = lame.lambda + 3.0 * lame.mu;
        let b = lame.lambda + lame.mu;
        [pi2 * sy * (a * sx + b * cx), pi2 * cy * (a * sx - b * cx)]
    };

    let solve_errors = |degree: usize, n: usize| -> (f64, f64) {
        let mesh = QuadMesh::unit_square(n).unwrap();
        let (dofs, u) = solve_elasticity_dirichlet(&mesh, degree, lame, body_force, exact);
        elasticity_2d_errors(&mesh, &dofs, &u, exact, exact_grad).unwrap()
    };

    let (q1_l2_4, q1_h1_4) = solve_errors(1, 4);
    let (q1_l2_8, q1_h1_8) = solve_errors(1, 8);
    let q1_l2_ratio = q1_l2_4 / q1_l2_8;
    let q1_h1_ratio = q1_h1_4 / q1_h1_8;
    assert!(
        q1_l2_ratio > 3.6 && q1_l2_ratio < 4.6,
        "Q1 L2 convergence ratio expected ~4, got {} ({} -> {})",
        q1_l2_ratio,
        q1_l2_4,
        q1_l2_8
    );
    assert!(
        q1_h1_ratio > 1.8 && q1_h1_ratio < 2.3,
        "Q1 H1 convergence ratio expected ~2, got {} ({} -> {})",
        q1_h1_ratio,
        q1_h1_4,
        q1_h1_8
    );

    let (q2_l2_4, q2_h1_4) = solve_errors(2, 4);
    let (q2_l2_8, q2_h1_8) = solve_errors(2, 8);
    let q2_l2_ratio = q2_l2_4 / q2_l2_8;
    let q2_h1_ratio = q2_h1_4 / q2_h1_8;
    assert!(
        q2_l2_ratio > 6.8 && q2_l2_ratio < 9.2,
        "Q2 L2 convergence ratio expected ~8, got {} ({} -> {})",
        q2_l2_ratio,
        q2_l2_4,
        q2_l2_8
    );
    assert!(
        q2_h1_ratio > 3.5 && q2_h1_ratio < 4.6,
        "Q2 H1 convergence ratio expected ~4, got {} ({} -> {})",
        q2_h1_ratio,
        q2_h1_4,
        q2_h1_8
    );
}
