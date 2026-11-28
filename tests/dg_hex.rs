//! Contract and convergence tests for 3D hexahedral Symmetric Interior
//! Penalty Galerkin (SIPG) discontinuous Galerkin Poisson solver (`src/dg_hex.rs`).
use dealii_rust::{
    base::Point3,
    dg_hex::{assemble_poisson_dg_3d, dg_3d_errors, DgHexDofHandler},
    grid::VertexId,
    hex::HexMesh,
    lac::{conjugate_gradient, CgOptions},
};

fn p3(x: f64, y: f64, z: f64) -> Point3 {
    Point3::new(x, y, z).unwrap()
}

/// Two adjacent hexahedra sharing a slightly warped face where the second cell
/// uses a rotated local vertex ordering (`(xi, eta, zeta) -> (zeta, xi, eta)`)
/// so the shared face has distinct local face indices and cyclic orientation.
fn rotated_warped_two_hex_mesh() -> HexMesh {
    let vertices = vec![
        p3(0.0, 0.0, 0.0),  // 0
        p3(0.5, 0.0, 0.0),  // 1
        p3(0.5, 1.0, 0.0),  // 2
        p3(0.0, 1.0, 0.0),  // 3
        p3(0.0, 0.0, 1.0),  // 4
        p3(0.5, 0.0, 1.0),  // 5
        p3(0.55, 1.0, 1.0), // 6 (warped corner on shared face)
        p3(0.0, 1.0, 1.0),  // 7
        p3(1.0, 0.0, 0.0),  // 8
        p3(1.0, 1.0, 0.0),  // 9
        p3(1.0, 0.0, 1.0),  // 10
        p3(1.0, 1.0, 1.0),  // 11
    ];
    let cells = vec![
        [
            VertexId(0),
            VertexId(1),
            VertexId(2),
            VertexId(3),
            VertexId(4),
            VertexId(5),
            VertexId(6),
            VertexId(7),
        ],
        [
            VertexId(1),
            VertexId(2),
            VertexId(6),
            VertexId(5),
            VertexId(8),
            VertexId(9),
            VertexId(11),
            VertexId(10),
        ],
    ];
    HexMesh::new(vertices, cells).unwrap()
}

fn solve_dg<F, G, E>(
    mesh: &HexMesh,
    degree: usize,
    source: F,
    exact: E,
    exact_grad: G,
) -> (f64, f64)
where
    F: Fn(Point3) -> f64,
    G: Fn(Point3) -> [f64; 3],
    E: Fn(Point3) -> f64,
{
    let dofs = DgHexDofHandler::new(mesh, degree).unwrap();
    let penalty = 10.0;
    let (a, b) = assemble_poisson_dg_3d(mesh, &dofs, penalty, source, &exact).unwrap();
    let (u, _) = conjugate_gradient(
        &a,
        &b,
        CgOptions {
            max_iterations: (dofs.dof_count() * 20).max(2000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    dg_3d_errors(mesh, &dofs, &u, exact, exact_grad).unwrap()
}

#[test]
fn dg_3d_matrix_is_symmetric_and_positive_definite() {
    let uniform = HexMesh::unit_cube(2).unwrap();
    let rotated = rotated_warped_two_hex_mesh();

    for mesh in [&uniform, &rotated] {
        for degree in 1..=2 {
            let dofs = DgHexDofHandler::new(mesh, degree).unwrap();
            let (a, _) = assemble_poisson_dg_3d(mesh, &dofs, 10.0, |_| 1.0, |_| 0.0).unwrap();
            let n = dofs.dof_count();
            assert_eq!(a.rows(), n);
            assert_eq!(a.cols(), n);

            for i in 0..n {
                assert!(
                    a.get(i, i).unwrap() > 0.0,
                    "degree {} diagonal ({}, {}) must be positive",
                    degree,
                    i,
                    i
                );
                for j in i..n {
                    let a_ij = a.get(i, j).unwrap();
                    let a_ji = a.get(j, i).unwrap();
                    assert!(
                        (a_ij - a_ji).abs() < 1e-12,
                        "degree {} entry ({}, {}): {} != {}",
                        degree,
                        i,
                        j,
                        a_ij,
                        a_ji
                    );
                }
            }

            let probe: Vec<f64> = (0..n).map(|k| ((k + 1) as f64 * 0.37).sin()).collect();
            let ap = a.mul(&probe).unwrap();
            let energy: f64 = probe.iter().zip(ap.iter()).map(|(x, y)| x * y).sum();
            assert!(
                energy > 0.0,
                "degree {} SIPG matrix must be positive definite (energy={})",
                degree,
                energy
            );
        }
    }
}

#[test]
fn dg_3d_reproduces_linear_q1_and_quadratic_q2_exactly() {
    let mesh = HexMesh::unit_cube(2).unwrap();

    // Q1 trilinear polynomial: u = 1 + 2x - 3y + 4z + 0.5xy - 1.5yz + 0.75xz + 0.25xyz
    let u1 = |p: Point3| {
        1.0 + 2.0 * p.x - 3.0 * p.y + 4.0 * p.z + 0.5 * p.x * p.y - 1.5 * p.y * p.z
            + 0.75 * p.x * p.z
            + 0.25 * p.x * p.y * p.z
    };
    let g1 = |p: Point3| {
        [
            2.0 + 0.5 * p.y + 0.75 * p.z + 0.25 * p.y * p.z,
            -3.0 + 0.5 * p.x - 1.5 * p.z + 0.25 * p.x * p.z,
            4.0 - 1.5 * p.y + 0.75 * p.x + 0.25 * p.x * p.y,
        ]
    };
    let f1 = |_p: Point3| 0.0;
    let (l2_1, h1_1) = solve_dg(&mesh, 1, f1, u1, g1);
    assert!(l2_1 < 1e-11, "Q1 exact reproduction L2={}", l2_1);
    assert!(h1_1 < 1e-10, "Q1 exact reproduction H1={}", h1_1);

    // Q2 quadratic polynomial:
    // u = x^2 - 2y^2 + z^2 + 3xy - yz + 0.5xz + 0.5 x^2 y - x + 2y - 3z + 1
    let u2 = |p: Point3| {
        p.x * p.x - 2.0 * p.y * p.y + p.z * p.z + 3.0 * p.x * p.y - p.y * p.z
            + 0.5 * p.x * p.z
            + 0.5 * p.x * p.x * p.y
            - p.x
            + 2.0 * p.y
            - 3.0 * p.z
            + 1.0
    };
    let g2 = |p: Point3| {
        [
            2.0 * p.x + 3.0 * p.y + 0.5 * p.z + p.x * p.y - 1.0,
            -4.0 * p.y + 3.0 * p.x - p.z + 0.5 * p.x * p.x + 2.0,
            2.0 * p.z - p.y + 0.5 * p.x - 3.0,
        ]
    };
    let f2 = |p: Point3| -p.y;
    let (l2_2, h1_2) = solve_dg(&mesh, 2, f2, u2, g2);
    assert!(l2_2 < 1e-11, "Q2 exact reproduction L2={}", l2_2);
    assert!(h1_2 < 1e-10, "Q2 exact reproduction H1={}", h1_2);

    // Linear patch test on a non-aligned rotated mesh with a warped shared face.
    let rotated = rotated_warped_two_hex_mesh();
    let u_lin = |p: Point3| 1.0 + 2.0 * p.x - 3.0 * p.y + 4.0 * p.z;
    let g_lin = |_p: Point3| [2.0, -3.0, 4.0];
    for degree in 1..=2 {
        let (l2_rot, h1_rot) = solve_dg(&rotated, degree, f1, u_lin, g_lin);
        assert!(
            l2_rot < 1e-11,
            "rotated warped Q{} patch test L2={}",
            degree,
            l2_rot
        );
        assert!(
            h1_rot < 1e-10,
            "rotated warped Q{} patch test H1={}",
            degree,
            h1_rot
        );
    }
}

#[test]
fn dg_3d_converges_under_refinement_q1_and_q2() {
    let pi = std::f64::consts::PI;
    let exact = |p: Point3| (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin();
    let grad = |p: Point3| {
        [
            pi * (pi * p.x).cos() * (pi * p.y).sin() * (pi * p.z).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).cos() * (pi * p.z).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).cos(),
        ]
    };
    let source = |p: Point3| 3.0 * pi * pi * exact(p);

    let mesh2 = HexMesh::unit_cube(2).unwrap();
    let mesh4 = HexMesh::unit_cube(4).unwrap();

    // DG Q1 refinement: n=2 -> 4 expects ~4x L2 reduction and ~2x broken H1 reduction.
    let (q1_l2_2, q1_h1_2) = solve_dg(&mesh2, 1, source, exact, grad);
    let (q1_l2_4, q1_h1_4) = solve_dg(&mesh4, 1, source, exact, grad);
    let q1_l2_ratio = q1_l2_2 / q1_l2_4;
    let q1_h1_ratio = q1_h1_2 / q1_h1_4;
    assert!(
        q1_l2_ratio > 3.3,
        "DG Q1 L2 reduction expected >3.3x on n=2->4, got {}",
        q1_l2_ratio
    );
    assert!(
        q1_h1_ratio > 1.85,
        "DG Q1 broken H1 reduction expected ~2x, got {}",
        q1_h1_ratio
    );

    // DG Q2 on n=2 is substantially more accurate than DG Q1 on n=2.
    let (q2_l2_2, q2_h1_2) = solve_dg(&mesh2, 2, source, exact, grad);
    assert!(
        q2_l2_2 < 0.2 * q1_l2_2,
        "DG Q2 L2 ({}) should be much smaller than DG Q1 L2 ({}) on n=2",
        q2_l2_2,
        q1_l2_2
    );
    assert!(
        q2_h1_2 < 0.3 * q1_h1_2,
        "DG Q2 H1 ({}) should be much smaller than DG Q1 H1 ({}) on n=2",
        q2_h1_2,
        q1_h1_2
    );
}

#[test]
fn dg_3d_rejects_invalid_inputs() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    assert!(DgHexDofHandler::new(&mesh, 0).is_err());

    let dofs = DgHexDofHandler::new(&mesh, 2).unwrap();
    assert_eq!(dofs.degree(), 2);
    assert_eq!(dofs.dofs_per_cell(), 27);
    assert_eq!(dofs.dof_count(), mesh.cells().len() * 27);
    for c in 0..mesh.cells().len() {
        assert_eq!(dofs.cell_dofs(c).unwrap(), (c * 27)..((c + 1) * 27));
    }
    assert!(dofs.cell_dofs(mesh.cells().len()).is_err());
    assert!(dofs.cell_dofs(usize::MAX).is_err());

    for bad_penalty in [0.0, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(assemble_poisson_dg_3d(&mesh, &dofs, bad_penalty, |_| 0.0, |_| 0.0).is_err());
    }

    let other_mesh = HexMesh::unit_cube(1).unwrap();
    assert!(assemble_poisson_dg_3d(&other_mesh, &dofs, 10.0, |_| 0.0, |_| 0.0).is_err());
    assert!(assemble_poisson_dg_3d(&mesh, &dofs, 10.0, |_| f64::NAN, |_| 0.0).is_err());
    assert!(assemble_poisson_dg_3d(&mesh, &dofs, 10.0, |_| 0.0, |_| f64::INFINITY).is_err());

    let zeros = vec![0.0; dofs.dof_count()];
    assert!(dg_3d_errors(&other_mesh, &dofs, &zeros, |_| 0.0, |_| [0.0, 0.0, 0.0]).is_err());
    assert!(dg_3d_errors(&mesh, &dofs, &[0.0; 5], |_| 0.0, |_| [0.0, 0.0, 0.0]).is_err());

    let mut bad_u = zeros.clone();
    bad_u[0] = f64::NAN;
    assert!(dg_3d_errors(&mesh, &dofs, &bad_u, |_| 0.0, |_| [0.0, 0.0, 0.0]).is_err());

    assert!(dg_3d_errors(&mesh, &dofs, &zeros, |_| f64::NAN, |_| [0.0, 0.0, 0.0]).is_err());
    assert!(dg_3d_errors(&mesh, &dofs, &zeros, |_| 0.0, |_| [0.0, f64::INFINITY, 0.0]).is_err());
}
