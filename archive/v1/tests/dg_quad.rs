//! Contract and convergence tests for 2D quadrilateral Symmetric Interior
//! Penalty Galerkin (SIPG) discontinuous Galerkin Poisson solver (`src/dg.rs`).
use dealii_rust::{
    base::Point2,
    dg::{assemble_poisson_dg_quad, dg_quad_errors, DgQuadDofHandler},
    grid::VertexId,
    lac::{conjugate_gradient, CgOptions},
    quad::QuadMesh,
};

fn p2(x: f64, y: f64) -> Point2 {
    Point2::new(x, y).unwrap()
}

fn distorted_rotated_mesh() -> QuadMesh {
    let vertices = vec![
        p2(0.0, 0.0),
        p2(0.48, 0.0),
        p2(1.0, 0.0),
        p2(0.0, 0.52),
        p2(0.57, 0.42),
        p2(1.0, 0.47),
        p2(0.0, 1.0),
        p2(0.53, 1.0),
        p2(1.0, 1.0),
    ];
    // Cells 1 and 3 use rotated local vertex orderings to exercise non-aligned
    // local edge indices across shared interior edges.
    let cells = vec![
        [VertexId(0), VertexId(1), VertexId(4), VertexId(3)],
        [VertexId(2), VertexId(5), VertexId(4), VertexId(1)],
        [VertexId(3), VertexId(4), VertexId(7), VertexId(6)],
        [VertexId(8), VertexId(7), VertexId(4), VertexId(5)],
    ];
    QuadMesh::new(vertices, cells).unwrap()
}

fn solve_dg<F, G, E>(
    mesh: &QuadMesh,
    degree: usize,
    source: F,
    exact: E,
    exact_grad: G,
) -> (f64, f64)
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> [f64; 2],
    E: Fn(Point2) -> f64,
{
    let dofs = DgQuadDofHandler::new(mesh, degree).unwrap();
    let penalty = 10.0 * ((degree + 1) as f64).powi(2);
    let (a, b) = assemble_poisson_dg_quad(mesh, &dofs, penalty, source, &exact).unwrap();
    let (u, _) = conjugate_gradient(
        &a,
        &b,
        CgOptions {
            max_iterations: (dofs.dof_count() * 20).max(1000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    dg_quad_errors(mesh, &dofs, &u, exact, exact_grad).unwrap()
}

#[test]
fn dg_rejects_invalid_degree_and_penalty() {
    let mesh = QuadMesh::unit_square(2).unwrap();
    assert!(DgQuadDofHandler::new(&mesh, 0).is_err());

    let dofs = DgQuadDofHandler::new(&mesh, 2).unwrap();
    assert_eq!(dofs.fe().degree(), 2);
    assert_eq!(dofs.dof_count(), mesh.cells().len() * 9);
    for c in 0..mesh.cells().len() {
        assert_eq!(dofs.cell_dofs(c).unwrap(), (c * 9)..((c + 1) * 9));
    }
    assert!(dofs.cell_dofs(mesh.cells().len()).is_err());
    assert!(dofs.cell_dofs(usize::MAX).is_err());

    for bad_penalty in [0.0, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(assemble_poisson_dg_quad(&mesh, &dofs, bad_penalty, |_| 0.0, |_| 0.0).is_err());
    }

    let other_mesh = QuadMesh::unit_square(3).unwrap();
    assert!(assemble_poisson_dg_quad(&other_mesh, &dofs, 90.0, |_| 0.0, |_| 0.0).is_err());
    assert!(assemble_poisson_dg_quad(&mesh, &dofs, 90.0, |_| f64::NAN, |_| 0.0).is_err());
    assert!(assemble_poisson_dg_quad(&mesh, &dofs, 90.0, |_| 0.0, |_| f64::INFINITY).is_err());

    let zeros = vec![0.0; dofs.dof_count()];
    assert!(dg_quad_errors(&other_mesh, &dofs, &zeros, |_| 0.0, |_| [0.0, 0.0]).is_err());
    assert!(dg_quad_errors(&mesh, &dofs, &[0.0; 5], |_| 0.0, |_| [0.0, 0.0]).is_err());
    let mut bad_u = zeros;
    bad_u[0] = f64::NAN;
    assert!(dg_quad_errors(&mesh, &dofs, &bad_u, |_| 0.0, |_| [0.0, 0.0]).is_err());
}

#[test]
fn dg_sipg_matrix_is_symmetric() {
    let uniform = QuadMesh::unit_square(3).unwrap();
    let distorted = distorted_rotated_mesh();

    for mesh in [&uniform, &distorted] {
        for degree in 1..=3 {
            let dofs = DgQuadDofHandler::new(mesh, degree).unwrap();
            let penalty = 10.0 * ((degree + 1) as f64).powi(2);
            let (a, _) = assemble_poisson_dg_quad(mesh, &dofs, penalty, |_| 1.0, |_| 0.0).unwrap();
            let n = dofs.dof_count();
            assert_eq!(a.rows(), n);
            assert_eq!(a.cols(), n);

            for i in 0..n {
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
fn dg_sipg_reproduces_polynomials_q1_q2_q3_exactly() {
    let mesh = QuadMesh::unit_square(3).unwrap();

    // Q1 bilinear polynomial: u = 1 + 2x - 3y + 4xy
    let u1 = |p: Point2| 1.0 + 2.0 * p.x - 3.0 * p.y + 4.0 * p.x * p.y;
    let g1 = |p: Point2| [2.0 + 4.0 * p.y, -3.0 + 4.0 * p.x];
    let f1 = |_p: Point2| 0.0;
    let (l2_1, h1_1) = solve_dg(&mesh, 1, f1, u1, g1);
    assert!(l2_1 < 1e-10, "Q1 exact reproduction L2={}", l2_1);
    assert!(h1_1 < 1e-10, "Q1 exact reproduction H1={}", h1_1);

    // Q2 biquadratic polynomial: u = x^2 - 2y^2 + 3xy - x + 2y + 0.5 x^2 y
    let u2 = |p: Point2| {
        p.x * p.x - 2.0 * p.y * p.y + 3.0 * p.x * p.y - p.x + 2.0 * p.y + 0.5 * p.x * p.x * p.y
    };
    let g2 = |p: Point2| {
        [
            2.0 * p.x + 3.0 * p.y - 1.0 + p.x * p.y,
            -4.0 * p.y + 3.0 * p.x + 2.0 + 0.5 * p.x * p.x,
        ]
    };
    let f2 = |p: Point2| 2.0 - p.y;
    let (l2_2, h1_2) = solve_dg(&mesh, 2, f2, u2, g2);
    assert!(l2_2 < 1e-10, "Q2 exact reproduction L2={}", l2_2);
    assert!(h1_2 < 1e-10, "Q2 exact reproduction H1={}", h1_2);

    // Q3 bicubic polynomial: u = x^3 - 2 x^2 y + 1.5 x y^2 + y^3 - 0.5 x + 0.25 y + 1
    let u3 = |p: Point2| {
        p.x.powi(3) - 2.0 * p.x * p.x * p.y + 1.5 * p.x * p.y * p.y + p.y.powi(3) - 0.5 * p.x
            + 0.25 * p.y
            + 1.0
    };
    let g3 = |p: Point2| {
        [
            3.0 * p.x * p.x - 4.0 * p.x * p.y + 1.5 * p.y * p.y - 0.5,
            -2.0 * p.x * p.x + 3.0 * p.x * p.y + 3.0 * p.y * p.y + 0.25,
        ]
    };
    let f3 = |p: Point2| -(9.0 * p.x + 2.0 * p.y);
    let (l2_3, h1_3) = solve_dg(&mesh, 3, f3, u3, g3);
    assert!(l2_3 < 1e-10, "Q3 exact reproduction L2={}", l2_3);
    assert!(h1_3 < 1e-10, "Q3 exact reproduction H1={}", h1_3);
}

#[test]
fn dg_sipg_passes_linear_patch_test_on_nonaffine_mesh() {
    let mesh = distorted_rotated_mesh();
    let exact = |p: Point2| 1.0 + 2.0 * p.x - 3.0 * p.y;
    let grad = |_p: Point2| [2.0, -3.0];
    let source = |_p: Point2| 0.0;

    for degree in 1..=3 {
        let (l2, h1) = solve_dg(&mesh, degree, source, exact, grad);
        assert!(
            l2 < 1e-10,
            "nonaffine rotated Q{} patch test L2={}",
            degree,
            l2
        );
        assert!(
            h1 < 1e-10,
            "nonaffine rotated Q{} patch test H1={}",
            degree,
            h1
        );
    }
}

#[test]
fn dg_sipg_q1_and_q2_converge_at_optimal_rates() {
    let pi = std::f64::consts::PI;
    let exact = |p: Point2| (pi * p.x).sin() * (pi * p.y).sin();
    let grad = |p: Point2| {
        [
            pi * (pi * p.x).cos() * (pi * p.y).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).cos(),
        ]
    };
    let source = |p: Point2| 2.0 * pi * pi * exact(p);

    let mesh4 = QuadMesh::unit_square(4).unwrap();
    let mesh8 = QuadMesh::unit_square(8).unwrap();

    // Q1 optimal rates: L2 ~ O(h^2) (~4x), broken H1 ~ O(h) (~2x)
    let (q1_l2_4, q1_h1_4) = solve_dg(&mesh4, 1, source, exact, grad);
    let (q1_l2_8, q1_h1_8) = solve_dg(&mesh8, 1, source, exact, grad);
    let q1_l2_ratio = q1_l2_4 / q1_l2_8;
    let q1_h1_ratio = q1_h1_4 / q1_h1_8;
    assert!(
        q1_l2_ratio > 3.5,
        "DG Q1 L2 rate expected ~4x, got {}",
        q1_l2_ratio
    );
    assert!(
        q1_h1_ratio > 1.85,
        "DG Q1 H1 rate expected ~2x, got {}",
        q1_h1_ratio
    );

    // Q2 optimal rates: L2 ~ O(h^3) (~8x), broken H1 ~ O(h^2) (~4x)
    let (q2_l2_4, q2_h1_4) = solve_dg(&mesh4, 2, source, exact, grad);
    let (q2_l2_8, q2_h1_8) = solve_dg(&mesh8, 2, source, exact, grad);
    let q2_l2_ratio = q2_l2_4 / q2_l2_8;
    let q2_h1_ratio = q2_h1_4 / q2_h1_8;
    assert!(
        q2_l2_ratio > 7.0,
        "DG Q2 L2 rate expected ~8x, got {}",
        q2_l2_ratio
    );
    assert!(
        q2_h1_ratio > 3.7,
        "DG Q2 H1 rate expected ~4x, got {}",
        q2_h1_ratio
    );
}
