//! Contract tests for 2D matrix-free `Q_p` scalar Laplace operator
//! (`MatrixFreeLaplaceQuad`) using tensor-product sum factorization.
use dealii_rust::{
    base::Point2,
    grid::VertexId,
    high_order::{assemble_poisson_quad_q, quad_q_errors, QuadDofHandler},
    lac::{conjugate_gradient, CgOptions},
    matrix_free::MatrixFreeLaplaceQuad,
    quad::QuadMesh,
};

fn pseudo_random(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 / ((1u64 << 53) as f64);
        out.push(2.0 * bits - 1.0);
    }
    out
}

fn distorted_quad_mesh() -> QuadMesh {
    // 2x2 convex non-affine quad mesh on [0, 1]^2 with shifted interior & mid-edge nodes.
    let vertices = vec![
        Point2::new(0.0, 0.0).unwrap(),
        Point2::new(0.55, 0.0).unwrap(),
        Point2::new(1.0, 0.0).unwrap(),
        Point2::new(0.0, 0.45).unwrap(),
        Point2::new(0.58, 0.62).unwrap(),
        Point2::new(1.0, 0.52).unwrap(),
        Point2::new(0.0, 1.0).unwrap(),
        Point2::new(0.42, 1.0).unwrap(),
        Point2::new(1.0, 1.0).unwrap(),
    ];
    let cells = vec![
        [VertexId(0), VertexId(1), VertexId(4), VertexId(3)],
        [VertexId(1), VertexId(2), VertexId(5), VertexId(4)],
        [VertexId(3), VertexId(4), VertexId(7), VertexId(6)],
        [VertexId(4), VertexId(5), VertexId(8), VertexId(7)],
    ];
    QuadMesh::new(vertices, cells).unwrap()
}

#[test]
fn matrix_free_rejects_invalid_lengths() {
    let mesh = QuadMesh::unit_square(2).unwrap();
    let other_mesh = QuadMesh::unit_square(3).unwrap();
    let dofs = QuadDofHandler::new(&mesh, 2).unwrap();
    assert!(MatrixFreeLaplaceQuad::new(&other_mesh, &dofs).is_err());

    let mf = MatrixFreeLaplaceQuad::new(&mesh, &dofs).unwrap();
    let n = mf.n_dofs();
    let mut dst = vec![0.0; n];
    assert!(mf.apply(&vec![0.0; n - 1], &mut dst).is_err());
    assert!(mf.apply(&vec![0.0; n], &mut vec![0.0; n - 1]).is_err());
    let mut nan_src = vec![0.0; n];
    nan_src[0] = f64::NAN;
    assert!(mf.apply(&nan_src, &mut dst).is_err());

    let opts = CgOptions {
        max_iterations: 100,
        relative_tolerance: 1e-10,
        absolute_tolerance: 1e-12,
    };
    assert!(mf.solve_cg(&vec![0.0; n - 1], &[], opts, false).is_err());
    assert!(mf.solve_cg(&vec![0.0; n], &[n + 1], opts, false).is_err());
}

#[test]
fn matrix_free_apply_matches_assembled_matrix() {
    let meshes = [QuadMesh::unit_square(3).unwrap(), distorted_quad_mesh()];
    for mesh in &meshes {
        for degree in 1..=4 {
            let dofs = QuadDofHandler::new(mesh, degree).unwrap();
            let (a, _) = assemble_poisson_quad_q(mesh, &dofs, |_| 0.0).unwrap();
            let mf = MatrixFreeLaplaceQuad::new(mesh, &dofs).unwrap();
            let x = pseudo_random(dofs.dof_count(), 0x1234_5678 + degree as u64);
            let expected = a.mul(&x).unwrap();
            let mut actual = vec![99.0; dofs.dof_count()];
            mf.apply(&x, &mut actual).unwrap();

            let scale = expected.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
            let max_diff = expected
                .iter()
                .zip(actual.iter())
                .map(|(e, a)| (e - a).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-12 * scale,
                "degree {} max_diff={} scale={}",
                degree,
                max_diff,
                scale
            );
        }
    }
}

#[test]
fn matrix_free_diagonal_matches_assembled_diagonal() {
    let meshes = [QuadMesh::unit_square(3).unwrap(), distorted_quad_mesh()];
    for mesh in &meshes {
        for degree in 1..=4 {
            let dofs = QuadDofHandler::new(mesh, degree).unwrap();
            let (a, _) = assemble_poisson_quad_q(mesh, &dofs, |_| 0.0).unwrap();
            let mf = MatrixFreeLaplaceQuad::new(mesh, &dofs).unwrap();
            let diag = mf.diagonal();
            assert_eq!(diag.len(), dofs.dof_count());
            for (i, &d) in diag.iter().enumerate() {
                let want = a.get(i, i).unwrap();
                let scale = 1.0 + want.abs();
                assert!(
                    (d - want).abs() < 1e-12 * scale,
                    "degree {} diag[{}]: {} vs {}",
                    degree,
                    i,
                    d,
                    want
                );
            }
        }
    }
}

#[test]
fn matrix_free_cg_solves_poisson_and_matches_assembled_solution() {
    let pi = std::f64::consts::PI;
    let exact = |p: Point2| (pi * p.x).sin() * (pi * p.y).sin();
    let grad = |p: Point2| {
        [
            pi * (pi * p.x).cos() * (pi * p.y).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).cos(),
        ]
    };
    let source = |p: Point2| 2.0 * pi * pi * exact(p);

    let mesh = QuadMesh::unit_square(4).unwrap();
    let dofs = QuadDofHandler::new(&mesh, 3).unwrap();
    let (a, b) = assemble_poisson_quad_q(&mesh, &dofs, source).unwrap();
    let bc: Vec<(usize, f64)> = dofs.boundary_dofs().iter().map(|&d| (d, 0.0)).collect();
    let (a_bc, b_bc) = a.with_dirichlet(&b, &bc).unwrap();

    let opts = CgOptions {
        max_iterations: 4000,
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-14,
    };
    let (u_csr, _) = conjugate_gradient(&a_bc, &b_bc, opts).unwrap();

    let mf = MatrixFreeLaplaceQuad::new(&mesh, &dofs).unwrap();
    let (u_cg, rep_cg) = mf.solve_cg(&b, dofs.boundary_dofs(), opts, false).unwrap();
    let (u_pcg, rep_pcg) = mf.solve_cg(&b, dofs.boundary_dofs(), opts, true).unwrap();

    let max_diff_cg = u_csr
        .iter()
        .zip(u_cg.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    let max_diff_pcg = u_csr
        .iter()
        .zip(u_pcg.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_diff_cg < 1e-9, "CG diff {}", max_diff_cg);
    assert!(max_diff_pcg < 1e-9, "Jacobi PCG diff {}", max_diff_pcg);
    assert!(
        rep_pcg.iterations <= rep_cg.iterations,
        "Jacobi PCG ({}) should not exceed plain CG ({})",
        rep_pcg.iterations,
        rep_cg.iterations
    );

    let (l2, _) = quad_q_errors(&mesh, &dofs, &u_pcg, exact, grad).unwrap();
    assert!(l2 < 1e-4, "Q3 L2 error {}", l2);
    assert!((mf.memory_bytes() as u128) < a.logical_storage_bytes());
}
