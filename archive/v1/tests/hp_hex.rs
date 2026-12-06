//! Contract tests for variable-order `hp` `Q_p` finite elements on `HexMesh`.

use dealii_rust::{
    base::Point3,
    grid::VertexId,
    hex::HexMesh,
    hp_hex::{assemble_poisson_hp_hex, hp_hex_errors, HpHexDofHandler},
    lac::{conjugate_gradient, CgOptions},
    quadrature::square_degree_5,
};

fn p3(x: f64, y: f64, z: f64) -> Point3 {
    Point3::new(x, y, z).unwrap()
}

#[test]
fn hp_hex_rejects_invalid_degrees() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    assert!(HpHexDofHandler::new(&mesh, vec![1, 2]).is_err());
    assert!(HpHexDofHandler::new(&mesh, vec![1, 2, 0, 2, 3, 2, 1, 2]).is_err());

    let dofs = HpHexDofHandler::new(&mesh, vec![1, 2, 2, 3, 2, 3, 3, 1]).unwrap();
    assert!(dofs.cell_degree(mesh.cells().len()).is_err());
    assert!(dofs.cell_dofs(mesh.cells().len()).is_err());
    assert!(dofs.fe_for_degree(4).is_err());
    assert!(hp_hex_errors(&mesh, &dofs, &[0.0; 3], |_| 0.0, |_| [0.0; 3]).is_err());
}

fn solve_hp_poisson<F, G>(
    mesh: &HexMesh,
    degrees: Vec<usize>,
    exact: F,
    source: G,
) -> (
    HpHexDofHandler,
    dealii_rust::constraints::ClosedConstraints,
    Vec<f64>,
)
where
    F: Fn(Point3) -> f64,
    G: Fn(Point3) -> f64,
{
    let dofs = HpHexDofHandler::new(mesh, degrees).unwrap();
    let (a, b) = assemble_poisson_hp_hex(mesh, &dofs, source).unwrap();
    let mut constraints = dofs.hp_constraints().unwrap();
    for &bd in dofs.boundary_dofs() {
        constraints
            .add(bd, exact(dofs.dof_points()[bd]), &[])
            .unwrap();
    }
    let closed = constraints.close().unwrap();
    let (a_red, b_red) = closed.condense(&a, &b).unwrap();
    let (y, _) = conjugate_gradient(
        &a_red,
        &b_red,
        CgOptions {
            max_iterations: (a_red.rows() * 20).max(4000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    let u = closed.reconstruct(&y).unwrap();
    (dofs, closed, u)
}

fn assert_face_trace_continuous(
    dofs: &HpHexDofHandler,
    u: &[f64],
    cell_a: usize,
    face_a: fn(f64, f64) -> Point3,
    cell_b: usize,
    face_b: fn(f64, f64) -> Point3,
) {
    let fe_a = dofs
        .fe_for_degree(dofs.cell_degree(cell_a).unwrap())
        .unwrap();
    let fe_b = dofs
        .fe_for_degree(dofs.cell_degree(cell_b).unwrap())
        .unwrap();
    let da = dofs.cell_dofs(cell_a).unwrap();
    let db = dofs.cell_dofs(cell_b).unwrap();

    for qp in square_degree_5().iter() {
        let s = qp.point.x;
        let t = qp.point.y;
        let va: f64 = fe_a
            .shape_values(face_a(s, t))
            .iter()
            .zip(da.iter())
            .map(|(&w, &id)| w * u[id])
            .sum();
        let vb: f64 = fe_b
            .shape_values(face_b(s, t))
            .iter()
            .zip(db.iter())
            .map(|(&w, &id)| w * u[id])
            .sum();
        assert!(
            (va - vb).abs() < 1e-12,
            "C0 face trace jump between cells {} and {} at ({}, {}): {} vs {}",
            cell_a,
            cell_b,
            s,
            t,
            va,
            vb
        );
    }
}

#[test]
fn hp_hex_mixed_q1_q2_q3_enforces_exact_c0_face_trace_and_reproduces_polynomial() {
    let mesh = HexMesh::unit_cube(2).unwrap();

    // Mixed Q2/Q3 checkerboard across all 8 cells of the 2x2x2 cube.
    let degrees_q2_q3 = vec![2, 3, 3, 2, 3, 2, 2, 3];
    let u_poly = |p: Point3| p.x * p.x + 2.0 * p.y * p.y + 3.0 * p.z * p.z - p.x * p.y + p.y * p.z;
    let g_poly = |p: Point3| [2.0 * p.x - p.y, 4.0 * p.y - p.x + p.z, 6.0 * p.z + p.y];
    let f_poly = |_p: Point3| -12.0;

    let (dofs, closed, u) = solve_hp_poisson(&mesh, degrees_q2_q3, u_poly, f_poly);
    assert!(dofs.hp_slave_count() > 0);
    let (l2, h1) = hp_hex_errors(&mesh, &dofs, &u, u_poly, g_poly).unwrap();
    assert!(
        l2 < 1e-10,
        "hp Q2/Q3 must reproduce quadratic polynomial: L2={}",
        l2
    );
    assert!(
        h1 < 1e-9,
        "hp Q2/Q3 must reproduce quadratic gradient: H1={}",
        h1
    );

    // Verify exact C^0 trace continuity on a crafted non-polynomial vector
    // across shared Q2/Q3 faces along x=0.5, y=0.5, and z=0.5.
    let crafted: Vec<f64> = (0..closed.free_dofs().len())
        .map(|i| (i as f64 * 0.73 + 0.3).sin())
        .collect();
    let u_crafted = closed.reconstruct(&crafted).unwrap();

    // Cell 0 (Q2) vs Cell 1 (Q3) across x = 0.5
    assert_face_trace_continuous(
        &dofs,
        &u_crafted,
        0,
        |s, t| p3(1.0, s, t),
        1,
        |s, t| p3(0.0, s, t),
    );
    // Cell 0 (Q2) vs Cell 2 (Q3) across y = 0.5
    assert_face_trace_continuous(
        &dofs,
        &u_crafted,
        0,
        |s, t| p3(s, 1.0, t),
        2,
        |s, t| p3(s, 0.0, t),
    );
    // Cell 0 (Q2) vs Cell 4 (Q3) across z = 0.5
    assert_face_trace_continuous(
        &dofs,
        &u_crafted,
        0,
        |s, t| p3(s, t, 1.0),
        4,
        |s, t| p3(s, t, 0.0),
    );

    // Also verify C^0 face trace continuity when Q1, Q2, and Q3 meet along shared edges
    // (where edge_min_degree < face_min_degree on the Q2/Q3 interface).
    let mixed_q1_q2_q3 = vec![1, 2, 3, 2, 2, 3, 1, 3];
    let dofs_mixed = HpHexDofHandler::new(&mesh, mixed_q1_q2_q3).unwrap();
    let closed_mixed = dofs_mixed.hp_constraints().unwrap().close().unwrap();
    let crafted_mixed: Vec<f64> = (0..closed_mixed.free_dofs().len())
        .map(|i| (i as f64 * 0.57 - 0.2).cos())
        .collect();
    let u_mixed = closed_mixed.reconstruct(&crafted_mixed).unwrap();

    // Q1/Q2 face: Cell 0 (Q1) vs Cell 1 (Q2) across x = 0.5
    assert_face_trace_continuous(
        &dofs_mixed,
        &u_mixed,
        0,
        |s, t| p3(1.0, s, t),
        1,
        |s, t| p3(0.0, s, t),
    );
    // Q2/Q3 face whose edge (x=0.5, y=0.5, z in [0, 0.5]) is touched by Q1 cell 0:
    // Cell 2 (Q3) vs Cell 3 (Q2) across x = 0.5
    assert_face_trace_continuous(
        &dofs_mixed,
        &u_mixed,
        2,
        |s, t| p3(1.0, s, t),
        3,
        |s, t| p3(0.0, s, t),
    );
    // Q2/Q3 face: Cell 1 (Q2) vs Cell 5 (Q3) across z = 0.5
    assert_face_trace_continuous(
        &dofs_mixed,
        &u_mixed,
        1,
        |s, t| p3(s, t, 1.0),
        5,
        |s, t| p3(s, t, 0.0),
    );
}

#[test]
fn hp_hex_mixed_q1_q2_reproduces_affine_exactly() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let degrees = vec![1, 2, 2, 1, 2, 1, 1, 2];

    let exact = |p: Point3| 2.0 * p.x - 3.0 * p.y + 4.5 * p.z + 1.25;
    let grad = |_p: Point3| [2.0, -3.0, 4.5];
    let source = |_p: Point3| 0.0;

    let (dofs, _, u) = solve_hp_poisson(&mesh, degrees, exact, source);
    assert!(dofs.hp_slave_count() > 0);
    let (l2, h1) = hp_hex_errors(&mesh, &dofs, &u, exact, grad).unwrap();
    assert!(
        l2 < 1e-11,
        "hp Q1/Q2 must reproduce affine function exactly: L2={}",
        l2
    );
    assert!(
        h1 < 1e-10,
        "hp Q1/Q2 must reproduce affine gradient exactly: H1={}",
        h1
    );
}

#[test]
fn hp_hex_rotated_shared_face_c0_continuity_and_mixed_sin_hierarchy() {
    // Two-cell mesh sharing x = 0.5 where Cell 1's local axes are rotated/transposed
    // so Cell 0's xi=1 face [1, 2, 6, 5] meets Cell 1's zeta=0 face [2, 1, 5, 6].
    let vertices = vec![
        p3(0.0, 0.0, 0.0),
        p3(0.5, 0.0, 0.0),
        p3(0.5, 1.0, 0.0),
        p3(0.0, 1.0, 0.0),
        p3(0.0, 0.0, 1.0),
        p3(0.5, 0.0, 1.0),
        p3(0.5, 1.0, 1.0),
        p3(0.0, 1.0, 1.0),
        p3(1.0, 1.0, 0.0),
        p3(1.0, 1.0, 1.0),
        p3(1.0, 0.0, 1.0),
        p3(1.0, 0.0, 0.0),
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
            VertexId(2),
            VertexId(6),
            VertexId(5),
            VertexId(1),
            VertexId(8),
            VertexId(9),
            VertexId(10),
            VertexId(11),
        ],
    ];
    let rotated_mesh = HexMesh::new(vertices, cells).unwrap();

    let u_poly = |p: Point3| p.x * p.x + 2.0 * p.y * p.y + 3.0 * p.z * p.z - p.x * p.y + p.y * p.z;
    let g_poly = |p: Point3| [2.0 * p.x - p.y, 4.0 * p.y - p.x + p.z, 6.0 * p.z + p.y];
    let f_poly = |_p: Point3| -12.0;

    // Test both [2, 3] (owner first) and [3, 2] (slave first).
    for degrees in vec![vec![2, 3], vec![3, 2]] {
        let (dofs, closed, u) = solve_hp_poisson(&rotated_mesh, degrees.clone(), u_poly, f_poly);
        assert_eq!(dofs.hp_slave_count(), 12);
        let (l2, h1) = hp_hex_errors(&rotated_mesh, &dofs, &u, u_poly, g_poly).unwrap();
        assert!(
            l2 < 1e-10,
            "rotated {:?} quadratic reproduction failed: L2={}",
            degrees,
            l2
        );
        assert!(
            h1 < 1e-9,
            "rotated {:?} quadratic gradient failed: H1={}",
            degrees,
            h1
        );

        let crafted: Vec<f64> = (0..closed.free_dofs().len())
            .map(|i| (i as f64 * 0.91 + 0.1).sin())
            .collect();
        let u_crafted = closed.reconstruct(&crafted).unwrap();
        // Cell 0 (1.0, s, t) = (0.5, s, t) matches Cell 1 (t, 1.0 - s, 0.0) = (0.5, s, t).
        assert_face_trace_continuous(
            &dofs,
            &u_crafted,
            0,
            |s, t| p3(1.0, s, t),
            1,
            |s, t| p3(t, 1.0 - s, 0.0),
        );
    }

    // Verify nested hp hierarchy Q1 < mixed Q1/Q2/Q3 < Q3 on sin(pi x) sin(pi y) sin(pi z).
    let cube = HexMesh::unit_cube(2).unwrap();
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

    let (d1, c1, u1) = solve_hp_poisson(&cube, vec![1; 8], exact, source);
    let (l2_1, h1_1) = hp_hex_errors(&cube, &d1, &u1, exact, grad).unwrap();

    let (dh, ch, uh) = solve_hp_poisson(&cube, vec![3, 3, 3, 2, 3, 2, 2, 1], exact, source);
    let (l2_h, h1_h) = hp_hex_errors(&cube, &dh, &uh, exact, grad).unwrap();

    let (d3, c3, u3) = solve_hp_poisson(&cube, vec![3; 8], exact, source);
    let (l2_3, h1_3) = hp_hex_errors(&cube, &d3, &u3, exact, grad).unwrap();

    assert!(c1.free_dofs().len() < ch.free_dofs().len());
    assert!(ch.free_dofs().len() < c3.free_dofs().len());
    assert!(l2_h < l2_1, "mixed hp L2={} vs Q1 L2={}", l2_h, l2_1);
    assert!(h1_3 < h1_h && h1_h < h1_1);
    assert!(l2_3 < l2_h);
}
