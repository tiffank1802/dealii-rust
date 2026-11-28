//! Contract tests for variable-order `hp` `Q_p` finite elements on `QuadMesh`
//! (RFC-0010 / ADR-0013).
use dealii_rust::{
    base::Point2,
    high_order::gauss_legendre_1d,
    hp::{assemble_poisson_hp_quad, hp_quad_errors, HpQuadDofHandler},
    lac::{conjugate_gradient, CgOptions},
    quad::QuadMesh,
};

#[test]
fn hp_rejects_invalid_degree_lists() {
    let mesh = QuadMesh::unit_square(2).unwrap();
    assert!(HpQuadDofHandler::new(&mesh, vec![1, 2]).is_err());
    assert!(HpQuadDofHandler::new(&mesh, vec![1, 0, 2, 3]).is_err());
}

#[test]
fn hp_mixed_q1_q2_q3_q4_enforces_exact_c0_trace_and_reproduces_polynomial() {
    let mesh = QuadMesh::unit_square(2).unwrap();
    // 4 cells with 4 distinct degrees: Q2, Q3, Q4, Q2 (min degree = 2)
    let degrees = vec![2, 3, 4, 2];
    let dofs = HpQuadDofHandler::new(&mesh, degrees).unwrap();
    assert!(dofs.hp_slave_count() > 0);

    // Degree-2 polynomial u = x^2 + 3xy - 2y^2 + x - y must be reproduced
    // to machine precision across all p-interfaces!
    let exact = |p: Point2| p.x * p.x + 3.0 * p.x * p.y - 2.0 * p.y * p.y + p.x - p.y;
    let grad = |p: Point2| [2.0 * p.x + 3.0 * p.y + 1.0, 3.0 * p.x - 4.0 * p.y - 1.0];
    let source = |_p: Point2| 2.0; // -Δu = -(2 - 4) = +2

    let (a, b) = assemble_poisson_hp_quad(&mesh, &dofs, source).unwrap();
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
            max_iterations: 2000,
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    let u = closed.reconstruct(&y).unwrap();
    let (l2, h1) = hp_quad_errors(&mesh, &dofs, &u, exact, grad).unwrap();
    assert!(
        l2 < 1e-11,
        "hp Q2/Q3/Q4 must reproduce quadratic: L2={}",
        l2
    );
    assert!(
        h1 < 1e-10,
        "hp Q2/Q3/Q4 must reproduce quadratic grad: H1={}",
        h1
    );

    // Direct C0 trace continuity check across the shared vertical edge x = 0.5
    // between cell 0 (Q2, right edge xi=1) and cell 1 (Q3, left edge xi=0)
    // using a crafted non-polynomial free vector!
    let free_len = closed.free_dofs().len();
    let crafted: Vec<f64> = (0..free_len)
        .map(|i| (i as f64 * 0.73 + 0.3).sin())
        .collect();
    let u_crafted = closed.reconstruct(&crafted).unwrap();
    let fe0 = dofs.fe_for_degree(2).unwrap();
    let fe1 = dofs.fe_for_degree(3).unwrap();
    let d0 = dofs.cell_dofs(0).unwrap();
    let d1 = dofs.cell_dofs(1).unwrap();
    for qp in gauss_legendre_1d(6).unwrap() {
        let s = qp.point;
        let v0: f64 = fe0
            .shape_values(Point2::new(1.0, s).unwrap())
            .iter()
            .zip(d0.iter())
            .map(|(&w, &id)| w * u_crafted[id])
            .sum();
        let v1: f64 = fe1
            .shape_values(Point2::new(0.0, s).unwrap())
            .iter()
            .zip(d1.iter())
            .map(|(&w, &id)| w * u_crafted[id])
            .sum();
        assert!(
            (v0 - v1).abs() < 1e-12,
            "C0 trace jump across Q2/Q3 edge at s={}: {} vs {}",
            s,
            v0,
            v1
        );
    }
}

#[test]
fn hp_local_enrichment_improves_localized_peak_accuracy() {
    let mesh = QuadMesh::unit_square(4).unwrap();
    let alpha = 25.0;
    let exact = |p: Point2| {
        let dx = p.x - 0.25;
        let dy = p.y - 0.25;
        (-alpha * (dx * dx + dy * dy)).exp()
    };
    let grad = |p: Point2| {
        let u = exact(p);
        [
            -2.0 * alpha * (p.x - 0.25) * u,
            -2.0 * alpha * (p.y - 0.25) * u,
        ]
    };
    let source = |p: Point2| {
        let dx = p.x - 0.25;
        let dy = p.y - 0.25;
        (4.0 * alpha - 4.0 * alpha * alpha * (dx * dx + dy * dy)) * exact(p)
    };

    let solve = |degrees: Vec<usize>| -> (usize, f64) {
        let dofs = HpQuadDofHandler::new(&mesh, degrees).unwrap();
        let (a, b) = assemble_poisson_hp_quad(&mesh, &dofs, source).unwrap();
        let mut c = dofs.hp_constraints().unwrap();
        for &bd in dofs.boundary_dofs() {
            c.add(bd, exact(dofs.dof_points()[bd]), &[]).unwrap();
        }
        let closed = c.close().unwrap();
        let (ar, br) = closed.condense(&a, &b).unwrap();
        let (y, _) = conjugate_gradient(
            &ar,
            &br,
            CgOptions {
                max_iterations: 4000,
                relative_tolerance: 1e-13,
                absolute_tolerance: 1e-15,
            },
        )
        .unwrap();
        let u = closed.reconstruct(&y).unwrap();
        let (l2, _) = hp_quad_errors(&mesh, &dofs, &u, exact, grad).unwrap();
        (closed.free_dofs().len(), l2)
    };

    let (_, l2_q1) = solve(vec![1; mesh.cells().len()]);
    let graded: Vec<usize> = mesh
        .cells()
        .iter()
        .map(|cell| {
            let cx = 0.25 * cell.iter().map(|v| mesh.vertices()[v.0].x).sum::<f64>();
            let cy = 0.25 * cell.iter().map(|v| mesh.vertices()[v.0].y).sum::<f64>();
            let d = (cx - 0.25).hypot(cy - 0.25);
            if d < 0.30 {
                4
            } else if d < 0.55 {
                3
            } else if d < 0.80 {
                2
            } else {
                1
            }
        })
        .collect();
    let (free_hp, l2_hp) = solve(graded);
    let (free_q4, _) = solve(vec![4; mesh.cells().len()]);

    assert!(
        free_hp < free_q4,
        "graded hp should use fewer free DoFs than uniform Q4"
    );
    assert!(
        l2_hp < 0.05 * l2_q1,
        "graded hp L2={} should improve dramatically over Q1 L2={}",
        l2_hp,
        l2_q1
    );
}
