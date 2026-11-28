use dealii_rust::{
    base::Point2,
    high_order::{FeQ2d, QuadDofHandler},
    lac::{conjugate_gradient, CgOptions},
    mapping_q::{
        assemble_poisson_curved_quad, curved_dof_points, curved_quad_errors, CurvedQuadMesh,
        FlatManifold2d, Manifold2d, MappingQ2d, PolarManifold2d,
    },
};

#[test]
fn polar_manifold_projects_points_onto_circle() {
    let flat = FlatManifold2d;
    let p = Point2 { x: 2.5, y: -1.25 };
    assert_eq!(flat.project(p), p);

    let center = Point2 { x: 1.5, y: -2.0 };
    let radius = 3.0;
    let polar = PolarManifold2d { center, radius };

    for angle in [0.0_f64, 0.4, 1.25, 2.7, -0.9] {
        for scale in [0.25, 1.0, 4.5] {
            let sample = Point2 {
                x: center.x + scale * angle.cos(),
                y: center.y + scale * angle.sin(),
            };
            let proj = polar.project(sample);
            let dist = (proj.x - center.x).hypot(proj.y - center.y);
            assert!(
                (dist - radius).abs() < 1e-13,
                "projected radius {} != {}",
                dist,
                radius
            );
            let expected_x = center.x + radius * angle.cos();
            let expected_y = center.y + radius * angle.sin();
            assert!((proj.x - expected_x).abs() < 1e-13);
            assert!((proj.y - expected_y).abs() < 1e-13);
        }
    }

    // Point at center should still project cleanly onto the circle without NaN.
    let at_center = polar.project(center);
    assert!(at_center.x.is_finite() && at_center.y.is_finite());
    assert!(((at_center.x - center.x).hypot(at_center.y - center.y) - radius).abs() < 1e-13);
}

#[test]
fn mapping_q_rejects_invalid_and_inverted_cells() {
    let unit_q1 = vec![
        Point2 { x: 0.0, y: 0.0 },
        Point2 { x: 1.0, y: 0.0 },
        Point2 { x: 0.0, y: 1.0 },
        Point2 { x: 1.0, y: 1.0 },
    ];
    assert!(MappingQ2d::new(1, unit_q1.clone()).is_ok());

    // Invalid degree 0.
    assert!(MappingQ2d::new(0, vec![Point2 { x: 0.0, y: 0.0 }]).is_err());

    // Wrong control-point count for Q2 (expects 9, given 4).
    assert!(MappingQ2d::new(2, unit_q1.clone()).is_err());

    // Non-finite coordinate.
    let mut nan_q1 = unit_q1.clone();
    nan_q1[2].x = f64::NAN;
    assert!(MappingQ2d::new(1, nan_q1).is_err());

    // Clockwise / inverted Q1 cell: swap top and bottom rows.
    let inverted_q1 = vec![
        Point2 { x: 0.0, y: 1.0 },
        Point2 { x: 1.0, y: 1.0 },
        Point2 { x: 0.0, y: 0.0 },
        Point2 { x: 1.0, y: 0.0 },
    ];
    assert!(MappingQ2d::new(1, inverted_q1).is_err());

    // Collapsed / collinear points.
    let collinear_q1 = vec![
        Point2 { x: 0.0, y: 0.0 },
        Point2 { x: 1.0, y: 0.0 },
        Point2 { x: 2.0, y: 0.0 },
        Point2 { x: 3.0, y: 0.0 },
    ];
    assert!(MappingQ2d::new(1, collinear_q1).is_err());

    // Q2 cell distorted enough to invert Jacobian at Gauss-Legendre points.
    let mut folded_q2 = Vec::with_capacity(9);
    for iy in 0..3 {
        for ix in 0..3 {
            folded_q2.push(Point2 {
                x: 0.5 * ix as f64,
                y: 0.5 * iy as f64,
            });
        }
    }
    // Pull bottom-middle control point far above the top edge.
    folded_q2[1].y = 2.0;
    assert!(MappingQ2d::new(2, folded_q2).is_err());

    // Invalid quarter_annulus arguments.
    assert!(CurvedQuadMesh::quarter_annulus(0, 4, 1.0, 2.0, 2).is_err());
    assert!(CurvedQuadMesh::quarter_annulus(2, 0, 1.0, 2.0, 2).is_err());
    assert!(CurvedQuadMesh::quarter_annulus(2, 4, 0.0, 2.0, 2).is_err());
    assert!(CurvedQuadMesh::quarter_annulus(2, 4, 2.0, 1.0, 2).is_err());
    assert!(CurvedQuadMesh::quarter_annulus(2, 4, 1.0, 2.0, 0).is_err());
}

#[test]
fn curved_quarter_annulus_area_converges_superlinearly_with_mapping_degree() {
    let r_inner = 1.0;
    let r_outer = 2.0;
    let exact_area = std::f64::consts::FRAC_PI_4 * (r_outer * r_outer - r_inner * r_inner);

    let m1 = CurvedQuadMesh::quarter_annulus(2, 4, r_inner, r_outer, 1).unwrap();
    let m2 = CurvedQuadMesh::quarter_annulus(2, 4, r_inner, r_outer, 2).unwrap();
    let m3 = CurvedQuadMesh::quarter_annulus(2, 4, r_inner, r_outer, 3).unwrap();

    let err1 = (m1.total_area().unwrap() - exact_area).abs();
    let err2 = (m2.total_area().unwrap() - exact_area).abs();
    let err3 = (m3.total_area().unwrap() - exact_area).abs();

    assert!(
        err3 < 1e-6,
        "Q3 quarter-annulus area error on 2x4 grid too large: {}",
        err3
    );
    assert!(
        err2 < err1 * 1e-2,
        "Q2 area error ({}) should vastly beat Q1 ({})",
        err2,
        err1
    );
    assert!(
        err3 < err2 * 1e-2,
        "Q3 area error ({}) should vastly beat Q2 ({})",
        err3,
        err2
    );
}

#[test]
fn curved_poisson_q2_and_q3_converge_on_quarter_annulus() {
    let r_inner = 1.0;
    let r_outer = 2.0;

    let exact = |p: Point2| {
        let r2 = p.x * p.x + p.y * p.y;
        (r2 - r_inner * r_inner) * (r_outer * r_outer - r2)
    };
    let exact_grad = |p: Point2| {
        let r2 = p.x * p.x + p.y * p.y;
        let factor = 2.0 * ((r_inner * r_inner + r_outer * r_outer) - 2.0 * r2);
        [factor * p.x, factor * p.y]
    };
    let source = |p: Point2| {
        let r2 = p.x * p.x + p.y * p.y;
        16.0 * r2 - 4.0 * (r_inner * r_inner + r_outer * r_outer)
    };

    let solve_for = |n_r: usize, n_theta: usize, degree: usize| -> (f64, f64) {
        let curved =
            CurvedQuadMesh::quarter_annulus(n_r, n_theta, r_inner, r_outer, degree).unwrap();
        let dofs = QuadDofHandler::new(curved.mesh(), degree).unwrap();
        let dof_pts = curved_dof_points(&curved, &dofs).unwrap();
        let (a, b) = assemble_poisson_curved_quad(&curved, &dofs, source).unwrap();
        let dirichlet: Vec<(usize, f64)> = dofs
            .boundary_dofs()
            .iter()
            .map(|&d| (d, exact(dof_pts[d])))
            .collect();
        let (a, b) = a.with_dirichlet(&b, &dirichlet).unwrap();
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
        curved_quad_errors(&curved, &dofs, &u, exact, exact_grad).unwrap()
    };

    let (l2_q2_coarse, h1_q2_coarse) = solve_for(2, 4, 2);
    let (l2_q2_fine, h1_q2_fine) = solve_for(4, 8, 2);
    let q2_l2_ratio = l2_q2_coarse / l2_q2_fine;
    let q2_h1_ratio = h1_q2_coarse / h1_q2_fine;
    assert!(
        q2_l2_ratio > 6.5 && q2_l2_ratio < 10.5,
        "Q2 L2 ratio expected ~8x, got {:.3} ({:.4e} -> {:.4e})",
        q2_l2_ratio,
        l2_q2_coarse,
        l2_q2_fine
    );
    assert!(
        q2_h1_ratio > 3.5 && q2_h1_ratio < 5.0,
        "Q2 H1 ratio expected ~4x, got {:.3}",
        q2_h1_ratio
    );

    let (l2_q3_coarse, h1_q3_coarse) = solve_for(2, 4, 3);
    let (l2_q3_fine, h1_q3_fine) = solve_for(4, 8, 3);
    let q3_l2_ratio = l2_q3_coarse / l2_q3_fine;
    let q3_h1_ratio = h1_q3_coarse / h1_q3_fine;
    assert!(
        q3_l2_ratio > 13.0 && q3_l2_ratio < 20.0,
        "Q3 L2 ratio expected ~16x, got {:.3} ({:.4e} -> {:.4e})",
        q3_l2_ratio,
        l2_q3_coarse,
        l2_q3_fine
    );
    assert!(
        q3_h1_ratio > 6.5 && q3_h1_ratio < 10.0,
        "Q3 H1 ratio expected ~8x, got {:.3}",
        q3_h1_ratio
    );
}

#[test]
fn mapping_q_jacobian_gradients_and_curved_dof_points_match_exact_geometry() {
    // Non-trivial affine-sheared Q2 mapping: F(xi, eta) = (2*xi + 0.5*eta, 0.25*xi + 3*eta).
    let fe2 = FeQ2d::new(2).unwrap();
    let mut cps = Vec::with_capacity(fe2.dof_count());
    for &p in fe2.support_points() {
        cps.push(Point2 {
            x: 2.0 * p.x + 0.5 * p.y,
            y: 0.25 * p.x + 3.0 * p.y,
        });
    }
    let map = MappingQ2d::new(2, cps).unwrap();
    let ref_pt = Point2 { x: 0.3, y: 0.7 };
    let phys = map.map(ref_pt).unwrap();
    assert!((phys.x - (2.0 * 0.3 + 0.5 * 0.7)).abs() < 1e-14);
    assert!((phys.y - (0.25 * 0.3 + 3.0 * 0.7)).abs() < 1e-14);

    let j = map.jacobian(ref_pt).unwrap();
    assert!((j[0][0] - 2.0).abs() < 1e-14);
    assert!((j[0][1] - 0.5).abs() < 1e-14);
    assert!((j[1][0] - 0.25).abs() < 1e-14);
    assert!((j[1][1] - 3.0).abs() < 1e-14);

    let expected_det = 2.0 * 3.0 - 0.5 * 0.25;
    assert!((map.determinant(ref_pt).unwrap() - expected_det).abs() < 1e-14);
    assert!((map.area().unwrap() - expected_det).abs() < 1e-13);

    // Verify physical gradients reproduce exact gradient of linear physical field f(x, y) = 4*x - 5*y.
    let fe3 = FeQ2d::new(3).unwrap();
    let vals: Vec<f64> = fe3
        .support_points()
        .iter()
        .map(|&rp| {
            let p = map.map(rp).unwrap();
            4.0 * p.x - 5.0 * p.y
        })
        .collect();
    let pgrads = map.physical_gradients(&fe3, ref_pt).unwrap();
    let mut grad = [0.0; 2];
    for (u, g) in vals.iter().zip(&pgrads) {
        grad[0] += u * g[0];
        grad[1] += u * g[1];
    }
    assert!((grad[0] - 4.0).abs() < 1e-12);
    assert!((grad[1] - (-5.0)).abs() < 1e-12);

    // Verify curved_dof_points on quarter_annulus places isoparametric arc DoFs on exact circles.
    let r_inner = 1.0;
    let r_outer = 2.0;
    let curved = CurvedQuadMesh::quarter_annulus(2, 3, r_inner, r_outer, 3).unwrap();
    let dofs_iso = QuadDofHandler::new(curved.mesh(), 3).unwrap();
    let pts_iso = curved_dof_points(&curved, &dofs_iso).unwrap();
    assert_eq!(pts_iso.len(), dofs_iso.dof_count());
    for &bd in dofs_iso.boundary_dofs() {
        let p = pts_iso[bd];
        let r = p.x.hypot(p.y);
        let on_x_axis = p.y.abs() < 1e-13;
        let on_y_axis = p.x.abs() < 1e-13;
        if !on_x_axis && !on_y_axis {
            assert!(
                (r - r_inner).abs() < 1e-13 || (r - r_outer).abs() < 1e-13,
                "isoparametric arc DoF radius {} not exact",
                r
            );
        }
    }

    // Mixed FE/mapping degree (Q2 DoFs on Q3 mapping) is also supported.
    let dofs_q2 = QuadDofHandler::new(curved.mesh(), 2).unwrap();
    let pts_q2 = curved_dof_points(&curved, &dofs_q2).unwrap();
    assert_eq!(pts_q2.len(), dofs_q2.dof_count());
    for &bd in dofs_q2.boundary_dofs() {
        let p = pts_q2[bd];
        let r = p.x.hypot(p.y);
        let on_inner = (r - r_inner).abs() < 1e-3;
        let on_outer = (r - r_outer).abs() < 1e-3;
        let on_x_axis = p.y.abs() < 1e-13;
        let on_y_axis = p.x.abs() < 1e-13;
        assert!(on_inner || on_outer || on_x_axis || on_y_axis);
    }
}
