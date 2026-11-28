//! Contract, exact-sequence, and convergence tests for 2D `ND0`
//! Nédélec `H(curl)` edge elements on `Mesh2`.
use dealii_rust::{
    base::{triangle_determinant, Point2},
    fe::AffineTriangle,
    grid::{CellId, Mesh2, VertexId},
    lac::{conjugate_gradient, CgOptions, CsrMatrix},
    nedelec::{
        assemble_maxwell_nd0, cell_basis_curls, cell_basis_values, interpolate_tangential_boundary,
        nd0_errors, Nedelec0DofHandler,
    },
    quadrature::{line_degree_5, triangle_degree_5},
};
use std::collections::BTreeMap;

fn distorted_two_triangle_mesh() -> Mesh2 {
    // Non-axis-aligned quadrilateral split along diagonal (0, 2) into two CCW triangles.
    let vertices = vec![
        Point2 { x: 0.0, y: 0.0 },
        Point2 { x: 1.2, y: 0.15 },
        Point2 { x: 0.95, y: 1.1 },
        Point2 { x: -0.1, y: 0.85 },
    ];
    let cells = vec![
        [VertexId(0), VertexId(1), VertexId(2)],
        [VertexId(0), VertexId(2), VertexId(3)],
    ];
    Mesh2::new(vertices, cells).unwrap()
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

fn solve_maxwell<J, G>(
    mesh: &Mesh2,
    kappa: f64,
    rhs_fn: J,
    dirichlet_field: G,
) -> (Nedelec0DofHandler, Vec<f64>)
where
    J: Fn(Point2) -> [f64; 2],
    G: Fn(Point2) -> [f64; 2],
{
    let dofs = Nedelec0DofHandler::new(mesh).unwrap();
    let (a, rhs) = assemble_maxwell_nd0(mesh, &dofs, kappa, rhs_fn).unwrap();
    assert_matrix_symmetric(&a, 1e-13);

    let bc = interpolate_tangential_boundary(mesh, &dofs, dirichlet_field).unwrap();
    let (a_bc, rhs_bc) = a.with_dirichlet(&rhs, &bc).unwrap();
    assert_matrix_symmetric(&a_bc, 1e-13);

    let (sol, report) = conjugate_gradient(
        &a_bc,
        &rhs_bc,
        CgOptions {
            max_iterations: (dofs.n_dofs() * 10).max(2000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    assert!(
        report.residual_norm < 1e-11,
        "CG residual too large: {}",
        report.residual_norm
    );
    (dofs, sol)
}

#[test]
fn nd0_tangential_circulation_and_discrete_gradient_in_kernel() {
    let meshes = [
        distorted_two_triangle_mesh(),
        Mesh2::unit_square(2).unwrap(),
    ];
    let line_quad = line_degree_5();
    let tri_quad = triangle_degree_5();

    for mesh in &meshes {
        let dofs = Nedelec0DofHandler::new(mesh).unwrap();
        let mut shared_edges: BTreeMap<usize, Vec<CellId>> = BTreeMap::new();

        for cell_idx in 0..mesh.cells().len() {
            let cell_id = CellId(cell_idx);
            let pts = mesh.cell_points(cell_id).unwrap();
            let det = triangle_determinant(pts).unwrap();
            let area = 0.5 * det;
            let c_dofs = dofs.cell_dofs(cell_id).unwrap();
            let signs = dofs.cell_edge_signs(cell_id).unwrap();
            let curls = cell_basis_curls(pts, signs).unwrap();

            for e in 0..3 {
                shared_edges.entry(c_dofs[e]).or_default().push(cell_id);
                let expected_curl = signs[e] / area;
                assert!((curls[e] - expected_curl).abs() < 1e-13);

                // Verify tangential circulation Kronecker delta int_{e'} psi_e . t_{e'} ds = delta_{e, e'}
                // and Stokes' theorem sum_{e'} int_{e'} psi_e . t_{dT} ds = area * curl(psi_e).
                let mut total_boundary_circ = 0.0;
                for ep in 0..3 {
                    let a = pts[(ep + 1) % 3];
                    let b = pts[(ep + 2) % 3];
                    let dx = b.x - a.x;
                    let dy = b.y - a.y;
                    let len_ep = dx.hypot(dy);
                    let ccw_t = [dx / len_ep, dy / len_ep];
                    let canon_t = dofs.edge_tangent(c_dofs[ep]).unwrap();
                    let expected_canon = if e == ep { 1.0 } else { 0.0 };
                    let expected_ccw = if e == ep { signs[e] } else { 0.0 };

                    let mut edge_int_canon = 0.0;
                    let mut edge_int_ccw = 0.0;
                    for q in &line_quad {
                        let x = Point2 {
                            x: a.x + q.point * dx,
                            y: a.y + q.point * dy,
                        };
                        let vals = cell_basis_values(pts, signs, x).unwrap();
                        let dot_canon = vals[e][0] * canon_t[0] + vals[e][1] * canon_t[1];
                        let dot_ccw = vals[e][0] * ccw_t[0] + vals[e][1] * ccw_t[1];
                        edge_int_canon += q.weight * dot_canon;
                        edge_int_ccw += q.weight * dot_ccw;
                    }
                    let circ_canon = len_ep * edge_int_canon;
                    let circ_ccw = len_ep * edge_int_ccw;
                    assert!(
                        (circ_canon - expected_canon).abs() < 1e-13,
                        "tangential circulation Kronecker delta mismatch: {} vs {}",
                        circ_canon,
                        expected_canon
                    );
                    assert!(
                        (circ_ccw - expected_ccw).abs() < 1e-13,
                        "CCW boundary circulation mismatch: {} vs {}",
                        circ_ccw,
                        expected_ccw
                    );
                    total_boundary_circ += circ_ccw;
                }
                assert!((total_boundary_circ - area * curls[e]).abs() < 1e-13);
            }
        }

        // Exact tangential continuity across every shared interior edge.
        for (&edge_dof, sides) in &shared_edges {
            if sides.len() == 2 {
                let [lo, hi] = dofs.edge_vertices(edge_dof).unwrap();
                let p_lo = mesh.vertices()[lo.0];
                let p_hi = mesh.vertices()[hi.0];
                let t = dofs.edge_tangent(edge_dof).unwrap();
                let len = dofs.edge_length(edge_dof).unwrap();

                let mut unit_sol = vec![0.0; dofs.n_dofs()];
                unit_sol[edge_dof] = 1.0;

                for q in &line_quad {
                    let x = Point2 {
                        x: p_lo.x + q.point * (p_hi.x - p_lo.x),
                        y: p_lo.y + q.point * (p_hi.y - p_lo.y),
                    };
                    let f0 = dofs.eval_field(mesh, sides[0], &unit_sol, x).unwrap();
                    let f1 = dofs.eval_field(mesh, sides[1], &unit_sol, x).unwrap();
                    let t0 = f0[0] * t[0] + f0[1] * t[1];
                    let t1 = f1[0] * t[0] + f1[1] * t[1];
                    assert!((t0 - 1.0 / len).abs() < 1e-13);
                    assert!((t1 - 1.0 / len).abs() < 1e-13);
                    assert!((t0 - t1).abs() < 1e-13);
                }
            }
        }

        // Discrete exact sequence: for ANY P1 nodal potential phi, edge differences
        // u_e = phi(hi) - phi(lo) satisfy curl(E_h) = 0 identically on every cell.
        let phi_vals: Vec<f64> = mesh
            .vertices()
            .iter()
            .map(|p| p.x * p.x - 2.0 * p.x * p.y + (p.x + 2.0 * p.y).sin() + 0.5 * p.y)
            .collect();
        let mut grad_sol = vec![0.0; dofs.n_dofs()];
        for edge_dof in 0..dofs.n_dofs() {
            let [lo, hi] = dofs.edge_vertices(edge_dof).unwrap();
            grad_sol[edge_dof] = phi_vals[hi.0] - phi_vals[lo.0];
        }
        for cell_idx in 0..mesh.cells().len() {
            let cell_id = CellId(cell_idx);
            let curl_val = dofs.eval_curl(mesh, cell_id, &grad_sol).unwrap();
            assert!(
                curl_val.abs() < 1e-13,
                "discrete gradient curl not zero on cell {}: {}",
                cell_idx,
                curl_val
            );
        }

        // Furthermore, for an affine potential phi(x, y) = 3x - 5y + 2, E_h equals grad(phi) = (3, -5).
        let affine_vals: Vec<f64> = mesh
            .vertices()
            .iter()
            .map(|p| 3.0 * p.x - 5.0 * p.y + 2.0)
            .collect();
        let mut affine_sol = vec![0.0; dofs.n_dofs()];
        for edge_dof in 0..dofs.n_dofs() {
            let [lo, hi] = dofs.edge_vertices(edge_dof).unwrap();
            affine_sol[edge_dof] = affine_vals[hi.0] - affine_vals[lo.0];
        }
        for cell_idx in 0..mesh.cells().len() {
            let cell_id = CellId(cell_idx);
            let mapping = AffineTriangle::new(mesh.cell_points(cell_id).unwrap()).unwrap();
            for q in &tri_quad {
                let x = mapping.map(q.point);
                let e_h = dofs.eval_field(mesh, cell_id, &affine_sol, x).unwrap();
                assert!((e_h[0] - 3.0).abs() < 1e-13);
                assert!((e_h[1] + 5.0).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn nd0_reproduces_constant_vector_field_exactly() {
    let kappa = 1.5;
    let exact_e = |_p: Point2| [2.0, -3.0];
    let exact_curl = |_p: Point2| 0.0;
    let rhs_j = |_p: Point2| [kappa * 2.0, kappa * (-3.0)];

    for mesh in &[
        distorted_two_triangle_mesh(),
        Mesh2::unit_square(2).unwrap(),
    ] {
        let (dofs, sol) = solve_maxwell(mesh, kappa, rhs_j, exact_e);
        let (l2_err, curl_err) = nd0_errors(mesh, &dofs, &sol, exact_e, exact_curl).unwrap();
        assert!(
            l2_err < 1e-12,
            "constant vector field L2 error too large: {}",
            l2_err
        );
        assert!(
            curl_err < 1e-12,
            "constant vector field curl L2 error too large: {}",
            curl_err
        );
    }
}

#[test]
fn nd0_converges_first_order_in_l2_and_hcurl() {
    let pi = std::f64::consts::PI;
    let kappa = 1.0;
    let exact_e = |p: Point2| [(pi * p.y).sin(), (pi * p.x).sin()];
    let exact_curl = |p: Point2| pi * ((pi * p.x).cos() - (pi * p.y).cos());
    let rhs_j = |p: Point2| {
        let scale = pi * pi + kappa;
        [scale * (pi * p.y).sin(), scale * (pi * p.x).sin()]
    };

    let mut l2_errors = Vec::new();
    let mut curl_errors = Vec::new();

    for n in [2usize, 4usize].iter().copied() {
        let mesh = Mesh2::unit_square(n).unwrap();
        let (dofs, sol) = solve_maxwell(&mesh, kappa, rhs_j, exact_e);
        let (l2_err, curl_err) = nd0_errors(&mesh, &dofs, &sol, exact_e, exact_curl).unwrap();
        l2_errors.push(l2_err);
        curl_errors.push(curl_err);
    }

    let l2_ratio = l2_errors[0] / l2_errors[1];
    let curl_ratio = curl_errors[0] / curl_errors[1];
    assert!(
        l2_ratio > 1.7,
        "expected ~2x O(h) drop in E L2 error from n=2 to n=4, got ratio {} ({} -> {})",
        l2_ratio,
        l2_errors[0],
        l2_errors[1]
    );
    assert!(
        curl_ratio > 1.7,
        "expected ~2x O(h) drop in curl L2 error from n=2 to n=4, got ratio {} ({} -> {})",
        curl_ratio,
        curl_errors[0],
        curl_errors[1]
    );
}

#[test]
fn nd0_rejects_nonpositive_kappa_and_bad_solution_length() {
    let mesh2 = Mesh2::unit_square(2).unwrap();
    let mesh3 = Mesh2::unit_square(3).unwrap();
    let dofs2 = Nedelec0DofHandler::new(&mesh2).unwrap();

    assert!(dofs2.cell_dofs(CellId(mesh2.cells().len())).is_err());
    assert!(dofs2.cell_edge_signs(CellId(mesh2.cells().len())).is_err());
    assert!(dofs2.edge_vertices(dofs2.n_dofs()).is_err());
    assert!(dofs2.edge_tangent(dofs2.n_dofs()).is_err());
    assert!(dofs2.edge_length(dofs2.n_dofs()).is_err());

    assert!(assemble_maxwell_nd0(&mesh2, &dofs2, 0.0, |_| [0.0, 0.0]).is_err());
    assert!(assemble_maxwell_nd0(&mesh2, &dofs2, -1.0, |_| [0.0, 0.0]).is_err());
    assert!(assemble_maxwell_nd0(&mesh2, &dofs2, f64::NAN, |_| [0.0, 0.0]).is_err());
    assert!(assemble_maxwell_nd0(&mesh2, &dofs2, f64::INFINITY, |_| [0.0, 0.0]).is_err());
    assert!(assemble_maxwell_nd0(&mesh3, &dofs2, 1.0, |_| [0.0, 0.0]).is_err());
    assert!(assemble_maxwell_nd0(&mesh2, &dofs2, 1.0, |_| [f64::NAN, 0.0]).is_err());

    assert!(interpolate_tangential_boundary(&mesh3, &dofs2, |_| [0.0, 0.0]).is_err());
    assert!(interpolate_tangential_boundary(&mesh2, &dofs2, |_| [0.0, f64::INFINITY]).is_err());

    let bad_short = vec![0.0; dofs2.n_dofs() - 1];
    let bad_long = vec![0.0; dofs2.n_dofs() + 1];
    assert!(nd0_errors(&mesh2, &dofs2, &bad_short, |_| [0.0, 0.0], |_| 0.0).is_err());
    assert!(nd0_errors(&mesh2, &dofs2, &bad_long, |_| [0.0, 0.0], |_| 0.0).is_err());
    assert!(dofs2
        .eval_field(&mesh2, CellId(0), &bad_short, Point2 { x: 0.1, y: 0.1 })
        .is_err());
    assert!(dofs2.eval_curl(&mesh2, CellId(0), &bad_long).is_err());

    let mut nonfinite_sol = vec![0.0; dofs2.n_dofs()];
    nonfinite_sol[0] = f64::NAN;
    assert!(nd0_errors(&mesh2, &dofs2, &nonfinite_sol, |_| [0.0, 0.0], |_| 0.0).is_err());
    assert!(nd0_errors(
        &mesh3,
        &dofs2,
        &vec![0.0; dofs2.n_dofs()],
        |_| [0.0, 0.0],
        |_| 0.0
    )
    .is_err());
}
