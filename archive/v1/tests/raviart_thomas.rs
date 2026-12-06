//! Contract, conservation, and convergence tests for 2D `RT0`–`DG0`
//! mixed Poisson / Darcy finite elements on `Mesh2`.
use dealii_rust::{
    base::{triangle_determinant, Point2},
    fe::AffineTriangle,
    grid::{CellId, Mesh2, VertexId},
    lac::CsrMatrix,
    quadrature::{line_degree_5, triangle_degree_5},
    raviart_thomas::{
        assemble_mixed_poisson_rt0, cell_basis_divergences, cell_basis_values, rt0_errors,
        Rt0DofHandler,
    },
    stokes::{gmres, KrylovOptions},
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

fn solve_mixed_poisson<F, G>(mesh: &Mesh2, source: F, dirichlet: G) -> (Rt0DofHandler, Vec<f64>)
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> f64,
{
    let dofs = Rt0DofHandler::new(mesh).unwrap();
    let (a, rhs) = assemble_mixed_poisson_rt0(mesh, &dofs, source, dirichlet).unwrap();
    assert_matrix_symmetric(&a, 1e-13);

    let (sol, report) = gmres(
        &a,
        &rhs,
        dofs.total_dofs(),
        KrylovOptions {
            max_iterations: (dofs.total_dofs() * 10).max(2000),
            relative_tolerance: 1e-13,
            absolute_tolerance: 1e-15,
        },
    )
    .unwrap();
    assert!(
        report.residual_norm < 1e-11,
        "GMRES residual too large: {}",
        report.residual_norm
    );
    (dofs, sol)
}

fn cell_boundary_flux_integral(
    mesh: &Mesh2,
    dofs: &Rt0DofHandler,
    cell_id: CellId,
    sol: &[f64],
) -> f64 {
    let pts = mesh.cell_points(cell_id).unwrap();
    let line_quad = line_degree_5();
    let mut total = 0.0;
    for e in 0..3 {
        let a = pts[(e + 1) % 3];
        let b = pts[(e + 2) % 3];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = dx.hypot(dy);
        let outward_normal = [dy / len, -dx / len];
        let mut edge_avg = 0.0;
        for q in &line_quad {
            let x = Point2 {
                x: a.x + q.point * dx,
                y: a.y + q.point * dy,
            };
            let flux = dofs.eval_flux(mesh, cell_id, sol, x).unwrap();
            edge_avg += q.weight * (flux[0] * outward_normal[0] + flux[1] * outward_normal[1]);
        }
        total += len * edge_avg;
    }
    total
}

fn cell_source_integral<F>(mesh: &Mesh2, cell_id: CellId, source: &F) -> f64
where
    F: Fn(Point2) -> f64,
{
    let pts = mesh.cell_points(cell_id).unwrap();
    let mapping = AffineTriangle::new(pts).unwrap();
    let det = mapping.determinant();
    triangle_degree_5()
        .iter()
        .map(|q| det * q.weight * source(mapping.map(q.point)))
        .sum()
}

#[test]
fn rt0_normal_flux_and_divergence_identities() {
    let meshes = [
        distorted_two_triangle_mesh(),
        Mesh2::unit_square(2).unwrap(),
    ];
    let line_quad = line_degree_5();
    let tri_quad = triangle_degree_5();

    for mesh in &meshes {
        let dofs = Rt0DofHandler::new(mesh).unwrap();
        let mut shared_edges: BTreeMap<usize, Vec<(CellId, usize)>> = BTreeMap::new();

        for cell_idx in 0..mesh.cells().len() {
            let cell_id = CellId(cell_idx);
            let pts = mesh.cell_points(cell_id).unwrap();
            let det = triangle_determinant(pts).unwrap();
            let area = 0.5 * det;
            let f_dofs = dofs.cell_flux_dofs(cell_id).unwrap();
            let signs = dofs.cell_edge_signs(cell_id).unwrap();
            let divs = cell_basis_divergences(pts, signs).unwrap();

            for e in 0..3 {
                shared_edges
                    .entry(f_dofs[e])
                    .or_default()
                    .push((cell_id, e));
                let edge_len = dofs.edge_length(f_dofs[e]).unwrap();
                let expected_div = signs[e] * edge_len / area;
                assert!((divs[e] - expected_div).abs() < 1e-13);

                // Verify normal flux Kronecker delta along all three edges and Divergence Theorem.
                let mut total_boundary_flux = 0.0;
                for ep in 0..3 {
                    let a = pts[(ep + 1) % 3];
                    let b = pts[(ep + 2) % 3];
                    let dx = b.x - a.x;
                    let dy = b.y - a.y;
                    let len_ep = dx.hypot(dy);
                    let outward_n = [dy / len_ep, -dx / len_ep];
                    let canon_n = dofs.edge_normal(f_dofs[ep]).unwrap();
                    let expected_outward = if e == ep { signs[e] } else { 0.0 };
                    let expected_canon = if e == ep { 1.0 } else { 0.0 };

                    let mut edge_int_outward = 0.0;
                    for q in &line_quad {
                        let x = Point2 {
                            x: a.x + q.point * dx,
                            y: a.y + q.point * dy,
                        };
                        let vals = cell_basis_values(pts, signs, x).unwrap();
                        let dot_outward = vals[e][0] * outward_n[0] + vals[e][1] * outward_n[1];
                        let dot_canon = vals[e][0] * canon_n[0] + vals[e][1] * canon_n[1];
                        assert!(
                            (dot_outward - expected_outward).abs() < 1e-13,
                            "pointwise outward normal flux mismatch: {} vs {}",
                            dot_outward,
                            expected_outward
                        );
                        assert!(
                            (dot_canon - expected_canon).abs() < 1e-13,
                            "pointwise canonical normal flux mismatch: {} vs {}",
                            dot_canon,
                            expected_canon
                        );
                        edge_int_outward += q.weight * dot_outward;
                    }
                    let integrated = len_ep * edge_int_outward;
                    let expected_int = if e == ep { signs[e] * edge_len } else { 0.0 };
                    assert!((integrated - expected_int).abs() < 1e-13);
                    total_boundary_flux += integrated;
                }
                assert!((total_boundary_flux - area * divs[e]).abs() < 1e-13);
            }

            // Constant vector field reproduction: sigma_e = c . n_e reproduces c identically.
            let c_vec = [1.75, -2.5];
            let mut sol_const = vec![0.0; dofs.total_dofs()];
            for e in 0..3 {
                let n_e = dofs.edge_normal(f_dofs[e]).unwrap();
                sol_const[f_dofs[e]] = c_vec[0] * n_e[0] + c_vec[1] * n_e[1];
            }
            let mapping = AffineTriangle::new(pts).unwrap();
            for q in &tri_quad {
                let x = mapping.map(q.point);
                let val = dofs.eval_flux(mesh, cell_id, &sol_const, x).unwrap();
                assert!((val[0] - c_vec[0]).abs() < 1e-13);
                assert!((val[1] - c_vec[1]).abs() < 1e-13);
            }
            assert!(
                dofs.eval_divergence(mesh, cell_id, &sol_const)
                    .unwrap()
                    .abs()
                    < 1e-13
            );
        }

        // Exact normal flux continuity across every shared interior edge.
        for (&edge_dof, sides) in &shared_edges {
            if sides.len() == 2 {
                let [va, vb] = dofs.edge_vertices(edge_dof).unwrap();
                let pa = mesh.vertices()[va.0];
                let pb = mesh.vertices()[vb.0];
                let canon_n = dofs.edge_normal(edge_dof).unwrap();

                let mut unit_sol = vec![0.0; dofs.total_dofs()];
                unit_sol[edge_dof] = 1.0;

                for q in &line_quad {
                    let x = Point2 {
                        x: pa.x + q.point * (pb.x - pa.x),
                        y: pa.y + q.point * (pb.y - pa.y),
                    };
                    let f0 = dofs.eval_flux(mesh, sides[0].0, &unit_sol, x).unwrap();
                    let f1 = dofs.eval_flux(mesh, sides[1].0, &unit_sol, x).unwrap();
                    let n0 = f0[0] * canon_n[0] + f0[1] * canon_n[1];
                    let n1 = f1[0] * canon_n[0] + f1[1] * canon_n[1];
                    assert!((n0 - 1.0).abs() < 1e-13);
                    assert!((n1 - 1.0).abs() < 1e-13);
                    assert!((n0 - n1).abs() < 1e-13);
                }
            }
        }
    }
}

#[test]
fn rt0_reproduces_constant_flux_linear_potential_and_conserves_mass() {
    let exact_u = |p: Point2| 2.0 * p.x - 3.0 * p.y + 1.0;
    let exact_sigma = |_p: Point2| [-2.0, 3.0];
    let source = |_p: Point2| 0.0;

    for mesh in [
        distorted_two_triangle_mesh(),
        Mesh2::unit_square(2).unwrap(),
    ] {
        let (dofs, sol) = solve_mixed_poisson(&mesh, source, exact_u);
        let (_u_l2, sigma_l2) = rt0_errors(&mesh, &dofs, &sol, exact_u, exact_sigma).unwrap();
        assert!(
            sigma_l2 < 1e-11,
            "constant flux L2 error too large: {}",
            sigma_l2
        );

        let tri_quad = triangle_degree_5();
        for cell_idx in 0..mesh.cells().len() {
            let cell_id = CellId(cell_idx);
            let pts = mesh.cell_points(cell_id).unwrap();
            let mapping = AffineTriangle::new(pts).unwrap();
            let det = mapping.determinant();
            let area = 0.5 * det;

            // DG0 potential equals exact cell average of the linear solution.
            let cell_avg_u: f64 = tri_quad
                .iter()
                .map(|q| det * q.weight * exact_u(mapping.map(q.point)))
                .sum::<f64>()
                / area;
            let u_h = dofs.eval_pressure(cell_id, &sol).unwrap();
            assert!(
                (u_h - cell_avg_u).abs() < 1e-11,
                "cell average potential mismatch: {} vs {}",
                u_h,
                cell_avg_u
            );

            // Cellwise flux conservation: int_{dT} sigma_h . n ds = int_T f dx = 0.
            let flux_balance = cell_boundary_flux_integral(&mesh, &dofs, cell_id, &sol);
            assert!(
                flux_balance.abs() < 1e-11,
                "cell {} flux conservation error: {}",
                cell_idx,
                flux_balance
            );
        }
    }
}

#[test]
fn rt0_converges_first_order_on_smooth_problem() {
    let pi = std::f64::consts::PI;
    let exact_u = |p: Point2| (pi * p.x).sin() * (pi * p.y).sin();
    let exact_sigma = |p: Point2| {
        [
            -pi * (pi * p.x).cos() * (pi * p.y).sin(),
            -pi * (pi * p.x).sin() * (pi * p.y).cos(),
        ]
    };
    let source = |p: Point2| 2.0 * pi * pi * (pi * p.x).sin() * (pi * p.y).sin();

    let mut u_errors = Vec::new();
    let mut sigma_errors = Vec::new();

    for n in [2usize, 4usize] {
        let mesh = Mesh2::unit_square(n).unwrap();
        let (dofs, sol) = solve_mixed_poisson(&mesh, source, exact_u);
        let (u_l2, sigma_l2) = rt0_errors(&mesh, &dofs, &sol, exact_u, exact_sigma).unwrap();
        u_errors.push(u_l2);
        sigma_errors.push(sigma_l2);

        // Exact cellwise divergence balance on every triangle: |int_{dT} sigma_h . n - int_T f| < 1e-11.
        for cell_idx in 0..mesh.cells().len() {
            let cell_id = CellId(cell_idx);
            let boundary_flux = cell_boundary_flux_integral(&mesh, &dofs, cell_id, &sol);
            let rhs_int = cell_source_integral(&mesh, cell_id, &source);
            let balance_err = (boundary_flux - rhs_int).abs();
            assert!(
                balance_err < 1e-11,
                "n={} cell {} divergence balance error: {}",
                n,
                cell_idx,
                balance_err
            );
        }
    }

    let u_ratio = u_errors[0] / u_errors[1];
    let sigma_ratio = sigma_errors[0] / sigma_errors[1];
    assert!(
        u_ratio > 1.7,
        "expected ~2x O(h) drop in u_L2 from n=2 to n=4, got ratio {} ({} -> {})",
        u_ratio,
        u_errors[0],
        u_errors[1]
    );
    assert!(
        sigma_ratio > 1.7,
        "expected ~2x O(h) drop in sigma_L2 from n=2 to n=4, got ratio {} ({} -> {})",
        sigma_ratio,
        sigma_errors[0],
        sigma_errors[1]
    );
}

#[test]
fn rt0_rejects_mismatched_and_nonfinite_inputs() {
    let mesh2 = Mesh2::unit_square(2).unwrap();
    let mesh3 = Mesh2::unit_square(3).unwrap();
    let dofs2 = Rt0DofHandler::new(&mesh2).unwrap();

    assert!(dofs2.cell_flux_dofs(CellId(mesh2.cells().len())).is_err());
    assert!(dofs2
        .cell_pressure_dof(CellId(mesh2.cells().len()))
        .is_err());
    assert!(dofs2.edge_vertices(dofs2.n_flux_dofs()).is_err());
    assert!(dofs2.edge_normal(dofs2.n_flux_dofs()).is_err());
    assert!(dofs2.edge_length(dofs2.n_flux_dofs()).is_err());

    assert!(assemble_mixed_poisson_rt0(&mesh3, &dofs2, |_| 0.0, |_| 0.0).is_err());
    assert!(assemble_mixed_poisson_rt0(&mesh2, &dofs2, |_| f64::NAN, |_| 0.0).is_err());
    assert!(assemble_mixed_poisson_rt0(&mesh2, &dofs2, |_| 0.0, |_| f64::INFINITY).is_err());

    let bad_len = vec![0.0; dofs2.total_dofs() - 1];
    assert!(rt0_errors(&mesh2, &dofs2, &bad_len, |_| 0.0, |_| [0.0, 0.0]).is_err());

    let mut nonfinite_sol = vec![0.0; dofs2.total_dofs()];
    nonfinite_sol[0] = f64::NAN;
    assert!(rt0_errors(&mesh2, &dofs2, &nonfinite_sol, |_| 0.0, |_| [0.0, 0.0]).is_err());
}
