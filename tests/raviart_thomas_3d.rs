//! Contract, de Rham exact-sequence, conservation, and convergence tests for
//! 3D `RT0`–`DG0` mixed Poisson / Darcy finite elements on `HexMesh`.
use dealii_rust::{
    base::Point3,
    direct_solver::lu_solve,
    grid::CellId,
    hex::{HexMesh, TrilinearHex, REFERENCE_CORNERS},
    high_order::gauss_legendre_1d,
    lac::CsrMatrix,
    nedelec_3d::Nedelec3dDofHandler,
    raviart_thomas_3d::{
        assemble_mixed_poisson_3d, cell_basis_values_and_divergences, mixed_poisson_3d_errors,
        Rt0HexDofHandler,
    },
};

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

fn solve_mixed_poisson_3d<F, G>(
    mesh: &HexMesh,
    source_fn: F,
    pressure_bc_fn: G,
) -> (Rt0HexDofHandler, Vec<f64>)
where
    F: Fn(Point3) -> f64,
    G: Fn(Point3) -> f64,
{
    let dofs = Rt0HexDofHandler::new(mesh).unwrap();
    let (a, rhs) = assemble_mixed_poisson_3d(mesh, &dofs, source_fn, pressure_bc_fn).unwrap();
    assert_matrix_symmetric(&a, 1e-13);
    let sol = lu_solve(&a, &rhs).unwrap();
    (dofs, sol)
}

fn cell_integral<F>(mesh: &HexMesh, cell_idx: usize, f: &F) -> (f64, f64)
where
    F: Fn(Point3) -> f64,
{
    let hex = mesh.hex(CellId(cell_idx)).unwrap();
    let q1d = gauss_legendre_1d(3).unwrap();
    let mut integral = 0.0;
    let mut volume = 0.0;
    for qz in &q1d {
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point3 {
                    x: qx.point,
                    y: qy.point,
                    z: qz.point,
                };
                let det = hex.determinant(ref_pt).unwrap();
                let phys_pt = hex.map(ref_pt).unwrap();
                let w = det * qx.weight * qy.weight * qz.weight;
                volume += w;
                integral += w * f(phys_pt);
            }
        }
    }
    (integral, volume)
}

#[test]
fn rt0_3d_discrete_curl_is_divergence_free() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let nd0_dofs = Nedelec3dDofHandler::new(&mesh).unwrap();
    let rt0_dofs = Rt0HexDofHandler::new(&mesh).unwrap();

    assert_eq!(rt0_dofs.velocity_dof_count(), 36);
    assert_eq!(rt0_dofs.pressure_dof_count(), 8);
    assert_eq!(rt0_dofs.total_dof_count(), 44);
    assert_eq!(rt0_dofs.boundary_velocity_dofs().len(), 24);
    assert!(rt0_dofs
        .boundary_velocity_dofs()
        .windows(2)
        .all(|w| w[0] < w[1]));

    // Non-trivial ND0 field interpolated from E(x,y,z) = (sin(pi y) cos(pi z), sin(pi z) cos(pi x), sin(pi x) cos(pi y)).
    let pi = std::f64::consts::PI;
    let field_e = |p: Point3| {
        [
            (pi * p.y).sin() * (pi * p.z).cos(),
            (pi * p.z).sin() * (pi * p.x).cos(),
            (pi * p.x).sin() * (pi * p.y).cos(),
        ]
    };

    let q1d = gauss_legendre_1d(3).unwrap();
    let vertices = mesh.vertices();
    let edge_values: Vec<f64> = nd0_dofs
        .edges()
        .iter()
        .map(|&[v0, v1]| {
            let p0 = vertices[v0];
            let p1 = vertices[v1];
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let dz = p1.z - p0.z;
            let mut circ = 0.0;
            for q in &q1d {
                let pt = Point3 {
                    x: p0.x + q.point * dx,
                    y: p0.y + q.point * dy,
                    z: p0.z + q.point * dz,
                };
                let e_val = field_e(pt);
                circ += q.weight * (e_val[0] * dx + e_val[1] * dy + e_val[2] * dz);
            }
            circ
        })
        .collect();

    let curl_fluxes = rt0_dofs
        .discrete_curl(&mesh, &nd0_dofs, &edge_values)
        .unwrap();
    assert_eq!(curl_fluxes.len(), rt0_dofs.velocity_dof_count());
    let norm_sq: f64 = curl_fluxes.iter().map(|v| v * v).sum();
    assert!(
        norm_sq > 1e-2,
        "expected non-trivial discrete curl field, got squared norm {}",
        norm_sq
    );

    for cell_idx in 0..mesh.cells().len() {
        let net_flux = rt0_dofs.cell_net_flux(cell_idx, &curl_fluxes).unwrap();
        assert!(
            net_flux.abs() < 1e-12,
            "discrete curl cell {} net flux should be zero, got {}",
            cell_idx,
            net_flux
        );

        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3 {
                        x: qx.point,
                        y: qy.point,
                        z: qz.point,
                    };
                    let div_val = rt0_dofs
                        .eval_divergence(&mesh, cell_idx, &curl_fluxes, ref_pt)
                        .unwrap();
                    assert!(
                        div_val.abs() < 1e-12,
                        "div(curl(E)) should vanish on cell {}, got {}",
                        cell_idx,
                        div_val
                    );

                    // Commuting de Rham identity: RT0(discrete_curl(E_h)) == curl(E_h).
                    let rt_val = rt0_dofs
                        .eval_velocity(&mesh, cell_idx, &curl_fluxes, ref_pt)
                        .unwrap();
                    let nd_curl = nd0_dofs
                        .eval_curl(&mesh, cell_idx, &edge_values, ref_pt)
                        .unwrap();
                    for d in 0..3 {
                        assert!(
                            (rt_val[d] - nd_curl[d]).abs() < 1e-12,
                            "de Rham commuting mismatch on cell {} comp {}: {} vs {}",
                            cell_idx,
                            d,
                            rt_val[d],
                            nd_curl[d]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn rt0_3d_reproduces_constant_flux_and_linear_pressure_exactly() {
    let mesh = HexMesh::unit_cube(2).unwrap();

    // Case 1: linear pressure p(x,y,z) = 2x - 3y + 4z + 1, constant velocity u = (-2, 3, -4), f = 0.
    let exact_p_lin = |p: Point3| 2.0 * p.x - 3.0 * p.y + 4.0 * p.z + 1.0;
    let exact_u_lin = |_p: Point3| [-2.0, 3.0, -4.0];
    let source_zero = |_p: Point3| 0.0;

    let (dofs_l, sol_l) = solve_mixed_poisson_3d(&mesh, source_zero, exact_p_lin);
    let (u_l2_lin, _p_l2_lin) =
        mixed_poisson_3d_errors(&mesh, &dofs_l, &sol_l, exact_u_lin, exact_p_lin).unwrap();
    assert!(
        u_l2_lin < 1e-11,
        "constant velocity L2 error too large: {}",
        u_l2_lin
    );

    // DG0 pressure reproduces the exact cell average of the linear pressure on every cell.
    for cell_idx in 0..mesh.cells().len() {
        let (p_int, vol) = cell_integral(&mesh, cell_idx, &exact_p_lin);
        let cell_avg_p = p_int / vol;
        let p_h = dofs_l.eval_pressure(cell_idx, &sol_l).unwrap();
        assert!(
            (p_h - cell_avg_p).abs() < 1e-11,
            "cell {} DG0 average pressure mismatch: {} vs {}",
            cell_idx,
            p_h,
            cell_avg_p
        );
        let net_flux = dofs_l.cell_net_flux(cell_idx, &sol_l).unwrap();
        assert!(
            net_flux.abs() < 1e-11,
            "cell {} mass balance error for zero source: {}",
            cell_idx,
            net_flux
        );
    }

    // Case 2: constant pressure p(x,y,z) = 3.5, zero velocity u = (0, 0, 0), f = 0 -> both L2 errors < 1e-11.
    let exact_p_const = |_p: Point3| 3.5;
    let exact_u_zero = |_p: Point3| [0.0, 0.0, 0.0];
    let (dofs_c, sol_c) = solve_mixed_poisson_3d(&mesh, source_zero, exact_p_const);
    let (u_l2_c, p_l2_c) =
        mixed_poisson_3d_errors(&mesh, &dofs_c, &sol_c, exact_u_zero, exact_p_const).unwrap();
    assert!(
        u_l2_c < 1e-11,
        "zero velocity L2 error too large: {}",
        u_l2_c
    );
    assert!(
        p_l2_c < 1e-11,
        "constant pressure L2 error too large: {}",
        p_l2_c
    );
}

#[test]
fn rt0_3d_converges_and_conserves_mass_cellwise() {
    let pi = std::f64::consts::PI;
    let exact_p = |p: Point3| (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin();
    let exact_u = |p: Point3| {
        [
            -pi * (pi * p.x).cos() * (pi * p.y).sin() * (pi * p.z).sin(),
            -pi * (pi * p.x).sin() * (pi * p.y).cos() * (pi * p.z).sin(),
            -pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).cos(),
        ]
    };
    let source_fn =
        |p: Point3| 3.0 * pi * pi * (pi * p.x).sin() * (pi * p.y).sin() * (pi * p.z).sin();

    let mut u_errors = Vec::new();
    let mut p_errors = Vec::new();

    for &n in &[2usize, 4usize] {
        let mesh = HexMesh::unit_cube(n).unwrap();
        let (dofs, sol) = solve_mixed_poisson_3d(&mesh, source_fn, exact_p);
        let (u_l2, p_l2) = mixed_poisson_3d_errors(&mesh, &dofs, &sol, exact_u, exact_p).unwrap();
        u_errors.push(u_l2);
        p_errors.push(p_l2);

        for cell_idx in 0..mesh.cells().len() {
            let u_dofs = dofs.cell_velocity_dofs(cell_idx).unwrap();
            let signs = dofs.cell_velocity_signs(cell_idx).unwrap();
            let flux_sum: f64 = (0..6).map(|lf| signs[lf] * sol[u_dofs[lf]]).sum();
            let (rhs_int, _) = cell_integral(&mesh, cell_idx, &source_fn);
            let balance_err = (flux_sum - rhs_int).abs();
            assert!(
                balance_err < 1e-11,
                "n={} cell {} mass conservation error: {}",
                n,
                cell_idx,
                balance_err
            );
        }
    }

    let u_ratio = u_errors[0] / u_errors[1];
    let p_ratio = p_errors[0] / p_errors[1];
    assert!(
        u_ratio > 1.7,
        "expected ~2x O(h) drop in u_L2 from n=2 to n=4, got ratio {} ({} -> {})",
        u_ratio,
        u_errors[0],
        u_errors[1]
    );
    assert!(
        p_ratio > 1.7,
        "expected ~2x O(h) drop in p_L2 from n=2 to n=4, got ratio {} ({} -> {})",
        p_ratio,
        p_errors[0],
        p_errors[1]
    );
}

#[test]
fn rt0_3d_rejects_invalid_inputs() {
    let mesh2 = HexMesh::unit_cube(2).unwrap();
    let mesh3 = HexMesh::unit_cube(3).unwrap();
    let dofs2 = Rt0HexDofHandler::new(&mesh2).unwrap();
    let nd0_2 = Nedelec3dDofHandler::new(&mesh2).unwrap();
    let nd0_3 = Nedelec3dDofHandler::new(&mesh3).unwrap();

    let n_cells2 = mesh2.cells().len();
    assert!(dofs2.cell_velocity_dofs(n_cells2).is_err());
    assert!(dofs2.cell_velocity_signs(n_cells2).is_err());
    assert!(dofs2.cell_pressure_dof(n_cells2).is_err());

    assert!(assemble_mixed_poisson_3d(&mesh3, &dofs2, |_| 0.0, |_| 0.0).is_err());
    assert!(assemble_mixed_poisson_3d(&mesh2, &dofs2, |_| f64::NAN, |_| 0.0).is_err());
    assert!(assemble_mixed_poisson_3d(&mesh2, &dofs2, |_| 0.0, |_| f64::INFINITY).is_err());

    let bad_short = vec![0.0; dofs2.total_dof_count() - 1];
    let bad_long = vec![0.0; dofs2.total_dof_count() + 1];
    assert!(mixed_poisson_3d_errors(&mesh2, &dofs2, &bad_short, |_| [0.0; 3], |_| 0.0).is_err());
    assert!(mixed_poisson_3d_errors(&mesh2, &dofs2, &bad_long, |_| [0.0; 3], |_| 0.0).is_err());
    assert!(mixed_poisson_3d_errors(
        &mesh3,
        &dofs2,
        &vec![0.0; dofs2.total_dof_count()],
        |_| [0.0; 3],
        |_| 0.0
    )
    .is_err());

    let mut nonfinite_sol = vec![0.0; dofs2.total_dof_count()];
    nonfinite_sol[0] = f64::NAN;
    assert!(
        mixed_poisson_3d_errors(&mesh2, &dofs2, &nonfinite_sol, |_| [0.0; 3], |_| 0.0).is_err()
    );
    assert!(mixed_poisson_3d_errors(
        &mesh2,
        &dofs2,
        &vec![0.0; dofs2.total_dof_count()],
        |_| [f64::NAN, 0.0, 0.0],
        |_| 0.0
    )
    .is_err());
    assert!(mixed_poisson_3d_errors(
        &mesh2,
        &dofs2,
        &vec![0.0; dofs2.total_dof_count()],
        |_| [0.0; 3],
        |_| f64::NEG_INFINITY
    )
    .is_err());

    let center = Point3 {
        x: 0.5,
        y: 0.5,
        z: 0.5,
    };
    assert!(dofs2.eval_velocity(&mesh2, 0, &bad_short, center).is_err());
    assert!(dofs2.eval_divergence(&mesh2, 0, &bad_long, center).is_err());
    assert!(dofs2.cell_net_flux(0, &bad_short).is_err());
    assert!(dofs2.eval_pressure(0, &bad_short).is_err());
    assert!(dofs2
        .eval_pressure(0, &vec![0.0; dofs2.velocity_dof_count()])
        .is_err());

    assert!(dofs2
        .discrete_curl(&mesh3, &nd0_2, &vec![0.0; nd0_2.dof_count()])
        .is_err());
    assert!(dofs2
        .discrete_curl(&mesh2, &nd0_3, &vec![0.0; nd0_3.dof_count()])
        .is_err());
    assert!(dofs2
        .discrete_curl(&mesh2, &nd0_2, &vec![0.0; nd0_2.dof_count() - 1])
        .is_err());
    let mut nonfinite_edges = vec![0.0; nd0_2.dof_count()];
    nonfinite_edges[0] = f64::NAN;
    assert!(dofs2
        .discrete_curl(&mesh2, &nd0_2, &nonfinite_edges)
        .is_err());

    let hex = TrilinearHex::new(REFERENCE_CORNERS).unwrap();
    let mut bad_signs = [1.0; 6];
    bad_signs[0] = 0.0;
    assert!(cell_basis_values_and_divergences(&hex, bad_signs, center).is_err());
    assert!(cell_basis_values_and_divergences(
        &hex,
        [1.0; 6],
        Point3 {
            x: f64::NAN,
            y: 0.5,
            z: 0.5,
        }
    )
    .is_err());
}
