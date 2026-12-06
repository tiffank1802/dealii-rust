//! Contract, exact-sequence, and convergence tests for 3D `ND0`
//! Nédélec `H(curl)` edge elements on `HexMesh`.
use dealii_rust::{
    base::Point3,
    hex::{HexMesh, TrilinearHex, HEX_EDGE_VERTICES, REFERENCE_CORNERS},
    high_order::gauss_legendre_1d,
    lac::{conjugate_gradient, CgOptions, CsrMatrix},
    nedelec_3d::{
        apply_tangential_dirichlet_3d, assemble_maxwell_3d, cell_basis_values_and_curls,
        maxwell_3d_errors, Nedelec3dDofHandler,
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

fn solve_maxwell_3d<F, G>(
    mesh: &HexMesh,
    alpha: f64,
    rhs_fn: F,
    exact_e: G,
) -> (Nedelec3dDofHandler, Vec<f64>)
where
    F: Fn(Point3) -> [f64; 3],
    G: Fn(Point3) -> [f64; 3],
{
    let dofs = Nedelec3dDofHandler::new(mesh).unwrap();
    let (a, rhs) = assemble_maxwell_3d(mesh, &dofs, alpha, rhs_fn).unwrap();
    assert_matrix_symmetric(&a, 1e-13);

    let (a_bc, rhs_bc) = apply_tangential_dirichlet_3d(mesh, &dofs, &a, &rhs, exact_e).unwrap();
    assert_matrix_symmetric(&a_bc, 1e-13);

    let (sol, report) = conjugate_gradient(
        &a_bc,
        &rhs_bc,
        CgOptions {
            max_iterations: (dofs.dof_count() * 10).max(2000),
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
fn nedelec_3d_line_integrals_and_boundary_dofs() {
    let ref_hex = TrilinearHex::new(REFERENCE_CORNERS).unwrap();
    let perturbed_corners = [
        Point3 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
        Point3 {
            x: 1.2,
            y: 0.1,
            z: 0.05,
        },
        Point3 {
            x: 1.1,
            y: 1.15,
            z: 0.1,
        },
        Point3 {
            x: -0.05,
            y: 0.95,
            z: 0.0,
        },
        Point3 {
            x: 0.05,
            y: 0.05,
            z: 1.1,
        },
        Point3 {
            x: 1.15,
            y: 0.0,
            z: 1.05,
        },
        Point3 {
            x: 1.05,
            y: 1.2,
            z: 1.25,
        },
        Point3 {
            x: 0.0,
            y: 1.0,
            z: 1.15,
        },
    ];
    let warped_hex = TrilinearHex::new(perturbed_corners).unwrap();
    let q1d = gauss_legendre_1d(3).unwrap();
    let unit_signs = [1.0; 12];

    for hex in &[ref_hex, warped_hex] {
        for (j, &[va, vb]) in HEX_EDGE_VERTICES.iter().enumerate() {
            let r0 = REFERENCE_CORNERS[va];
            let r1 = REFERENCE_CORNERS[vb];
            let p0 = hex.vertices()[va];
            let p1 = hex.vertices()[vb];
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let dz = p1.z - p0.z;
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            let t = [dx / len, dy / len, dz / len];

            let mut circ = [0.0; 12];
            for q in &q1d {
                let r = Point3 {
                    x: r0.x + q.point * (r1.x - r0.x),
                    y: r0.y + q.point * (r1.y - r0.y),
                    z: r0.z + q.point * (r1.z - r0.z),
                };
                let (vals, _, _) = cell_basis_values_and_curls(hex, unit_signs, r).unwrap();
                for i in 0..12 {
                    circ[i] += len
                        * q.weight
                        * (vals[i][0] * t[0] + vals[i][1] * t[1] + vals[i][2] * t[2]);
                }
            }

            for i in 0..12 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (circ[i] - expected).abs() < 1e-13,
                    "edge integral mismatch for basis {} on edge {}: got {}, expected {}",
                    i,
                    j,
                    circ[i],
                    expected
                );
            }
        }
    }

    // Verify all boundary edges (including interior face edges) are captured on unit_cube(2).
    // Total edges = 3 * 2 * 3^2 = 54; only the 6 edges meeting the center vertex are interior -> 48 boundary edges.
    let mesh = HexMesh::unit_cube(2).unwrap();
    let dofs = Nedelec3dDofHandler::new(&mesh).unwrap();
    assert_eq!(dofs.dof_count(), 54);
    assert_eq!(dofs.boundary_dofs().len(), 48);
    assert!(dofs.boundary_dofs().windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn nedelec_3d_discrete_gradient_is_in_curl_kernel() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let dofs = Nedelec3dDofHandler::new(&mesh).unwrap();

    let phi: Vec<f64> = mesh
        .vertices()
        .iter()
        .map(|p| {
            p.x * p.x + 2.0 * p.y * p.z - (p.x + 2.0 * p.y + 3.0 * p.z).sin() + 0.3 * p.z * p.z
        })
        .collect();
    let e_grad = dofs.discrete_gradient(&mesh, &phi).unwrap();

    let (k, _) = assemble_maxwell_3d(&mesh, &dofs, 0.0, |_| [0.0; 3]).unwrap();
    let ke = k.mul(&e_grad).unwrap();
    let energy: f64 = e_grad.iter().zip(&ke).map(|(a, b)| a * b).sum();
    assert!(
        energy.abs() < 1e-12,
        "discrete gradient curl-curl energy should be zero, got {}",
        energy
    );

    let (_, curl_err) =
        maxwell_3d_errors(&mesh, &dofs, &e_grad, |_| [0.0; 3], |_| [0.0; 3]).unwrap();
    assert!(
        curl_err < 1e-12,
        "discrete gradient curl L2 norm should be zero, got {}",
        curl_err
    );

    // An affine potential phi(x,y,z) = 3x - 5y + 7z + 2 produces E_h = (3, -5, 7) identically.
    let affine_phi: Vec<f64> = mesh
        .vertices()
        .iter()
        .map(|p| 3.0 * p.x - 5.0 * p.y + 7.0 * p.z + 2.0)
        .collect();
    let affine_grad = dofs.discrete_gradient(&mesh, &affine_phi).unwrap();
    let (affine_l2, affine_curl) = maxwell_3d_errors(
        &mesh,
        &dofs,
        &affine_grad,
        |_| [3.0, -5.0, 7.0],
        |_| [0.0, 0.0, 0.0],
    )
    .unwrap();
    assert!(affine_l2 < 1e-12, "affine grad L2 error: {}", affine_l2);
    assert!(
        affine_curl < 1e-12,
        "affine grad curl error: {}",
        affine_curl
    );
}

#[test]
fn nedelec_3d_reproduces_constant_and_linear_curl_fields_exactly() {
    let mesh = HexMesh::unit_cube(2).unwrap();

    // Case 1: constant field E = (2, -3, 1.5), curl E = (0, 0, 0)
    let alpha_const = 1.5;
    let exact_const = |_p: Point3| [2.0, -3.0, 1.5];
    let curl_const = |_p: Point3| [0.0, 0.0, 0.0];
    let rhs_const = |_p: Point3| [alpha_const * 2.0, alpha_const * (-3.0), alpha_const * 1.5];

    let (dofs_c, sol_c) = solve_maxwell_3d(&mesh, alpha_const, rhs_const, exact_const);
    let (l2_c, curl_err_c) =
        maxwell_3d_errors(&mesh, &dofs_c, &sol_c, exact_const, curl_const).unwrap();
    assert!(l2_c < 1e-11, "constant field L2 error too large: {}", l2_c);
    assert!(
        curl_err_c < 1e-11,
        "constant field curl error too large: {}",
        curl_err_c
    );

    // Case 2: linear curl field E(x,y,z) = (y - z, z - x, x - y), curl E = (-2, -2, -2)
    let alpha_lin = 1.0;
    let exact_lin = |p: Point3| [p.y - p.z, p.z - p.x, p.x - p.y];
    let curl_lin = |_p: Point3| [-2.0, -2.0, -2.0];
    let rhs_lin = |p: Point3| {
        [
            alpha_lin * (p.y - p.z),
            alpha_lin * (p.z - p.x),
            alpha_lin * (p.x - p.y),
        ]
    };

    let (dofs_l, sol_l) = solve_maxwell_3d(&mesh, alpha_lin, rhs_lin, exact_lin);
    let (l2_l, curl_err_l) =
        maxwell_3d_errors(&mesh, &dofs_l, &sol_l, exact_lin, curl_lin).unwrap();
    assert!(
        l2_l < 1e-11,
        "linear curl field L2 error too large: {}",
        l2_l
    );
    assert!(
        curl_err_l < 1e-11,
        "linear curl field curl error too large: {}",
        curl_err_l
    );
}

#[test]
fn nedelec_3d_converges_optimally_under_refinement() {
    let pi = std::f64::consts::PI;
    let alpha = 1.0;

    let exact_e = |p: Point3| {
        [
            (pi * p.y).sin() * (pi * p.z).sin(),
            (pi * p.z).sin() * (pi * p.x).sin(),
            (pi * p.x).sin() * (pi * p.y).sin(),
        ]
    };
    let exact_curl = |p: Point3| {
        [
            pi * (pi * p.x).sin() * ((pi * p.y).cos() - (pi * p.z).cos()),
            pi * (pi * p.y).sin() * ((pi * p.z).cos() - (pi * p.x).cos()),
            pi * (pi * p.z).sin() * ((pi * p.x).cos() - (pi * p.y).cos()),
        ]
    };
    let rhs_fn = |p: Point3| {
        let scale = 2.0 * pi * pi + alpha;
        let e = exact_e(p);
        [scale * e[0], scale * e[1], scale * e[2]]
    };

    let mut l2_errors = Vec::new();
    let mut curl_errors = Vec::new();

    for &n in &[2usize, 4usize] {
        let mesh = HexMesh::unit_cube(n).unwrap();
        let (dofs, sol) = solve_maxwell_3d(&mesh, alpha, rhs_fn, exact_e);
        let (l2_err, curl_err) =
            maxwell_3d_errors(&mesh, &dofs, &sol, exact_e, exact_curl).unwrap();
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
fn nedelec_3d_rejects_invalid_inputs() {
    let mesh2 = HexMesh::unit_cube(2).unwrap();
    let mesh3 = HexMesh::unit_cube(3).unwrap();
    let dofs2 = Nedelec3dDofHandler::new(&mesh2).unwrap();

    assert!(dofs2.cell_dofs(mesh2.cells().len()).is_err());
    assert!(dofs2.cell_signs(mesh2.cells().len()).is_err());

    assert!(assemble_maxwell_3d(&mesh2, &dofs2, -1.0, |_| [0.0; 3]).is_err());
    assert!(assemble_maxwell_3d(&mesh2, &dofs2, f64::NAN, |_| [0.0; 3]).is_err());
    assert!(assemble_maxwell_3d(&mesh2, &dofs2, f64::INFINITY, |_| [0.0; 3]).is_err());
    assert!(assemble_maxwell_3d(&mesh2, &dofs2, f64::NEG_INFINITY, |_| [0.0; 3]).is_err());
    assert!(assemble_maxwell_3d(&mesh3, &dofs2, 1.0, |_| [0.0; 3]).is_err());
    assert!(assemble_maxwell_3d(&mesh2, &dofs2, 1.0, |_| [f64::NAN, 0.0, 0.0]).is_err());

    let (a, rhs) = assemble_maxwell_3d(&mesh2, &dofs2, 1.0, |_| [0.0; 3]).unwrap();
    assert!(apply_tangential_dirichlet_3d(&mesh3, &dofs2, &a, &rhs, |_| [0.0; 3]).is_err());
    assert!(
        apply_tangential_dirichlet_3d(&mesh2, &dofs2, &a, &rhs, |_| [0.0, f64::INFINITY, 0.0])
            .is_err()
    );
    let bad_rhs = vec![0.0; dofs2.dof_count() - 1];
    assert!(apply_tangential_dirichlet_3d(&mesh2, &dofs2, &a, &bad_rhs, |_| [0.0; 3]).is_err());

    let bad_phi = vec![0.0; mesh2.vertices().len() - 1];
    assert!(dofs2.discrete_gradient(&mesh2, &bad_phi).is_err());
    assert!(dofs2
        .discrete_gradient(&mesh3, &vec![0.0; mesh3.vertices().len()])
        .is_err());
    let mut nonfinite_phi = vec![0.0; mesh2.vertices().len()];
    nonfinite_phi[0] = f64::NAN;
    assert!(dofs2.discrete_gradient(&mesh2, &nonfinite_phi).is_err());

    let bad_short = vec![0.0; dofs2.dof_count() - 1];
    let bad_long = vec![0.0; dofs2.dof_count() + 1];
    assert!(maxwell_3d_errors(&mesh2, &dofs2, &bad_short, |_| [0.0; 3], |_| [0.0; 3]).is_err());
    assert!(maxwell_3d_errors(&mesh2, &dofs2, &bad_long, |_| [0.0; 3], |_| [0.0; 3]).is_err());
    assert!(maxwell_3d_errors(
        &mesh3,
        &dofs2,
        &vec![0.0; dofs2.dof_count()],
        |_| [0.0; 3],
        |_| [0.0; 3]
    )
    .is_err());

    let mut nonfinite_sol = vec![0.0; dofs2.dof_count()];
    nonfinite_sol[0] = f64::NAN;
    assert!(maxwell_3d_errors(&mesh2, &dofs2, &nonfinite_sol, |_| [0.0; 3], |_| [0.0; 3]).is_err());
    assert!(maxwell_3d_errors(
        &mesh2,
        &dofs2,
        &vec![0.0; dofs2.dof_count()],
        |_| [f64::NAN, 0.0, 0.0],
        |_| [0.0; 3]
    )
    .is_err());
    assert!(maxwell_3d_errors(
        &mesh2,
        &dofs2,
        &vec![0.0; dofs2.dof_count()],
        |_| [0.0; 3],
        |_| [0.0, 0.0, f64::INFINITY]
    )
    .is_err());

    let center = Point3 {
        x: 0.5,
        y: 0.5,
        z: 0.5,
    };
    assert!(dofs2.eval_field(&mesh2, 0, &bad_short, center).is_err());
    assert!(dofs2.eval_curl(&mesh2, 0, &bad_long, center).is_err());

    let hex = TrilinearHex::new(REFERENCE_CORNERS).unwrap();
    let mut bad_signs = [1.0; 12];
    bad_signs[0] = 0.0;
    assert!(cell_basis_values_and_curls(&hex, bad_signs, center).is_err());
}
