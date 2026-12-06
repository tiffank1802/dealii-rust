//! Contract and convergence tests for `stokes_3d`: 3D Taylor-Hood
//! (`Q2`-`Q1`) Stokes assembly, Dirichlet/pin enforcement, block-triangular
//! Schur-complement preconditioned GMRES, and error evaluation on `HexMesh`.
use dealii_rust::{
    base::Point3,
    block_lac::BlockCsrMatrix,
    hex::HexMesh,
    lac::{CooBuilder, CsrMatrix},
    stokes_3d::{
        apply_stokes_dirichlet_3d, assemble_pressure_mass_3d, assemble_stokes_3d,
        solve_stokes_3d_schur, stokes_3d_errors, Stokes3dDofHandler, Stokes3dSchurPreconditioner,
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

fn solve_stokes_3d_case<F, U, P>(
    mesh: &HexMesh,
    viscosity: f64,
    body_force: F,
    exact_u: U,
    exact_p: P,
    tol: f64,
    max_iters: usize,
) -> (Stokes3dDofHandler, Vec<f64>, usize, f64)
where
    F: Fn(Point3) -> [f64; 3],
    U: Fn(Point3) -> [f64; 3],
    P: Fn(Point3) -> f64,
{
    let dofs = Stokes3dDofHandler::new(mesh).unwrap();
    let (a, rhs) = assemble_stokes_3d(mesh, &dofs, viscosity, body_force).unwrap();
    if a.rows() <= 500 {
        assert_matrix_symmetric(&a, 1e-12);
    }

    let pin_val = exact_p(dofs.pressure_dofs().dof_points()[0]);
    let (a_bc, rhs_bc) = apply_stokes_dirichlet_3d(&a, &rhs, &dofs, exact_u, pin_val).unwrap();
    if a_bc.rows() <= 500 {
        assert_matrix_symmetric(&a_bc, 1e-12);
    }

    let m_p = assemble_pressure_mass_3d(mesh, &dofs).unwrap();
    let (sol, iters, res) =
        solve_stokes_3d_schur(&a_bc, &rhs_bc, &dofs, viscosity, &m_p, tol, max_iters).unwrap();
    (dofs, sol, iters, res)
}

#[test]
fn stokes_3d_reproduces_quadratic_velocity_and_linear_pressure_exactly() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let viscosity = 1.4;

    // Divergence-free quadratic velocity u = (y^2 + z^2, z^2 + x^2, x^2 + y^2),
    // linear pressure p = x + y - 2z, constant body force f = (-4*nu + 1, -4*nu + 1, -4*nu - 2).
    let exact_u = |p: Point3| -> [f64; 3] {
        [
            p.y * p.y + p.z * p.z,
            p.z * p.z + p.x * p.x,
            p.x * p.x + p.y * p.y,
        ]
    };
    let exact_grad_u = |p: Point3| -> [[f64; 3]; 3] {
        [
            [0.0, 2.0 * p.y, 2.0 * p.z],
            [2.0 * p.x, 0.0, 2.0 * p.z],
            [2.0 * p.x, 2.0 * p.y, 0.0],
        ]
    };
    let exact_p = |p: Point3| -> f64 { p.x + p.y - 2.0 * p.z };
    let body_force = |_: Point3| -> [f64; 3] {
        [
            -4.0 * viscosity + 1.0,
            -4.0 * viscosity + 1.0,
            -4.0 * viscosity - 2.0,
        ]
    };

    let (dofs, sol, iters, res) =
        solve_stokes_3d_case(&mesh, viscosity, body_force, exact_u, exact_p, 1e-12, 200);

    // Verify DoF handler counts and offsets on 2x2x2 unit cube (5^3 Q2 scalar, 3^3 Q1).
    assert_eq!(dofs.velocity_dof_count(), 375);
    assert_eq!(dofs.pressure_dof_count(), 27);
    assert_eq!(dofs.total_dof_count(), 402);
    assert_eq!(dofs.velocity_scalar_dofs().dof_count(), 125);
    assert_eq!(dofs.pressure_dofs().dof_count(), 27);
    assert_eq!(dofs.velocity_boundary_dofs().len(), 98 * 3);
    assert!(dofs
        .velocity_boundary_dofs()
        .windows(2)
        .all(|w| w[0] < w[1]));

    let cell_u = dofs.cell_velocity_dofs(0).unwrap();
    let cell_p = dofs.cell_pressure_dofs(0).unwrap();
    assert_eq!(cell_u.len(), 81);
    assert_eq!(cell_p.len(), 8);
    assert!(cell_u.iter().all(|&d| d < dofs.velocity_dof_count()));
    assert!(cell_p
        .iter()
        .all(|&d| d >= dofs.velocity_dof_count() && d < dofs.total_dof_count()));

    assert!(
        res < 1e-10,
        "Schur GMRES residual too large: {} (iters={})",
        res,
        iters
    );

    let (vel_l2, vel_h1, pres_l2) =
        stokes_3d_errors(&mesh, &dofs, &sol, exact_u, exact_grad_u, exact_p).unwrap();
    assert!(
        vel_l2 < 1e-9,
        "Q2-Q1 must reproduce quadratic 3D velocity in L2: {}",
        vel_l2
    );
    assert!(
        vel_h1 < 1e-8,
        "Q2-Q1 must reproduce quadratic 3D velocity gradient in H1: {}",
        vel_h1
    );
    assert!(
        pres_l2 < 1e-8,
        "Q2-Q1 must reproduce linear 3D pressure in L2: {}",
        pres_l2
    );
}

#[test]
fn stokes_3d_converges_on_smooth_divergence_free_field() {
    let viscosity = 1.0;
    let pi = std::f64::consts::PI;

    let exact_u = |p: Point3| -> [f64; 3] {
        [
            (pi * p.y).sin() * (pi * p.z).sin(),
            (pi * p.z).sin() * (pi * p.x).sin(),
            (pi * p.x).sin() * (pi * p.y).sin(),
        ]
    };
    let exact_grad_u = |p: Point3| -> [[f64; 3]; 3] {
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        let sz = (pi * p.z).sin();
        let cz = (pi * p.z).cos();
        [
            [0.0, pi * cy * sz, pi * sy * cz],
            [pi * sz * cx, 0.0, pi * cz * sx],
            [pi * cx * sy, pi * sx * cy, 0.0],
        ]
    };
    let exact_p = |p: Point3| -> f64 { (pi * p.x).cos() * (pi * p.y).cos() * (pi * p.z).cos() };
    let body_force = |p: Point3| -> [f64; 3] {
        let pi2 = pi * pi;
        let sx = (pi * p.x).sin();
        let cx = (pi * p.x).cos();
        let sy = (pi * p.y).sin();
        let cy = (pi * p.y).cos();
        let sz = (pi * p.z).sin();
        let cz = (pi * p.z).cos();
        [
            2.0 * viscosity * pi2 * sy * sz - pi * sx * cy * cz,
            2.0 * viscosity * pi2 * sz * sx - pi * cx * sy * cz,
            2.0 * viscosity * pi2 * sx * sy - pi * cx * cy * sz,
        ]
    };

    let solve_errors = |n: usize| -> (f64, f64, f64, usize) {
        let mesh = HexMesh::unit_cube(n).unwrap();
        let (dofs, sol, iters, res) =
            solve_stokes_3d_case(&mesh, viscosity, body_force, exact_u, exact_p, 1e-11, 200);
        assert!(res < 1e-9, "n={}: residual={}", n, res);
        let (vel_l2, vel_h1, pres_l2) =
            stokes_3d_errors(&mesh, &dofs, &sol, exact_u, exact_grad_u, exact_p).unwrap();
        (vel_l2, vel_h1, pres_l2, iters)
    };

    // Note: unit_cube(1) with all-Dirichlet velocity BCs has only 3 free velocity DoFs
    // vs 7 free pressure DoFs (inf-sup rank-deficient), so convergence is evaluated on
    // inf-sup stable meshes n=2 vs n=4.
    let (u_l2_2, u_h1_2, p_l2_2, iters_2) = solve_errors(2);
    let (u_l2_4, u_h1_4, p_l2_4, iters_4) = solve_errors(4);

    assert!(
        iters_2 < 40 && iters_4 < 40,
        "expected mesh-independent Schur GMRES < 40 iterations, got n=2: {}, n=4: {}",
        iters_2,
        iters_4
    );

    let u_l2_ratio = u_l2_2 / u_l2_4;
    let u_h1_ratio = u_h1_2 / u_h1_4;
    let p_l2_ratio = p_l2_2 / p_l2_4;

    assert!(
        u_l2_ratio > 5.0,
        "velocity L2 ratio expected > 5.0 (Q2 O(h^3) ~ 8x), got {} ({} -> {})",
        u_l2_ratio,
        u_l2_2,
        u_l2_4
    );
    assert!(
        u_h1_ratio > 3.0,
        "velocity H1 ratio expected > 3.0 (Q2 O(h^2) ~ 4x), got {} ({} -> {})",
        u_h1_ratio,
        u_h1_2,
        u_h1_4
    );
    assert!(
        p_l2_ratio > 3.0,
        "pressure L2 ratio expected > 3.0 (Q1 O(h^2) ~ 4x), got {} ({} -> {})",
        p_l2_ratio,
        p_l2_2,
        p_l2_4
    );
}

#[test]
fn stokes_3d_rejects_invalid_inputs() {
    let mesh = HexMesh::unit_cube(2).unwrap();
    let dofs = Stokes3dDofHandler::new(&mesh).unwrap();
    let other_mesh = HexMesh::unit_cube(1).unwrap();

    assert!(dofs.cell_velocity_dofs(mesh.cells().len()).is_err());
    assert!(dofs.cell_pressure_dofs(mesh.cells().len()).is_err());

    // Invalid viscosities.
    for bad_nu in [
        0.0,
        -1.0,
        -1e-12,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ]
    .iter()
    .copied()
    {
        assert!(assemble_stokes_3d(&mesh, &dofs, bad_nu, |_| [0.0; 3]).is_err());
    }

    // Mesh mismatch and nonfinite body force.
    assert!(assemble_stokes_3d(&other_mesh, &dofs, 1.0, |_| [0.0; 3]).is_err());
    assert!(assemble_stokes_3d(&mesh, &dofs, 1.0, |_| [0.0, f64::NAN, 0.0]).is_err());
    assert!(assemble_pressure_mass_3d(&other_mesh, &dofs).is_err());

    let (a, rhs) = assemble_stokes_3d(&mesh, &dofs, 1.0, |_| [0.0; 3]).unwrap();
    let (a_bc, rhs_bc) = apply_stokes_dirichlet_3d(&a, &rhs, &dofs, |_| [0.0; 3], 0.0).unwrap();
    let m_p = assemble_pressure_mass_3d(&mesh, &dofs).unwrap();

    // Dirichlet rejections.
    assert!(apply_stokes_dirichlet_3d(&a, &rhs, &dofs, |_| [0.0; 3], f64::NAN).is_err());
    assert!(
        apply_stokes_dirichlet_3d(&a, &rhs, &dofs, |_| [f64::INFINITY, 0.0, 0.0], 0.0).is_err()
    );
    assert!(apply_stokes_dirichlet_3d(&a, &[0.0; 4], &dofs, |_| [0.0; 3], 0.0).is_err());
    assert!(apply_stokes_dirichlet_3d(&m_p, &rhs, &dofs, |_| [0.0; 3], 0.0).is_err());

    // Solver rejections.
    assert!(solve_stokes_3d_schur(&a_bc, &rhs_bc, &dofs, 0.0, &m_p, 1e-10, 50).is_err());
    assert!(solve_stokes_3d_schur(&a_bc, &rhs_bc, &dofs, -1.0, &m_p, 1e-10, 50).is_err());
    assert!(solve_stokes_3d_schur(&a_bc, &rhs_bc, &dofs, 1.0, &m_p, -1e-6, 50).is_err());
    assert!(solve_stokes_3d_schur(&a_bc, &rhs_bc, &dofs, 1.0, &m_p, f64::NAN, 50).is_err());
    assert!(solve_stokes_3d_schur(&a_bc, &[0.0; 5], &dofs, 1.0, &m_p, 1e-10, 50).is_err());
    assert!(solve_stokes_3d_schur(&m_p, &rhs_bc, &dofs, 1.0, &m_p, 1e-10, 50).is_err());
    assert!(solve_stokes_3d_schur(&a_bc, &rhs_bc, &dofs, 1.0, &a_bc, 1e-10, 50).is_err());

    let mut bad_rhs = rhs_bc.clone();
    bad_rhs[0] = f64::NAN;
    assert!(solve_stokes_3d_schur(&a_bc, &bad_rhs, &dofs, 1.0, &m_p, 1e-10, 50).is_err());

    let mut nonzero_rhs = rhs_bc.clone();
    nonzero_rhs[0] = 1.0;
    assert!(solve_stokes_3d_schur(&a_bc, &nonzero_rhs, &dofs, 1.0, &m_p, 1e-10, 0).is_err());

    // Preconditioner rejections.
    let mut id2 = CooBuilder::new(2, 2);
    id2.add(0, 0, 1.0).unwrap();
    id2.add(1, 1, 1.0).unwrap();
    let id2 = id2.into_csr().unwrap();
    let b1x1 = BlockCsrMatrix::new(vec![2], vec![2], vec![vec![Some(id2.clone())]]).unwrap();
    assert!(Stokes3dSchurPreconditioner::new(b1x1, &id2, 1.0).is_err());

    let b2x2_rect = BlockCsrMatrix::new(
        vec![2, 1],
        vec![1, 2],
        vec![vec![None, None], vec![None, None]],
    )
    .unwrap();
    assert!(Stokes3dSchurPreconditioner::new(b2x2_rect, &id2, 1.0).is_err());

    let b2x2_valid = BlockCsrMatrix::new(
        vec![2, 2],
        vec![2, 2],
        vec![vec![Some(id2.clone()), None], vec![None, Some(id2.clone())]],
    )
    .unwrap();
    let pre = Stokes3dSchurPreconditioner::new(b2x2_valid, &id2, 1.0).unwrap();
    assert!(pre.apply(&[0.0; 3]).is_err());
    assert!(pre.apply(&[0.0, f64::NAN, 0.0, 0.0]).is_err());

    // Error evaluation rejections.
    let sol = vec![0.0; dofs.total_dof_count()];
    assert!(stokes_3d_errors(
        &other_mesh,
        &dofs,
        &sol,
        |_| [0.0; 3],
        |_| [[0.0; 3]; 3],
        |_| 0.0
    )
    .is_err());
    assert!(stokes_3d_errors(
        &mesh,
        &dofs,
        &[0.0],
        |_| [0.0; 3],
        |_| [[0.0; 3]; 3],
        |_| 0.0
    )
    .is_err());
    let mut bad_sol = sol.clone();
    bad_sol[0] = f64::INFINITY;
    assert!(stokes_3d_errors(
        &mesh,
        &dofs,
        &bad_sol,
        |_| [0.0; 3],
        |_| [[0.0; 3]; 3],
        |_| 0.0
    )
    .is_err());
    assert!(stokes_3d_errors(
        &mesh,
        &dofs,
        &sol,
        |_| [0.0, f64::NAN, 0.0],
        |_| [[0.0; 3]; 3],
        |_| 0.0
    )
    .is_err());
    assert!(stokes_3d_errors(
        &mesh,
        &dofs,
        &sol,
        |_| [0.0; 3],
        |_| [[0.0, 0.0, 0.0], [0.0, f64::NAN, 0.0], [0.0, 0.0, 0.0]],
        |_| 0.0
    )
    .is_err());
    assert!(stokes_3d_errors(
        &mesh,
        &dofs,
        &sol,
        |_| [0.0; 3],
        |_| [[0.0; 3]; 3],
        |_| f64::NAN
    )
    .is_err());
}
