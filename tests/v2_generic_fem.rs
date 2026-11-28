use dealii_rust::{
    Result,
    base::{Point2, Point3},
    direct_solver::lu_solve,
    fe_system::{
        LameParameters, VectorQuadDofHandler, assemble_elasticity_2d, elasticity_2d_errors,
    },
    fe_system_3d::{VectorHexDofHandler, assemble_elasticity_3d, elasticity_3d_errors},
    hex::HexMesh,
    high_order::{
        HexDofHandler, QuadDofHandler, assemble_poisson_hex_q, assemble_poisson_quad_q,
        hex_q_errors, quad_q_errors,
    },
    lac::{CgOptions, CooBuilder, CsrMatrix, JacobiPreconditioner, conjugate_gradient_jacobi},
    quad::QuadMesh,
    v2::{
        base::{Point, Quadrature, Tensor1, Tensor2},
        dofs::DoFHandler,
        fe::{FESystem, FeQ},
        fe_values::{FEValues, UpdateFlags},
        grid::{LineMesh, Triangulation},
        lac::{SolverControl, VectorSpace, solve_cg},
        mapping::MappingQ1,
    },
};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
struct FieldErrors {
    l2: f64,
    h1: f64,
}

#[derive(Debug, Clone, Copy)]
struct StokesErrors {
    vel_l2: f64,
    vel_h1: f64,
    pres_l2: f64,
}

fn scatter_symmetric_cell_system(
    local_dofs: &[usize],
    ke: &mut [f64],
    fe_local: &[f64],
    coo: &mut CooBuilder,
    rhs: &mut [f64],
) -> Result<()> {
    let n_local = local_dofs.len();
    for i in 0..n_local {
        for j in (i + 1)..n_local {
            ke[j * n_local + i] = ke[i * n_local + j];
        }
    }
    for i in 0..n_local {
        let gi = local_dofs[i];
        rhs[gi] += fe_local[i];
        for j in 0..n_local {
            let val = ke[i * n_local + j];
            if val != 0.0 {
                coo.add(gi, local_dofs[j], val)?;
            }
        }
    }
    Ok(())
}

fn solve_dirichlet_spd_v2(
    a: &CsrMatrix,
    rhs: &[f64],
    constraints: &[(usize, f64)],
) -> Result<Vec<f64>> {
    let (a_bc, b_bc) = a.with_dirichlet(rhs, constraints)?;
    let jacobi = JacobiPreconditioner::new(&a_bc)?;
    let mut sol = vec![0.0; rhs.len()];
    let control = SolverControl {
        max_iters: (rhs.len() * 25).max(2500),
        tol: (1e-13 * b_bc.norm2()).max(1e-14),
    };
    let report = solve_cg(&a_bc, &b_bc, &mut sol, &jacobi, control)?;
    assert!(report.residual_norm <= control.tol);
    Ok(sol)
}

fn solve_dirichlet_spd_v1(
    a: &CsrMatrix,
    rhs: &[f64],
    constraints: &[(usize, f64)],
) -> Result<Vec<f64>> {
    let (a_bc, b_bc) = a.with_dirichlet(rhs, constraints)?;
    let jacobi = JacobiPreconditioner::new(&a_bc)?;
    let (sol, _) = conjugate_gradient_jacobi(
        &a_bc,
        &b_bc,
        &jacobi,
        CgOptions {
            max_iterations: (rhs.len() * 25).max(2500),
            relative_tolerance: 1e-14,
            absolute_tolerance: 1e-15,
        },
    )?;
    Ok(sol)
}

fn tensor2_diff_sq<const DIM: usize>(a: &Tensor2<DIM>, b: &Tensor2<DIM>) -> f64 {
    let mut sum = 0.0;
    for r in 0..DIM {
        for c in 0..DIM {
            let d = a.0[r][c] - b.0[r][c];
            sum += d * d;
        }
    }
    sum
}

fn solve_poisson<const DIM: usize, T: Triangulation<DIM>, F, G, E, EG>(
    mesh: &T,
    degree: usize,
    rhs_fn: F,
    dirichlet_fn: G,
    exact_u: E,
    exact_grad: EG,
) -> Result<FieldErrors>
where
    F: Fn(Point<DIM>) -> f64,
    G: Fn(Point<DIM>) -> f64,
    E: Fn(Point<DIM>) -> f64,
    EG: Fn(Point<DIM>) -> Tensor1<DIM>,
{
    let fe = FeQ::<DIM>::new(degree)?;
    let mapping = MappingQ1::<DIM>::new();
    let dh = DoFHandler::distribute_dofs(mesh, &fe, &mapping)?;
    let quad = Quadrature::<DIM>::gauss_legendre(degree + 1)?;
    let mut fe_values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL)?;

    let n_local = dh.dofs_per_cell();
    let mut coo = dh.new_coo_builder();
    let mut rhs = vec![0.0; dh.n_dofs()];
    let mut ke = vec![0.0; n_local * n_local];
    let mut fe_local = vec![0.0; n_local];

    for cell_idx in 0..mesh.n_active_cells() {
        let cell = mesh.cell_geometry(cell_idx)?;
        fe_values.reinit(&cell)?;
        let local_dofs = dh.cell_dofs(cell_idx)?;
        ke.fill(0.0);
        fe_local.fill(0.0);

        for q in 0..fe_values.n_quadrature_points() {
            let jxw = fe_values.jxw(q);
            let xq = fe_values.quadrature_point(q);
            let f_val = rhs_fn(xq);
            for i in 0..n_local {
                let phi_i = fe_values.shape_value(i, q);
                let grad_i = fe_values.shape_grad(i, q);
                fe_local[i] += f_val * phi_i * jxw;
                for j in i..n_local {
                    let grad_j = fe_values.shape_grad(j, q);
                    ke[i * n_local + j] += grad_i.dot(grad_j) * jxw;
                }
            }
        }

        scatter_symmetric_cell_system(local_dofs, &mut ke, &fe_local, &mut coo, &mut rhs)?;
    }

    let a = coo.into_csr()?;
    let constraints: Vec<(usize, f64)> = dh
        .boundary_dofs()
        .iter()
        .map(|&dof| (dof, dirichlet_fn(dh.dof_support_points()[dof])))
        .collect();
    let sol = solve_dirichlet_spd_v2(&a, &rhs, &constraints)?;

    let err_quad = Quadrature::<DIM>::gauss_legendre(degree + 2)?;
    let mut err_fv = FEValues::new(&mapping, &fe, &err_quad, UpdateFlags::ALL)?;
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for cell_idx in 0..mesh.n_active_cells() {
        let cell = mesh.cell_geometry(cell_idx)?;
        err_fv.reinit(&cell)?;
        let local_dofs = dh.cell_dofs(cell_idx)?;

        for q in 0..err_fv.n_quadrature_points() {
            let jxw = err_fv.jxw(q);
            let xq = err_fv.quadrature_point(q);
            let mut uh = 0.0;
            let mut grad_uh = Tensor1::<DIM>::zero();
            for (i, &gdof) in local_dofs.iter().enumerate() {
                let ui = sol[gdof];
                uh += ui * err_fv.shape_value(i, q);
                grad_uh = grad_uh + ui * err_fv.shape_grad(i, q);
            }
            let du = uh - exact_u(xq);
            let dgrad = grad_uh - exact_grad(xq);
            l2_sq += du * du * jxw;
            h1_sq += dgrad.norm_sq() * jxw;
        }
    }

    Ok(FieldErrors {
        l2: l2_sq.sqrt(),
        h1: h1_sq.sqrt(),
    })
}

fn solve_elasticity<const DIM: usize, T: Triangulation<DIM>, F, G, E, EG>(
    mesh: &T,
    degree: usize,
    lambda: f64,
    mu: f64,
    body_force: F,
    dirichlet_u: G,
    exact_u: E,
    exact_grad: EG,
) -> Result<FieldErrors>
where
    F: Fn(Point<DIM>) -> Tensor1<DIM>,
    G: Fn(Point<DIM>) -> Tensor1<DIM>,
    E: Fn(Point<DIM>) -> Tensor1<DIM>,
    EG: Fn(Point<DIM>) -> Tensor2<DIM>,
{
    let fe = FESystem::<DIM>::vector_q(degree)?;
    let mapping = MappingQ1::<DIM>::new();
    let dh = DoFHandler::distribute_dofs(mesh, &fe, &mapping)?;
    let quad = Quadrature::<DIM>::gauss_legendre(degree + 1)?;
    let mut fe_values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL)?;

    let n_local = dh.dofs_per_cell();
    let mut coo = dh.new_coo_builder();
    let mut rhs = vec![0.0; dh.n_dofs()];
    let mut ke = vec![0.0; n_local * n_local];
    let mut fe_local = vec![0.0; n_local];

    for cell_idx in 0..mesh.n_active_cells() {
        let cell = mesh.cell_geometry(cell_idx)?;
        fe_values.reinit(&cell)?;
        let u_ext = fe_values.vector(0);
        let local_dofs = dh.cell_dofs(cell_idx)?;
        ke.fill(0.0);
        fe_local.fill(0.0);

        for q in 0..fe_values.n_quadrature_points() {
            let jxw = fe_values.jxw(q);
            let xq = fe_values.quadrature_point(q);
            let f_val = body_force(xq);
            for i in 0..n_local {
                let val_i = u_ext.value(i, q);
                let eps_i = u_ext.symmetric_gradient(i, q);
                let div_i = u_ext.divergence(i, q);
                fe_local[i] += f_val.dot(val_i) * jxw;
                for j in i..n_local {
                    let eps_j = u_ext.symmetric_gradient(j, q);
                    let div_j = u_ext.divergence(j, q);
                    ke[i * n_local + j] +=
                        (2.0 * mu * eps_i.double_contract(&eps_j) + lambda * div_i * div_j) * jxw;
                }
            }
        }

        scatter_symmetric_cell_system(local_dofs, &mut ke, &fe_local, &mut coo, &mut rhs)?;
    }

    let a = coo.into_csr()?;
    let mut constraints = Vec::with_capacity(dh.boundary_dofs().len());
    for &dof in dh.boundary_dofs() {
        let comp = dh.dof_component(dof)?;
        let x = dh.dof_support_points()[dof];
        constraints.push((dof, dirichlet_u(x).0[comp]));
    }
    let sol = solve_dirichlet_spd_v2(&a, &rhs, &constraints)?;

    let err_quad = Quadrature::<DIM>::gauss_legendre(degree + 2)?;
    let mut err_fv = FEValues::new(&mapping, &fe, &err_quad, UpdateFlags::ALL)?;
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for cell_idx in 0..mesh.n_active_cells() {
        let cell = mesh.cell_geometry(cell_idx)?;
        err_fv.reinit(&cell)?;
        let u_ext = err_fv.vector(0);
        let local_dofs = dh.cell_dofs(cell_idx)?;

        for q in 0..err_fv.n_quadrature_points() {
            let jxw = err_fv.jxw(q);
            let xq = err_fv.quadrature_point(q);
            let mut uh = Tensor1::<DIM>::zero();
            let mut grad_uh = Tensor2::<DIM>::zero();
            for (i, &gdof) in local_dofs.iter().enumerate() {
                let ui = sol[gdof];
                uh = uh + ui * u_ext.value(i, q);
                grad_uh = grad_uh.add(&u_ext.gradient(i, q).scale(ui));
            }
            let du = uh - exact_u(xq);
            let eg = exact_grad(xq);
            l2_sq += du.norm_sq() * jxw;
            h1_sq += tensor2_diff_sq(&grad_uh, &eg) * jxw;
        }
    }

    Ok(FieldErrors {
        l2: l2_sq.sqrt(),
        h1: h1_sq.sqrt(),
    })
}

fn solve_stokes<const DIM: usize, T: Triangulation<DIM>, F, G, P, EG>(
    mesh: &T,
    viscosity: f64,
    body_force: F,
    dirichlet_u: G,
    exact_p: P,
    exact_grad_u: EG,
) -> Result<StokesErrors>
where
    F: Fn(Point<DIM>) -> Tensor1<DIM>,
    G: Fn(Point<DIM>) -> Tensor1<DIM>,
    P: Fn(Point<DIM>) -> f64,
    EG: Fn(Point<DIM>) -> Tensor2<DIM>,
{
    let fe = FESystem::<DIM>::taylor_hood(2)?;
    let mapping = MappingQ1::<DIM>::new();
    let dh = DoFHandler::distribute_dofs(mesh, &fe, &mapping)?;
    let quad = Quadrature::<DIM>::gauss_legendre(3)?;
    let mut fe_values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL)?;

    let n_local = dh.dofs_per_cell();
    let mut coo = dh.new_coo_builder();
    let mut rhs = vec![0.0; dh.n_dofs()];
    let mut ke = vec![0.0; n_local * n_local];
    let mut fe_local = vec![0.0; n_local];

    for cell_idx in 0..mesh.n_active_cells() {
        let cell = mesh.cell_geometry(cell_idx)?;
        fe_values.reinit(&cell)?;
        let u_ext = fe_values.vector(0);
        let p_ext = fe_values.scalar(DIM);
        let local_dofs = dh.cell_dofs(cell_idx)?;
        ke.fill(0.0);
        fe_local.fill(0.0);

        for q in 0..fe_values.n_quadrature_points() {
            let jxw = fe_values.jxw(q);
            let xq = fe_values.quadrature_point(q);
            let f_val = body_force(xq);
            for i in 0..n_local {
                fe_local[i] += f_val.dot(u_ext.value(i, q)) * jxw;
                let grad_ui = u_ext.gradient(i, q);
                let div_ui = u_ext.divergence(i, q);
                let pi = p_ext.value(i, q);
                for j in i..n_local {
                    let grad_uj = u_ext.gradient(j, q);
                    let div_uj = u_ext.divergence(j, q);
                    let pj = p_ext.value(j, q);
                    ke[i * n_local + j] +=
                        (viscosity * grad_ui.double_contract(&grad_uj) - pj * div_ui - pi * div_uj)
                            * jxw;
                }
            }
        }

        scatter_symmetric_cell_system(local_dofs, &mut ke, &fe_local, &mut coo, &mut rhs)?;
    }

    let mut constraints = Vec::new();
    for comp in 0..DIM {
        for dof in dh.boundary_dofs_for_component(comp) {
            let x = dh.dof_support_points()[dof];
            constraints.push((dof, dirichlet_u(x).0[comp]));
        }
    }
    let p_pin = (0..dh.n_dofs())
        .find(|&dof| dh.dof_component(dof).ok() == Some(DIM))
        .expect("Taylor-Hood DoFHandler must have at least one pressure DoF");
    constraints.push((p_pin, exact_p(dh.dof_support_points()[p_pin])));

    let a = coo.into_csr()?;
    let (a_bc, rhs_bc) = a.with_dirichlet(&rhs, &constraints)?;
    let sol = lu_solve(&a_bc, &rhs_bc)?;

    let err_quad = Quadrature::<DIM>::gauss_legendre(4)?;
    let mut err_fv = FEValues::new(&mapping, &fe, &err_quad, UpdateFlags::ALL)?;
    let mut vel_l2_sq = 0.0;
    let mut vel_h1_sq = 0.0;
    let mut pres_l2_sq = 0.0;

    for cell_idx in 0..mesh.n_active_cells() {
        let cell = mesh.cell_geometry(cell_idx)?;
        err_fv.reinit(&cell)?;
        let u_ext = err_fv.vector(0);
        let p_ext = err_fv.scalar(DIM);
        let local_dofs = dh.cell_dofs(cell_idx)?;

        for q in 0..err_fv.n_quadrature_points() {
            let jxw = err_fv.jxw(q);
            let xq = err_fv.quadrature_point(q);
            let mut uh = Tensor1::<DIM>::zero();
            let mut grad_uh = Tensor2::<DIM>::zero();
            let mut ph = 0.0;
            for (i, &gdof) in local_dofs.iter().enumerate() {
                let ui = sol[gdof];
                uh = uh + ui * u_ext.value(i, q);
                grad_uh = grad_uh.add(&u_ext.gradient(i, q).scale(ui));
                ph += ui * p_ext.value(i, q);
            }
            let du = uh - dirichlet_u(xq);
            let dp = ph - exact_p(xq);
            let eg = exact_grad_u(xq);
            vel_l2_sq += du.norm_sq() * jxw;
            vel_h1_sq += tensor2_diff_sq(&grad_uh, &eg) * jxw;
            pres_l2_sq += dp * dp * jxw;
        }
    }

    Ok(StokesErrors {
        vel_l2: vel_l2_sq.sqrt(),
        vel_h1: vel_h1_sq.sqrt(),
        pres_l2: pres_l2_sq.sqrt(),
    })
}

fn poly_q2_u<const DIM: usize>(p: Point<DIM>) -> f64 {
    let mut val = 1.0;
    for (d, &xd) in p.0.iter().enumerate() {
        let c = (d + 1) as f64;
        val += c * xd + c * xd * xd;
    }
    for i in 0..DIM {
        for j in (i + 1)..DIM {
            val += 0.5 * p.0[i] * p.0[j];
        }
    }
    val
}

fn poly_q2_grad<const DIM: usize>(p: Point<DIM>) -> Tensor1<DIM> {
    let mut out = [0.0; DIM];
    for (d, slot) in out.iter_mut().enumerate() {
        let c = (d + 1) as f64;
        let mut g = c + 2.0 * c * p.0[d];
        for (k, &xk) in p.0.iter().enumerate() {
            if k != d {
                g += 0.5 * xk;
            }
        }
        *slot = g;
    }
    Tensor1(out)
}

fn poly_q2_rhs<const DIM: usize>(_p: Point<DIM>) -> f64 {
    -((DIM * (DIM + 1)) as f64)
}

fn sin_exact<const DIM: usize>(p: Point<DIM>) -> f64 {
    p.0.iter().map(|&x| (PI * x).sin()).product()
}

fn sin_grad<const DIM: usize>(p: Point<DIM>) -> Tensor1<DIM> {
    let mut out = [0.0; DIM];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut val = PI * (PI * p.0[k]).cos();
        for (d, &xd) in p.0.iter().enumerate() {
            if d != k {
                val *= (PI * xd).sin();
            }
        }
        *slot = val;
    }
    Tensor1(out)
}

fn sin_rhs<const DIM: usize>(p: Point<DIM>) -> f64 {
    (DIM as f64) * PI * PI * sin_exact(p)
}

fn check_poisson_dim<const DIM: usize, T: Triangulation<DIM>>(mesh: &T) {
    let err_q2_poly = solve_poisson::<DIM, _, _, _, _, _>(
        mesh,
        2,
        poly_q2_rhs::<DIM>,
        poly_q2_u::<DIM>,
        poly_q2_u::<DIM>,
        poly_q2_grad::<DIM>,
    )
    .unwrap();
    assert!(
        err_q2_poly.l2 < 1e-12,
        "DIM={DIM} Q2 poly L2 error too large: {}",
        err_q2_poly.l2
    );
    assert!(
        err_q2_poly.h1 < 1e-11,
        "DIM={DIM} Q2 poly H1 error too large: {}",
        err_q2_poly.h1
    );

    let err_q1 = solve_poisson::<DIM, _, _, _, _, _>(
        mesh,
        1,
        sin_rhs::<DIM>,
        sin_exact::<DIM>,
        sin_exact::<DIM>,
        sin_grad::<DIM>,
    )
    .unwrap();
    let err_q2 = solve_poisson::<DIM, _, _, _, _, _>(
        mesh,
        2,
        sin_rhs::<DIM>,
        sin_exact::<DIM>,
        sin_exact::<DIM>,
        sin_grad::<DIM>,
    )
    .unwrap();
    assert!(
        err_q2.l2 < err_q1.l2,
        "DIM={DIM} expected Q2 L2 ({}) < Q1 L2 ({})",
        err_q2.l2,
        err_q1.l2
    );
    assert!(
        err_q2.h1 < err_q1.h1,
        "DIM={DIM} expected Q2 H1 ({}) < Q1 H1 ({})",
        err_q2.h1,
        err_q1.h1
    );
}

#[test]
fn generic_poisson_solves_1d_2d_3d_with_single_function_and_matches_v1() {
    let line = LineMesh::unit_interval(8).unwrap();
    let quad = QuadMesh::unit_square(4).unwrap();
    let hex = HexMesh::unit_cube(2).unwrap();

    check_poisson_dim::<1, _>(&line);
    check_poisson_dim::<2, _>(&quad);
    check_poisson_dim::<3, _>(&hex);

    // Numerical parity against v1 2D high-order Poisson on QuadMesh::unit_square(4) for Q1 & Q2.
    for degree in [1usize, 2usize] {
        let v2_err = solve_poisson::<2, _, _, _, _, _>(
            &quad,
            degree,
            sin_rhs::<2>,
            sin_exact::<2>,
            sin_exact::<2>,
            sin_grad::<2>,
        )
        .unwrap();

        let v1_dofs = QuadDofHandler::new(&quad, degree).unwrap();
        let (a_v1, b_v1) =
            assemble_poisson_quad_q(&quad, &v1_dofs, |p: Point2| sin_rhs(Point::from(p))).unwrap();
        let dirichlet_v1: Vec<(usize, f64)> = v1_dofs
            .boundary_dofs()
            .iter()
            .map(|&d| (d, sin_exact(Point::from(v1_dofs.dof_points()[d]))))
            .collect();
        let u_v1 = solve_dirichlet_spd_v1(&a_v1, &b_v1, &dirichlet_v1).unwrap();
        let (l2_v1, h1_v1) = quad_q_errors(
            &quad,
            &v1_dofs,
            &u_v1,
            |p: Point2| sin_exact(Point::from(p)),
            |p: Point2| sin_grad(Point::from(p)).0,
        )
        .unwrap();

        assert!(
            (v2_err.l2 - l2_v1).abs() < 1e-12,
            "2D Q{degree} Poisson L2 mismatch: v2={}, v1={l2_v1}",
            v2_err.l2
        );
        assert!(
            (v2_err.h1 - h1_v1).abs() < 1e-12,
            "2D Q{degree} Poisson H1 mismatch: v2={}, v1={h1_v1}",
            v2_err.h1
        );
    }

    // Numerical parity against v1 3D high-order Poisson on HexMesh::unit_cube(2) for Q1 & Q2.
    for degree in [1usize, 2usize] {
        let v2_err = solve_poisson::<3, _, _, _, _, _>(
            &hex,
            degree,
            sin_rhs::<3>,
            sin_exact::<3>,
            sin_exact::<3>,
            sin_grad::<3>,
        )
        .unwrap();

        let v1_dofs = HexDofHandler::new(&hex, degree).unwrap();
        let (a_v1, b_v1) =
            assemble_poisson_hex_q(&hex, &v1_dofs, |p: Point3| sin_rhs(Point::from(p))).unwrap();
        let dirichlet_v1: Vec<(usize, f64)> = v1_dofs
            .boundary_dofs()
            .iter()
            .map(|&d| (d, sin_exact(Point::from(v1_dofs.dof_points()[d]))))
            .collect();
        let u_v1 = solve_dirichlet_spd_v1(&a_v1, &b_v1, &dirichlet_v1).unwrap();
        let (l2_v1, h1_v1) = hex_q_errors(
            &hex,
            &v1_dofs,
            &u_v1,
            |p: Point3| sin_exact(Point::from(p)),
            |p: Point3| sin_grad(Point::from(p)).0,
        )
        .unwrap();

        assert!(
            (v2_err.l2 - l2_v1).abs() < 1e-12,
            "3D Q{degree} Poisson L2 mismatch: v2={}, v1={l2_v1}",
            v2_err.l2
        );
        assert!(
            (v2_err.h1 - h1_v1).abs() < 1e-12,
            "3D Q{degree} Poisson H1 mismatch: v2={}, v1={h1_v1}",
            v2_err.h1
        );
    }
}

fn quad_elasticity_u<const DIM: usize>(p: Point<DIM>) -> Tensor1<DIM> {
    let mut out = [0.0; DIM];
    for a in 0..DIM {
        let mut val = 0.1 * ((a + 1) as f64);
        for (b, &xb) in p.0.iter().enumerate() {
            val += 0.3 * ((a + 1) as f64) * xb + 0.25 * ((a + b + 1) as f64) * xb * xb;
        }
        let next = (a + 1) % DIM;
        val += 0.2 * p.0[a] * p.0[next];
        out[a] = val;
    }
    Tensor1(out)
}

fn quad_elasticity_grad<const DIM: usize>(p: Point<DIM>) -> Tensor2<DIM> {
    let mut data = [[0.0; DIM]; DIM];
    for (a, row) in data.iter_mut().enumerate() {
        let next = (a + 1) % DIM;
        for (b, entry) in row.iter_mut().enumerate() {
            let mut g = 0.3 * ((a + 1) as f64) + 0.5 * ((a + b + 1) as f64) * p.0[b];
            if b == a {
                g += 0.2 * p.0[next];
            }
            if b == next {
                g += 0.2 * p.0[a];
            }
            *entry = g;
        }
    }
    Tensor2(data)
}

fn quad_elasticity_body_force<const DIM: usize>(
    _p: Point<DIM>,
    lambda: f64,
    mu: f64,
) -> Tensor1<DIM> {
    let mut out = [0.0; DIM];
    for (a, slot) in out.iter_mut().enumerate() {
        let mut lap_u_a = 0.0;
        for b in 0..DIM {
            lap_u_a += 0.5 * ((a + b + 1) as f64);
        }
        let d_div_da = 0.5 * ((2 * a + 1) as f64) + 0.2;
        *slot = -(mu * lap_u_a + (lambda + mu) * d_div_da);
    }
    Tensor1(out)
}

fn smooth_elasticity_phi<const DIM: usize>(p: Point<DIM>) -> f64 {
    p.0.iter().map(|&x| (PI * x + 0.2).sin()).product()
}

fn smooth_elasticity_u<const DIM: usize>(p: Point<DIM>) -> Tensor1<DIM> {
    let phi = smooth_elasticity_phi(p);
    let mut out = [0.0; DIM];
    for (a, slot) in out.iter_mut().enumerate() {
        *slot = (1.0 + 0.5 * (a as f64)) * phi;
    }
    Tensor1(out)
}

fn smooth_elasticity_grad<const DIM: usize>(p: Point<DIM>) -> Tensor2<DIM> {
    let mut dphi = [0.0; DIM];
    for (b, slot) in dphi.iter_mut().enumerate() {
        let mut val = PI * (PI * p.0[b] + 0.2).cos();
        for (d, &xd) in p.0.iter().enumerate() {
            if d != b {
                val *= (PI * xd + 0.2).sin();
            }
        }
        *slot = val;
    }
    let mut data = [[0.0; DIM]; DIM];
    for (a, row) in data.iter_mut().enumerate() {
        let alpha = 1.0 + 0.5 * (a as f64);
        for (b, entry) in row.iter_mut().enumerate() {
            *entry = alpha * dphi[b];
        }
    }
    Tensor2(data)
}

fn smooth_elasticity_body_force<const DIM: usize>(
    p: Point<DIM>,
    lambda: f64,
    mu: f64,
) -> Tensor1<DIM> {
    let phi = smooth_elasticity_phi(p);
    let pi2 = PI * PI;
    let mut out = [0.0; DIM];
    for (a, slot) in out.iter_mut().enumerate() {
        let alpha_a = 1.0 + 0.5 * (a as f64);
        let lap_u_a = -(DIM as f64) * pi2 * alpha_a * phi;
        let mut d_div_da = 0.0;
        for b in 0..DIM {
            let alpha_b = 1.0 + 0.5 * (b as f64);
            let d2phi_ab = if a == b {
                -pi2 * phi
            } else {
                let mut prod = pi2 * (PI * p.0[a] + 0.2).cos() * (PI * p.0[b] + 0.2).cos();
                for (d, &xd) in p.0.iter().enumerate() {
                    if d != a && d != b {
                        prod *= (PI * xd + 0.2).sin();
                    }
                }
                prod
            };
            d_div_da += alpha_b * d2phi_ab;
        }
        *slot = -(mu * lap_u_a + (lambda + mu) * d_div_da);
    }
    Tensor1(out)
}

#[test]
fn generic_elasticity_solves_2d_and_3d_with_single_function_and_matches_v1() {
    let lame = LameParameters::from_young_poisson(10.0, 0.3).unwrap();
    let quad = QuadMesh::unit_square(3).unwrap();
    let hex = HexMesh::unit_cube(2).unwrap();

    // 1. Exact reproduction of quadratic displacements in 2D and 3D.
    let err2_poly = solve_elasticity::<2, _, _, _, _, _>(
        &quad,
        2,
        lame.lambda,
        lame.mu,
        |p| quad_elasticity_body_force::<2>(p, lame.lambda, lame.mu),
        quad_elasticity_u::<2>,
        quad_elasticity_u::<2>,
        quad_elasticity_grad::<2>,
    )
    .unwrap();
    assert!(
        err2_poly.l2 < 1e-10,
        "2D Q2 elasticity poly L2 error too large: {}",
        err2_poly.l2
    );
    assert!(
        err2_poly.h1 < 1e-9,
        "2D Q2 elasticity poly H1 error too large: {}",
        err2_poly.h1
    );

    let err3_poly = solve_elasticity::<3, _, _, _, _, _>(
        &hex,
        2,
        lame.lambda,
        lame.mu,
        |p| quad_elasticity_body_force::<3>(p, lame.lambda, lame.mu),
        quad_elasticity_u::<3>,
        quad_elasticity_u::<3>,
        quad_elasticity_grad::<3>,
    )
    .unwrap();
    assert!(
        err3_poly.l2 < 1e-10,
        "3D Q2 elasticity poly L2 error too large: {}",
        err3_poly.l2
    );
    assert!(
        err3_poly.h1 < 1e-9,
        "3D Q2 elasticity poly H1 error too large: {}",
        err3_poly.h1
    );

    // 2. Numerical parity against v1 assemble_elasticity_2d.
    let v2_2d = solve_elasticity::<2, _, _, _, _, _>(
        &quad,
        2,
        lame.lambda,
        lame.mu,
        |p| smooth_elasticity_body_force::<2>(p, lame.lambda, lame.mu),
        smooth_elasticity_u::<2>,
        smooth_elasticity_u::<2>,
        smooth_elasticity_grad::<2>,
    )
    .unwrap();

    let v1_dofs_2d = VectorQuadDofHandler::new(&quad, 2, 2).unwrap();
    let (a2_v1, b2_v1) = assemble_elasticity_2d(&quad, &v1_dofs_2d, lame, |p: Point2| {
        smooth_elasticity_body_force::<2>(Point::from(p), lame.lambda, lame.mu).0
    })
    .unwrap();
    let dirichlet2_v1: Vec<(usize, f64)> = v1_dofs_2d
        .all_boundary_dofs()
        .into_iter()
        .map(|(gdof, comp)| {
            let pt = v1_dofs_2d.scalar_dofs().dof_points()[gdof / v1_dofs_2d.n_components()];
            (gdof, smooth_elasticity_u::<2>(Point::from(pt)).0[comp])
        })
        .collect();
    let u2_v1 = solve_dirichlet_spd_v1(&a2_v1, &b2_v1, &dirichlet2_v1).unwrap();
    let (l2_2d_v1, h1_2d_v1) = elasticity_2d_errors(
        &quad,
        &v1_dofs_2d,
        &u2_v1,
        |p: Point2| smooth_elasticity_u::<2>(Point::from(p)).0,
        |p: Point2| smooth_elasticity_grad::<2>(Point::from(p)).0,
    )
    .unwrap();
    assert!(
        (v2_2d.l2 - l2_2d_v1).abs() < 1e-12,
        "2D Q2 elasticity L2 mismatch: v2={}, v1={l2_2d_v1}",
        v2_2d.l2
    );
    assert!(
        (v2_2d.h1 - h1_2d_v1).abs() < 1e-12,
        "2D Q2 elasticity H1 mismatch: v2={}, v1={h1_2d_v1}",
        v2_2d.h1
    );

    // 3. Numerical parity against v1 assemble_elasticity_3d.
    let v2_3d = solve_elasticity::<3, _, _, _, _, _>(
        &hex,
        2,
        lame.lambda,
        lame.mu,
        |p| smooth_elasticity_body_force::<3>(p, lame.lambda, lame.mu),
        smooth_elasticity_u::<3>,
        smooth_elasticity_u::<3>,
        smooth_elasticity_grad::<3>,
    )
    .unwrap();

    let v1_dofs_3d = VectorHexDofHandler::new(&hex, 2, 3).unwrap();
    let (a3_v1, b3_v1) = assemble_elasticity_3d(&hex, &v1_dofs_3d, lame, |p: Point3| {
        smooth_elasticity_body_force::<3>(Point::from(p), lame.lambda, lame.mu).0
    })
    .unwrap();
    let dirichlet3_v1: Vec<(usize, f64)> = v1_dofs_3d
        .all_boundary_dofs()
        .into_iter()
        .map(|(gdof, comp)| {
            let pt = v1_dofs_3d.scalar_dofs().dof_points()[gdof / v1_dofs_3d.n_components()];
            (gdof, smooth_elasticity_u::<3>(Point::from(pt)).0[comp])
        })
        .collect();
    let u3_v1 = solve_dirichlet_spd_v1(&a3_v1, &b3_v1, &dirichlet3_v1).unwrap();
    let (l2_3d_v1, h1_3d_v1) = elasticity_3d_errors(
        &hex,
        &v1_dofs_3d,
        &u3_v1,
        |p: Point3| smooth_elasticity_u::<3>(Point::from(p)).0,
        |p: Point3| smooth_elasticity_grad::<3>(Point::from(p)).0,
    )
    .unwrap();
    assert!(
        (v2_3d.l2 - l2_3d_v1).abs() < 1e-12,
        "3D Q2 elasticity L2 mismatch: v2={}, v1={l2_3d_v1}",
        v2_3d.l2
    );
    assert!(
        (v2_3d.h1 - h1_3d_v1).abs() < 1e-12,
        "3D Q2 elasticity H1 mismatch: v2={}, v1={h1_3d_v1}",
        v2_3d.h1
    );
}

fn stokes_exact_u<const DIM: usize>(p: Point<DIM>) -> Tensor1<DIM> {
    let mut out = [0.0; DIM];
    for (a, slot) in out.iter_mut().enumerate() {
        let next = (a + 1) % DIM;
        let x_next = p.0[next];
        let mut val = x_next * x_next + 0.3 * x_next + 0.1 * ((a + 1) as f64);
        if a == 0 {
            val += 0.5 * p.0[0] * p.0[0];
        } else if a == 1 {
            val -= p.0[0] * p.0[1];
        }
        *slot = val;
    }
    Tensor1(out)
}

fn stokes_exact_grad_u<const DIM: usize>(p: Point<DIM>) -> Tensor2<DIM> {
    let mut data = [[0.0; DIM]; DIM];
    for (a, row) in data.iter_mut().enumerate() {
        let next = (a + 1) % DIM;
        row[next] += 2.0 * p.0[next] + 0.3;
        if a == 0 {
            row[0] += p.0[0];
        } else if a == 1 {
            row[0] -= p.0[1];
            row[1] -= p.0[0];
        }
    }
    Tensor2(data)
}

fn stokes_exact_p<const DIM: usize>(p: Point<DIM>) -> f64 {
    let mut val = -0.5;
    for (d, &xd) in p.0.iter().enumerate() {
        val += ((d + 1) as f64) * xd;
    }
    val
}

fn stokes_body_force<const DIM: usize>(_p: Point<DIM>, viscosity: f64) -> Tensor1<DIM> {
    let mut out = [0.0; DIM];
    for (a, slot) in out.iter_mut().enumerate() {
        let lap_u_a = if a == 0 { 3.0 } else { 2.0 };
        let grad_p_a = (a + 1) as f64;
        *slot = -viscosity * lap_u_a + grad_p_a;
    }
    Tensor1(out)
}

#[test]
fn generic_stokes_taylor_hood_solves_2d_and_3d_with_single_function() {
    let viscosity = 1.0;

    let quad = QuadMesh::unit_square(3).unwrap();
    let err2 = solve_stokes::<2, _, _, _, _, _>(
        &quad,
        viscosity,
        |p| stokes_body_force::<2>(p, viscosity),
        stokes_exact_u::<2>,
        stokes_exact_p::<2>,
        stokes_exact_grad_u::<2>,
    )
    .unwrap();
    assert!(
        err2.vel_l2 < 1e-9,
        "2D Taylor-Hood velocity L2 error too large: {}",
        err2.vel_l2
    );
    assert!(
        err2.vel_h1 < 1e-8,
        "2D Taylor-Hood velocity H1 error too large: {}",
        err2.vel_h1
    );
    assert!(
        err2.pres_l2 < 1e-8,
        "2D Taylor-Hood pressure L2 error too large: {}",
        err2.pres_l2
    );

    let hex = HexMesh::unit_cube(2).unwrap();
    let err3 = solve_stokes::<3, _, _, _, _, _>(
        &hex,
        viscosity,
        |p| stokes_body_force::<3>(p, viscosity),
        stokes_exact_u::<3>,
        stokes_exact_p::<3>,
        stokes_exact_grad_u::<3>,
    )
    .unwrap();
    assert!(
        err3.vel_l2 < 1e-9,
        "3D Taylor-Hood velocity L2 error too large: {}",
        err3.vel_l2
    );
    assert!(
        err3.vel_h1 < 1e-8,
        "3D Taylor-Hood velocity H1 error too large: {}",
        err3.vel_h1
    );
    assert!(
        err3.pres_l2 < 1e-8,
        "3D Taylor-Hood pressure L2 error too large: {}",
        err3.pres_l2
    );
}
