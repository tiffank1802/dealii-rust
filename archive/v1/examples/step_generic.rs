//! Dimension-independent generic FEM tutorial (`dealii-rust` v2, ADR-0014).
//!
//! Demonstrates that a single generic solver function parameterized by
//! `<const DIM: usize>` solves:
//! 1. Scalar Poisson (`FeQ<DIM>`) in 1D, 2D, and 3D (`Q2`).
//! 2. Vector Linear Elasticity (`FESystem<DIM>::vector_q`) in 2D and 3D (`Q2`).
//!
//! Usage: `cargo run --offline --example step_generic`

use dealii_rust::{
    Result,
    hex::HexMesh,
    lac::{CooBuilder, CsrMatrix, JacobiPreconditioner},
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
struct SolveMetrics {
    n_dofs: usize,
    iterations: usize,
    l2_error: f64,
    h1_error: f64,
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

fn solve_dirichlet_spd(
    a: &CsrMatrix,
    rhs: &[f64],
    constraints: &[(usize, f64)],
) -> Result<(Vec<f64>, usize)> {
    let (a_bc, b_bc) = a.with_dirichlet(rhs, constraints)?;
    let jacobi = JacobiPreconditioner::new(&a_bc)?;
    let mut sol = vec![0.0; rhs.len()];
    let control = SolverControl {
        max_iters: (rhs.len() * 20).max(2000),
        tol: (1e-13 * b_bc.norm2()).max(1e-14),
    };
    let report = solve_cg(&a_bc, &b_bc, &mut sol, &jacobi, control)?;
    Ok((sol, report.iterations))
}

fn solve_poisson<const DIM: usize, T: Triangulation<DIM>, F, G, E, EG>(
    mesh: &T,
    degree: usize,
    rhs_fn: F,
    dirichlet_fn: G,
    exact_u: E,
    exact_grad: EG,
) -> Result<SolveMetrics>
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
    let (sol, iterations) = solve_dirichlet_spd(&a, &rhs, &constraints)?;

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

    Ok(SolveMetrics {
        n_dofs: dh.n_dofs(),
        iterations,
        l2_error: l2_sq.sqrt(),
        h1_error: h1_sq.sqrt(),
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
) -> Result<SolveMetrics>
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
    let (sol, iterations) = solve_dirichlet_spd(&a, &rhs, &constraints)?;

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
            let mut dg_sq = 0.0;
            for r in 0..DIM {
                for c in 0..DIM {
                    let diff = grad_uh.0[r][c] - eg.0[r][c];
                    dg_sq += diff * diff;
                }
            }
            l2_sq += du.norm_sq() * jxw;
            h1_sq += dg_sq * jxw;
        }
    }

    Ok(SolveMetrics {
        n_dofs: dh.n_dofs(),
        iterations,
        l2_error: l2_sq.sqrt(),
        h1_error: h1_sq.sqrt(),
    })
}

fn poisson_exact<const DIM: usize>(p: Point<DIM>) -> f64 {
    p.0.iter().map(|&x| (PI * x).sin()).product()
}

fn poisson_grad<const DIM: usize>(p: Point<DIM>) -> Tensor1<DIM> {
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

fn poisson_rhs<const DIM: usize>(p: Point<DIM>) -> f64 {
    (DIM as f64) * PI * PI * poisson_exact(p)
}

fn elasticity_phi<const DIM: usize>(p: Point<DIM>) -> f64 {
    p.0.iter().map(|&x| (PI * x + 0.2).sin()).product()
}

fn elasticity_alpha(comp: usize) -> f64 {
    1.0 + 0.5 * (comp as f64)
}

fn elasticity_exact<const DIM: usize>(p: Point<DIM>) -> Tensor1<DIM> {
    let phi = elasticity_phi(p);
    let mut out = [0.0; DIM];
    for (a, slot) in out.iter_mut().enumerate() {
        *slot = elasticity_alpha(a) * phi;
    }
    Tensor1(out)
}

fn elasticity_grad<const DIM: usize>(p: Point<DIM>) -> Tensor2<DIM> {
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
        let alpha = elasticity_alpha(a);
        for (b, entry) in row.iter_mut().enumerate() {
            *entry = alpha * dphi[b];
        }
    }
    Tensor2(data)
}

fn elasticity_body_force<const DIM: usize>(p: Point<DIM>, lambda: f64, mu: f64) -> Tensor1<DIM> {
    let phi = elasticity_phi(p);
    let pi2 = PI * PI;
    let mut out = [0.0; DIM];
    for (a, slot) in out.iter_mut().enumerate() {
        let lap_u_a = -(DIM as f64) * pi2 * elasticity_alpha(a) * phi;
        let mut d_div_da = 0.0;
        for b in 0..DIM {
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
            d_div_da += elasticity_alpha(b) * d2phi_ab;
        }
        *slot = -(mu * lap_u_a + (lambda + mu) * d_div_da);
    }
    Tensor1(out)
}

fn print_metrics(label: &str, m: SolveMetrics) {
    println!(
        "{:<34} dofs={:4} cg_iters={:4} L2={:.4e} H1={:.4e}",
        label, m.n_dofs, m.iterations, m.l2_error, m.h1_error
    );
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    println!("=== Dimension-Independent Generic FEM (dealii_rust::v2) ===");

    let line = LineMesh::unit_interval(8)?;
    let p1 = solve_poisson::<1, _, _, _, _, _>(
        &line,
        2,
        poisson_rhs::<1>,
        poisson_exact::<1>,
        poisson_exact::<1>,
        poisson_grad::<1>,
    )?;
    print_metrics("Poisson 1D LineMesh(8) Q2", p1);

    let quad = QuadMesh::unit_square(4)?;
    let p2 = solve_poisson::<2, _, _, _, _, _>(
        &quad,
        2,
        poisson_rhs::<2>,
        poisson_exact::<2>,
        poisson_exact::<2>,
        poisson_grad::<2>,
    )?;
    print_metrics("Poisson 2D QuadMesh(4) Q2", p2);

    let hex = HexMesh::unit_cube(2)?;
    let p3 = solve_poisson::<3, _, _, _, _, _>(
        &hex,
        2,
        poisson_rhs::<3>,
        poisson_exact::<3>,
        poisson_exact::<3>,
        poisson_grad::<3>,
    )?;
    print_metrics("Poisson 3D HexMesh(2) Q2", p3);

    let lambda = 1.5;
    let mu = 1.0;
    let e2 = solve_elasticity::<2, _, _, _, _, _>(
        &quad,
        2,
        lambda,
        mu,
        |p| elasticity_body_force::<2>(p, lambda, mu),
        elasticity_exact::<2>,
        elasticity_exact::<2>,
        elasticity_grad::<2>,
    )?;
    print_metrics("Elasticity 2D QuadMesh(4) Q2", e2);

    let e3 = solve_elasticity::<3, _, _, _, _, _>(
        &hex,
        2,
        lambda,
        mu,
        |p| elasticity_body_force::<3>(p, lambda, mu),
        elasticity_exact::<3>,
        elasticity_exact::<3>,
        elasticity_grad::<3>,
    )?;
    print_metrics("Elasticity 3D HexMesh(2) Q2", e3);

    Ok(())
}
