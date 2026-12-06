//! Nonlinear Newton solvers and time-stepping algorithms on 2D quadrilateral
//! `Q_p` finite elements (`QuadMesh`).
//!
//! Provides:
//! - A damped Newton solver ([`solve_nonlinear_poisson_quad`]) with exact
//!   Frechet Jacobian and backtracking Armijo line search for the semilinear
//!   elliptic PDE `-Δu + α u³ = f` (`α >= 0`).
//! - Consistent `Q_p` mass matrix assembly ([`assemble_mass_quad_q`]) and a
//!   `θ`-method time integrator ([`solve_heat_quad_theta`]) for the unsteady
//!   heat equation `∂_t u - Δu = f(x, t)` (`0 <= θ <= 1`).
//!
//! All algorithms are derived and implemented from first principles under
//! ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point2;
use crate::grid::CellId;
use crate::high_order::{gauss_legendre_1d, FeQ2d, QuadDofHandler};
use crate::lac::{
    conjugate_gradient, conjugate_gradient_with_initial_guess, CgOptions, CooBuilder, CsrMatrix,
};
use crate::quad::{BilinearMap, QuadMesh};
use crate::{error, Result};

/// Stopping and line-search configuration for [`solve_nonlinear_poisson_quad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonOptions {
    pub max_iterations: usize,
    pub residual_tolerance: f64,
    pub step_tolerance: f64,
    pub max_line_search: usize,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            max_iterations: 25,
            residual_tolerance: 1e-11,
            step_tolerance: 1e-12,
            max_line_search: 12,
        }
    }
}

/// Convergence diagnostics returned by [`solve_nonlinear_poisson_quad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonReport {
    pub iterations: usize,
    pub residual_norm: f64,
    pub step_norm: f64,
}

/// Time-discretization configuration for [`solve_heat_quad_theta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThetaOptions {
    pub theta: f64,
    pub dt: f64,
    pub num_steps: usize,
}

impl Default for ThetaOptions {
    fn default() -> Self {
        Self {
            theta: 0.5,
            dt: 0.01,
            num_steps: 100,
        }
    }
}

/// Time-integration diagnostics returned by [`solve_heat_quad_theta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatReport {
    pub final_time: f64,
    pub steps: usize,
    pub total_cg_iterations: usize,
}

struct QuadRefPoint {
    ref_pt: Point2,
    weight: f64,
    vals: Vec<f64>,
    rgrads: Vec<[f64; 2]>,
}

struct QuadReferenceRule {
    points: Vec<QuadRefPoint>,
    dof_count: usize,
}

impl QuadReferenceRule {
    fn new(fe: &FeQ2d, n_q_1d: usize) -> Result<Self> {
        let q1d = gauss_legendre_1d(n_q_1d)?;
        let cap = n_q_1d
            .checked_mul(n_q_1d)
            .ok_or_else(|| error("quadrature point count overflow"))?;
        let mut points = Vec::with_capacity(cap);
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let vals = fe.shape_values(ref_pt);
                let rgrads = fe.reference_gradients(ref_pt);
                points.push(QuadRefPoint {
                    ref_pt,
                    weight: qx.weight * qy.weight,
                    vals,
                    rgrads,
                });
            }
        }
        Ok(Self {
            points,
            dof_count: fe.dof_count(),
        })
    }
}

fn bilinear_jacobian(points: &[Point2; 4], p: Point2) -> [[f64; 2]; 2] {
    let [a, b, c, d] = *points;
    [
        [
            (1.0 - p.y) * (b.x - a.x) + p.y * (c.x - d.x),
            (1.0 - p.x) * (d.x - a.x) + p.x * (c.x - b.x),
        ],
        [
            (1.0 - p.y) * (b.y - a.y) + p.y * (c.y - d.y),
            (1.0 - p.x) * (d.y - a.y) + p.x * (c.y - b.y),
        ],
    ]
}

fn bilinear_map_point(points: &[Point2; 4], p: Point2) -> Result<Point2> {
    let [a, b, c, d] = *points;
    let x = a.x + p.x * (b.x - a.x) + p.y * ((d.x - a.x) + p.x * ((c.x - d.x) - (b.x - a.x)));
    let y = a.y + p.x * (b.y - a.y) + p.y * ((d.y - a.y) + p.x * ((c.y - d.y) - (b.y - a.y)));
    Point2::new(x, y)
}

fn cell_jacobian_det(points: &[Point2; 4], ref_pt: Point2) -> Result<([[f64; 2]; 2], f64)> {
    let j = bilinear_jacobian(points, ref_pt);
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if !det.is_finite() || det <= 0.0 {
        return Err(error("invalid quadrilateral Jacobian"));
    }
    Ok((j, det))
}

fn validate_dofs_for_mesh(mesh: &QuadMesh, dofs: &QuadDofHandler) -> Result<()> {
    let n_cells = mesh.cells().len();
    if dofs.cell_dofs(n_cells).is_ok() {
        return Err(error("DoF handler does not match mesh cell count"));
    }
    let nd = dofs.fe().dof_count();
    for c_idx in 0..n_cells {
        let local = dofs.cell_dofs(c_idx)?;
        if local.len() != nd || local.iter().any(|&d| d >= dofs.dof_count()) {
            return Err(error("DoF handler cell layout does not match element"));
        }
    }
    let nv = mesh.vertices().len();
    if dofs.dof_points().len() < nv || dofs.dof_points()[..nv] != *mesh.vertices() {
        return Err(error("DoF handler vertices do not match mesh"));
    }
    Ok(())
}

fn l2_norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn build_trial_state(u: &[f64], delta_u: &[f64], lambda: f64, is_boundary: &[bool]) -> Vec<f64> {
    let mut u_trial = vec![0.0; u.len()];
    for k in 0..u.len() {
        u_trial[k] = if is_boundary[k] {
            u[k]
        } else {
            u[k] + lambda * delta_u[k]
        };
    }
    u_trial
}

fn assemble_mass_with_rule(
    mesh: &QuadMesh,
    dofs: &QuadDofHandler,
    rule: &QuadReferenceRule,
) -> Result<CsrMatrix> {
    let nd = rule.dof_count;
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut me = vec![0.0; nd * nd];

    for c_idx in 0..mesh.cells().len() {
        let pts = mesh.cell_points(CellId(c_idx))?;
        let _ = BilinearMap::new(pts)?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        me.fill(0.0);

        for q in &rule.points {
            let (_, det) = cell_jacobian_det(&pts, q.ref_pt)?;
            let jxw = det * q.weight;
            for i in 0..nd {
                let wi = q.vals[i] * jxw;
                for col in 0..nd {
                    me[i * nd + col] += wi * q.vals[col];
                }
            }
        }
        for i in 0..nd {
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], me[i * nd + col])?;
            }
        }
    }
    coo.into_csr()
}

fn assemble_stiffness_with_rule(
    mesh: &QuadMesh,
    dofs: &QuadDofHandler,
    rule: &QuadReferenceRule,
) -> Result<CsrMatrix> {
    let nd = rule.dof_count;
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut ke = vec![0.0; nd * nd];
    let mut pgrads = vec![[0.0; 2]; nd];

    for c_idx in 0..mesh.cells().len() {
        let pts = mesh.cell_points(CellId(c_idx))?;
        let _ = BilinearMap::new(pts)?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        ke.fill(0.0);

        for q in &rule.points {
            let (j, det) = cell_jacobian_det(&pts, q.ref_pt)?;
            let jxw = det * q.weight;
            for (dst, g) in pgrads.iter_mut().zip(q.rgrads.iter()) {
                *dst = [
                    (j[1][1] * g[0] - j[1][0] * g[1]) / det,
                    (-j[0][1] * g[0] + j[0][0] * g[1]) / det,
                ];
            }
            for i in 0..nd {
                for col in 0..nd {
                    ke[i * nd + col] +=
                        (pgrads[i][0] * pgrads[col][0] + pgrads[i][1] * pgrads[col][1]) * jxw;
                }
            }
        }
        for i in 0..nd {
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], ke[i * nd + col])?;
            }
        }
    }
    coo.into_csr()
}

fn assemble_load_with_rule<F: Fn(Point2) -> f64>(
    mesh: &QuadMesh,
    dofs: &QuadDofHandler,
    rule: &QuadReferenceRule,
    source: F,
) -> Result<Vec<f64>> {
    let nd = rule.dof_count;
    let mut rhs = vec![0.0; dofs.dof_count()];
    for c_idx in 0..mesh.cells().len() {
        let pts = mesh.cell_points(CellId(c_idx))?;
        let _ = BilinearMap::new(pts)?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        for q in &rule.points {
            let phys = bilinear_map_point(&pts, q.ref_pt)?;
            let (_, det) = cell_jacobian_det(&pts, q.ref_pt)?;
            let f_val = source(phys);
            if !f_val.is_finite() {
                return Err(error("source function returned nonfinite value"));
            }
            let w = f_val * det * q.weight;
            for i in 0..nd {
                rhs[local_dofs[i]] += w * q.vals[i];
            }
        }
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite assembled right hand side"));
    }
    Ok(rhs)
}

fn assemble_nonlinear_residual(
    mesh: &QuadMesh,
    dofs: &QuadDofHandler,
    rule: &QuadReferenceRule,
    stiffness: &CsrMatrix,
    load: &[f64],
    alpha: f64,
    u: &[f64],
    is_boundary: &[bool],
) -> Result<Vec<f64>> {
    let mut r = stiffness.mul(u)?;
    if alpha > 0.0 {
        let nd = rule.dof_count;
        for c_idx in 0..mesh.cells().len() {
            let pts = mesh.cell_points(CellId(c_idx))?;
            let local_dofs = dofs.cell_dofs(c_idx)?;
            for q in &rule.points {
                let (_, det) = cell_jacobian_det(&pts, q.ref_pt)?;
                let mut u_q = 0.0;
                for i in 0..nd {
                    u_q += u[local_dofs[i]] * q.vals[i];
                }
                let coeff = alpha * u_q * u_q * u_q * det * q.weight;
                for i in 0..nd {
                    r[local_dofs[i]] += coeff * q.vals[i];
                }
            }
        }
    }
    for (idx, val) in r.iter_mut().enumerate() {
        if is_boundary[idx] {
            *val = 0.0;
        } else {
            *val -= load[idx];
            if !val.is_finite() {
                return Err(error("nonfinite nonlinear residual entry"));
            }
        }
    }
    Ok(r)
}

fn assemble_nonlinear_jacobian(
    mesh: &QuadMesh,
    dofs: &QuadDofHandler,
    rule: &QuadReferenceRule,
    stiffness: &CsrMatrix,
    alpha: f64,
    u: &[f64],
) -> Result<CsrMatrix> {
    if alpha == 0.0 {
        return Ok(stiffness.clone());
    }
    let n = dofs.dof_count();
    let nd = rule.dof_count;
    let mut coo = CooBuilder::new(n, n);
    for row in 0..n {
        for (col, val) in stiffness.row_entries(row) {
            coo.add(row, col, val)?;
        }
    }
    let mut me = vec![0.0; nd * nd];
    for c_idx in 0..mesh.cells().len() {
        let pts = mesh.cell_points(CellId(c_idx))?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        me.fill(0.0);
        for q in &rule.points {
            let (_, det) = cell_jacobian_det(&pts, q.ref_pt)?;
            let mut u_q = 0.0;
            for i in 0..nd {
                u_q += u[local_dofs[i]] * q.vals[i];
            }
            let coeff = 3.0 * alpha * u_q * u_q * det * q.weight;
            for i in 0..nd {
                let wi = coeff * q.vals[i];
                for col in 0..nd {
                    me[i * nd + col] += wi * q.vals[col];
                }
            }
        }
        for i in 0..nd {
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], me[i * nd + col])?;
            }
        }
    }
    coo.into_csr()
}

fn linear_combination_csr(
    alpha: f64,
    a: &CsrMatrix,
    beta: f64,
    b: &CsrMatrix,
) -> Result<CsrMatrix> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(error("matrix dimension mismatch"));
    }
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(error("matrix scaling factor must be finite"));
    }
    let mut coo = CooBuilder::new(a.rows(), a.cols());
    for row in 0..a.rows() {
        if alpha != 0.0 {
            for (col, val) in a.row_entries(row) {
                coo.add(row, col, alpha * val)?;
            }
        }
        if beta != 0.0 {
            for (col, val) in b.row_entries(row) {
                coo.add(row, col, beta * val)?;
            }
        }
    }
    coo.into_csr()
}

fn apply_dirichlet_rhs(a: &CsrMatrix, rhs: &[f64], prescribed: &[Option<f64>]) -> Result<Vec<f64>> {
    if a.rows() != a.cols() || rhs.len() != a.rows() || prescribed.len() != a.rows() {
        return Err(error("Dirichlet RHS dimension mismatch"));
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(error("right hand side must be finite"));
    }
    let mut out = rhs.to_vec();
    for row in 0..a.rows() {
        if let Some(val) = prescribed[row] {
            out[row] = val;
        } else {
            for (col, a_ij) in a.row_entries(row) {
                if let Some(g) = prescribed[col] {
                    out[row] -= a_ij * g;
                }
            }
            if !out[row].is_finite() {
                return Err(error("nonfinite constrained right hand side"));
            }
        }
    }
    Ok(out)
}

/// Solve the semilinear Poisson problem `-Δu + α u³ = f` on `mesh` with scalar
/// `Q_degree` finite elements and Dirichlet boundary data `u = dirichlet` on
/// `∂Ω`.
///
/// Uses damped Newton iteration with exact Frechet Jacobian
/// `J(u)[δu, v] = ∫_Ω (∇δu · ∇v + 3 α u² δu v) dx` (symmetric positive
/// definite for `α >= 0`) solved by `conjugate_gradient` and a backtracking
/// Armijo line search on the constrained residual norm.
pub fn solve_nonlinear_poisson_quad<F, G>(
    mesh: &QuadMesh,
    degree: usize,
    alpha: f64,
    source: F,
    dirichlet: G,
    options: NewtonOptions,
) -> Result<(Vec<f64>, NewtonReport)>
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> f64,
{
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(error(
            "nonlinearity parameter alpha must be finite and >= 0",
        ));
    }
    if options.max_iterations == 0 {
        return Err(error("Newton max_iterations must be at least 1"));
    }
    if !options.residual_tolerance.is_finite() || options.residual_tolerance <= 0.0 {
        return Err(error(
            "Newton residual_tolerance must be finite and positive",
        ));
    }
    if !options.step_tolerance.is_finite() || options.step_tolerance < 0.0 {
        return Err(error("Newton step_tolerance must be finite and >= 0"));
    }
    if options.max_line_search == 0 {
        return Err(error("Newton max_line_search must be at least 1"));
    }

    let dofs = QuadDofHandler::new(mesh, degree)?;
    let n_q = degree
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| error("quadrature order overflow"))?;
    let rule = QuadReferenceRule::new(dofs.fe(), n_q)?;
    let n_dofs = dofs.dof_count();

    let stiffness = assemble_stiffness_with_rule(mesh, &dofs, &rule)?;
    let load = assemble_load_with_rule(mesh, &dofs, &rule, source)?;

    let mut is_boundary = vec![false; n_dofs];
    let mut zero_constraints = Vec::with_capacity(dofs.boundary_dofs().len());
    let mut u = vec![0.0; n_dofs];
    for &d in dofs.boundary_dofs() {
        is_boundary[d] = true;
        zero_constraints.push((d, 0.0));
        let val = dirichlet(dofs.dof_points()[d]);
        if !val.is_finite() {
            return Err(error("Dirichlet function returned nonfinite value"));
        }
        u[d] = val;
    }

    let mut r = assemble_nonlinear_residual(
        mesh,
        &dofs,
        &rule,
        &stiffness,
        &load,
        alpha,
        &u,
        &is_boundary,
    )?;
    let mut residual_norm = l2_norm(&r);
    if !residual_norm.is_finite() {
        return Err(error("nonfinite initial Newton residual"));
    }
    if residual_norm <= options.residual_tolerance {
        return Ok((
            u,
            NewtonReport {
                iterations: 0,
                residual_norm,
                step_norm: 0.0,
            },
        ));
    }

    let cg_abs_tol = (options.residual_tolerance * 1e-3).clamp(1e-15, 1e-14);
    let cg_options = CgOptions {
        max_iterations: n_dofs.saturating_mul(20).max(1000),
        relative_tolerance: 1e-12,
        absolute_tolerance: cg_abs_tol,
    };

    for iter in 1..=options.max_iterations {
        let jacobian = assemble_nonlinear_jacobian(mesh, &dofs, &rule, &stiffness, alpha, &u)?;
        let neg_r: Vec<f64> = r.iter().map(|&v| -v).collect();
        let (j_d, b_d) = jacobian.with_dirichlet(&neg_r, &zero_constraints)?;
        let (delta_u, _) = conjugate_gradient(&j_d, &b_d, cg_options)?;
        let full_step_norm = l2_norm(&delta_u);
        if !full_step_norm.is_finite() {
            return Err(error("nonfinite Newton update"));
        }

        if full_step_norm <= options.step_tolerance {
            let u_trial = build_trial_state(&u, &delta_u, 1.0, &is_boundary);
            if u_trial.iter().all(|v| v.is_finite()) {
                let r_trial = assemble_nonlinear_residual(
                    mesh,
                    &dofs,
                    &rule,
                    &stiffness,
                    &load,
                    alpha,
                    &u_trial,
                    &is_boundary,
                )?;
                let trial_norm = l2_norm(&r_trial);
                if trial_norm.is_finite()
                    && (trial_norm <= residual_norm || trial_norm <= options.residual_tolerance)
                {
                    return Ok((
                        u_trial,
                        NewtonReport {
                            iterations: iter,
                            residual_norm: trial_norm,
                            step_norm: full_step_norm,
                        },
                    ));
                }
            }
        }

        let mut lambda = 1.0;
        let mut accepted = None;
        for _ in 0..options.max_line_search {
            let u_trial = build_trial_state(&u, &delta_u, lambda, &is_boundary);
            if u_trial.iter().all(|v| v.is_finite()) {
                if let Ok(r_trial) = assemble_nonlinear_residual(
                    mesh,
                    &dofs,
                    &rule,
                    &stiffness,
                    &load,
                    alpha,
                    &u_trial,
                    &is_boundary,
                ) {
                    let trial_norm = l2_norm(&r_trial);
                    if trial_norm.is_finite()
                        && (trial_norm <= (1.0 - 1e-4 * lambda) * residual_norm
                            || trial_norm <= options.residual_tolerance)
                    {
                        accepted = Some((u_trial, r_trial, trial_norm, lambda * full_step_norm));
                        break;
                    }
                }
            }
            lambda *= 0.5;
        }

        match accepted {
            Some((u_next, r_next, next_res_norm, step_norm)) => {
                u = u_next;
                r = r_next;
                residual_norm = next_res_norm;
                if residual_norm <= options.residual_tolerance
                    || step_norm <= options.step_tolerance
                {
                    return Ok((
                        u,
                        NewtonReport {
                            iterations: iter,
                            residual_norm,
                            step_norm,
                        },
                    ));
                }
            }
            None => return Err(error("Newton line search failed to reduce residual")),
        }
    }

    Err(error(
        "Newton solver did not converge within max_iterations",
    ))
}

/// Assemble the consistent `Q_p` mass matrix `M_{ij} = ∫_Ω φ_i φ_j dx` on
/// `mesh` using `(p + 1) × (p + 1)` Gauss-Legendre quadrature.
pub fn assemble_mass_quad_q(mesh: &QuadMesh, dofs: &QuadDofHandler) -> Result<CsrMatrix> {
    validate_dofs_for_mesh(mesh, dofs)?;
    let n_q = dofs
        .fe()
        .degree()
        .checked_add(1)
        .ok_or_else(|| error("quadrature order overflow"))?;
    let rule = QuadReferenceRule::new(dofs.fe(), n_q)?;
    assemble_mass_with_rule(mesh, dofs, &rule)
}

/// Advance the unsteady heat equation `∂_t u - Δu = f(x, t)` on `mesh` with
/// scalar `Q_degree` elements from `t = 0` to `t = options.num_steps * options.dt`
/// using the `θ`-method:
///
/// `(M + θ Δt K) u^{n+1} = (M - (1 - θ) Δt K) u^n + Δt (θ b^{n+1} + (1 - θ) b^n)`
///
/// with Dirichlet boundary condition `dirichlet(x, t^{n+1})` enforced strongly
/// at every step.
pub fn solve_heat_quad_theta<U0, F, G>(
    mesh: &QuadMesh,
    degree: usize,
    options: ThetaOptions,
    initial: U0,
    source: F,
    dirichlet: G,
) -> Result<(Vec<f64>, HeatReport)>
where
    U0: Fn(Point2) -> f64,
    F: Fn(Point2, f64) -> f64,
    G: Fn(Point2, f64) -> f64,
{
    if !options.theta.is_finite() || options.theta < 0.0 || options.theta > 1.0 {
        return Err(error("theta must be finite and in [0, 1]"));
    }
    if !options.dt.is_finite() || options.dt <= 0.0 {
        return Err(error("time step dt must be finite and positive"));
    }
    if options.num_steps == 0 {
        return Err(error("num_steps must be at least 1"));
    }
    let final_time = (options.num_steps as f64) * options.dt;
    if !final_time.is_finite() {
        return Err(error("final simulation time overflowed"));
    }

    let dofs = QuadDofHandler::new(mesh, degree)?;
    let n_q = degree
        .checked_add(1)
        .ok_or_else(|| error("quadrature order overflow"))?;
    let rule = QuadReferenceRule::new(dofs.fe(), n_q)?;
    let n_dofs = dofs.dof_count();

    let mass = assemble_mass_with_rule(mesh, &dofs, &rule)?;
    let stiffness = assemble_stiffness_with_rule(mesh, &dofs, &rule)?;

    let a_lhs = linear_combination_csr(1.0, &mass, options.theta * options.dt, &stiffness)?;
    let a_rhs =
        linear_combination_csr(1.0, &mass, -(1.0 - options.theta) * options.dt, &stiffness)?;

    let zero_constraints: Vec<(usize, f64)> =
        dofs.boundary_dofs().iter().map(|&d| (d, 0.0)).collect();
    let zero_rhs = vec![0.0; n_dofs];
    let (a_lhs_d, _) = a_lhs.with_dirichlet(&zero_rhs, &zero_constraints)?;

    let mut u = Vec::with_capacity(n_dofs);
    for &pt in dofs.dof_points() {
        let val = initial(pt);
        if !val.is_finite() {
            return Err(error("initial condition returned nonfinite value"));
        }
        u.push(val);
    }

    let cg_options = CgOptions {
        max_iterations: n_dofs.saturating_mul(20).max(1000),
        relative_tolerance: 1e-13,
        absolute_tolerance: 1e-15,
    };

    let mut b_curr = if options.theta < 1.0 {
        Some(assemble_load_with_rule(mesh, &dofs, &rule, |p| {
            source(p, 0.0)
        })?)
    } else {
        None
    };
    let mut prescribed = vec![None; n_dofs];
    let mut total_cg_iterations: usize = 0;

    for step in 0..options.num_steps {
        let t_next = ((step + 1) as f64) * options.dt;
        let need_b_next = options.theta > 0.0 || (step + 1 < options.num_steps);
        let b_next = if need_b_next {
            Some(assemble_load_with_rule(mesh, &dofs, &rule, |p| {
                source(p, t_next)
            })?)
        } else {
            None
        };

        let mut rhs = a_rhs.mul(&u)?;
        if options.theta > 0.0 {
            if let Some(ref bn1) = b_next {
                let scale = options.dt * options.theta;
                for (r, &v) in rhs.iter_mut().zip(bn1.iter()) {
                    *r += scale * v;
                }
            }
        }
        if options.theta < 1.0 {
            if let Some(ref bn) = b_curr {
                let scale = options.dt * (1.0 - options.theta);
                for (r, &v) in rhs.iter_mut().zip(bn.iter()) {
                    *r += scale * v;
                }
            }
        }

        let mut guess = u;
        for &d in dofs.boundary_dofs() {
            let g = dirichlet(dofs.dof_points()[d], t_next);
            if !g.is_finite() {
                return Err(error("Dirichlet function returned nonfinite value"));
            }
            prescribed[d] = Some(g);
            guess[d] = g;
        }
        let rhs_d = apply_dirichlet_rhs(&a_lhs, &rhs, &prescribed)?;
        let (u_next, cg_report) =
            conjugate_gradient_with_initial_guess(&a_lhs_d, &rhs_d, &guess, cg_options)?;
        total_cg_iterations = total_cg_iterations
            .checked_add(cg_report.iterations)
            .ok_or_else(|| error("CG iteration count overflow"))?;
        u = u_next;
        b_curr = b_next;
    }

    Ok((
        u,
        HeatReport {
            final_time,
            steps: options.num_steps,
            total_cg_iterations,
        },
    ))
}
