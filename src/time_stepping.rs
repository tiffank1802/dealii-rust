//! High-order ODE and PDE time-stepping integrators inspired by `deal.II::TimeStepping`.
//!
//! Provides:
//! - Classical explicit 4th-order Runge-Kutta ([`rk4_step`], [`rk4_integrate`], [`Rk4`]).
//! - Alexander's 2-stage L-stable 2nd-order SDIRK2 ([`sdirk2_step`],
//!   [`sdirk2_linear_fem_step`], [`sdirk2_parabolic_integrate`], [`Sdirk2`]).
//! - Two-step A-stable 2nd-order Backward Differentiation Formula
//!   ([`bdf2_parabolic_integrate`], [`Bdf2`]) started with L-stable SDIRK2.
//! - Second-order Newmark-beta integrator for wave and elastodynamics equations
//!   `M u'' + A u = f(t)` ([`NewmarkConfig`], [`NewmarkState`],
//!   [`newmark_wave_integrate`], [`wave_energy`]).
//!
//! All algorithms are derived and implemented from first principles under
//! ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::direct_solver::SkylineCholesky;
use crate::lac::{CooBuilder, CsrMatrix};
use crate::{error, Result};

/// Diagonal coefficient `gamma = 1 - sqrt(2) / 2` for Alexander's 2-stage
/// L-stable 2nd-order SDIRK method.
pub const SDIRK2_GAMMA: f64 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;

/// Marker namespace for the classical explicit 4th-order Runge-Kutta integrator.
#[derive(Debug, Clone, Copy, Default)]
pub struct Rk4;

impl Rk4 {
    /// Advance a single RK4 step of size `dt` from `(t, y)`.
    pub fn step<F>(t: f64, dt: f64, y: &[f64], rhs: F) -> Result<Vec<f64>>
    where
        F: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
    {
        rk4_step(t, dt, y, rhs)
    }

    /// Integrate `y'(t) = rhs(t, y)` from `t0` to `t_end` over `n_steps` uniform steps.
    pub fn integrate<F>(t0: f64, t_end: f64, n_steps: usize, y0: &[f64], rhs: F) -> Result<Vec<f64>>
    where
        F: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
    {
        rk4_integrate(t0, t_end, n_steps, y0, rhs)
    }
}

/// Marker namespace for Alexander's 2-stage L-stable 2nd-order SDIRK integrator.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sdirk2;

impl Sdirk2 {
    /// SDIRK2 Butcher diagonal coefficient `gamma = 1 - sqrt(2) / 2`.
    pub const GAMMA: f64 = SDIRK2_GAMMA;

    /// Advance a single SDIRK2 step of size `dt` from `(t, y)`.
    pub fn step<R, S>(t: f64, dt: f64, y: &[f64], eval_f: R, solve_implicit: S) -> Result<Vec<f64>>
    where
        R: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
        S: FnMut(f64, f64, &[f64]) -> Result<Vec<f64>>,
    {
        sdirk2_step(t, dt, y, eval_f, solve_implicit)
    }

    /// Integrate a linear parabolic FEM system `M u' + A u = f(t)` with SDIRK2.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_parabolic<F, G>(
        mass: &CsrMatrix,
        stiffness: &CsrMatrix,
        boundary_dofs: &[usize],
        t0: f64,
        t_end: f64,
        n_steps: usize,
        u0: &[f64],
        rhs_fn: F,
        dirichlet_fn: G,
    ) -> Result<Vec<f64>>
    where
        F: FnMut(f64) -> Result<Vec<f64>>,
        G: FnMut(f64, usize) -> Result<f64>,
    {
        sdirk2_parabolic_integrate(
            mass,
            stiffness,
            boundary_dofs,
            t0,
            t_end,
            n_steps,
            u0,
            rhs_fn,
            dirichlet_fn,
        )
    }
}

/// Marker namespace for the two-step A-stable 2nd-order BDF2 integrator.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bdf2;

impl Bdf2 {
    /// Integrate a linear parabolic FEM system `M u' + A u = f(t)` with BDF2.
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_parabolic<F, G>(
        mass: &CsrMatrix,
        stiffness: &CsrMatrix,
        boundary_dofs: &[usize],
        t0: f64,
        t_end: f64,
        n_steps: usize,
        u0: &[f64],
        rhs_fn: F,
        dirichlet_fn: G,
    ) -> Result<Vec<f64>>
    where
        F: FnMut(f64) -> Result<Vec<f64>>,
        G: FnMut(f64, usize) -> Result<f64>,
    {
        bdf2_parabolic_integrate(
            mass,
            stiffness,
            boundary_dofs,
            t0,
            t_end,
            n_steps,
            u0,
            rhs_fn,
            dirichlet_fn,
        )
    }
}

/// Parameters `(beta, gamma)` for the Newmark-beta second-order time integrator.
///
/// The default configuration (`beta = 0.25, gamma = 0.5`) is the average
/// acceleration (trapezoidal) method, which is unconditionally stable and
/// conserves discrete mechanical energy for undamped linear waves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewmarkConfig {
    pub beta: f64,
    pub gamma: f64,
}

impl Default for NewmarkConfig {
    fn default() -> Self {
        Self {
            beta: 0.25,
            gamma: 0.5,
        }
    }
}

/// Displacement, velocity, and acceleration state returned by
/// [`newmark_wave_integrate`].
#[derive(Debug, Clone, PartialEq)]
pub struct NewmarkState {
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub a: Vec<f64>,
}

fn validate_time_interval(t0: f64, t_end: f64, n_steps: usize) -> Result<f64> {
    if n_steps == 0 {
        return Err(error("n_steps must be at least 1"));
    }
    if !t0.is_finite() || !t_end.is_finite() || t_end <= t0 {
        return Err(error("time interval must be finite with t_end > t0"));
    }
    let dt = (t_end - t0) / (n_steps as f64);
    if !dt.is_finite() || dt <= 0.0 {
        return Err(error("time step dt must be finite and positive"));
    }
    Ok(dt)
}

fn validate_step_args(t: f64, dt: f64, y: &[f64]) -> Result<()> {
    if !t.is_finite() {
        return Err(error("time t must be finite"));
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(error("time step dt must be finite and positive"));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(error("state vector must be finite"));
    }
    Ok(())
}

fn validate_vec(v: &[f64], expected_len: usize, label: &str) -> Result<()> {
    if v.len() != expected_len {
        return Err(error(&format!("{} vector dimension mismatch", label)));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(error(&format!("{} vector must be finite", label)));
    }
    Ok(())
}

fn validate_fem_system(
    mass: &CsrMatrix,
    stiffness: &CsrMatrix,
    boundary_dofs: &[usize],
    u0: &[f64],
) -> Result<usize> {
    if mass.rows() == 0
        || mass.rows() != mass.cols()
        || stiffness.rows() != stiffness.cols()
        || mass.rows() != stiffness.rows()
    {
        return Err(error(
            "mass and stiffness matrices must be non-empty, square, and of matching dimensions",
        ));
    }
    let n = mass.rows();
    validate_vec(u0, n, "initial state")?;

    let mut seen = vec![false; n];
    for &d in boundary_dofs {
        if d >= n {
            return Err(error("boundary DoF index out of bounds"));
        }
        if seen[d] {
            return Err(error("duplicate boundary DoF index"));
        }
        seen[d] = true;
    }
    Ok(n)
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

fn evaluate_boundary_prescribed<G>(
    boundary_dofs: &[usize],
    t: f64,
    dirichlet_fn: &mut G,
    prescribed: &mut [Option<f64>],
) -> Result<()>
where
    G: FnMut(f64, usize) -> Result<f64>,
{
    for &d in boundary_dofs {
        let g = dirichlet_fn(t, d)?;
        if !g.is_finite() {
            return Err(error("Dirichlet function returned nonfinite value"));
        }
        prescribed[d] = Some(g);
    }
    Ok(())
}

fn factorize_dirichlet_system(lhs: &CsrMatrix, boundary_dofs: &[usize]) -> Result<SkylineCholesky> {
    let n = lhs.rows();
    let zero_constraints: Vec<(usize, f64)> = boundary_dofs.iter().map(|&d| (d, 0.0)).collect();
    let zero_rhs = vec![0.0; n];
    let (lhs_d, _) = lhs.with_dirichlet(&zero_rhs, &zero_constraints)?;
    SkylineCholesky::factorize(&lhs_d)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Advance a single classical 4th-order Runge-Kutta step of size `dt` for
/// `y'(t) = rhs(t, y)`.
pub fn rk4_step<F>(t: f64, dt: f64, y: &[f64], mut rhs: F) -> Result<Vec<f64>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
{
    validate_step_args(t, dt, y)?;
    let n = y.len();

    let k1 = rhs(t, y)?;
    validate_vec(&k1, n, "RK4 stage 1")?;

    let half_dt = 0.5 * dt;
    let mut y_stage = Vec::with_capacity(n);
    for i in 0..n {
        y_stage.push(y[i] + half_dt * k1[i]);
    }
    validate_vec(&y_stage, n, "RK4 stage 2 input")?;
    let k2 = rhs(t + half_dt, &y_stage)?;
    validate_vec(&k2, n, "RK4 stage 2")?;

    for i in 0..n {
        y_stage[i] = y[i] + half_dt * k2[i];
    }
    validate_vec(&y_stage, n, "RK4 stage 3 input")?;
    let k3 = rhs(t + half_dt, &y_stage)?;
    validate_vec(&k3, n, "RK4 stage 3")?;

    for i in 0..n {
        y_stage[i] = y[i] + dt * k3[i];
    }
    validate_vec(&y_stage, n, "RK4 stage 4 input")?;
    let k4 = rhs(t + dt, &y_stage)?;
    validate_vec(&k4, n, "RK4 stage 4")?;

    let sixth_dt = dt / 6.0;
    let mut y_next = Vec::with_capacity(n);
    for i in 0..n {
        let val = y[i] + sixth_dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        if !val.is_finite() {
            return Err(error("RK4 produced nonfinite state"));
        }
        y_next.push(val);
    }
    Ok(y_next)
}

/// Integrate `y'(t) = rhs(t, y)` from `t0` to `t_end` using `n_steps` uniform
/// steps of classical 4th-order Runge-Kutta.
pub fn rk4_integrate<F>(
    t0: f64,
    t_end: f64,
    n_steps: usize,
    y0: &[f64],
    mut rhs: F,
) -> Result<Vec<f64>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
{
    let dt = validate_time_interval(t0, t_end, n_steps)?;
    if y0.iter().any(|v| !v.is_finite()) {
        return Err(error("initial state must be finite"));
    }
    let mut y = y0.to_vec();
    for step in 0..n_steps {
        let t = t0 + (step as f64) * dt;
        y = rk4_step(t, dt, &y, &mut rhs)?;
    }
    Ok(y)
}

/// Advance a single step of Alexander's 2-stage L-stable 2nd-order SDIRK2
/// method (`gamma = 1 - sqrt(2) / 2`) for `y'(t) = f(t, y)`.
///
/// Uses the stiffly accurate Butcher tableau:
/// - Stage 1 (`t_1 = t + gamma * dt`): solves `(I - gamma * dt * J) k_1 = eval_f(t_1, y)`
/// - Stage 2 (`t_2 = t + dt`): solves `(I - gamma * dt * J) k_2 = eval_f(t_2, y + (1 - gamma) * dt * k_1)`
/// - Update: `y_{n+1} = y + (1 - gamma) * dt * k_1 + gamma * dt * k_2`
///
/// Here `solve_implicit(t_stage, gamma_dt, rhs)` solves `(I - gamma_dt * J) k_i = rhs`.
/// Exact for linear stiff systems `y'(t) = J y(t) + g(t)` (including time-dependent forcing).
pub fn sdirk2_step<R, S>(
    t: f64,
    dt: f64,
    y: &[f64],
    mut eval_f: R,
    mut solve_implicit: S,
) -> Result<Vec<f64>>
where
    R: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
    S: FnMut(f64, f64, &[f64]) -> Result<Vec<f64>>,
{
    validate_step_args(t, dt, y)?;
    let n = y.len();
    let gamma = SDIRK2_GAMMA;
    let gamma_dt = gamma * dt;
    if !gamma_dt.is_finite() || gamma_dt <= 0.0 {
        return Err(error("SDIRK2 stage step gamma * dt must be positive"));
    }

    let t1 = t + gamma_dt;
    let rhs1 = eval_f(t1, y)?;
    validate_vec(&rhs1, n, "SDIRK2 stage 1 RHS")?;
    let k1 = solve_implicit(t1, gamma_dt, &rhs1)?;
    validate_vec(&k1, n, "SDIRK2 stage 1 derivative")?;

    let one_minus_gamma_dt = (1.0 - gamma) * dt;
    let mut y_base = Vec::with_capacity(n);
    for i in 0..n {
        y_base.push(y[i] + one_minus_gamma_dt * k1[i]);
    }
    validate_vec(&y_base, n, "SDIRK2 stage 2 base")?;

    let t2 = t + dt;
    let rhs2 = eval_f(t2, &y_base)?;
    validate_vec(&rhs2, n, "SDIRK2 stage 2 RHS")?;
    let k2 = solve_implicit(t2, gamma_dt, &rhs2)?;
    validate_vec(&k2, n, "SDIRK2 stage 2 derivative")?;

    let mut y_next = Vec::with_capacity(n);
    for i in 0..n {
        let val = y_base[i] + gamma_dt * k2[i];
        if !val.is_finite() {
            return Err(error("SDIRK2 produced nonfinite state"));
        }
        y_next.push(val);
    }
    Ok(y_next)
}

/// Advance a single SDIRK2 step for a linear FEM parabolic system
/// `M u'(t) + A u(t) = f(t)` using stage-value solves.
///
/// `eval_rhs(t_stage)` returns `f(t_stage)`, and
/// `solve_stage(t_stage, gamma_dt, rhs)` solves `(M + gamma_dt * A) u_stage = rhs`
/// with boundary conditions applied at `t_stage`.
pub fn sdirk2_linear_fem_step<F, S>(
    t: f64,
    dt: f64,
    u: &[f64],
    mass: &CsrMatrix,
    mut eval_rhs: F,
    mut solve_stage: S,
) -> Result<Vec<f64>>
where
    F: FnMut(f64) -> Result<Vec<f64>>,
    S: FnMut(f64, f64, &[f64]) -> Result<Vec<f64>>,
{
    validate_step_args(t, dt, u)?;
    if mass.rows() != mass.cols() || mass.rows() != u.len() {
        return Err(error("mass matrix and state vector dimension mismatch"));
    }
    let n = u.len();
    let gamma = SDIRK2_GAMMA;
    let gamma_dt = gamma * dt;
    if !gamma_dt.is_finite() || gamma_dt <= 0.0 {
        return Err(error("SDIRK2 stage step gamma * dt must be positive"));
    }

    let t1 = t + gamma_dt;
    let m_u = mass.mul(u)?;
    let f1 = eval_rhs(t1)?;
    validate_vec(&f1, n, "SDIRK2 FEM stage 1 load")?;
    let mut rhs1 = Vec::with_capacity(n);
    for i in 0..n {
        rhs1.push(m_u[i] + gamma_dt * f1[i]);
    }
    validate_vec(&rhs1, n, "SDIRK2 FEM stage 1 RHS")?;
    let u1 = solve_stage(t1, gamma_dt, &rhs1)?;
    validate_vec(&u1, n, "SDIRK2 FEM stage 1 solution")?;

    let scale = (1.0 - gamma) / gamma;
    let mut u_hat = Vec::with_capacity(n);
    for i in 0..n {
        u_hat.push(u[i] + scale * (u1[i] - u[i]));
    }
    validate_vec(&u_hat, n, "SDIRK2 FEM stage 2 predictor")?;

    let t2 = t + dt;
    let m_u_hat = mass.mul(&u_hat)?;
    let f2 = eval_rhs(t2)?;
    validate_vec(&f2, n, "SDIRK2 FEM stage 2 load")?;
    let mut rhs2 = Vec::with_capacity(n);
    for i in 0..n {
        rhs2.push(m_u_hat[i] + gamma_dt * f2[i]);
    }
    validate_vec(&rhs2, n, "SDIRK2 FEM stage 2 RHS")?;
    let u2 = solve_stage(t2, gamma_dt, &rhs2)?;
    validate_vec(&u2, n, "SDIRK2 FEM stage 2 solution")?;

    Ok(u2)
}

#[allow(clippy::too_many_arguments)]
fn sdirk2_parabolic_step_cached<F, G>(
    t: f64,
    dt: f64,
    u: &[f64],
    mass: &CsrMatrix,
    lhs_sdirk: &CsrMatrix,
    chol_sdirk: &SkylineCholesky,
    boundary_dofs: &[usize],
    rhs_fn: &mut F,
    dirichlet_fn: &mut G,
    prescribed: &mut [Option<f64>],
) -> Result<Vec<f64>>
where
    F: FnMut(f64) -> Result<Vec<f64>>,
    G: FnMut(f64, usize) -> Result<f64>,
{
    sdirk2_linear_fem_step(t, dt, u, mass, rhs_fn, |t_stage, _gamma_dt, rhs| {
        evaluate_boundary_prescribed(boundary_dofs, t_stage, dirichlet_fn, prescribed)?;
        let rhs_d = apply_dirichlet_rhs(lhs_sdirk, rhs, prescribed)?;
        chol_sdirk.solve(&rhs_d)
    })
}

/// Integrate the linear parabolic FEM system `M u'(t) + A u(t) = f(t)` from
/// `t0` to `t_end` over `n_steps` uniform steps using Alexander's 2-stage
/// L-stable SDIRK2 method.
///
/// The shifted system `(M + gamma * dt * A)` is Dirichlet-eliminated and
/// Cholesky-factorized once before the time loop for `O(dt^2)` accuracy and
/// L-stability on stiff heat equations.
#[allow(clippy::too_many_arguments)]
pub fn sdirk2_parabolic_integrate<F, G>(
    mass: &CsrMatrix,
    stiffness: &CsrMatrix,
    boundary_dofs: &[usize],
    t0: f64,
    t_end: f64,
    n_steps: usize,
    u0: &[f64],
    mut rhs_fn: F,
    mut dirichlet_fn: G,
) -> Result<Vec<f64>>
where
    F: FnMut(f64) -> Result<Vec<f64>>,
    G: FnMut(f64, usize) -> Result<f64>,
{
    let dt = validate_time_interval(t0, t_end, n_steps)?;
    let n = validate_fem_system(mass, stiffness, boundary_dofs, u0)?;
    let gamma_dt = SDIRK2_GAMMA * dt;
    if !gamma_dt.is_finite() || gamma_dt <= 0.0 {
        return Err(error("SDIRK2 stage step gamma * dt must be positive"));
    }

    let lhs = linear_combination_csr(1.0, mass, gamma_dt, stiffness)?;
    let chol = factorize_dirichlet_system(&lhs, boundary_dofs)?;
    let mut prescribed = vec![None; n];
    let mut u = u0.to_vec();

    for step in 0..n_steps {
        let t = t0 + (step as f64) * dt;
        u = sdirk2_parabolic_step_cached(
            t,
            dt,
            &u,
            mass,
            &lhs,
            &chol,
            boundary_dofs,
            &mut rhs_fn,
            &mut dirichlet_fn,
            &mut prescribed,
        )?;
    }

    Ok(u)
}

/// Integrate the linear parabolic FEM system `M u'(t) + A u(t) = f(t)` from
/// `t0` to `t_end` over `n_steps` uniform steps using the A-stable two-step
/// Backward Differentiation Formula (`BDF2`).
///
/// Step 1 (`t0 -> t0 + dt`) is started with L-stable 2nd-order SDIRK2, and all
/// subsequent steps `n >= 1` solve:
/// `(3/2 M + dt * A) u^{n+1} = M (2 u^n - 1/2 u^{n-1}) + dt * f(t_{n+1})`.
#[allow(clippy::too_many_arguments)]
pub fn bdf2_parabolic_integrate<F, G>(
    mass: &CsrMatrix,
    stiffness: &CsrMatrix,
    boundary_dofs: &[usize],
    t0: f64,
    t_end: f64,
    n_steps: usize,
    u0: &[f64],
    mut rhs_fn: F,
    mut dirichlet_fn: G,
) -> Result<Vec<f64>>
where
    F: FnMut(f64) -> Result<Vec<f64>>,
    G: FnMut(f64, usize) -> Result<f64>,
{
    let dt = validate_time_interval(t0, t_end, n_steps)?;
    let n = validate_fem_system(mass, stiffness, boundary_dofs, u0)?;
    let gamma_dt = SDIRK2_GAMMA * dt;
    if !gamma_dt.is_finite() || gamma_dt <= 0.0 {
        return Err(error(
            "SDIRK2 startup stage step gamma * dt must be positive",
        ));
    }

    let lhs_sdirk = linear_combination_csr(1.0, mass, gamma_dt, stiffness)?;
    let chol_sdirk = factorize_dirichlet_system(&lhs_sdirk, boundary_dofs)?;
    let mut prescribed = vec![None; n];

    let mut u_prev = u0.to_vec();
    let mut u_curr = sdirk2_parabolic_step_cached(
        t0,
        dt,
        &u_prev,
        mass,
        &lhs_sdirk,
        &chol_sdirk,
        boundary_dofs,
        &mut rhs_fn,
        &mut dirichlet_fn,
        &mut prescribed,
    )?;

    if n_steps == 1 {
        return Ok(u_curr);
    }

    let lhs_bdf2 = linear_combination_csr(1.5, mass, dt, stiffness)?;
    let chol_bdf2 = factorize_dirichlet_system(&lhs_bdf2, boundary_dofs)?;
    let mut history_combo = vec![0.0; n];

    for step in 1..n_steps {
        let t_next = t0 + ((step + 1) as f64) * dt;
        for i in 0..n {
            history_combo[i] = 2.0 * u_curr[i] - 0.5 * u_prev[i];
        }
        let m_hist = mass.mul(&history_combo)?;
        let f_next = rhs_fn(t_next)?;
        validate_vec(&f_next, n, "BDF2 load")?;

        let mut rhs = Vec::with_capacity(n);
        for i in 0..n {
            rhs.push(m_hist[i] + dt * f_next[i]);
        }
        evaluate_boundary_prescribed(boundary_dofs, t_next, &mut dirichlet_fn, &mut prescribed)?;
        let rhs_d = apply_dirichlet_rhs(&lhs_bdf2, &rhs, &prescribed)?;
        let u_next = chol_bdf2.solve(&rhs_d)?;

        u_prev = u_curr;
        u_curr = u_next;
    }

    Ok(u_curr)
}

/// Integrate the second-order linear wave / elastodynamics FEM system
/// `M u''(t) + A u(t) = f(t)` from `t0` to `t_end` over `n_steps` uniform steps
/// using the Newmark-beta method.
///
/// Computes the exact initial acceleration `M a_0 = f(t_0) - A u_0` restricted
/// to interior DoFs (with `a_0 = 0` on `boundary_dofs`) and advances `(u, v, a)`
/// with cached RCM [`SkylineCholesky`] solves.
#[allow(clippy::too_many_arguments)]
pub fn newmark_wave_integrate<F, G>(
    mass: &CsrMatrix,
    stiffness: &CsrMatrix,
    boundary_dofs: &[usize],
    config: NewmarkConfig,
    t0: f64,
    t_end: f64,
    n_steps: usize,
    u0: &[f64],
    v0: &[f64],
    mut rhs_fn: F,
    mut dirichlet_fn: G,
) -> Result<NewmarkState>
where
    F: FnMut(f64) -> Result<Vec<f64>>,
    G: FnMut(f64, usize) -> Result<f64>,
{
    if !config.beta.is_finite() || config.beta < 0.0 {
        return Err(error("Newmark beta must be finite and non-negative"));
    }
    if !config.gamma.is_finite() || config.gamma < 0.0 {
        return Err(error("Newmark gamma must be finite and non-negative"));
    }
    let dt = validate_time_interval(t0, t_end, n_steps)?;
    let n = validate_fem_system(mass, stiffness, boundary_dofs, u0)?;
    validate_vec(v0, n, "initial velocity")?;

    let mut is_boundary = vec![false; n];
    for &d in boundary_dofs {
        is_boundary[d] = true;
    }

    let chol_mass = factorize_dirichlet_system(mass, boundary_dofs)?;
    let f0 = rhs_fn(t0)?;
    validate_vec(&f0, n, "initial load")?;
    let a_u0 = stiffness.mul(u0)?;
    let mut rhs0 = Vec::with_capacity(n);
    for i in 0..n {
        if is_boundary[i] {
            rhs0.push(0.0);
        } else {
            rhs0.push(f0[i] - a_u0[i]);
        }
    }
    let mut a = chol_mass.solve(&rhs0)?;
    let mut u = u0.to_vec();
    let mut v = v0.to_vec();

    let half_dt2 = 0.5 * dt * dt;
    let one_minus_two_beta = 1.0 - 2.0 * config.beta;
    let one_minus_gamma_dt = (1.0 - config.gamma) * dt;
    let gamma_dt = config.gamma * dt;

    if config.beta == 0.0 {
        for step in 0..n_steps {
            let t_next = t0 + ((step + 1) as f64) * dt;
            let mut u_next = Vec::with_capacity(n);
            for i in 0..n {
                u_next.push(u[i] + dt * v[i] + half_dt2 * a[i]);
            }
            for &d in boundary_dofs {
                let g = dirichlet_fn(t_next, d)?;
                if !g.is_finite() {
                    return Err(error("Dirichlet function returned nonfinite value"));
                }
                u_next[d] = g;
            }
            validate_vec(&u_next, n, "Newmark explicit displacement")?;

            let f_next = rhs_fn(t_next)?;
            validate_vec(&f_next, n, "Newmark load")?;
            let a_u_next = stiffness.mul(&u_next)?;
            let mut rhs = Vec::with_capacity(n);
            for i in 0..n {
                if is_boundary[i] {
                    rhs.push(0.0);
                } else {
                    rhs.push(f_next[i] - a_u_next[i]);
                }
            }
            let a_next = chol_mass.solve(&rhs)?;
            let mut v_next = Vec::with_capacity(n);
            for i in 0..n {
                let val = v[i] + one_minus_gamma_dt * a[i] + gamma_dt * a_next[i];
                if !val.is_finite() {
                    return Err(error("Newmark velocity became nonfinite"));
                }
                v_next.push(val);
            }
            u = u_next;
            v = v_next;
            a = a_next;
        }
        return Ok(NewmarkState { u, v, a });
    }

    let beta_dt2 = config.beta * dt * dt;
    if !beta_dt2.is_finite() || beta_dt2 <= 0.0 {
        return Err(error("Newmark beta * dt^2 underflowed or overflowed"));
    }

    let lhs = linear_combination_csr(1.0, mass, beta_dt2, stiffness)?;
    let chol_lhs = factorize_dirichlet_system(&lhs, boundary_dofs)?;
    let mut prescribed = vec![None; n];
    let mut u_tilde = vec![0.0; n];
    let mut v_tilde = vec![0.0; n];

    for step in 0..n_steps {
        let t_next = t0 + ((step + 1) as f64) * dt;
        for i in 0..n {
            u_tilde[i] = u[i] + dt * v[i] + half_dt2 * one_minus_two_beta * a[i];
            v_tilde[i] = v[i] + one_minus_gamma_dt * a[i];
        }
        validate_vec(&u_tilde, n, "Newmark displacement predictor")?;
        validate_vec(&v_tilde, n, "Newmark velocity predictor")?;

        let m_u_tilde = mass.mul(&u_tilde)?;
        let f_next = rhs_fn(t_next)?;
        validate_vec(&f_next, n, "Newmark load")?;

        let mut rhs = Vec::with_capacity(n);
        for i in 0..n {
            rhs.push(m_u_tilde[i] + beta_dt2 * f_next[i]);
        }
        evaluate_boundary_prescribed(boundary_dofs, t_next, &mut dirichlet_fn, &mut prescribed)?;
        let rhs_d = apply_dirichlet_rhs(&lhs, &rhs, &prescribed)?;
        let u_next = chol_lhs.solve(&rhs_d)?;

        let mut a_next = Vec::with_capacity(n);
        let mut v_next = Vec::with_capacity(n);
        for i in 0..n {
            let ai = (u_next[i] - u_tilde[i]) / beta_dt2;
            let vi = v_tilde[i] + gamma_dt * ai;
            if !ai.is_finite() || !vi.is_finite() {
                return Err(error("Newmark update produced nonfinite value"));
            }
            a_next.push(ai);
            v_next.push(vi);
        }

        u = u_next;
        v = v_next;
        a = a_next;
    }

    Ok(NewmarkState { u, v, a })
}

/// Compute discrete mechanical wave energy `0.5 * (v^T M v + u^T A u)`.
pub fn wave_energy(mass: &CsrMatrix, stiffness: &CsrMatrix, u: &[f64], v: &[f64]) -> Result<f64> {
    if mass.rows() == 0
        || mass.rows() != mass.cols()
        || stiffness.rows() != stiffness.cols()
        || mass.rows() != stiffness.rows()
    {
        return Err(error(
            "wave_energy requires non-empty square matrices of matching dimensions",
        ));
    }
    let n = mass.rows();
    validate_vec(u, n, "displacement")?;
    validate_vec(v, n, "velocity")?;

    let mv = mass.mul(v)?;
    let au = stiffness.mul(u)?;
    let kinetic = dot(v, &mv);
    let potential = dot(u, &au);
    let energy = 0.5 * (kinetic + potential);
    if !energy.is_finite() {
        return Err(error("nonfinite discrete wave energy"));
    }
    Ok(energy)
}
