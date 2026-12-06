//! Non-symmetric Krylov solvers (BiCGSTAB, restarted GMRES) and 2D Taylor-Hood
//! (`Q2`-`Q1`) Stokes assembly and error evaluation on conforming `QuadMesh` grids.
//!
//! All Krylov solvers, saddle-point assemblers, boundary/pin enforcement, and
//! error norms are implemented from first principles under ADR-0002 with zero
//! external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point2;
use crate::fe_system::VectorQuadDofHandler;
use crate::grid::CellId;
use crate::high_order::{gauss_legendre_1d, FeQ2d, QuadDofHandler};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::{BilinearMap, MappedPoint, QuadMesh};
use crate::{error, Error, Result};

/// Stopping options for non-symmetric Krylov solvers:
/// `||b - Ax|| <= max(absolute_tolerance, relative_tolerance * ||b||)`.
#[derive(Debug, Clone, Copy)]
pub struct KrylovOptions {
    pub max_iterations: usize,
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
}

impl Default for KrylovOptions {
    fn default() -> Self {
        Self {
            max_iterations: 10000,
            relative_tolerance: 1e-10,
            absolute_tolerance: 1e-12,
        }
    }
}

/// Successful Krylov solver diagnostics; `residual_norm` is recalculated from `b - Ax`.
#[derive(Debug, Clone, Copy)]
pub struct KrylovReport {
    pub iterations: usize,
    pub residual_norm: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn true_residual(a: &CsrMatrix, rhs: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let ax = a.mul(x)?;
    let r: Vec<f64> = rhs.iter().zip(ax.iter()).map(|(bi, ai)| bi - ai).collect();
    if r.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite Krylov residual"));
    }
    Ok(r)
}

fn validate_krylov_inputs(
    a: &CsrMatrix,
    rhs: &[f64],
    options: KrylovOptions,
) -> Result<(f64, f64)> {
    if a.rows() != a.cols() {
        return Err(error("Krylov matrix must be square"));
    }
    if a.rows() != rhs.len() {
        return Err(error("Krylov matrix/RHS dimension mismatch"));
    }
    if rhs.iter().any(|v| !v.is_finite())
        || !options.relative_tolerance.is_finite()
        || !options.absolute_tolerance.is_finite()
        || options.relative_tolerance < 0.0
        || options.absolute_tolerance < 0.0
    {
        return Err(error("invalid Krylov input or tolerance"));
    }
    let b_norm = norm(rhs);
    if !b_norm.is_finite() {
        return Err(error("nonfinite Krylov right hand side norm"));
    }
    let threshold = options
        .absolute_tolerance
        .max(options.relative_tolerance * b_norm);
    if !threshold.is_finite() {
        return Err(error("nonfinite Krylov stopping threshold"));
    }
    Ok((b_norm, threshold))
}

/// Solve a square, generally non-symmetric linear system `Ax = rhs` from zero
/// using unpreconditioned BiCGSTAB.
///
/// Validates dimensions and finiteness up front, checks the true residual
/// `||b - Ax||` before accepting convergence, and reports numerical breakdown
/// or non-convergence explicitly.
pub fn bicgstab(
    a: &CsrMatrix,
    rhs: &[f64],
    options: KrylovOptions,
) -> Result<(Vec<f64>, KrylovReport)> {
    let (b_norm, threshold) = validate_krylov_inputs(a, rhs, options)?;
    let n = rhs.len();
    let mut x = vec![0.0; n];
    if b_norm <= threshold {
        return Ok((
            x,
            KrylovReport {
                iterations: 0,
                residual_norm: b_norm,
            },
        ));
    }

    let mut r = rhs.to_vec();
    let mut r_hat = r.clone();
    let mut p = vec![0.0; n];
    let mut v = Vec::new();
    let mut s = vec![0.0; n];
    let mut rho_prev = 1.0;
    let mut alpha = 1.0;
    let mut omega = 1.0;
    let mut fresh_start = true;

    for iteration in 1..=options.max_iterations {
        let rho = dot(&r_hat, &r);
        if !rho.is_finite() || rho == 0.0 {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite rho"));
        }
        if fresh_start {
            p.copy_from_slice(&r);
            fresh_start = false;
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            if !beta.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite beta"));
            }
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
            if p.iter().any(|val| !val.is_finite()) {
                return Err(error("BiCGSTAB breakdown: nonfinite search direction"));
            }
        }

        v = a.mul(&p)?;
        let rv = dot(&r_hat, &v);
        if !rv.is_finite() || rv == 0.0 {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite r_hat^T A p"));
        }
        alpha = rho / rv;
        if !alpha.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite alpha"));
        }
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        let s_norm = norm(&s);
        if !s_norm.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite half-step residual"));
        }

        if s_norm <= threshold {
            let mut x_cand = x.clone();
            for i in 0..n {
                x_cand[i] += alpha * p[i];
            }
            if x_cand.iter().any(|val| !val.is_finite()) {
                return Err(error("BiCGSTAB breakdown: nonfinite half-step iterate"));
            }
            let true_r = true_residual(a, rhs, &x_cand)?;
            let actual = norm(&true_r);
            if !actual.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite true residual"));
            }
            if actual <= threshold {
                return Ok((
                    x_cand,
                    KrylovReport {
                        iterations: iteration,
                        residual_norm: actual,
                    },
                ));
            }
            // Restart from the true residual if recurrence roundoff made s optimistic.
            x = x_cand;
            r = true_r;
            r_hat.copy_from_slice(&r);
            fresh_start = true;
            rho_prev = rho;
            continue;
        }

        let t = a.mul(&s)?;
        let tt = dot(&t, &t);
        let ts = dot(&t, &s);
        if !tt.is_finite() || !ts.is_finite() || tt == 0.0 {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite t^T t"));
        }
        omega = ts / tt;
        if !omega.is_finite() || omega == 0.0 {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite omega"));
        }
        for i in 0..n {
            x[i] += alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
        }
        if x.iter().any(|val| !val.is_finite()) {
            return Err(error("BiCGSTAB breakdown: nonfinite solution iterate"));
        }
        let r_norm = norm(&r);
        if !r_norm.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite residual"));
        }
        if r_norm <= threshold {
            let true_r = true_residual(a, rhs, &x)?;
            let actual = norm(&true_r);
            if !actual.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite true residual"));
            }
            if actual <= threshold {
                return Ok((
                    x,
                    KrylovReport {
                        iterations: iteration,
                        residual_norm: actual,
                    },
                ));
            }
            r = true_r;
            r_hat.copy_from_slice(&r);
            fresh_start = true;
        }
        rho_prev = rho;
    }

    let residual = norm(&true_residual(a, rhs, &x)?);
    Err(Error(format!(
        "BiCGSTAB did not converge after {} iterations (residual {})",
        options.max_iterations, residual
    )))
}

fn solve_gmres_least_squares(
    h_cols: &[Vec<f64>],
    g: &[f64],
    v: &[Vec<f64>],
    x: &[f64],
    k: usize,
) -> Result<Vec<f64>> {
    let mut y = vec![0.0; k];
    for row in (0..k).rev() {
        let mut sum = g[row];
        for col in (row + 1)..k {
            sum -= h_cols[col][row] * y[col];
        }
        let diag = h_cols[row][row];
        if !diag.is_finite() || diag == 0.0 {
            return Err(error("GMRES breakdown: singular upper-triangular factor"));
        }
        let val = sum / diag;
        if !val.is_finite() {
            return Err(error("GMRES breakdown: nonfinite least-squares weight"));
        }
        y[row] = val;
    }

    let mut x_cand = x.to_vec();
    for col in 0..k {
        let y_col = y[col];
        for (xi, &vi) in x_cand.iter_mut().zip(v[col].iter()) {
            *xi += y_col * vi;
        }
    }
    if x_cand.iter().any(|val| !val.is_finite()) {
        return Err(error("GMRES breakdown: nonfinite solution iterate"));
    }
    Ok(x_cand)
}

/// Solve a square, generally non-symmetric or indefinite linear system
/// `Ax = rhs` from zero using restarted GMRES(`restart`).
///
/// Uses Modified Gram-Schmidt Arnoldi (with selective DGKS reorthogonalization),
/// Givens rotations for the upper-Hessenberg least-squares problem, and
/// upper-triangular back-substitution.
pub fn gmres(
    a: &CsrMatrix,
    rhs: &[f64],
    restart: usize,
    options: KrylovOptions,
) -> Result<(Vec<f64>, KrylovReport)> {
    if restart == 0 {
        return Err(error("GMRES restart must be at least 1"));
    }
    let (b_norm, threshold) = validate_krylov_inputs(a, rhs, options)?;
    let n = rhs.len();
    let mut x = vec![0.0; n];
    if b_norm <= threshold {
        return Ok((
            x,
            KrylovReport {
                iterations: 0,
                residual_norm: b_norm,
            },
        ));
    }

    let m = restart.min(n);
    let mut total_iters = 0usize;

    while total_iters < options.max_iterations {
        let r = if total_iters == 0 {
            rhs.to_vec()
        } else {
            true_residual(a, rhs, &x)?
        };
        let beta = norm(&r);
        if !beta.is_finite() {
            return Err(error("GMRES breakdown: nonfinite cycle residual"));
        }
        if beta <= threshold {
            return Ok((
                x,
                KrylovReport {
                    iterations: total_iters,
                    residual_norm: beta,
                },
            ));
        }

        let k_max = m.min(options.max_iterations - total_iters);
        let mut v: Vec<Vec<f64>> = Vec::with_capacity(k_max + 1);
        let v0: Vec<f64> = r.iter().map(|&ri| ri / beta).collect();
        if v0.iter().any(|val| !val.is_finite()) {
            return Err(error("GMRES breakdown: nonfinite initial Arnoldi vector"));
        }
        v.push(v0);

        let mut h_cols: Vec<Vec<f64>> = Vec::with_capacity(k_max);
        let mut cs: Vec<f64> = Vec::with_capacity(k_max);
        let mut sn: Vec<f64> = Vec::with_capacity(k_max);
        let mut g = vec![0.0; k_max + 1];
        g[0] = beta;

        for j in 0..k_max {
            total_iters += 1;
            let mut w = a.mul(&v[j])?;
            let w_norm_before = norm(&w);
            if !w_norm_before.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi product"));
            }

            let mut h_col = vec![0.0; j + 2];
            for i in 0..=j {
                let hij = dot(&w, &v[i]);
                if !hij.is_finite() {
                    return Err(error("GMRES breakdown: nonfinite Arnoldi projection"));
                }
                h_col[i] = hij;
                for (wi, &vi) in w.iter_mut().zip(v[i].iter()) {
                    *wi -= hij * vi;
                }
            }
            let h_est = norm(&w);
            if !h_est.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi residual"));
            }
            // Selective DGKS reorthogonalization preserves Arnoldi orthogonality on
            // indefinite or ill-conditioned saddle-point systems.
            if h_est < 0.7 * w_norm_before {
                for i in 0..=j {
                    let corr = dot(&w, &v[i]);
                    if !corr.is_finite() {
                        return Err(error("GMRES breakdown: nonfinite reorthogonalization"));
                    }
                    h_col[i] += corr;
                    for (wi, &vi) in w.iter_mut().zip(v[i].iter()) {
                        *wi -= corr * vi;
                    }
                }
            }

            let h_next = norm(&w);
            if !h_next.is_finite() {
                return Err(error("GMRES breakdown: nonfinite Arnoldi subdiagonal"));
            }
            h_col[j + 1] = h_next;
            if h_next > 0.0 {
                let v_next: Vec<f64> = w.iter().map(|&wi| wi / h_next).collect();
                if v_next.iter().any(|val| !val.is_finite()) {
                    return Err(error("GMRES breakdown: nonfinite Arnoldi basis vector"));
                }
                v.push(v_next);
            }

            for i in 0..j {
                let tmp = cs[i] * h_col[i] + sn[i] * h_col[i + 1];
                h_col[i + 1] = -sn[i] * h_col[i] + cs[i] * h_col[i + 1];
                h_col[i] = tmp;
            }

            let r_givens = h_col[j].hypot(h_col[j + 1]);
            if !r_givens.is_finite() || r_givens == 0.0 {
                return Err(error("GMRES breakdown: singular Hessenberg block"));
            }
            let c = h_col[j] / r_givens;
            let s = h_col[j + 1] / r_givens;
            h_col[j] = r_givens;
            h_col[j + 1] = 0.0;
            cs.push(c);
            sn.push(s);

            let gj = g[j];
            g[j] = c * gj;
            g[j + 1] = -s * gj;
            h_cols.push(h_col);

            let est_res = g[j + 1].abs();
            let hit_tol = est_res <= threshold;
            let hit_happy = h_next == 0.0;
            let end_of_cycle = j + 1 == k_max;

            if hit_tol || hit_happy || end_of_cycle {
                let x_cand = solve_gmres_least_squares(&h_cols, &g, &v, &x, j + 1)?;
                let actual = norm(&true_residual(a, rhs, &x_cand)?);
                if !actual.is_finite() {
                    return Err(error("GMRES breakdown: nonfinite true residual"));
                }
                if actual <= threshold {
                    return Ok((
                        x_cand,
                        KrylovReport {
                            iterations: total_iters,
                            residual_norm: actual,
                        },
                    ));
                }
                x = x_cand;
                break;
            }
        }
    }

    let residual = norm(&true_residual(a, rhs, &x)?);
    Err(Error(format!(
        "GMRES did not converge after {} iterations (residual {})",
        options.max_iterations, residual
    )))
}

/// Global DoF handler for 2D Taylor-Hood (`Q2` velocity / `Q1` pressure) Stokes
/// on a conforming `QuadMesh`.
///
/// Velocity DoFs occupy `0..n_u` (interleaved `Q2` with 2 components) and
/// pressure DoFs occupy `n_u..n_u + n_p` (scalar `Q1`).
#[derive(Debug, Clone)]
pub struct StokesDofHandler {
    velocity: VectorQuadDofHandler,
    pressure: QuadDofHandler,
    total_dofs: usize,
    n_cells: usize,
    n_vertices: usize,
}

impl StokesDofHandler {
    /// Construct a Taylor-Hood `Q2`-`Q1` DoF handler on `mesh`.
    pub fn new(mesh: &QuadMesh) -> Result<Self> {
        let velocity = VectorQuadDofHandler::new(mesh, 2, 2)?;
        let pressure = QuadDofHandler::new(mesh, 1)?;
        let total_dofs = velocity
            .dof_count()
            .checked_add(pressure.dof_count())
            .ok_or_else(|| error("Stokes total DoF count overflow"))?;
        Ok(Self {
            velocity,
            pressure,
            total_dofs,
            n_cells: mesh.cells().len(),
            n_vertices: mesh.vertices().len(),
        })
    }

    /// Vector `Q2` velocity DoF handler (`0..n_velocity_dofs()`).
    pub fn velocity_dofs(&self) -> &VectorQuadDofHandler {
        &self.velocity
    }

    /// Scalar `Q1` pressure DoF handler (offset by `n_velocity_dofs()`).
    pub fn pressure_dofs(&self) -> &QuadDofHandler {
        &self.pressure
    }

    /// Total number of velocity DoFs `n_u`.
    pub fn n_velocity_dofs(&self) -> usize {
        self.velocity.dof_count()
    }

    /// Total number of pressure DoFs `n_p`.
    pub fn n_pressure_dofs(&self) -> usize {
        self.pressure.dof_count()
    }

    /// Combined global DoF count `n_u + n_p`.
    pub fn total_dofs(&self) -> usize {
        self.total_dofs
    }

    fn validate_mesh(&self, mesh: &QuadMesh) -> Result<()> {
        if mesh.cells().len() != self.n_cells
            || mesh.vertices().len() != self.n_vertices
            || &self.pressure.dof_points()[..self.n_vertices] != mesh.vertices()
            || &self.velocity.scalar_dofs().dof_points()[..self.n_vertices] != mesh.vertices()
        {
            return Err(error("mesh does not match StokesDofHandler"));
        }
        for (c_idx, cell) in mesh.cells().iter().enumerate() {
            let p_cell = self.pressure.cell_dofs(c_idx)?;
            if p_cell.len() != 4
                || p_cell[0] != cell[0].0
                || p_cell[1] != cell[1].0
                || p_cell[3] != cell[2].0
                || p_cell[2] != cell[3].0
            {
                return Err(error("mesh topology does not match StokesDofHandler"));
            }
        }
        Ok(())
    }
}

struct StokesQuadPoint {
    ref_pt: Point2,
    weight: f64,
    u_values: Vec<f64>,
    u_rgrads: Vec<[f64; 2]>,
    p_values: Vec<f64>,
}

fn build_stokes_quadrature_table(
    fe_u: &FeQ2d,
    fe_p: &FeQ2d,
    q_order_1d: usize,
) -> Result<Vec<StokesQuadPoint>> {
    let q1d = gauss_legendre_1d(q_order_1d)?;
    let n_pts = q1d
        .len()
        .checked_mul(q1d.len())
        .ok_or_else(|| error("quadrature point count overflow"))?;
    let mut table = Vec::with_capacity(n_pts);
    for qy in &q1d {
        for qx in &q1d {
            let ref_pt = Point2::new(qx.point, qy.point)?;
            let weight = qx.weight * qy.weight;
            table.push(StokesQuadPoint {
                ref_pt,
                weight,
                u_values: fe_u.shape_values(ref_pt),
                u_rgrads: fe_u.reference_gradients(ref_pt),
                p_values: fe_p.shape_values(ref_pt),
            });
        }
    }
    Ok(table)
}

fn map_reference_gradients(
    mapped: &MappedPoint,
    rgrads: &[[f64; 2]],
    out: &mut [[f64; 2]],
) -> Result<()> {
    let grad_xi = [
        mapped.gradients[1][0] + mapped.gradients[2][0],
        mapped.gradients[1][1] + mapped.gradients[2][1],
    ];
    let grad_eta = [
        mapped.gradients[2][0] + mapped.gradients[3][0],
        mapped.gradients[2][1] + mapped.gradients[3][1],
    ];
    for (dst, g) in out.iter_mut().zip(rgrads.iter()) {
        let gx = g[0] * grad_xi[0] + g[1] * grad_eta[0];
        let gy = g[0] * grad_xi[1] + g[1] * grad_eta[1];
        if !gx.is_finite() || !gy.is_finite() {
            return Err(error("nonfinite physical shape gradient"));
        }
        *dst = [gx, gy];
    }
    Ok(())
}

/// Assemble the 2D Taylor-Hood (`Q2`-`Q1`) Stokes saddle-point system
/// `int_Omega nu grad(u) : grad(v) dx - int_Omega p div(v) dx - int_Omega q div(u) dx = int_Omega f . v dx`
/// on `mesh` using `3x3` Gauss-Legendre quadrature.
pub fn assemble_stokes_2d<F: Fn(Point2) -> [f64; 2]>(
    mesh: &QuadMesh,
    dofs: &StokesDofHandler,
    viscosity: f64,
    body_force: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    dofs.validate_mesh(mesh)?;
    if !viscosity.is_finite() || viscosity <= 0.0 {
        return Err(error("Stokes viscosity must be finite and positive"));
    }

    let fe_u = dofs.velocity_dofs().scalar_dofs().fe();
    let fe_p = dofs.pressure_dofs().fe();
    let qtable = build_stokes_quadrature_table(fe_u, fe_p, 3)?;

    let nd_u_scalar = fe_u.dof_count();
    let nd_u = nd_u_scalar
        .checked_mul(2)
        .ok_or_else(|| error("local velocity DoF count overflow"))?;
    let nd_p = fe_p.dof_count();
    let kuu_len = nd_u_scalar
        .checked_mul(nd_u_scalar)
        .ok_or_else(|| error("local velocity matrix size overflow"))?;
    let bup_len = nd_u
        .checked_mul(nd_p)
        .ok_or_else(|| error("local velocity-pressure matrix size overflow"))?;

    let n_u = dofs.n_velocity_dofs();
    let total = dofs.total_dofs();
    let mut coo = CooBuilder::new(total, total);
    let mut rhs = vec![0.0; total];
    let mut k_scalar_uu = vec![0.0; kuu_len];
    let mut b_up = vec![0.0; bup_len];
    let mut f_local = vec![0.0; nd_u];
    let mut u_pgrads = vec![[0.0; 2]; nd_u_scalar];

    for c_idx in 0..mesh.cells().len() {
        let map = BilinearMap::new(mesh.cell_points(CellId(c_idx))?)?;
        let u_dofs = dofs.velocity_dofs().cell_dofs(c_idx)?;
        let p_dofs = dofs.pressure_dofs().cell_dofs(c_idx)?;

        k_scalar_uu.fill(0.0);
        b_up.fill(0.0);
        f_local.fill(0.0);

        for q in &qtable {
            let mapped = map.evaluate(q.ref_pt)?;
            let jxw = mapped.determinant * q.weight;
            if !jxw.is_finite() || jxw <= 0.0 {
                return Err(error("invalid quadrature weight"));
            }
            let f_val = body_force(mapped.point);
            if !f_val[0].is_finite() || !f_val[1].is_finite() {
                return Err(error("body force returned a nonfinite value"));
            }
            map_reference_gradients(&mapped, &q.u_rgrads, &mut u_pgrads)?;

            for i in 0..nd_u_scalar {
                let row0 = 2 * i;
                let row1 = row0 + 1;
                f_local[row0] += f_val[0] * q.u_values[i] * jxw;
                f_local[row1] += f_val[1] * q.u_values[i] * jxw;

                let [gix, giy] = u_pgrads[i];
                for j in i..nd_u_scalar {
                    let [gjx, gjy] = u_pgrads[j];
                    k_scalar_uu[i * nd_u_scalar + j] += viscosity * (gix * gjx + giy * gjy) * jxw;
                }
                for kp in 0..nd_p {
                    let pk = q.p_values[kp];
                    b_up[row0 * nd_p + kp] -= pk * gix * jxw;
                    b_up[row1 * nd_p + kp] -= pk * giy * jxw;
                }
            }
        }

        for i in 0..nd_u_scalar {
            for j in (i + 1)..nd_u_scalar {
                k_scalar_uu[j * nd_u_scalar + i] = k_scalar_uu[i * nd_u_scalar + j];
            }
        }

        for i in 0..nd_u_scalar {
            let r0 = u_dofs[2 * i];
            let r1 = u_dofs[2 * i + 1];
            rhs[r0] += f_local[2 * i];
            rhs[r1] += f_local[2 * i + 1];
            if !rhs[r0].is_finite() || !rhs[r1].is_finite() {
                return Err(error("nonfinite assembled right hand side"));
            }
            for j in 0..nd_u_scalar {
                let val = k_scalar_uu[i * nd_u_scalar + j];
                coo.add(r0, u_dofs[2 * j], val)?;
                coo.add(r1, u_dofs[2 * j + 1], val)?;
            }
            for kp in 0..nd_p {
                let pg = n_u + p_dofs[kp];
                let bx = b_up[(2 * i) * nd_p + kp];
                let by = b_up[(2 * i + 1) * nd_p + kp];
                coo.add(r0, pg, bx)?;
                coo.add(pg, r0, bx)?;
                coo.add(r1, pg, by)?;
                coo.add(pg, r1, by)?;
            }
        }
    }

    Ok((coo.into_csr()?, rhs))
}

/// Apply Dirichlet boundary conditions on all velocity boundary DoFs and pin
/// pressure DoF `0` (`global index n_velocity_dofs()`) to `pressure_pin_value`
/// so the saddle-point Stokes matrix is nonsingular.
pub fn apply_stokes_dirichlet<U: Fn(Point2) -> [f64; 2]>(
    a: &CsrMatrix,
    rhs: &[f64],
    dofs: &StokesDofHandler,
    velocity_bc: U,
    pressure_pin_value: f64,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let total = dofs.total_dofs();
    if a.rows() != total || a.cols() != total || rhs.len() != total {
        return Err(error("Stokes Dirichlet dimension mismatch"));
    }
    if !pressure_pin_value.is_finite() {
        return Err(error("pressure pin value must be finite"));
    }
    if dofs.n_pressure_dofs() == 0 {
        return Err(error("Stokes system must have at least one pressure DoF"));
    }

    let vel_dofs = dofs.velocity_dofs();
    let scalar_pts = vel_dofs.scalar_dofs().dof_points();
    let n_comp = vel_dofs.n_components();
    let boundary_count = vel_dofs.scalar_dofs().boundary_dofs().len() * n_comp;
    let mut constraints = Vec::with_capacity(boundary_count + 1);

    for (gdof, comp) in vel_dofs.all_boundary_dofs() {
        let pt = scalar_pts[gdof / n_comp];
        let val = velocity_bc(pt)[comp];
        if !val.is_finite() {
            return Err(error(
                "velocity boundary condition returned a nonfinite value",
            ));
        }
        constraints.push((gdof, val));
    }
    constraints.push((dofs.n_velocity_dofs(), pressure_pin_value));

    a.with_dirichlet(rhs, &constraints)
}

/// Compute `(velocity_l2, velocity_h1_seminorm, pressure_l2)` errors for a 2D
/// Taylor-Hood Stokes solution `[u_dofs..., p_dofs...]`, where `exact_grad_u(p)[c]`
/// is `grad(u_c)(p)`.
pub fn stokes_2d_errors<U, GU, P>(
    mesh: &QuadMesh,
    dofs: &StokesDofHandler,
    solution: &[f64],
    exact_u: U,
    exact_grad_u: GU,
    exact_p: P,
) -> Result<(f64, f64, f64)>
where
    U: Fn(Point2) -> [f64; 2],
    GU: Fn(Point2) -> [[f64; 2]; 2],
    P: Fn(Point2) -> f64,
{
    dofs.validate_mesh(mesh)?;
    if solution.len() != dofs.total_dofs() || solution.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid Stokes solution vector"));
    }

    let fe_u = dofs.velocity_dofs().scalar_dofs().fe();
    let fe_p = dofs.pressure_dofs().fe();
    let qtable = build_stokes_quadrature_table(fe_u, fe_p, fe_u.degree() + 2)?;
    let nd_u_scalar = fe_u.dof_count();
    let nd_p = fe_p.dof_count();
    let n_u = dofs.n_velocity_dofs();
    let mut u_pgrads = vec![[0.0; 2]; nd_u_scalar];

    let mut vel_l2_sq = 0.0;
    let mut vel_h1_sq = 0.0;
    let mut pres_l2_sq = 0.0;

    for c_idx in 0..mesh.cells().len() {
        let map = BilinearMap::new(mesh.cell_points(CellId(c_idx))?)?;
        let u_dofs = dofs.velocity_dofs().cell_dofs(c_idx)?;
        let p_dofs = dofs.pressure_dofs().cell_dofs(c_idx)?;

        for q in &qtable {
            let mapped = map.evaluate(q.ref_pt)?;
            let jxw = mapped.determinant * q.weight;
            if !jxw.is_finite() || jxw <= 0.0 {
                return Err(error("invalid quadrature weight"));
            }
            map_reference_gradients(&mapped, &q.u_rgrads, &mut u_pgrads)?;

            let mut uh = [0.0; 2];
            let mut gh = [[0.0; 2]; 2];
            for i in 0..nd_u_scalar {
                let u0 = solution[u_dofs[2 * i]];
                let u1 = solution[u_dofs[2 * i + 1]];
                let val = q.u_values[i];
                let [gx, gy] = u_pgrads[i];
                uh[0] += u0 * val;
                uh[1] += u1 * val;
                gh[0][0] += u0 * gx;
                gh[0][1] += u0 * gy;
                gh[1][0] += u1 * gx;
                gh[1][1] += u1 * gy;
            }

            let mut ph = 0.0;
            for kp in 0..nd_p {
                ph += solution[n_u + p_dofs[kp]] * q.p_values[kp];
            }

            let eu = exact_u(mapped.point);
            let egu = exact_grad_u(mapped.point);
            let ep = exact_p(mapped.point);
            if !eu[0].is_finite()
                || !eu[1].is_finite()
                || egu.iter().flatten().any(|v| !v.is_finite())
                || !ep.is_finite()
            {
                return Err(error("exact Stokes solution returned a nonfinite value"));
            }

            let du0 = uh[0] - eu[0];
            let du1 = uh[1] - eu[1];
            let dg00 = gh[0][0] - egu[0][0];
            let dg01 = gh[0][1] - egu[0][1];
            let dg10 = gh[1][0] - egu[1][0];
            let dg11 = gh[1][1] - egu[1][1];
            let dp = ph - ep;

            vel_l2_sq += (du0 * du0 + du1 * du1) * jxw;
            vel_h1_sq += (dg00 * dg00 + dg01 * dg01 + dg10 * dg10 + dg11 * dg11) * jxw;
            pres_l2_sq += dp * dp * jxw;
        }
    }

    if !vel_l2_sq.is_finite() || !vel_h1_sq.is_finite() || !pres_l2_sq.is_finite() {
        return Err(error("nonfinite integrated Stokes error"));
    }
    Ok((vel_l2_sq.sqrt(), vel_h1_sq.sqrt(), pres_l2_sq.sqrt()))
}
