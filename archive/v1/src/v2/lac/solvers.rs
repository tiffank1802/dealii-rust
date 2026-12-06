#![forbid(unsafe_code)]

use super::operators::{LinearOperator, Preconditioner};
use super::vector::VectorSpace;
use crate::v2::base::Scalar;
use crate::{Error, Result, error};

/// Stopping control parameters for generic iterative linear solvers over `T`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverControl<T = f64> {
    /// Maximum number of solver iterations permitted.
    pub max_iters: usize,
    /// Target Euclidean residual norm `||b - A x||_2 <= tol`.
    pub tol: T,
}

impl<T: Scalar> Default for SolverControl<T> {
    fn default() -> Self {
        Self {
            max_iters: 1000,
            tol: T::from_f64(1e-10),
        }
    }
}

/// Convergence diagnostics returned by a generic iterative linear solver over `T`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverResult<T = f64> {
    /// Number of iterations performed.
    pub iterations: usize,
    /// True residual norm `||b - A x||_2` at termination.
    pub residual_norm: T,
}

fn validate_solver_inputs<V, A, T>(
    a: &A,
    b: &V,
    x: &V,
    control: SolverControl<T>,
) -> Result<()>
where
    T: Scalar,
    V: VectorSpace<T>,
    A: LinearOperator<V, T>,
{
    if control.max_iters == 0 {
        return Err(error("solver max_iters must be at least 1"));
    }
    if !T::is_finite(control.tol) || control.tol <= T::zero() {
        return Err(error("solver tolerance must be finite and positive"));
    }
    let n = a.dim();
    if b.len() != n || x.len() != n {
        return Err(error("solver operator/vector dimension mismatch"));
    }
    if !b.is_finite() || !x.is_finite() {
        return Err(error("solver input vectors must be finite"));
    }
    Ok(())
}

fn compute_true_residual<V, A, T>(
    a: &A,
    b: &V,
    x: &V,
    ax_buf: &mut V,
) -> Result<V>
where
    T: Scalar,
    V: VectorSpace<T>,
    A: LinearOperator<V, T>,
{
    a.vmult(ax_buf, x)?;
    let mut r = b.clone();
    r.axpy(-T::one(), ax_buf);
    if !r.is_finite() {
        return Err(error("nonfinite true residual"));
    }
    Ok(r)
}

/// Solve `A x = b` for a symmetric positive definite linear operator `A` using
/// preconditioned Conjugate Gradients (PCG), starting from initial guess `x`.
pub fn solve_cg<V, A, P, T>(
    a: &A,
    b: &V,
    x: &mut V,
    precond: &P,
    control: SolverControl<T>,
) -> Result<SolverResult<T>>
where
    T: Scalar,
    V: VectorSpace<T>,
    A: LinearOperator<V, T>,
    P: Preconditioner<V, T>,
{
    validate_solver_inputs(a, b, x, control)?;

    let mut ap = b.zero_like();
    let mut r = compute_true_residual(a, b, x, &mut ap)?;
    let init_norm = r.norm2();
    if !T::is_finite(init_norm) {
        return Err(error("nonfinite initial CG residual norm"));
    }
    if init_norm <= control.tol {
        return Ok(SolverResult {
            iterations: 0,
            residual_norm: init_norm,
        });
    }

    let mut z = b.zero_like();
    precond.apply(&mut z, &r)?;
    if !z.is_finite() {
        return Err(error("CG breakdown: nonfinite preconditioned residual"));
    }
    let mut rho = r.dot(&z);
    if !T::is_finite(rho) || rho <= T::zero() {
        return Err(error(
            "CG breakdown: nonpositive or nonfinite preconditioned residual",
        ));
    }
    let mut p = z.clone();

    for iteration in 1..=control.max_iters {
        a.vmult(&mut ap, &p)?;
        let curvature = p.dot(&ap);
        if !T::is_finite(curvature) || curvature <= T::zero() {
            return Err(error("CG breakdown: nonpositive or nonfinite curvature"));
        }
        let alpha = rho / curvature;
        if !T::is_finite(alpha) {
            return Err(error("CG breakdown: nonfinite step length"));
        }

        x.axpy(alpha, &p);
        r.axpy(-alpha, &ap);
        if !x.is_finite() || !r.is_finite() {
            return Err(error("CG breakdown: nonfinite iterate or residual"));
        }

        let r_norm = r.norm2();
        if !T::is_finite(r_norm) {
            return Err(error("CG breakdown: nonfinite residual norm"));
        }

        if r_norm <= control.tol {
            let true_r = compute_true_residual(a, b, x, &mut ap)?;
            let actual = true_r.norm2();
            if !T::is_finite(actual) {
                return Err(error("CG breakdown: nonfinite true residual norm"));
            }
            if actual <= control.tol {
                return Ok(SolverResult {
                    iterations: iteration,
                    residual_norm: actual,
                });
            }
            if iteration == control.max_iters {
                return Err(Error(format!(
                    "CG did not converge after {} iterations (residual {})",
                    control.max_iters,
                    actual.to_f64()
                )));
            }
            // Refresh recurrence from the true residual if roundoff caused drift.
            r = true_r;
            precond.apply(&mut z, &r)?;
            if !z.is_finite() {
                return Err(error("CG breakdown: nonfinite preconditioned residual"));
            }
            let fresh_rho = r.dot(&z);
            if !T::is_finite(fresh_rho) || fresh_rho <= T::zero() {
                return Err(error(
                    "CG breakdown: nonpositive or nonfinite preconditioned residual",
                ));
            }
            rho = fresh_rho;
            p.clone_from(&z);
            continue;
        }

        if iteration == control.max_iters {
            break;
        }

        precond.apply(&mut z, &r)?;
        if !z.is_finite() {
            return Err(error("CG breakdown: nonfinite preconditioned residual"));
        }
        let rho_next = r.dot(&z);
        if !T::is_finite(rho_next) || rho_next <= T::zero() {
            return Err(error(
                "CG breakdown: nonpositive or nonfinite preconditioned residual",
            ));
        }
        let beta = rho_next / rho;
        if !T::is_finite(beta) {
            return Err(error("CG breakdown: nonfinite beta"));
        }
        p.scale(beta);
        p.axpy(T::one(), &z);
        if !p.is_finite() {
            return Err(error("CG breakdown: nonfinite search direction"));
        }
        rho = rho_next;
    }

    let true_r = compute_true_residual(a, b, x, &mut ap)?;
    let actual = true_r.norm2();
    Err(Error(format!(
        "CG did not converge after {} iterations (residual {})",
        control.max_iters,
        actual.to_f64()
    )))
}

fn update_gmres_solution<V, T>(
    h_cols: &[Vec<T>],
    g: &[T],
    z_vecs: &[V],
    x: &V,
    k: usize,
) -> Result<V>
where
    T: Scalar,
    V: VectorSpace<T>,
{
    let mut y = vec![T::zero(); k];
    for row in (0..k).rev() {
        let mut sum = g[row];
        for col in (row + 1)..k {
            sum -= h_cols[col][row] * y[col];
        }
        let diag = h_cols[row][row];
        if !T::is_finite(diag) || diag == T::zero() {
            return Err(error("GMRES breakdown: singular upper-triangular factor"));
        }
        let val = sum / diag;
        if !T::is_finite(val) {
            return Err(error("GMRES breakdown: nonfinite least-squares weight"));
        }
        y[row] = val;
    }

    let mut x_cand = x.clone();
    for (col, &y_col) in y.iter().enumerate() {
        x_cand.axpy(y_col, &z_vecs[col]);
    }
    if !x_cand.is_finite() {
        return Err(error("GMRES breakdown: nonfinite solution iterate"));
    }
    Ok(x_cand)
}

/// Solve `A x = b` using right-preconditioned restarted GMRES(`restart`)
/// with Modified Gram-Schmidt orthogonalization (with selective DGKS
/// reorthogonalization) and Givens rotations, starting from initial guess `x`.
pub fn solve_gmres<V, A, P, T>(
    a: &A,
    b: &V,
    x: &mut V,
    precond: &P,
    restart: usize,
    control: SolverControl<T>,
) -> Result<SolverResult<T>>
where
    T: Scalar,
    V: VectorSpace<T>,
    A: LinearOperator<V, T>,
    P: Preconditioner<V, T>,
{
    if restart == 0 {
        return Err(error("GMRES restart must be at least 1"));
    }
    validate_solver_inputs(a, b, x, control)?;

    let mut ax_buf = b.zero_like();
    let mut r = compute_true_residual(a, b, x, &mut ax_buf)?;
    let init_norm = r.norm2();
    if !T::is_finite(init_norm) {
        return Err(error("nonfinite initial GMRES residual norm"));
    }
    if init_norm <= control.tol {
        return Ok(SolverResult {
            iterations: 0,
            residual_norm: init_norm,
        });
    }

    let n = a.dim();
    let m = restart.min(n);
    let mut total_iters = 0usize;
    let mut w = b.zero_like();

    while total_iters < control.max_iters {
        let beta = r.norm2();
        if !T::is_finite(beta) {
            return Err(error("GMRES breakdown: nonfinite cycle residual norm"));
        }
        if beta <= control.tol {
            return Ok(SolverResult {
                iterations: total_iters,
                residual_norm: beta,
            });
        }

        let k_max = m.min(control.max_iters - total_iters);
        let mut v: Vec<V> = Vec::with_capacity(k_max + 1);
        let mut z_vecs: Vec<V> = Vec::with_capacity(k_max);
        let mut v0 = r.clone();
        v0.scale(T::one() / beta);
        if !v0.is_finite() {
            return Err(error("GMRES breakdown: nonfinite initial Arnoldi vector"));
        }
        v.push(v0);

        let mut h_cols: Vec<Vec<T>> = Vec::with_capacity(k_max);
        let mut cs: Vec<T> = Vec::with_capacity(k_max);
        let mut sn: Vec<T> = Vec::with_capacity(k_max);
        let mut g = vec![T::zero(); k_max + 1];
        g[0] = beta;

        for j in 0..k_max {
            total_iters += 1;

            let mut z_j = b.zero_like();
            precond.apply(&mut z_j, &v[j])?;
            if !z_j.is_finite() {
                return Err(error("GMRES breakdown: nonfinite preconditioned vector"));
            }
            a.vmult(&mut w, &z_j)?;
            z_vecs.push(z_j);

            let w_norm_before = w.norm2();
            if !T::is_finite(w_norm_before) {
                return Err(error("GMRES breakdown: nonfinite Arnoldi product"));
            }

            let mut h_col = vec![T::zero(); j + 2];
            for (i, v_i) in v.iter().enumerate().take(j + 1) {
                let hij = w.dot(v_i);
                if !T::is_finite(hij) {
                    return Err(error("GMRES breakdown: nonfinite Arnoldi projection"));
                }
                h_col[i] = hij;
                w.axpy(-hij, v_i);
            }

            let h_est = w.norm2();
            if !T::is_finite(h_est) {
                return Err(error("GMRES breakdown: nonfinite Arnoldi residual"));
            }
            if h_est < T::from_f64(0.7) * w_norm_before {
                for (i, v_i) in v.iter().enumerate().take(j + 1) {
                    let corr = w.dot(v_i);
                    if !T::is_finite(corr) {
                        return Err(error("GMRES breakdown: nonfinite reorthogonalization"));
                    }
                    h_col[i] += corr;
                    w.axpy(-corr, v_i);
                }
            }

            let h_next = w.norm2();
            if !T::is_finite(h_next) {
                return Err(error("GMRES breakdown: nonfinite Arnoldi subdiagonal"));
            }
            h_col[j + 1] = h_next;
            if h_next > T::zero() {
                let mut v_next = w.clone();
                v_next.scale(T::one() / h_next);
                if !v_next.is_finite() {
                    return Err(error("GMRES breakdown: nonfinite Arnoldi basis vector"));
                }
                v.push(v_next);
            }

            for i in 0..j {
                let tmp = cs[i] * h_col[i] + sn[i] * h_col[i + 1];
                h_col[i + 1] = -sn[i] * h_col[i] + cs[i] * h_col[i + 1];
                h_col[i] = tmp;
            }

            let r_givens = T::hypot(h_col[j], h_col[j + 1]);
            if !T::is_finite(r_givens) || r_givens == T::zero() {
                return Err(error("GMRES breakdown: singular Hessenberg block"));
            }
            let c = h_col[j] / r_givens;
            let s = h_col[j + 1] / r_givens;
            h_col[j] = r_givens;
            h_col[j + 1] = T::zero();
            cs.push(c);
            sn.push(s);

            let gj = g[j];
            g[j] = c * gj;
            g[j + 1] = -s * gj;
            h_cols.push(h_col);

            let est_res = T::abs(g[j + 1]);
            let hit_tol = est_res <= control.tol;
            let hit_happy = h_next == T::zero();
            let end_of_cycle = j + 1 == k_max;

            if hit_tol || hit_happy || end_of_cycle {
                let x_cand = update_gmres_solution(&h_cols, &g, &z_vecs, x, j + 1)?;
                let true_r = compute_true_residual(a, b, &x_cand, &mut ax_buf)?;
                let actual = true_r.norm2();
                if !T::is_finite(actual) {
                    return Err(error("GMRES breakdown: nonfinite true residual norm"));
                }
                *x = x_cand;
                if actual <= control.tol {
                    return Ok(SolverResult {
                        iterations: total_iters,
                        residual_norm: actual,
                    });
                }
                r = true_r;
                break;
            }
        }
    }

    let final_norm = r.norm2();
    Err(Error(format!(
        "GMRES did not converge after {} iterations (residual {})",
        control.max_iters,
        final_norm.to_f64()
    )))
}

/// Solve `A x = b` for a generally non-symmetric linear operator `A` using
/// right-preconditioned BiCGSTAB, starting from initial guess `x`.
pub fn solve_bicgstab<V, A, P, T>(
    a: &A,
    b: &V,
    x: &mut V,
    precond: &P,
    control: SolverControl<T>,
) -> Result<SolverResult<T>>
where
    T: Scalar,
    V: VectorSpace<T>,
    A: LinearOperator<V, T>,
    P: Preconditioner<V, T>,
{
    validate_solver_inputs(a, b, x, control)?;

    let mut ax_buf = b.zero_like();
    let mut r = compute_true_residual(a, b, x, &mut ax_buf)?;
    let init_norm = r.norm2();
    if !T::is_finite(init_norm) {
        return Err(error("nonfinite initial BiCGSTAB residual norm"));
    }
    if init_norm <= control.tol {
        return Ok(SolverResult {
            iterations: 0,
            residual_norm: init_norm,
        });
    }

    let mut r_hat = r.clone();
    let mut p = b.zero_like();
    let mut p_hat = b.zero_like();
    let mut s = b.zero_like();
    let mut s_hat = b.zero_like();
    let mut v = b.zero_like();
    let mut t = b.zero_like();
    let mut rho_prev = T::one();
    let mut alpha = T::one();
    let mut omega = T::one();
    let mut fresh_start = true;

    for iteration in 1..=control.max_iters {
        let rho = r_hat.dot(&r);
        if !T::is_finite(rho) || rho == T::zero() {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite rho"));
        }

        if fresh_start {
            p.clone_from(&r);
            fresh_start = false;
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            if !T::is_finite(beta) {
                return Err(error("BiCGSTAB breakdown: nonfinite beta"));
            }
            p.axpy(-omega, &v);
            p.scale(beta);
            p.axpy(T::one(), &r);
            if !p.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite search direction"));
            }
        }

        precond.apply(&mut p_hat, &p)?;
        if !p_hat.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite preconditioned p"));
        }
        a.vmult(&mut v, &p_hat)?;
        let rv = r_hat.dot(&v);
        if !T::is_finite(rv) || rv == T::zero() {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite r_hat^T A p"));
        }
        alpha = rho / rv;
        if !T::is_finite(alpha) {
            return Err(error("BiCGSTAB breakdown: nonfinite alpha"));
        }

        s.clone_from(&r);
        s.axpy(-alpha, &v);
        if !s.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite half-step residual"));
        }
        let s_norm = s.norm2();
        if !T::is_finite(s_norm) {
            return Err(error(
                "BiCGSTAB breakdown: nonfinite half-step residual norm",
            ));
        }

        if s_norm <= control.tol {
            let mut x_cand = x.clone();
            x_cand.axpy(alpha, &p_hat);
            if !x_cand.is_finite() {
                return Err(error("BiCGSTAB breakdown: nonfinite half-step iterate"));
            }
            let true_r = compute_true_residual(a, b, &x_cand, &mut ax_buf)?;
            let actual = true_r.norm2();
            if !T::is_finite(actual) {
                return Err(error("BiCGSTAB breakdown: nonfinite true residual norm"));
            }
            if actual <= control.tol {
                *x = x_cand;
                return Ok(SolverResult {
                    iterations: iteration,
                    residual_norm: actual,
                });
            }
            *x = x_cand;
            r = true_r;
            r_hat.clone_from(&r);
            fresh_start = true;
            rho_prev = rho;
            continue;
        }

        precond.apply(&mut s_hat, &s)?;
        if !s_hat.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite preconditioned s"));
        }
        a.vmult(&mut t, &s_hat)?;
        let tt = t.dot(&t);
        let ts = t.dot(&s);
        if !T::is_finite(tt) || !T::is_finite(ts) || tt == T::zero() {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite t^T t"));
        }
        omega = ts / tt;
        if !T::is_finite(omega) || omega == T::zero() {
            return Err(error("BiCGSTAB breakdown: zero or nonfinite omega"));
        }

        x.axpy(alpha, &p_hat);
        x.axpy(omega, &s_hat);
        if !x.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite solution iterate"));
        }
        r.clone_from(&s);
        r.axpy(-omega, &t);
        if !r.is_finite() {
            return Err(error("BiCGSTAB breakdown: nonfinite residual"));
        }
        let r_norm = r.norm2();
        if !T::is_finite(r_norm) {
            return Err(error("BiCGSTAB breakdown: nonfinite residual norm"));
        }

        if r_norm <= control.tol {
            let true_r = compute_true_residual(a, b, x, &mut ax_buf)?;
            let actual = true_r.norm2();
            if !T::is_finite(actual) {
                return Err(error("BiCGSTAB breakdown: nonfinite true residual norm"));
            }
            if actual <= control.tol {
                return Ok(SolverResult {
                    iterations: iteration,
                    residual_norm: actual,
                });
            }
            r = true_r;
            r_hat.clone_from(&r);
            fresh_start = true;
        }

        rho_prev = rho;
    }

    let true_r = compute_true_residual(a, b, x, &mut ax_buf)?;
    let actual = true_r.norm2();
    Err(Error(format!(
        "BiCGSTAB did not converge after {} iterations (residual {})",
        control.max_iters,
        actual.to_f64()
    )))
}
