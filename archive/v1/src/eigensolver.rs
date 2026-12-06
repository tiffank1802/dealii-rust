//! Symmetric and generalized finite-element eigenvalue solvers inspired by
//! deal.II (`SolverLanczos`, `ArpackSolver`, and shift-invert spectral solvers).
//!
//! Provides:
//! - Dense symmetric tridiagonal eigensolver ([`symmetric_tridiagonal_eigen`])
//!   via implicit QR with Wilkinson shift.
//! - Standard symmetric Lanczos with full two-pass modified Gram-Schmidt
//!   reorthogonalization, thick restarts, and multi-pass deflation for
//!   degenerate eigenvalues ([`lanczos_smallest_largest`]).
//! - Generalized SPD FEM eigenvalue solver `A u = lambda M u` for smallest
//!   eigenpairs via cached RCM [`SkylineCholesky`] inverse Lanczos in the
//!   `M`-inner product ([`solve_generalized_smallest`]).
//! - Shift-invert generalized eigenvalue solver for interior eigenpairs near
//!   a target shift `sigma` via [`lu_solve`] on `A - sigma M`
//!   ([`solve_generalized_shift_invert`]).
//! - Consistent high-order `Q_p` mass matrix assembly
//!   ([`assemble_mass_quad_high_order`]) and interior-DoF Dirichlet restriction
//!   ([`restrict_to_interior`]).
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::direct_solver::{lu_solve, SkylineCholesky};
use crate::high_order::{gauss_legendre_1d, QuadDofHandler};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::{BilinearMap, QuadMesh};
use crate::{error, Result};

/// A single eigenvalue-eigenvector pair with its relative residual norm.
///
/// For standard eigenproblems `A v = lambda v`, eigenvectors satisfy
/// `||v||_2 = 1`. For generalized eigenproblems `A v = lambda M v`, eigenvectors
/// are `M`-normalized so `v^T M v = 1`.
#[derive(Debug, Clone)]
pub struct EigenPair {
    pub eigenvalue: f64,
    pub eigenvector: Vec<f64>,
    pub residual_norm: f64,
}

/// Configuration for Lanczos-based symmetric and generalized eigensolvers.
#[derive(Debug, Clone, Copy)]
pub struct EigenConfig {
    pub num_eigenvalues: usize,
    pub max_iters: usize,
    pub tol: f64,
    pub subspace_size: Option<usize>,
}

impl Default for EigenConfig {
    fn default() -> Self {
        Self {
            num_eigenvalues: 1,
            max_iters: 1000,
            tol: 1e-10,
            subspace_size: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetOrder {
    Smallest,
    Largest,
    LargestMagnitude,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

fn verify_symmetric(a: &CsrMatrix, label: &str) -> Result<()> {
    if a.rows() != a.cols() {
        return Err(error(&format!("{} matrix must be square", label)));
    }
    let n = a.rows();
    let mut max_entry = 0.0_f64;
    for row in 0..n {
        for (_, val) in a.row_entries(row) {
            if !val.is_finite() {
                return Err(error(&format!("{} matrix contains nonfinite entry", label)));
            }
            max_entry = max_entry.max(val.abs());
        }
    }
    if max_entry == 0.0 {
        return Ok(());
    }
    let sym_tol = 1e-11 * max_entry;
    for row in 0..n {
        for (col, val) in a.row_entries(row) {
            if row != col && val != 0.0 {
                let transpose_val = a.get(col, row)?;
                if (val - transpose_val).abs() > sym_tol {
                    return Err(error(&format!("{} matrix must be symmetric", label)));
                }
            }
        }
    }
    Ok(())
}

fn validate_config(config: &EigenConfig, n: usize) -> Result<usize> {
    if n == 0 {
        return Err(error("eigensolver requires a non-empty matrix"));
    }
    if config.num_eigenvalues == 0 {
        return Err(error("num_eigenvalues must be at least 1"));
    }
    if config.num_eigenvalues > n {
        return Err(error("num_eigenvalues cannot exceed matrix dimension"));
    }
    if config.max_iters == 0 {
        return Err(error("max_iters must be positive"));
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(error("eigensolver tolerance must be finite and positive"));
    }
    let subspace = match config.subspace_size {
        Some(m) => {
            if m == 0 || m < config.num_eigenvalues {
                return Err(error(
                    "subspace_size must be at least num_eigenvalues and positive",
                ));
            }
            m.min(n)
        }
        None => (config.num_eigenvalues.saturating_mul(2).saturating_add(10))
            .max(config.num_eigenvalues.saturating_add(12))
            .min(n),
    };
    Ok(subspace)
}

/// Compute all eigenvalues (sorted ascending) and orthonormal eigenvectors of a
/// symmetric tridiagonal matrix with diagonal `diag` and off-diagonal `off_diag`.
///
/// Uses implicit symmetric tridiagonal QR iteration with Wilkinson shifts and
/// Givens rotation accumulation. Returned eigenvectors `evecs` satisfy
/// `T * evecs[k] = evals[k] * evecs[k]` and `evecs[i] . evecs[j] = delta_ij`.
pub fn symmetric_tridiagonal_eigen(
    diag: &[f64],
    off_diag: &[f64],
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let m = diag.len();
    if m == 0 {
        if !off_diag.is_empty() {
            return Err(error("off_diag must be empty when diag is empty"));
        }
        return Ok((Vec::new(), Vec::new()));
    }
    if off_diag.len() != m - 1 {
        return Err(error(
            "symmetric_tridiagonal_eigen requires off_diag.len() == diag.len() - 1",
        ));
    }
    if diag.iter().any(|x| !x.is_finite()) || off_diag.iter().any(|x| !x.is_finite()) {
        return Err(error("symmetric_tridiagonal_eigen inputs must be finite"));
    }
    if m == 1 {
        return Ok((vec![diag[0]], vec![vec![1.0]]));
    }

    let mut d = diag.to_vec();
    let mut e = off_diag.to_vec();
    let mut z = vec![vec![0.0; m]; m];
    for (i, col) in z.iter_mut().enumerate() {
        col[i] = 1.0;
    }

    let scale = d
        .iter()
        .chain(e.iter())
        .fold(0.0_f64, |acc, x| acc.max(x.abs()));
    if scale == 0.0 {
        return Ok((d, z));
    }

    let eps = f64::EPSILON;
    let max_qr_iters = m.saturating_mul(60);
    let mut iter_count = 0usize;
    let mut end = m - 1;

    while end > 0 {
        loop {
            if end == 0 {
                break;
            }
            let thresh = eps * (d[end - 1].abs() + d[end].abs()) + f64::MIN_POSITIVE;
            if e[end - 1].abs() <= thresh {
                e[end - 1] = 0.0;
                end -= 1;
            } else {
                break;
            }
        }
        if end == 0 {
            break;
        }

        let mut l = end - 1;
        while l > 0 {
            let thresh = eps * (d[l - 1].abs() + d[l].abs()) + f64::MIN_POSITIVE;
            if e[l - 1].abs() <= thresh {
                e[l - 1] = 0.0;
                break;
            }
            l -= 1;
        }

        if iter_count >= max_qr_iters {
            return Err(error("symmetric tridiagonal QR did not converge"));
        }
        iter_count += 1;

        // Wilkinson shift from the bottom 2x2 block [[d[end-1], e[end-1]], [e[end-1], d[end]]].
        let delta = 0.5 * (d[end - 1] - d[end]);
        let b = e[end - 1];
        let mu = if delta == 0.0 {
            d[end] - b.abs()
        } else {
            let r = delta.hypot(b);
            let sign = if delta >= 0.0 { 1.0 } else { -1.0 };
            d[end] - sign * (b * b) / (delta.abs() + r)
        };

        let mut x = d[l] - mu;
        let mut bulge = e[l];
        for k in l..end {
            let r = x.hypot(bulge);
            let (c, s) = if r == 0.0 {
                (1.0, 0.0)
            } else {
                (x / r, bulge / r)
            };
            if k > l {
                e[k - 1] = r;
            }
            let a0 = d[k];
            let a1 = d[k + 1];
            let b0 = e[k];
            d[k] = c * c * a0 + 2.0 * c * s * b0 + s * s * a1;
            d[k + 1] = s * s * a0 - 2.0 * c * s * b0 + c * c * a1;
            let e_k_new = c * s * (a1 - a0) + (c * c - s * s) * b0;
            e[k] = e_k_new;
            if k + 1 < end {
                let e_next = e[k + 1];
                bulge = s * e_next;
                e[k + 1] = c * e_next;
                x = e_k_new;
            }

            let (left, right) = z.split_at_mut(k + 1);
            let zk = &mut left[k];
            let zk1 = &mut right[0];
            for row in 0..m {
                let za = zk[row];
                let zb = zk1[row];
                zk[row] = c * za + s * zb;
                zk1[row] = -s * za + c * zb;
            }
        }
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let sorted_d: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let sorted_z: Vec<Vec<f64>> = order.iter().map(|&i| z[i].clone()).collect();
    Ok((sorted_d, sorted_z))
}

/// Eigendecomposition of a small dense symmetric `m x m` matrix (stored row-major)
/// via Householder tridiagonalization followed by [`symmetric_tridiagonal_eigen`].
fn symmetric_dense_eigen(mat: &[f64], m: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if m == 1 {
        return Ok((vec![mat[0]], vec![vec![1.0]]));
    }
    let mut h = mat.to_vec();
    let mut q = vec![0.0; m * m];
    for i in 0..m {
        q[i * m + i] = 1.0;
    }

    for k in 0..m.saturating_sub(2) {
        let len = m - k - 1;
        let mut x = Vec::with_capacity(len);
        for i in (k + 1)..m {
            x.push(h[i * m + k]);
        }
        let norm_x = l2_norm(&x);
        if norm_x == 0.0 {
            continue;
        }
        let alpha = if x[0] >= 0.0 { -norm_x } else { norm_x };
        x[0] -= alpha;
        let v_norm = l2_norm(&x);
        if v_norm == 0.0 {
            continue;
        }
        for xi in &mut x {
            *xi /= v_norm;
        }

        // Compute u = 2 * H_sub * x, where H_sub = H[k+1..m, k+1..m].
        let mut u = vec![0.0; len];
        for i in 0..len {
            let row = (k + 1 + i) * m + (k + 1);
            let mut sum = 0.0;
            for j in 0..len {
                sum += h[row + j] * x[j];
            }
            u[i] = 2.0 * sum;
        }
        let x_dot_u = dot(&x, &u);
        let mut w = vec![0.0; len];
        for i in 0..len {
            w[i] = u[i] - x_dot_u * x[i];
        }

        for i in 0..len {
            let ri = k + 1 + i;
            for j in i..len {
                let rj = k + 1 + j;
                let updated = h[ri * m + rj] - w[i] * x[j] - x[i] * w[j];
                h[ri * m + rj] = updated;
                h[rj * m + ri] = updated;
            }
        }
        h[(k + 1) * m + k] = alpha;
        h[k * m + (k + 1)] = alpha;
        for i in (k + 2)..m {
            h[i * m + k] = 0.0;
            h[k * m + i] = 0.0;
        }

        // Accumulate Q = Q * (I - 2 x x^T).
        for row in 0..m {
            let base = row * m + (k + 1);
            let mut d = 0.0;
            for j in 0..len {
                d += q[base + j] * x[j];
            }
            let factor = 2.0 * d;
            for j in 0..len {
                q[base + j] -= factor * x[j];
            }
        }
    }

    let diag: Vec<f64> = (0..m).map(|i| h[i * m + i]).collect();
    let off_diag: Vec<f64> = (0..(m - 1)).map(|i| h[i * m + i + 1]).collect();
    let (evals, tri_vecs) = symmetric_tridiagonal_eigen(&diag, &off_diag)?;

    let mut full_vecs = Vec::with_capacity(m);
    for tv in &tri_vecs {
        let mut vec_out = vec![0.0; m];
        for (row, out) in vec_out.iter_mut().enumerate() {
            let base = row * m;
            *out = dot(&q[base..(base + m)], tv);
        }
        full_vecs.push(vec_out);
    }
    Ok((evals, full_vecs))
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn random_vector(n: usize, state: &mut u64) -> Vec<f64> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let r = (next_u64(state) >> 11) as f64 / ((1u64 << 53) as f64);
        v.push(2.0 * r - 1.0);
    }
    v
}

fn apply_metric(m_mat: Option<&CsrMatrix>, v: &[f64]) -> Result<Vec<f64>> {
    match m_mat {
        Some(m) => m.mul(v),
        None => Ok(v.to_vec()),
    }
}

fn b_norm_sq(w: &[f64], mw: &[f64], m_mat: Option<&CsrMatrix>) -> Result<f64> {
    let n2 = dot(w, mw);
    if !n2.is_finite() {
        return Err(error("nonfinite inner product in eigensolver"));
    }
    if m_mat.is_some() {
        let l2_sq = dot(w, w);
        if l2_sq > 1e-24 && n2 < -1e-12 * l2_sq {
            return Err(error("mass matrix is not symmetric positive definite"));
        }
    }
    Ok(n2)
}

fn orthogonalize_two_pass(
    w: &mut [f64],
    locked_v: &[Vec<f64>],
    locked_mv: &[Vec<f64>],
    basis_v: &[Vec<f64>],
    basis_mv: &[Vec<f64>],
) {
    for _ in 0..2 {
        for (lv, lmv) in locked_v.iter().zip(locked_mv.iter()) {
            let c = dot(w, lmv);
            axpy(w, -c, lv);
        }
        for (bv, bmv) in basis_v.iter().zip(basis_mv.iter()) {
            let c = dot(w, bmv);
            axpy(w, -c, bv);
        }
    }
}

fn build_fresh_orthogonal_unit_vector(
    n: usize,
    locked_v: &[Vec<f64>],
    locked_mv: &[Vec<f64>],
    basis_v: &[Vec<f64>],
    basis_mv: &[Vec<f64>],
    m_mat: Option<&CsrMatrix>,
    rng_state: &mut u64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    for attempt in 0..(n + 4) {
        let mut w = if attempt < 4 {
            random_vector(n, rng_state)
        } else {
            let mut e = vec![0.0; n];
            e[(attempt - 4) % n] = 1.0;
            e
        };
        orthogonalize_two_pass(&mut w, locked_v, locked_mv, basis_v, basis_mv);
        let mut mw = apply_metric(m_mat, &w)?;
        let n2 = b_norm_sq(&w, &mw, m_mat)?;
        if n2 > 1e-28 {
            let inv = 1.0 / n2.sqrt();
            for wi in &mut w {
                *wi *= inv;
            }
            for mwi in &mut mw {
                *mwi *= inv;
            }
            return Ok((w, mw));
        }
    }
    Err(error(
        "unable to construct orthogonal Lanczos starting vector",
    ))
}

fn order_ritz_indices(evals: &[f64], order: TargetOrder) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..evals.len()).collect();
    match order {
        TargetOrder::Smallest => {
            idx.sort_by(|&a, &b| evals[a].total_cmp(&evals[b]));
        }
        TargetOrder::Largest => {
            idx.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
        }
        TargetOrder::LargestMagnitude => {
            idx.sort_by(|&a, &b| evals[b].abs().total_cmp(&evals[a].abs()));
        }
    }
    idx
}

struct KrylovPassOutput {
    pairs: Vec<EigenPair>,
    m_vectors: Vec<Vec<f64>>,
    iters_used: usize,
}

#[allow(clippy::too_many_arguments)]
fn lanczos_krylov<Op, EvalRes>(
    n: usize,
    k_target: usize,
    max_iters: usize,
    tol: f64,
    subspace_dim: usize,
    locked_v: &[Vec<f64>],
    locked_mv: &[Vec<f64>],
    mut apply_op: Op,
    m_mat: Option<&CsrMatrix>,
    order: TargetOrder,
    seed: u64,
    true_eval_and_res: &EvalRes,
) -> Result<KrylovPassOutput>
where
    Op: FnMut(&[f64], &[f64]) -> Result<Vec<f64>>,
    EvalRes: Fn(&[f64], &[f64], f64) -> Result<(f64, f64)>,
{
    let remaining_dim = n - locked_v.len();
    if remaining_dim == 0 || k_target > remaining_dim {
        return Err(error("insufficient orthogonal subspace dimension"));
    }
    let m_cap = subspace_dim.min(remaining_dim);

    let mut rng_state = seed;
    let (v0, mv0) = build_fresh_orthogonal_unit_vector(
        n,
        locked_v,
        locked_mv,
        &[],
        &[],
        m_mat,
        &mut rng_state,
    )?;

    let mut v = vec![v0];
    let mut mv = vec![mv0];
    let mut p = 0usize;
    let mut theta_kept: Vec<f64> = Vec::new();
    let mut s_kept: Vec<f64> = Vec::new();
    let mut alpha: Vec<f64> = Vec::new();
    let mut beta: Vec<f64> = Vec::new();
    let mut iters_used = 0usize;

    while iters_used < max_iters {
        let budget_left = max_iters - iters_used;
        let actual_m = m_cap.min(p + budget_left);
        if actual_m <= p {
            break;
        }

        let mut hit_terminal_breakdown = false;
        for j in p..actual_m {
            let mut w = apply_op(&v[j], &mv[j])?;
            iters_used += 1;

            // Remove known coupling terms from the symmetric projection before MGS.
            if j == p {
                for i in 0..p {
                    axpy(&mut w, -s_kept[i], &v[i]);
                }
            } else {
                axpy(&mut w, -beta[j - 1 - p], &v[j - 1]);
            }

            let mut a_j = dot(&w, &mv[j]);
            axpy(&mut w, -a_j, &v[j]);

            // Two-pass modified Gram-Schmidt against locked vectors and current Krylov basis.
            for pass in 0..2 {
                for (lv, lmv) in locked_v.iter().zip(locked_mv.iter()) {
                    let c = dot(&w, lmv);
                    axpy(&mut w, -c, lv);
                }
                for i in 0..=j {
                    let c = dot(&w, &mv[i]);
                    axpy(&mut w, -c, &v[i]);
                    if pass == 0 && i == j {
                        a_j += c;
                    }
                }
            }
            alpha.push(a_j);

            let mut mw = apply_metric(m_mat, &w)?;
            let n2 = b_norm_sq(&w, &mw, m_mat)?;
            let op_scale = a_j
                .abs()
                .max(if j > p { beta[j - 1 - p].abs() } else { 0.0 })
                .max(1e-12);

            if n2 <= 0.0 || n2.sqrt() <= 1e-14 * op_scale {
                beta.push(0.0);
                let spanned = locked_v.len() + j + 1;
                if j + 1 < actual_m && spanned < n {
                    let (v_next, mv_next) = build_fresh_orthogonal_unit_vector(
                        n,
                        locked_v,
                        locked_mv,
                        &v,
                        &mv,
                        m_mat,
                        &mut rng_state,
                    )?;
                    v.push(v_next);
                    mv.push(mv_next);
                } else {
                    v.push(vec![0.0; n]);
                    mv.push(vec![0.0; n]);
                    hit_terminal_breakdown = true;
                    break;
                }
            } else {
                let b_j = n2.sqrt();
                let inv = 1.0 / b_j;
                for wi in &mut w {
                    *wi *= inv;
                }
                for mwi in &mut mw {
                    *mwi *= inv;
                }
                beta.push(b_j);
                v.push(w);
                mv.push(mw);
            }
        }

        let cur_m = p + alpha.len();
        let beta_last = *beta.last().unwrap_or(&0.0);

        let (raw_evals, raw_evecs) = if p == 0 {
            let off = &beta[..(cur_m - 1)];
            symmetric_tridiagonal_eigen(&alpha, off)?
        } else {
            let mut h_mat = vec![0.0; cur_m * cur_m];
            for i in 0..p {
                h_mat[i * cur_m + i] = theta_kept[i];
                h_mat[i * cur_m + p] = s_kept[i];
                h_mat[p * cur_m + i] = s_kept[i];
            }
            for offset in 0..alpha.len() {
                let j = p + offset;
                h_mat[j * cur_m + j] = alpha[offset];
                if j + 1 < cur_m {
                    let b = beta[offset];
                    h_mat[j * cur_m + (j + 1)] = b;
                    h_mat[(j + 1) * cur_m + j] = b;
                }
            }
            symmetric_dense_eigen(&h_mat, cur_m)?
        };

        let ordered = order_ritz_indices(&raw_evals, order);

        if cur_m >= k_target {
            let mut candidate_pairs = Vec::with_capacity(k_target);
            let mut candidate_mv = Vec::with_capacity(k_target);
            let mut all_converged = true;

            for &idx in ordered.iter().take(k_target) {
                let mu = raw_evals[idx];
                let z = &raw_evecs[idx];

                let mut u = vec![0.0; n];
                for (r, &zr) in z.iter().enumerate() {
                    axpy(&mut u, zr, &v[r]);
                }
                orthogonalize_two_pass(&mut u, locked_v, locked_mv, &[], &[]);
                let mut mu_vec = apply_metric(m_mat, &u)?;
                let n2 = b_norm_sq(&u, &mu_vec, m_mat)?;
                if n2 <= 0.0 {
                    all_converged = false;
                    break;
                }
                let inv = 1.0 / n2.sqrt();
                for ui in &mut u {
                    *ui *= inv;
                }
                for mui in &mut mu_vec {
                    *mui *= inv;
                }

                match true_eval_and_res(&u, &mu_vec, mu) {
                    Ok((lambda, res)) => {
                        if !res.is_finite() || res > tol {
                            all_converged = false;
                        }
                        candidate_pairs.push(EigenPair {
                            eigenvalue: lambda,
                            eigenvector: u,
                            residual_norm: res,
                        });
                        candidate_mv.push(mu_vec);
                    }
                    Err(_) => {
                        all_converged = false;
                        break;
                    }
                }
            }

            if all_converged && candidate_pairs.len() == k_target {
                return Ok(KrylovPassOutput {
                    pairs: candidate_pairs,
                    m_vectors: candidate_mv,
                    iters_used,
                });
            }
        }

        if hit_terminal_breakdown || iters_used >= max_iters || cur_m <= 1 {
            break;
        }

        // Thick restart: keep the top p_new Ritz pairs plus the residual vector v[cur_m].
        let p_new = (k_target + (cur_m - k_target) / 2)
            .min(cur_m - 1)
            .max(k_target.min(cur_m - 1));

        let mut v_new = Vec::with_capacity(p_new + 1);
        let mut mv_new = Vec::with_capacity(p_new + 1);
        let mut theta_new = Vec::with_capacity(p_new);
        let mut s_new = Vec::with_capacity(p_new);

        for &idx in ordered.iter().take(p_new) {
            let z = &raw_evecs[idx];
            let mut u = vec![0.0; n];
            let mut mu_vec = vec![0.0; n];
            for (r, &zr) in z.iter().enumerate() {
                axpy(&mut u, zr, &v[r]);
                axpy(&mut mu_vec, zr, &mv[r]);
            }
            v_new.push(u);
            mv_new.push(mu_vec);
            theta_new.push(raw_evals[idx]);
            s_new.push(beta_last * z[cur_m - 1]);
        }

        if beta_last == 0.0 {
            let (v_next, mv_next) = build_fresh_orthogonal_unit_vector(
                n,
                locked_v,
                locked_mv,
                &v_new,
                &mv_new,
                m_mat,
                &mut rng_state,
            )?;
            v_new.push(v_next);
            mv_new.push(mv_next);
        } else {
            let mut v_tail = v[cur_m].clone();
            orthogonalize_two_pass(&mut v_tail, locked_v, locked_mv, &v_new, &mv_new);
            let mut mv_tail = apply_metric(m_mat, &v_tail)?;
            let n2 = b_norm_sq(&v_tail, &mv_tail, m_mat)?;
            if n2 <= 1e-28 {
                let (v_next, mv_next) = build_fresh_orthogonal_unit_vector(
                    n,
                    locked_v,
                    locked_mv,
                    &v_new,
                    &mv_new,
                    m_mat,
                    &mut rng_state,
                )?;
                v_new.push(v_next);
                mv_new.push(mv_next);
            } else {
                let inv = 1.0 / n2.sqrt();
                for xi in &mut v_tail {
                    *xi *= inv;
                }
                for mxi in &mut mv_tail {
                    *mxi *= inv;
                }
                v_new.push(v_tail);
                mv_new.push(mv_tail);
            }
        }

        v = v_new;
        mv = mv_new;
        p = p_new;
        theta_kept = theta_new;
        s_kept = s_new;
        alpha.clear();
        beta.clear();
    }

    Err(error(
        "Lanczos eigensolver did not converge within max_iters",
    ))
}

fn score_better_for_problem(candidate: f64, incumbent: f64, mode: ProblemScore) -> bool {
    match mode {
        ProblemScore::SmallestLambda => candidate <= incumbent + 1e-9 * (incumbent.abs() + 1.0),
        ProblemScore::LargestLambda => candidate >= incumbent - 1e-9 * (incumbent.abs() + 1.0),
        ProblemScore::ClosestToShift(sigma) => {
            let d_cand = (candidate - sigma).abs();
            let d_inc = (incumbent - sigma).abs();
            d_cand <= d_inc + 1e-9 * (d_inc + 1.0)
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ProblemScore {
    SmallestLambda,
    LargestLambda,
    ClosestToShift(f64),
}

/// Run an initial Lanczos pass for `k` eigenpairs, followed by deflated single-vector
/// passes in `locked^\perp` whenever needed to recover degenerate/repeated eigenvalues.
fn solve_with_deflation<Op, EvalRes>(
    n: usize,
    config: &EigenConfig,
    subspace_dim: usize,
    mut apply_op: Op,
    m_mat: Option<&CsrMatrix>,
    krylov_order: TargetOrder,
    problem_score: ProblemScore,
    true_eval_and_res: EvalRes,
) -> Result<Vec<EigenPair>>
where
    Op: FnMut(&[f64], &[f64]) -> Result<Vec<f64>>,
    EvalRes: Fn(&[f64], &[f64], f64) -> Result<(f64, f64)>,
{
    let k = config.num_eigenvalues;
    let first_pass = lanczos_krylov(
        n,
        k,
        config.max_iters,
        config.tol,
        subspace_dim,
        &[],
        &[],
        &mut apply_op,
        m_mat,
        krylov_order,
        0x9E37_79B9_7F4A_7C15,
        &true_eval_and_res,
    )?;

    let mut all_pairs = first_pass.pairs;
    let mut locked_v: Vec<Vec<f64>> = all_pairs.iter().map(|p| p.eigenvector.clone()).collect();
    let mut locked_mv = first_pass.m_vectors;
    let mut total_iters = first_pass.iters_used;

    let sort_pairs = |pairs: &mut Vec<EigenPair>| match problem_score {
        ProblemScore::SmallestLambda => {
            pairs.sort_by(|a, b| a.eigenvalue.total_cmp(&b.eigenvalue));
        }
        ProblemScore::LargestLambda => {
            pairs.sort_by(|a, b| b.eigenvalue.total_cmp(&a.eigenvalue));
        }
        ProblemScore::ClosestToShift(sigma) => {
            pairs.sort_by(|a, b| {
                (a.eigenvalue - sigma)
                    .abs()
                    .total_cmp(&(b.eigenvalue - sigma).abs())
            });
        }
    };

    sort_pairs(&mut all_pairs);

    // If k > 1, verify no repeated eigenvalues inside the top-k window were missed
    // by a single-vector Krylov subspace (e.g., degenerate modes on symmetric domains).
    if k > 1 {
        let mut pass_idx = 1usize;
        while locked_v.len() < n && total_iters < config.max_iters && pass_idx <= k + 2 {
            let cutoff = all_pairs[k - 1].eigenvalue;
            let remaining_budget = config.max_iters - total_iters;
            let pass_seed =
                0xD1B5_4A32_D192_ED03_u64 ^ (pass_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

            let pass_out = match lanczos_krylov(
                n,
                1,
                remaining_budget,
                config.tol,
                subspace_dim,
                &locked_v,
                &locked_mv,
                &mut apply_op,
                m_mat,
                krylov_order,
                pass_seed,
                &true_eval_and_res,
            ) {
                Ok(out) => out,
                Err(_) => break,
            };

            total_iters += pass_out.iters_used;
            let found_pair = pass_out.pairs.into_iter().next().unwrap();
            let found_mv = pass_out.m_vectors.into_iter().next().unwrap();
            let found_eval = found_pair.eigenvalue;

            locked_v.push(found_pair.eigenvector.clone());
            locked_mv.push(found_mv);
            all_pairs.push(found_pair);
            sort_pairs(&mut all_pairs);

            if !score_better_for_problem(found_eval, cutoff, problem_score) {
                break;
            }
            pass_idx += 1;
        }
    }

    all_pairs.truncate(k);
    all_pairs.sort_by(|a, b| a.eigenvalue.total_cmp(&b.eigenvalue));
    Ok(all_pairs)
}

/// Compute extremal eigenpairs of a symmetric sparse matrix `A v = lambda v`
/// using Lanczos with full two-pass modified Gram-Schmidt reorthogonalization,
/// thick restarts, and Ritz/true residual checking.
///
/// Returned eigenpairs are sorted in ascending order of `eigenvalue` and
/// normalized with `||v||_2 = 1`.
pub fn lanczos_smallest_largest(
    a: &CsrMatrix,
    config: &EigenConfig,
    smallest: bool,
) -> Result<Vec<EigenPair>> {
    verify_symmetric(a, "Lanczos")?;
    let n = a.rows();
    let subspace_dim = validate_config(config, n)?;

    let krylov_order = if smallest {
        TargetOrder::Smallest
    } else {
        TargetOrder::Largest
    };
    let problem_score = if smallest {
        ProblemScore::SmallestLambda
    } else {
        ProblemScore::LargestLambda
    };

    solve_with_deflation(
        n,
        config,
        subspace_dim,
        |x, _| a.mul(x),
        None,
        krylov_order,
        problem_score,
        |u, _, mu| {
            let au = a.mul(u)?;
            let mut diff = Vec::with_capacity(n);
            for (&aui, &ui) in au.iter().zip(u.iter()) {
                diff.push(aui - mu * ui);
            }
            let res = l2_norm(&diff) / (mu.abs() + 1.0);
            Ok((mu, res))
        },
    )
}

fn generalized_residual(a: &CsrMatrix, u: &[f64], mu_vec: &[f64], lambda: f64) -> Result<f64> {
    let au = a.mul(u)?;
    let mut diff = Vec::with_capacity(au.len());
    for (&aui, &mui) in au.iter().zip(mu_vec.iter()) {
        diff.push(aui - lambda * mui);
    }
    let mv_norm = l2_norm(mu_vec);
    let denom = lambda.abs() * mv_norm + 1.0;
    Ok(l2_norm(&diff) / denom)
}

/// Solve the generalized symmetric positive definite eigenvalue problem
/// `A u = lambda M u` for the `num_eigenvalues` smallest eigenpairs.
///
/// Factorizes `A` once via [`SkylineCholesky::factorize`] and runs inverse
/// Lanczos on `T = A^{-1} M` in the `M`-inner product `<x, y>_M = x^T M y`.
/// Returned eigenpairs are sorted ascending by `eigenvalue`, with eigenvectors
/// normalized so `v^T M v = 1` and residual
/// `||A v - lambda M v||_2 / (|lambda| ||M v||_2 + 1.0)`.
pub fn solve_generalized_smallest(
    a: &CsrMatrix,
    m: &CsrMatrix,
    config: &EigenConfig,
) -> Result<Vec<EigenPair>> {
    verify_symmetric(a, "stiffness")?;
    verify_symmetric(m, "mass")?;
    if a.rows() != m.rows() {
        return Err(error("generalized eigensolver A and M dimension mismatch"));
    }
    let n = a.rows();
    let subspace_dim = validate_config(config, n)?;
    let cholesky = SkylineCholesky::factorize(a)?;

    solve_with_deflation(
        n,
        config,
        subspace_dim,
        |_, mv| cholesky.solve(mv),
        Some(m),
        TargetOrder::Largest,
        ProblemScore::SmallestLambda,
        |u, mv, mu| {
            if !mu.is_finite() || mu <= 0.0 {
                return Err(error("non-positive inverse Rayleigh quotient"));
            }
            let lambda = 1.0 / mu;
            let res = generalized_residual(a, u, mv, lambda)?;
            Ok((lambda, res))
        },
    )
}

fn csr_linear_combination(
    a: &CsrMatrix,
    alpha: f64,
    b: &CsrMatrix,
    beta: f64,
) -> Result<CsrMatrix> {
    let n = a.rows();
    let mut coo = CooBuilder::new(n, n);
    for row in 0..n {
        for (col, val) in a.row_entries(row) {
            coo.add(row, col, alpha * val)?;
        }
        for (col, val) in b.row_entries(row) {
            coo.add(row, col, beta * val)?;
        }
    }
    coo.into_csr()
}

/// Solve the generalized eigenvalue problem `A u = lambda M u` for the
/// `num_eigenvalues` eigenvalues closest to `shift`.
///
/// Uses shift-invert Lanczos on `T = (A - shift * M)^{-1} M` in the
/// `M`-inner product via [`lu_solve`] (or [`SkylineCholesky`] when `shift == 0.0`).
/// Returned eigenpairs are sorted ascending by `eigenvalue`, with `v^T M v = 1`.
pub fn solve_generalized_shift_invert(
    a: &CsrMatrix,
    m: &CsrMatrix,
    shift: f64,
    config: &EigenConfig,
) -> Result<Vec<EigenPair>> {
    if !shift.is_finite() {
        return Err(error("shift must be finite"));
    }
    if shift == 0.0 {
        return solve_generalized_smallest(a, m, config);
    }
    verify_symmetric(a, "stiffness")?;
    verify_symmetric(m, "mass")?;
    if a.rows() != m.rows() {
        return Err(error("generalized eigensolver A and M dimension mismatch"));
    }
    let n = a.rows();
    let subspace_dim = validate_config(config, n)?;
    let shifted = csr_linear_combination(a, 1.0, m, -shift)?;

    solve_with_deflation(
        n,
        config,
        subspace_dim,
        |_, mv| lu_solve(&shifted, mv),
        Some(m),
        TargetOrder::LargestMagnitude,
        ProblemScore::ClosestToShift(shift),
        |u, mv, mu| {
            if !mu.is_finite() || mu.abs() <= 1e-15 {
                return Err(error("zero shift-invert eigenvalue"));
            }
            let lambda = shift + 1.0 / mu;
            let res = generalized_residual(a, u, mv, lambda)?;
            Ok((lambda, res))
        },
    )
}

/// Assemble the consistent mass matrix `M_{ij} = \int \phi_i \phi_j dx`
/// for scalar `Q_p` on a 2D [`QuadMesh`] using `(p + 2) x (p + 2)`
/// Gauss-Legendre quadrature.
pub fn assemble_mass_quad_high_order(mesh: &QuadMesh, dofs: &QuadDofHandler) -> Result<CsrMatrix> {
    if dofs.cell_dofs(mesh.cells().len()).is_ok()
        || (mesh.cells().len() > 0 && dofs.cell_dofs(mesh.cells().len() - 1).is_err())
    {
        return Err(error("QuadDofHandler does not match QuadMesh cell count"));
    }
    let n_q = dofs.fe().degree() + 2;
    let q1d = gauss_legendre_1d(n_q)?;
    let nd = dofs.fe().dof_count();
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());

    for (c_idx, _) in mesh.cells().iter().enumerate() {
        let pts = mesh.cell_points(crate::grid::CellId(c_idx))?;
        let mapping = BilinearMap::new(pts)?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        if local_dofs.len() != nd {
            return Err(error("cell DoF count mismatch"));
        }
        let mut me = vec![0.0; nd * nd];

        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = crate::base::Point2::new(qx.point, qy.point)?;
                let mapped = mapping.evaluate(ref_pt)?;
                let jxw = mapped.determinant * qx.weight * qy.weight;
                if !jxw.is_finite() || jxw <= 0.0 {
                    return Err(error("invalid quadrature weight in mass assembly"));
                }
                let vals = dofs.fe().shape_values(ref_pt);
                for i in 0..nd {
                    let vi = vals[i] * jxw;
                    for j in i..nd {
                        me[i * nd + j] += vi * vals[j];
                    }
                }
            }
        }

        for i in 0..nd {
            for j in i..nd {
                let val = me[i * nd + j];
                coo.add(local_dofs[i], local_dofs[j], val)?;
                if i != j {
                    coo.add(local_dofs[j], local_dofs[i], val)?;
                }
            }
        }
    }

    coo.into_csr()
}

fn extract_interior_submatrix(
    mat: &CsrMatrix,
    global_to_interior: &[Option<usize>],
    interior_to_global: &[usize],
) -> Result<CsrMatrix> {
    let n_int = interior_to_global.len();
    let mut coo = CooBuilder::new(n_int, n_int);
    for (i_int, &row_global) in interior_to_global.iter().enumerate() {
        for (col_global, val) in mat.row_entries(row_global) {
            if let Some(j_int) = global_to_interior[col_global] {
                coo.add(i_int, j_int, val)?;
            }
        }
    }
    coo.into_csr()
}

/// Extract the interior-DoF submatrices `(A_int, M_int)` and interior-to-global
/// DoF mapping by removing `boundary_dofs`.
///
/// Removing Dirichlet boundary rows and columns avoids spurious boundary
/// eigenvalues (`lambda = 1`) that arise when Dirichlet elimination places
/// ones on the boundary diagonal.
pub fn restrict_to_interior(
    a: &CsrMatrix,
    m: &CsrMatrix,
    boundary_dofs: &[usize],
) -> Result<(CsrMatrix, CsrMatrix, Vec<usize>)> {
    if a.rows() != a.cols() || m.rows() != m.cols() || a.rows() != m.rows() {
        return Err(error(
            "restrict_to_interior requires square matrices of matching dimensions",
        ));
    }
    let n = a.rows();
    let mut is_boundary = vec![false; n];
    for &d in boundary_dofs {
        if d >= n {
            return Err(error("boundary DoF index out of bounds"));
        }
        is_boundary[d] = true;
    }

    let mut global_to_interior = vec![None; n];
    let mut interior_to_global = Vec::new();
    for i in 0..n {
        if !is_boundary[i] {
            global_to_interior[i] = Some(interior_to_global.len());
            interior_to_global.push(i);
        }
    }

    let a_int = extract_interior_submatrix(a, &global_to_interior, &interior_to_global)?;
    let m_int = extract_interior_submatrix(m, &global_to_interior, &interior_to_global)?;
    Ok((a_int, m_int, interior_to_global))
}
