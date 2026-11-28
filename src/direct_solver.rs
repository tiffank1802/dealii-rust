//! Reverse Cuthill-McKee (RCM) bandwidth-reducing DoF renumbering and
//! pure-Rust sparse skyline/profile direct solvers.
//!
//! Provides:
//! - Matrix half-bandwidth measurement ([`bandwidth`]), RCM permutation
//!   ([`cuthill_mckee_permutation`]), and symmetric CSR / vector permutation
//!   helpers ([`permute_csr`], [`permute_vector`], [`unpermute_vector`]).
//! - Skyline SPD Cholesky (`L L^T`) direct factorization and solver
//!   ([`SkylineCholesky`], [`cholesky_solve`]) with automatic internal RCM
//!   renumbering to minimize profile storage.
//! - General banded/dense Gaussian elimination with partial pivoting
//!   ([`lu_solve`]) supporting non-symmetric and symmetric indefinite
//!   saddle-point systems.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::lac::{CooBuilder, CsrMatrix};
use crate::{error, Result};

/// Compute the half-bandwidth `max_{A_{ij} != 0} |i - j|` of a sparse matrix.
///
/// Returns `0` for empty matrices or matrices with no nonzero entries.
pub fn bandwidth(a: &CsrMatrix) -> usize {
    let mut max_bw = 0usize;
    for row in 0..a.rows() {
        for (col, val) in a.row_entries(row) {
            if val != 0.0 {
                max_bw = max_bw.max(row.abs_diff(col));
            }
        }
    }
    max_bw
}

fn validate_permutation(perm: &[usize], n: usize) -> Result<()> {
    if perm.len() != n {
        return Err(error("permutation length does not match dimension"));
    }
    let mut seen = vec![false; n];
    for &new_idx in perm {
        if new_idx >= n {
            return Err(error("permutation index out of bounds"));
        }
        if seen[new_idx] {
            return Err(error("duplicate index in permutation"));
        }
        seen[new_idx] = true;
    }
    Ok(())
}

fn find_pseudo_peripheral(
    start: usize,
    adj: &[Vec<usize>],
    seen_gen: &mut [usize],
    gen_counter: &mut usize,
    queue: &mut Vec<usize>,
) -> usize {
    let mut root = start;
    let mut best_depth = 0usize;
    let mut best_deg = adj[root].len();

    loop {
        *gen_counter += 1;
        let current_gen = *gen_counter;
        queue.clear();
        queue.push(root);
        seen_gen[root] = current_gen;

        let mut level_start = 0usize;
        let mut depth = 0usize;
        let mut last_level_start = 0usize;

        while level_start < queue.len() {
            last_level_start = level_start;
            let level_end = queue.len();
            for idx in level_start..level_end {
                let u = queue[idx];
                for &v in &adj[u] {
                    if seen_gen[v] != current_gen {
                        seen_gen[v] = current_gen;
                        queue.push(v);
                    }
                }
            }
            level_start = level_end;
            if level_start < queue.len() {
                depth += 1;
            }
        }

        let mut candidate = queue[last_level_start];
        let mut candidate_deg = adj[candidate].len();
        for &node in &queue[last_level_start + 1..] {
            let deg = adj[node].len();
            if (deg, node) < (candidate_deg, candidate) {
                candidate = node;
                candidate_deg = deg;
            }
        }

        if depth > best_depth || (depth == best_depth && candidate_deg < best_deg) {
            root = candidate;
            best_depth = depth;
            best_deg = candidate_deg;
            if depth == 0 {
                break;
            }
        } else {
            break;
        }
    }

    root
}

/// Compute a Reverse Cuthill-McKee (RCM) DoF renumbering `perm` where
/// `new_idx = perm[old_idx]`.
///
/// Builds the symmetric adjacency graph of nonzero off-diagonal entries of `a`,
/// handles disconnected components, finds a pseudo-peripheral minimum-degree
/// starting node per component, runs BFS visiting neighbors in ascending degree
/// order, and reverses the resulting ordering.
pub fn cuthill_mckee_permutation(a: &CsrMatrix) -> Result<Vec<usize>> {
    if a.rows() != a.cols() {
        return Err(error("cuthill_mckee_permutation requires a square matrix"));
    }
    let n = a.rows();
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut adj = vec![Vec::<usize>::new(); n];
    for row in 0..n {
        for (col, val) in a.row_entries(row) {
            if row != col && val != 0.0 {
                adj[row].push(col);
                adj[col].push(row);
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let degrees: Vec<usize> = adj.iter().map(Vec::len).collect();
    for nbrs in &mut adj {
        nbrs.sort_unstable_by_key(|&v| (degrees[v], v));
    }

    let mut sorted_nodes: Vec<usize> = (0..n).collect();
    sorted_nodes.sort_unstable_by_key(|&u| (degrees[u], u));

    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut seen_gen = vec![0usize; n];
    let mut gen_counter = 0usize;
    let mut pp_queue = Vec::new();

    for &seed in &sorted_nodes {
        if visited[seed] {
            continue;
        }
        let root =
            find_pseudo_peripheral(seed, &adj, &mut seen_gen, &mut gen_counter, &mut pp_queue);
        let mut head = order.len();
        visited[root] = true;
        order.push(root);
        while head < order.len() {
            let u = order[head];
            head += 1;
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    order.push(v);
                }
            }
        }
    }

    order.reverse();

    let mut perm = vec![0usize; n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        perm[old_idx] = new_idx;
    }
    Ok(perm)
}

/// Apply a symmetric DoF permutation `P A P^T` to a square CSR matrix,
/// where `new_idx = perm[old_idx]`.
pub fn permute_csr(a: &CsrMatrix, perm: &[usize]) -> Result<CsrMatrix> {
    if a.rows() != a.cols() {
        return Err(error("permute_csr requires a square matrix"));
    }
    let n = a.rows();
    validate_permutation(perm, n)?;

    let mut coo = CooBuilder::new(n, n);
    for row in 0..n {
        let new_row = perm[row];
        for (col, val) in a.row_entries(row) {
            coo.add(new_row, perm[col], val)?;
        }
    }
    coo.into_csr()
}

/// Permute a vector `P v` according to `new_idx = perm[old_idx]`.
pub fn permute_vector(v: &[f64], perm: &[usize]) -> Result<Vec<f64>> {
    validate_permutation(perm, v.len())?;
    let mut out = vec![0.0; v.len()];
    for (old_idx, &val) in v.iter().enumerate() {
        out[perm[old_idx]] = val;
    }
    Ok(out)
}

/// Invert a permutation on a vector (`P^T v`), recovering `out[old_idx] = v[perm[old_idx]]`.
pub fn unpermute_vector(v: &[f64], perm: &[usize]) -> Result<Vec<f64>> {
    validate_permutation(perm, v.len())?;
    let mut out = vec![0.0; v.len()];
    for (old_idx, &new_idx) in perm.iter().enumerate() {
        out[old_idx] = v[new_idx];
    }
    Ok(out)
}

fn verify_symmetric(a: &CsrMatrix) -> Result<()> {
    let n = a.rows();
    let mut max_entry = 0.0_f64;
    for row in 0..n {
        for (_, val) in a.row_entries(row) {
            if !val.is_finite() {
                return Err(error("matrix contains nonfinite entry"));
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
                    return Err(error("Cholesky factorization requires a symmetric matrix"));
                }
            }
        }
    }
    Ok(())
}

/// Sparse skyline (variable-band profile) Cholesky factorization `P A P^T = L L^T`
/// for symmetric positive definite (SPD) matrices, using internal RCM renumbering.
#[derive(Debug, Clone)]
pub struct SkylineCholesky {
    n: usize,
    perm: Vec<usize>,
    first_col: Vec<usize>,
    row_start: Vec<usize>,
    values: Vec<f64>,
}

impl SkylineCholesky {
    /// Compute the RCM permutation of `a`, extract the lower-triangle skyline of
    /// `P A P^T`, and perform exact in-place Cholesky factorization `L L^T`.
    ///
    /// Rejects rectangular, non-symmetric, singular, and non-SPD matrices.
    pub fn factorize(a: &CsrMatrix) -> Result<Self> {
        if a.rows() != a.cols() {
            return Err(error("Cholesky factorization requires a square matrix"));
        }
        let n = a.rows();
        if n == 0 {
            return Ok(Self {
                n: 0,
                perm: Vec::new(),
                first_col: Vec::new(),
                row_start: vec![0],
                values: Vec::new(),
            });
        }

        verify_symmetric(a)?;
        let perm = cuthill_mckee_permutation(a)?;
        let a_perm = permute_csr(a, &perm)?;

        let mut first_col = Vec::with_capacity(n);
        let mut row_start = Vec::with_capacity(n + 1);
        row_start.push(0);
        let mut total_entries = 0usize;

        for row in 0..n {
            let mut fc = row;
            for (col, val) in a_perm.row_entries(row) {
                if col < fc && val != 0.0 {
                    fc = col;
                }
            }
            let row_len = row - fc + 1;
            total_entries = total_entries
                .checked_add(row_len)
                .ok_or_else(|| error("skyline storage size overflow"))?;
            first_col.push(fc);
            row_start.push(total_entries);
        }

        let mut values = vec![0.0; total_entries];
        for row in 0..n {
            let fc = first_col[row];
            let base = row_start[row];
            for (col, val) in a_perm.row_entries(row) {
                if col <= row && val != 0.0 {
                    values[base + (col - fc)] = val;
                }
            }
        }

        for i in 0..n {
            let fc_i = first_col[i];
            let base_i = row_start[i];
            let row_len_i = i - fc_i + 1;
            let (prev_rows, curr_and_after) = values.split_at_mut(base_i);
            let curr_row = &mut curr_and_after[..row_len_i];

            let m_ii = curr_row[i - fc_i];
            if !m_ii.is_finite() || m_ii <= 0.0 {
                return Err(error(
                    "Cholesky breakdown: matrix is not symmetric positive definite (non-positive diagonal)",
                ));
            }

            for j in fc_i..i {
                let fc_j = first_col[j];
                let row_j = &prev_rows[row_start[j]..row_start[j + 1]];
                let start = fc_i.max(fc_j);
                let mut sum = 0.0;
                for k in start..j {
                    sum += curr_row[k - fc_i] * row_j[k - fc_j];
                }
                let diag_j = row_j[j - fc_j];
                let l_ij = (curr_row[j - fc_i] - sum) / diag_j;
                if !l_ij.is_finite() {
                    return Err(error(
                        "Cholesky breakdown: nonfinite entry during factorization",
                    ));
                }
                curr_row[j - fc_i] = l_ij;
            }

            let mut sum_sq = 0.0;
            for &l_ik in &curr_row[..(i - fc_i)] {
                sum_sq += l_ik * l_ik;
            }
            let pivot = m_ii - sum_sq;
            if !pivot.is_finite() || pivot <= 1e-14 * m_ii {
                return Err(error(
                    "Cholesky breakdown: matrix is singular or not symmetric positive definite",
                ));
            }
            curr_row[i - fc_i] = pivot.sqrt();
        }

        Ok(Self {
            n,
            perm,
            first_col,
            row_start,
            values,
        })
    }

    /// Number of stored entries in the lower-triangle skyline profile.
    pub fn profile_entries(&self) -> usize {
        self.values.len()
    }

    /// Solve `A x = rhs` using the cached RCM skyline Cholesky factors.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        if rhs.len() != self.n {
            return Err(error("Cholesky solve right-hand side dimension mismatch"));
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(error("Cholesky solve right-hand side must be finite"));
        }
        if self.n == 0 {
            return Ok(Vec::new());
        }

        let mut y = permute_vector(rhs, &self.perm)?;

        // Forward substitution: L y_new = y_perm
        for i in 0..self.n {
            let fc = self.first_col[i];
            let row = &self.values[self.row_start[i]..self.row_start[i + 1]];
            let off_len = i - fc;
            let mut sum = y[i];
            for (k, &l_ij) in row[..off_len].iter().enumerate() {
                sum -= l_ij * y[fc + k];
            }
            let val = sum / row[off_len];
            if !val.is_finite() {
                return Err(error(
                    "Cholesky forward substitution produced nonfinite value",
                ));
            }
            y[i] = val;
        }

        // Backward substitution: L^T x_perm = y_new
        for i in (0..self.n).rev() {
            let fc = self.first_col[i];
            let row = &self.values[self.row_start[i]..self.row_start[i + 1]];
            let off_len = i - fc;
            let x_i = y[i] / row[off_len];
            if !x_i.is_finite() {
                return Err(error(
                    "Cholesky backward substitution produced nonfinite value",
                ));
            }
            y[i] = x_i;
            for (k, &l_ij) in row[..off_len].iter().enumerate() {
                y[fc + k] -= l_ij * x_i;
            }
        }

        unpermute_vector(&y, &self.perm)
    }
}

/// Solve an SPD linear system `A x = rhs` directly via RCM skyline Cholesky.
pub fn cholesky_solve(a: &CsrMatrix, rhs: &[f64]) -> Result<Vec<f64>> {
    let factor = SkylineCholesky::factorize(a)?;
    factor.solve(rhs)
}

fn dense_lu_solve_in_place(a: &CsrMatrix, rhs: &mut [f64]) -> Result<()> {
    let n = a.rows();
    let len = n
        .checked_mul(n)
        .ok_or_else(|| error("dense LU storage size overflow"))?;
    let mut mat = vec![0.0; len];
    let mut row_scale = vec![0.0_f64; n];

    for row in 0..n {
        let mut max_abs = 0.0_f64;
        for (col, val) in a.row_entries(row) {
            if !val.is_finite() {
                return Err(error("LU matrix contains nonfinite entry"));
            }
            mat[row * n + col] = val;
            max_abs = max_abs.max(val.abs());
        }
        if max_abs == 0.0 {
            return Err(error(
                "LU factorization encountered zero row (singular matrix)",
            ));
        }
        row_scale[row] = max_abs;
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = mat[k * n + k].abs();
        for i in (k + 1)..n {
            let candidate = mat[i * n + k].abs();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = i;
            }
        }

        if !pivot_abs.is_finite() || pivot_abs == 0.0 || pivot_abs <= 1e-13 * row_scale[pivot_row] {
            return Err(error(
                "LU factorization encountered singular or near-singular pivot",
            ));
        }

        if pivot_row != k {
            for c in k..n {
                mat.swap(k * n + c, pivot_row * n + c);
            }
            rhs.swap(k, pivot_row);
            row_scale.swap(k, pivot_row);
        }

        let pivot = mat[k * n + k];
        let (upper_rows, lower_rows) = mat.split_at_mut((k + 1) * n);
        let pivot_slice = &upper_rows[(k * n)..((k + 1) * n)];
        let rhs_k = rhs[k];
        let scale_k = row_scale[k];

        for i_rel in 0..(n - k - 1) {
            let i = k + 1 + i_rel;
            let row_i = &mut lower_rows[(i_rel * n)..((i_rel + 1) * n)];
            let factor = row_i[k] / pivot;
            if factor == 0.0 {
                continue;
            }
            if !factor.is_finite() {
                return Err(error("LU factorization produced nonfinite multiplier"));
            }
            row_scale[i] = row_scale[i].max(factor.abs() * scale_k);
            for c in (k + 1)..n {
                row_i[c] -= factor * pivot_slice[c];
            }
            rhs[i] -= factor * rhs_k;
        }
    }

    for k in (0..n).rev() {
        let mut sum = rhs[k];
        let row_k = &mat[(k * n)..((k + 1) * n)];
        for c in (k + 1)..n {
            sum -= row_k[c] * rhs[c];
        }
        let val = sum / row_k[k];
        if !val.is_finite() {
            return Err(error("LU back substitution produced nonfinite value"));
        }
        rhs[k] = val;
    }

    Ok(())
}

fn banded_lu_solve_in_place(a: &CsrMatrix, b: usize, rhs: &mut [f64]) -> Result<()> {
    let n = a.rows();
    let width = b
        .checked_mul(3)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| error("banded LU width overflow"))?;
    let total = n
        .checked_mul(width)
        .ok_or_else(|| error("banded LU storage size overflow"))?;
    let mut band = vec![0.0; total];
    let mut row_scale = vec![0.0_f64; n];

    for row in 0..n {
        let mut max_abs = 0.0_f64;
        for (col, val) in a.row_entries(row) {
            if !val.is_finite() {
                return Err(error("LU matrix contains nonfinite entry"));
            }
            if val != 0.0 {
                let offset = b + col - row;
                band[row * width + offset] = val;
                max_abs = max_abs.max(val.abs());
            }
        }
        if max_abs == 0.0 {
            return Err(error(
                "LU factorization encountered zero row (singular matrix)",
            ));
        }
        row_scale[row] = max_abs;
    }

    let two_b = 2 * b;
    for k in 0..n {
        let p_end = (k + b).min(n - 1);
        let c_end = (k + two_b + 1).min(n);

        let mut pivot_row = k;
        let mut pivot_abs = band[k * width + b].abs();
        for i in (k + 1)..=p_end {
            let candidate = band[i * width + (b + k - i)].abs();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = i;
            }
        }

        if !pivot_abs.is_finite() || pivot_abs == 0.0 || pivot_abs <= 1e-13 * row_scale[pivot_row] {
            return Err(error(
                "LU factorization encountered singular or near-singular pivot",
            ));
        }

        if pivot_row != k {
            for c in k..c_end {
                let idx_k = k * width + (b + c - k);
                let idx_p = pivot_row * width + (b + c - pivot_row);
                band.swap(idx_k, idx_p);
            }
            rhs.swap(k, pivot_row);
            row_scale.swap(k, pivot_row);
        }

        let pivot = band[k * width + b];
        let (upper_rows, lower_rows) = band.split_at_mut((k + 1) * width);
        let pivot_slice = &upper_rows[(k * width)..((k + 1) * width)];
        let rhs_k = rhs[k];
        let scale_k = row_scale[k];

        for i in (k + 1)..=p_end {
            let i_rel = i - (k + 1);
            let row_i = &mut lower_rows[(i_rel * width)..((i_rel + 1) * width)];
            let factor = row_i[b + k - i] / pivot;
            if factor == 0.0 {
                continue;
            }
            if !factor.is_finite() {
                return Err(error("LU factorization produced nonfinite multiplier"));
            }
            row_scale[i] = row_scale[i].max(factor.abs() * scale_k);
            for c in (k + 1)..c_end {
                row_i[b + c - i] -= factor * pivot_slice[b + c - k];
            }
            rhs[i] -= factor * rhs_k;
        }
    }

    for k in (0..n).rev() {
        let c_end = (k + two_b + 1).min(n);
        let row_k = &band[(k * width)..((k + 1) * width)];
        let mut sum = rhs[k];
        for c in (k + 1)..c_end {
            sum -= row_k[b + c - k] * rhs[c];
        }
        let val = sum / row_k[b];
        if !val.is_finite() {
            return Err(error("LU back substitution produced nonfinite value"));
        }
        rhs[k] = val;
    }

    Ok(())
}

/// Solve a general square linear system `A x = rhs` via RCM-reordered banded or
/// dense Gaussian elimination with partial pivoting.
///
/// Supports general non-symmetric and symmetric indefinite saddle-point
/// systems (e.g. Taylor-Hood Stokes and Raviart-Thomas). Rejects singular,
/// non-square, non-finite, and dimension-mismatched inputs.
pub fn lu_solve(a: &CsrMatrix, rhs: &[f64]) -> Result<Vec<f64>> {
    if a.rows() != a.cols() || a.rows() != rhs.len() {
        return Err(error("LU solve dimension mismatch"));
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(error("LU solve right-hand side must be finite"));
    }
    let n = a.rows();
    if n == 0 {
        return Ok(Vec::new());
    }

    let perm = cuthill_mckee_permutation(a)?;
    let a_perm = permute_csr(a, &perm)?;
    let mut rhs_perm = permute_vector(rhs, &perm)?;
    let b = bandwidth(&a_perm);

    let use_banded = b
        .checked_mul(3)
        .and_then(|v| v.checked_add(1))
        .map_or(false, |w| w < n);
    if use_banded {
        banded_lu_solve_in_place(&a_perm, b, &mut rhs_perm)?;
    } else {
        dense_lu_solve_in_place(&a_perm, &mut rhs_perm)?;
    }

    unpermute_vector(&rhs_perm, &perm)
}
