//! Matrix-free 3D `Q_p` scalar Laplace operator on conforming hexahedral meshes
//! using tensor-product sum factorization (deal.II `MatrixFree` / `FEEvaluation`
//! analogue).
//!
//! Stores only 1D Gauss-Legendre shape/derivative tables (`n_q = p + 1` points
//! per axis), per-cell symmetric `3x3` geometric tensors
//! `G = det(J) w_q J^{-1} J^{-T}` (6 entries per quadrature point), and copied
//! cell-to-global DoF lists. Action `K src` is evaluated via successive 1D
//! contractions along `x`, `y`, `z` in `O(p^4)` work per cell with zero global or
//! local stiffness matrices assembled.
//!
//! All algorithms are derived and implemented from first principles under
//! ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::hex::{HexMesh, TrilinearHex};
use crate::high_order::{gauss_legendre_1d, HexDofHandler, Lagrange1d};
use crate::lac::{CgOptions, CgReport};
use crate::{error, Error, Result};

/// Matrix-free scalar Laplace operator `-Δ` for `Q_p` (`p >= 1`) on `HexMesh`.
#[derive(Debug, Clone)]
pub struct MatrixFreeLaplaceHex {
    degree: usize,
    n_1d: usize,
    n_q_1d: usize,
    n_local_dofs: usize,
    n_q_cell: usize,
    n_dofs: usize,
    n_cells: usize,
    /// 1D shape values `V[q * n_1d + i] = l_i(x_q)`, length `n_q_1d * n_1d`.
    shape_values_1d: Vec<f64>,
    /// 1D shape derivatives `D[q * n_1d + i] = l_i'(x_q)`, length `n_q_1d * n_1d`.
    shape_derivs_1d: Vec<f64>,
    /// Symmetric `3x3` geometric factors `[g00, g01, g02, g11, g12, g22]`
    /// indexed by `cell * n_q_cell + ((qz * n_q_1d + qy) * n_q_1d + qx)`.
    geom: Vec<[f64; 6]>,
    /// Flattened cell-to-global DoF map, length `n_cells * n_local_dofs`.
    cell_dofs: Vec<usize>,
}

struct SumFactorScratch {
    local_u: Vec<f64>,
    tx_val: Vec<f64>,
    tx_der: Vec<f64>,
    ty_vv: Vec<f64>,
    ty_vd: Vec<f64>,
    ty_dv: Vec<f64>,
    q_buf0: Vec<f64>,
    q_buf1: Vec<f64>,
    q_buf2: Vec<f64>,
    sz_dv: Vec<f64>,
    sz_vd: Vec<f64>,
    sz_vv: Vec<f64>,
    sy_val: Vec<f64>,
    sy_der: Vec<f64>,
    local_r: Vec<f64>,
}

impl SumFactorScratch {
    fn new(op: &MatrixFreeLaplaceHex) -> Self {
        let m = op.n_1d;
        let n_q = op.n_q_1d;
        let x_len = m * m * n_q;
        let y_len = m * n_q * n_q;
        Self {
            local_u: vec![0.0; op.n_local_dofs],
            tx_val: vec![0.0; x_len],
            tx_der: vec![0.0; x_len],
            ty_vv: vec![0.0; y_len],
            ty_vd: vec![0.0; y_len],
            ty_dv: vec![0.0; y_len],
            q_buf0: vec![0.0; op.n_q_cell],
            q_buf1: vec![0.0; op.n_q_cell],
            q_buf2: vec![0.0; op.n_q_cell],
            sz_dv: vec![0.0; y_len],
            sz_vd: vec![0.0; y_len],
            sz_vv: vec![0.0; y_len],
            sy_val: vec![0.0; x_len],
            sy_der: vec![0.0; x_len],
            local_r: vec![0.0; op.n_local_dofs],
        }
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |acc, x| acc.hypot(*x))
}

fn validate_dofs_for_mesh(mesh: &HexMesh, dofs: &HexDofHandler) -> Result<()> {
    let n_cells = mesh.cells().len();
    if dofs.cell_dofs(n_cells).is_ok() {
        return Err(error("DoF handler does not match mesh cell count"));
    }
    let degree = dofs.fe().degree();
    let m = degree
        .checked_add(1)
        .ok_or_else(|| error("polynomial degree overflow"))?;
    let n_local = m
        .checked_mul(m)
        .and_then(|v| v.checked_mul(m))
        .ok_or_else(|| error("local DoF count overflow"))?;
    if dofs.fe().dof_count() != n_local {
        return Err(error("DoF handler element size mismatch"));
    }
    let n_dofs = dofs.dof_count();
    for c_idx in 0..n_cells {
        let local = dofs.cell_dofs(c_idx)?;
        if local.len() != n_local || local.iter().any(|&d| d >= n_dofs) {
            return Err(error("DoF handler cell layout does not match element"));
        }
    }
    let nv = mesh.vertices().len();
    if dofs.dof_points().len() < nv || dofs.dof_points()[..nv] != *mesh.vertices() {
        return Err(error("DoF handler vertices do not match mesh"));
    }
    Ok(())
}

impl MatrixFreeLaplaceHex {
    /// Build a matrix-free `Q_p` Laplace operator from a validated [`HexMesh`]
    /// and matching [`HexDofHandler`] using `n_q = p + 1` Gauss-Legendre points
    /// per coordinate axis.
    pub fn new(mesh: &HexMesh, dofs: &HexDofHandler) -> Result<Self> {
        validate_dofs_for_mesh(mesh, dofs)?;

        let degree = dofs.fe().degree();
        let n_1d = degree + 1;
        let n_q_1d = n_1d;
        let n_local_dofs = n_1d * n_1d * n_1d;
        let n_q_cell = n_q_1d * n_q_1d * n_q_1d;
        let n_cells = mesh.cells().len();
        let n_dofs = dofs.dof_count();

        let table_len = n_q_1d
            .checked_mul(n_1d)
            .ok_or_else(|| error("1D quadrature table size overflow"))?;
        let total_geom = n_cells
            .checked_mul(n_q_cell)
            .ok_or_else(|| error("geometric factor storage overflow"))?;
        let total_cell_dofs = n_cells
            .checked_mul(n_local_dofs)
            .ok_or_else(|| error("cell DoF storage overflow"))?;

        let basis = Lagrange1d::gauss_lobatto(degree)?;
        let q1d = gauss_legendre_1d(n_q_1d)?;

        let mut shape_values_1d = Vec::with_capacity(table_len);
        let mut shape_derivs_1d = Vec::with_capacity(table_len);
        for q in &q1d {
            let vals = basis.values(q.point);
            let derivs = basis.derivatives(q.point);
            if vals.len() != n_1d
                || derivs.len() != n_1d
                || vals.iter().any(|v| !v.is_finite())
                || derivs.iter().any(|v| !v.is_finite())
            {
                return Err(error("nonfinite 1D shape table entry"));
            }
            shape_values_1d.extend_from_slice(&vals);
            shape_derivs_1d.extend_from_slice(&derivs);
        }

        let mut geom = Vec::with_capacity(total_geom);
        let mut cell_dofs = Vec::with_capacity(total_cell_dofs);

        for (c_idx, cell) in mesh.cells().iter().enumerate() {
            cell_dofs.extend_from_slice(dofs.cell_dofs(c_idx)?);
            let map = TrilinearHex::new(cell.map(|v| mesh.vertices()[v.0]))?;

            for qz in &q1d {
                for qy in &q1d {
                    for qx in &q1d {
                        let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                        let j = map.jacobian(ref_pt)?;
                        let c0 = [j[0][0], j[1][0], j[2][0]];
                        let c1 = [j[0][1], j[1][1], j[2][1]];
                        let c2 = [j[0][2], j[1][2], j[2][2]];
                        let cof0 = cross3(c1, c2);
                        let cof1 = cross3(c2, c0);
                        let cof2 = cross3(c0, c1);
                        let det = dot3(c0, cof0);
                        if !det.is_finite() || det <= 0.0 {
                            return Err(error("invalid hexahedral Jacobian"));
                        }
                        let jxw = det * qx.weight * qy.weight * qz.weight;
                        let p0 = [cof0[0] / det, cof0[1] / det, cof0[2] / det];
                        let p1 = [cof1[0] / det, cof1[1] / det, cof1[2] / det];
                        let p2 = [cof2[0] / det, cof2[1] / det, cof2[2] / det];
                        let g = [
                            jxw * dot3(p0, p0),
                            jxw * dot3(p0, p1),
                            jxw * dot3(p0, p2),
                            jxw * dot3(p1, p1),
                            jxw * dot3(p1, p2),
                            jxw * dot3(p2, p2),
                        ];
                        if g.iter().any(|v| !v.is_finite()) {
                            return Err(error("nonfinite hexahedral geometric factor"));
                        }
                        geom.push(g);
                    }
                }
            }
        }

        Ok(Self {
            degree,
            n_1d,
            n_q_1d,
            n_local_dofs,
            n_q_cell,
            n_dofs,
            n_cells,
            shape_values_1d,
            shape_derivs_1d,
            geom,
            cell_dofs,
        })
    }

    /// Polynomial degree `p` of the `Q_p` space.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Total number of global degrees of freedom.
    pub fn n_dofs(&self) -> usize {
        self.n_dofs
    }

    /// Total number of hexahedral cells.
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Logical byte count of the stored 1D tables, per-cell geometric tensors,
    /// and copied cell DoF index lists.
    pub fn memory_bytes(&self) -> usize {
        let tables =
            (self.shape_values_1d.len() + self.shape_derivs_1d.len()) * std::mem::size_of::<f64>();
        let geom = self.geom.len() * std::mem::size_of::<[f64; 6]>();
        let indices = self.cell_dofs.len() * std::mem::size_of::<usize>();
        tables + geom + indices
    }

    /// Compute `dst = K src` via 3D sum factorization.
    ///
    /// Zeroes `dst` before accumulation and validates vector lengths and
    /// finiteness of inputs and outputs.
    pub fn apply(&self, src: &[f64], dst: &mut [f64]) -> Result<()> {
        let mut scratch = SumFactorScratch::new(self);
        self.apply_with_scratch(src, dst, &mut scratch)
    }

    fn apply_with_scratch(
        &self,
        src: &[f64],
        dst: &mut [f64],
        scratch: &mut SumFactorScratch,
    ) -> Result<()> {
        if src.len() != self.n_dofs || dst.len() != self.n_dofs {
            return Err(error("matrix-free vector dimension mismatch"));
        }
        if src.iter().any(|v| !v.is_finite()) {
            return Err(error("matrix-free input vector must be finite"));
        }
        dst.fill(0.0);
        for cell_idx in 0..self.n_cells {
            self.apply_cell(cell_idx, src, dst, scratch);
        }
        if dst.iter().any(|v| !v.is_finite()) {
            return Err(error("nonfinite matrix-free apply result"));
        }
        Ok(())
    }

    fn apply_cell(
        &self,
        cell_idx: usize,
        src: &[f64],
        dst: &mut [f64],
        scratch: &mut SumFactorScratch,
    ) {
        let m = self.n_1d;
        let n_q = self.n_q_1d;
        let nd = self.n_local_dofs;
        let n_q3 = self.n_q_cell;
        let dofs = &self.cell_dofs[cell_idx * nd..(cell_idx + 1) * nd];
        let cell_geom = &self.geom[cell_idx * n_q3..(cell_idx + 1) * n_q3];
        let v = &self.shape_values_1d;
        let d = &self.shape_derivs_1d;

        // 1. Gather local DoFs in lexicographic (iz, iy, ix) order.
        for i in 0..nd {
            scratch.local_u[i] = src[dofs[i]];
        }

        // 2a. Forward contraction along x: (iz, iy, ix) -> (iz, iy, qx).
        for zy in 0..(m * m) {
            let in_row = zy * m;
            let out_row = zy * n_q;
            for qx in 0..n_q {
                let tbl_row = qx * m;
                let mut sum_v = 0.0;
                let mut sum_d = 0.0;
                for ix in 0..m {
                    let u_val = scratch.local_u[in_row + ix];
                    sum_v += v[tbl_row + ix] * u_val;
                    sum_d += d[tbl_row + ix] * u_val;
                }
                scratch.tx_val[out_row + qx] = sum_v;
                scratch.tx_der[out_row + qx] = sum_d;
            }
        }

        // 2b. Forward contraction along y: (iz, iy, qx) -> (iz, qy, qx).
        scratch.ty_vv.fill(0.0);
        scratch.ty_vd.fill(0.0);
        scratch.ty_dv.fill(0.0);
        for iz in 0..m {
            for qy in 0..n_q {
                let out_row = (iz * n_q + qy) * n_q;
                for iy in 0..m {
                    let vy = v[qy * m + iy];
                    let dy = d[qy * m + iy];
                    let in_row = (iz * m + iy) * n_q;
                    for qx in 0..n_q {
                        let xv = scratch.tx_val[in_row + qx];
                        let xd = scratch.tx_der[in_row + qx];
                        scratch.ty_vv[out_row + qx] += vy * xv;
                        scratch.ty_vd[out_row + qx] += dy * xv;
                        scratch.ty_dv[out_row + qx] += vy * xd;
                    }
                }
            }
        }

        // 2c. Forward contraction along z: (iz, qy, qx) -> (qz, qy, qx).
        scratch.q_buf0.fill(0.0);
        scratch.q_buf1.fill(0.0);
        scratch.q_buf2.fill(0.0);
        let qxy = n_q * n_q;
        for qz in 0..n_q {
            let out_plane = qz * qxy;
            for iz in 0..m {
                let vz = v[qz * m + iz];
                let dz = d[qz * m + iz];
                let in_plane = iz * qxy;
                for xy in 0..qxy {
                    scratch.q_buf0[out_plane + xy] += vz * scratch.ty_dv[in_plane + xy];
                    scratch.q_buf1[out_plane + xy] += vz * scratch.ty_vd[in_plane + xy];
                    scratch.q_buf2[out_plane + xy] += dz * scratch.ty_vv[in_plane + xy];
                }
            }
        }

        // 3. Apply symmetric 3x3 geometric tensor G at each quadrature point.
        for q in 0..n_q3 {
            let g = &cell_geom[q];
            let g_xi = scratch.q_buf0[q];
            let g_eta = scratch.q_buf1[q];
            let g_zeta = scratch.q_buf2[q];
            scratch.q_buf0[q] = g[0] * g_xi + g[1] * g_eta + g[2] * g_zeta;
            scratch.q_buf1[q] = g[1] * g_xi + g[3] * g_eta + g[4] * g_zeta;
            scratch.q_buf2[q] = g[2] * g_xi + g[4] * g_eta + g[5] * g_zeta;
        }

        // 4a. Transposed contraction along z^T: (qz, qy, qx) -> (iz, qy, qx).
        scratch.sz_dv.fill(0.0);
        scratch.sz_vd.fill(0.0);
        scratch.sz_vv.fill(0.0);
        for iz in 0..m {
            let out_plane = iz * qxy;
            for qz in 0..n_q {
                let vz = v[qz * m + iz];
                let dz = d[qz * m + iz];
                let in_plane = qz * qxy;
                for xy in 0..qxy {
                    scratch.sz_dv[out_plane + xy] += vz * scratch.q_buf0[in_plane + xy];
                    scratch.sz_vd[out_plane + xy] += vz * scratch.q_buf1[in_plane + xy];
                    scratch.sz_vv[out_plane + xy] += dz * scratch.q_buf2[in_plane + xy];
                }
            }
        }

        // 4b. Transposed contraction along y^T: (iz, qy, qx) -> (iz, iy, qx).
        scratch.sy_val.fill(0.0);
        scratch.sy_der.fill(0.0);
        for iz in 0..m {
            for iy in 0..m {
                let out_row = (iz * m + iy) * n_q;
                for qy in 0..n_q {
                    let vy = v[qy * m + iy];
                    let dy = d[qy * m + iy];
                    let in_row = (iz * n_q + qy) * n_q;
                    for qx in 0..n_q {
                        scratch.sy_der[out_row + qx] += vy * scratch.sz_dv[in_row + qx];
                        scratch.sy_val[out_row + qx] +=
                            dy * scratch.sz_vd[in_row + qx] + vy * scratch.sz_vv[in_row + qx];
                    }
                }
            }
        }

        // 4c. Transposed contraction along x^T: (iz, iy, qx) -> (iz, iy, ix).
        scratch.local_r.fill(0.0);
        for zy in 0..(m * m) {
            let out_row = zy * m;
            let in_row = zy * n_q;
            for qx in 0..n_q {
                let sd = scratch.sy_der[in_row + qx];
                let sv = scratch.sy_val[in_row + qx];
                let tbl_row = qx * m;
                for ix in 0..m {
                    scratch.local_r[out_row + ix] += d[tbl_row + ix] * sd + v[tbl_row + ix] * sv;
                }
            }
        }

        // 5. Scatter-add into global destination vector.
        for i in 0..nd {
            dst[dofs[i]] += scratch.local_r[i];
        }
    }

    /// Compute the exact unassembled diagonal of `K` via tensor sum factorization.
    pub fn diagonal(&self) -> Vec<f64> {
        let m = self.n_1d;
        let n_q = self.n_q_1d;
        let nd = self.n_local_dofs;
        let n_q3 = self.n_q_cell;
        let qxy = n_q * n_q;

        let v2: Vec<f64> = self.shape_values_1d.iter().map(|&v| v * v).collect();
        let d2: Vec<f64> = self.shape_derivs_1d.iter().map(|&d| d * d).collect();
        let vd: Vec<f64> = self
            .shape_values_1d
            .iter()
            .zip(self.shape_derivs_1d.iter())
            .map(|(&v, &d)| v * d)
            .collect();

        let z_len = m * qxy;
        let y_len = m * m * n_q;
        let mut z00 = vec![0.0; z_len];
        let mut z11 = vec![0.0; z_len];
        let mut z01 = vec![0.0; z_len];
        let mut z22 = vec![0.0; z_len];
        let mut z02 = vec![0.0; z_len];
        let mut z12 = vec![0.0; z_len];
        let mut y_d2x = vec![0.0; y_len];
        let mut y_vdx = vec![0.0; y_len];
        let mut y_v2x = vec![0.0; y_len];
        let mut local_diag = vec![0.0; nd];

        let mut diag = vec![0.0; self.n_dofs];

        for cell_idx in 0..self.n_cells {
            let dofs = &self.cell_dofs[cell_idx * nd..(cell_idx + 1) * nd];
            let cell_geom = &self.geom[cell_idx * n_q3..(cell_idx + 1) * n_q3];

            z00.fill(0.0);
            z11.fill(0.0);
            z01.fill(0.0);
            z22.fill(0.0);
            z02.fill(0.0);
            z12.fill(0.0);
            for iz in 0..m {
                let out_plane = iz * qxy;
                for qz in 0..n_q {
                    let v2z = v2[qz * m + iz];
                    let d2z = d2[qz * m + iz];
                    let vdz = vd[qz * m + iz];
                    let in_plane = qz * qxy;
                    for xy in 0..qxy {
                        let g = &cell_geom[in_plane + xy];
                        z00[out_plane + xy] += v2z * g[0];
                        z11[out_plane + xy] += v2z * g[3];
                        z01[out_plane + xy] += v2z * (2.0 * g[1]);
                        z22[out_plane + xy] += d2z * g[5];
                        z02[out_plane + xy] += vdz * (2.0 * g[2]);
                        z12[out_plane + xy] += vdz * (2.0 * g[4]);
                    }
                }
            }

            y_d2x.fill(0.0);
            y_vdx.fill(0.0);
            y_v2x.fill(0.0);
            for iz in 0..m {
                for iy in 0..m {
                    let out_row = (iz * m + iy) * n_q;
                    for qy in 0..n_q {
                        let v2y = v2[qy * m + iy];
                        let d2y = d2[qy * m + iy];
                        let vdy = vd[qy * m + iy];
                        let in_row = (iz * n_q + qy) * n_q;
                        for qx in 0..n_q {
                            let idx = in_row + qx;
                            y_d2x[out_row + qx] += v2y * z00[idx];
                            y_vdx[out_row + qx] += vdy * z01[idx] + v2y * z02[idx];
                            y_v2x[out_row + qx] += d2y * z11[idx] + v2y * z22[idx] + vdy * z12[idx];
                        }
                    }
                }
            }

            local_diag.fill(0.0);
            for zy in 0..(m * m) {
                let out_row = zy * m;
                let in_row = zy * n_q;
                for qx in 0..n_q {
                    let yd2 = y_d2x[in_row + qx];
                    let yvd = y_vdx[in_row + qx];
                    let yv2 = y_v2x[in_row + qx];
                    let tbl_row = qx * m;
                    for ix in 0..m {
                        local_diag[out_row + ix] += d2[tbl_row + ix] * yd2
                            + vd[tbl_row + ix] * yvd
                            + v2[tbl_row + ix] * yv2;
                    }
                }
            }

            for i in 0..nd {
                diag[dofs[i]] += local_diag[i];
            }
        }

        diag
    }

    /// Solve the homogeneous Dirichlet system `A_c x = b_c` using Conjugate
    /// Gradient (optionally Jacobi-preconditioned) from zero initial guess.
    ///
    /// Every DoF in `constrained` is treated as an identity row and column
    /// (`x[i] = 0.0` with `b_c[i] = 0.0`). Callers needing inhomogeneous
    /// Dirichlet data `u = g` on constrained DoFs should lift `g_ext` first
    /// (`rhs_lifted = rhs - K g_ext`) and add `g_ext` back to the returned
    /// homogeneous solution.
    ///
    /// Uses the same stopping criterion as [`crate::lac::conjugate_gradient`]:
    /// `||r|| <= max(abs_tol, rel_tol * ||b_c||)` verified on the recomputed
    /// residual `b_c - A_c x`.
    pub fn solve_cg(
        &self,
        rhs: &[f64],
        constrained: &[usize],
        options: CgOptions,
        jacobi: bool,
    ) -> Result<(Vec<f64>, CgReport)> {
        if rhs.len() != self.n_dofs {
            return Err(error("CG dimension mismatch"));
        }
        if rhs.iter().any(|v| !v.is_finite())
            || !options.relative_tolerance.is_finite()
            || !options.absolute_tolerance.is_finite()
            || options.relative_tolerance < 0.0
            || options.absolute_tolerance < 0.0
        {
            return Err(error("invalid CG input or tolerance"));
        }

        let mut is_constrained = vec![false; self.n_dofs];
        for &dof in constrained {
            if dof >= self.n_dofs {
                return Err(error("constrained DoF index out of bounds"));
            }
            is_constrained[dof] = true;
        }

        let mut b = rhs.to_vec();
        for (i, &mask) in is_constrained.iter().enumerate() {
            if mask {
                b[i] = 0.0;
            }
        }

        let b_norm = norm(&b);
        if !b_norm.is_finite() {
            return Err(error("nonfinite right hand side norm"));
        }
        let threshold = options
            .absolute_tolerance
            .max(options.relative_tolerance * b_norm);
        if !threshold.is_finite() {
            return Err(error("nonfinite CG tolerance"));
        }

        let mut x = vec![0.0; self.n_dofs];
        let mut r = b.clone();
        let initial_norm = norm(&r);
        if !initial_norm.is_finite() {
            return Err(error("nonfinite initial CG residual"));
        }
        if initial_norm <= threshold {
            return Ok((
                x,
                CgReport {
                    iterations: 0,
                    residual_norm: initial_norm,
                },
            ));
        }

        let jacobi_diag = if jacobi {
            let mut diag = self.diagonal();
            for (i, &mask) in is_constrained.iter().enumerate() {
                if mask {
                    diag[i] = 1.0;
                }
            }
            if diag.iter().any(|&d| !d.is_finite() || d <= 0.0) {
                return Err(error("Jacobi diagonal must be finite and positive"));
            }
            Some(diag)
        } else {
            None
        };

        let mut scratch = SumFactorScratch::new(self);
        let mut masked = vec![0.0; self.n_dofs];
        let mut ap = vec![0.0; self.n_dofs];
        let mut z = vec![0.0; self.n_dofs];
        let mut p = vec![0.0; self.n_dofs];

        let mut rho = apply_preconditioner(&r, jacobi_diag.as_deref(), &mut z)?;
        p.copy_from_slice(&z);

        for iteration in 1..=options.max_iterations {
            self.apply_constrained(&p, &is_constrained, &mut masked, &mut ap, &mut scratch)?;
            let curvature = dot(&p, &ap);
            if !curvature.is_finite() || curvature <= 0.0 {
                return Err(error("CG breakdown: nonpositive or nonfinite curvature"));
            }
            let alpha = rho / curvature;
            if !alpha.is_finite() {
                return Err(error("CG breakdown: nonfinite step"));
            }
            for i in 0..self.n_dofs {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }

            let next = dot(&r, &r);
            if !next.is_finite() {
                return Err(error("CG breakdown: nonfinite residual"));
            }
            if next.sqrt() <= threshold {
                self.apply_constrained(&x, &is_constrained, &mut masked, &mut ap, &mut scratch)?;
                for i in 0..self.n_dofs {
                    ap[i] = b[i] - ap[i];
                }
                let actual = norm(&ap);
                if !actual.is_finite() {
                    return Err(error("CG breakdown: nonfinite true residual"));
                }
                if actual <= threshold {
                    return Ok((
                        x,
                        CgReport {
                            iterations: iteration,
                            residual_norm: actual,
                        },
                    ));
                }
                // Restart if roundoff made the recurrence optimistic.
                r.copy_from_slice(&ap);
                rho = apply_preconditioner(&r, jacobi_diag.as_deref(), &mut z)?;
                p.copy_from_slice(&z);
                continue;
            }

            let next_rho = apply_preconditioner(&r, jacobi_diag.as_deref(), &mut z)?;
            let beta = next_rho / rho;
            if !beta.is_finite() {
                return Err(error("CG breakdown: nonfinite direction coefficient"));
            }
            for i in 0..self.n_dofs {
                p[i] = z[i] + beta * p[i];
            }
            rho = next_rho;
        }

        self.apply_constrained(&x, &is_constrained, &mut masked, &mut ap, &mut scratch)?;
        for i in 0..self.n_dofs {
            ap[i] = b[i] - ap[i];
        }
        let residual = norm(&ap);
        Err(Error(format!(
            "CG did not converge after {} iterations (residual {})",
            options.max_iterations, residual
        )))
    }

    fn apply_constrained(
        &self,
        src: &[f64],
        is_constrained: &[bool],
        masked: &mut [f64],
        dst: &mut [f64],
        scratch: &mut SumFactorScratch,
    ) -> Result<()> {
        for i in 0..self.n_dofs {
            masked[i] = if is_constrained[i] { 0.0 } else { src[i] };
        }
        self.apply_with_scratch(masked, dst, scratch)?;
        for i in 0..self.n_dofs {
            if is_constrained[i] {
                dst[i] = src[i];
            }
        }
        Ok(())
    }
}

fn apply_preconditioner(r: &[f64], diag: Option<&[f64]>, z: &mut [f64]) -> Result<f64> {
    match diag {
        Some(d) => {
            for ((zi, &ri), &di) in z.iter_mut().zip(r.iter()).zip(d.iter()) {
                let val = ri / di;
                if !val.is_finite() {
                    return Err(error("nonfinite Jacobi result"));
                }
                *zi = val;
            }
        }
        None => {
            z.copy_from_slice(r);
        }
    }
    let rho = dot(r, z);
    if !rho.is_finite() || rho <= 0.0 {
        return Err(error(
            "CG breakdown: unrepresentable or nonpositive preconditioned residual",
        ));
    }
    Ok(rho)
}
