//! 3D Taylor-Hood (`Q2` velocity / `Q1` pressure) incompressible Stokes
//! assembly, Dirichlet/pin enforcement, block-triangular Schur-complement
//! preconditioned GMRES, and error evaluation on conforming `HexMesh` grids.
//!
//! All DoF mappings, cell assemblers, Schur-complement preconditioners, and
//! error norms are implemented from first principles under ADR-0002 with zero
//! external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::block_lac::{gmres_right_preconditioned, BlockCsrMatrix};
use crate::fe_system_3d::VectorHexDofHandler;
use crate::grid::CellId;
use crate::hex::{HexMesh, TrilinearHex};
use crate::high_order::{gauss_legendre_1d, FeQ3d, HexDofHandler};
use crate::lac::{
    conjugate_gradient_jacobi, CgOptions, CooBuilder, CsrMatrix, JacobiPreconditioner,
};
use crate::stokes::KrylovOptions;
use crate::{error, Result};

/// Global DoF handler for 3D Taylor-Hood (`Q2` velocity / `Q1` pressure) Stokes
/// on a conforming `HexMesh`.
///
/// Velocity DoFs occupy `0..velocity_dof_count()` using an interleaved layout
/// (`scalar_id * 3 + comp` for `comp in 0..3`, matching [`VectorHexDofHandler`]),
/// and scalar `Q1` pressure DoFs occupy
/// `velocity_dof_count()..total_dof_count()`.
#[derive(Debug, Clone)]
pub struct Stokes3dDofHandler {
    velocity: VectorHexDofHandler,
    pressure: HexDofHandler,
    velocity_boundary_dofs: Vec<usize>,
    total_dofs: usize,
    n_cells: usize,
    n_vertices: usize,
}

impl Stokes3dDofHandler {
    /// Construct a Taylor-Hood `Q2`-`Q1` DoF handler on `mesh`.
    pub fn new(mesh: &HexMesh) -> Result<Self> {
        let velocity = VectorHexDofHandler::new(mesh, 2, 3)?;
        let pressure = HexDofHandler::new(mesh, 1)?;
        let total_dofs = velocity
            .dof_count()
            .checked_add(pressure.dof_count())
            .ok_or_else(|| error("Stokes 3D total DoF count overflow"))?;
        let velocity_boundary_dofs = velocity
            .all_boundary_dofs()
            .into_iter()
            .map(|(gdof, _)| gdof)
            .collect();
        Ok(Self {
            velocity,
            pressure,
            velocity_boundary_dofs,
            total_dofs,
            n_cells: mesh.cells().len(),
            n_vertices: mesh.vertices().len(),
        })
    }

    /// Total number of velocity DoFs `n_u = 3 * n_scalar_q2`.
    pub fn velocity_dof_count(&self) -> usize {
        self.velocity.dof_count()
    }

    /// Total number of pressure DoFs `n_p`.
    pub fn pressure_dof_count(&self) -> usize {
        self.pressure.dof_count()
    }

    /// Combined global DoF count `n_u + n_p`.
    pub fn total_dof_count(&self) -> usize {
        self.total_dofs
    }

    /// Interleaved vector `Q2` velocity DoF handler (`0..velocity_dof_count()`).
    pub fn velocity_dofs(&self) -> &VectorHexDofHandler {
        &self.velocity
    }

    /// Underlying scalar `Q2` velocity DoF handler.
    pub fn velocity_scalar_dofs(&self) -> &HexDofHandler {
        self.velocity.scalar_dofs()
    }

    /// Scalar `Q1` pressure DoF handler (local pressure indices `0..pressure_dof_count()`,
    /// stored in the global Stokes system with offset `velocity_dof_count()`).
    pub fn pressure_dofs(&self) -> &HexDofHandler {
        &self.pressure
    }

    /// Interleaved global velocity DoF indices on `cell` in `0..velocity_dof_count()`.
    pub fn cell_velocity_dofs(&self, cell: usize) -> Result<Vec<usize>> {
        self.velocity.cell_dofs(cell)
    }

    /// Global Stokes pressure DoF indices on `cell`, offset by `velocity_dof_count()`.
    pub fn cell_pressure_dofs(&self, cell: usize) -> Result<Vec<usize>> {
        let offset = self.velocity.dof_count();
        let local = self.pressure.cell_dofs(cell)?;
        let mut out = Vec::with_capacity(local.len());
        for &p_dof in local {
            let global = offset
                .checked_add(p_dof)
                .ok_or_else(|| error("global pressure DoF index overflow"))?;
            out.push(global);
        }
        Ok(out)
    }

    /// All velocity boundary global DoFs (interleaved, ascending), derived from
    /// [`HexDofHandler::boundary_dofs`].
    pub fn velocity_boundary_dofs(&self) -> &[usize] {
        &self.velocity_boundary_dofs
    }

    fn validate_mesh(&self, mesh: &HexMesh) -> Result<()> {
        if mesh.cells().len() != self.n_cells
            || mesh.vertices().len() != self.n_vertices
            || &self.pressure.dof_points()[..self.n_vertices] != mesh.vertices()
            || &self.velocity.scalar_dofs().dof_points()[..self.n_vertices] != mesh.vertices()
        {
            return Err(error("mesh does not match Stokes3dDofHandler"));
        }
        for (c_idx, cell) in mesh.cells().iter().enumerate() {
            let p_cell = self.pressure.cell_dofs(c_idx)?;
            if p_cell.len() != 8
                || p_cell[0] != cell[0].0
                || p_cell[1] != cell[1].0
                || p_cell[2] != cell[3].0
                || p_cell[3] != cell[2].0
                || p_cell[4] != cell[4].0
                || p_cell[5] != cell[5].0
                || p_cell[6] != cell[7].0
                || p_cell[7] != cell[6].0
            {
                return Err(error("mesh topology does not match Stokes3dDofHandler"));
            }
        }
        Ok(())
    }
}

struct Stokes3dQuadPoint {
    ref_pt: Point3,
    weight: f64,
    u_values: Vec<f64>,
    u_rgrads: Vec<[f64; 3]>,
    p_values: Vec<f64>,
}

fn build_stokes_3d_quadrature_table(
    fe_u: &FeQ3d,
    fe_p: &FeQ3d,
    q_order_1d: usize,
) -> Result<Vec<Stokes3dQuadPoint>> {
    let q1d = gauss_legendre_1d(q_order_1d)?;
    let n_pts = q1d
        .len()
        .checked_mul(q1d.len())
        .and_then(|v| v.checked_mul(q1d.len()))
        .ok_or_else(|| error("quadrature point count overflow"))?;
    let mut table = Vec::with_capacity(n_pts);
    for qz in &q1d {
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                let weight = qx.weight * qy.weight * qz.weight;
                table.push(Stokes3dQuadPoint {
                    ref_pt,
                    weight,
                    u_values: fe_u.shape_values(ref_pt),
                    u_rgrads: fe_u.reference_gradients(ref_pt),
                    p_values: fe_p.shape_values(ref_pt),
                });
            }
        }
    }
    Ok(table)
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn hex_cofactors_and_jxw(
    map: &TrilinearHex,
    ref_pt: Point3,
    weight: f64,
) -> Result<([[f64; 3]; 3], f64, f64)> {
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
    let jxw = det * weight;
    if !jxw.is_finite() || jxw <= 0.0 {
        return Err(error("invalid quadrature weight"));
    }
    Ok(([cof0, cof1, cof2], det, jxw))
}

fn mapped_hex_point_with_grads(
    map: &TrilinearHex,
    q: &Stokes3dQuadPoint,
    u_pgrads: &mut [[f64; 3]],
) -> Result<(Point3, f64)> {
    let phys = map.map(q.ref_pt)?;
    let ([cof0, cof1, cof2], det, jxw) = hex_cofactors_and_jxw(map, q.ref_pt, q.weight)?;
    for (dst, g) in u_pgrads.iter_mut().zip(q.u_rgrads.iter()) {
        let gx = (g[0] * cof0[0] + g[1] * cof1[0] + g[2] * cof2[0]) / det;
        let gy = (g[0] * cof0[1] + g[1] * cof1[1] + g[2] * cof2[1]) / det;
        let gz = (g[0] * cof0[2] + g[1] * cof1[2] + g[2] * cof2[2]) / det;
        if !gx.is_finite() || !gy.is_finite() || !gz.is_finite() {
            return Err(error("nonfinite physical shape gradient"));
        }
        *dst = [gx, gy, gz];
    }
    Ok((phys, jxw))
}

/// Assemble the 3D Taylor-Hood (`Q2`-`Q1`) Stokes saddle-point system
/// `int_Omega nu grad(u) : grad(v) dx - int_Omega p div(v) dx - int_Omega q div(u) dx = int_Omega f . v dx`
/// on `mesh` using `3x3x3` Gauss-Legendre quadrature (`gauss_legendre_1d(3)`).
pub fn assemble_stokes_3d<F: Fn(Point3) -> [f64; 3]>(
    mesh: &HexMesh,
    dofs: &Stokes3dDofHandler,
    viscosity: f64,
    body_force: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    dofs.validate_mesh(mesh)?;
    if !viscosity.is_finite() || viscosity <= 0.0 {
        return Err(error("Stokes viscosity must be finite and positive"));
    }

    let fe_u = dofs.velocity_scalar_dofs().fe();
    let fe_p = dofs.pressure_dofs().fe();
    let qtable = build_stokes_3d_quadrature_table(fe_u, fe_p, 3)?;

    let nd_u_scalar = fe_u.dof_count();
    let nd_u = nd_u_scalar
        .checked_mul(3)
        .ok_or_else(|| error("local velocity DoF count overflow"))?;
    let nd_p = fe_p.dof_count();
    let kuu_len = nd_u_scalar
        .checked_mul(nd_u_scalar)
        .ok_or_else(|| error("local velocity matrix size overflow"))?;
    let bup_len = nd_u
        .checked_mul(nd_p)
        .ok_or_else(|| error("local velocity-pressure matrix size overflow"))?;

    let total = dofs.total_dof_count();
    let mut coo = CooBuilder::new(total, total);
    let mut rhs = vec![0.0; total];
    let mut k_scalar_uu = vec![0.0; kuu_len];
    let mut b_up = vec![0.0; bup_len];
    let mut f_local = vec![0.0; nd_u];
    let mut u_pgrads = vec![[0.0; 3]; nd_u_scalar];

    for c_idx in 0..mesh.cells().len() {
        let map = mesh.hex(CellId(c_idx))?;
        let u_dofs = dofs.cell_velocity_dofs(c_idx)?;
        let p_dofs = dofs.cell_pressure_dofs(c_idx)?;

        k_scalar_uu.fill(0.0);
        b_up.fill(0.0);
        f_local.fill(0.0);

        for q in &qtable {
            let (phys, jxw) = mapped_hex_point_with_grads(&map, q, &mut u_pgrads)?;
            let f_val = body_force(phys);
            if f_val.iter().any(|v| !v.is_finite()) {
                return Err(error("body force returned a nonfinite value"));
            }

            for i in 0..nd_u_scalar {
                let row_base = 3 * i;
                for comp in 0..3 {
                    f_local[row_base + comp] += f_val[comp] * q.u_values[i] * jxw;
                }

                let gi = u_pgrads[i];
                for j in i..nd_u_scalar {
                    k_scalar_uu[i * nd_u_scalar + j] += viscosity * dot3(gi, u_pgrads[j]) * jxw;
                }
                for kp in 0..nd_p {
                    let pk = q.p_values[kp];
                    for comp in 0..3 {
                        b_up[(row_base + comp) * nd_p + kp] -= pk * gi[comp] * jxw;
                    }
                }
            }
        }

        for i in 0..nd_u_scalar {
            for j in (i + 1)..nd_u_scalar {
                k_scalar_uu[j * nd_u_scalar + i] = k_scalar_uu[i * nd_u_scalar + j];
            }
        }

        for i in 0..nd_u_scalar {
            let base = 3 * i;
            let r0 = u_dofs[base];
            let r1 = u_dofs[base + 1];
            let r2 = u_dofs[base + 2];
            rhs[r0] += f_local[base];
            rhs[r1] += f_local[base + 1];
            rhs[r2] += f_local[base + 2];
            if !rhs[r0].is_finite() || !rhs[r1].is_finite() || !rhs[r2].is_finite() {
                return Err(error("nonfinite assembled right hand side"));
            }
            for j in 0..nd_u_scalar {
                let val = k_scalar_uu[i * nd_u_scalar + j];
                let c_base = 3 * j;
                coo.add(r0, u_dofs[c_base], val)?;
                coo.add(r1, u_dofs[c_base + 1], val)?;
                coo.add(r2, u_dofs[c_base + 2], val)?;
            }
            for kp in 0..nd_p {
                let pg = p_dofs[kp];
                let bx = b_up[base * nd_p + kp];
                let by = b_up[(base + 1) * nd_p + kp];
                let bz = b_up[(base + 2) * nd_p + kp];
                coo.add(r0, pg, bx)?;
                coo.add(pg, r0, bx)?;
                coo.add(r1, pg, by)?;
                coo.add(pg, r1, by)?;
                coo.add(r2, pg, bz)?;
                coo.add(pg, r2, bz)?;
            }
        }
    }

    Ok((coo.into_csr()?, rhs))
}

/// Apply Dirichlet boundary conditions on all velocity boundary DoFs and pin
/// pressure DoF `0` (global index `dofs.velocity_dof_count()`) to
/// `pressure_pin_value` to remove the constant pressure nullspace.
pub fn apply_stokes_dirichlet_3d<G: Fn(Point3) -> [f64; 3]>(
    matrix: &CsrMatrix,
    rhs: &[f64],
    dofs: &Stokes3dDofHandler,
    exact_u: G,
    pressure_pin_value: f64,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let total = dofs.total_dof_count();
    if matrix.rows() != total || matrix.cols() != total || rhs.len() != total {
        return Err(error("Stokes 3D Dirichlet dimension mismatch"));
    }
    if !pressure_pin_value.is_finite() {
        return Err(error("pressure pin value must be finite"));
    }
    if dofs.pressure_dof_count() == 0 {
        return Err(error(
            "Stokes 3D system must have at least one pressure DoF",
        ));
    }

    let scalar_pts = dofs.velocity_scalar_dofs().dof_points();
    let boundary_dofs = dofs.velocity_boundary_dofs();
    let mut constraints = Vec::with_capacity(boundary_dofs.len() + 1);

    for &gdof in boundary_dofs {
        let comp = gdof % 3;
        let pt = scalar_pts[gdof / 3];
        let val = exact_u(pt)[comp];
        if !val.is_finite() {
            return Err(error(
                "velocity boundary condition returned a nonfinite value",
            ));
        }
        constraints.push((gdof, val));
    }
    constraints.push((dofs.velocity_dof_count(), pressure_pin_value));

    matrix.with_dirichlet(rhs, &constraints)
}

/// Assemble the consistent `Q1` pressure mass matrix `M_p` (`n_p x n_p`) on
/// `mesh` using `3x3x3` Gauss-Legendre quadrature for Schur-complement
/// preconditioning (`S ~ (1 / nu) M_p`).
pub fn assemble_pressure_mass_3d(mesh: &HexMesh, dofs: &Stokes3dDofHandler) -> Result<CsrMatrix> {
    dofs.validate_mesh(mesh)?;
    let fe_p = dofs.pressure_dofs().fe();
    let q1d = gauss_legendre_1d(3)?;
    let n_pts = q1d
        .len()
        .checked_mul(q1d.len())
        .and_then(|v| v.checked_mul(q1d.len()))
        .ok_or_else(|| error("quadrature point count overflow"))?;
    let mut qtable = Vec::with_capacity(n_pts);
    for qz in &q1d {
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                qtable.push((
                    ref_pt,
                    qx.weight * qy.weight * qz.weight,
                    fe_p.shape_values(ref_pt),
                ));
            }
        }
    }

    let nd_p = fe_p.dof_count();
    let mp_len = nd_p
        .checked_mul(nd_p)
        .ok_or_else(|| error("local pressure mass matrix size overflow"))?;
    let n_p = dofs.pressure_dof_count();
    let mut coo = CooBuilder::new(n_p, n_p);
    let mut mp_local = vec![0.0; mp_len];

    for c_idx in 0..mesh.cells().len() {
        let map = mesh.hex(CellId(c_idx))?;
        let p_dofs = dofs.pressure_dofs().cell_dofs(c_idx)?;
        mp_local.fill(0.0);

        for (ref_pt, weight, p_vals) in &qtable {
            let (_, _, jxw) = hex_cofactors_and_jxw(&map, *ref_pt, *weight)?;
            for i in 0..nd_p {
                let wi = p_vals[i] * jxw;
                for j in i..nd_p {
                    mp_local[i * nd_p + j] += wi * p_vals[j];
                }
            }
        }

        for i in 0..nd_p {
            for j in (i + 1)..nd_p {
                mp_local[j * nd_p + i] = mp_local[i * nd_p + j];
            }
        }

        for i in 0..nd_p {
            let r = p_dofs[i];
            for j in 0..nd_p {
                coo.add(r, p_dofs[j], mp_local[i * nd_p + j])?;
            }
        }
    }

    coo.into_csr()
}

fn split_stokes_blocks(matrix: &CsrMatrix, n_u: usize, n_p: usize) -> Result<BlockCsrMatrix> {
    let total = n_u
        .checked_add(n_p)
        .ok_or_else(|| error("Stokes 3D block dimension overflow"))?;
    if matrix.rows() != total || matrix.cols() != total {
        return Err(error("Stokes 3D matrix dimension mismatch"));
    }
    let mut coo_uu = CooBuilder::new(n_u, n_u);
    let mut coo_up = CooBuilder::new(n_u, n_p);
    let mut coo_pu = CooBuilder::new(n_p, n_u);
    let mut coo_pp = CooBuilder::new(n_p, n_p);

    for row in 0..n_u {
        for (col, val) in matrix.row_entries(row) {
            if col < n_u {
                coo_uu.add(row, col, val)?;
            } else {
                coo_up.add(row, col - n_u, val)?;
            }
        }
    }
    for row in n_u..total {
        let p_row = row - n_u;
        for (col, val) in matrix.row_entries(row) {
            if col < n_u {
                coo_pu.add(p_row, col, val)?;
            } else {
                coo_pp.add(p_row, col - n_u, val)?;
            }
        }
    }

    BlockCsrMatrix::new(
        vec![n_u, n_p],
        vec![n_u, n_p],
        vec![
            vec![Some(coo_uu.into_csr()?), Some(coo_up.into_csr()?)],
            vec![Some(coo_pu.into_csr()?), Some(coo_pp.into_csr()?)],
        ],
    )
}

/// Block-upper-triangular Schur-complement preconditioner for 3D Taylor-Hood
/// Stokes systems partitioned as a 2x2 [`BlockCsrMatrix`]:
///
/// ```text
/// P = [ A_uu   A_up ]
///     [  0    S_hat ]
/// ```
///
/// where `A_uu` is the Dirichlet-constrained velocity stiffness block and
/// `S_hat` acts as `1` on pinned pressure DoF `0` and `-(1 / nu) M_p` on the
/// free pressure space. Both diagonal blocks are inverted via
/// Jacobi-preconditioned conjugate gradients.
#[derive(Debug, Clone)]
pub struct Stokes3dSchurPreconditioner {
    block_matrix: BlockCsrMatrix,
    jacobi_u: JacobiPreconditioner,
    m_p_pinned: CsrMatrix,
    jacobi_p: JacobiPreconditioner,
    viscosity: f64,
    n_u: usize,
    n_p: usize,
    cg_opts_u: CgOptions,
    cg_opts_p: CgOptions,
}

impl Stokes3dSchurPreconditioner {
    /// Construct a block-triangular Schur-complement preconditioner from the
    /// 2x2 Stokes [`BlockCsrMatrix`], `Q1` `pressure_mass`, and `viscosity`.
    pub fn new(
        block_matrix: BlockCsrMatrix,
        pressure_mass: &CsrMatrix,
        viscosity: f64,
    ) -> Result<Self> {
        if block_matrix.n_block_rows() != 2 || block_matrix.n_block_cols() != 2 {
            return Err(error("Stokes preconditioner requires a 2x2 BlockCsrMatrix"));
        }
        if block_matrix.row_sizes() != block_matrix.col_sizes() {
            return Err(error("Stokes BlockCsrMatrix must have square block sizes"));
        }
        if !viscosity.is_finite() || viscosity <= 0.0 {
            return Err(error("Stokes viscosity must be finite and positive"));
        }

        let n_u = block_matrix.row_sizes()[0];
        let n_p = block_matrix.row_sizes()[1];
        if n_p == 0 || pressure_mass.rows() != n_p || pressure_mass.cols() != n_p {
            return Err(error("pressure mass matrix dimension mismatch"));
        }

        let a_uu = block_matrix
            .block(0, 0)?
            .ok_or_else(|| error("missing velocity stiffness block A_uu"))?;
        let jacobi_u = JacobiPreconditioner::new(a_uu)?;

        let zero_p_rhs = vec![0.0; n_p];
        let (m_p_pinned, _) = pressure_mass.with_dirichlet(&zero_p_rhs, &[(0, 0.0)])?;
        let jacobi_p = JacobiPreconditioner::new(&m_p_pinned)?;

        let cg_opts_u = CgOptions {
            max_iterations: n_u.saturating_mul(20).max(1000),
            relative_tolerance: 1e-12,
            absolute_tolerance: 1e-14,
        };
        let cg_opts_p = CgOptions {
            max_iterations: n_p.saturating_mul(20).max(1000),
            relative_tolerance: 1e-12,
            absolute_tolerance: 1e-14,
        };

        Ok(Self {
            block_matrix,
            jacobi_u,
            m_p_pinned,
            jacobi_p,
            viscosity,
            n_u,
            n_p,
            cg_opts_u,
            cg_opts_p,
        })
    }

    /// Apply `P^{-1} v` to a flat Stokes vector `v = [v_u, v_p]`.
    pub fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
        if v.len() != self.n_u + self.n_p {
            return Err(error("Stokes 3D preconditioner dimension mismatch"));
        }
        if v.iter().any(|val| !val.is_finite()) {
            return Err(error("Stokes 3D preconditioner input must be finite"));
        }

        let v_u = &v[..self.n_u];
        let v_p = &v[self.n_u..];

        let (mut z_p, _) =
            conjugate_gradient_jacobi(&self.m_p_pinned, v_p, &self.jacobi_p, self.cg_opts_p)?;
        // Pinned DoF 0 carries unit diagonal (+1) in both the Dirichlet-constrained
        // Stokes matrix and m_p_pinned; free pressure DoFs scale by -viscosity so
        // (-B A_uu^{-1} B^T) S_hat^{-1} has positive eigenvalues clustered near 1.
        for val in z_p.iter_mut().skip(1) {
            *val *= -self.viscosity;
            if !val.is_finite() {
                return Err(error("nonfinite Schur pressure preconditioned entry"));
            }
        }

        let mut rhs_u = v_u.to_vec();
        if let Some(a_up) = self.block_matrix.block(0, 1)? {
            let coupling = a_up.mul(&z_p)?;
            for (dst, &c) in rhs_u.iter_mut().zip(coupling.iter()) {
                *dst -= c;
            }
            if rhs_u.iter().any(|val| !val.is_finite()) {
                return Err(error("nonfinite Schur velocity coupling"));
            }
        }

        let a_uu = self
            .block_matrix
            .block(0, 0)?
            .ok_or_else(|| error("missing velocity stiffness block A_uu"))?;
        let (z_u, _) = conjugate_gradient_jacobi(a_uu, &rhs_u, &self.jacobi_u, self.cg_opts_u)?;

        let mut z = Vec::with_capacity(self.n_u + self.n_p);
        z.extend_from_slice(&z_u);
        z.extend_from_slice(&z_p);
        Ok(z)
    }
}

/// Solve the Dirichlet-constrained, pressure-pinned 3D Stokes system
/// `matrix * x = rhs` using right-preconditioned restarted GMRES from
/// [`crate::block_lac`] with a block-triangular Schur-complement preconditioner
/// (`BlockCsrMatrix` + [`Stokes3dSchurPreconditioner`]).
///
/// Returns `(solution, iterations, residual_norm)`.
pub fn solve_stokes_3d_schur(
    matrix: &CsrMatrix,
    rhs: &[f64],
    dofs: &Stokes3dDofHandler,
    viscosity: f64,
    pressure_mass: &CsrMatrix,
    tol: f64,
    max_iters: usize,
) -> Result<(Vec<f64>, usize, f64)> {
    let total = dofs.total_dof_count();
    let n_u = dofs.velocity_dof_count();
    let n_p = dofs.pressure_dof_count();
    if matrix.rows() != total || matrix.cols() != total || rhs.len() != total {
        return Err(error("Stokes 3D solver matrix/RHS dimension mismatch"));
    }
    if n_p == 0 || pressure_mass.rows() != n_p || pressure_mass.cols() != n_p {
        return Err(error("Stokes 3D pressure mass matrix dimension mismatch"));
    }
    if !viscosity.is_finite() || viscosity <= 0.0 {
        return Err(error("Stokes viscosity must be finite and positive"));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(error(
            "Stokes solver tolerance must be finite and nonnegative",
        ));
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(error("Stokes right hand side must be finite"));
    }

    let block_matrix = split_stokes_blocks(matrix, n_u, n_p)?;
    let precond = Stokes3dSchurPreconditioner::new(block_matrix, pressure_mass, viscosity)?;
    let options = KrylovOptions {
        max_iterations: max_iters,
        relative_tolerance: tol,
        absolute_tolerance: (tol * 1e-3).min(1e-14),
    };
    let restart = total.min(100).max(1);
    let (sol, report) =
        gmres_right_preconditioned(matrix, rhs, |v| precond.apply(v), restart, options)?;
    Ok((sol, report.iterations, report.residual_norm))
}

/// Compute `(vel_l2, vel_h1_seminorm, pres_l2)` errors for a 3D Taylor-Hood
/// (`Q2`-`Q1`) Stokes solution `[u_dofs..., p_dofs...]`, where `exact_grad_u(p)[c]`
/// is `grad(u_c)(p)`. Uses `4x4x4` Gauss-Legendre quadrature (`gauss_legendre_1d(4)`).
pub fn stokes_3d_errors<U, GU, P>(
    mesh: &HexMesh,
    dofs: &Stokes3dDofHandler,
    solution: &[f64],
    exact_u: U,
    exact_grad_u: GU,
    exact_p: P,
) -> Result<(f64, f64, f64)>
where
    U: Fn(Point3) -> [f64; 3],
    GU: Fn(Point3) -> [[f64; 3]; 3],
    P: Fn(Point3) -> f64,
{
    dofs.validate_mesh(mesh)?;
    if solution.len() != dofs.total_dof_count() || solution.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid Stokes 3D solution vector"));
    }

    let fe_u = dofs.velocity_scalar_dofs().fe();
    let fe_p = dofs.pressure_dofs().fe();
    let qtable = build_stokes_3d_quadrature_table(fe_u, fe_p, 4)?;
    let nd_u_scalar = fe_u.dof_count();
    let nd_p = fe_p.dof_count();
    let mut u_pgrads = vec![[0.0; 3]; nd_u_scalar];

    let mut vel_l2_sq = 0.0;
    let mut vel_h1_sq = 0.0;
    let mut pres_l2_sq = 0.0;

    for c_idx in 0..mesh.cells().len() {
        let map = mesh.hex(CellId(c_idx))?;
        let u_dofs = dofs.cell_velocity_dofs(c_idx)?;
        let p_dofs = dofs.cell_pressure_dofs(c_idx)?;

        for q in &qtable {
            let (phys, jxw) = mapped_hex_point_with_grads(&map, q, &mut u_pgrads)?;

            let mut uh = [0.0; 3];
            let mut gh = [[0.0; 3]; 3];
            for i in 0..nd_u_scalar {
                let val = q.u_values[i];
                let grad = u_pgrads[i];
                let base = 3 * i;
                for comp in 0..3 {
                    let ui = solution[u_dofs[base + comp]];
                    uh[comp] += ui * val;
                    for axis in 0..3 {
                        gh[comp][axis] += ui * grad[axis];
                    }
                }
            }

            let mut ph = 0.0;
            for kp in 0..nd_p {
                ph += solution[p_dofs[kp]] * q.p_values[kp];
            }

            let eu = exact_u(phys);
            let egu = exact_grad_u(phys);
            let ep = exact_p(phys);
            if eu.iter().any(|v| !v.is_finite())
                || egu.iter().flatten().any(|v| !v.is_finite())
                || !ep.is_finite()
            {
                return Err(error("exact Stokes solution returned a nonfinite value"));
            }

            let mut du_sq = 0.0;
            let mut dg_sq = 0.0;
            for comp in 0..3 {
                let du = uh[comp] - eu[comp];
                du_sq += du * du;
                for axis in 0..3 {
                    let dg = gh[comp][axis] - egu[comp][axis];
                    dg_sq += dg * dg;
                }
            }
            let dp = ph - ep;

            vel_l2_sq += du_sq * jxw;
            vel_h1_sq += dg_sq * jxw;
            pres_l2_sq += dp * dp * jxw;
        }
    }

    if !vel_l2_sq.is_finite() || !vel_h1_sq.is_finite() || !pres_l2_sq.is_finite() {
        return Err(error("nonfinite integrated Stokes 3D error"));
    }
    Ok((vel_l2_sq.sqrt(), vel_h1_sq.sqrt(), pres_l2_sq.sqrt()))
}
