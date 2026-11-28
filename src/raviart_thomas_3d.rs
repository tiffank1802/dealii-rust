//! Lowest-order `H(div)` Raviart-Thomas (`RT0`–`DG0`) face elements on
//! conforming 3D hexahedral meshes ([`HexMesh`]).
//!
//! Solves the 3D mixed Poisson / Darcy problem:
//!
//! ```text
//! u + grad p = 0,   div u = f   in Omega,
//! p = g                         on dOmega,
//! ```
//!
//! in the symmetric indefinite saddle-point weak form: find
//! `(u_h, p_h) in RT0 x DG0` such that
//!
//! ```text
//! int_Omega u_h . v_h dx - int_Omega p_h (div v_h) dx = -int_dOmega g (v_h . n) ds,
//! -int_Omega (div u_h) q_h dx                         = -int_Omega f q_h dx.
//! ```
//!
//! Implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::grid::CellId;
use crate::hex::{HexMesh, TrilinearHex, HEX_FACE_VERTICES};
use crate::high_order::gauss_legendre_1d;
use crate::lac::{CooBuilder, CsrMatrix};
use crate::nedelec_3d::Nedelec3dDofHandler;
use crate::{error, Result};
use std::collections::BTreeMap;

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

fn check_finite_point(p: Point3) -> Result<()> {
    if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
        return Err(error("point coordinates must be finite"));
    }
    Ok(())
}

fn validate_signs(signs: [f64; 6]) -> Result<()> {
    for &s in &signs {
        if s != 1.0 && s != -1.0 {
            return Err(error("RT0 3D orientation signs must be +1 or -1"));
        }
    }
    Ok(())
}

fn validate_full_solution(sol: &[f64], total_dofs: usize) -> Result<()> {
    if sol.len() != total_dofs {
        return Err(error("RT0 3D solution vector length mismatch"));
    }
    if sol.iter().any(|v| !v.is_finite()) {
        return Err(error("RT0 3D solution vector must be finite"));
    }
    Ok(())
}

fn validate_velocity_or_solution(
    sol: &[f64],
    velocity_dofs: usize,
    total_dofs: usize,
) -> Result<()> {
    if sol.len() != velocity_dofs && sol.len() != total_dofs {
        return Err(error("RT0 3D velocity or solution vector length mismatch"));
    }
    if sol.iter().any(|v| !v.is_finite()) {
        return Err(error("RT0 3D vector must be finite"));
    }
    Ok(())
}

/// Evaluate the 6 reference `RT0` basis vectors `\hat{\phi}_i` on `[0, 1]^3`,
/// ordered to match [`HEX_FACE_VERTICES`] and normalized so that outward normal
/// flux satisfies `\int_{F_j} \hat{\phi}_i \cdot \hat{n}_j ds = \delta_{ij}`:
///
/// - face 0 (`x = 0`, outward `-e_x`): `(-(1 - x), 0, 0)`
/// - face 1 (`x = 1`, outward `+e_x`): `(x, 0, 0)`
/// - face 2 (`y = 0`, outward `-e_y`): `(0, -(1 - y), 0)`
/// - face 3 (`y = 1`, outward `+e_y`): `(0, y, 0)`
/// - face 4 (`z = 0`, outward `-e_z`): `(0, 0, -(1 - z))`
/// - face 5 (`z = 1`, outward `+e_z`): `(0, 0, z)`
pub fn reference_basis_values(p: Point3) -> [[f64; 3]; 6] {
    [
        [-(1.0 - p.x), 0.0, 0.0],
        [p.x, 0.0, 0.0],
        [0.0, -(1.0 - p.y), 0.0],
        [0.0, p.y, 0.0],
        [0.0, 0.0, -(1.0 - p.z)],
        [0.0, 0.0, p.z],
    ]
}

/// Constant divergences `\hat{\operatorname{div}}(\hat{\phi}_i) = 1.0` of the
/// 6 reference `RT0` basis functions on `[0, 1]^3`.
pub fn reference_basis_divergences() -> [f64; 6] {
    [1.0; 6]
}

/// Evaluate physical `RT0` basis values via the contravariant Piola transform
/// `\phi_i = (s_i / det(J)) J \hat{\phi}_i`, physical divergences
/// `div(\phi_i) = s_i / det(J)`, and `det(J)` on `hex` at `ref_pt`.
pub fn cell_basis_values_and_divergences(
    hex: &TrilinearHex,
    signs: [f64; 6],
    ref_pt: Point3,
) -> Result<([[f64; 3]; 6], [f64; 6], f64)> {
    check_finite_point(ref_pt)?;
    validate_signs(signs)?;

    let j = hex.jacobian(ref_pt)?;
    let k0 = [j[0][0], j[1][0], j[2][0]];
    let k1 = [j[0][1], j[1][1], j[2][1]];
    let k2 = [j[0][2], j[1][2], j[2][2]];
    let det = dot3(k0, cross3(k1, k2));
    if !det.is_finite() || det <= 0.0 {
        return Err(error("non-positive hex Jacobian determinant in RT0 3D"));
    }
    let inv_det = 1.0 / det;

    let ref_vals = reference_basis_values(ref_pt);
    let ref_divs = reference_basis_divergences();
    let mut vals = [[0.0; 3]; 6];
    let mut divs = [0.0; 6];

    for i in 0..6 {
        let s = signs[i] * inv_det;
        let hv = ref_vals[i];
        for d in 0..3 {
            let v = s * (j[d][0] * hv[0] + j[d][1] * hv[1] + j[d][2] * hv[2]);
            if !v.is_finite() {
                return Err(error("nonfinite RT0 3D physical basis value"));
            }
            vals[i][d] = v;
        }
        let div_val = s * ref_divs[i];
        if !div_val.is_finite() {
            return Err(error("nonfinite RT0 3D physical basis divergence"));
        }
        divs[i] = div_val;
    }

    Ok((vals, divs, det))
}

fn combine_cell_velocity(
    basis: &[[f64; 3]; 6],
    u_dofs: [usize; 6],
    sol: &[f64],
) -> Result<[f64; 3]> {
    let mut out = [0.0; 3];
    for i in 0..6 {
        let coeff = sol[u_dofs[i]];
        out[0] += coeff * basis[i][0];
        out[1] += coeff * basis[i][1];
        out[2] += coeff * basis[i][2];
    }
    if !out[0].is_finite() || !out[1].is_finite() || !out[2].is_finite() {
        return Err(error("nonfinite RT0 3D velocity evaluation"));
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct FaceBuildEntry {
    dof: usize,
    owner_cell: usize,
    owner_oriented: [usize; 4],
    count: usize,
}

/// Global DoF handler for 3D lowest-order `H(div)` Raviart-Thomas face elements
/// (`RT0`–`DG0`) on [`HexMesh`].
///
/// - Velocity flux DoFs `0..velocity_dof_count()` correspond to unique mesh
///   faces keyed by their sorted 4-vertex tuple. On each face, the cell with
///   the smaller cell index has outward sign `+1.0`, its neighbor cell has
///   inward sign `-1.0`, and boundary faces have outward sign `+1.0`.
/// - Cell-constant `DG0` pressure DoFs occupy
///   `velocity_dof_count()..total_dof_count()`.
#[derive(Debug, Clone)]
pub struct Rt0HexDofHandler {
    n_vertices: usize,
    n_faces: usize,
    n_cells: usize,
    total_dofs: usize,
    faces: Vec<[usize; 4]>,
    cell_velocity_dofs: Vec<[usize; 6]>,
    cell_velocity_signs: Vec<[f64; 6]>,
    boundary_velocity_dofs: Vec<usize>,
}

impl Rt0HexDofHandler {
    /// Construct an `RT0`–`DG0` DoF handler on `mesh`.
    pub fn new(mesh: &HexMesh) -> Result<Self> {
        let vertices = mesh.vertices();
        let cells = mesh.cells();
        if vertices.is_empty() || cells.is_empty() {
            return Err(error("mesh must contain vertices and cells"));
        }

        let mut face_map = BTreeMap::<[usize; 4], FaceBuildEntry>::new();
        for (cell_idx, cell) in cells.iter().enumerate() {
            for local_face in HEX_FACE_VERTICES.iter() {
                let oriented = [
                    cell[local_face[0]].0,
                    cell[local_face[1]].0,
                    cell[local_face[2]].0,
                    cell[local_face[3]].0,
                ];
                let mut key = oriented;
                key.sort_unstable();
                match face_map.get_mut(&key) {
                    Some(entry) => {
                        entry.count += 1;
                        if entry.count > 2 {
                            return Err(error("non-manifold hex face in RT0 3D DoF handler"));
                        }
                    }
                    None => {
                        face_map.insert(
                            key,
                            FaceBuildEntry {
                                dof: 0,
                                owner_cell: cell_idx,
                                owner_oriented: oriented,
                                count: 1,
                            },
                        );
                    }
                }
            }
        }

        let n_faces = face_map.len();
        let n_cells = cells.len();
        let total_dofs = n_faces
            .checked_add(n_cells)
            .ok_or_else(|| error("RT0 3D total DoF count overflow"))?;

        let mut faces = Vec::with_capacity(n_faces);
        let mut boundary_velocity_dofs = Vec::new();
        for (idx, entry) in face_map.values_mut().enumerate() {
            entry.dof = idx;
            faces.push(entry.owner_oriented);
            if entry.count == 1 {
                boundary_velocity_dofs.push(idx);
            }
        }

        let mut cell_velocity_dofs = Vec::with_capacity(n_cells);
        let mut cell_velocity_signs = Vec::with_capacity(n_cells);
        for (cell_idx, cell) in cells.iter().enumerate() {
            let mut dofs = [0usize; 6];
            let mut signs = [0.0_f64; 6];
            for (lf, local_face) in HEX_FACE_VERTICES.iter().enumerate() {
                let mut key = [
                    cell[local_face[0]].0,
                    cell[local_face[1]].0,
                    cell[local_face[2]].0,
                    cell[local_face[3]].0,
                ];
                key.sort_unstable();
                let entry = face_map
                    .get(&key)
                    .ok_or_else(|| error("missing canonical face in RT0 3D DoF handler"))?;
                dofs[lf] = entry.dof;
                signs[lf] = if cell_idx == entry.owner_cell {
                    1.0
                } else {
                    -1.0
                };
            }
            cell_velocity_dofs.push(dofs);
            cell_velocity_signs.push(signs);
        }

        Ok(Self {
            n_vertices: vertices.len(),
            n_faces,
            n_cells,
            total_dofs,
            faces,
            cell_velocity_dofs,
            cell_velocity_signs,
            boundary_velocity_dofs,
        })
    }

    fn validate_mesh(&self, mesh: &HexMesh) -> Result<()> {
        if self.n_cells != mesh.cells().len() || self.n_vertices != mesh.vertices().len() {
            return Err(error("RT0 3D DoF handler does not match mesh"));
        }
        Ok(())
    }

    /// Number of unique `RT0` face velocity flux DoFs (`0..velocity_dof_count()`).
    pub fn velocity_dof_count(&self) -> usize {
        self.n_faces
    }

    /// Number of `DG0` cell-constant pressure DoFs (`velocity_dof_count()..total_dof_count()`).
    pub fn pressure_dof_count(&self) -> usize {
        self.n_cells
    }

    /// Total combined DoF count `velocity_dof_count() + pressure_dof_count()`.
    pub fn total_dof_count(&self) -> usize {
        self.total_dofs
    }

    /// Global velocity flux DoF indices for the 6 local faces of `cell`
    /// in [`HEX_FACE_VERTICES`] order.
    pub fn cell_velocity_dofs(&self, cell: usize) -> Result<[usize; 6]> {
        self.cell_velocity_dofs
            .get(cell)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Orientation signs `{+1.0, -1.0}` for the 6 local faces of `cell`
    /// (`+1.0` outward on owner/smaller cell and boundary faces, `-1.0` inward
    /// on neighbor/larger cell).
    pub fn cell_velocity_signs(&self, cell: usize) -> Result<[f64; 6]> {
        self.cell_velocity_signs
            .get(cell)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Global `DG0` pressure DoF index for `cell`.
    pub fn cell_pressure_dof(&self, cell: usize) -> Result<usize> {
        if cell >= self.n_cells {
            return Err(error("cell index out of bounds"));
        }
        Ok(self.n_faces + cell)
    }

    /// Sorted unique global velocity DoF indices lying on the mesh boundary.
    pub fn boundary_velocity_dofs(&self) -> &[usize] {
        &self.boundary_velocity_dofs
    }

    /// Canonical outward vertex cycles `[v0, v1, v2, v3]` of each face DoF
    /// (oriented around its owning smaller-index cell).
    pub fn faces(&self) -> &[[usize; 4]] {
        &self.faces
    }

    /// Compute the exact discrete curl operator `ND0 -> RT0`, mapping an `ND0`
    /// edge-circulation vector `edge_values` to an `RT0` face-flux vector of
    /// length `velocity_dof_count()` by summing oriented boundary edge DoFs
    /// around each canonical face via Stokes' theorem.
    ///
    /// Realizes the 3D discrete de Rham sequence `H(curl) -> H(div)` satisfying
    /// `div(curl(E)) == 0` identically on every cell.
    pub fn discrete_curl(
        &self,
        mesh: &HexMesh,
        nd0_dofs: &Nedelec3dDofHandler,
        edge_values: &[f64],
    ) -> Result<Vec<f64>> {
        self.validate_mesh(mesh)?;
        // Verify nd0_dofs matches mesh vertex and cell counts.
        let _ = nd0_dofs.discrete_gradient(mesh, &vec![0.0; mesh.vertices().len()])?;
        if edge_values.len() != nd0_dofs.dof_count() {
            return Err(error(
                "ND0 edge_values length does not match Nedelec3dDofHandler",
            ));
        }
        if edge_values.iter().any(|v| !v.is_finite()) {
            return Err(error("ND0 edge_values must be finite"));
        }

        let edges = nd0_dofs.edges();
        if edges.len() != nd0_dofs.dof_count() {
            return Err(error("inconsistent Nedelec3d edge count"));
        }
        let mut edge_map = BTreeMap::<(usize, usize), usize>::new();
        for (idx, &[v0, v1]) in edges.iter().enumerate() {
            let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
            edge_map.insert(key, idx);
        }

        let mut face_fluxes = Vec::with_capacity(self.n_faces);
        for face in &self.faces {
            let mut flux = 0.0;
            for k in 0..4 {
                let va = face[k];
                let vb = face[(k + 1) % 4];
                let (key, sign) = if va < vb {
                    ((va, vb), 1.0)
                } else {
                    ((vb, va), -1.0)
                };
                let edge_dof = *edge_map
                    .get(&key)
                    .ok_or_else(|| error("face edge missing from Nedelec3dDofHandler"))?;
                flux += sign * edge_values[edge_dof];
            }
            if !flux.is_finite() {
                return Err(error("nonfinite discrete curl flux entry"));
            }
            face_fluxes.push(flux);
        }

        Ok(face_fluxes)
    }

    /// Evaluate the `RT0` velocity field `u_h` on `cell` at reference
    /// coordinates `ref_pt` in `[0, 1]^3`. Accepts either a pure velocity vector
    /// of length `velocity_dof_count()` or a combined vector of length
    /// `total_dof_count()`.
    pub fn eval_velocity(
        &self,
        mesh: &HexMesh,
        cell: usize,
        sol: &[f64],
        ref_pt: Point3,
    ) -> Result<[f64; 3]> {
        self.validate_mesh(mesh)?;
        validate_velocity_or_solution(sol, self.n_faces, self.total_dofs)?;
        let hex = mesh.hex(CellId(cell))?;
        let u_dofs = self.cell_velocity_dofs(cell)?;
        let signs = self.cell_velocity_signs(cell)?;
        let (basis, _, _) = cell_basis_values_and_divergences(&hex, signs, ref_pt)?;
        combine_cell_velocity(&basis, u_dofs, sol)
    }

    /// Evaluate `div u_h` on `cell` at reference coordinates `ref_pt` in
    /// `[0, 1]^3`. Accepts either a pure velocity vector of length
    /// `velocity_dof_count()` or a combined vector of length `total_dof_count()`.
    pub fn eval_divergence(
        &self,
        mesh: &HexMesh,
        cell: usize,
        sol: &[f64],
        ref_pt: Point3,
    ) -> Result<f64> {
        self.validate_mesh(mesh)?;
        validate_velocity_or_solution(sol, self.n_faces, self.total_dofs)?;
        let hex = mesh.hex(CellId(cell))?;
        let u_dofs = self.cell_velocity_dofs(cell)?;
        let signs = self.cell_velocity_signs(cell)?;
        let (_, divs, _) = cell_basis_values_and_divergences(&hex, signs, ref_pt)?;
        let mut div_val = 0.0;
        for i in 0..6 {
            div_val += sol[u_dofs[i]] * divs[i];
        }
        if !div_val.is_finite() {
            return Err(error("nonfinite RT0 3D divergence evaluation"));
        }
        Ok(div_val)
    }

    /// Compute the exact cellwise net outward flux `\int_K div u_h dx = \sum_f sign_f u_f`
    /// on `cell`. Accepts either a pure velocity vector of length
    /// `velocity_dof_count()` or a combined vector of length `total_dof_count()`.
    pub fn cell_net_flux(&self, cell: usize, sol: &[f64]) -> Result<f64> {
        validate_velocity_or_solution(sol, self.n_faces, self.total_dofs)?;
        let u_dofs = self.cell_velocity_dofs(cell)?;
        let signs = self.cell_velocity_signs(cell)?;
        let mut sum = 0.0;
        for i in 0..6 {
            sum += signs[i] * sol[u_dofs[i]];
        }
        if !sum.is_finite() {
            return Err(error("nonfinite RT0 3D cell net flux"));
        }
        Ok(sum)
    }

    /// Evaluate the cell-constant `DG0` pressure `p_h` on `cell` from a
    /// combined solution vector of length `total_dof_count()`.
    pub fn eval_pressure(&self, cell: usize, solution: &[f64]) -> Result<f64> {
        validate_full_solution(solution, self.total_dofs)?;
        let p_dof = self.cell_pressure_dof(cell)?;
        Ok(solution[p_dof])
    }
}

/// Assemble the symmetric saddle-point `RT0`–`DG0` linear system for 3D mixed
/// Poisson / Darcy flow on `mesh`:
///
/// ```text
/// [  M   -B^T ] [ u_h ]   [ b_dirichlet ]
/// [ -B     0  ] [ p_h ] = [  -b_source  ]
/// ```
///
/// Uses 3x3x3 Gauss-Legendre quadrature (`gauss_legendre_1d(3)`) for volume
/// integrals, exact divergence coupling `int_K (div phi_i) dx = signs[i]`, and
/// 3x3 Gauss-Legendre quadrature on each boundary face for the natural pressure
/// Dirichlet integral `-int_{dOmega} g (v_h . n) ds`.
pub fn assemble_mixed_poisson_3d<F, G>(
    mesh: &HexMesh,
    dofs: &Rt0HexDofHandler,
    source_fn: F,
    pressure_bc_fn: G,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    F: Fn(Point3) -> f64,
    G: Fn(Point3) -> f64,
{
    dofs.validate_mesh(mesh)?;
    let total = dofs.total_dof_count();
    let mut builder = CooBuilder::new(total, total);
    let mut rhs = vec![0.0; total];
    let q1d = gauss_legendre_1d(3)?;

    for cell_idx in 0..mesh.cells().len() {
        let hex = mesh.hex(CellId(cell_idx))?;
        let u_dofs = dofs.cell_velocity_dofs(cell_idx)?;
        let signs = dofs.cell_velocity_signs(cell_idx)?;
        let p_dof = dofs.cell_pressure_dof(cell_idx)?;

        let mut mass_loc = [[0.0_f64; 6]; 6];
        let mut f_int = 0.0;

        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3 {
                        x: qx.point,
                        y: qy.point,
                        z: qz.point,
                    };
                    let phys_pt = hex.map(ref_pt)?;
                    let f_val = source_fn(phys_pt);
                    if !f_val.is_finite() {
                        return Err(error("nonfinite source evaluation in RT0 3D assembly"));
                    }

                    let (basis, _, det) = cell_basis_values_and_divergences(&hex, signs, ref_pt)?;
                    let w = det * qx.weight * qy.weight * qz.weight;
                    f_int += w * f_val;

                    for i in 0..6 {
                        for j in i..6 {
                            mass_loc[i][j] += w * dot3(basis[i], basis[j]);
                        }
                    }
                }
            }
        }

        for i in 0..6 {
            for j in 0..i {
                mass_loc[i][j] = mass_loc[j][i];
            }
        }

        if !f_int.is_finite() {
            return Err(error("nonfinite cell source integral in RT0 3D assembly"));
        }
        rhs[p_dof] -= f_int;
        if !rhs[p_dof].is_finite() {
            return Err(error("nonfinite RT0 3D right hand side entry"));
        }

        for i in 0..6 {
            for j in 0..6 {
                builder.add(u_dofs[i], u_dofs[j], mass_loc[i][j])?;
            }
            // By Piola identity, int_K div(phi_i) dx = signs[i] * int_{[0,1]^3} 1 d_hat_x = signs[i].
            let div_entry = -signs[i];
            builder.add(u_dofs[i], p_dof, div_entry)?;
            builder.add(p_dof, u_dofs[i], div_entry)?;
        }
    }

    let vertices = mesh.vertices();
    let faces = dofs.faces();
    for &b_dof in dofs.boundary_velocity_dofs() {
        let [v0, v1, v2, v3] = faces[b_dof];
        let p0 = vertices[v0];
        let p1 = vertices[v1];
        let p2 = vertices[v2];
        let p3 = vertices[v3];

        let mut g_int = 0.0;
        for qt in &q1d {
            let t = qt.point;
            for qs in &q1d {
                let s = qs.point;
                let w00 = (1.0 - s) * (1.0 - t);
                let w10 = s * (1.0 - t);
                let w11 = s * t;
                let w01 = (1.0 - s) * t;
                let x = Point3 {
                    x: w00 * p0.x + w10 * p1.x + w11 * p2.x + w01 * p3.x,
                    y: w00 * p0.y + w10 * p1.y + w11 * p2.y + w01 * p3.y,
                    z: w00 * p0.z + w10 * p1.z + w11 * p2.z + w01 * p3.z,
                };
                let g_val = pressure_bc_fn(x);
                if !g_val.is_finite() {
                    return Err(error("nonfinite pressure BC evaluation in RT0 3D"));
                }
                g_int += qs.weight * qt.weight * g_val;
            }
        }

        // Under contravariant Piola mapping with boundary sign +1, (phi_f . n) ds_F = ds dt.
        let contrib = -g_int;
        if !contrib.is_finite() {
            return Err(error("nonfinite boundary RHS contribution in RT0 3D"));
        }
        rhs[b_dof] += contrib;
        if !rhs[b_dof].is_finite() {
            return Err(error("nonfinite RT0 3D right hand side entry"));
        }
    }

    Ok((builder.into_csr()?, rhs))
}

/// Compute `(u_l2_err, p_l2_err)` for an `RT0`–`DG0` solution vector `solution`
/// against exact velocity `exact_u` and exact pressure `exact_p`, using 3x3x3
/// Gauss-Legendre quadrature (`gauss_legendre_1d(3)`).
pub fn mixed_poisson_3d_errors<U, P>(
    mesh: &HexMesh,
    dofs: &Rt0HexDofHandler,
    solution: &[f64],
    exact_u: U,
    exact_p: P,
) -> Result<(f64, f64)>
where
    U: Fn(Point3) -> [f64; 3],
    P: Fn(Point3) -> f64,
{
    dofs.validate_mesh(mesh)?;
    validate_full_solution(solution, dofs.total_dof_count())?;

    let q1d = gauss_legendre_1d(3)?;
    let mut u_l2_sq = 0.0;
    let mut p_l2_sq = 0.0;

    for cell_idx in 0..mesh.cells().len() {
        let hex = mesh.hex(CellId(cell_idx))?;
        let u_dofs = dofs.cell_velocity_dofs(cell_idx)?;
        let signs = dofs.cell_velocity_signs(cell_idx)?;
        let p_h = solution[dofs.cell_pressure_dof(cell_idx)?];

        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3 {
                        x: qx.point,
                        y: qy.point,
                        z: qz.point,
                    };
                    let phys_pt = hex.map(ref_pt)?;
                    let (basis, _, det) = cell_basis_values_and_divergences(&hex, signs, ref_pt)?;
                    let u_h = combine_cell_velocity(&basis, u_dofs, solution)?;

                    let u_ex = exact_u(phys_pt);
                    let p_ex = exact_p(phys_pt);
                    if !u_ex[0].is_finite()
                        || !u_ex[1].is_finite()
                        || !u_ex[2].is_finite()
                        || !p_ex.is_finite()
                    {
                        return Err(error(
                            "nonfinite exact solution evaluation in mixed_poisson_3d_errors",
                        ));
                    }

                    let du = [u_h[0] - u_ex[0], u_h[1] - u_ex[1], u_h[2] - u_ex[2]];
                    let dp = p_h - p_ex;
                    let w = det * qx.weight * qy.weight * qz.weight;
                    u_l2_sq += w * dot3(du, du);
                    p_l2_sq += w * dp * dp;
                }
            }
        }
    }

    if !u_l2_sq.is_finite() || !p_l2_sq.is_finite() {
        return Err(error(
            "nonfinite L2 error integral in mixed_poisson_3d_errors",
        ));
    }
    Ok((u_l2_sq.sqrt(), p_l2_sq.sqrt()))
}
