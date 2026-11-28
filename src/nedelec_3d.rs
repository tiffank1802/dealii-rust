//! Lowest-order `H(curl)` Nédélec edge elements (`ND0` / Whitney 1-forms) on
//! conforming 3D hexahedral meshes ([`HexMesh`]).
//!
//! Solves the 3D Maxwell curl-curl equation:
//!
//! ```text
//! curl (curl E) + alpha E = f   in Omega,
//! E x n = g x n                 on dOmega,
//! ```
//!
//! where tangential boundary data `E . t` is prescribed on every boundary edge.
//!
//! In weak form: find `E_h in ND0` with prescribed tangential edge circulations
//! on `dOmega` such that
//!
//! ```text
//! int_Omega (curl E_h) . (curl v_h) dx + alpha int_Omega E_h . v_h dx = int_Omega f . v_h dx
//! ```
//!
//! for all `v_h in ND0` with vanishing tangential trace on `dOmega`.
//!
//! Implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::grid::CellId;
use crate::hex::{HexMesh, TrilinearHex, HEX_EDGE_VERTICES};
use crate::high_order::gauss_legendre_1d;
use crate::lac::{CooBuilder, CsrMatrix};
use crate::{error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Local reference edge descriptor `(axis, fixed_1, fixed_2, dir_sign)` matching
/// [`HEX_EDGE_VERTICES`] on `[0, 1]^3`.
///
/// - `axis`: `0` (`x`), `1` (`y`), or `2` (`z`).
/// - `(fixed_1, fixed_2)`: boolean `{0, 1}` values of the two transverse coordinates
///   in ascending axis order (`(y, z)` for `x`, `(x, z)` for `y`, `(x, y)` for `z`).
/// - `dir_sign`: `+1.0` if the edge goes from `0 -> 1` along `axis`, `-1.0` if `1 -> 0`.
const REF_EDGE_TABLE: [(usize, bool, bool, f64); 12] = [
    (0, false, false, 1.0),  // 0:  [0, 1] (0,0,0) -> (1,0,0)  +x
    (1, true, false, 1.0),   // 1:  [1, 2] (1,0,0) -> (1,1,0)  +y
    (0, true, false, -1.0),  // 2:  [2, 3] (1,1,0) -> (0,1,0)  -x
    (1, false, false, -1.0), // 3:  [3, 0] (0,1,0) -> (0,0,0)  -y
    (0, false, true, 1.0),   // 4:  [4, 5] (0,0,1) -> (1,0,1)  +x
    (1, true, true, 1.0),    // 5:  [5, 6] (1,0,1) -> (1,1,1)  +y
    (0, true, true, -1.0),   // 6:  [6, 7] (1,1,1) -> (0,1,1)  -x
    (1, false, true, -1.0),  // 7:  [7, 4] (0,1,1) -> (0,0,1)  -y
    (2, false, false, 1.0),  // 8:  [0, 4] (0,0,0) -> (0,0,1)  +z
    (2, true, false, 1.0),   // 9:  [1, 5] (1,0,0) -> (1,0,1)  +z
    (2, true, true, 1.0),    // 10: [2, 6] (1,1,0) -> (1,1,1)  +z
    (2, false, true, 1.0),   // 11: [3, 7] (0,1,0) -> (0,1,1)  +z
];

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

fn linear_1d(upper: bool, coord: f64) -> (f64, f64) {
    if upper {
        (coord, 1.0)
    } else {
        (1.0 - coord, -1.0)
    }
}

fn check_finite_point(p: Point3) -> Result<()> {
    if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
        return Err(error("point coordinates must be finite"));
    }
    Ok(())
}

fn validate_signs(signs: [f64; 12]) -> Result<()> {
    for &s in &signs {
        if s != 1.0 && s != -1.0 {
            return Err(error("Nedelec3d orientation signs must be +1 or -1"));
        }
    }
    Ok(())
}

fn validate_solution(sol: &[f64], expected_len: usize) -> Result<()> {
    if sol.len() != expected_len {
        return Err(error("Nedelec3d solution vector length mismatch"));
    }
    if sol.iter().any(|v| !v.is_finite()) {
        return Err(error("Nedelec3d solution vector must be finite"));
    }
    Ok(())
}

/// Evaluate the 12 reference `ND0` basis vectors `\hat{N}_i` on `[0, 1]^3`,
/// oriented from `HEX_EDGE_VERTICES[i][0]` to `HEX_EDGE_VERTICES[i][1]`.
pub fn reference_basis_values(p: Point3) -> [[f64; 3]; 12] {
    let mut out = [[0.0; 3]; 12];
    for (i, &(axis, c1, c2, dir)) in REF_EDGE_TABLE.iter().enumerate() {
        let (t1, t2) = match axis {
            0 => (p.y, p.z),
            1 => (p.x, p.z),
            _ => (p.x, p.y),
        };
        let (phi1, _) = linear_1d(c1, t1);
        let (phi2, _) = linear_1d(c2, t2);
        out[i][axis] = dir * phi1 * phi2;
    }
    out
}

/// Evaluate the 12 reference `ND0` basis curls `\hat{curl}(\hat{N}_i)` on `[0, 1]^3`,
/// matching [`reference_basis_values`].
pub fn reference_basis_curls(p: Point3) -> [[f64; 3]; 12] {
    let mut out = [[0.0; 3]; 12];
    for (i, &(axis, c1, c2, dir)) in REF_EDGE_TABLE.iter().enumerate() {
        let (t1, t2) = match axis {
            0 => (p.y, p.z),
            1 => (p.x, p.z),
            _ => (p.x, p.y),
        };
        let (phi1, dphi1) = linear_1d(c1, t1);
        let (phi2, dphi2) = linear_1d(c2, t2);
        out[i] = match axis {
            0 => [0.0, dir * phi1 * dphi2, -dir * dphi1 * phi2],
            1 => [-dir * phi1 * dphi2, 0.0, dir * dphi1 * phi2],
            _ => [dir * phi1 * dphi2, -dir * dphi1 * phi2, 0.0],
        };
    }
    out
}

/// Evaluate physical `ND0` basis values `N_i = s_i J^{-T} \hat{N}_i`, physical curls
/// `curl(N_i) = (s_i / det J) J \hat{curl}(\hat{N}_i)`, and `det(J)` on `hex` at `ref_pt`.
pub fn cell_basis_values_and_curls(
    hex: &TrilinearHex,
    signs: [f64; 12],
    ref_pt: Point3,
) -> Result<([[f64; 3]; 12], [[f64; 3]; 12], f64)> {
    check_finite_point(ref_pt)?;
    validate_signs(signs)?;

    let j = hex.jacobian(ref_pt)?;
    let k0 = [j[0][0], j[1][0], j[2][0]];
    let k1 = [j[0][1], j[1][1], j[2][1]];
    let k2 = [j[0][2], j[1][2], j[2][2]];

    let n0 = cross3(k1, k2);
    let n1 = cross3(k2, k0);
    let n2 = cross3(k0, k1);
    let det = dot3(k0, n0);
    if !det.is_finite() || det <= 0.0 {
        return Err(error("non-positive hex Jacobian determinant in Nedelec3d"));
    }
    let inv_det = 1.0 / det;

    let ref_vals = reference_basis_values(ref_pt);
    let ref_curls = reference_basis_curls(ref_pt);
    let mut vals = [[0.0; 3]; 12];
    let mut curls = [[0.0; 3]; 12];

    for i in 0..12 {
        let s = signs[i] * inv_det;
        let hv = ref_vals[i];
        let hc = ref_curls[i];
        for d in 0..3 {
            let v = s * (hv[0] * n0[d] + hv[1] * n1[d] + hv[2] * n2[d]);
            let c = s * (hc[0] * k0[d] + hc[1] * k1[d] + hc[2] * k2[d]);
            if !v.is_finite() || !c.is_finite() {
                return Err(error("nonfinite Nedelec3d physical basis evaluation"));
            }
            vals[i][d] = v;
            curls[i][d] = c;
        }
    }

    Ok((vals, curls, det))
}

fn combine_cell_vector(
    basis: &[[f64; 3]; 12],
    c_dofs: [usize; 12],
    sol: &[f64],
) -> Result<[f64; 3]> {
    let mut out = [0.0; 3];
    for i in 0..12 {
        let coeff = sol[c_dofs[i]];
        out[0] += coeff * basis[i][0];
        out[1] += coeff * basis[i][1];
        out[2] += coeff * basis[i][2];
    }
    if !out[0].is_finite() || !out[1].is_finite() || !out[2].is_finite() {
        return Err(error("nonfinite Nedelec3d field evaluation"));
    }
    Ok(out)
}

/// Global DoF handler for 3D lowest-order `H(curl)` Nédélec edge elements (`ND0`)
/// on [`HexMesh`].
///
/// Assigns one global tangential-circulation DoF (`0..dof_count()`) per canonical
/// mesh edge `[v0, v1]` (`v0 < v1`). For a cell's local edge `[a, b]` in
/// [`HEX_EDGE_VERTICES`] order, the orientation sign is `+1.0` if `cell[a] < cell[b]`
/// and `-1.0` otherwise.
#[derive(Debug, Clone)]
pub struct Nedelec3dDofHandler {
    n_vertices: usize,
    n_cells: usize,
    edges: Vec<[usize; 2]>,
    cell_dofs: Vec<[usize; 12]>,
    cell_signs: Vec<[f64; 12]>,
    boundary_dofs: Vec<usize>,
}

impl Nedelec3dDofHandler {
    /// Construct an `ND0` edge DoF handler on `mesh`.
    pub fn new(mesh: &HexMesh) -> Result<Self> {
        let vertices = mesh.vertices();
        let cells = mesh.cells();
        if vertices.is_empty() || cells.is_empty() {
            return Err(error("mesh must contain vertices and cells"));
        }

        let mut edge_map = BTreeMap::<(usize, usize), usize>::new();
        for cell in cells {
            for &[ea, eb] in HEX_EDGE_VERTICES.iter() {
                let va = cell[ea].0;
                let vb = cell[eb].0;
                let key = if va < vb { (va, vb) } else { (vb, va) };
                edge_map.insert(key, 0);
            }
        }

        let mut edges = Vec::with_capacity(edge_map.len());
        for (idx, (&(v0, v1), slot)) in edge_map.iter_mut().enumerate() {
            *slot = idx;
            let p0 = vertices[v0];
            let p1 = vertices[v1];
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let dz = p1.z - p0.z;
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            if !len.is_finite() || len <= 0.0 {
                return Err(error("invalid edge length in Nedelec3d mesh"));
            }
            edges.push([v0, v1]);
        }

        let mut cell_dofs = Vec::with_capacity(cells.len());
        let mut cell_signs = Vec::with_capacity(cells.len());
        for cell in cells {
            let mut dofs = [0usize; 12];
            let mut signs = [0.0f64; 12];
            for (e, &[ea, eb]) in HEX_EDGE_VERTICES.iter().enumerate() {
                let va = cell[ea].0;
                let vb = cell[eb].0;
                let (key, sign) = if va < vb {
                    ((va, vb), 1.0)
                } else {
                    ((vb, va), -1.0)
                };
                dofs[e] = *edge_map
                    .get(&key)
                    .ok_or_else(|| error("missing canonical edge in Nedelec3d DoF handler"))?;
                signs[e] = sign;
            }
            cell_dofs.push(dofs);
            cell_signs.push(signs);
        }

        // Derive all boundary edges from `mesh.boundary_faces()`, NOT `mesh.boundary_edges()`
        // (which only reports cell-multiplicity-1 outer cube edges and omits interior face edges).
        let mut boundary_set = BTreeSet::new();
        for face in mesh.boundary_faces() {
            for i in 0..4 {
                let va = face[i].0;
                let vb = face[(i + 1) % 4].0;
                let key = if va < vb { (va, vb) } else { (vb, va) };
                let dof = *edge_map.get(&key).ok_or_else(|| {
                    error("boundary face edge missing from Nedelec3d DoF handler")
                })?;
                boundary_set.insert(dof);
            }
        }
        let boundary_dofs: Vec<usize> = boundary_set.into_iter().collect();

        Ok(Self {
            n_vertices: vertices.len(),
            n_cells: cells.len(),
            edges,
            cell_dofs,
            cell_signs,
            boundary_dofs,
        })
    }

    fn validate_mesh(&self, mesh: &HexMesh) -> Result<()> {
        if self.n_cells != mesh.cells().len() || self.n_vertices != mesh.vertices().len() {
            return Err(error("Nedelec3d DoF handler does not match mesh"));
        }
        Ok(())
    }

    /// Total number of unique global edge DoFs (`0..dof_count()`).
    pub fn dof_count(&self) -> usize {
        self.edges.len()
    }

    /// Canonical `[min_vertex, max_vertex]` global vertex index pairs for all edges.
    pub fn edges(&self) -> &[[usize; 2]] {
        &self.edges
    }

    /// Global edge DoF indices for the 12 local edges of `cell`.
    pub fn cell_dofs(&self, cell: usize) -> Result<[usize; 12]> {
        self.cell_dofs
            .get(cell)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Orientation signs `{+1.0, -1.0}` for the 12 local edges of `cell`
    /// (`+1.0` if local edge matches canonical orientation, `-1.0` otherwise).
    pub fn cell_signs(&self, cell: usize) -> Result<[f64; 12]> {
        self.cell_signs
            .get(cell)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Sorted unique global edge DoFs lying on any face in `mesh.boundary_faces()`.
    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    /// Compute the exact discrete gradient DoF vector `u[e] = phi(v1) - phi(v0)`
    /// for a scalar `Q1` nodal potential `scalar_q1`, realizing the 3D discrete
    /// de Rham sequence `H^1 -> H(curl)`.
    pub fn discrete_gradient(&self, mesh: &HexMesh, scalar_q1: &[f64]) -> Result<Vec<f64>> {
        self.validate_mesh(mesh)?;
        if scalar_q1.len() != mesh.vertices().len() {
            return Err(error(
                "scalar Q1 vector length does not match mesh vertices",
            ));
        }
        if scalar_q1.iter().any(|v| !v.is_finite()) {
            return Err(error("scalar Q1 values must be finite"));
        }
        let mut grad = Vec::with_capacity(self.edges.len());
        for &[v0, v1] in &self.edges {
            let diff = scalar_q1[v1] - scalar_q1[v0];
            if !diff.is_finite() {
                return Err(error("nonfinite discrete gradient entry"));
            }
            grad.push(diff);
        }
        Ok(grad)
    }

    /// Evaluate the `ND0` vector field `E_h` on `cell` at reference coordinates `ref_pt` in `[0, 1]^3`.
    pub fn eval_field(
        &self,
        mesh: &HexMesh,
        cell: usize,
        sol: &[f64],
        ref_pt: Point3,
    ) -> Result<[f64; 3]> {
        self.validate_mesh(mesh)?;
        validate_solution(sol, self.dof_count())?;
        let hex = mesh.hex(CellId(cell))?;
        let c_dofs = self.cell_dofs(cell)?;
        let signs = self.cell_signs(cell)?;
        let (basis, _, _) = cell_basis_values_and_curls(&hex, signs, ref_pt)?;
        combine_cell_vector(&basis, c_dofs, sol)
    }

    /// Evaluate `curl E_h` on `cell` at reference coordinates `ref_pt` in `[0, 1]^3`.
    pub fn eval_curl(
        &self,
        mesh: &HexMesh,
        cell: usize,
        sol: &[f64],
        ref_pt: Point3,
    ) -> Result<[f64; 3]> {
        self.validate_mesh(mesh)?;
        validate_solution(sol, self.dof_count())?;
        let hex = mesh.hex(CellId(cell))?;
        let c_dofs = self.cell_dofs(cell)?;
        let signs = self.cell_signs(cell)?;
        let (_, curls, _) = cell_basis_values_and_curls(&hex, signs, ref_pt)?;
        combine_cell_vector(&curls, c_dofs, sol)
    }
}

/// Assemble the symmetric `ND0` 3D Maxwell curl-curl + mass system on `mesh`:
///
/// ```text
/// A_ij = int_Omega (curl N_i) . (curl N_j) dx + alpha int_Omega N_i . N_j dx,
/// b_i  = int_Omega f . N_i dx,
/// ```
///
/// using 2x2x2 Gauss-Legendre quadrature (`gauss_legendre_1d(2)`). Requires
/// `alpha.is_finite() && alpha >= 0.0`.
pub fn assemble_maxwell_3d<F>(
    mesh: &HexMesh,
    dofs: &Nedelec3dDofHandler,
    alpha: f64,
    rhs_fn: F,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    F: Fn(Point3) -> [f64; 3],
{
    dofs.validate_mesh(mesh)?;
    if !alpha.is_finite() || alpha < 0.0 {
        return Err(error("alpha must be finite and non-negative"));
    }

    let q1d = gauss_legendre_1d(2)?;
    let n = dofs.dof_count();
    let mut builder = CooBuilder::new(n, n);
    let mut rhs = vec![0.0; n];

    for cell_idx in 0..mesh.cells().len() {
        let hex = mesh.hex(CellId(cell_idx))?;
        let c_dofs = dofs.cell_dofs(cell_idx)?;
        let signs = dofs.cell_signs(cell_idx)?;

        let mut ke = [[0.0_f64; 12]; 12];
        let mut fe = [0.0_f64; 12];

        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3 {
                        x: qx.point,
                        y: qy.point,
                        z: qz.point,
                    };
                    let phys_pt = hex.map(ref_pt)?;
                    let f_val = rhs_fn(phys_pt);
                    if !f_val[0].is_finite() || !f_val[1].is_finite() || !f_val[2].is_finite() {
                        return Err(error("nonfinite RHS evaluation in Nedelec3d assembly"));
                    }

                    let (basis, curls, det) = cell_basis_values_and_curls(&hex, signs, ref_pt)?;
                    let w = det * qx.weight * qy.weight * qz.weight;

                    for i in 0..12 {
                        fe[i] += w * dot3(f_val, basis[i]);
                        for j in i..12 {
                            ke[i][j] +=
                                w * (dot3(curls[i], curls[j]) + alpha * dot3(basis[i], basis[j]));
                        }
                    }
                }
            }
        }

        for i in 0..12 {
            for j in 0..i {
                ke[i][j] = ke[j][i];
            }
        }

        for i in 0..12 {
            if !fe[i].is_finite() {
                return Err(error("nonfinite local RHS integral in Nedelec3d assembly"));
            }
            rhs[c_dofs[i]] += fe[i];
            if !rhs[c_dofs[i]].is_finite() {
                return Err(error("nonfinite Nedelec3d right hand side entry"));
            }
            for j in 0..12 {
                builder.add(c_dofs[i], c_dofs[j], ke[i][j])?;
            }
        }
    }

    Ok((builder.into_csr()?, rhs))
}

/// Compute tangential boundary circulation values `int_e (g . t) ds` via 1D
/// Gauss-Legendre quadrature on every boundary edge in `dofs.boundary_dofs()`,
/// and enforce them symmetrically via [`CsrMatrix::with_dirichlet`].
pub fn apply_tangential_dirichlet_3d<G>(
    mesh: &HexMesh,
    dofs: &Nedelec3dDofHandler,
    matrix: &CsrMatrix,
    rhs: &[f64],
    exact_e: G,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    G: Fn(Point3) -> [f64; 3],
{
    dofs.validate_mesh(mesh)?;
    if matrix.rows() != dofs.dof_count()
        || matrix.cols() != dofs.dof_count()
        || rhs.len() != dofs.dof_count()
    {
        return Err(error("Nedelec3d Dirichlet system dimension mismatch"));
    }

    let q1d = gauss_legendre_1d(3)?;
    let vertices = mesh.vertices();
    let edges = dofs.edges();
    let mut constraints = Vec::with_capacity(dofs.boundary_dofs().len());

    for &dof in dofs.boundary_dofs() {
        let [v0, v1] = edges[dof];
        let p0 = vertices[v0];
        let p1 = vertices[v1];
        let dx = p1.x - p0.x;
        let dy = p1.y - p0.y;
        let dz = p1.z - p0.z;
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        if !len.is_finite() || len <= 0.0 {
            return Err(error("invalid boundary edge length in Nedelec3d"));
        }

        let mut circulation = 0.0;
        for q in &q1d {
            let x = Point3 {
                x: p0.x + q.point * dx,
                y: p0.y + q.point * dy,
                z: p0.z + q.point * dz,
            };
            let g = exact_e(x);
            if !g[0].is_finite() || !g[1].is_finite() || !g[2].is_finite() {
                return Err(error("nonfinite boundary field evaluation in Nedelec3d"));
            }
            // Since t = (p1 - p0) / len and ds = len * d_hat_s, (g . t) ds = (g . (p1 - p0)) d_hat_s.
            circulation += q.weight * (g[0] * dx + g[1] * dy + g[2] * dz);
        }
        if !circulation.is_finite() {
            return Err(error("nonfinite boundary circulation in Nedelec3d"));
        }
        constraints.push((dof, circulation));
    }

    matrix.with_dirichlet(rhs, &constraints)
}

/// Compute `(L2_error, H_curl_seminorm_error)` for an `ND0` solution `solution`
/// against exact field `exact_e` and exact curl `exact_curl`, using 3x3x3
/// Gauss-Legendre quadrature (`gauss_legendre_1d(3)`).
pub fn maxwell_3d_errors<E, C>(
    mesh: &HexMesh,
    dofs: &Nedelec3dDofHandler,
    solution: &[f64],
    exact_e: E,
    exact_curl: C,
) -> Result<(f64, f64)>
where
    E: Fn(Point3) -> [f64; 3],
    C: Fn(Point3) -> [f64; 3],
{
    dofs.validate_mesh(mesh)?;
    validate_solution(solution, dofs.dof_count())?;

    let q1d = gauss_legendre_1d(3)?;
    let mut l2_sq = 0.0;
    let mut curl_sq = 0.0;

    for cell_idx in 0..mesh.cells().len() {
        let hex = mesh.hex(CellId(cell_idx))?;
        let c_dofs = dofs.cell_dofs(cell_idx)?;
        let signs = dofs.cell_signs(cell_idx)?;

        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3 {
                        x: qx.point,
                        y: qy.point,
                        z: qz.point,
                    };
                    let phys_pt = hex.map(ref_pt)?;
                    let (basis, curls, det) = cell_basis_values_and_curls(&hex, signs, ref_pt)?;
                    let e_h = combine_cell_vector(&basis, c_dofs, solution)?;
                    let curl_h = combine_cell_vector(&curls, c_dofs, solution)?;

                    let e_ex = exact_e(phys_pt);
                    let c_ex = exact_curl(phys_pt);
                    if !e_ex[0].is_finite()
                        || !e_ex[1].is_finite()
                        || !e_ex[2].is_finite()
                        || !c_ex[0].is_finite()
                        || !c_ex[1].is_finite()
                        || !c_ex[2].is_finite()
                    {
                        return Err(error(
                            "nonfinite exact solution evaluation in maxwell_3d_errors",
                        ));
                    }

                    let de = [e_h[0] - e_ex[0], e_h[1] - e_ex[1], e_h[2] - e_ex[2]];
                    let dc = [
                        curl_h[0] - c_ex[0],
                        curl_h[1] - c_ex[1],
                        curl_h[2] - c_ex[2],
                    ];
                    let w = det * qx.weight * qy.weight * qz.weight;
                    l2_sq += w * dot3(de, de);
                    curl_sq += w * dot3(dc, dc);
                }
            }
        }
    }

    if !l2_sq.is_finite() || !curl_sq.is_finite() {
        return Err(error("nonfinite error integral in maxwell_3d_errors"));
    }
    Ok((l2_sq.sqrt(), curl_sq.sqrt()))
}
