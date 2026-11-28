//! Lowest-order `H(curl)` Nédélec edge elements (`ND0` / Whitney 1-forms) on
//! conforming 2D triangle meshes ([`Mesh2`]).
//!
//! Solves the 2D Maxwell curl-curl equation:
//!
//! ```text
//! curl (curl E) + kappa E = J   in Omega,
//! E . t = g_t                   on dOmega,
//! ```
//!
//! where `curl E = dE_y/dx - dE_x/dy` (scalar) and
//! `curl (curl E) = (d(curl E)/dy, -d(curl E)/dx)`.
//!
//! In weak form: find `E_h in ND0` with prescribed tangential boundary trace
//! `E_h . t = g_t` such that
//!
//! ```text
//! int_Omega (curl E_h)(curl F_h) dx + kappa int_Omega E_h . F_h dx = int_Omega J . F_h dx
//! ```
//!
//! for all `F_h in ND0` with `F_h . t = 0` on `dOmega`.
//!
//! Implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point2;
use crate::fe::{shape_values, AffineTriangle};
use crate::grid::{BoundaryEdgeId, CellId, Mesh2, VertexId};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quadrature::{line_degree_5, triangle_degree_5};
use crate::{error, Result};
use std::collections::BTreeMap;

/// Metadata for one mesh boundary edge in a [`Nedelec0DofHandler`].
#[derive(Debug, Clone, Copy)]
pub struct Nedelec0BoundaryEdge {
    pub id: BoundaryEdgeId,
    /// Global tangential-circulation DoF index for this boundary edge.
    pub dof: usize,
    /// Canonical endpoints `[lo, hi]` (`lo < hi`).
    pub vertices: [VertexId; 2],
    /// Endpoint coordinates `[p_lo, p_hi]`.
    pub points: [Point2; 2],
    /// Canonical unit tangent `t_e = (p_hi - p_lo) / |e|`.
    pub tangent: [f64; 2],
    /// Euclidean edge length `|e|`.
    pub length: f64,
}

/// Global DoF handler for 2D lowest-order `H(curl)` Nédélec edge elements (`ND0`)
/// on [`Mesh2`].
///
/// Assigns one global tangential-circulation DoF (`0..n_dofs()`) per canonical
/// mesh edge `[lo, hi]` (`lo < hi`) with canonical unit tangent
/// `t_e = (p_hi - p_lo) / |e|`. For a triangle's local edge `(a, b)` opposite
/// vertex `e`, the orientation sign is `+1.0` if `a < b` and `-1.0` otherwise.
#[derive(Debug, Clone)]
pub struct Nedelec0DofHandler {
    n_vertices: usize,
    n_edges: usize,
    n_cells: usize,
    edge_vertices: Vec<[VertexId; 2]>,
    edge_tangents: Vec<[f64; 2]>,
    edge_lengths: Vec<f64>,
    cell_edge_dofs: Vec<[usize; 3]>,
    cell_edge_signs: Vec<[f64; 3]>,
    boundary_edges: Vec<Nedelec0BoundaryEdge>,
}

impl Nedelec0DofHandler {
    /// Construct an `ND0` edge DoF handler on `mesh`.
    pub fn new(mesh: &Mesh2) -> Result<Self> {
        let vertices = mesh.vertices();
        let cells = mesh.cells();
        if vertices.is_empty() || cells.is_empty() {
            return Err(error("mesh must contain vertices and cells"));
        }

        let mut edge_map = BTreeMap::<(VertexId, VertexId), usize>::new();
        for cell in cells {
            for e in 0..3 {
                let a = cell[(e + 1) % 3];
                let b = cell[(e + 2) % 3];
                let key = if a < b { (a, b) } else { (b, a) };
                edge_map.insert(key, 0);
            }
        }

        let n_edges = edge_map.len();
        let n_cells = cells.len();

        let mut edge_vertices = Vec::with_capacity(n_edges);
        let mut edge_tangents = Vec::with_capacity(n_edges);
        let mut edge_lengths = Vec::with_capacity(n_edges);
        for (idx, ((lo, hi), slot)) in edge_map.iter_mut().enumerate() {
            *slot = idx;
            let p_lo = vertices[lo.0];
            let p_hi = vertices[hi.0];
            let dx = p_hi.x - p_lo.x;
            let dy = p_hi.y - p_lo.y;
            let length = dx.hypot(dy);
            if !length.is_finite() || length <= 0.0 {
                return Err(error("invalid edge length in Nedelec0 mesh"));
            }
            edge_vertices.push([*lo, *hi]);
            edge_tangents.push([dx / length, dy / length]);
            edge_lengths.push(length);
        }

        let mut cell_edge_dofs = Vec::with_capacity(n_cells);
        let mut cell_edge_signs = Vec::with_capacity(n_cells);
        for cell in cells {
            let mut dofs = [0usize; 3];
            let mut signs = [0.0f64; 3];
            for e in 0..3 {
                let a = cell[(e + 1) % 3];
                let b = cell[(e + 2) % 3];
                let (key, sign) = if a < b { ((a, b), 1.0) } else { ((b, a), -1.0) };
                dofs[e] = *edge_map
                    .get(&key)
                    .ok_or_else(|| error("missing canonical edge in Nedelec0 DoF handler"))?;
                signs[e] = sign;
            }
            cell_edge_dofs.push(dofs);
            cell_edge_signs.push(signs);
        }

        let mut boundary_edges = Vec::with_capacity(mesh.boundary_edges().len());
        for (b_idx, &[a, b]) in mesh.boundary_edges().iter().enumerate() {
            let id = BoundaryEdgeId(b_idx);
            let _ = mesh.boundary_edge_geometry(id)?;
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let dof = *edge_map
                .get(&(lo, hi))
                .ok_or_else(|| error("missing boundary edge in Nedelec0 DoF handler"))?;
            boundary_edges.push(Nedelec0BoundaryEdge {
                id,
                dof,
                vertices: [lo, hi],
                points: [vertices[lo.0], vertices[hi.0]],
                tangent: edge_tangents[dof],
                length: edge_lengths[dof],
            });
        }

        Ok(Self {
            n_vertices: vertices.len(),
            n_edges,
            n_cells,
            edge_vertices,
            edge_tangents,
            edge_lengths,
            cell_edge_dofs,
            cell_edge_signs,
            boundary_edges,
        })
    }

    fn validate_mesh(&self, mesh: &Mesh2) -> Result<()> {
        if self.n_cells != mesh.cells().len() || self.n_vertices != mesh.vertices().len() {
            return Err(error("Nedelec0 DoF handler does not match mesh"));
        }
        Ok(())
    }

    /// Total number of global `ND0` edge circulation DoFs (`0..n_dofs()`).
    pub fn n_dofs(&self) -> usize {
        self.n_edges
    }

    /// Global edge DoF indices for local edges `0, 1, 2` (opposite vertices `0, 1, 2`) of `cell`.
    pub fn cell_dofs(&self, cell: CellId) -> Result<[usize; 3]> {
        self.cell_edge_dofs
            .get(cell.0)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Orientation signs `{+1.0, -1.0}` for local edges `0, 1, 2` of `cell`.
    pub fn cell_edge_signs(&self, cell: CellId) -> Result<[f64; 3]> {
        self.cell_edge_signs
            .get(cell.0)
            .copied()
            .ok_or_else(|| error("cell index out of bounds"))
    }

    /// Canonical endpoints `[lo, hi]` (`lo < hi`) of edge DoF `edge_dof`.
    pub fn edge_vertices(&self, edge_dof: usize) -> Result<[VertexId; 2]> {
        self.edge_vertices
            .get(edge_dof)
            .copied()
            .ok_or_else(|| error("edge DoF index out of bounds"))
    }

    /// Canonical unit tangent `(p_hi - p_lo) / |e|` of edge DoF `edge_dof`.
    pub fn edge_tangent(&self, edge_dof: usize) -> Result<[f64; 2]> {
        self.edge_tangents
            .get(edge_dof)
            .copied()
            .ok_or_else(|| error("edge DoF index out of bounds"))
    }

    /// Euclidean length `|e|` of edge DoF `edge_dof`.
    pub fn edge_length(&self, edge_dof: usize) -> Result<f64> {
        self.edge_lengths
            .get(edge_dof)
            .copied()
            .ok_or_else(|| error("edge DoF index out of bounds"))
    }

    /// Boundary edge metadata matching `mesh.boundary_edges()` in index order.
    pub fn boundary_edges(&self) -> &[Nedelec0BoundaryEdge] {
        &self.boundary_edges
    }

    /// Evaluate the `ND0` vector field `E_h(x)` on `cell` for global solution vector `sol`.
    pub fn eval_field(
        &self,
        mesh: &Mesh2,
        cell: CellId,
        sol: &[f64],
        x: Point2,
    ) -> Result<[f64; 2]> {
        self.validate_mesh(mesh)?;
        validate_solution(sol, self.n_edges)?;
        let pts = mesh.cell_points(cell)?;
        let c_dofs = self.cell_dofs(cell)?;
        let signs = self.cell_edge_signs(cell)?;
        let basis = cell_basis_values(pts, signs, x)?;
        combine_cell_field(&basis, c_dofs, sol)
    }

    /// Evaluate the cell-constant scalar curl `curl E_h = dE_y/dx - dE_x/dy` on `cell`.
    pub fn eval_curl(&self, mesh: &Mesh2, cell: CellId, sol: &[f64]) -> Result<f64> {
        self.validate_mesh(mesh)?;
        validate_solution(sol, self.n_edges)?;
        let pts = mesh.cell_points(cell)?;
        let c_dofs = self.cell_dofs(cell)?;
        let signs = self.cell_edge_signs(cell)?;
        let curls = cell_basis_curls(pts, signs)?;
        let mut curl_val = 0.0;
        for k in 0..3 {
            curl_val += sol[c_dofs[k]] * curls[k];
        }
        if !curl_val.is_finite() {
            return Err(error("nonfinite Nedelec0 curl evaluation"));
        }
        Ok(curl_val)
    }
}

fn validate_solution(sol: &[f64], expected_len: usize) -> Result<()> {
    if sol.len() != expected_len {
        return Err(error("Nedelec0 solution vector length mismatch"));
    }
    if sol.iter().any(|v| !v.is_finite()) {
        return Err(error("Nedelec0 solution vector must be finite"));
    }
    Ok(())
}

fn validate_signs(signs: [f64; 3]) -> Result<()> {
    for &s in &signs {
        if s != 1.0 && s != -1.0 {
            return Err(error("Nedelec0 orientation signs must be +1 or -1"));
        }
    }
    Ok(())
}

fn barycentric_coords(points: [Point2; 3], det: f64, x: Point2) -> Result<[f64; 3]> {
    if !x.x.is_finite() || !x.y.is_finite() {
        return Err(error("evaluation point must be finite"));
    }
    let [a, b, c] = points;
    let dx = x.x - a.x;
    let dy = x.y - a.y;
    let l1 = (dx * (c.y - a.y) - dy * (c.x - a.x)) / det;
    let l2 = ((b.x - a.x) * dy - (b.y - a.y) * dx) / det;
    let l0 = 1.0 - l1 - l2;
    if !l0.is_finite() || !l1.is_finite() || !l2.is_finite() {
        return Err(error("nonfinite barycentric coordinates"));
    }
    Ok([l0, l1, l2])
}

fn basis_values_from_barycentric(
    lambdas: [f64; 3],
    grads: [[f64; 2]; 3],
    signs: [f64; 3],
) -> Result<[[f64; 2]; 3]> {
    let mut out = [[0.0; 2]; 3];
    for e in 0..3 {
        let a = (e + 1) % 3;
        let b = (e + 2) % 3;
        let vx = signs[e] * (lambdas[a] * grads[b][0] - lambdas[b] * grads[a][0]);
        let vy = signs[e] * (lambdas[a] * grads[b][1] - lambdas[b] * grads[a][1]);
        if !vx.is_finite() || !vy.is_finite() {
            return Err(error("nonfinite Nedelec0 basis value"));
        }
        out[e] = [vx, vy];
    }
    Ok(out)
}

fn basis_curls_from_gradients(grads: [[f64; 2]; 3], signs: [f64; 3]) -> Result<[f64; 3]> {
    let mut out = [0.0; 3];
    for e in 0..3 {
        let a = (e + 1) % 3;
        let b = (e + 2) % 3;
        let cross = grads[a][0] * grads[b][1] - grads[a][1] * grads[b][0];
        let val = 2.0 * signs[e] * cross;
        if !val.is_finite() {
            return Err(error("nonfinite Nedelec0 basis curl"));
        }
        out[e] = val;
    }
    Ok(out)
}

fn combine_cell_field(basis: &[[f64; 2]; 3], c_dofs: [usize; 3], sol: &[f64]) -> Result<[f64; 2]> {
    let mut out = [0.0; 2];
    for k in 0..3 {
        let coeff = sol[c_dofs[k]];
        out[0] += coeff * basis[k][0];
        out[1] += coeff * basis[k][1];
    }
    if !out[0].is_finite() || !out[1].is_finite() {
        return Err(error("nonfinite Nedelec0 field evaluation"));
    }
    Ok(out)
}

/// Evaluate the three local Whitney 1-form basis functions `psi_e(x)` (`e = 0, 1, 2`,
/// opposite vertices `0, 1, 2`, corresponding to local directed edges `(a, b)`) on a
/// counterclockwise triangle with vertices `points` and orientation signs `signs` in `{+1.0, -1.0}`:
///
/// `psi_e(x) = s_e * (lambda_a(x) * grad lambda_b - lambda_b(x) * grad lambda_a)`.
///
/// Normalized so that `int_e psi_e . t_e ds = 1` and `int_{e'} psi_e . t_{e'} ds = 0` for `e' != e`.
pub fn cell_basis_values(points: [Point2; 3], signs: [f64; 3], x: Point2) -> Result<[[f64; 2]; 3]> {
    validate_signs(signs)?;
    let mapping = AffineTriangle::new(points)?;
    let lambdas = barycentric_coords(points, mapping.determinant(), x)?;
    let grads = mapping.gradients();
    basis_values_from_barycentric(lambdas, grads, signs)
}

/// Evaluate the constant scalar curls `curl psi_e = 2 * s_e * (grad lambda_a x grad lambda_b)`
/// (`e = 0, 1, 2`) on a counterclockwise triangle with vertices `points` and orientation signs `signs`.
pub fn cell_basis_curls(points: [Point2; 3], signs: [f64; 3]) -> Result<[f64; 3]> {
    validate_signs(signs)?;
    let mapping = AffineTriangle::new(points)?;
    let grads = mapping.gradients();
    basis_curls_from_gradients(grads, signs)
}

/// Assemble the symmetric positive definite `ND0` curl-curl + mass system on `mesh`:
///
/// ```text
/// A_ij = int_Omega (curl psi_i)(curl psi_j) dx + kappa int_Omega psi_i . psi_j dx,
/// b_i  = int_Omega J . psi_i dx.
/// ```
///
/// Requires `kappa.is_finite() && kappa > 0.0`. Uses exact constant cellwise
/// curl-curl blocks (`area * curl_i * curl_j`) and [`triangle_degree_5`] for
/// the mass block and right-hand side vector.
pub fn assemble_maxwell_nd0<J>(
    mesh: &Mesh2,
    dofs: &Nedelec0DofHandler,
    kappa: f64,
    rhs_fn: J,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    J: Fn(Point2) -> [f64; 2],
{
    dofs.validate_mesh(mesh)?;
    if !kappa.is_finite() || kappa <= 0.0 {
        return Err(error("kappa must be finite and strictly positive"));
    }

    let n = dofs.n_dofs();
    let mut builder = CooBuilder::new(n, n);
    let mut rhs = vec![0.0; n];
    let tri_quad = triangle_degree_5();

    for cell_idx in 0..mesh.cells().len() {
        let cell_id = CellId(cell_idx);
        let pts = mesh.cell_points(cell_id)?;
        let mapping = AffineTriangle::new(pts)?;
        let det = mapping.determinant();
        let area = 0.5 * det;
        let grads = mapping.gradients();
        let c_dofs = dofs.cell_dofs(cell_id)?;
        let signs = dofs.cell_edge_signs(cell_id)?;
        let curls = basis_curls_from_gradients(grads, signs)?;

        let mut mass_loc = [[0.0; 3]; 3];
        let mut rhs_loc = [0.0; 3];
        for q in &tri_quad {
            let x = mapping.map(q.point);
            let w = det * q.weight;
            let lambdas = shape_values(q.point);
            let basis = basis_values_from_barycentric(lambdas, grads, signs)?;

            for i in 0..3 {
                for j in 0..3 {
                    mass_loc[i][j] += w * (basis[i][0] * basis[j][0] + basis[i][1] * basis[j][1]);
                }
            }

            let j_val = rhs_fn(x);
            if !j_val[0].is_finite() || !j_val[1].is_finite() {
                return Err(error("nonfinite RHS evaluation in Nedelec0 assembly"));
            }
            for i in 0..3 {
                rhs_loc[i] += w * (j_val[0] * basis[i][0] + j_val[1] * basis[i][1]);
            }
        }

        for i in 0..3 {
            if !rhs_loc[i].is_finite() {
                return Err(error("nonfinite local RHS integral in Nedelec0 assembly"));
            }
            rhs[c_dofs[i]] += rhs_loc[i];
            if !rhs[c_dofs[i]].is_finite() {
                return Err(error("nonfinite Nedelec0 right hand side entry"));
            }
            for j in 0..3 {
                let entry = area * curls[i] * curls[j] + kappa * mass_loc[i][j];
                builder.add(c_dofs[i], c_dofs[j], entry)?;
            }
        }
    }

    Ok((builder.into_csr()?, rhs))
}

/// Compute tangential boundary circulation constraints `(dof, int_e field . t_e ds)`
/// via [`line_degree_5`] for every boundary edge in `dofs`, ready for
/// [`CsrMatrix::with_dirichlet`].
pub fn interpolate_tangential_boundary<G>(
    mesh: &Mesh2,
    dofs: &Nedelec0DofHandler,
    field: G,
) -> Result<Vec<(usize, f64)>>
where
    G: Fn(Point2) -> [f64; 2],
{
    dofs.validate_mesh(mesh)?;
    let line_quad = line_degree_5();
    let mut constraints = Vec::with_capacity(dofs.boundary_edges().len());

    for b_edge in dofs.boundary_edges() {
        let [p0, p1] = b_edge.points;
        let t = b_edge.tangent;
        let mut avg = 0.0;
        for q in &line_quad {
            let x = Point2 {
                x: p0.x + q.point * (p1.x - p0.x),
                y: p0.y + q.point * (p1.y - p0.y),
            };
            let g = field(x);
            if !g[0].is_finite() || !g[1].is_finite() {
                return Err(error("nonfinite boundary field evaluation in Nedelec0"));
            }
            avg += q.weight * (g[0] * t[0] + g[1] * t[1]);
        }
        let circulation = b_edge.length * avg;
        if !circulation.is_finite() {
            return Err(error("nonfinite boundary circulation in Nedelec0"));
        }
        constraints.push((b_edge.dof, circulation));
    }

    Ok(constraints)
}

/// Compute `(l2_error, curl_l2_error)` for an `ND0` solution `sol` against
/// exact vector field `exact_e` and exact scalar curl `exact_curl`, integrated
/// with [`triangle_degree_5`].
pub fn nd0_errors<E, C>(
    mesh: &Mesh2,
    dofs: &Nedelec0DofHandler,
    sol: &[f64],
    exact_e: E,
    exact_curl: C,
) -> Result<(f64, f64)>
where
    E: Fn(Point2) -> [f64; 2],
    C: Fn(Point2) -> f64,
{
    dofs.validate_mesh(mesh)?;
    validate_solution(sol, dofs.n_dofs())?;
    let tri_quad = triangle_degree_5();
    let mut l2_sq = 0.0;
    let mut curl_l2_sq = 0.0;

    for cell_idx in 0..mesh.cells().len() {
        let cell_id = CellId(cell_idx);
        let pts = mesh.cell_points(cell_id)?;
        let mapping = AffineTriangle::new(pts)?;
        let det = mapping.determinant();
        let grads = mapping.gradients();
        let c_dofs = dofs.cell_dofs(cell_id)?;
        let signs = dofs.cell_edge_signs(cell_id)?;
        let curls = basis_curls_from_gradients(grads, signs)?;

        let mut curl_h = 0.0;
        for k in 0..3 {
            curl_h += sol[c_dofs[k]] * curls[k];
        }
        if !curl_h.is_finite() {
            return Err(error("nonfinite Nedelec0 curl evaluation"));
        }

        for q in &tri_quad {
            let x = mapping.map(q.point);
            let w = det * q.weight;
            let lambdas = shape_values(q.point);
            let basis = basis_values_from_barycentric(lambdas, grads, signs)?;
            let e_h = combine_cell_field(&basis, c_dofs, sol)?;

            let e_ex = exact_e(x);
            let c_ex = exact_curl(x);
            if !e_ex[0].is_finite() || !e_ex[1].is_finite() || !c_ex.is_finite() {
                return Err(error("nonfinite exact solution evaluation in nd0_errors"));
            }

            let dex = e_h[0] - e_ex[0];
            let dey = e_h[1] - e_ex[1];
            let dc = curl_h - c_ex;
            l2_sq += w * (dex * dex + dey * dey);
            curl_l2_sq += w * dc * dc;
        }
    }

    if !l2_sq.is_finite() || !curl_l2_sq.is_finite() {
        return Err(error("nonfinite error integral in nd0_errors"));
    }
    Ok((l2_sq.sqrt(), curl_l2_sq.sqrt()))
}
