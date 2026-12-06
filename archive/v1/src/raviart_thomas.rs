//! Lowest-order `H(div)` Raviart-Thomas (`RT0`–`DG0`) finite elements on
//! conforming 2D triangle meshes ([`Mesh2`]).
//!
//! Solves the mixed Poisson / Darcy problem:
//!
//! ```text
//! sigma + grad u = 0,   div sigma = f   in Omega,
//! u = g                                 on dOmega,
//! ```
//!
//! in the saddle-point weak form: find `(sigma_h, u_h) in RT0 x DG0` such that
//!
//! ```text
//! int_Omega sigma_h . tau_h dx - int_Omega u_h (div tau_h) dx = -int_dOmega g (tau_h . n) ds,
//! -int_Omega (div sigma_h) v_h dx                             = -int_Omega f v_h dx.
//! ```
//!
//! Implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::{triangle_determinant, Point2};
use crate::fe::AffineTriangle;
use crate::grid::{BoundaryEdgeId, CellId, Mesh2, VertexId};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quadrature::{line_degree_5, triangle_degree_5};
use crate::{error, Result};
use std::collections::BTreeMap;

/// Metadata for one mesh boundary edge in an [`Rt0DofHandler`].
#[derive(Debug, Clone, Copy)]
pub struct Rt0BoundaryEdge {
    pub id: BoundaryEdgeId,
    pub flux_dof: usize,
    /// Directed vertices `[a, b]` oriented counterclockwise around the adjacent cell.
    pub vertices: [VertexId; 2],
    pub points: [Point2; 2],
    /// Unit outward normal to the domain on this boundary edge.
    pub outward_normal: [f64; 2],
    pub length: f64,
    /// `+1.0` if `outward_normal` aligns with the canonical edge normal `lo -> hi`, else `-1.0`.
    pub sign: f64,
}

/// Global DoF handler for 2D `RT0`–`DG0` mixed finite elements on [`Mesh2`].
///
/// - Flux DoFs `0..n_edges` correspond to unique canonical mesh edges `[lo, hi]`
///   (`lo < hi`) with canonical unit normal `n_e` equal to the clockwise normal
///   of `lo -> hi`. For a triangle whose counterclockwise edge aligns with
///   `lo -> hi`, the orientation sign is `+1.0`; otherwise `-1.0`.
/// - Cell-constant `DG0` potential/pressure DoFs occupy `n_edges..n_edges + n_cells`.
#[derive(Debug, Clone)]
pub struct Rt0DofHandler {
    n_vertices: usize,
    n_edges: usize,
    n_cells: usize,
    total_dofs: usize,
    edge_vertices: Vec<[VertexId; 2]>,
    edge_normals: Vec<[f64; 2]>,
    edge_lengths: Vec<f64>,
    cell_edge_dofs: Vec<[usize; 3]>,
    cell_edge_signs: Vec<[f64; 3]>,
    boundary_edges: Vec<Rt0BoundaryEdge>,
}

impl Rt0DofHandler {
    /// Construct an `RT0`–`DG0` DoF handler on `mesh`.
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
        let total_dofs = n_edges
            .checked_add(n_cells)
            .ok_or_else(|| error("RT0 total DoF count overflow"))?;

        let mut edge_vertices = Vec::with_capacity(n_edges);
        let mut edge_normals = Vec::with_capacity(n_edges);
        let mut edge_lengths = Vec::with_capacity(n_edges);
        for (idx, ((lo, hi), slot)) in edge_map.iter_mut().enumerate() {
            *slot = idx;
            let p_lo = vertices[lo.0];
            let p_hi = vertices[hi.0];
            let dx = p_hi.x - p_lo.x;
            let dy = p_hi.y - p_lo.y;
            let length = dx.hypot(dy);
            if !length.is_finite() || length <= 0.0 {
                return Err(error("invalid edge length in RT0 mesh"));
            }
            edge_vertices.push([*lo, *hi]);
            // Clockwise unit normal to canonical directed edge lo -> hi.
            edge_normals.push([dy / length, -dx / length]);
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
                    .ok_or_else(|| error("missing canonical edge in RT0 DoF handler"))?;
                signs[e] = sign;
            }
            cell_edge_dofs.push(dofs);
            cell_edge_signs.push(signs);
        }

        let mut boundary_edges = Vec::with_capacity(mesh.boundary_edges().len());
        for (b_idx, &[lo, hi]) in mesh.boundary_edges().iter().enumerate() {
            let id = BoundaryEdgeId(b_idx);
            let geom = mesh.boundary_edge_geometry(id)?;
            let flux_dof = *edge_map
                .get(&(lo, hi))
                .ok_or_else(|| error("missing boundary edge in RT0 DoF handler"))?;
            let sign = if geom.vertices == [lo, hi] {
                1.0
            } else if geom.vertices == [hi, lo] {
                -1.0
            } else {
                return Err(error(
                    "boundary edge vertices do not match canonical endpoints",
                ));
            };
            boundary_edges.push(Rt0BoundaryEdge {
                id,
                flux_dof,
                vertices: geom.vertices,
                points: geom.points,
                outward_normal: geom.outward_normal,
                length: geom.length,
                sign,
            });
        }

        Ok(Self {
            n_vertices: vertices.len(),
            n_edges,
            n_cells,
            total_dofs,
            edge_vertices,
            edge_normals,
            edge_lengths,
            cell_edge_dofs,
            cell_edge_signs,
            boundary_edges,
        })
    }

    fn validate_mesh(&self, mesh: &Mesh2) -> Result<()> {
        if self.n_cells != mesh.cells().len() || self.n_vertices != mesh.vertices().len() {
            return Err(error("RT0 DoF handler does not match mesh"));
        }
        Ok(())
    }

    /// Number of `RT0` edge flux DoFs (`0..n_flux_dofs()`).
    pub fn n_flux_dofs(&self) -> usize {
        self.n_edges
    }

    /// Number of `DG0` cell-constant pressure/potential DoFs (`n_flux_dofs()..total_dofs()`).
    pub fn n_pressure_dofs(&self) -> usize {
        self.n_cells
    }

    /// Combined global DoF count `n_flux_dofs() + n_pressure_dofs()`.
    pub fn total_dofs(&self) -> usize {
        self.total_dofs
    }

    /// Global flux DoF indices for local edges `0, 1, 2` (opposite vertices `0, 1, 2`) of `cell`.
    pub fn cell_flux_dofs(&self, cell: CellId) -> Result<[usize; 3]> {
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

    /// Global `DG0` pressure/potential DoF index for `cell`.
    pub fn cell_pressure_dof(&self, cell: CellId) -> Result<usize> {
        if cell.0 >= self.n_cells {
            return Err(error("cell index out of bounds"));
        }
        Ok(self.n_edges + cell.0)
    }

    /// Canonical endpoints `[lo, hi]` (`lo < hi`) of flux DoF `edge_dof`.
    pub fn edge_vertices(&self, edge_dof: usize) -> Result<[VertexId; 2]> {
        self.edge_vertices
            .get(edge_dof)
            .copied()
            .ok_or_else(|| error("edge DoF index out of bounds"))
    }

    /// Canonical unit normal (clockwise normal to `lo -> hi`) of flux DoF `edge_dof`.
    pub fn edge_normal(&self, edge_dof: usize) -> Result<[f64; 2]> {
        self.edge_normals
            .get(edge_dof)
            .copied()
            .ok_or_else(|| error("edge DoF index out of bounds"))
    }

    /// Euclidean length of flux DoF `edge_dof`.
    pub fn edge_length(&self, edge_dof: usize) -> Result<f64> {
        self.edge_lengths
            .get(edge_dof)
            .copied()
            .ok_or_else(|| error("edge DoF index out of bounds"))
    }

    /// Boundary edge metadata matching `mesh.boundary_edges()` in index order.
    pub fn boundary_edges(&self) -> &[Rt0BoundaryEdge] {
        &self.boundary_edges
    }

    /// Evaluate the `RT0` flux field `sigma_h(x)` on `cell` for global solution vector `sol`.
    pub fn eval_flux(
        &self,
        mesh: &Mesh2,
        cell: CellId,
        sol: &[f64],
        x: Point2,
    ) -> Result<[f64; 2]> {
        self.validate_mesh(mesh)?;
        validate_solution(sol, self.total_dofs)?;
        let pts = mesh.cell_points(cell)?;
        let f_dofs = self.cell_flux_dofs(cell)?;
        let signs = self.cell_edge_signs(cell)?;
        let basis = cell_basis_values(pts, signs, x)?;
        combine_cell_flux(&basis, f_dofs, sol)
    }

    /// Evaluate the constant divergence `div sigma_h` on `cell` for global solution vector `sol`.
    pub fn eval_divergence(&self, mesh: &Mesh2, cell: CellId, sol: &[f64]) -> Result<f64> {
        self.validate_mesh(mesh)?;
        validate_solution(sol, self.total_dofs)?;
        let pts = mesh.cell_points(cell)?;
        let f_dofs = self.cell_flux_dofs(cell)?;
        let signs = self.cell_edge_signs(cell)?;
        let divs = cell_basis_divergences(pts, signs)?;
        let mut div_val = 0.0;
        for k in 0..3 {
            div_val += sol[f_dofs[k]] * divs[k];
        }
        if !div_val.is_finite() {
            return Err(error("nonfinite RT0 divergence evaluation"));
        }
        Ok(div_val)
    }

    /// Evaluate the cell-constant `DG0` potential `u_h` on `cell` for global solution vector `sol`.
    pub fn eval_pressure(&self, cell: CellId, sol: &[f64]) -> Result<f64> {
        validate_solution(sol, self.total_dofs)?;
        let p_dof = self.cell_pressure_dof(cell)?;
        Ok(sol[p_dof])
    }
}

fn validate_solution(sol: &[f64], expected_len: usize) -> Result<()> {
    if sol.len() != expected_len {
        return Err(error("RT0 solution vector length mismatch"));
    }
    if sol.iter().any(|v| !v.is_finite()) {
        return Err(error("RT0 solution vector must be finite"));
    }
    Ok(())
}

fn combine_cell_flux(basis: &[[f64; 2]; 3], f_dofs: [usize; 3], sol: &[f64]) -> Result<[f64; 2]> {
    let mut out = [0.0; 2];
    for k in 0..3 {
        let coeff = sol[f_dofs[k]];
        out[0] += coeff * basis[k][0];
        out[1] += coeff * basis[k][1];
    }
    if !out[0].is_finite() || !out[1].is_finite() {
        return Err(error("nonfinite RT0 flux evaluation"));
    }
    Ok(out)
}

fn validate_signs(signs: [f64; 3]) -> Result<()> {
    for &s in &signs {
        if s != 1.0 && s != -1.0 {
            return Err(error("RT0 orientation signs must be +1 or -1"));
        }
    }
    Ok(())
}

fn edge_lengths_of_triangle(points: [Point2; 3]) -> Result<[f64; 3]> {
    let mut lengths = [0.0; 3];
    for e in 0..3 {
        let a = points[(e + 1) % 3];
        let b = points[(e + 2) % 3];
        let len = (b.x - a.x).hypot(b.y - a.y);
        if !len.is_finite() || len <= 0.0 {
            return Err(error("invalid triangle edge length"));
        }
        lengths[e] = len;
    }
    Ok(lengths)
}

/// Evaluate the three local `RT0` basis functions `phi_e(x)` (`e = 0, 1, 2`,
/// opposite vertices `0, 1, 2`) on a counterclockwise triangle with vertices `points`
/// and orientation signs `signs` in `{+1.0, -1.0}`.
///
/// Uses the exact formula:
/// `phi_e(x) = s_e * (|e| / (2 |T|)) * (x - p_e)`.
pub fn cell_basis_values(points: [Point2; 3], signs: [f64; 3], x: Point2) -> Result<[[f64; 2]; 3]> {
    if !x.x.is_finite() || !x.y.is_finite() {
        return Err(error("evaluation point must be finite"));
    }
    validate_signs(signs)?;
    let det = triangle_determinant(points)?;
    let lengths = edge_lengths_of_triangle(points)?;
    let mut out = [[0.0; 2]; 3];
    for e in 0..3 {
        let scale = signs[e] * lengths[e] / det;
        let vx = scale * (x.x - points[e].x);
        let vy = scale * (x.y - points[e].y);
        if !vx.is_finite() || !vy.is_finite() {
            return Err(error("nonfinite RT0 basis value"));
        }
        out[e] = [vx, vy];
    }
    Ok(out)
}

/// Evaluate the constant divergences `div phi_e = s_e * |e| / |T|` (`e = 0, 1, 2`)
/// on a counterclockwise triangle with vertices `points` and orientation signs `signs`.
pub fn cell_basis_divergences(points: [Point2; 3], signs: [f64; 3]) -> Result<[f64; 3]> {
    validate_signs(signs)?;
    let det = triangle_determinant(points)?;
    let area = 0.5 * det;
    let lengths = edge_lengths_of_triangle(points)?;
    let mut out = [0.0; 3];
    for e in 0..3 {
        let val = signs[e] * lengths[e] / area;
        if !val.is_finite() {
            return Err(error("nonfinite RT0 basis divergence"));
        }
        out[e] = val;
    }
    Ok(out)
}

/// Assemble the symmetric saddle-point `RT0`–`DG0` linear system for the mixed
/// Poisson / Darcy problem on `mesh`:
///
/// ```text
/// [  M   -B^T ] [ sigma_h ]   [ b_dirichlet ]
/// [ -B     0  ] [   u_h   ] = [  -b_source  ]
/// ```
///
/// Uses [`triangle_degree_5`] for the `RT0` mass block and source integral,
/// exact divergence coupling `int_T (div phi_e) dx = s_e |e|`, and
/// [`line_degree_5`] for the natural Dirichlet boundary integral
/// `-int_e g (phi_e . n) ds = -s_e int_e g ds`.
pub fn assemble_mixed_poisson_rt0<F, G>(
    mesh: &Mesh2,
    dofs: &Rt0DofHandler,
    source: F,
    dirichlet: G,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> f64,
{
    dofs.validate_mesh(mesh)?;
    let total = dofs.total_dofs();
    let mut builder = CooBuilder::new(total, total);
    let mut rhs = vec![0.0; total];
    let tri_quad = triangle_degree_5();
    let line_quad = line_degree_5();

    for cell_idx in 0..mesh.cells().len() {
        let cell_id = CellId(cell_idx);
        let pts = mesh.cell_points(cell_id)?;
        let mapping = AffineTriangle::new(pts)?;
        let det = mapping.determinant();
        let f_dofs = dofs.cell_flux_dofs(cell_id)?;
        let signs = dofs.cell_edge_signs(cell_id)?;
        let p_dof = dofs.cell_pressure_dof(cell_id)?;

        let mut mass_loc = [[0.0; 3]; 3];
        let mut f_int = 0.0;
        for q in &tri_quad {
            let x = mapping.map(q.point);
            let w = det * q.weight;
            let basis = cell_basis_values(pts, signs, x)?;
            for i in 0..3 {
                for j in 0..3 {
                    mass_loc[i][j] += w * (basis[i][0] * basis[j][0] + basis[i][1] * basis[j][1]);
                }
            }
            let f_val = source(x);
            if !f_val.is_finite() {
                return Err(error("nonfinite source evaluation in RT0 assembly"));
            }
            f_int += w * f_val;
        }

        if !f_int.is_finite() {
            return Err(error("nonfinite cell source integral in RT0 assembly"));
        }
        rhs[p_dof] -= f_int;
        if !rhs[p_dof].is_finite() {
            return Err(error("nonfinite RT0 right hand side entry"));
        }

        for i in 0..3 {
            for j in 0..3 {
                builder.add(f_dofs[i], f_dofs[j], mass_loc[i][j])?;
            }
            let edge_len = dofs.edge_length(f_dofs[i])?;
            let div_entry = -signs[i] * edge_len;
            builder.add(f_dofs[i], p_dof, div_entry)?;
            builder.add(p_dof, f_dofs[i], div_entry)?;
        }
    }

    for b_edge in dofs.boundary_edges() {
        let [p0, p1] = b_edge.points;
        let mut g_int = 0.0;
        for q in &line_quad {
            let x = Point2 {
                x: p0.x + q.point * (p1.x - p0.x),
                y: p0.y + q.point * (p1.y - p0.y),
            };
            let g_val = dirichlet(x);
            if !g_val.is_finite() {
                return Err(error("nonfinite Dirichlet boundary evaluation in RT0"));
            }
            g_int += q.weight * g_val;
        }
        // On boundary edge e, phi_e . n = s_e is constant, so -int_e g (phi_e . n) ds = -s_e |e| int_0^1 g ds.
        let contrib = -b_edge.sign * b_edge.length * g_int;
        if !contrib.is_finite() {
            return Err(error("nonfinite boundary RHS contribution in RT0"));
        }
        rhs[b_edge.flux_dof] += contrib;
        if !rhs[b_edge.flux_dof].is_finite() {
            return Err(error("nonfinite RT0 right hand side entry"));
        }
    }

    Ok((builder.into_csr()?, rhs))
}

/// Compute `(u_l2, sigma_l2)` error norms for an `RT0`–`DG0` solution `sol`
/// against exact potential `exact_u` and exact flux `exact_sigma = -grad u`,
/// integrated with [`triangle_degree_5`].
pub fn rt0_errors<U, S>(
    mesh: &Mesh2,
    dofs: &Rt0DofHandler,
    sol: &[f64],
    exact_u: U,
    exact_sigma: S,
) -> Result<(f64, f64)>
where
    U: Fn(Point2) -> f64,
    S: Fn(Point2) -> [f64; 2],
{
    dofs.validate_mesh(mesh)?;
    validate_solution(sol, dofs.total_dofs())?;
    let tri_quad = triangle_degree_5();
    let mut u_l2_sq = 0.0;
    let mut sigma_l2_sq = 0.0;

    for cell_idx in 0..mesh.cells().len() {
        let cell_id = CellId(cell_idx);
        let pts = mesh.cell_points(cell_id)?;
        let mapping = AffineTriangle::new(pts)?;
        let det = mapping.determinant();
        let f_dofs = dofs.cell_flux_dofs(cell_id)?;
        let signs = dofs.cell_edge_signs(cell_id)?;
        let u_h = sol[dofs.cell_pressure_dof(cell_id)?];

        for q in &tri_quad {
            let x = mapping.map(q.point);
            let w = det * q.weight;
            let basis = cell_basis_values(pts, signs, x)?;
            let s_h = combine_cell_flux(&basis, f_dofs, sol)?;

            let u_ex = exact_u(x);
            let s_ex = exact_sigma(x);
            if !u_ex.is_finite() || !s_ex[0].is_finite() || !s_ex[1].is_finite() {
                return Err(error("nonfinite exact solution evaluation in rt0_errors"));
            }

            let du = u_h - u_ex;
            let dsx = s_h[0] - s_ex[0];
            let dsy = s_h[1] - s_ex[1];
            u_l2_sq += w * du * du;
            sigma_l2_sq += w * (dsx * dsx + dsy * dsy);
        }
    }

    if !u_l2_sq.is_finite() || !sigma_l2_sq.is_finite() {
        return Err(error("nonfinite L2 error integral in rt0_errors"));
    }
    Ok((u_l2_sq.sqrt(), sigma_l2_sq.sqrt()))
}
