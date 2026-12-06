//! Discontinuous Galerkin (SIPG) finite elements for scalar Poisson on `QuadMesh`.
//!
//! Provides completely discontinuous cell-local `Q_p` (`p >= 1`) spaces via
//! [`DgQuadDofHandler`], Symmetric Interior Penalty Galerkin (SIPG) assembly
//! with Nitsche weak Dirichlet boundary conditions via
//! [`assemble_poisson_dg_quad`], and broken `L^2` / `H^1`-seminorm error
//! evaluation via [`dg_quad_errors`].
//!
//! Implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point2;
use crate::grid::{CellId, VertexId};
use crate::high_order::{gauss_legendre_1d, FeQ2d};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::{BilinearMap, QuadMesh};
use crate::quadrature::LineQuadraturePoint;
use crate::{error, Result};
use std::collections::BTreeMap;
use std::ops::Range;

/// Discontinuous Galerkin DoF handler for scalar `Q_p` (`p >= 1`) on `QuadMesh`.
///
/// Each cell `c` owns a contiguous block `[c * nd .. (c + 1) * nd]` of
/// cell-local degrees of freedom, where `nd = (p + 1)^2`. No inter-element
/// continuity is enforced in the DoF numbering.
#[derive(Debug, Clone)]
pub struct DgQuadDofHandler {
    fe: FeQ2d,
    n_cells: usize,
    dof_count: usize,
}

impl DgQuadDofHandler {
    /// Allocate completely discontinuous cell-local `Q_degree` DoFs on `mesh`.
    pub fn new(mesh: &QuadMesh, degree: usize) -> Result<Self> {
        let fe = FeQ2d::new(degree)?;
        let n_cells = mesh.cells().len();
        let dof_count = n_cells
            .checked_mul(fe.dof_count())
            .ok_or_else(|| error("DG DoF count overflow"))?;
        Ok(Self {
            fe,
            n_cells,
            dof_count,
        })
    }

    /// Underlying scalar `Q_p` reference finite element.
    pub fn fe(&self) -> &FeQ2d {
        &self.fe
    }

    /// Total number of discontinuous global DoFs across all cells.
    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    /// Number of cells this DoF handler was constructed for.
    pub fn cell_count(&self) -> usize {
        self.n_cells
    }

    /// Contiguous global DoF index range owned by `cell`.
    pub fn cell_dofs(&self, cell: usize) -> Result<Range<usize>> {
        if cell >= self.n_cells {
            return Err(error("cell index out of range"));
        }
        let nd = self.fe.dof_count();
        let start = cell * nd;
        Ok(start..(start + nd))
    }
}

#[derive(Debug, Clone, Copy)]
struct EdgeSide {
    cell: usize,
    local_edge: usize,
}

#[derive(Debug, Clone, Copy)]
enum EdgeTopology {
    Boundary(EdgeSide),
    Interior(EdgeSide, EdgeSide),
}

fn edge_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn bilinear_map_point(points: &[Point2; 4], p: Point2) -> Result<Point2> {
    let [a, b, c, d] = *points;
    let x = a.x + p.x * (b.x - a.x) + p.y * ((d.x - a.x) + p.x * ((c.x - d.x) - (b.x - a.x)));
    let y = a.y + p.x * (b.y - a.y) + p.y * ((d.y - a.y) + p.x * ((c.y - d.y) - (b.y - a.y)));
    Point2::new(x, y)
}

fn bilinear_jacobian(points: &[Point2; 4], p: Point2) -> [[f64; 2]; 2] {
    let [a, b, c, d] = *points;
    [
        [
            (1.0 - p.y) * (b.x - a.x) + p.y * (c.x - d.x),
            (1.0 - p.x) * (d.x - a.x) + p.x * (c.x - b.x),
        ],
        [
            (1.0 - p.y) * (b.y - a.y) + p.y * (c.y - d.y),
            (1.0 - p.x) * (d.y - a.y) + p.x * (c.y - b.y),
        ],
    ]
}

fn eval_cell_basis(
    fe: &FeQ2d,
    points: &[Point2; 4],
    ref_pt: Point2,
) -> Result<(Vec<f64>, Vec<[f64; 2]>, f64)> {
    let j = bilinear_jacobian(points, ref_pt);
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if !det.is_finite() || det <= 0.0 {
        return Err(error("invalid quadrilateral Jacobian"));
    }
    let vals = fe.shape_values(ref_pt);
    let rgrads = fe.reference_gradients(ref_pt);
    let mut pgrads = Vec::with_capacity(rgrads.len());
    for g in &rgrads {
        let gx = (j[1][1] * g[0] - j[1][0] * g[1]) / det;
        let gy = (-j[0][1] * g[0] + j[0][0] * g[1]) / det;
        if !gx.is_finite() || !gy.is_finite() {
            return Err(error("nonfinite physical shape gradient"));
        }
        pgrads.push([gx, gy]);
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite shape value"));
    }
    Ok((vals, pgrads, det))
}

fn edge_ref_point(local_edge: usize, t: f64) -> Result<Point2> {
    match local_edge {
        0 => Point2::new(t, 0.0),
        1 => Point2::new(1.0, t),
        2 => Point2::new(1.0 - t, 1.0),
        3 => Point2::new(0.0, 1.0 - t),
        _ => Err(error("local edge index out of range")),
    }
}

fn collect_mesh_edges(mesh: &QuadMesh) -> Result<BTreeMap<(VertexId, VertexId), EdgeTopology>> {
    let cells = mesh.cells();
    let mut edges = BTreeMap::new();
    for (c_idx, cell) in cells.iter().enumerate() {
        for local_edge in 0..4 {
            let a = cell[local_edge];
            let b = cell[(local_edge + 1) % 4];
            let key = edge_key(a, b);
            let side = EdgeSide {
                cell: c_idx,
                local_edge,
            };
            match edges.get(&key).copied() {
                None => {
                    edges.insert(key, EdgeTopology::Boundary(side));
                }
                Some(EdgeTopology::Boundary(plus)) => {
                    let plus_cell = cells[plus.cell];
                    let plus_a = plus_cell[plus.local_edge];
                    let plus_b = plus_cell[(plus.local_edge + 1) % 4];
                    if plus_a != b || plus_b != a {
                        return Err(error("inconsistent orientation across shared edge"));
                    }
                    edges.insert(key, EdgeTopology::Interior(plus, side));
                }
                Some(EdgeTopology::Interior(_, _)) => {
                    return Err(error("non-manifold edge"));
                }
            }
        }
    }
    Ok(edges)
}

fn edge_geometry(mesh: &QuadMesh, side: EdgeSide, penalty: f64) -> Result<(f64, [f64; 2], f64)> {
    let cell = mesh.cells()[side.cell];
    let va = mesh.vertices()[cell[side.local_edge].0];
    let vb = mesh.vertices()[cell[(side.local_edge + 1) % 4].0];
    let dx = vb.x - va.x;
    let dy = vb.y - va.y;
    let h_e = dx.hypot(dy);
    if !h_e.is_finite() || h_e <= 0.0 {
        return Err(error("invalid quadrilateral edge length"));
    }
    // Cell vertices are counterclockwise, so rotating tangent (dx, dy) clockwise
    // yields the unit outward normal.
    let normal = [dy / h_e, -dx / h_e];
    let sigma_over_h = penalty / h_e;
    if !sigma_over_h.is_finite() || normal.iter().any(|x| !x.is_finite()) {
        return Err(error("nonfinite edge penalty or normal"));
    }
    Ok((h_e, normal, sigma_over_h))
}

fn add_symmetric_block(coo: &mut CooBuilder, dofs: &[usize], mat: &[f64]) -> Result<()> {
    let m = dofs.len();
    for row in 0..m {
        for col in row..m {
            let val = mat[row * m + col];
            coo.add(dofs[row], dofs[col], val)?;
            if row != col {
                coo.add(dofs[col], dofs[row], val)?;
            }
        }
    }
    Ok(())
}

fn assemble_cell_volume<F: Fn(Point2) -> f64>(
    mesh: &QuadMesh,
    dofs: &DgQuadDofHandler,
    c_idx: usize,
    q1d: &[LineQuadraturePoint],
    source: &F,
    coo: &mut CooBuilder,
    rhs: &mut [f64],
) -> Result<()> {
    let pts = mesh.cell_points(CellId(c_idx))?;
    let _ = BilinearMap::new(pts)?;
    let cell_dofs: Vec<usize> = dofs.cell_dofs(c_idx)?.collect();
    let nd = cell_dofs.len();
    let mut ke = vec![0.0; nd * nd];
    let mut fe_vec = vec![0.0; nd];

    for qy in q1d {
        for qx in q1d {
            let ref_pt = Point2::new(qx.point, qy.point)?;
            let phys = bilinear_map_point(&pts, ref_pt)?;
            let (vals, pgrads, det) = eval_cell_basis(dofs.fe(), &pts, ref_pt)?;
            let jxw = det * qx.weight * qy.weight;
            if !jxw.is_finite() || jxw <= 0.0 {
                return Err(error("invalid volume quadrature weight"));
            }
            let f_val = source(phys);
            if !f_val.is_finite() {
                return Err(error("source function returned nonfinite value"));
            }
            for row in 0..nd {
                fe_vec[row] += f_val * vals[row] * jxw;
                for col in row..nd {
                    ke[row * nd + col] +=
                        (pgrads[row][0] * pgrads[col][0] + pgrads[row][1] * pgrads[col][1]) * jxw;
                }
            }
        }
    }

    for (row, &dof) in cell_dofs.iter().enumerate() {
        rhs[dof] += fe_vec[row];
    }
    add_symmetric_block(coo, &cell_dofs, &ke)
}

fn assemble_interior_edge(
    mesh: &QuadMesh,
    dofs: &DgQuadDofHandler,
    plus: EdgeSide,
    minus: EdgeSide,
    penalty: f64,
    q1d: &[LineQuadraturePoint],
    coo: &mut CooBuilder,
) -> Result<()> {
    let (h_e, normal, sigma_over_h) = edge_geometry(mesh, plus, penalty)?;
    let pts_plus = mesh.cell_points(CellId(plus.cell))?;
    let pts_minus = mesh.cell_points(CellId(minus.cell))?;
    let nd = dofs.fe().dof_count();
    let m = nd
        .checked_mul(2)
        .ok_or_else(|| error("edge DoF count overflow"))?;
    let mut global_dofs = Vec::with_capacity(m);
    global_dofs.extend(dofs.cell_dofs(plus.cell)?);
    global_dofs.extend(dofs.cell_dofs(minus.cell)?);

    let mut k_edge = vec![0.0; m * m];
    let mut jump = vec![0.0; m];
    let mut avg_dn = vec![0.0; m];

    for qp in q1d {
        let t = qp.point;
        let ds = h_e * qp.weight;
        if !ds.is_finite() || ds <= 0.0 {
            return Err(error("invalid edge quadrature weight"));
        }
        // `plus` traverses A -> B at parameter `t`; `minus` traverses B -> A,
        // so `1 - t` hits the exact same physical point on the shared edge.
        let ref_plus = edge_ref_point(plus.local_edge, t)?;
        let ref_minus = edge_ref_point(minus.local_edge, 1.0 - t)?;
        let (val_plus, grad_plus, _) = eval_cell_basis(dofs.fe(), &pts_plus, ref_plus)?;
        let (val_minus, grad_minus, _) = eval_cell_basis(dofs.fe(), &pts_minus, ref_minus)?;

        for i in 0..nd {
            jump[i] = val_plus[i];
            avg_dn[i] = 0.5 * (grad_plus[i][0] * normal[0] + grad_plus[i][1] * normal[1]);
            jump[nd + i] = -val_minus[i];
            avg_dn[nd + i] = 0.5 * (grad_minus[i][0] * normal[0] + grad_minus[i][1] * normal[1]);
        }

        for row in 0..m {
            for col in row..m {
                k_edge[row * m + col] += (-avg_dn[col] * jump[row] - avg_dn[row] * jump[col]
                    + sigma_over_h * jump[col] * jump[row])
                    * ds;
            }
        }
    }

    add_symmetric_block(coo, &global_dofs, &k_edge)
}

#[allow(clippy::too_many_arguments)]
fn assemble_boundary_edge<G: Fn(Point2) -> f64>(
    mesh: &QuadMesh,
    dofs: &DgQuadDofHandler,
    side: EdgeSide,
    penalty: f64,
    q1d: &[LineQuadraturePoint],
    dirichlet: &G,
    coo: &mut CooBuilder,
    rhs: &mut [f64],
) -> Result<()> {
    let (h_e, normal, sigma_over_h) = edge_geometry(mesh, side, penalty)?;
    let pts = mesh.cell_points(CellId(side.cell))?;
    let cell_dofs: Vec<usize> = dofs.cell_dofs(side.cell)?.collect();
    let nd = cell_dofs.len();

    let mut k_edge = vec![0.0; nd * nd];
    let mut rhs_edge = vec![0.0; nd];
    let mut dn = vec![0.0; nd];

    for qp in q1d {
        let ds = h_e * qp.weight;
        if !ds.is_finite() || ds <= 0.0 {
            return Err(error("invalid edge quadrature weight"));
        }
        let ref_pt = edge_ref_point(side.local_edge, qp.point)?;
        let phys = bilinear_map_point(&pts, ref_pt)?;
        let g_val = dirichlet(phys);
        if !g_val.is_finite() {
            return Err(error("Dirichlet function returned nonfinite value"));
        }
        let (vals, grads, _) = eval_cell_basis(dofs.fe(), &pts, ref_pt)?;
        for i in 0..nd {
            dn[i] = grads[i][0] * normal[0] + grads[i][1] * normal[1];
        }

        for row in 0..nd {
            rhs_edge[row] += (-dn[row] * g_val + sigma_over_h * g_val * vals[row]) * ds;
            for col in row..nd {
                k_edge[row * nd + col] += (-dn[col] * vals[row] - dn[row] * vals[col]
                    + sigma_over_h * vals[col] * vals[row])
                    * ds;
            }
        }
    }

    for (row, &dof) in cell_dofs.iter().enumerate() {
        rhs[dof] += rhs_edge[row];
    }
    add_symmetric_block(coo, &cell_dofs, &k_edge)
}

/// Assemble the Symmetric Interior Penalty Galerkin (SIPG) matrix and load
/// vector for `-Δu = source` in `Ω` with Nitsche weak Dirichlet boundary
/// condition `u = dirichlet` on `∂Ω`.
///
/// `penalty` (`σ`) must be finite and strictly positive; sufficiently large
/// values (for instance `10.0 * ((p + 1) as f64).powi(2)`) guarantee coercivity
/// and a symmetric positive definite system.
pub fn assemble_poisson_dg_quad<F, G>(
    mesh: &QuadMesh,
    dofs: &DgQuadDofHandler,
    penalty: f64,
    source: F,
    dirichlet: G,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> f64,
{
    if !penalty.is_finite() || penalty <= 0.0 {
        return Err(error("DG penalty must be finite and positive"));
    }
    if dofs.cell_count() != mesh.cells().len() {
        return Err(error("DgQuadDofHandler cell count does not match mesh"));
    }

    let q1d = gauss_legendre_1d(dofs.fe().degree() + 1)?;
    let n = dofs.dof_count();
    let mut coo = CooBuilder::new(n, n);
    let mut rhs = vec![0.0; n];

    for c_idx in 0..mesh.cells().len() {
        assemble_cell_volume(mesh, dofs, c_idx, &q1d, &source, &mut coo, &mut rhs)?;
    }

    let edges = collect_mesh_edges(mesh)?;
    for topo in edges.values() {
        match *topo {
            EdgeTopology::Interior(plus, minus) => {
                assemble_interior_edge(mesh, dofs, plus, minus, penalty, &q1d, &mut coo)?;
            }
            EdgeTopology::Boundary(side) => {
                assemble_boundary_edge(
                    mesh, dofs, side, penalty, &q1d, &dirichlet, &mut coo, &mut rhs,
                )?;
            }
        }
    }

    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite assembled DG right hand side"));
    }
    Ok((coo.into_csr()?, rhs))
}

/// Compute `(L2, broken_H1_seminorm)` errors for a discontinuous `Q_p` solution
/// on `QuadMesh` using `(p + 2) x (p + 2)` Gauss-Legendre quadrature.
pub fn dg_quad_errors<F, G>(
    mesh: &QuadMesh,
    dofs: &DgQuadDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> [f64; 2],
{
    if dofs.cell_count() != mesh.cells().len() {
        return Err(error("DgQuadDofHandler cell count does not match mesh"));
    }
    if u.len() != dofs.dof_count() || u.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid DG solution vector"));
    }

    let q1d = gauss_legendre_1d(dofs.fe().degree() + 2)?;
    let nd = dofs.fe().dof_count();
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for c_idx in 0..mesh.cells().len() {
        let pts = mesh.cell_points(CellId(c_idx))?;
        let _ = BilinearMap::new(pts)?;
        let u_cell = &u[dofs.cell_dofs(c_idx)?];

        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let phys = bilinear_map_point(&pts, ref_pt)?;
                let (vals, pgrads, det) = eval_cell_basis(dofs.fe(), &pts, ref_pt)?;
                let jxw = det * qx.weight * qy.weight;
                if !jxw.is_finite() || jxw <= 0.0 {
                    return Err(error("invalid quadrature weight"));
                }

                let mut uh = 0.0;
                let mut gh = [0.0; 2];
                for i in 0..nd {
                    let ui = u_cell[i];
                    uh += ui * vals[i];
                    gh[0] += ui * pgrads[i][0];
                    gh[1] += ui * pgrads[i][1];
                }
                let ex = exact(phys);
                let eg = exact_grad(phys);
                if !ex.is_finite() || eg.iter().any(|v| !v.is_finite()) {
                    return Err(error("exact solution returned nonfinite value"));
                }
                let du = uh - ex;
                let dg0 = gh[0] - eg[0];
                let dg1 = gh[1] - eg[1];
                l2_sq += du * du * jxw;
                h1_sq += (dg0 * dg0 + dg1 * dg1) * jxw;
            }
        }
    }

    if !l2_sq.is_finite() || !h1_sq.is_finite() {
        return Err(error("nonfinite integrated DG error"));
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
