//! Variable-order `hp` finite elements for 2D `Q_p` quadrilaterals
//! (RFC-0010 / ADR-0013).
//!
//! Each cell of a conforming `QuadMesh` may carry its own polynomial degree
//! `p_K >= 1`. Across any shared edge between two cells of different degrees
//! `p_low < p_high`, exact `C^0` conformity is enforced via `AffineConstraints`:
//! the higher-degree cell's interior edge DoFs are constrained to the 1D
//! Gauss-Lobatto Lagrange interpolation of the lower-degree cell's edge DoFs.
//!
//! Conceptually aligned with deal.II's `hp::FECollection` / `hp` edge
//! constraints, implemented from first principles under ADR-0002 with zero
//! external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point2;
use crate::constraints::AffineConstraints;
use crate::grid::VertexId;
use crate::high_order::{gauss_legendre_1d, FeQ2d, Lagrange1d};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::{BilinearMap, QuadMesh};
use crate::{error, Result};
use std::collections::{BTreeMap, BTreeSet};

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

/// Recorded `p`-interface constraint between a lower-degree master edge and a
/// higher-degree slave edge.
#[derive(Debug, Clone)]
struct HpEdgeConstraint {
    slave_dofs: Vec<usize>,
    slave_degree: usize,
    /// Master edge DoFs in canonical `(lo -> hi)` order, including endpoints
    /// `[lo, interior..., hi]` (length `master_degree + 1`).
    master_edge_dofs: Vec<usize>,
    master_degree: usize,
}

/// Variable-degree `hp` DoF handler for scalar `Q_p` on a conforming `QuadMesh`.
#[derive(Debug, Clone)]
pub struct HpQuadDofHandler {
    cell_degrees: Vec<usize>,
    elements: BTreeMap<usize, FeQ2d>,
    dof_count: usize,
    cell_dofs: Vec<Vec<usize>>,
    boundary_dofs: Vec<usize>,
    dof_points: Vec<Point2>,
    edge_constraints: Vec<HpEdgeConstraint>,
}

impl HpQuadDofHandler {
    /// Construct a variable-order `hp` DoF numbering on `mesh`, where
    /// `cell_degrees[c]` is the polynomial degree `p_c >= 1` assigned to cell `c`.
    pub fn new(mesh: &QuadMesh, cell_degrees: Vec<usize>) -> Result<Self> {
        if cell_degrees.len() != mesh.cells().len() {
            return Err(error("cell_degrees length must match mesh cell count"));
        }
        if cell_degrees.iter().any(|&p| p == 0) {
            return Err(error("all hp cell degrees must be at least 1"));
        }

        let mut elements: BTreeMap<usize, FeQ2d> = BTreeMap::new();
        for &p in &cell_degrees {
            if !elements.contains_key(&p) {
                elements.insert(p, FeQ2d::new(p)?);
            }
        }

        // First pass: find the minimum degree on every canonical edge.
        // The lowest degree touching an edge owns the master edge DoFs.
        let mut edge_min_degree: BTreeMap<(VertexId, VertexId), usize> = BTreeMap::new();
        for (c_idx, cell) in mesh.cells().iter().enumerate() {
            let p = cell_degrees[c_idx];
            let edges = [
                edge_key(cell[0], cell[1]),
                edge_key(cell[1], cell[2]),
                edge_key(cell[3], cell[2]),
                edge_key(cell[0], cell[3]),
            ];
            for key in edges {
                edge_min_degree
                    .entry(key)
                    .and_modify(|min_p| {
                        if p < *min_p {
                            *min_p = p;
                        }
                    })
                    .or_insert(p);
            }
        }

        let boundary_edge_keys: BTreeSet<(VertexId, VertexId)> = mesh
            .boundary_edges()
            .iter()
            .map(|&[a, b]| edge_key(a, b))
            .collect();
        let mut boundary_set: BTreeSet<usize> =
            mesh.boundary_vertices().iter().map(|v| v.0).collect();

        let mut next_dof = mesh.vertices().len();
        let mut dof_points = mesh.vertices().to_vec();

        // Pre-allocate master interior DoFs for every edge with `min_degree > 1`
        // in canonical `(lo -> hi)` order.
        let mut master_edge_interior: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
        for (&key, &min_p) in &edge_min_degree {
            if min_p <= 1 {
                continue;
            }
            let basis = Lagrange1d::gauss_lobatto(min_p)?;
            let pa = mesh.vertices()[key.0 .0];
            let pb = mesh.vertices()[key.1 .0];
            let mut ids = Vec::with_capacity(min_p - 1);
            for k in 1..min_p {
                let t = basis.nodes()[k];
                let id = next_dof;
                next_dof += 1;
                dof_points.push(Point2 {
                    x: pa.x + t * (pb.x - pa.x),
                    y: pa.y + t * (pb.y - pa.y),
                });
                if boundary_edge_keys.contains(&key) {
                    boundary_set.insert(id);
                }
                ids.push(id);
            }
            master_edge_interior.insert(key, ids);
        }

        let mut cell_dofs = Vec::with_capacity(mesh.cells().len());
        let mut edge_constraints = Vec::new();

        for (c_idx, cell) in mesh.cells().iter().enumerate() {
            let p = cell_degrees[c_idx];
            let m = p + 1;
            let basis = Lagrange1d::gauss_lobatto(p)?;
            let pts = [
                mesh.vertices()[cell[0].0],
                mesh.vertices()[cell[1].0],
                mesh.vertices()[cell[2].0],
                mesh.vertices()[cell[3].0],
            ];
            let _ = BilinearMap::new(pts)?;
            let mut local = vec![0usize; m * m];

            // 4 corners (always shared across all degrees)
            local[0] = cell[0].0;
            local[p] = cell[1].0;
            local[m * m - 1] = cell[2].0;
            local[p * m] = cell[3].0;

            // 4 edges: bottom (0->1), right (1->2), top (3->2), left (0->3)
            let edge_specs: [(VertexId, VertexId, Box<dyn Fn(usize) -> usize>); 4] = [
                (cell[0], cell[1], Box::new(move |k| k)),
                (cell[1], cell[2], Box::new(move |k| k * m + p)),
                (cell[3], cell[2], Box::new(move |k| p * m + k)),
                (cell[0], cell[3], Box::new(move |k| k * m)),
            ];
            if p > 1 {
                for (start, end, slot_fn) in &edge_specs {
                    let key = edge_key(*start, *end);
                    let min_p = edge_min_degree[&key];
                    let forward = *start < *end;

                    if p == min_p {
                        // Share the master interior edge DoFs directly.
                        let assigned = &master_edge_interior[&key];
                        for k in 1..p {
                            let idx = if forward { k - 1 } else { p - 1 - k };
                            local[slot_fn(k)] = assigned[idx];
                        }
                    } else {
                        // Higher-degree side of a p-interface: allocate slave
                        // interior DoFs in canonical (lo -> hi) order and
                        // record the exact Lagrange interpolation constraint.
                        let pa = mesh.vertices()[key.0 .0];
                        let pb = mesh.vertices()[key.1 .0];
                        let mut slave_ids = Vec::with_capacity(p - 1);
                        for k in 1..p {
                            let t = basis.nodes()[k];
                            let id = next_dof;
                            next_dof += 1;
                            dof_points.push(Point2 {
                                x: pa.x + t * (pb.x - pa.x),
                                y: pa.y + t * (pb.y - pa.y),
                            });
                            slave_ids.push(id);
                        }
                        for k in 1..p {
                            let idx = if forward { k - 1 } else { p - 1 - k };
                            local[slot_fn(k)] = slave_ids[idx];
                        }
                        let mut master_edge = Vec::with_capacity(min_p + 1);
                        master_edge.push(key.0 .0);
                        if let Some(m_int) = master_edge_interior.get(&key) {
                            master_edge.extend_from_slice(m_int);
                        }
                        master_edge.push(key.1 .0);
                        edge_constraints.push(HpEdgeConstraint {
                            slave_dofs: slave_ids,
                            slave_degree: p,
                            master_edge_dofs: master_edge,
                            master_degree: min_p,
                        });
                    }
                }

                // Cell interior DoFs
                for iy in 1..p {
                    for ix in 1..p {
                        let id = next_dof;
                        next_dof += 1;
                        let ref_pt = Point2::new(basis.nodes()[ix], basis.nodes()[iy])?;
                        dof_points.push(bilinear_map_point(&pts, ref_pt)?);
                        local[iy * m + ix] = id;
                    }
                }
            }
            cell_dofs.push(local);
        }

        Ok(Self {
            cell_degrees,
            elements,
            dof_count: next_dof,
            cell_dofs,
            boundary_dofs: boundary_set.into_iter().collect(),
            dof_points,
            edge_constraints,
        })
    }

    pub fn cell_degree(&self, cell: usize) -> Result<usize> {
        self.cell_degrees
            .get(cell)
            .copied()
            .ok_or_else(|| error("cell index out of range"))
    }

    pub fn fe_for_degree(&self, degree: usize) -> Result<&FeQ2d> {
        self.elements
            .get(&degree)
            .ok_or_else(|| error("degree not present in HpQuadDofHandler"))
    }

    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    pub fn cell_dofs(&self, cell: usize) -> Result<&[usize]> {
        self.cell_dofs
            .get(cell)
            .map(Vec::as_slice)
            .ok_or_else(|| error("cell index out of range"))
    }

    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    pub fn dof_points(&self) -> &[Point2] {
        &self.dof_points
    }

    /// Number of constrained `hp` interface slave DoFs.
    pub fn hp_slave_count(&self) -> usize {
        self.edge_constraints
            .iter()
            .map(|c| c.slave_dofs.len())
            .sum()
    }

    /// Build the `AffineConstraints` enforcing exact `C^0` continuity across
    /// every variable-degree `p`-interface.
    ///
    /// Callers may add Dirichlet rules on `self.boundary_dofs()` into the
    /// returned builder before calling `close()`.
    pub fn hp_constraints(&self) -> Result<AffineConstraints> {
        let mut builder = AffineConstraints::new(self.dof_count);
        for c in &self.edge_constraints {
            let slave_basis = Lagrange1d::gauss_lobatto(c.slave_degree)?;
            let master_basis = Lagrange1d::gauss_lobatto(c.master_degree)?;
            for (slot, &slave_dof) in c.slave_dofs.iter().enumerate() {
                let t = slave_basis.nodes()[slot + 1];
                let weights = master_basis.values(t);
                let terms: Vec<(usize, f64)> = c
                    .master_edge_dofs
                    .iter()
                    .copied()
                    .zip(weights.into_iter())
                    .filter(|&(_, w)| w.abs() > 1e-15)
                    .collect();
                builder.add(slave_dof, 0.0, &terms)?;
            }
        }
        Ok(builder)
    }
}

/// Assemble the scalar Poisson stiffness matrix and load vector for a
/// variable-order `hp` `Q_p` space on `QuadMesh`.
pub fn assemble_poisson_hp_quad<F: Fn(Point2) -> f64>(
    mesh: &QuadMesh,
    dofs: &HpQuadDofHandler,
    source: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut rhs = vec![0.0; dofs.dof_count()];

    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let p = dofs.cell_degree(c_idx)?;
        let fe = dofs.fe_for_degree(p)?;
        let q1d = gauss_legendre_1d(p + 1)?;
        let nd = fe.dof_count();
        let pts = [
            mesh.vertices()[cell[0].0],
            mesh.vertices()[cell[1].0],
            mesh.vertices()[cell[2].0],
            mesh.vertices()[cell[3].0],
        ];
        let _ = BilinearMap::new(pts)?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        let mut ke = vec![0.0; nd * nd];
        let mut fe_vec = vec![0.0; nd];

        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let phys = bilinear_map_point(&pts, ref_pt)?;
                let j = bilinear_jacobian(&pts, ref_pt);
                let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                if !det.is_finite() || det <= 0.0 {
                    return Err(error("invalid quadrilateral Jacobian"));
                }
                let jxw = det * qx.weight * qy.weight;
                let vals = fe.shape_values(ref_pt);
                let rgrads = fe.reference_gradients(ref_pt);
                let mut pgrads = Vec::with_capacity(nd);
                for g in &rgrads {
                    pgrads.push([
                        (j[1][1] * g[0] - j[1][0] * g[1]) / det,
                        (-j[0][1] * g[0] + j[0][0] * g[1]) / det,
                    ]);
                }
                let f_val = source(phys);
                if !f_val.is_finite() {
                    return Err(error("source function returned nonfinite value"));
                }
                for i in 0..nd {
                    fe_vec[i] += f_val * vals[i] * jxw;
                    for col in 0..nd {
                        ke[i * nd + col] +=
                            (pgrads[i][0] * pgrads[col][0] + pgrads[i][1] * pgrads[col][1]) * jxw;
                    }
                }
            }
        }
        for i in 0..nd {
            rhs[local_dofs[i]] += fe_vec[i];
            for col in 0..nd {
                coo.add(local_dofs[i], local_dofs[col], ke[i * nd + col])?;
            }
        }
    }
    Ok((coo.into_csr()?, rhs))
}

/// Compute `(L2, H1_seminorm)` errors for a reconstructed `hp` `Q_p` solution.
pub fn hp_quad_errors<F, G>(
    mesh: &QuadMesh,
    dofs: &HpQuadDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> [f64; 2],
{
    if u.len() != dofs.dof_count() {
        return Err(error("solution vector length does not match DoF count"));
    }
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;
    for (c_idx, cell) in mesh.cells().iter().enumerate() {
        let p = dofs.cell_degree(c_idx)?;
        let fe = dofs.fe_for_degree(p)?;
        let q1d = gauss_legendre_1d(p + 2)?;
        let nd = fe.dof_count();
        let pts = [
            mesh.vertices()[cell[0].0],
            mesh.vertices()[cell[1].0],
            mesh.vertices()[cell[2].0],
            mesh.vertices()[cell[3].0],
        ];
        let local_dofs = dofs.cell_dofs(c_idx)?;
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let phys = bilinear_map_point(&pts, ref_pt)?;
                let j = bilinear_jacobian(&pts, ref_pt);
                let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                let jxw = det * qx.weight * qy.weight;
                let vals = fe.shape_values(ref_pt);
                let rgrads = fe.reference_gradients(ref_pt);
                let mut uh = 0.0;
                let mut gh = [0.0; 2];
                for i in 0..nd {
                    let ui = u[local_dofs[i]];
                    uh += ui * vals[i];
                    gh[0] += ui * (j[1][1] * rgrads[i][0] - j[1][0] * rgrads[i][1]) / det;
                    gh[1] += ui * (-j[0][1] * rgrads[i][0] + j[0][0] * rgrads[i][1]) / det;
                }
                let du = uh - exact(phys);
                let eg = exact_grad(phys);
                let dg0 = gh[0] - eg[0];
                let dg1 = gh[1] - eg[1];
                l2_sq += du * du * jxw;
                h1_sq += (dg0 * dg0 + dg1 * dg1) * jxw;
            }
        }
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
