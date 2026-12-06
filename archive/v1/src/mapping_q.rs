//! Isoparametric curved `Q_p` mappings (`MappingQ2d`) and 2D geometric manifolds
//! (`Manifold2d`, `FlatManifold2d`, `PolarManifold2d`) for quadrilaterals.
//!
//! Conceptually aligned with deal.II's `MappingQ` and `PolarManifold`,
//! implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point2;
use crate::grid::VertexId;
use crate::high_order::{gauss_legendre_1d, gauss_lobatto_1d, FeQ2d, QuadDofHandler};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::QuadMesh;
use crate::{error, Result};
use std::f64::consts::FRAC_PI_2;

/// Geometric manifold projecting points onto a curved domain boundary or surface.
pub trait Manifold2d {
    /// Project `p` onto the manifold geometry.
    fn project(&self, p: Point2) -> Point2;
}

/// Identity (Euclidean) manifold leaving coordinates unchanged.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlatManifold2d;

impl Manifold2d for FlatManifold2d {
    fn project(&self, p: Point2) -> Point2 {
        p
    }
}

/// Circular polar manifold centered at `center` with target radius `radius`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarManifold2d {
    pub center: Point2,
    pub radius: f64,
}

impl PolarManifold2d {
    /// Construct a validated `PolarManifold2d` with finite center and positive radius.
    pub fn new(center: Point2, radius: f64) -> Result<Self> {
        if !center.x.is_finite() || !center.y.is_finite() {
            return Err(error("PolarManifold2d center must be finite"));
        }
        if !radius.is_finite() || radius <= 0.0 {
            return Err(error("PolarManifold2d radius must be finite and positive"));
        }
        Ok(Self { center, radius })
    }
}

impl Manifold2d for PolarManifold2d {
    fn project(&self, p: Point2) -> Point2 {
        let dx = p.x - self.center.x;
        let dy = p.y - self.center.y;
        if !dx.is_finite() || !dy.is_finite() || !self.radius.is_finite() {
            return p;
        }
        let dist = dx.hypot(dy);
        if dist == 0.0 {
            return Point2 {
                x: self.center.x + self.radius,
                y: self.center.y,
            };
        }
        let scale = self.radius / dist;
        Point2 {
            x: self.center.x + dx * scale,
            y: self.center.y + dy * scale,
        }
    }
}

fn check_reference(p: Point2) -> Result<()> {
    if !p.x.is_finite() || !p.y.is_finite() {
        return Err(error("reference point coordinates must be finite"));
    }
    Ok(())
}

/// Isoparametric tensor-product `Q_p` mapping from `[0, 1]^2` onto a curved
/// physical quadrilateral.
///
/// Control points follow `FeQ2d` lexicographic order:
/// `index(ix, iy) = iy * (p + 1) + ix` at `(p + 1) x (p + 1)` Gauss-Lobatto
/// support points.
#[derive(Debug, Clone)]
pub struct MappingQ2d {
    fe: FeQ2d,
    control_points: Vec<Point2>,
}

impl MappingQ2d {
    /// Construct and validate a degree-`degree` (`>= 1`) quadrilateral mapping.
    ///
    /// Rejects mismatched control-point counts, non-finite coordinates,
    /// collapsed geometry, and non-positive Jacobian determinants at any of the
    /// `(degree + 1)^2` Gauss-Legendre points.
    pub fn new(degree: usize, control_points: Vec<Point2>) -> Result<Self> {
        let fe = FeQ2d::new(degree)?;
        let expected = fe.dof_count();
        if control_points.len() != expected {
            return Err(error(
                "MappingQ2d control_points length does not match (degree + 1)^2",
            ));
        }
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for cp in &control_points {
            if !cp.x.is_finite() || !cp.y.is_finite() {
                return Err(error("MappingQ2d control points must be finite"));
            }
            min_x = min_x.min(cp.x);
            max_x = max_x.max(cp.x);
            min_y = min_y.min(cp.y);
            max_y = max_y.max(cp.y);
        }
        let dx = max_x - min_x;
        let dy = max_y - min_y;
        let scale = dx * dx + dy * dy;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(error("MappingQ2d control points are degenerate"));
        }

        let mapping = Self { fe, control_points };
        let q1d = gauss_legendre_1d(degree + 1)?;
        let min_det = 64.0 * f64::EPSILON * scale;
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let det = mapping.determinant(ref_pt)?;
                if !det.is_finite() || det <= min_det {
                    return Err(error(
                        "MappingQ2d has nonpositive or degenerate Jacobian determinant",
                    ));
                }
            }
        }
        Ok(mapping)
    }

    /// Underlying `FeQ2d` geometry space.
    pub fn fe(&self) -> &FeQ2d {
        &self.fe
    }

    /// Polynomial degree of the mapping.
    pub fn degree(&self) -> usize {
        self.fe.degree()
    }

    /// Physical control points in `FeQ2d` lexicographic order.
    pub fn control_points(&self) -> &[Point2] {
        &self.control_points
    }

    /// Map a reference point `(xi, eta)` to physical coordinates `(x, y)`.
    pub fn map(&self, ref_pt: Point2) -> Result<Point2> {
        check_reference(ref_pt)?;
        let vals = self.fe.shape_values(ref_pt);
        let mut x = 0.0;
        let mut y = 0.0;
        for (val, cp) in vals.iter().zip(&self.control_points) {
            x += val * cp.x;
            y += val * cp.y;
        }
        Point2::new(x, y)
    }

    /// Jacobian matrix `[[dx/dxi, dx/deta], [dy/dxi, dy/deta]]` at `ref_pt`.
    pub fn jacobian(&self, ref_pt: Point2) -> Result<[[f64; 2]; 2]> {
        check_reference(ref_pt)?;
        let grads = self.fe.reference_gradients(ref_pt);
        let mut j = [[0.0; 2]; 2];
        for (g, cp) in grads.iter().zip(&self.control_points) {
            j[0][0] += g[0] * cp.x;
            j[0][1] += g[1] * cp.x;
            j[1][0] += g[0] * cp.y;
            j[1][1] += g[1] * cp.y;
        }
        if j.iter().flatten().any(|v| !v.is_finite()) {
            return Err(error("nonfinite MappingQ2d Jacobian"));
        }
        Ok(j)
    }

    /// Determinant of the Jacobian at `ref_pt`.
    pub fn determinant(&self, ref_pt: Point2) -> Result<f64> {
        let j = self.jacobian(ref_pt)?;
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if !det.is_finite() {
            return Err(error("nonfinite MappingQ2d Jacobian determinant"));
        }
        Ok(det)
    }

    /// Physical gradients `J^{-T} grad_ref(phi_i)` of all shape functions in `fe`
    /// evaluated at `ref_pt`.
    pub fn physical_gradients(&self, fe: &FeQ2d, ref_pt: Point2) -> Result<Vec<[f64; 2]>> {
        let j = self.jacobian(ref_pt)?;
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if !det.is_finite() || det <= 0.0 {
            return Err(error(
                "MappingQ2d Jacobian determinant must be finite and positive",
            ));
        }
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
        Ok(pgrads)
    }

    /// Integrate the cell area `int_{[0, 1]^2} det(J) dxi deta` using
    /// `(degree + 2)^2` Gauss-Legendre quadrature.
    pub fn area(&self) -> Result<f64> {
        let q1d = gauss_legendre_1d(self.fe.degree() + 2)?;
        let mut total = 0.0;
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let det = self.determinant(ref_pt)?;
                if !det.is_finite() || det <= 0.0 {
                    return Err(error(
                        "nonpositive or nonfinite Jacobian determinant in area integration",
                    ));
                }
                total += det * qx.weight * qy.weight;
            }
        }
        if !total.is_finite() {
            return Err(error("nonfinite integrated cell area"));
        }
        Ok(total)
    }
}

/// A conforming `QuadMesh` paired with per-cell curved `MappingQ2d` geometries.
#[derive(Debug, Clone)]
pub struct CurvedQuadMesh {
    mesh: QuadMesh,
    mappings: Vec<MappingQ2d>,
}

impl CurvedQuadMesh {
    /// Pair a `QuadMesh` with one `MappingQ2d` per cell.
    pub fn new(mesh: QuadMesh, mappings: Vec<MappingQ2d>) -> Result<Self> {
        if mesh.cells().len() != mappings.len() {
            return Err(error(
                "CurvedQuadMesh mappings length must match mesh cell count",
            ));
        }
        Ok(Self { mesh, mappings })
    }

    /// Build an `n_r x n_theta` structured polar grid on the quarter annulus
    /// `r in [r_inner, r_outer]`, `theta in [0, pi/2]` (`0 < r_inner < r_outer`)
    /// with exact polar `MappingQ2d` control points at the Gauss-Lobatto nodes.
    pub fn quarter_annulus(
        n_r: usize,
        n_theta: usize,
        r_inner: f64,
        r_outer: f64,
        map_degree: usize,
    ) -> Result<Self> {
        if n_r == 0 || n_theta == 0 {
            return Err(error("quarter_annulus subdivisions must be positive"));
        }
        if !r_inner.is_finite() || !r_outer.is_finite() || r_inner <= 0.0 || r_outer <= r_inner {
            return Err(error(
                "quarter_annulus requires finite 0 < r_inner < r_outer",
            ));
        }
        let lobatto = gauss_lobatto_1d(
            map_degree
                .checked_add(1)
                .ok_or_else(|| error("mapping degree overflow"))?,
        )?;
        if map_degree == 0 {
            return Err(error("mapping degree must be at least 1"));
        }

        let side_r = n_r
            .checked_add(1)
            .ok_or_else(|| error("mesh size overflow"))?;
        let side_theta = n_theta
            .checked_add(1)
            .ok_or_else(|| error("mesh size overflow"))?;
        let nv = side_r
            .checked_mul(side_theta)
            .ok_or_else(|| error("mesh size overflow"))?;
        let nc = n_r
            .checked_mul(n_theta)
            .ok_or_else(|| error("mesh size overflow"))?;
        let m = map_degree + 1;
        let cp_count = m
            .checked_mul(m)
            .ok_or_else(|| error("control point count overflow"))?;

        let mut vertices = Vec::with_capacity(nv);
        for it in 0..side_theta {
            let theta = FRAC_PI_2 * (it as f64 / n_theta as f64);
            let (sin_t, cos_t) = theta.sin_cos();
            for ir in 0..side_r {
                let r = r_inner + (r_outer - r_inner) * (ir as f64 / n_r as f64);
                vertices.push(Point2::new(r * cos_t, r * sin_t)?);
            }
        }

        let mut cells = Vec::with_capacity(nc);
        let mut mappings = Vec::with_capacity(nc);
        for it in 0..n_theta {
            let t0 = FRAC_PI_2 * (it as f64 / n_theta as f64);
            let t1 = FRAC_PI_2 * ((it + 1) as f64 / n_theta as f64);
            for ir in 0..n_r {
                let r0 = r_inner + (r_outer - r_inner) * (ir as f64 / n_r as f64);
                let r1 = r_inner + (r_outer - r_inner) * ((ir + 1) as f64 / n_r as f64);
                let a = it * side_r + ir;
                cells.push([
                    VertexId(a),
                    VertexId(a + 1),
                    VertexId(a + side_r + 1),
                    VertexId(a + side_r),
                ]);

                let mut control_points = Vec::with_capacity(cp_count);
                for iy in 0..m {
                    let eta = lobatto[iy].point;
                    let theta = t0 + eta * (t1 - t0);
                    let (sin_t, cos_t) = theta.sin_cos();
                    for ix in 0..m {
                        let xi = lobatto[ix].point;
                        let r = r0 + xi * (r1 - r0);
                        control_points.push(Point2::new(r * cos_t, r * sin_t)?);
                    }
                }
                mappings.push(MappingQ2d::new(map_degree, control_points)?);
            }
        }

        let mesh = QuadMesh::new(vertices, cells)?;
        Self::new(mesh, mappings)
    }

    /// Underlying straight-sided topology mesh.
    pub fn mesh(&self) -> &QuadMesh {
        &self.mesh
    }

    /// Per-cell curved mappings in cell index order.
    pub fn mappings(&self) -> &[MappingQ2d] {
        &self.mappings
    }

    /// Curved mapping for cell `cell`.
    pub fn cell_mapping(&self, cell: usize) -> Result<&MappingQ2d> {
        self.mappings
            .get(cell)
            .ok_or_else(|| error("cell index out of range"))
    }

    /// Total domain area integrated over all curved cells.
    pub fn total_area(&self) -> Result<f64> {
        let mut total = 0.0;
        for mapping in &self.mappings {
            total += mapping.area()?;
        }
        if !total.is_finite() {
            return Err(error("nonfinite total curved mesh area"));
        }
        Ok(total)
    }
}

fn validate_curved_and_dofs(curved: &CurvedQuadMesh, dofs: &QuadDofHandler) -> Result<usize> {
    let n_cells = curved.mesh().cells().len();
    if curved.mappings().len() != n_cells {
        return Err(error(
            "CurvedQuadMesh mappings length does not match mesh cells",
        ));
    }
    if dofs.cell_dofs(n_cells).is_ok() {
        return Err(error(
            "QuadDofHandler cell count exceeds CurvedQuadMesh cell count",
        ));
    }
    let nd = dofs.fe().dof_count();
    let mut max_map_deg = 0usize;
    for c_idx in 0..n_cells {
        let local_dofs = dofs.cell_dofs(c_idx)?;
        if local_dofs.len() != nd {
            return Err(error("local DoF count mismatch"));
        }
        max_map_deg = max_map_deg.max(curved.mappings()[c_idx].degree());
    }
    Ok(max_map_deg)
}

/// Compute the exact curved physical coordinates of every global DoF in `dofs`
/// by mapping `FeQ2d` reference support points through `curved` cell mappings.
pub fn curved_dof_points(curved: &CurvedQuadMesh, dofs: &QuadDofHandler) -> Result<Vec<Point2>> {
    validate_curved_and_dofs(curved, dofs)?;
    let support_points = dofs.fe().support_points();
    let n_dofs = dofs.dof_count();
    let mut points: Vec<Option<Point2>> = vec![None; n_dofs];

    for (c_idx, mapping) in curved.mappings().iter().enumerate() {
        let local_dofs = dofs.cell_dofs(c_idx)?;
        for (local_idx, &global_dof) in local_dofs.iter().enumerate() {
            if global_dof >= n_dofs {
                return Err(error("global DoF index out of bounds"));
            }
            if points[global_dof].is_none() {
                points[global_dof] = Some(mapping.map(support_points[local_idx])?);
            }
        }
    }

    points
        .into_iter()
        .map(|opt| opt.ok_or_else(|| error("global DoF was not visited by any cell")))
        .collect()
}

/// Assemble the scalar Poisson stiffness matrix and load vector for `Q_p` on a
/// `CurvedQuadMesh` using `(max(fe_deg, map_deg) + 2)^2` Gauss-Legendre
/// quadrature and curved `MappingQ2d` Jacobians.
pub fn assemble_poisson_curved_quad<F: Fn(Point2) -> f64>(
    curved: &CurvedQuadMesh,
    dofs: &QuadDofHandler,
    source: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let max_map_deg = validate_curved_and_dofs(curved, dofs)?;
    let n_q = dofs.fe().degree().max(max_map_deg) + 2;
    let q1d = gauss_legendre_1d(n_q)?;
    let nd = dofs.fe().dof_count();
    let n_dofs = dofs.dof_count();
    let mut coo = CooBuilder::new(n_dofs, n_dofs);
    let mut rhs = vec![0.0; n_dofs];

    for (c_idx, mapping) in curved.mappings().iter().enumerate() {
        let local_dofs = dofs.cell_dofs(c_idx)?;
        let mut ke = vec![0.0; nd * nd];
        let mut fe_vec = vec![0.0; nd];

        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let phys = mapping.map(ref_pt)?;
                let det = mapping.determinant(ref_pt)?;
                if !det.is_finite() || det <= 0.0 {
                    return Err(error(
                        "nonpositive or nonfinite Jacobian determinant in curved assembly",
                    ));
                }
                let jxw = det * qx.weight * qy.weight;
                let vals = dofs.fe().shape_values(ref_pt);
                let pgrads = mapping.physical_gradients(dofs.fe(), ref_pt)?;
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
            let row = local_dofs[i];
            rhs[row] += fe_vec[i];
            if !rhs[row].is_finite() {
                return Err(error("nonfinite assembled right hand side"));
            }
            for col in 0..nd {
                coo.add(row, local_dofs[col], ke[i * nd + col])?;
            }
        }
    }

    Ok((coo.into_csr()?, rhs))
}

/// Compute `(L2, H1_seminorm)` errors for a `Q_p` solution on `CurvedQuadMesh`.
pub fn curved_quad_errors<F, G>(
    curved: &CurvedQuadMesh,
    dofs: &QuadDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point2) -> f64,
    G: Fn(Point2) -> [f64; 2],
{
    if u.len() != dofs.dof_count() || u.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid solution vector"));
    }
    let max_map_deg = validate_curved_and_dofs(curved, dofs)?;
    let n_q = dofs.fe().degree().max(max_map_deg) + 3;
    let q1d = gauss_legendre_1d(n_q)?;
    let nd = dofs.fe().dof_count();
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for (c_idx, mapping) in curved.mappings().iter().enumerate() {
        let local_dofs = dofs.cell_dofs(c_idx)?;
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point2::new(qx.point, qy.point)?;
                let phys = mapping.map(ref_pt)?;
                let det = mapping.determinant(ref_pt)?;
                if !det.is_finite() || det <= 0.0 {
                    return Err(error(
                        "nonpositive or nonfinite Jacobian determinant in error integration",
                    ));
                }
                let jxw = det * qx.weight * qy.weight;
                let vals = dofs.fe().shape_values(ref_pt);
                let pgrads = mapping.physical_gradients(dofs.fe(), ref_pt)?;

                let mut uh = 0.0;
                let mut gh = [0.0; 2];
                for i in 0..nd {
                    let ui = u[local_dofs[i]];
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
        return Err(error("nonfinite integrated error"));
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
