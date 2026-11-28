//! Isoparametric curved `Q_p` mappings (`MappingQ3d`) and 3D geometric manifolds
//! (`Manifold3d`, `FlatManifold3d`, `SphericalManifold3d`, `CylindricalManifold3d`)
//! for hexahedral meshes.
//!
//! Conceptually aligned with deal.II's `MappingQ`, `SphericalManifold`, and
//! `CylindricalManifold`, implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::grid::{CellId, VertexId};
use crate::hex::{self, HexMesh};
use crate::high_order::{gauss_legendre_1d, FeQ3d, HexDofHandler};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::{error, Result};
use std::f64::consts::FRAC_PI_4;

const DEGENERATE_TOL: f64 = 1e-14;

fn is_finite_point3(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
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

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn validate_points_and_weights(points: &[Point3], weights: &[f64]) -> Result<f64> {
    if points.is_empty() || points.len() != weights.len() {
        return Err(error(
            "Manifold3d intermediate_point requires non-empty points and weights of equal length",
        ));
    }
    let mut weight_sum = 0.0;
    for (p, &w) in points.iter().zip(weights.iter()) {
        if !is_finite_point3(*p) || !w.is_finite() {
            return Err(error(
                "Manifold3d intermediate_point points and weights must be finite",
            ));
        }
        weight_sum += w;
    }
    if !weight_sum.is_finite() || weight_sum.abs() <= DEGENERATE_TOL {
        return Err(error(
            "Manifold3d intermediate_point weights must have a non-zero finite sum",
        ));
    }
    Ok(weight_sum)
}

/// 3D geometric manifold supporting point projection and geodesic/chart-based
/// intermediate point interpolation.
pub trait Manifold3d {
    /// Map a point in ambient 3D space onto the manifold.
    fn project_point(&self, point: Point3) -> Point3;

    /// Compute a weighted intermediate point from `points` and `weights`.
    fn intermediate_point(&self, points: &[Point3], weights: &[f64]) -> Result<Point3>;
}

/// Euclidean (flat) 3D manifold performing weighted arithmetic averaging.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FlatManifold3d;

impl Manifold3d for FlatManifold3d {
    fn project_point(&self, point: Point3) -> Point3 {
        point
    }

    fn intermediate_point(&self, points: &[Point3], weights: &[f64]) -> Result<Point3> {
        let weight_sum = validate_points_and_weights(points, weights)?;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        for (p, &w) in points.iter().zip(weights.iter()) {
            sx += w * p.x;
            sy += w * p.y;
            sz += w * p.z;
        }
        Point3::new(sx / weight_sum, sy / weight_sum, sz / weight_sum)
    }
}

/// Spherical 3D manifold centered at `center`.
///
/// Interpolates radial distance from `center` linearly and direction from
/// `center` spherically via normalized weighted unit directions. Points within
/// distance `1e-14` of `center` are rejected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalManifold3d {
    pub center: Point3,
}

impl SphericalManifold3d {
    /// Construct a validated `SphericalManifold3d` with finite center.
    pub fn new(center: Point3) -> Result<Self> {
        if !is_finite_point3(center) {
            return Err(error("SphericalManifold3d center must be finite"));
        }
        Ok(Self { center })
    }
}

impl Manifold3d for SphericalManifold3d {
    fn project_point(&self, point: Point3) -> Point3 {
        point
    }

    fn intermediate_point(&self, points: &[Point3], weights: &[f64]) -> Result<Point3> {
        if !is_finite_point3(self.center) {
            return Err(error("SphericalManifold3d center must be finite"));
        }
        let weight_sum = validate_points_and_weights(points, weights)?;
        let mut r_sum = 0.0;
        let mut dir_sum = [0.0; 3];
        for (p, &w) in points.iter().zip(weights.iter()) {
            let d = [
                p.x - self.center.x,
                p.y - self.center.y,
                p.z - self.center.z,
            ];
            let r = norm3(d);
            if !r.is_finite() || r < DEGENERATE_TOL {
                return Err(error(
                    "SphericalManifold3d cannot interpolate a point at center",
                ));
            }
            r_sum += w * r;
            dir_sum[0] += w * (d[0] / r);
            dir_sum[1] += w * (d[1] / r);
            dir_sum[2] += w * (d[2] / r);
        }
        let r_avg = r_sum / weight_sum;
        if !r_avg.is_finite() || r_avg <= 0.0 {
            return Err(error(
                "SphericalManifold3d interpolated radius must be finite and positive",
            ));
        }
        let dir_avg = [
            dir_sum[0] / weight_sum,
            dir_sum[1] / weight_sum,
            dir_sum[2] / weight_sum,
        ];
        let dir_norm = norm3(dir_avg);
        if !dir_norm.is_finite() || dir_norm < DEGENERATE_TOL {
            return Err(error(
                "SphericalManifold3d radial direction cancels or is degenerate",
            ));
        }
        let scale = r_avg / dir_norm;
        Point3::new(
            self.center.x + dir_avg[0] * scale,
            self.center.y + dir_avg[1] * scale,
            self.center.z + dir_avg[2] * scale,
        )
    }
}

/// Cylindrical 3D manifold around an axis defined by `axis_point` and `axis_dir`.
///
/// Interpolates the axial coordinate linearly along `axis_dir` and the radial
/// distance and azimuthal direction cylindrically in the orthogonal plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylindricalManifold3d {
    pub axis_point: Point3,
    pub axis_dir: [f64; 3],
}

impl CylindricalManifold3d {
    /// Construct a validated `CylindricalManifold3d` with finite axis point and
    /// finite non-zero axis direction.
    pub fn new(axis_point: Point3, axis_dir: [f64; 3]) -> Result<Self> {
        if !is_finite_point3(axis_point) || axis_dir.iter().any(|v| !v.is_finite()) {
            return Err(error(
                "CylindricalManifold3d axis_point and axis_dir must be finite",
            ));
        }
        let len = norm3(axis_dir);
        if !len.is_finite() || len < DEGENERATE_TOL {
            return Err(error("CylindricalManifold3d axis_dir must be non-zero"));
        }
        Ok(Self {
            axis_point,
            axis_dir,
        })
    }

    fn unit_axis(&self) -> Result<[f64; 3]> {
        if !is_finite_point3(self.axis_point) || self.axis_dir.iter().any(|v| !v.is_finite()) {
            return Err(error(
                "CylindricalManifold3d axis_point and axis_dir must be finite",
            ));
        }
        let len = norm3(self.axis_dir);
        if !len.is_finite() || len < DEGENERATE_TOL {
            return Err(error("CylindricalManifold3d axis_dir must be non-zero"));
        }
        Ok([
            self.axis_dir[0] / len,
            self.axis_dir[1] / len,
            self.axis_dir[2] / len,
        ])
    }
}

impl Manifold3d for CylindricalManifold3d {
    fn project_point(&self, point: Point3) -> Point3 {
        point
    }

    fn intermediate_point(&self, points: &[Point3], weights: &[f64]) -> Result<Point3> {
        let axis = self.unit_axis()?;
        let weight_sum = validate_points_and_weights(points, weights)?;
        let mut z_sum = 0.0;
        let mut r_sum = 0.0;
        let mut dir_sum = [0.0; 3];
        for (p, &w) in points.iter().zip(weights.iter()) {
            let v = [
                p.x - self.axis_point.x,
                p.y - self.axis_point.y,
                p.z - self.axis_point.z,
            ];
            let z = dot3(v, axis);
            let perp = [v[0] - z * axis[0], v[1] - z * axis[1], v[2] - z * axis[2]];
            let r = norm3(perp);
            if !r.is_finite() {
                return Err(error("nonfinite radial distance in CylindricalManifold3d"));
            }
            z_sum += w * z;
            r_sum += w * r;
            if r >= DEGENERATE_TOL {
                dir_sum[0] += w * (perp[0] / r);
                dir_sum[1] += w * (perp[1] / r);
                dir_sum[2] += w * (perp[2] / r);
            }
        }
        let z_avg = z_sum / weight_sum;
        let r_avg = r_sum / weight_sum;
        if !z_avg.is_finite() || !r_avg.is_finite() || r_avg < 0.0 {
            return Err(error(
                "CylindricalManifold3d interpolated coordinates are invalid",
            ));
        }
        if r_avg < DEGENERATE_TOL {
            return Point3::new(
                self.axis_point.x + z_avg * axis[0],
                self.axis_point.y + z_avg * axis[1],
                self.axis_point.z + z_avg * axis[2],
            );
        }
        let dir_avg = [
            dir_sum[0] / weight_sum,
            dir_sum[1] / weight_sum,
            dir_sum[2] / weight_sum,
        ];
        let dir_norm = norm3(dir_avg);
        if !dir_norm.is_finite() || dir_norm < DEGENERATE_TOL {
            return Err(error(
                "CylindricalManifold3d radial direction cancels or is degenerate",
            ));
        }
        let scale = r_avg / dir_norm;
        Point3::new(
            self.axis_point.x + z_avg * axis[0] + dir_avg[0] * scale,
            self.axis_point.y + z_avg * axis[1] + dir_avg[1] * scale,
            self.axis_point.z + z_avg * axis[2] + dir_avg[2] * scale,
        )
    }
}

/// High-order isoparametric `Q_p` mapping (`p >= 1`) across all cells of a
/// hexahedral mesh.
///
/// Each cell stores `(p + 1)^3` physical control points at the `FeQ3d`
/// Gauss-Lobatto support points in lexicographic order
/// `index(ix, iy, iz) = (iz * (p + 1) + iy) * (p + 1) + ix`.
#[derive(Debug, Clone)]
pub struct MappingQ3d {
    fe: FeQ3d,
    support_points: Vec<Vec<Point3>>,
}

impl MappingQ3d {
    /// Construct and validate a degree-`degree` (`>= 1`) mapping from explicit
    /// per-cell control points.
    pub fn new(degree: usize, support_points: Vec<Vec<Point3>>) -> Result<Self> {
        let fe = FeQ3d::new(degree)?;
        if support_points.is_empty() {
            return Err(error("MappingQ3d requires at least one cell"));
        }
        let expected = fe.dof_count();
        for cps in &support_points {
            if cps.len() != expected {
                return Err(error(
                    "MappingQ3d cell control point count does not match (degree + 1)^3",
                ));
            }
            for &cp in cps {
                if !is_finite_point3(cp) {
                    return Err(error("MappingQ3d control points must be finite"));
                }
            }
        }

        let mapping = Self { fe, support_points };
        let q1d = gauss_legendre_1d(degree + 1)?;
        for (cell_idx, cps) in mapping.support_points.iter().enumerate() {
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            let mut min_z = f64::INFINITY;
            let mut max_z = f64::NEG_INFINITY;
            for &cp in cps {
                min_x = min_x.min(cp.x);
                max_x = max_x.max(cp.x);
                min_y = min_y.min(cp.y);
                max_y = max_y.max(cp.y);
                min_z = min_z.min(cp.z);
                max_z = max_z.max(cp.z);
            }
            let dx = max_x - min_x;
            let dy = max_y - min_y;
            let dz = max_z - min_z;
            let diag2 = dx * dx + dy * dy + dz * dz;
            if !diag2.is_finite() || diag2 <= 0.0 {
                return Err(error("MappingQ3d cell control points are degenerate"));
            }
            let min_det = 64.0 * f64::EPSILON * diag2.sqrt().powi(3);
            for qz in &q1d {
                for qy in &q1d {
                    for qx in &q1d {
                        let xi = Point3::new(qx.point, qy.point, qz.point)?;
                        let (det, _) = mapping.jacobian_det_and_inv(cell_idx, xi)?;
                        if !det.is_finite() || det <= min_det {
                            return Err(error(
                                "MappingQ3d cell has nonpositive or degenerate Jacobian determinant",
                            ));
                        }
                    }
                }
            }
        }
        Ok(mapping)
    }

    /// Construct a degree-`degree` (`>= 1`) mapping for `mesh` by interpolating
    /// each cell's `(degree + 1)^3` Gauss-Lobatto support points from its 8
    /// corner vertices via `manifold.intermediate_point`.
    pub fn new_from_manifold(
        mesh: &HexMesh,
        degree: usize,
        manifold: &dyn Manifold3d,
    ) -> Result<Self> {
        let fe = FeQ3d::new(degree)?;
        let n_cells = mesh.cells().len();
        let ref_pts = fe.support_points();
        let ref_weights: Vec<[f64; 8]> = ref_pts.iter().map(|&xi| hex::shape_values(xi)).collect();

        let mut cells_support_points = Vec::with_capacity(n_cells);
        for c_idx in 0..n_cells {
            let corners = mesh.cell_points(CellId(c_idx))?;
            let mut cps = Vec::with_capacity(ref_pts.len());
            for weights in &ref_weights {
                cps.push(manifold.intermediate_point(&corners, weights)?);
            }
            cells_support_points.push(cps);
        }
        Self::new(degree, cells_support_points)
    }

    /// Polynomial degree of the mapping.
    pub fn degree(&self) -> usize {
        self.fe.degree()
    }

    /// Number of mapped cells.
    pub fn cell_count(&self) -> usize {
        self.support_points.len()
    }

    /// Underlying `FeQ3d` geometry basis.
    pub fn fe(&self) -> &FeQ3d {
        &self.fe
    }

    /// Physical control points of `cell` in `FeQ3d` lexicographic order.
    pub fn cell_support_points(&self, cell: usize) -> Result<&[Point3]> {
        self.support_points
            .get(cell)
            .map(Vec::as_slice)
            .ok_or_else(|| error("MappingQ3d cell index out of range"))
    }

    /// Map a reference point `xi` in `[0, 1]^3` to physical coordinates on `cell`.
    pub fn transform_point(&self, cell: usize, xi: Point3) -> Result<Point3> {
        if !is_finite_point3(xi) {
            return Err(error("reference point coordinates must be finite"));
        }
        let cps = self.cell_support_points(cell)?;
        let vals = self.fe.shape_values(xi);
        let mut x = 0.0;
        let mut y = 0.0;
        let mut z = 0.0;
        for (val, cp) in vals.iter().zip(cps.iter()) {
            x += val * cp.x;
            y += val * cp.y;
            z += val * cp.z;
        }
        Point3::new(x, y, z)
    }

    /// Jacobian matrix at `xi` on `cell` with physical rows `(x, y, z)` and
    /// reference columns `(dF/dxi, dF/deta, dF/dzeta)`.
    pub fn jacobian(&self, cell: usize, xi: Point3) -> Result<[[f64; 3]; 3]> {
        if !is_finite_point3(xi) {
            return Err(error("reference point coordinates must be finite"));
        }
        let cps = self.cell_support_points(cell)?;
        let grads = self.fe.reference_gradients(xi);
        let mut j = [[0.0; 3]; 3];
        for (g, cp) in grads.iter().zip(cps.iter()) {
            j[0][0] += g[0] * cp.x;
            j[0][1] += g[1] * cp.x;
            j[0][2] += g[2] * cp.x;
            j[1][0] += g[0] * cp.y;
            j[1][1] += g[1] * cp.y;
            j[1][2] += g[2] * cp.y;
            j[2][0] += g[0] * cp.z;
            j[2][1] += g[1] * cp.z;
            j[2][2] += g[2] * cp.z;
        }
        if j.iter().flatten().any(|v| !v.is_finite()) {
            return Err(error("nonfinite MappingQ3d Jacobian"));
        }
        Ok(j)
    }

    /// Determinant and inverse `J^{-1}` at `xi` on `cell`, validating `det > 0`.
    pub fn jacobian_det_and_inv(&self, cell: usize, xi: Point3) -> Result<(f64, [[f64; 3]; 3])> {
        let j = self.jacobian(cell, xi)?;
        let c0 = [j[0][0], j[1][0], j[2][0]];
        let c1 = [j[0][1], j[1][1], j[2][1]];
        let c2 = [j[0][2], j[1][2], j[2][2]];
        let cof0 = cross3(c1, c2);
        let cof1 = cross3(c2, c0);
        let cof2 = cross3(c0, c1);
        let det = dot3(c0, cof0);
        if !det.is_finite() || det <= 0.0 {
            return Err(error(
                "MappingQ3d Jacobian determinant must be finite and positive",
            ));
        }
        let inv = [
            [cof0[0] / det, cof0[1] / det, cof0[2] / det],
            [cof1[0] / det, cof1[1] / det, cof1[2] / det],
            [cof2[0] / det, cof2[1] / det, cof2[2] / det],
        ];
        if inv.iter().flatten().any(|v| !v.is_finite()) {
            return Err(error("nonfinite MappingQ3d inverse Jacobian"));
        }
        Ok((det, inv))
    }

    /// Physical gradients `J^{-T} grad_ref(phi_i)` of all shape functions in `fe`
    /// evaluated at `xi` on `cell`.
    pub fn physical_gradients(&self, cell: usize, fe: &FeQ3d, xi: Point3) -> Result<Vec<[f64; 3]>> {
        let (_, inv) = self.jacobian_det_and_inv(cell, xi)?;
        let rgrads = fe.reference_gradients(xi);
        physical_gradients_from_inv(&inv, &rgrads)
    }

    /// Integrate total domain volume `sum_K int_{[0,1]^3} det(J_K) dxi deta dzeta`
    /// using `(degree + 2)^3` Gauss-Legendre quadrature per cell.
    pub fn mesh_volume(&self) -> Result<f64> {
        let q1d = gauss_legendre_1d(self.fe.degree() + 2)?;
        let mut total = 0.0;
        for cell_idx in 0..self.cell_count() {
            let mut cell_vol = 0.0;
            for qz in &q1d {
                for qy in &q1d {
                    for qx in &q1d {
                        let xi = Point3::new(qx.point, qy.point, qz.point)?;
                        let (det, _) = self.jacobian_det_and_inv(cell_idx, xi)?;
                        cell_vol += det * qx.weight * qy.weight * qz.weight;
                    }
                }
            }
            if !cell_vol.is_finite() || cell_vol <= 0.0 {
                return Err(error("nonfinite or nonpositive cell volume"));
            }
            total += cell_vol;
        }
        if !total.is_finite() {
            return Err(error("nonfinite integrated mesh volume"));
        }
        Ok(total)
    }
}

fn physical_gradients_from_inv(inv: &[[f64; 3]; 3], rgrads: &[[f64; 3]]) -> Result<Vec<[f64; 3]>> {
    let mut pgrads = Vec::with_capacity(rgrads.len());
    for g in rgrads {
        let gx = g[0] * inv[0][0] + g[1] * inv[1][0] + g[2] * inv[2][0];
        let gy = g[0] * inv[0][1] + g[1] * inv[1][1] + g[2] * inv[2][1];
        let gz = g[0] * inv[0][2] + g[1] * inv[1][2] + g[2] * inv[2][2];
        if !gx.is_finite() || !gy.is_finite() || !gz.is_finite() {
            return Err(error("nonfinite physical shape gradient"));
        }
        pgrads.push([gx, gy, gz]);
    }
    Ok(pgrads)
}

fn normalize_octant_direction(x: f64, y: f64, z: f64) -> [f64; 3] {
    let inv_len = 1.0 / (x * x + y * y + z * z).sqrt();
    [x * inv_len, y * inv_len, z * inv_len]
}

fn equiangular_coord(k: usize, n_angular: usize) -> f64 {
    if k == 0 {
        0.0
    } else if k == n_angular {
        1.0
    } else {
        (FRAC_PI_4 * (k as f64 / n_angular as f64)).tan()
    }
}

/// Build a conforming, positively oriented structured `HexMesh` discretizing the
/// 1/8th spherical shell `x, y, z >= 0`, `inner_r <= r <= outer_r`.
///
/// Uses a 3-patch equiangular cubed-sphere decomposition of the positive octant
/// (`3 * n_radial * n_angular^2` hexahedra), placing every vertex at exact
/// spherical coordinates without polar degeneracy.
pub fn spherical_octant_shell_hex_mesh(
    inner_r: f64,
    outer_r: f64,
    n_radial: usize,
    n_angular: usize,
) -> Result<HexMesh> {
    if n_radial == 0 || n_angular == 0 {
        return Err(error(
            "spherical_octant_shell_hex_mesh requires positive n_radial and n_angular",
        ));
    }
    if !inner_r.is_finite() || !outer_r.is_finite() || inner_r <= 0.0 || outer_r <= inner_r {
        return Err(error(
            "spherical_octant_shell_hex_mesh requires finite 0 < inner_r < outer_r",
        ));
    }

    let nr_pts = n_radial
        .checked_add(1)
        .ok_or_else(|| error("mesh size overflow"))?;
    let na_pts = n_angular
        .checked_add(1)
        .ok_or_else(|| error("mesh size overflow"))?;
    let per_shell = na_pts
        .checked_mul(na_pts)
        .and_then(|s| s.checked_add(n_angular.checked_mul(na_pts)?))
        .and_then(|s| s.checked_add(n_angular.checked_mul(n_angular)?))
        .ok_or_else(|| error("mesh size overflow"))?;
    let total_vertices = nr_pts
        .checked_mul(per_shell)
        .ok_or_else(|| error("mesh size overflow"))?;
    let total_cells = 3usize
        .checked_mul(n_radial)
        .and_then(|c| c.checked_mul(n_angular))
        .and_then(|c| c.checked_mul(n_angular))
        .ok_or_else(|| error("mesh size overflow"))?;

    let mut vertices = Vec::with_capacity(total_vertices);
    let mut grid = vec![vec![vec![vec![VertexId(0); na_pts]; na_pts]; nr_pts]; 3];

    let coords: Vec<f64> = (0..na_pts)
        .map(|k| equiangular_coord(k, n_angular))
        .collect();

    for ir in 0..nr_pts {
        let r = if ir == n_radial {
            outer_r
        } else {
            inner_r + (outer_r - inner_r) * (ir as f64 / n_radial as f64)
        };

        // Patch 0: z = 1 cubed-sphere face, u = normalize(t_a, t_b, 1).
        for (ia, &ta) in coords.iter().enumerate() {
            for (ib, &tb) in coords.iter().enumerate() {
                let u = normalize_octant_direction(ta, tb, 1.0);
                let id = VertexId(vertices.len());
                vertices.push(Point3::new(r * u[0], r * u[1], r * u[2])?);
                grid[0][ir][ia][ib] = id;
            }
        }

        // Patch 1: x = 1 cubed-sphere face, u = normalize(1, t_a, t_b).
        for (ia, &ta) in coords.iter().enumerate() {
            for (ib, &tb) in coords.iter().enumerate() {
                if ib == n_angular {
                    grid[1][ir][ia][ib] = grid[0][ir][n_angular][ia];
                } else {
                    let u = normalize_octant_direction(1.0, ta, tb);
                    let id = VertexId(vertices.len());
                    vertices.push(Point3::new(r * u[0], r * u[1], r * u[2])?);
                    grid[1][ir][ia][ib] = id;
                }
            }
        }

        // Patch 2: y = 1 cubed-sphere face, u = normalize(t_b, 1, t_a).
        for (ia, &ta) in coords.iter().enumerate() {
            for (ib, &tb) in coords.iter().enumerate() {
                if ib == n_angular {
                    grid[2][ir][ia][ib] = grid[1][ir][n_angular][ia];
                } else if ia == n_angular {
                    grid[2][ir][ia][ib] = grid[0][ir][ib][n_angular];
                } else {
                    let u = normalize_octant_direction(tb, 1.0, ta);
                    let id = VertexId(vertices.len());
                    vertices.push(Point3::new(r * u[0], r * u[1], r * u[2])?);
                    grid[2][ir][ia][ib] = id;
                }
            }
        }
    }

    let mut cells = Vec::with_capacity(total_cells);
    for patch in &grid {
        for ir in 0..n_radial {
            for ia in 0..n_angular {
                for ib in 0..n_angular {
                    cells.push([
                        patch[ir][ia][ib],
                        patch[ir + 1][ia][ib],
                        patch[ir + 1][ia + 1][ib],
                        patch[ir][ia + 1][ib],
                        patch[ir][ia][ib + 1],
                        patch[ir + 1][ia][ib + 1],
                        patch[ir + 1][ia + 1][ib + 1],
                        patch[ir][ia + 1][ib + 1],
                    ]);
                }
            }
        }
    }

    HexMesh::new(vertices, cells)
}

fn validate_mesh_dofs_mapping(
    mesh: Option<&HexMesh>,
    dofs: &HexDofHandler,
    mapping: &MappingQ3d,
) -> Result<()> {
    let n_cells = mapping.cell_count();
    if let Some(m) = mesh {
        if m.cells().len() != n_cells {
            return Err(error("HexMesh cell count does not match MappingQ3d"));
        }
    }
    if dofs.cell_dofs(n_cells).is_ok() {
        return Err(error(
            "HexDofHandler cell count exceeds MappingQ3d cell count",
        ));
    }
    let nd = dofs.fe().dof_count();
    let n_dofs = dofs.dof_count();
    for c_idx in 0..n_cells {
        let local_dofs = dofs.cell_dofs(c_idx)?;
        if local_dofs.len() != nd {
            return Err(error("local DoF count mismatch"));
        }
        for &g in local_dofs {
            if g >= n_dofs {
                return Err(error("global DoF index out of bounds"));
            }
        }
    }
    for &bd in dofs.boundary_dofs() {
        if bd >= n_dofs {
            return Err(error("boundary DoF index out of bounds"));
        }
    }
    Ok(())
}

/// Compute the curved physical coordinates of every global DoF in `dofs`
/// by mapping `FeQ3d` reference support points through `mapping`.
pub fn curved_dof_points_3d(dofs: &HexDofHandler, mapping: &MappingQ3d) -> Result<Vec<Point3>> {
    validate_mesh_dofs_mapping(None, dofs, mapping)?;
    let support_points = dofs.fe().support_points();
    let n_dofs = dofs.dof_count();
    let mut points: Vec<Option<Point3>> = vec![None; n_dofs];

    for c_idx in 0..mapping.cell_count() {
        let local_dofs = dofs.cell_dofs(c_idx)?;
        for (local_idx, &global_dof) in local_dofs.iter().enumerate() {
            if points[global_dof].is_none() {
                points[global_dof] =
                    Some(mapping.transform_point(c_idx, support_points[local_idx])?);
            }
        }
    }

    points
        .into_iter()
        .map(|opt| opt.ok_or_else(|| error("global DoF was not visited by any cell")))
        .collect()
}

/// Assemble the scalar 3D Poisson stiffness matrix and load vector for `Q_p` on
/// a curved `MappingQ3d` geometry using `(max(p_fe, p_map) + 2)^3`
/// Gauss-Legendre quadrature.
pub fn assemble_poisson_curved_3d<F>(
    mesh: &HexMesh,
    dofs: &HexDofHandler,
    mapping: &MappingQ3d,
    rhs_fn: F,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    F: Fn(Point3) -> f64,
{
    validate_mesh_dofs_mapping(Some(mesh), dofs, mapping)?;
    let n_q = dofs.fe().degree().max(mapping.degree()) + 2;
    let q1d = gauss_legendre_1d(n_q)?;
    let n_q3 = n_q * n_q * n_q;
    let nd = dofs.fe().dof_count();
    let n_dofs = dofs.dof_count();

    // Precompute reference quadrature points, weights, and FE basis evaluations.
    let mut ref_pts = Vec::with_capacity(n_q3);
    let mut q_weights = Vec::with_capacity(n_q3);
    let mut fe_vals = Vec::with_capacity(n_q3);
    let mut fe_rgrads = Vec::with_capacity(n_q3);
    for qz in &q1d {
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                ref_pts.push(ref_pt);
                q_weights.push(qx.weight * qy.weight * qz.weight);
                fe_vals.push(dofs.fe().shape_values(ref_pt));
                fe_rgrads.push(dofs.fe().reference_gradients(ref_pt));
            }
        }
    }

    let mut coo = CooBuilder::new(n_dofs, n_dofs);
    let mut rhs = vec![0.0; n_dofs];

    for c_idx in 0..mapping.cell_count() {
        let local_dofs = dofs.cell_dofs(c_idx)?;
        let mut ke = vec![0.0; nd * nd];
        let mut fe_vec = vec![0.0; nd];

        for q_idx in 0..n_q3 {
            let ref_pt = ref_pts[q_idx];
            let phys = mapping.transform_point(c_idx, ref_pt)?;
            let (det, inv) = mapping.jacobian_det_and_inv(c_idx, ref_pt)?;
            let jxw = det * q_weights[q_idx];
            let vals = &fe_vals[q_idx];
            let pgrads = physical_gradients_from_inv(&inv, &fe_rgrads[q_idx])?;
            let f_val = rhs_fn(phys);
            if !f_val.is_finite() {
                return Err(error("rhs_fn returned nonfinite value"));
            }
            for i in 0..nd {
                fe_vec[i] += f_val * vals[i] * jxw;
                let gi = pgrads[i];
                for col in i..nd {
                    ke[i * nd + col] += dot3(gi, pgrads[col]) * jxw;
                }
            }
        }

        for i in 0..nd {
            for col in 0..i {
                ke[i * nd + col] = ke[col * nd + i];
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

/// Apply Dirichlet boundary conditions symmetrically by evaluating `dirichlet_fn`
/// at the curved physical positions of all boundary DoFs in `dofs`.
pub fn apply_curved_dirichlet_3d<G>(
    dofs: &HexDofHandler,
    mapping: &MappingQ3d,
    matrix: &CsrMatrix,
    rhs: &[f64],
    dirichlet_fn: G,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    G: Fn(Point3) -> f64,
{
    validate_mesh_dofs_mapping(None, dofs, mapping)?;
    if matrix.rows() != dofs.dof_count() || matrix.cols() != dofs.dof_count() {
        return Err(error("matrix dimensions do not match DoF count"));
    }
    let dof_pts = curved_dof_points_3d(dofs, mapping)?;
    let mut constraints = Vec::with_capacity(dofs.boundary_dofs().len());
    for &bd in dofs.boundary_dofs() {
        let val = dirichlet_fn(dof_pts[bd]);
        if !val.is_finite() {
            return Err(error("dirichlet_fn returned nonfinite value"));
        }
        constraints.push((bd, val));
    }
    matrix.with_dirichlet(rhs, &constraints)
}

/// Compute `(L2, H1_seminorm)` errors for a `Q_p` solution on a curved
/// `MappingQ3d` geometry using `(max(p_fe, p_map) + 3)^3` Gauss-Legendre
/// quadrature.
pub fn poisson_curved_3d_errors<U, G>(
    mesh: &HexMesh,
    dofs: &HexDofHandler,
    mapping: &MappingQ3d,
    solution: &[f64],
    exact_u: U,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    U: Fn(Point3) -> f64,
    G: Fn(Point3) -> [f64; 3],
{
    if solution.len() != dofs.dof_count() || solution.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid solution vector"));
    }
    validate_mesh_dofs_mapping(Some(mesh), dofs, mapping)?;
    let n_q = dofs.fe().degree().max(mapping.degree()) + 3;
    let q1d = gauss_legendre_1d(n_q)?;
    let n_q3 = n_q * n_q * n_q;
    let nd = dofs.fe().dof_count();

    let mut ref_pts = Vec::with_capacity(n_q3);
    let mut q_weights = Vec::with_capacity(n_q3);
    let mut fe_vals = Vec::with_capacity(n_q3);
    let mut fe_rgrads = Vec::with_capacity(n_q3);
    for qz in &q1d {
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                ref_pts.push(ref_pt);
                q_weights.push(qx.weight * qy.weight * qz.weight);
                fe_vals.push(dofs.fe().shape_values(ref_pt));
                fe_rgrads.push(dofs.fe().reference_gradients(ref_pt));
            }
        }
    }

    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for c_idx in 0..mapping.cell_count() {
        let local_dofs = dofs.cell_dofs(c_idx)?;
        for q_idx in 0..n_q3 {
            let ref_pt = ref_pts[q_idx];
            let phys = mapping.transform_point(c_idx, ref_pt)?;
            let (det, inv) = mapping.jacobian_det_and_inv(c_idx, ref_pt)?;
            let jxw = det * q_weights[q_idx];
            let vals = &fe_vals[q_idx];
            let pgrads = physical_gradients_from_inv(&inv, &fe_rgrads[q_idx])?;

            let mut uh = 0.0;
            let mut gh = [0.0; 3];
            for i in 0..nd {
                let ui = solution[local_dofs[i]];
                uh += ui * vals[i];
                gh[0] += ui * pgrads[i][0];
                gh[1] += ui * pgrads[i][1];
                gh[2] += ui * pgrads[i][2];
            }

            let ex = exact_u(phys);
            let eg = exact_grad(phys);
            if !ex.is_finite() || eg.iter().any(|v| !v.is_finite()) {
                return Err(error("exact solution returned nonfinite value"));
            }
            let du = uh - ex;
            let dg = [gh[0] - eg[0], gh[1] - eg[1], gh[2] - eg[2]];
            l2_sq += du * du * jxw;
            h1_sq += dot3(dg, dg) * jxw;
        }
    }

    if !l2_sq.is_finite() || !h1_sq.is_finite() {
        return Err(error("nonfinite integrated error"));
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
