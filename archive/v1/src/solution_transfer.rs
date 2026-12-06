//! Solution transfer operators for interpolating discrete finite-element
//! fields across nested and non-nested mesh refinements.
//!
//! Provides 2D (`Mesh2`, `QuadMesh`, `QuadDofHandler`) and 3D (`TetMesh`,
//! `HexMesh`, `HexDofHandler`) interpolation as well as sparse Q1 prolongation
//! matrices (`CsrMatrix`). All spatial lookups are accelerated via [`Bvh2`] and
//! [`Bvh3`].
//!
//! Implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::{Point2, Point3};
use crate::fe::AffineTriangle;
use crate::grid::{CellId, Mesh2};
use crate::hex::{self, HexMesh, TrilinearHex};
use crate::high_order::{HexDofHandler, QuadDofHandler};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::{self, BilinearMap, QuadMesh};
use crate::spatial::{Aabb2, Aabb3, Bvh2, Bvh3};
use crate::tetra::{AffineTet, TetMesh};
use crate::{error, Result};

/// Default boundary tolerance used when locating fine evaluation points inside
/// coarse cells.
const DEFAULT_LOCATE_TOL: f64 = 1e-10;

fn check_finite_point2(p: Point2) -> Result<()> {
    if !p.x.is_finite() || !p.y.is_finite() {
        return Err(error("point coordinates must be finite"));
    }
    Ok(())
}

fn check_finite_point3(p: Point3) -> Result<()> {
    if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
        return Err(error("point coordinates must be finite"));
    }
    Ok(())
}

fn check_field(values: &[f64], expected_len: usize, label: &str) -> Result<()> {
    if values.len() != expected_len {
        return Err(error(&format!(
            "{} length {} does not match expected DoF count {}",
            label,
            values.len(),
            expected_len
        )));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(error(&format!("{} contains nonfinite values", label)));
    }
    Ok(())
}

fn scaled_query_tolerance(max_cell_diameter: f64, tol: f64) -> f64 {
    let scale = max_cell_diameter.max(1.0);
    let padded = tol * scale + 1e-12 * scale;
    if padded.is_finite() {
        padded
    } else {
        f64::MAX * 0.25
    }
}

struct Mesh2Cell {
    points: [Point2; 3],
    determinant: f64,
}

struct Mesh2Locator {
    bvh: Bvh2,
    cells: Vec<Mesh2Cell>,
    query_tol: f64,
}

impl Mesh2Locator {
    fn new(mesh: &Mesh2) -> Result<Self> {
        if mesh.vertices().is_empty() || mesh.cells().is_empty() {
            return Err(error("coarse Mesh2 must contain vertices and cells"));
        }
        let bvh = Bvh2::from_mesh2(mesh)?;
        let n_cells = mesh.cells().len();
        let mut cells = Vec::with_capacity(n_cells);
        let mut max_diag = 0.0_f64;
        for i in 0..n_cells {
            let points = mesh.cell_points(CellId(i))?;
            let determinant = AffineTriangle::new(points)?.determinant();
            let aabb = Aabb2::from_points(&points)?;
            let diag = (aabb.max[0] - aabb.min[0]).hypot(aabb.max[1] - aabb.min[1]);
            max_diag = max_diag.max(diag);
            cells.push(Mesh2Cell {
                points,
                determinant,
            });
        }
        Ok(Self {
            bvh,
            cells,
            query_tol: scaled_query_tolerance(max_diag, DEFAULT_LOCATE_TOL),
        })
    }

    fn locate(&self, point: Point2) -> Result<(CellId, [f64; 3])> {
        check_finite_point2(point)?;
        let mut best_approx: Option<(CellId, [f64; 3], f64)> = None;
        for idx in self.bvh.query_point(point, self.query_tol) {
            let cell = &self.cells[idx];
            let [a, b, c] = cell.points;
            let dx = point.x - a.x;
            let dy = point.y - a.y;
            let l1 = (dx * (c.y - a.y) - dy * (c.x - a.x)) / cell.determinant;
            let l2 = ((b.x - a.x) * dy - (b.y - a.y) * dx) / cell.determinant;
            let bary = [1.0 - l1 - l2, l1, l2];
            if bary.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite triangle barycentric coordinates"));
            }
            if bary.iter().all(|&v| v >= 0.0) {
                return Ok((CellId(idx), bary));
            }
            let min_b = bary[0].min(bary[1]).min(bary[2]);
            if min_b >= -DEFAULT_LOCATE_TOL {
                let replace = match best_approx {
                    Some((_, _, best_min)) => min_b > best_min,
                    None => true,
                };
                if replace {
                    best_approx = Some((CellId(idx), bary, min_b));
                }
            }
        }
        match best_approx {
            Some((cell_id, bary, _)) => Ok((cell_id, bary)),
            None => Err(error("fine vertex lies outside coarse Mesh2 domain")),
        }
    }
}

struct QuadCell {
    points: [Point2; 4],
    map: BilinearMap,
    edge_scale: f64,
}

struct QuadLocator {
    bvh: Bvh2,
    cells: Vec<QuadCell>,
    query_tol: f64,
}

fn quad_edge_geometry(a: Point2, b: Point2, point: Point2) -> Result<(f64, f64, f64)> {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let length = dx.hypot(dy);
    let qx = point.x - a.x;
    let qy = point.y - a.y;
    if !length.is_finite() || length <= 0.0 || !qx.is_finite() || !qy.is_finite() {
        return Err(error("nonfinite quadrilateral point-location geometry"));
    }
    let tangent = (dx / length, dy / length);
    let along = tangent.0 * qx + tangent.1 * qy;
    let inward = -tangent.1 * qx + tangent.0 * qy;
    if !along.is_finite() || !inward.is_finite() {
        return Err(error("nonfinite quadrilateral point-location arithmetic"));
    }
    Ok((length, along, inward))
}

fn inverse_bilinear_inside(
    points: [Point2; 4],
    map: &BilinearMap,
    point: Point2,
) -> Result<Point2> {
    let [a, b, c, d] = points;
    let q = [point.x - a.x, point.y - a.y];
    let bottom = [b.x - a.x, b.y - a.y];
    let left = [d.x - a.x, d.y - a.y];
    let top = [c.x - d.x, c.y - d.y];
    let line = |eta: f64| -> Result<([f64; 2], [f64; 2], f64)> {
        let direction = [
            (1.0 - eta) * bottom[0] + eta * top[0],
            (1.0 - eta) * bottom[1] + eta * top[1],
        ];
        let from_left = [q[0] - eta * left[0], q[1] - eta * left[1]];
        let length = direction[0].hypot(direction[1]);
        if !length.is_finite() || length <= 0.0 || from_left.iter().any(|x| !x.is_finite()) {
            return Err(error("nonfinite inverse bilinear mapping geometry"));
        }
        let side = -(direction[1] / length) * from_left[0] + (direction[0] / length) * from_left[1];
        if !side.is_finite() {
            return Err(error("nonfinite inverse bilinear mapping arithmetic"));
        }
        Ok((direction, from_left, side))
    };
    let f0 = line(0.0)?.2;
    let f1 = line(1.0)?.2;
    let eta = if f0 <= 0.0 {
        0.0
    } else if f1 >= 0.0 {
        1.0
    } else {
        let mut lo = 0.0;
        let mut hi = 1.0;
        for _ in 0..64 {
            let mid = (lo + hi) * 0.5;
            if mid == lo || mid == hi {
                break;
            }
            if line(mid)?.2 > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (lo + hi) * 0.5
    };
    let (direction, diff, _) = line(eta)?;
    let length = direction[0].hypot(direction[1]);
    let xi = ((direction[0] / length) * diff[0] + (direction[1] / length) * diff[1]) / length;
    if !xi.is_finite() {
        return Err(error("nonfinite inverse bilinear coordinates"));
    }
    let reference = Point2 {
        x: xi.clamp(0.0, 1.0),
        y: eta,
    };
    let mapped = map.evaluate(reference)?.point;
    let residual = (mapped.x - point.x).hypot(mapped.y - point.y);
    let scale = points
        .iter()
        .fold(point.x.abs().max(point.y.abs()), |m, p| {
            m.max(p.x.abs()).max(p.y.abs())
        });
    let tolerance = 256.0 * f64::EPSILON * scale.max(length);
    if !residual.is_finite() || !tolerance.is_finite() || residual > tolerance {
        return Err(error(
            "inverse bilinear mapping failed to reproduce physical point",
        ));
    }
    Ok(reference)
}

impl QuadLocator {
    fn new(mesh: &QuadMesh) -> Result<Self> {
        if mesh.vertices().is_empty() || mesh.cells().is_empty() {
            return Err(error("coarse QuadMesh must contain vertices and cells"));
        }
        let bvh = Bvh2::from_quad_mesh(mesh)?;
        let n_cells = mesh.cells().len();
        let mut cells = Vec::with_capacity(n_cells);
        let mut max_diag = 0.0_f64;
        for i in 0..n_cells {
            let points = mesh.cell_points(CellId(i))?;
            let map = BilinearMap::new(points)?;
            let mut edge_scale = 0.0_f64;
            for j in 0..4 {
                let a = points[j];
                let b = points[(j + 1) % 4];
                edge_scale = edge_scale.max((b.x - a.x).hypot(b.y - a.y));
            }
            let aabb = Aabb2::from_points(&points)?;
            let diag = (aabb.max[0] - aabb.min[0]).hypot(aabb.max[1] - aabb.min[1]);
            max_diag = max_diag.max(diag);
            cells.push(QuadCell {
                points,
                map,
                edge_scale,
            });
        }
        Ok(Self {
            bvh,
            cells,
            query_tol: scaled_query_tolerance(max_diag, DEFAULT_LOCATE_TOL),
        })
    }

    fn locate(&self, point: Point2) -> Result<(CellId, Point2)> {
        check_finite_point2(point)?;
        let mut best_approx: Option<(CellId, Point2, f64)> = None;
        for idx in self.bvh.query_point(point, self.query_tol) {
            let cell = &self.cells[idx];
            let points = cell.points;
            let mut edges = [(0.0, 0.0, 0.0); 4];
            for j in 0..4 {
                edges[j] = quad_edge_geometry(points[j], points[(j + 1) % 4], point)?;
            }
            if edges.iter().all(|e| e.2 >= 0.0) {
                let reference = inverse_bilinear_inside(points, &cell.map, point)?;
                return Ok((CellId(idx), reference));
            }
            let limit = DEFAULT_LOCATE_TOL * cell.edge_scale;
            if !limit.is_finite() {
                return Err(error("nonfinite quadrilateral tolerance scale"));
            }
            for j in 0..4 {
                let a = points[j];
                let b = points[(j + 1) % 4];
                let t = (edges[j].1 / edges[j].0).clamp(0.0, 1.0);
                let proj_x = (1.0 - t) * a.x + t * b.x;
                let proj_y = (1.0 - t) * a.y + t * b.y;
                let distance = (point.x - proj_x).hypot(point.y - proj_y);
                if !distance.is_finite() {
                    return Err(error("nonfinite point projection distance"));
                }
                if distance <= limit {
                    let replace = match best_approx {
                        Some((_, _, best_dist)) => distance < best_dist,
                        None => true,
                    };
                    if replace {
                        let reference = match j {
                            0 => Point2 { x: t, y: 0.0 },
                            1 => Point2 { x: 1.0, y: t },
                            2 => Point2 { x: 1.0 - t, y: 1.0 },
                            _ => Point2 { x: 0.0, y: 1.0 - t },
                        };
                        best_approx = Some((CellId(idx), reference, distance));
                    }
                }
            }
        }
        match best_approx {
            Some((cell_id, reference, _)) => Ok((cell_id, reference)),
            None => Err(error("fine point lies outside coarse QuadMesh domain")),
        }
    }
}

struct TetCell {
    origin: Point3,
    gradients: [[f64; 3]; 4],
}

struct TetLocator {
    bvh: Bvh3,
    cells: Vec<TetCell>,
    query_tol: f64,
}

impl TetLocator {
    fn new(mesh: &TetMesh) -> Result<Self> {
        if mesh.vertices().is_empty() || mesh.cells().is_empty() {
            return Err(error("coarse TetMesh must contain vertices and cells"));
        }
        let bvh = Bvh3::from_tet_mesh(mesh)?;
        let n_cells = mesh.cells().len();
        let mut cells = Vec::with_capacity(n_cells);
        let mut max_diag = 0.0_f64;
        for i in 0..n_cells {
            let points = mesh.cell_points(CellId(i))?;
            let gradients = AffineTet::new(points)?.gradients();
            let aabb = Aabb3::from_points(&points)?;
            let diag = (aabb.max[0] - aabb.min[0])
                .hypot(aabb.max[1] - aabb.min[1])
                .hypot(aabb.max[2] - aabb.min[2]);
            max_diag = max_diag.max(diag);
            cells.push(TetCell {
                origin: points[0],
                gradients,
            });
        }
        Ok(Self {
            bvh,
            cells,
            query_tol: scaled_query_tolerance(max_diag, DEFAULT_LOCATE_TOL),
        })
    }

    fn locate(&self, point: Point3) -> Result<(CellId, [f64; 4])> {
        check_finite_point3(point)?;
        let mut best_approx: Option<(CellId, [f64; 4], f64)> = None;
        for idx in self.bvh.query_point(point, self.query_tol) {
            let cell = &self.cells[idx];
            let diff = [
                point.x - cell.origin.x,
                point.y - cell.origin.y,
                point.z - cell.origin.z,
            ];
            if diff.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite tetrahedral point location arithmetic"));
            }
            let lambda = |j: usize| -> f64 {
                cell.gradients[j][0] * diff[0]
                    + cell.gradients[j][1] * diff[1]
                    + cell.gradients[j][2] * diff[2]
            };
            let l1 = lambda(1);
            let l2 = lambda(2);
            let l3 = lambda(3);
            let bary = [1.0 - l1 - l2 - l3, l1, l2, l3];
            if bary.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite tetrahedral barycentric coordinates"));
            }
            if bary.iter().all(|&v| v >= 0.0) {
                return Ok((CellId(idx), bary));
            }
            let min_b = bary[0].min(bary[1]).min(bary[2]).min(bary[3]);
            if min_b >= -DEFAULT_LOCATE_TOL {
                let replace = match best_approx {
                    Some((_, _, best_min)) => min_b > best_min,
                    None => true,
                };
                if replace {
                    best_approx = Some((CellId(idx), bary, min_b));
                }
            }
        }
        match best_approx {
            Some((cell_id, bary, _)) => Ok((cell_id, bary)),
            None => Err(error("fine vertex lies outside coarse TetMesh domain")),
        }
    }
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = row;
            }
        }
        if !pivot_val.is_finite() || pivot_val == 0.0 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            if !factor.is_finite() {
                return None;
            }
            for k in (col + 1)..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum -= a[i][j] * x[j];
        }
        let val = sum / a[i][i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

fn ref_violation_3d(p: Point3) -> f64 {
    let vx = (-p.x).max(p.x - 1.0).max(0.0);
    let vy = (-p.y).max(p.y - 1.0).max(0.0);
    let vz = (-p.z).max(p.z - 1.0).max(0.0);
    vx.max(vy).max(vz)
}

fn invert_trilinear_hex(
    hex: &TrilinearHex,
    cell_scale: f64,
    target: Point3,
) -> Result<Option<Point3>> {
    let mut xi = [0.5_f64, 0.5, 0.5];
    let phys_tol = 1e-13 * cell_scale;
    let accept_res_tol = 1e-11 * cell_scale;

    for _ in 0..33 {
        let ref_pt = Point3 {
            x: xi[0],
            y: xi[1],
            z: xi[2],
        };
        let mapped = hex.map(ref_pt)?;
        let r = [
            target.x - mapped.x,
            target.y - mapped.y,
            target.z - mapped.z,
        ];
        let res_norm = r[0].hypot(r[1]).hypot(r[2]);
        if !res_norm.is_finite() {
            return Ok(None);
        }
        if res_norm <= phys_tol {
            return Ok(Some(ref_pt));
        }
        let jac = hex.jacobian(ref_pt)?;
        let delta = match solve_3x3(jac, r) {
            Some(d) => d,
            None => return Ok(None),
        };
        let step_norm = delta[0].hypot(delta[1]).hypot(delta[2]);
        for d in 0..3 {
            xi[d] += delta[d];
            if !xi[d].is_finite() || xi[d] < -3.0 || xi[d] > 4.0 {
                return Ok(None);
            }
        }
        if step_norm <= 1e-14 && res_norm <= accept_res_tol {
            let next_pt = Point3 {
                x: xi[0],
                y: xi[1],
                z: xi[2],
            };
            let check = hex.map(next_pt)?;
            let check_res = (target.x - check.x)
                .hypot(target.y - check.y)
                .hypot(target.z - check.z);
            if check_res.is_finite() && check_res <= accept_res_tol {
                return Ok(Some(next_pt));
            }
            return Ok(None);
        }
    }
    Ok(None)
}

struct HexCell {
    hex: TrilinearHex,
    scale: f64,
}

struct HexLocator {
    bvh: Bvh3,
    cells: Vec<HexCell>,
    query_tol: f64,
}

impl HexLocator {
    fn new(mesh: &HexMesh) -> Result<Self> {
        if mesh.vertices().is_empty() || mesh.cells().is_empty() {
            return Err(error("coarse HexMesh must contain vertices and cells"));
        }
        let bvh = Bvh3::from_hex_mesh(mesh)?;
        let n_cells = mesh.cells().len();
        let mut cells = Vec::with_capacity(n_cells);
        let mut max_diag = 0.0_f64;
        for i in 0..n_cells {
            let points = mesh.cell_points(CellId(i))?;
            let hex = TrilinearHex::new(points)?;
            let aabb = Aabb3::from_points(&points)?;
            let diag = (aabb.max[0] - aabb.min[0])
                .hypot(aabb.max[1] - aabb.min[1])
                .hypot(aabb.max[2] - aabb.min[2]);
            max_diag = max_diag.max(diag);
            cells.push(HexCell { hex, scale: diag });
        }
        Ok(Self {
            bvh,
            cells,
            query_tol: scaled_query_tolerance(max_diag, DEFAULT_LOCATE_TOL),
        })
    }

    fn locate(&self, point: Point3) -> Result<(CellId, Point3)> {
        check_finite_point3(point)?;
        let mut best_approx: Option<(CellId, Point3, f64)> = None;
        for idx in self.bvh.query_point(point, self.query_tol) {
            let cell = &self.cells[idx];
            let ref_pt = match invert_trilinear_hex(&cell.hex, cell.scale, point)? {
                Some(p) => p,
                None => continue,
            };
            let viol = ref_violation_3d(ref_pt);
            if viol == 0.0 {
                return Ok((CellId(idx), ref_pt));
            }
            if viol <= DEFAULT_LOCATE_TOL {
                let replace = match best_approx {
                    Some((_, _, best_viol)) => viol < best_viol,
                    None => true,
                };
                if replace {
                    best_approx = Some((CellId(idx), ref_pt, viol));
                }
            }
        }
        match best_approx {
            Some((cell_id, ref_pt, _)) => Ok((cell_id, ref_pt)),
            None => Err(error("fine point lies outside coarse HexMesh domain")),
        }
    }
}

/// Interpolate a scalar P1 field from `coarse` onto every vertex of `fine`.
///
/// Uses [`Bvh2`] to accelerate coarse-cell lookup and rejects length
/// mismatches, non-finite inputs, empty meshes, and fine vertices outside the
/// coarse domain (beyond a `1e-10` barycentric tolerance).
pub fn interpolate_mesh2(coarse: &Mesh2, fine: &Mesh2, u_coarse: &[f64]) -> Result<Vec<f64>> {
    if fine.vertices().is_empty() || fine.cells().is_empty() {
        return Err(error("fine Mesh2 must contain vertices and cells"));
    }
    check_field(u_coarse, coarse.vertices().len(), "u_coarse")?;
    let locator = Mesh2Locator::new(coarse)?;
    let mut out = Vec::with_capacity(fine.vertices().len());
    for &p in fine.vertices() {
        let (cell_id, bary) = locator.locate(p)?;
        let cell = coarse.cells()[cell_id.0];
        let val = bary[0] * u_coarse[cell[0].0]
            + bary[1] * u_coarse[cell[1].0]
            + bary[2] * u_coarse[cell[2].0];
        if !val.is_finite() {
            return Err(error("nonfinite interpolated Mesh2 value"));
        }
        out.push(val);
    }
    Ok(out)
}

/// Interpolate a scalar Q1 field from `coarse` onto every vertex of `fine`.
///
/// Uses [`Bvh2`] to accelerate coarse-cell lookup and exact bilinear inverse
/// mapping inside convex cells.
pub fn interpolate_quad(coarse: &QuadMesh, fine: &QuadMesh, u_coarse: &[f64]) -> Result<Vec<f64>> {
    if fine.vertices().is_empty() || fine.cells().is_empty() {
        return Err(error("fine QuadMesh must contain vertices and cells"));
    }
    check_field(u_coarse, coarse.vertices().len(), "u_coarse")?;
    let locator = QuadLocator::new(coarse)?;
    let mut out = Vec::with_capacity(fine.vertices().len());
    for &p in fine.vertices() {
        let (cell_id, ref_pt) = locator.locate(p)?;
        let shape = quad::shape_values(ref_pt);
        let cell = coarse.cells()[cell_id.0];
        let val: f64 = (0..4).map(|k| shape[k] * u_coarse[cell[k].0]).sum();
        if !val.is_finite() {
            return Err(error("nonfinite interpolated Q1 quad value"));
        }
        out.push(val);
    }
    Ok(out)
}

/// Interpolate a scalar `Q_p` field defined on `(coarse, coarse_dofs)` onto
/// every DoF support point of `fine_dofs`.
pub fn interpolate_quad_high_order(
    coarse: &QuadMesh,
    coarse_dofs: &QuadDofHandler,
    fine_dofs: &QuadDofHandler,
    u_coarse: &[f64],
) -> Result<Vec<f64>> {
    let locator = QuadLocator::new(coarse)?;
    if coarse_dofs.dof_count() == 0
        || coarse_dofs.dof_points().len() != coarse_dofs.dof_count()
        || coarse_dofs.cell_dofs(coarse.cells().len()).is_ok()
    {
        return Err(error("invalid coarse QuadDofHandler"));
    }
    let expected_local = coarse_dofs.fe().dof_count();
    for cell_idx in 0..coarse.cells().len() {
        let dofs = coarse_dofs.cell_dofs(cell_idx)?;
        if dofs.len() != expected_local || dofs.iter().any(|&d| d >= coarse_dofs.dof_count()) {
            return Err(error(
                "coarse QuadDofHandler does not match coarse QuadMesh",
            ));
        }
    }
    if fine_dofs.dof_count() == 0
        || fine_dofs.dof_points().is_empty()
        || fine_dofs.dof_points().len() != fine_dofs.dof_count()
    {
        return Err(error("fine QuadDofHandler must contain DoFs"));
    }
    check_field(u_coarse, coarse_dofs.dof_count(), "u_coarse")?;

    let mut out = Vec::with_capacity(fine_dofs.dof_points().len());
    for &p in fine_dofs.dof_points() {
        let (cell_id, ref_pt) = locator.locate(p)?;
        let shape = coarse_dofs.fe().shape_values(ref_pt);
        let dofs = coarse_dofs.cell_dofs(cell_id.0)?;
        let val: f64 = shape
            .iter()
            .zip(dofs.iter())
            .map(|(&s, &d)| s * u_coarse[d])
            .sum();
        if !val.is_finite() {
            return Err(error("nonfinite interpolated high-order quad value"));
        }
        out.push(val);
    }
    Ok(out)
}

/// Build the sparse Q1 prolongation matrix `P` of shape
/// `fine.vertices().len() x coarse.vertices().len()` such that
/// `u_fine = P * u_coarse` matches [`interpolate_quad`].
pub fn prolongation_matrix_quad(coarse: &QuadMesh, fine: &QuadMesh) -> Result<CsrMatrix> {
    if fine.vertices().is_empty() || fine.cells().is_empty() {
        return Err(error("fine QuadMesh must contain vertices and cells"));
    }
    let locator = QuadLocator::new(coarse)?;
    let n_fine = fine.vertices().len();
    let n_coarse = coarse.vertices().len();
    let mut coo = CooBuilder::new(n_fine, n_coarse);
    for (row, &p) in fine.vertices().iter().enumerate() {
        let (cell_id, ref_pt) = locator.locate(p)?;
        let shape = quad::shape_values(ref_pt);
        let cell = coarse.cells()[cell_id.0];
        for k in 0..4 {
            if shape[k] != 0.0 {
                coo.add(row, cell[k].0, shape[k])?;
            }
        }
    }
    coo.into_csr()
}

/// Transfer multiple Q1 scalar fields simultaneously from `coarse` to `fine`
/// using a single shared sparse prolongation matrix.
pub fn interpolate_many_quad(
    coarse: &QuadMesh,
    fine: &QuadMesh,
    fields: &[&[f64]],
) -> Result<Vec<Vec<f64>>> {
    let n_coarse = coarse.vertices().len();
    for &field in fields {
        check_field(field, n_coarse, "u_coarse")?;
    }
    let prolongation = prolongation_matrix_quad(coarse, fine)?;
    let mut results = Vec::with_capacity(fields.len());
    for &field in fields {
        results.push(prolongation.mul(field)?);
    }
    Ok(results)
}

/// Interpolate a scalar P1 field from `coarse` onto every vertex of `fine`.
///
/// Uses [`Bvh3`] to accelerate tetrahedral cell lookup.
pub fn interpolate_tet(coarse: &TetMesh, fine: &TetMesh, u_coarse: &[f64]) -> Result<Vec<f64>> {
    if fine.vertices().is_empty() || fine.cells().is_empty() {
        return Err(error("fine TetMesh must contain vertices and cells"));
    }
    check_field(u_coarse, coarse.vertices().len(), "u_coarse")?;
    let locator = TetLocator::new(coarse)?;
    let mut out = Vec::with_capacity(fine.vertices().len());
    for &p in fine.vertices() {
        let (cell_id, bary) = locator.locate(p)?;
        let cell = coarse.cells()[cell_id.0];
        let val: f64 = (0..4).map(|k| bary[k] * u_coarse[cell[k].0]).sum();
        if !val.is_finite() {
            return Err(error("nonfinite interpolated TetMesh value"));
        }
        out.push(val);
    }
    Ok(out)
}

/// Interpolate a scalar Q1 field from `coarse` onto every vertex of `fine`.
///
/// Uses [`Bvh3`] and Newton reference-coordinate inversion on [`TrilinearHex`].
pub fn interpolate_hex(coarse: &HexMesh, fine: &HexMesh, u_coarse: &[f64]) -> Result<Vec<f64>> {
    if fine.vertices().is_empty() || fine.cells().is_empty() {
        return Err(error("fine HexMesh must contain vertices and cells"));
    }
    check_field(u_coarse, coarse.vertices().len(), "u_coarse")?;
    let locator = HexLocator::new(coarse)?;
    let mut out = Vec::with_capacity(fine.vertices().len());
    for &p in fine.vertices() {
        let (cell_id, ref_pt) = locator.locate(p)?;
        let shape = hex::shape_values(ref_pt);
        let cell = coarse.cells()[cell_id.0];
        let val: f64 = (0..8).map(|k| shape[k] * u_coarse[cell[k].0]).sum();
        if !val.is_finite() {
            return Err(error("nonfinite interpolated Q1 hex value"));
        }
        out.push(val);
    }
    Ok(out)
}

/// Interpolate a scalar `Q_p` field defined on `(coarse, coarse_dofs)` onto
/// every DoF support point of `fine_dofs` using [`FeQ3d`] and Newton
/// reference-coordinate inversion on [`TrilinearHex`].
pub fn interpolate_hex_high_order(
    coarse: &HexMesh,
    coarse_dofs: &HexDofHandler,
    fine_dofs: &HexDofHandler,
    u_coarse: &[f64],
) -> Result<Vec<f64>> {
    let locator = HexLocator::new(coarse)?;
    if coarse_dofs.dof_count() == 0
        || coarse_dofs.dof_points().len() != coarse_dofs.dof_count()
        || coarse_dofs.cell_dofs(coarse.cells().len()).is_ok()
    {
        return Err(error("invalid coarse HexDofHandler"));
    }
    let expected_local = coarse_dofs.fe().dof_count();
    for cell_idx in 0..coarse.cells().len() {
        let dofs = coarse_dofs.cell_dofs(cell_idx)?;
        if dofs.len() != expected_local || dofs.iter().any(|&d| d >= coarse_dofs.dof_count()) {
            return Err(error("coarse HexDofHandler does not match coarse HexMesh"));
        }
    }
    if fine_dofs.dof_count() == 0
        || fine_dofs.dof_points().is_empty()
        || fine_dofs.dof_points().len() != fine_dofs.dof_count()
    {
        return Err(error("fine HexDofHandler must contain DoFs"));
    }
    check_field(u_coarse, coarse_dofs.dof_count(), "u_coarse")?;

    let mut out = Vec::with_capacity(fine_dofs.dof_points().len());
    for &p in fine_dofs.dof_points() {
        let (cell_id, ref_pt) = locator.locate(p)?;
        let shape = coarse_dofs.fe().shape_values(ref_pt);
        let dofs = coarse_dofs.cell_dofs(cell_id.0)?;
        let val: f64 = shape
            .iter()
            .zip(dofs.iter())
            .map(|(&s, &d)| s * u_coarse[d])
            .sum();
        if !val.is_finite() {
            return Err(error("nonfinite interpolated high-order hex value"));
        }
        out.push(val);
    }
    Ok(out)
}

/// Build the sparse Q1 prolongation matrix `P` of shape
/// `fine.vertices().len() x coarse.vertices().len()` for 3D hexahedral meshes
/// such that `u_fine = P * u_coarse` matches [`interpolate_hex`].
pub fn prolongation_matrix_hex(coarse: &HexMesh, fine: &HexMesh) -> Result<CsrMatrix> {
    if fine.vertices().is_empty() || fine.cells().is_empty() {
        return Err(error("fine HexMesh must contain vertices and cells"));
    }
    let locator = HexLocator::new(coarse)?;
    let n_fine = fine.vertices().len();
    let n_coarse = coarse.vertices().len();
    let mut coo = CooBuilder::new(n_fine, n_coarse);
    for (row, &p) in fine.vertices().iter().enumerate() {
        let (cell_id, ref_pt) = locator.locate(p)?;
        let shape = hex::shape_values(ref_pt);
        let cell = coarse.cells()[cell_id.0];
        for k in 0..8 {
            if shape[k] != 0.0 {
                coo.add(row, cell[k].0, shape[k])?;
            }
        }
    }
    coo.into_csr()
}
