//! 3D Discontinuous Galerkin (SIPG) finite elements for scalar Poisson on `HexMesh`.
//!
//! Provides completely discontinuous cell-local `Q_p` (`p >= 1`) spaces via
//! [`DgHexDofHandler`], Symmetric Interior Penalty Galerkin (SIPG) assembly
//! with Nitsche weak Dirichlet boundary conditions via
//! [`assemble_poisson_dg_3d`], and broken `L^2` / `H^1`-seminorm error
//! evaluation via [`dg_3d_errors`].
//!
//! Implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::grid::{CellId, VertexId};
use crate::hex::{HexMesh, TrilinearHex, HEX_FACE_VERTICES, REFERENCE_CORNERS};
use crate::high_order::{gauss_legendre_1d, FeQ3d};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quadrature::LineQuadraturePoint;
use crate::{error, Result};
use std::collections::BTreeMap;
use std::ops::Range;

/// Discontinuous Galerkin DoF handler for scalar `Q_p` (`p >= 1`) on `HexMesh`.
///
/// Each cell `c` owns a contiguous block `[c * nd .. (c + 1) * nd]` of
/// cell-local degrees of freedom, where `nd = (p + 1)^3`. No inter-element
/// continuity is enforced in the DoF numbering.
#[derive(Debug, Clone)]
pub struct DgHexDofHandler {
    fe: FeQ3d,
    n_cells: usize,
    dof_count: usize,
}

impl DgHexDofHandler {
    /// Allocate completely discontinuous cell-local `Q_degree` DoFs on `mesh`.
    pub fn new(mesh: &HexMesh, degree: usize) -> Result<Self> {
        if mesh.cells().is_empty() {
            return Err(error("HexMesh must contain at least one cell"));
        }
        let fe = FeQ3d::new(degree)?;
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

    /// Polynomial degree `p >= 1`.
    pub fn degree(&self) -> usize {
        self.fe.degree()
    }

    /// Number of local DoFs per hexahedral cell, `(degree + 1)^3`.
    pub fn dofs_per_cell(&self) -> usize {
        self.fe.dof_count()
    }

    /// Underlying scalar `Q_p` reference finite element.
    pub fn fe(&self) -> &FeQ3d {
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
struct FaceSide {
    cell: usize,
    local_face: usize,
}

#[derive(Debug, Clone, Copy)]
enum FaceTopology {
    Boundary(FaceSide),
    Interior(FaceSide, FaceSide),
}

struct FaceQuadraturePoint {
    s: f64,
    t: f64,
    phys: Point3,
    ref_plus: Point3,
    normal: [f64; 3],
    ds: f64,
}

fn hex_face_key(mut face: [VertexId; 4]) -> [VertexId; 4] {
    face.sort();
    face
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

fn opposite_cycle(a: [VertexId; 4], b: [VertexId; 4]) -> bool {
    let reversed = [a[0], a[3], a[2], a[1]];
    for shift in 0..4 {
        if b == [
            reversed[shift],
            reversed[(shift + 1) % 4],
            reversed[(shift + 2) % 4],
            reversed[(shift + 3) % 4],
        ] {
            return true;
        }
    }
    false
}

fn bilinear_point3(corners: &[Point3; 4], s: f64, t: f64) -> Result<Point3> {
    let w0 = (1.0 - s) * (1.0 - t);
    let w1 = s * (1.0 - t);
    let w2 = s * t;
    let w3 = (1.0 - s) * t;
    Point3::new(
        w0 * corners[0].x + w1 * corners[1].x + w2 * corners[2].x + w3 * corners[3].x,
        w0 * corners[0].y + w1 * corners[1].y + w2 * corners[2].y + w3 * corners[3].y,
        w0 * corners[0].z + w1 * corners[1].z + w2 * corners[2].z + w3 * corners[3].z,
    )
}

fn hex_face_reference_corners(
    cell: &[VertexId; 8],
    local_face: usize,
    target_cyclic: [VertexId; 4],
) -> Result<[Point3; 4]> {
    if local_face >= 6 {
        return Err(error("invalid hexahedral local face index"));
    }
    let face_local = HEX_FACE_VERTICES[local_face];
    let cell_face = [
        cell[face_local[0]],
        cell[face_local[1]],
        cell[face_local[2]],
        cell[face_local[3]],
    ];
    let mut perm = [0usize; 4];
    for (slot, &target) in target_cyclic.iter().enumerate() {
        perm[slot] = cell_face
            .iter()
            .position(|&v| v == target)
            .ok_or_else(|| error("hexahedral face incidence does not match cell topology"))?;
    }
    if (perm[0] + 2) % 4 != perm[2] || (perm[1] + 2) % 4 != perm[3] {
        return Err(error("inconsistent hexahedral face cyclic ordering"));
    }
    Ok([
        REFERENCE_CORNERS[face_local[perm[0]]],
        REFERENCE_CORNERS[face_local[perm[1]]],
        REFERENCE_CORNERS[face_local[perm[2]]],
        REFERENCE_CORNERS[face_local[perm[3]]],
    ])
}

fn hex_face_normal_and_jacobian(points: &[Point3; 4], s: f64, t: f64) -> Result<([f64; 3], f64)> {
    let ds = [
        (1.0 - t) * (points[1].x - points[0].x) + t * (points[2].x - points[3].x),
        (1.0 - t) * (points[1].y - points[0].y) + t * (points[2].y - points[3].y),
        (1.0 - t) * (points[1].z - points[0].z) + t * (points[2].z - points[3].z),
    ];
    let dt = [
        (1.0 - s) * (points[3].x - points[0].x) + s * (points[2].x - points[1].x),
        (1.0 - s) * (points[3].y - points[0].y) + s * (points[2].y - points[1].y),
        (1.0 - s) * (points[3].z - points[0].z) + s * (points[2].z - points[1].z),
    ];
    let n = cross3(ds, dt);
    let area_density = n[0].hypot(n[1]).hypot(n[2]);
    if !area_density.is_finite() || area_density <= 0.0 {
        return Err(error("degenerate hexahedral face surface element"));
    }
    let unit = [
        n[0] / area_density,
        n[1] / area_density,
        n[2] / area_density,
    ];
    if unit.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite hexahedral face unit normal"));
    }
    Ok((unit, area_density))
}

fn collect_mesh_faces(mesh: &HexMesh) -> Result<BTreeMap<[VertexId; 4], FaceTopology>> {
    let cells = mesh.cells();
    let mut faces = BTreeMap::new();
    for (c_idx, cell) in cells.iter().enumerate() {
        for (local_face, face_verts) in HEX_FACE_VERTICES.iter().enumerate() {
            let oriented = [
                cell[face_verts[0]],
                cell[face_verts[1]],
                cell[face_verts[2]],
                cell[face_verts[3]],
            ];
            let key = hex_face_key(oriented);
            let side = FaceSide {
                cell: c_idx,
                local_face,
            };
            match faces.get(&key).copied() {
                None => {
                    faces.insert(key, FaceTopology::Boundary(side));
                }
                Some(FaceTopology::Boundary(plus)) => {
                    let plus_cell = cells[plus.cell];
                    let pf = HEX_FACE_VERTICES[plus.local_face];
                    let plus_oriented = [
                        plus_cell[pf[0]],
                        plus_cell[pf[1]],
                        plus_cell[pf[2]],
                        plus_cell[pf[3]],
                    ];
                    if !opposite_cycle(plus_oriented, oriented) {
                        return Err(error("inconsistent orientation across shared hex face"));
                    }
                    faces.insert(key, FaceTopology::Interior(plus, side));
                }
                Some(FaceTopology::Interior(_, _)) => {
                    return Err(error("non-manifold hex face"));
                }
            }
        }
    }
    Ok(faces)
}

fn eval_cell_basis(
    fe: &FeQ3d,
    map: &TrilinearHex,
    ref_pt: Point3,
) -> Result<(Vec<f64>, Vec<[f64; 3]>, f64)> {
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
    let vals = fe.shape_values(ref_pt);
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite shape value"));
    }
    let rgrads = fe.reference_gradients(ref_pt);
    let mut pgrads = Vec::with_capacity(rgrads.len());
    for g in &rgrads {
        let gx = (g[0] * cof0[0] + g[1] * cof1[0] + g[2] * cof2[0]) / det;
        let gy = (g[0] * cof0[1] + g[1] * cof1[1] + g[2] * cof2[1]) / det;
        let gz = (g[0] * cof0[2] + g[1] * cof1[2] + g[2] * cof2[2]) / det;
        if !gx.is_finite() || !gy.is_finite() || !gz.is_finite() {
            return Err(error("nonfinite physical shape gradient"));
        }
        pgrads.push([gx, gy, gz]);
    }
    Ok((vals, pgrads, det))
}

fn face_quadrature_samples(
    mesh: &HexMesh,
    plus: FaceSide,
    q1d: &[LineQuadraturePoint],
) -> Result<([VertexId; 4], Vec<FaceQuadraturePoint>, f64)> {
    let cell_plus = &mesh.cells()[plus.cell];
    let pf = HEX_FACE_VERTICES[plus.local_face];
    let cyclic = [
        cell_plus[pf[0]],
        cell_plus[pf[1]],
        cell_plus[pf[2]],
        cell_plus[pf[3]],
    ];
    let face_points = [
        mesh.vertices()[cyclic[0].0],
        mesh.vertices()[cyclic[1].0],
        mesh.vertices()[cyclic[2].0],
        mesh.vertices()[cyclic[3].0],
    ];
    let ref_corners_plus = hex_face_reference_corners(cell_plus, plus.local_face, cyclic)?;

    let mut samples = Vec::with_capacity(q1d.len() * q1d.len());
    let mut face_area = 0.0;
    for qt in q1d {
        for qs in q1d {
            let s = qs.point;
            let t = qt.point;
            let (normal, area_density) = hex_face_normal_and_jacobian(&face_points, s, t)?;
            let ds = area_density * qs.weight * qt.weight;
            if !ds.is_finite() || ds <= 0.0 {
                return Err(error("invalid face quadrature weight"));
            }
            let phys = bilinear_point3(&face_points, s, t)?;
            let ref_plus = bilinear_point3(&ref_corners_plus, s, t)?;
            face_area += ds;
            samples.push(FaceQuadraturePoint {
                s,
                t,
                phys,
                ref_plus,
                normal,
                ds,
            });
        }
    }
    if !face_area.is_finite() || face_area <= 0.0 {
        return Err(error("invalid hexahedral face area"));
    }
    Ok((cyclic, samples, face_area))
}

fn face_gamma(penalty: f64, degree: usize, h_f: f64) -> Result<f64> {
    if !h_f.is_finite() || h_f <= 0.0 {
        return Err(error("invalid hexahedral face thickness"));
    }
    let gamma = penalty * (degree as f64).powi(2) / h_f;
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(error("nonfinite DG penalty parameter"));
    }
    Ok(gamma)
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

fn add_rhs_block(rhs: &mut [f64], dofs: &[usize], local_rhs: &[f64]) {
    for (row, &dof) in dofs.iter().enumerate() {
        rhs[dof] += local_rhs[row];
    }
}

fn assemble_cell_volume<F: Fn(Point3) -> f64>(
    mesh: &HexMesh,
    dofs: &DgHexDofHandler,
    c_idx: usize,
    q1d: &[LineQuadraturePoint],
    source: &F,
    coo: &mut CooBuilder,
    rhs: &mut [f64],
) -> Result<f64> {
    let map = mesh.hex(CellId(c_idx))?;
    let cell_dofs: Vec<usize> = dofs.cell_dofs(c_idx)?.collect();
    let nd = cell_dofs.len();
    let mut ke = vec![0.0; nd * nd];
    let mut fe_vec = vec![0.0; nd];
    let mut volume = 0.0;

    for qz in q1d {
        for qy in q1d {
            for qx in q1d {
                let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                let phys = map.map(ref_pt)?;
                let (vals, pgrads, det) = eval_cell_basis(dofs.fe(), &map, ref_pt)?;
                let jxw = det * qx.weight * qy.weight * qz.weight;
                if !jxw.is_finite() || jxw <= 0.0 {
                    return Err(error("invalid volume quadrature weight"));
                }
                volume += jxw;
                let f_val = source(phys);
                if !f_val.is_finite() {
                    return Err(error("source function returned nonfinite value"));
                }
                for row in 0..nd {
                    fe_vec[row] += f_val * vals[row] * jxw;
                    for col in row..nd {
                        ke[row * nd + col] += dot3(pgrads[row], pgrads[col]) * jxw;
                    }
                }
            }
        }
    }

    if !volume.is_finite() || volume <= 0.0 {
        return Err(error("invalid hexahedral cell volume"));
    }
    add_rhs_block(rhs, &cell_dofs, &fe_vec);
    add_symmetric_block(coo, &cell_dofs, &ke)?;
    Ok(volume)
}

#[allow(clippy::too_many_arguments)]
fn assemble_interior_face(
    mesh: &HexMesh,
    dofs: &DgHexDofHandler,
    plus: FaceSide,
    minus: FaceSide,
    cell_volumes: &[f64],
    penalty: f64,
    q1d: &[LineQuadraturePoint],
    coo: &mut CooBuilder,
) -> Result<()> {
    let (cyclic, samples, face_area) = face_quadrature_samples(mesh, plus, q1d)?;
    let h_f = (cell_volumes[plus.cell] + cell_volumes[minus.cell]) / (2.0 * face_area);
    let gamma = face_gamma(penalty, dofs.degree(), h_f)?;

    let map_plus = mesh.hex(CellId(plus.cell))?;
    let map_minus = mesh.hex(CellId(minus.cell))?;
    let ref_corners_minus =
        hex_face_reference_corners(&mesh.cells()[minus.cell], minus.local_face, cyclic)?;

    let nd = dofs.dofs_per_cell();
    let m = nd
        .checked_mul(2)
        .ok_or_else(|| error("face DoF count overflow"))?;
    let mut global_dofs = Vec::with_capacity(m);
    global_dofs.extend(dofs.cell_dofs(plus.cell)?);
    global_dofs.extend(dofs.cell_dofs(minus.cell)?);

    let mut k_face = vec![0.0; m * m];
    let mut jump = vec![0.0; m];
    let mut avg_dn = vec![0.0; m];

    for qp in &samples {
        let ref_minus = bilinear_point3(&ref_corners_minus, qp.s, qp.t)?;
        let (val_plus, grad_plus, _) = eval_cell_basis(dofs.fe(), &map_plus, qp.ref_plus)?;
        let (val_minus, grad_minus, _) = eval_cell_basis(dofs.fe(), &map_minus, ref_minus)?;

        for i in 0..nd {
            jump[i] = val_plus[i];
            avg_dn[i] = 0.5 * dot3(grad_plus[i], qp.normal);
            jump[nd + i] = -val_minus[i];
            avg_dn[nd + i] = 0.5 * dot3(grad_minus[i], qp.normal);
        }

        for row in 0..m {
            for col in row..m {
                k_face[row * m + col] += (-avg_dn[col] * jump[row] - avg_dn[row] * jump[col]
                    + gamma * jump[col] * jump[row])
                    * qp.ds;
            }
        }
    }

    add_symmetric_block(coo, &global_dofs, &k_face)
}

#[allow(clippy::too_many_arguments)]
fn assemble_boundary_face<G: Fn(Point3) -> f64>(
    mesh: &HexMesh,
    dofs: &DgHexDofHandler,
    side: FaceSide,
    cell_volumes: &[f64],
    penalty: f64,
    q1d: &[LineQuadraturePoint],
    dirichlet: &G,
    coo: &mut CooBuilder,
    rhs: &mut [f64],
) -> Result<()> {
    let (_, samples, face_area) = face_quadrature_samples(mesh, side, q1d)?;
    let h_f = cell_volumes[side.cell] / face_area;
    let gamma = face_gamma(penalty, dofs.degree(), h_f)?;

    let map = mesh.hex(CellId(side.cell))?;
    let cell_dofs: Vec<usize> = dofs.cell_dofs(side.cell)?.collect();
    let nd = cell_dofs.len();

    let mut k_face = vec![0.0; nd * nd];
    let mut rhs_face = vec![0.0; nd];
    let mut dn = vec![0.0; nd];

    for qp in &samples {
        let g_val = dirichlet(qp.phys);
        if !g_val.is_finite() {
            return Err(error("Dirichlet function returned nonfinite value"));
        }
        let (vals, grads, _) = eval_cell_basis(dofs.fe(), &map, qp.ref_plus)?;
        for i in 0..nd {
            dn[i] = dot3(grads[i], qp.normal);
        }

        for row in 0..nd {
            rhs_face[row] += (-dn[row] * g_val + gamma * g_val * vals[row]) * qp.ds;
            for col in row..nd {
                k_face[row * nd + col] += (-dn[col] * vals[row] - dn[row] * vals[col]
                    + gamma * vals[col] * vals[row])
                    * qp.ds;
            }
        }
    }

    add_rhs_block(rhs, &cell_dofs, &rhs_face);
    add_symmetric_block(coo, &cell_dofs, &k_face)
}

/// Assemble the Symmetric Interior Penalty Galerkin (SIPG) matrix and load
/// vector for `-Δu = rhs_fn` in `Ω` with Nitsche weak Dirichlet boundary
/// condition `u = dirichlet_fn` on `∂Ω`.
///
/// The face penalty parameter is `γ = penalty * p^2 / h_f`, where `p` is the
/// polynomial degree and `h_f` is the mean normal element thickness across the
/// face. `penalty` must be finite and strictly positive; sufficiently large
/// values (for instance `10.0`) guarantee coercivity and a symmetric positive
/// definite system.
pub fn assemble_poisson_dg_3d<F, G>(
    mesh: &HexMesh,
    dofs: &DgHexDofHandler,
    penalty: f64,
    rhs_fn: F,
    dirichlet_fn: G,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    F: Fn(Point3) -> f64,
    G: Fn(Point3) -> f64,
{
    if !penalty.is_finite() || penalty <= 0.0 {
        return Err(error("DG penalty must be finite and positive"));
    }
    if dofs.cell_count() != mesh.cells().len() {
        return Err(error("DgHexDofHandler cell count does not match mesh"));
    }

    let q1d = gauss_legendre_1d(dofs.degree() + 1)?;
    let n = dofs.dof_count();
    let mut coo = CooBuilder::new(n, n);
    let mut rhs = vec![0.0; n];

    let mut cell_volumes = Vec::with_capacity(mesh.cells().len());
    for c_idx in 0..mesh.cells().len() {
        let vol = assemble_cell_volume(mesh, dofs, c_idx, &q1d, &rhs_fn, &mut coo, &mut rhs)?;
        cell_volumes.push(vol);
    }

    let faces = collect_mesh_faces(mesh)?;
    for topo in faces.values() {
        match *topo {
            FaceTopology::Interior(plus, minus) => {
                assemble_interior_face(
                    mesh,
                    dofs,
                    plus,
                    minus,
                    &cell_volumes,
                    penalty,
                    &q1d,
                    &mut coo,
                )?;
            }
            FaceTopology::Boundary(side) => {
                assemble_boundary_face(
                    mesh,
                    dofs,
                    side,
                    &cell_volumes,
                    penalty,
                    &q1d,
                    &dirichlet_fn,
                    &mut coo,
                    &mut rhs,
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
/// on `HexMesh` using `(p + 2)^3` Gauss-Legendre quadrature.
pub fn dg_3d_errors<U, G>(
    mesh: &HexMesh,
    dofs: &DgHexDofHandler,
    solution: &[f64],
    exact_u: U,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    U: Fn(Point3) -> f64,
    G: Fn(Point3) -> [f64; 3],
{
    if dofs.cell_count() != mesh.cells().len() {
        return Err(error("DgHexDofHandler cell count does not match mesh"));
    }
    if solution.len() != dofs.dof_count() || solution.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid DG solution vector"));
    }

    let q1d = gauss_legendre_1d(dofs.degree() + 2)?;
    let nd = dofs.dofs_per_cell();
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for c_idx in 0..mesh.cells().len() {
        let map = mesh.hex(CellId(c_idx))?;
        let u_cell = &solution[dofs.cell_dofs(c_idx)?];

        for qz in &q1d {
            for qy in &q1d {
                for qx in &q1d {
                    let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                    let phys = map.map(ref_pt)?;
                    let (vals, pgrads, det) = eval_cell_basis(dofs.fe(), &map, ref_pt)?;
                    let jxw = det * qx.weight * qy.weight * qz.weight;
                    if !jxw.is_finite() || jxw <= 0.0 {
                        return Err(error("invalid quadrature weight"));
                    }

                    let mut uh = 0.0;
                    let mut gh = [0.0; 3];
                    for i in 0..nd {
                        let ui = u_cell[i];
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
        }
    }

    if !l2_sq.is_finite() || !h1_sq.is_finite() {
        return Err(error("nonfinite integrated DG error"));
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
