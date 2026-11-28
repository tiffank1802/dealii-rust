//! Vector-valued finite elements (`FESystem` style) and 3D linear elasticity
//! on conforming `HexMesh` grids.
//!
//! Conceptually aligned with deal.II's `FESystem<dim>(FE_Q<dim>(p), n_components)`
//! and step-8 linear elasticity in 3D, all DoF mappings, 3D Lamé parameter
//! validations, cell assemblers, and vector error norms in this module are
//! implemented from first principles under ADR-0002 with zero external
//! dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point3;
use crate::fe_system::LameParameters;
use crate::grid::CellId;
use crate::hex::{HexMesh, TrilinearHex};
use crate::high_order::{gauss_legendre_1d, FeQ3d, HexDofHandler};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::{error, Result};

/// Global DoF numbering for an `n_components`-component vector-valued `Q_p`
/// finite element space on a conforming `HexMesh`.
///
/// Wraps a scalar [`HexDofHandler`] and assigns `n_components` interleaved
/// global DoFs per scalar DoF:
/// `dof(scalar_id, comp) = scalar_id * n_components + comp`.
#[derive(Debug, Clone)]
pub struct VectorHexDofHandler {
    scalar: HexDofHandler,
    n_components: usize,
    dof_count: usize,
    n_cells: usize,
    n_vertices: usize,
}

impl VectorHexDofHandler {
    /// Distribute interleaved vector `Q_degree` DoFs with `n_components >= 1`
    /// components over `mesh`.
    pub fn new(mesh: &HexMesh, degree: usize, n_components: usize) -> Result<Self> {
        if n_components == 0 {
            return Err(error("n_components must be at least 1"));
        }
        let scalar = HexDofHandler::new(mesh, degree)?;
        let dof_count = scalar
            .dof_count()
            .checked_mul(n_components)
            .ok_or_else(|| error("vector DoF count overflow"))?;
        Ok(Self {
            scalar,
            n_components,
            dof_count,
            n_cells: mesh.cells().len(),
            n_vertices: mesh.vertices().len(),
        })
    }

    /// Total number of global vector DoFs (`scalar.dof_count() * n_components`).
    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    /// Number of vector components per support point.
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// Underlying scalar `Q_p` DoF handler.
    pub fn scalar_dofs(&self) -> &HexDofHandler {
        &self.scalar
    }

    /// Interleaved global DoF indices on `cell`:
    /// for each local scalar DoF `s`, pushes `s * n_components + comp` for
    /// `comp in 0..n_components`.
    pub fn cell_dofs(&self, cell: usize) -> Result<Vec<usize>> {
        let scalar_cell = self.scalar.cell_dofs(cell)?;
        let cap = scalar_cell
            .len()
            .checked_mul(self.n_components)
            .ok_or_else(|| error("cell DoF count overflow"))?;
        let mut out = Vec::with_capacity(cap);
        for &s in scalar_cell {
            let base = s
                .checked_mul(self.n_components)
                .ok_or_else(|| error("global DoF index overflow"))?;
            for comp in 0..self.n_components {
                out.push(base + comp);
            }
        }
        Ok(out)
    }

    /// Global boundary DoF indices belonging to component `comp`, in ascending
    /// order. Returns an empty vector if `comp >= self.n_components()`.
    pub fn boundary_dofs_for_component(&self, comp: usize) -> Vec<usize> {
        if comp >= self.n_components {
            return Vec::new();
        }
        self.scalar
            .boundary_dofs()
            .iter()
            .map(|&s| s * self.n_components + comp)
            .collect()
    }

    /// All `(global_dof, component)` pairs on the mesh boundary, ordered by
    /// ascending global DoF index.
    pub fn all_boundary_dofs(&self) -> Vec<(usize, usize)> {
        let boundary = self.scalar.boundary_dofs();
        let cap = boundary.len().saturating_mul(self.n_components);
        let mut out = Vec::with_capacity(cap);
        for &s in boundary {
            let base = s * self.n_components;
            for comp in 0..self.n_components {
                out.push((base + comp, comp));
            }
        }
        out
    }

    fn validate_mesh(&self, mesh: &HexMesh) -> Result<()> {
        if mesh.cells().len() != self.n_cells
            || mesh.vertices().len() != self.n_vertices
            || &self.scalar.dof_points()[..self.n_vertices] != mesh.vertices()
        {
            return Err(error("mesh does not match VectorHexDofHandler"));
        }
        Ok(())
    }
}

/// Validate that `lame` is finite and satisfies 3D linear elasticity
/// coercivity (`mu > 0.0` and `3.0 * lambda + 2.0 * mu > 0.0`).
pub fn validate_lame_3d(lame: LameParameters) -> Result<()> {
    if !lame.lambda.is_finite() || !lame.mu.is_finite() {
        return Err(error("Lame parameters must be finite"));
    }
    if lame.mu <= 0.0 {
        return Err(error("Lame parameter mu must be positive"));
    }
    let three_k = 3.0 * lame.lambda + 2.0 * lame.mu;
    if !three_k.is_finite() || three_k <= 0.0 {
        return Err(error(
            "Lame parameters must satisfy 3 * lambda + 2 * mu > 0",
        ));
    }
    let two_mu = 2.0 * lame.mu;
    let lambda_2mu = lame.lambda + two_mu;
    if !two_mu.is_finite() || !lambda_2mu.is_finite() {
        return Err(error("Lame elasticity constants overflow"));
    }
    Ok(())
}

struct RefHexPoint {
    ref_pt: Point3,
    weight: f64,
    values: Vec<f64>,
    rgrads: Vec<[f64; 3]>,
}

fn build_quadrature_table(fe: &FeQ3d, q_order_1d: usize) -> Result<Vec<RefHexPoint>> {
    let q1d = gauss_legendre_1d(q_order_1d)?;
    let n_pts = q1d
        .len()
        .checked_mul(q1d.len())
        .and_then(|v| v.checked_mul(q1d.len()))
        .ok_or_else(|| error("quadrature point count overflow"))?;
    let mut table = Vec::with_capacity(n_pts);
    for qz in &q1d {
        for qy in &q1d {
            for qx in &q1d {
                let ref_pt = Point3::new(qx.point, qy.point, qz.point)?;
                let weight = qx.weight * qy.weight * qz.weight;
                let values = fe.shape_values(ref_pt);
                let rgrads = fe.reference_gradients(ref_pt);
                table.push(RefHexPoint {
                    ref_pt,
                    weight,
                    values,
                    rgrads,
                });
            }
        }
    }
    Ok(table)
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

fn mapped_hex_point(
    map: &TrilinearHex,
    q: &RefHexPoint,
    pgrads: &mut [[f64; 3]],
) -> Result<(Point3, f64)> {
    let phys = map.map(q.ref_pt)?;
    let j = map.jacobian(q.ref_pt)?;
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
    let jxw = det * q.weight;
    if !jxw.is_finite() || jxw <= 0.0 {
        return Err(error("invalid quadrature weight"));
    }
    for (dst, g) in pgrads.iter_mut().zip(q.rgrads.iter()) {
        let gx = (g[0] * cof0[0] + g[1] * cof1[0] + g[2] * cof2[0]) / det;
        let gy = (g[0] * cof0[1] + g[1] * cof1[1] + g[2] * cof2[1]) / det;
        let gz = (g[0] * cof0[2] + g[1] * cof1[2] + g[2] * cof2[2]) / det;
        if !gx.is_finite() || !gy.is_finite() || !gz.is_finite() {
            return Err(error("nonfinite physical shape gradient"));
        }
        *dst = [gx, gy, gz];
    }
    Ok((phys, jxw))
}

fn validate_elasticity_3d_dofs(mesh: &HexMesh, dofs: &VectorHexDofHandler) -> Result<()> {
    if dofs.n_components() != 3 {
        return Err(error("3D elasticity requires n_components == 3"));
    }
    dofs.validate_mesh(mesh)
}

/// Assemble the symmetric 3D linear elasticity stiffness matrix
/// `a(u, v) = int_Omega (2 * mu * eps(u) : eps(v) + lambda * div(u) * div(v)) dx`
/// and body-force load vector `l(v) = int_Omega f . v dx` on a conforming
/// `HexMesh` using `(degree + 1)^3` Gauss-Legendre quadrature and
/// [`TrilinearHex`].
pub fn assemble_elasticity_3d<F: Fn(Point3) -> [f64; 3]>(
    mesh: &HexMesh,
    dofs: &VectorHexDofHandler,
    lame: LameParameters,
    body_force: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    validate_elasticity_3d_dofs(mesh, dofs)?;
    validate_lame_3d(lame)?;

    let fe = dofs.scalar_dofs().fe();
    let qtable = build_quadrature_table(fe, fe.degree() + 1)?;
    let nd_scalar = fe.dof_count();
    let nd_vec = nd_scalar
        .checked_mul(3)
        .ok_or_else(|| error("local DoF count overflow"))?;
    let ke_len = nd_vec
        .checked_mul(nd_vec)
        .ok_or_else(|| error("local stiffness matrix size overflow"))?;

    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut rhs = vec![0.0; dofs.dof_count()];
    let mut ke = vec![0.0; ke_len];
    let mut fe_vec = vec![0.0; nd_vec];
    let mut pgrads = vec![[0.0; 3]; nd_scalar];

    for c_idx in 0..mesh.cells().len() {
        let map = mesh.hex(CellId(c_idx))?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        ke.fill(0.0);
        fe_vec.fill(0.0);

        for q in &qtable {
            let (phys, jxw) = mapped_hex_point(&map, q, &mut pgrads)?;
            let f_val = body_force(phys);
            if f_val.iter().any(|v| !v.is_finite()) {
                return Err(error("body force returned a nonfinite value"));
            }

            for i in 0..nd_scalar {
                let row_base = 3 * i;
                for comp in 0..3 {
                    fe_vec[row_base + comp] += f_val[comp] * q.values[i] * jxw;
                }

                let gi = pgrads[i];
                for j in i..nd_scalar {
                    let col_base = 3 * j;
                    let gj = pgrads[j];
                    let g_dot = dot3(gi, gj);
                    for a in 0..3 {
                        let row = row_base + a;
                        for b in 0..3 {
                            let col = col_base + b;
                            let mut entry = lame.lambda * gi[a] * gj[b] + lame.mu * gi[b] * gj[a];
                            if a == b {
                                entry += lame.mu * g_dot;
                            }
                            ke[row * nd_vec + col] += entry * jxw;
                        }
                    }
                }
            }
        }

        for i in 0..nd_scalar {
            let row_base = 3 * i;
            for j in (i + 1)..nd_scalar {
                let col_base = 3 * j;
                for a in 0..3 {
                    let row = row_base + a;
                    for b in 0..3 {
                        let col = col_base + b;
                        ke[col * nd_vec + row] = ke[row * nd_vec + col];
                    }
                }
            }
        }

        for r in 0..nd_vec {
            let gdof_r = local_dofs[r];
            rhs[gdof_r] += fe_vec[r];
            if !rhs[gdof_r].is_finite() {
                return Err(error("nonfinite assembled right hand side"));
            }
            for c in 0..nd_vec {
                coo.add(gdof_r, local_dofs[c], ke[r * nd_vec + c])?;
            }
        }
    }

    Ok((coo.into_csr()?, rhs))
}

/// Compute vector `(L2, H1_seminorm)` errors for a 3D displacement field `u`
/// on `HexMesh`, where `exact_grad(p)[c]` is `grad(u_c)(p)`.
pub fn elasticity_3d_errors<F, G>(
    mesh: &HexMesh,
    dofs: &VectorHexDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point3) -> [f64; 3],
    G: Fn(Point3) -> [[f64; 3]; 3],
{
    validate_elasticity_3d_dofs(mesh, dofs)?;
    if u.len() != dofs.dof_count() || u.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid solution vector"));
    }

    let fe = dofs.scalar_dofs().fe();
    let qtable = build_quadrature_table(fe, fe.degree() + 2)?;
    let nd_scalar = fe.dof_count();
    let mut pgrads = vec![[0.0; 3]; nd_scalar];
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for c_idx in 0..mesh.cells().len() {
        let map = mesh.hex(CellId(c_idx))?;
        let local_dofs = dofs.cell_dofs(c_idx)?;

        for q in &qtable {
            let (phys, jxw) = mapped_hex_point(&map, q, &mut pgrads)?;

            let mut uh = [0.0; 3];
            let mut gh = [[0.0; 3]; 3];
            for i in 0..nd_scalar {
                let val = q.values[i];
                let grad = pgrads[i];
                let base = 3 * i;
                for comp in 0..3 {
                    let ui = u[local_dofs[base + comp]];
                    uh[comp] += ui * val;
                    for axis in 0..3 {
                        gh[comp][axis] += ui * grad[axis];
                    }
                }
            }

            let ex = exact(phys);
            let eg = exact_grad(phys);
            if ex.iter().any(|v| !v.is_finite()) || eg.iter().flatten().any(|v| !v.is_finite()) {
                return Err(error("exact solution returned a nonfinite value"));
            }

            let mut du_sq = 0.0;
            let mut dg_sq = 0.0;
            for comp in 0..3 {
                let du = uh[comp] - ex[comp];
                du_sq += du * du;
                for axis in 0..3 {
                    let dg = gh[comp][axis] - eg[comp][axis];
                    dg_sq += dg * dg;
                }
            }
            l2_sq += du_sq * jxw;
            h1_sq += dg_sq * jxw;
        }
    }

    if !l2_sq.is_finite() || !h1_sq.is_finite() {
        return Err(error("nonfinite integrated error"));
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
