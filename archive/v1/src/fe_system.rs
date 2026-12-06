//! Vector-valued finite elements (`FESystem` style) and 2D linear elasticity
//! on conforming `QuadMesh` grids.
//!
//! Conceptually aligned with deal.II's `FESystem<dim>(FE_Q<dim>(p), n_components)`
//! and step-8 linear elasticity, all DoF mappings, Lamé parameter validations,
//! cell assemblers, and vector error norms in this module are implemented from
//! first principles under ADR-0002 with zero external dependencies and
//! `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::base::Point2;
use crate::grid::CellId;
use crate::high_order::{gauss_legendre_1d, FeQ2d, QuadDofHandler};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quad::{BilinearMap, MappedPoint, QuadMesh};
use crate::{error, Result};

/// Global DoF numbering for an `n_components`-component vector-valued `Q_p`
/// finite element space on a conforming `QuadMesh`.
///
/// Wraps a scalar [`QuadDofHandler`] and assigns `n_components` interleaved
/// global DoFs per scalar DoF:
/// `dof(scalar_id, comp) = scalar_id * n_components + comp`.
#[derive(Debug, Clone)]
pub struct VectorQuadDofHandler {
    scalar: QuadDofHandler,
    n_components: usize,
    dof_count: usize,
    n_cells: usize,
    n_vertices: usize,
}

impl VectorQuadDofHandler {
    /// Distribute interleaved vector `Q_degree` DoFs with `n_components >= 1`
    /// components over `mesh`.
    pub fn new(mesh: &QuadMesh, degree: usize, n_components: usize) -> Result<Self> {
        if n_components == 0 {
            return Err(error("n_components must be at least 1"));
        }
        let scalar = QuadDofHandler::new(mesh, degree)?;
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
    pub fn scalar_dofs(&self) -> &QuadDofHandler {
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
            let base = s * self.n_components;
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
        let mut out = Vec::with_capacity(boundary.len() * self.n_components);
        for &s in boundary {
            let base = s * self.n_components;
            for comp in 0..self.n_components {
                out.push((base + comp, comp));
            }
        }
        out
    }

    fn validate_mesh(&self, mesh: &QuadMesh) -> Result<()> {
        if mesh.cells().len() != self.n_cells
            || mesh.vertices().len() != self.n_vertices
            || &self.scalar.dof_points()[..self.n_vertices] != mesh.vertices()
        {
            return Err(error("mesh does not match VectorQuadDofHandler"));
        }
        Ok(())
    }
}

/// Isotropic Lamé parameters `(lambda, mu)` for 2D linear elasticity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LameParameters {
    pub lambda: f64,
    pub mu: f64,
}

impl LameParameters {
    /// Construct validated Lamé parameters requiring finite values, `mu > 0.0`,
    /// and `lambda + mu > 0.0` (2D coercivity).
    pub fn new(lambda: f64, mu: f64) -> Result<Self> {
        let params = Self { lambda, mu };
        params.validate()?;
        Ok(params)
    }

    /// Construct Lamé parameters from Young's modulus `young > 0.0` and
    /// Poisson's ratio `-1.0 < poisson < 0.5`.
    pub fn from_young_poisson(young: f64, poisson: f64) -> Result<Self> {
        if !young.is_finite() || young <= 0.0 {
            return Err(error("Young's modulus must be finite and positive"));
        }
        if !poisson.is_finite() || poisson <= -1.0 || poisson >= 0.5 {
            return Err(error("Poisson's ratio must be finite and in (-1.0, 0.5)"));
        }
        let mu = young / (2.0 * (1.0 + poisson));
        let lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
        Self::new(lambda, mu)
    }

    /// Validate that the Lamé parameters are finite and yield a coercive 2D
    /// linear elasticity tensor (`mu > 0` and `lambda + mu > 0`).
    pub fn validate(&self) -> Result<()> {
        if !self.lambda.is_finite() || !self.mu.is_finite() {
            return Err(error("Lame parameters must be finite"));
        }
        if self.mu <= 0.0 {
            return Err(error("Lame parameter mu must be positive"));
        }
        let bulk_2d = self.lambda + self.mu;
        if !bulk_2d.is_finite() || bulk_2d <= 0.0 {
            return Err(error("Lame parameters must satisfy lambda + mu > 0"));
        }
        Ok(())
    }
}

struct RefQuadPoint {
    ref_pt: Point2,
    weight: f64,
    values: Vec<f64>,
    rgrads: Vec<[f64; 2]>,
}

fn build_quadrature_table(fe: &FeQ2d, q_order_1d: usize) -> Result<Vec<RefQuadPoint>> {
    let q1d = gauss_legendre_1d(q_order_1d)?;
    let n_pts = q1d
        .len()
        .checked_mul(q1d.len())
        .ok_or_else(|| error("quadrature point count overflow"))?;
    let mut table = Vec::with_capacity(n_pts);
    for qy in &q1d {
        for qx in &q1d {
            let ref_pt = Point2::new(qx.point, qy.point)?;
            let weight = qx.weight * qy.weight;
            let values = fe.shape_values(ref_pt);
            let rgrads = fe.reference_gradients(ref_pt);
            table.push(RefQuadPoint {
                ref_pt,
                weight,
                values,
                rgrads,
            });
        }
    }
    Ok(table)
}

/// Recover `J^{-T}` columns from `BilinearMap`'s mapped Q1 gradients:
/// `phi_1 + phi_2 = xi` and `phi_2 + phi_3 = eta` on `[0, 1]^2`, so
/// `grad_phys(xi) = grad(phi_1) + grad(phi_2)` and
/// `grad_phys(eta) = grad(phi_2) + grad(phi_3)`.
fn map_reference_gradients(
    mapped: &MappedPoint,
    rgrads: &[[f64; 2]],
    out: &mut [[f64; 2]],
) -> Result<()> {
    let grad_xi = [
        mapped.gradients[1][0] + mapped.gradients[2][0],
        mapped.gradients[1][1] + mapped.gradients[2][1],
    ];
    let grad_eta = [
        mapped.gradients[2][0] + mapped.gradients[3][0],
        mapped.gradients[2][1] + mapped.gradients[3][1],
    ];
    for (dst, g) in out.iter_mut().zip(rgrads.iter()) {
        let gx = g[0] * grad_xi[0] + g[1] * grad_eta[0];
        let gy = g[0] * grad_xi[1] + g[1] * grad_eta[1];
        if !gx.is_finite() || !gy.is_finite() {
            return Err(error("nonfinite physical shape gradient"));
        }
        *dst = [gx, gy];
    }
    Ok(())
}

fn validate_elasticity_2d_dofs(mesh: &QuadMesh, dofs: &VectorQuadDofHandler) -> Result<()> {
    if dofs.n_components() != 2 {
        return Err(error("2D elasticity requires n_components == 2"));
    }
    dofs.validate_mesh(mesh)
}

/// Assemble the symmetric 2D linear elasticity stiffness matrix
/// `a(u, v) = int_Omega (2 * mu * eps(u) : eps(v) + lambda * div(u) * div(v)) dx`
/// and body-force load vector `l(v) = int_Omega f . v dx` on a conforming
/// `QuadMesh` using `(degree + 1) x (degree + 1)` Gauss-Legendre quadrature and
/// [`BilinearMap`].
pub fn assemble_elasticity_2d<F: Fn(Point2) -> [f64; 2]>(
    mesh: &QuadMesh,
    dofs: &VectorQuadDofHandler,
    lame: LameParameters,
    body_force: F,
) -> Result<(CsrMatrix, Vec<f64>)> {
    validate_elasticity_2d_dofs(mesh, dofs)?;
    lame.validate()?;

    let two_mu = 2.0 * lame.mu;
    let lambda_2mu = lame.lambda + two_mu;
    if !two_mu.is_finite() || !lambda_2mu.is_finite() {
        return Err(error("Lame elasticity constants overflow"));
    }

    let fe = dofs.scalar_dofs().fe();
    let qtable = build_quadrature_table(fe, fe.degree() + 1)?;
    let nd_scalar = fe.dof_count();
    let nd_vec = nd_scalar
        .checked_mul(2)
        .ok_or_else(|| error("local DoF count overflow"))?;
    let ke_len = nd_vec
        .checked_mul(nd_vec)
        .ok_or_else(|| error("local stiffness matrix size overflow"))?;

    let mut coo = CooBuilder::new(dofs.dof_count(), dofs.dof_count());
    let mut rhs = vec![0.0; dofs.dof_count()];
    let mut ke = vec![0.0; ke_len];
    let mut fe_vec = vec![0.0; nd_vec];
    let mut pgrads = vec![[0.0; 2]; nd_scalar];

    for c_idx in 0..mesh.cells().len() {
        let map = BilinearMap::new(mesh.cell_points(CellId(c_idx))?)?;
        let local_dofs = dofs.cell_dofs(c_idx)?;
        ke.fill(0.0);
        fe_vec.fill(0.0);

        for q in &qtable {
            let mapped = map.evaluate(q.ref_pt)?;
            let jxw = mapped.determinant * q.weight;
            if !jxw.is_finite() || jxw <= 0.0 {
                return Err(error("invalid quadrature weight"));
            }
            let f_val = body_force(mapped.point);
            if !f_val[0].is_finite() || !f_val[1].is_finite() {
                return Err(error("body force returned a nonfinite value"));
            }
            map_reference_gradients(&mapped, &q.rgrads, &mut pgrads)?;

            for i in 0..nd_scalar {
                let row0 = 2 * i;
                let row1 = row0 + 1;
                fe_vec[row0] += f_val[0] * q.values[i] * jxw;
                fe_vec[row1] += f_val[1] * q.values[i] * jxw;

                let [gix, giy] = pgrads[i];
                for j in i..nd_scalar {
                    let col0 = 2 * j;
                    let col1 = col0 + 1;
                    let [gjx, gjy] = pgrads[j];

                    let k00 = (lambda_2mu * gix * gjx + lame.mu * giy * gjy) * jxw;
                    let k01 = (lame.lambda * gix * gjy + lame.mu * giy * gjx) * jxw;
                    let k10 = (lame.lambda * giy * gjx + lame.mu * gix * gjy) * jxw;
                    let k11 = (lambda_2mu * giy * gjy + lame.mu * gix * gjx) * jxw;

                    ke[row0 * nd_vec + col0] += k00;
                    ke[row0 * nd_vec + col1] += k01;
                    ke[row1 * nd_vec + col0] += k10;
                    ke[row1 * nd_vec + col1] += k11;
                }
            }
        }

        for i in 0..nd_scalar {
            let row0 = 2 * i;
            let row1 = row0 + 1;
            for j in (i + 1)..nd_scalar {
                let col0 = 2 * j;
                let col1 = col0 + 1;
                ke[col0 * nd_vec + row0] = ke[row0 * nd_vec + col0];
                ke[col1 * nd_vec + row0] = ke[row0 * nd_vec + col1];
                ke[col0 * nd_vec + row1] = ke[row1 * nd_vec + col0];
                ke[col1 * nd_vec + row1] = ke[row1 * nd_vec + col1];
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

/// Compute vector `(L2, H1_seminorm)` errors for a 2D displacement field `u`
/// on `QuadMesh`, where `exact_grad(p)[c]` is `grad(u_c)(p)`.
pub fn elasticity_2d_errors<F, G>(
    mesh: &QuadMesh,
    dofs: &VectorQuadDofHandler,
    u: &[f64],
    exact: F,
    exact_grad: G,
) -> Result<(f64, f64)>
where
    F: Fn(Point2) -> [f64; 2],
    G: Fn(Point2) -> [[f64; 2]; 2],
{
    validate_elasticity_2d_dofs(mesh, dofs)?;
    if u.len() != dofs.dof_count() || u.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid solution vector"));
    }

    let fe = dofs.scalar_dofs().fe();
    let qtable = build_quadrature_table(fe, fe.degree() + 2)?;
    let nd_scalar = fe.dof_count();
    let mut pgrads = vec![[0.0; 2]; nd_scalar];
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for c_idx in 0..mesh.cells().len() {
        let map = BilinearMap::new(mesh.cell_points(CellId(c_idx))?)?;
        let local_dofs = dofs.cell_dofs(c_idx)?;

        for q in &qtable {
            let mapped = map.evaluate(q.ref_pt)?;
            let jxw = mapped.determinant * q.weight;
            if !jxw.is_finite() || jxw <= 0.0 {
                return Err(error("invalid quadrature weight"));
            }
            map_reference_gradients(&mapped, &q.rgrads, &mut pgrads)?;

            let mut uh = [0.0; 2];
            let mut gh = [[0.0; 2]; 2];
            for i in 0..nd_scalar {
                let u0 = u[local_dofs[2 * i]];
                let u1 = u[local_dofs[2 * i + 1]];
                let val = q.values[i];
                let [gx, gy] = pgrads[i];
                uh[0] += u0 * val;
                uh[1] += u1 * val;
                gh[0][0] += u0 * gx;
                gh[0][1] += u0 * gy;
                gh[1][0] += u1 * gx;
                gh[1][1] += u1 * gy;
            }

            let ex = exact(mapped.point);
            let eg = exact_grad(mapped.point);
            if !ex[0].is_finite()
                || !ex[1].is_finite()
                || eg.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(error("exact solution returned a nonfinite value"));
            }

            let du0 = uh[0] - ex[0];
            let du1 = uh[1] - ex[1];
            let dg00 = gh[0][0] - eg[0][0];
            let dg01 = gh[0][1] - eg[0][1];
            let dg10 = gh[1][0] - eg[1][0];
            let dg11 = gh[1][1] - eg[1][1];

            l2_sq += (du0 * du0 + du1 * du1) * jxw;
            h1_sq += (dg00 * dg00 + dg01 * dg01 + dg10 * dg10 + dg11 * dg11) * jxw;
        }
    }

    if !l2_sq.is_finite() || !h1_sq.is_finite() {
        return Err(error("nonfinite integrated error"));
    }
    Ok((l2_sq.sqrt(), h1_sq.sqrt()))
}
