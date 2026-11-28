//! Dimension-independent finite-element cell evaluation (`v2::fe_values`, ADR-0014).
//!
//! Defines [`UpdateFlags`], [`FEValues`], [`ScalarExtractor`], and
//! [`VectorExtractor`] for evaluating mapped shape values, physical gradients,
//! symmetric gradients, divergences, quadrature points, and mapped weights on
//! `DIM`-dimensional cells.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::v2::base::{Point, Quadrature, SymmetricTensor2, Tensor1, Tensor2};
use crate::v2::fe::{FiniteElement, MappingKind};
use crate::v2::grid::CellGeometry;
use crate::v2::mapping::Mapping;
use crate::{Result, error};

/// Bitflags controlling which per-cell quantities [`FEValues`] precomputes and
/// refreshes during [`FEValues::reinit`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct UpdateFlags(u32);

impl UpdateFlags {
    /// Update nothing.
    pub const NONE: Self = Self(0);
    /// Precompute reference shape function values.
    pub const VALUES: Self = Self(1 << 0);
    /// Compute physical shape function gradients on `reinit`.
    pub const GRADIENTS: Self = Self(1 << 1);
    /// Compute mapped quadrature weights `|det(J)| * w_q` on `reinit`.
    pub const JXW: Self = Self(1 << 2);
    /// Compute physical quadrature point coordinates on `reinit`.
    pub const QUAD_POINTS: Self = Self(1 << 3);
    /// Enable all supported update flags (`VALUES | GRADIENTS | JXW | QUAD_POINTS`).
    pub const ALL: Self =
        Self(Self::VALUES.0 | Self::GRADIENTS.0 | Self::JXW.0 | Self::QUAD_POINTS.0);

    /// Combine two flag sets (`self | other`).
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Return `true` when every flag bit in `other` is set in `self`.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl std::ops::BitOr for UpdateFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl std::ops::BitOrAssign for UpdateFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Evaluates finite-element shape functions, mapped gradients, quadrature
/// points, and `JxW` weights on individual `DIM`-dimensional cells.
pub struct FEValues<'a, const DIM: usize> {
    mapping: &'a dyn Mapping<DIM>,
    quadrature: &'a Quadrature<DIM>,
    flags: UpdateFlags,
    n_q_points: usize,
    n_dofs: usize,
    n_components: usize,
    ref_values: Vec<f64>,
    ref_grads: Vec<Tensor1<DIM>>,
    shape_grads: Vec<Tensor1<DIM>>,
    jxw: Vec<f64>,
    quadrature_points: Vec<Point<DIM>>,
    initialized: bool,
}

impl<'a, const DIM: usize> FEValues<'a, DIM> {
    /// Construct an [`FEValues`] evaluator, precomputing reference shape values
    /// and reference gradients at the quadrature points requested by `flags`.
    pub fn new(
        mapping: &'a dyn Mapping<DIM>,
        fe: &'a dyn FiniteElement<DIM>,
        quadrature: &'a Quadrature<DIM>,
        flags: UpdateFlags,
    ) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        let n_q_points = quadrature.len();
        if n_q_points == 0 {
            return Err(error("quadrature rule must not be empty"));
        }
        let n_dofs = fe.n_dofs_per_cell();
        if n_dofs == 0 {
            return Err(error("finite element has no degrees of freedom"));
        }
        let n_components = fe.n_components();
        if n_components == 0 {
            return Err(error("finite element has zero components"));
        }
        if (0..n_dofs).any(|i| fe.dof_mapping_kind(i) != MappingKind::Lagrange) {
            return Err(error(
                "FEValues currently supports MappingKind::Lagrange elements only",
            ));
        }

        let total_entries = n_q_points
            .checked_mul(n_dofs)
            .and_then(|v| v.checked_mul(n_components))
            .ok_or_else(|| error("FEValues buffer size overflow"))?;

        let mut ref_values = Vec::new();
        if flags.contains(UpdateFlags::VALUES) {
            ref_values.reserve_exact(total_entries);
            for &xi in quadrature.points() {
                for i in 0..n_dofs {
                    for comp in 0..n_components {
                        let val = fe.shape_value(i, comp, xi);
                        if !val.is_finite() {
                            return Err(error("non-finite reference shape value"));
                        }
                        ref_values.push(val);
                    }
                }
            }
        }

        let mut ref_grads = Vec::new();
        let mut shape_grads = Vec::new();
        if flags.contains(UpdateFlags::GRADIENTS) {
            ref_grads.reserve_exact(total_entries);
            for &xi in quadrature.points() {
                for i in 0..n_dofs {
                    for comp in 0..n_components {
                        let g = fe.shape_grad(i, comp, xi);
                        if g.0.iter().any(|c| !c.is_finite()) {
                            return Err(error("non-finite reference shape gradient"));
                        }
                        ref_grads.push(g);
                    }
                }
            }
            shape_grads.resize(total_entries, Tensor1::zero());
        }

        let jxw = if flags.contains(UpdateFlags::JXW) {
            vec![0.0; n_q_points]
        } else {
            Vec::new()
        };

        let quadrature_points = if flags.contains(UpdateFlags::QUAD_POINTS) {
            vec![Point::origin(); n_q_points]
        } else {
            Vec::new()
        };

        Ok(Self {
            mapping,
            quadrature,
            flags,
            n_q_points,
            n_dofs,
            n_components,
            ref_values,
            ref_grads,
            shape_grads,
            jxw,
            quadrature_points,
            initialized: false,
        })
    }

    /// Reinitialize mapped quantities (`QUAD_POINTS`, `JXW`, `GRADIENTS`) on `cell`.
    pub fn reinit(&mut self, cell: &CellGeometry<DIM>) -> Result<()> {
        let need_quad = self.flags.contains(UpdateFlags::QUAD_POINTS);
        let need_jxw = self.flags.contains(UpdateFlags::JXW);
        let need_grads = self.flags.contains(UpdateFlags::GRADIENTS);

        if need_quad {
            for (q, &xi) in self.quadrature.points().iter().enumerate() {
                self.quadrature_points[q] = self.mapping.transform_unit_to_real(cell, xi)?;
            }
        }

        if need_jxw || need_grads {
            let stride = self.n_dofs * self.n_components;
            for (q, (&xi, &w)) in self
                .quadrature
                .points()
                .iter()
                .zip(self.quadrature.weights().iter())
                .enumerate()
            {
                let (det, inv) = self.mapping.jacobian_det_and_inv(cell, xi)?;
                if !det.is_finite() || det <= 0.0 {
                    return Err(error("Jacobian determinant must be finite and positive"));
                }
                if need_jxw {
                    let jxw_q = det * w;
                    if !jxw_q.is_finite() {
                        return Err(error("non-finite JxW weight"));
                    }
                    self.jxw[q] = jxw_q;
                }
                if need_grads {
                    let base = q * stride;
                    for offset in 0..stride {
                        let idx = base + offset;
                        self.shape_grads[idx] = inv.matvec_transpose(self.ref_grads[idx]);
                    }
                }
            }
        }

        self.initialized = true;
        Ok(())
    }

    /// Flat index into `ref_values` / `shape_grads`.
    #[inline]
    fn entry_index(&self, i: usize, comp: usize, q: usize) -> usize {
        assert!(
            i < self.n_dofs,
            "local DoF index {i} out of bounds ({})",
            self.n_dofs
        );
        assert!(
            comp < self.n_components,
            "component index {comp} out of bounds ({})",
            self.n_components
        );
        assert!(
            q < self.n_q_points,
            "quadrature index {q} out of bounds ({})",
            self.n_q_points
        );
        (q * self.n_dofs + i) * self.n_components + comp
    }

    /// Number of quadrature points.
    pub fn n_quadrature_points(&self) -> usize {
        self.n_q_points
    }

    /// Number of local degrees of freedom per cell.
    pub fn dofs_per_cell(&self) -> usize {
        self.n_dofs
    }

    /// Number of solution components.
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// Mapped quadrature weight `det(J(xi_q)) * w_q` at quadrature point `q`.
    pub fn jxw(&self, q: usize) -> f64 {
        assert!(
            self.flags.contains(UpdateFlags::JXW),
            "UpdateFlags::JXW was not enabled"
        );
        assert!(
            self.initialized,
            "FEValues::reinit must be called before jxw()"
        );
        self.jxw[q]
    }

    /// Physical coordinates of quadrature point `q` on the current cell.
    pub fn quadrature_point(&self, q: usize) -> Point<DIM> {
        assert!(
            self.flags.contains(UpdateFlags::QUAD_POINTS),
            "UpdateFlags::QUAD_POINTS was not enabled"
        );
        assert!(
            self.initialized,
            "FEValues::reinit must be called before quadrature_point()"
        );
        self.quadrature_points[q]
    }

    /// Value of component `comp` of local shape function `i` at quadrature point `q`.
    pub fn shape_value_component(&self, i: usize, comp: usize, q: usize) -> f64 {
        assert!(
            self.flags.contains(UpdateFlags::VALUES),
            "UpdateFlags::VALUES was not enabled"
        );
        let idx = self.entry_index(i, comp, q);
        self.ref_values[idx]
    }

    /// Physical gradient of component `comp` of local shape function `i` at quadrature point `q`.
    pub fn shape_grad_component(&self, i: usize, comp: usize, q: usize) -> Tensor1<DIM> {
        assert!(
            self.flags.contains(UpdateFlags::GRADIENTS),
            "UpdateFlags::GRADIENTS was not enabled"
        );
        assert!(
            self.initialized,
            "FEValues::reinit must be called before accessing gradients"
        );
        let idx = self.entry_index(i, comp, q);
        self.shape_grads[idx]
    }

    /// Value of component `0` of local shape function `i` at quadrature point `q`.
    pub fn shape_value(&self, i: usize, q: usize) -> f64 {
        self.shape_value_component(i, 0, q)
    }

    /// Physical gradient of component `0` of local shape function `i` at quadrature point `q`.
    pub fn shape_grad(&self, i: usize, q: usize) -> Tensor1<DIM> {
        self.shape_grad_component(i, 0, q)
    }

    /// Create a typed scalar view over solution component `comp`.
    pub fn scalar(&self, comp: usize) -> ScalarExtractor<'_, DIM> {
        assert!(
            comp < self.n_components,
            "scalar component {comp} out of bounds ({})",
            self.n_components
        );
        ScalarExtractor {
            fe_values: self,
            comp,
        }
    }

    /// Create a typed `DIM`-component vector view over components `first_comp..first_comp + DIM`.
    pub fn vector(&self, first_comp: usize) -> VectorExtractor<'_, DIM> {
        let end = first_comp
            .checked_add(DIM)
            .expect("vector component range overflow");
        assert!(
            end <= self.n_components,
            "vector component range {first_comp}..{end} out of bounds ({})",
            self.n_components
        );
        VectorExtractor {
            fe_values: self,
            first_comp,
        }
    }
}

/// Typed view extracting a single scalar component from [`FEValues`].
#[derive(Copy, Clone)]
pub struct ScalarExtractor<'a, const DIM: usize> {
    fe_values: &'a FEValues<'a, DIM>,
    comp: usize,
}

impl<'a, const DIM: usize> ScalarExtractor<'a, DIM> {
    /// Scalar shape value `phi_i[comp](x_q)`.
    pub fn value(&self, i: usize, q: usize) -> f64 {
        self.fe_values.shape_value_component(i, self.comp, q)
    }

    /// Physical gradient `\nabla phi_i[comp](x_q)`.
    pub fn gradient(&self, i: usize, q: usize) -> Tensor1<DIM> {
        self.fe_values.shape_grad_component(i, self.comp, q)
    }
}

/// Typed view extracting a `DIM`-component vector field `first_comp..first_comp + DIM`
/// from [`FEValues`].
#[derive(Copy, Clone)]
pub struct VectorExtractor<'a, const DIM: usize> {
    fe_values: &'a FEValues<'a, DIM>,
    first_comp: usize,
}

impl<'a, const DIM: usize> VectorExtractor<'a, DIM> {
    /// Vector shape value `phi_i(x_q)` in `R^DIM`.
    pub fn value(&self, i: usize, q: usize) -> Tensor1<DIM> {
        let mut out = [0.0; DIM];
        for (d, slot) in out.iter_mut().enumerate() {
            *slot = self
                .fe_values
                .shape_value_component(i, self.first_comp + d, q);
        }
        Tensor1(out)
    }

    /// Physical vector gradient `(\nabla phi_i)_{row, col} = d (phi_i)_{first_comp + row} / d x_{col}`.
    pub fn gradient(&self, i: usize, q: usize) -> Tensor2<DIM> {
        let mut rows = [[0.0; DIM]; DIM];
        for (d, row) in rows.iter_mut().enumerate() {
            *row = self
                .fe_values
                .shape_grad_component(i, self.first_comp + d, q)
                .0;
        }
        Tensor2(rows)
    }

    /// Symmetric gradient `0.5 * (\nabla phi_i + (\nabla phi_i)^T)`.
    pub fn symmetric_gradient(&self, i: usize, q: usize) -> SymmetricTensor2<DIM> {
        self.gradient(i, q).symmetrize()
    }

    /// Physical divergence `trace(\nabla phi_i)`.
    pub fn divergence(&self, i: usize, q: usize) -> f64 {
        self.gradient(i, q).trace()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hex::HexMesh;
    use crate::quad::QuadMesh;
    use crate::v2::fe::{FESystem, FeQ};
    use crate::v2::grid::{LineMesh, Triangulation};
    use crate::v2::mapping::MappingQ1;

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
    }

    #[test]
    fn update_flags_bit_operations() {
        let f = UpdateFlags::VALUES | UpdateFlags::JXW;
        assert!(f.contains(UpdateFlags::VALUES));
        assert!(f.contains(UpdateFlags::JXW));
        assert!(!f.contains(UpdateFlags::GRADIENTS));
        assert!(UpdateFlags::ALL.contains(f));
        assert!(UpdateFlags::ALL.contains(UpdateFlags::QUAD_POINTS));
        assert!(!UpdateFlags::NONE.contains(UpdateFlags::VALUES));
    }

    #[test]
    fn fe_values_1d_2d_3d_volume_and_linear_reproduction() {
        // 1D segment [1.0, 4.0]
        let line = LineMesh::new(vec![1.0, 4.0], vec![[0, 1]]).unwrap();
        let map1 = MappingQ1::<1>::new();
        let fe1 = FeQ::<1>::new(2).unwrap();
        let quad1 = Quadrature::<1>::gauss_legendre(3).unwrap();
        let mut fv1 = FEValues::new(&map1, &fe1, &quad1, UpdateFlags::ALL).unwrap();
        fv1.reinit(&line.cell_geometry(0).unwrap()).unwrap();
        let vol1: f64 = (0..fv1.n_quadrature_points()).map(|q| fv1.jxw(q)).sum();
        assert_close(vol1, 3.0, 1e-13);

        // Non-affine 2D quad: area = 0.5 * ((x0-x2)*(y1-y3) - (y0-y2)*(x1-x3))?
        // Shoelace on [(0,0), (2,0), (1.8,1.5), (0.2,1.0)] = 0.5*(2*1.5 - 0*1.8 + 1.8*1.0 - 1.5*0.2) = 2.25
        let cell2 = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1, 2, 3],
            vertices: vec![
                Point([0.0, 0.0]),
                Point([2.0, 0.0]),
                Point([1.8, 1.5]),
                Point([0.2, 1.0]),
            ],
        };
        let map2 = MappingQ1::<2>::new();
        let fe2 = FeQ::<2>::new(2).unwrap();
        let quad2 = Quadrature::<2>::gauss_legendre(3).unwrap();
        let mut fv2 = FEValues::new(&map2, &fe2, &quad2, UpdateFlags::ALL).unwrap();
        fv2.reinit(&cell2).unwrap();
        let area: f64 = (0..fv2.n_quadrature_points()).map(|q| fv2.jxw(q)).sum();
        assert_close(area, 2.25, 1e-13);

        // Linear polynomial reproduction: u(x, y) = 1.2 + 2.5*x - 0.7*y
        let nodal_vals: Vec<f64> = fe2
            .support_points()
            .iter()
            .map(|&xi| {
                let x = map2.transform_unit_to_real(&cell2, xi).unwrap();
                1.2 + 2.5 * x.0[0] - 0.7 * x.0[1]
            })
            .collect();

        for q in 0..fv2.n_quadrature_points() {
            let xq = fv2.quadrature_point(q);
            let mut val_sum = 0.0;
            let mut u_val = 0.0;
            let mut grad_u = Tensor1::<2>::zero();
            for (i, &ui) in nodal_vals.iter().enumerate() {
                val_sum += fv2.shape_value(i, q);
                u_val += ui * fv2.shape_value(i, q);
                grad_u = grad_u + ui * fv2.shape_grad(i, q);
            }
            assert_close(val_sum, 1.0, 1e-13);
            assert_close(u_val, 1.2 + 2.5 * xq.0[0] - 0.7 * xq.0[1], 1e-12);
            assert_close(grad_u.0[0], 2.5, 1e-12);
            assert_close(grad_u.0[1], -0.7, 1e-12);
        }

        // 3D hex unit cube partitioned into 8 cells
        let hex = HexMesh::unit_cube(2).unwrap();
        let map3 = MappingQ1::<3>::new();
        let fe3 = FeQ::<3>::new(1).unwrap();
        let quad3 = Quadrature::<3>::gauss_legendre(2).unwrap();
        let mut fv3 = FEValues::new(&map3, &fe3, &quad3, UpdateFlags::JXW).unwrap();
        fv3.reinit(&hex.cell_geometry(0).unwrap()).unwrap();
        let vol3: f64 = (0..fv3.n_quadrature_points()).map(|q| fv3.jxw(q)).sum();
        assert_close(vol3, 0.125, 1e-13);
    }

    #[test]
    fn fe_values_scalar_and_vector_extractors() {
        let quad_mesh = QuadMesh::unit_square(1).unwrap();
        let cell = quad_mesh.cell_geometry(0).unwrap();
        let map2 = MappingQ1::<2>::new();
        let th2 = FESystem::<2>::taylor_hood(2).unwrap();
        let quad = Quadrature::<2>::gauss_legendre(3).unwrap();
        let mut fv = FEValues::new(&map2, &th2, &quad, UpdateFlags::ALL).unwrap();
        fv.reinit(&cell).unwrap();

        let vel = fv.vector(0);
        let pres = fv.scalar(2);

        // Affine velocity u(x, y) = [2x + 3y + 1, -x + 4y - 2], pressure p(x, y) = 5x - y + 0.5
        let mut dof_vals = vec![0.0; th2.n_dofs_per_cell()];
        for (i, &xi) in th2.support_points().iter().enumerate() {
            let x = map2.transform_unit_to_real(&cell, xi).unwrap();
            dof_vals[i] = match th2.component_of_dof(i) {
                0 => 2.0 * x.0[0] + 3.0 * x.0[1] + 1.0,
                1 => -x.0[0] + 4.0 * x.0[1] - 2.0,
                2 => 5.0 * x.0[0] - x.0[1] + 0.5,
                _ => unreachable!(),
            };
        }

        for q in 0..fv.n_quadrature_points() {
            let xq = fv.quadrature_point(q);
            let mut u = Tensor1::<2>::zero();
            let mut grad_u = Tensor2::<2>::zero();
            let mut sym_u = SymmetricTensor2::<2>::zero();
            let mut div_u = 0.0;
            let mut p = 0.0;
            let mut grad_p = Tensor1::<2>::zero();

            for (i, &val) in dof_vals.iter().enumerate() {
                u = u + val * vel.value(i, q);
                grad_u = grad_u.add(&vel.gradient(i, q).scale(val));
                sym_u = sym_u.add(&vel.symmetric_gradient(i, q).scale(val));
                div_u += val * vel.divergence(i, q);
                p += val * pres.value(i, q);
                grad_p = grad_p + val * pres.gradient(i, q);
            }

            assert_close(u.0[0], 2.0 * xq.0[0] + 3.0 * xq.0[1] + 1.0, 1e-12);
            assert_close(u.0[1], -xq.0[0] + 4.0 * xq.0[1] - 2.0, 1e-12);
            assert_close(grad_u.0[0][0], 2.0, 1e-12);
            assert_close(grad_u.0[0][1], 3.0, 1e-12);
            assert_close(grad_u.0[1][0], -1.0, 1e-12);
            assert_close(grad_u.0[1][1], 4.0, 1e-12);
            assert_close(sym_u.0[0][0], 2.0, 1e-12);
            assert_close(sym_u.0[0][1], 1.0, 1e-12);
            assert_close(sym_u.0[1][0], 1.0, 1e-12);
            assert_close(sym_u.0[1][1], 4.0, 1e-12);
            assert_close(div_u, 6.0, 1e-12);
            assert_close(p, 5.0 * xq.0[0] - xq.0[1] + 0.5, 1e-12);
            assert_close(grad_p.0[0], 5.0, 1e-12);
            assert_close(grad_p.0[1], -1.0, 1e-12);
        }
    }

    #[test]
    fn fe_values_3d_taylor_hood_extractors() {
        let hex = HexMesh::unit_cube(1).unwrap();
        let cell = hex.cell_geometry(0).unwrap();
        let map3 = MappingQ1::<3>::new();
        let th3 = FESystem::<3>::taylor_hood(2).unwrap();
        let quad = Quadrature::<3>::gauss_legendre(2).unwrap();
        let mut fv = FEValues::new(&map3, &th3, &quad, UpdateFlags::ALL).unwrap();
        fv.reinit(&cell).unwrap();

        let vel = fv.vector(0);
        let pres = fv.scalar(3);

        let mut div_sum = 0.0;
        let mut p_sum = 0.0;
        for q in 0..fv.n_quadrature_points() {
            for i in 0..fv.dofs_per_cell() {
                div_sum += vel.divergence(i, q);
                p_sum += pres.value(i, q);
            }
            assert_close(div_sum, 0.0, 1e-11);
            assert_close(p_sum, 1.0, 1e-12);
            div_sum = 0.0;
            p_sum = 0.0;
        }
    }
}
