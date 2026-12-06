#![forbid(unsafe_code)]

use crate::v2::base::{Point, Quadrature, Scalar, SymmetricTensor2, Tensor1, Tensor2};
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
/// points, and `JxW` weights on individual `DIM`-dimensional cells with scalar `T`
/// (`f64` by default). Vertices may live in `SPACEDIM` ambient dimensions;
/// physical gradients are only defined when `SPACEDIM == DIM`.
pub struct FEValues<'a, const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    mapping: &'a dyn Mapping<DIM, SPACEDIM, T>,
    quadrature: &'a Quadrature<DIM, T>,
    flags: UpdateFlags,
    n_q_points: usize,
    n_dofs: usize,
    n_components: usize,
    ref_values: Vec<T>,
    ref_grads: Vec<Tensor1<DIM, T>>,
    shape_grads: Vec<Tensor1<DIM, T>>,
    jxw: Vec<T>,
    quadrature_points: Vec<Point<SPACEDIM, T>>,
    initialized: bool,
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T: Scalar> FEValues<'a, DIM, SPACEDIM, T> {
    /// Construct an [`FEValues`] evaluator, precomputing reference shape values
    /// and reference gradients at the quadrature points requested by `flags`.
    pub fn new(
        mapping: &'a dyn Mapping<DIM, SPACEDIM, T>,
        fe: &'a dyn FiniteElement<DIM, T>,
        quadrature: &'a Quadrature<DIM, T>,
        flags: UpdateFlags,
    ) -> Result<Self> {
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
                        if !T::is_finite(val) {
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
                        if g.0.iter().any(|c| !T::is_finite(*c)) {
                            return Err(error("non-finite reference shape gradient"));
                        }
                        ref_grads.push(g);
                    }
                }
            }
            shape_grads.resize(total_entries, Tensor1::zero());
        }

        let jxw = if flags.contains(UpdateFlags::JXW) {
            vec![T::zero(); n_q_points]
        } else {
            Vec::new()
        };

        let quadrature_points = if flags.contains(UpdateFlags::QUAD_POINTS) {
            vec![Point::<SPACEDIM, T>::origin(); n_q_points]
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
    /// Embedded cells reject `GRADIENTS` because physical gradients need a square
    /// Jacobian; their `JxW` is `sqrt(det(J^T J)) * w_q` instead of `det(J) * w_q`.
    pub fn reinit(&mut self, cell: &CellGeometry<DIM, SPACEDIM, T>) -> Result<()> {
        let need_quad = self.flags.contains(UpdateFlags::QUAD_POINTS);
        let need_jxw = self.flags.contains(UpdateFlags::JXW);
        let need_grads = self.flags.contains(UpdateFlags::GRADIENTS);

        if need_grads && SPACEDIM != DIM {
            return Err(error(
                "UpdateFlags::GRADIENTS requires SPACEDIM == DIM; embedded cells support VALUES and JXW only",
            ));
        }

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
                let weight = if SPACEDIM == DIM {
                    let (det, inv) = self.mapping.jacobian_det_and_inv(cell, xi)?;
                    if !T::is_finite(det) || det <= T::zero() {
                        return Err(error("Jacobian determinant must be finite and positive"));
                    }
                    if need_grads {
                        let base = q * stride;
                        for offset in 0..stride {
                            let idx = base + offset;
                            self.shape_grads[idx] = inv.matvec_transpose(self.ref_grads[idx]);
                        }
                    }
                    det * w
                } else {
                    let gram_det = self.mapping.jacobian(cell, xi)?.gram().determinant();
                    if !T::is_finite(gram_det) || gram_det <= T::zero() {
                        return Err(error(
                            "Jacobian Gram determinant must be finite and positive",
                        ));
                    }
                    gram_det.sqrt() * w
                };
                if need_jxw {
                    if !T::is_finite(weight) {
                        return Err(error("non-finite JxW weight"));
                    }
                    self.jxw[q] = weight;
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

    /// Mapped quadrature weight `det(J(xi_q)) * w_q` for square cells, or
    /// `sqrt(det(J^T J)) * w_q` for embedded cells, at quadrature point `q`.
    pub fn jxw(&self, q: usize) -> T {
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

    /// Physical coordinates of quadrature point `q` on the current cell, in
    /// ambient (`SPACEDIM`-dimensional) coordinates.
    pub fn quadrature_point(&self, q: usize) -> Point<SPACEDIM, T> {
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
    pub fn shape_value_component(&self, i: usize, comp: usize, q: usize) -> T {
        assert!(
            self.flags.contains(UpdateFlags::VALUES),
            "UpdateFlags::VALUES was not enabled"
        );
        let idx = self.entry_index(i, comp, q);
        self.ref_values[idx]
    }

    /// Physical gradient of component `comp` of local shape function `i` at quadrature point `q`.
    pub fn shape_grad_component(&self, i: usize, comp: usize, q: usize) -> Tensor1<DIM, T> {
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
    pub fn shape_value(&self, i: usize, q: usize) -> T {
        self.shape_value_component(i, 0, q)
    }

    /// Physical gradient of component `0` of local shape function `i` at quadrature point `q`.
    pub fn shape_grad(&self, i: usize, q: usize) -> Tensor1<DIM, T> {
        self.shape_grad_component(i, 0, q)
    }

    /// Create a typed scalar view over solution component `comp`.
    pub fn scalar(&self, comp: usize) -> ScalarExtractor<'_, DIM, SPACEDIM, T> {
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
    pub fn vector(&self, first_comp: usize) -> VectorExtractor<'_, DIM, SPACEDIM, T> {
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
pub struct ScalarExtractor<'a, const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    fe_values: &'a FEValues<'a, DIM, SPACEDIM, T>,
    comp: usize,
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T: Scalar> ScalarExtractor<'a, DIM, SPACEDIM, T> {
    /// Scalar shape value `phi_i[comp](x_q)`.
    pub fn value(&self, i: usize, q: usize) -> T {
        self.fe_values.shape_value_component(i, self.comp, q)
    }

    /// Physical gradient `\nabla phi_i[comp](x_q)`.
    pub fn gradient(&self, i: usize, q: usize) -> Tensor1<DIM, T> {
        self.fe_values.shape_grad_component(i, self.comp, q)
    }
}

/// Typed view extracting a `DIM`-component vector field `first_comp..first_comp + DIM`
/// from [`FEValues`].
#[derive(Copy, Clone)]
pub struct VectorExtractor<'a, const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    fe_values: &'a FEValues<'a, DIM, SPACEDIM, T>,
    first_comp: usize,
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T: Scalar> VectorExtractor<'a, DIM, SPACEDIM, T> {
    /// Vector shape value `phi_i(x_q)` in `R^DIM`.
    pub fn value(&self, i: usize, q: usize) -> Tensor1<DIM, T> {
        let mut out = [T::zero(); DIM];
        for (d, slot) in out.iter_mut().enumerate() {
            *slot = self
                .fe_values
                .shape_value_component(i, self.first_comp + d, q);
        }
        Tensor1(out)
    }

    /// Physical vector gradient `(\nabla phi_i)_{row, col} = d (phi_i)_{first_comp + row} / d x_{col}`.
    pub fn gradient(&self, i: usize, q: usize) -> Tensor2<DIM, T> {
        let mut rows = [[T::zero(); DIM]; DIM];
        for (d, row) in rows.iter_mut().enumerate() {
            *row = self
                .fe_values
                .shape_grad_component(i, self.first_comp + d, q)
                .0;
        }
        Tensor2(rows)
    }

    /// Symmetric gradient `0.5 * (\nabla phi_i + (\nabla phi_i)^T)`.
    pub fn symmetric_gradient(&self, i: usize, q: usize) -> SymmetricTensor2<DIM, T> {
        self.gradient(i, q).symmetrize()
    }

    /// Physical divergence `trace(\nabla phi_i)`.
    pub fn divergence(&self, i: usize, q: usize) -> T {
        self.gradient(i, q).trace()
    }
}
