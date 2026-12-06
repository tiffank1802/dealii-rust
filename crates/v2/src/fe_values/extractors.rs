#![forbid(unsafe_code)]

use std::fmt;

use crate::base::{Point, Quadrature, Scalar, SymmetricTensor2, Tensor1, Tensor2};
use crate::fe::{FiniteElement, MappingKind};
use crate::grid::CellGeometry;
use crate::mapping::{
    Mapping, piola_contravariant_gradient, piola_contravariant_value, piola_covariant_gradient,
    piola_covariant_value,
};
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
    /// Compute outward physical unit normals on face `reinit`
    /// ([`FEFaceValues`](crate::fe_values::FEFaceValues) only; requires
    /// `SPACEDIM == DIM`).
    pub const NORMALS: Self = Self(1 << 4);
    /// Enable all cell update flags (`VALUES | GRADIENTS | JXW | QUAD_POINTS`).
    pub const ALL: Self =
        Self(Self::VALUES.0 | Self::GRADIENTS.0 | Self::JXW.0 | Self::QUAD_POINTS.0);
    /// Enable all face update flags (`ALL | NORMALS`).
    pub const FACE_ALL: Self = Self(Self::ALL.0 | Self::NORMALS.0);

    /// Combine two flag sets (`self | other`).
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Return `true` when every flag bit in `other` is set in `self`.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Return `true` when no flag bit is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Return the flags that are set in `required` but not in `self`.
    ///
    /// This is the set reported by [`FEValues::validate`] and
    /// [`FEFaceValues::validate`](crate::fe_values::FEFaceValues::validate)
    /// when a required quantity was not requested at construction.
    pub const fn missing(self, required: Self) -> Self {
        Self(required.0 & !self.0)
    }
}

/// Named single-bit flags in reporting order.
const NAMED_FLAGS: [(UpdateFlags, &str); 5] = [
    (UpdateFlags::VALUES, "VALUES"),
    (UpdateFlags::GRADIENTS, "GRADIENTS"),
    (UpdateFlags::JXW, "JXW"),
    (UpdateFlags::QUAD_POINTS, "QUAD_POINTS"),
    (UpdateFlags::NORMALS, "NORMALS"),
];

impl fmt::Display for UpdateFlags {
    /// Write the set as `NAME | NAME | ...`, or `NONE` when empty.
    ///
    /// Composite constants such as [`UpdateFlags::ALL`] and
    /// [`UpdateFlags::FACE_ALL`] are expanded into their single-bit names, so
    /// the output is convenient for validation messages.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("NONE");
        }
        let mut first = true;
        for (flag, name) in NAMED_FLAGS {
            if self.contains(flag) {
                if !first {
                    f.write_str(" | ")?;
                }
                first = false;
                f.write_str(name)?;
            }
        }
        if first {
            // Only unknown bits are set; keep the output informative.
            write!(f, "UpdateFlags({:#010b})", self.0)?;
        }
        Ok(())
    }
}

/// Validate that `have` contains every flag in `required`, naming the missing
/// flags in the returned error.
pub(crate) fn validate_flags(have: UpdateFlags, required: UpdateFlags) -> Result<()> {
    let missing = have.missing(required);
    if missing.is_empty() {
        Ok(())
    } else {
        Err(error(&format!("missing update flags: {missing}")))
    }
}

/// Fallible flat-index computation shared by the cell and face evaluators.
///
/// Returns an error naming the offending index and the corresponding bound
/// when the local DoF, component, or quadrature index is out of range.
pub(crate) fn checked_entry_index(
    i: usize,
    comp: usize,
    q: usize,
    n_dofs: usize,
    n_components: usize,
    n_q_points: usize,
) -> Result<usize> {
    if i >= n_dofs {
        return Err(error(&format!(
            "local DoF index {i} out of bounds ({n_dofs})"
        )));
    }
    if comp >= n_components {
        return Err(error(&format!(
            "component index {comp} out of bounds ({n_components})"
        )));
    }
    if q >= n_q_points {
        return Err(error(&format!(
            "quadrature index {q} out of bounds ({n_q_points})"
        )));
    }
    Ok((q * n_dofs + i) * n_components + comp)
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

/// Per-local-DoF mapping metadata shared by cell and face evaluators.
pub(crate) struct MappingMetadata {
    /// Mapping kind of every local DoF.
    pub kinds: Vec<MappingKind>,
    /// First solution component of the block owning every local DoF.
    pub offsets: Vec<usize>,
    /// Number of components in the block owning every local DoF.
    pub counts: Vec<usize>,
    /// Whether any local DoF uses a Piola mapping.
    pub any_piola: bool,
    /// Whether any local DoF uses the contravariant Piola mapping.
    pub any_contravariant: bool,
}

/// Collect and validate the per-DoF mapping metadata of `fe`.
///
/// Piola-mapped DoFs must have exactly `DIM` block components and require
/// `SPACEDIM == DIM`; every DoF's component range must lie inside the element.
pub(crate) fn mapping_metadata<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    fe: &dyn FiniteElement<DIM, T>,
) -> Result<MappingMetadata> {
    let n_dofs = fe.n_dofs_per_cell();
    let n_components = fe.n_components();
    let mut kinds = Vec::with_capacity(n_dofs);
    let mut offsets = Vec::with_capacity(n_dofs);
    let mut counts = Vec::with_capacity(n_dofs);
    let mut any_piola = false;
    let mut any_contravariant = false;
    for i in 0..n_dofs {
        let kind = fe.dof_mapping_kind(i);
        let offset = fe.dof_component_offset(i);
        let count = fe.dof_component_count(i);
        if count == 0
            || offset
                .checked_add(count)
                .is_none_or(|end| end > n_components)
        {
            return Err(error(
                "DoF component range must be non-empty and inside the element's components",
            ));
        }
        if kind != MappingKind::Lagrange {
            if SPACEDIM != DIM {
                return Err(error("Piola mappings require SPACEDIM == DIM"));
            }
            if count != DIM {
                return Err(error("Piola mappings require DIM block components"));
            }
            any_piola = true;
            any_contravariant |= kind == MappingKind::PiolaContravariant;
        }
        kinds.push(kind);
        offsets.push(offset);
        counts.push(count);
    }
    Ok(MappingMetadata {
        kinds,
        offsets,
        counts,
        any_piola,
        any_contravariant,
    })
}

/// Push forward the reference value and gradient of one local DoF.
///
/// `reference_values` and `reference_gradients` are the per-DoF component
/// slices; `offset` and `count` select the owning block's component range.
/// Piola push-forwards write only that range (other components stay zero),
/// while Lagrange gradients transform every component with `J^{-T}`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_forward_dof<const DIM: usize, T: Scalar>(
    kind: MappingKind,
    offset: usize,
    count: usize,
    determinant: T,
    inverse_jacobian: &Tensor2<DIM, T>,
    jacobian: Option<&Tensor2<DIM, T>>,
    n_components: usize,
    reference_values: &[T],
    reference_gradients: &[Tensor1<DIM, T>],
    physical_values: Option<&mut [T]>,
    physical_gradients: Option<&mut [Tensor1<DIM, T>]>,
) -> Result<()> {
    match kind {
        MappingKind::Lagrange => {
            if let Some(gradients) = physical_gradients {
                for comp in 0..n_components {
                    gradients[comp] = inverse_jacobian.matvec_transpose(reference_gradients[comp]);
                }
            }
        }
        MappingKind::PiolaCovariant => {
            if let Some(values) = physical_values {
                let mut hat = Tensor1::zero();
                for k in 0..count {
                    hat.0[k] = reference_values[offset + k];
                }
                let pushed = piola_covariant_value(inverse_jacobian, hat);
                for k in 0..count {
                    values[offset + k] = pushed.0[k];
                }
            }
            if let Some(gradients) = physical_gradients {
                let mut hat = Tensor2::zero();
                for k in 0..count {
                    hat.0[k] = reference_gradients[offset + k].0;
                }
                let pushed = piola_covariant_gradient(inverse_jacobian, &hat);
                for k in 0..count {
                    gradients[offset + k] = Tensor1(pushed.0[k]);
                }
            }
        }
        MappingKind::PiolaContravariant => {
            let jacobian = jacobian
                .ok_or_else(|| error("missing Jacobian for contravariant Piola push-forward"))?;
            if let Some(values) = physical_values {
                let mut hat = Tensor1::zero();
                for k in 0..count {
                    hat.0[k] = reference_values[offset + k];
                }
                let pushed = piola_contravariant_value(jacobian, determinant, hat)?;
                for k in 0..count {
                    values[offset + k] = pushed.0[k];
                }
            }
            if let Some(gradients) = physical_gradients {
                let mut hat = Tensor2::zero();
                for k in 0..count {
                    hat.0[k] = reference_gradients[offset + k].0;
                }
                let pushed =
                    piola_contravariant_gradient(jacobian, inverse_jacobian, determinant, &hat)?;
                for k in 0..count {
                    gradients[offset + k] = Tensor1(pushed.0[k]);
                }
            }
        }
    }
    Ok(())
}

/// Push forward every local DoF at quadrature point `q`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_forward_dofs<const DIM: usize, T: Scalar>(
    dof_kinds: &[MappingKind],
    dof_offsets: &[usize],
    dof_counts: &[usize],
    n_dofs: usize,
    n_components: usize,
    q: usize,
    determinant: T,
    inverse_jacobian: &Tensor2<DIM, T>,
    jacobian: Option<&Tensor2<DIM, T>>,
    need_gradients: bool,
    need_piola_values: bool,
    reference_values: &[T],
    reference_gradients: &[Tensor1<DIM, T>],
    physical_values: &mut [T],
    physical_gradients: &mut [Tensor1<DIM, T>],
) -> Result<()> {
    let stride = n_dofs * n_components;
    for i in 0..n_dofs {
        let dof_base = q * stride + i * n_components;
        let range = dof_base..dof_base + n_components;
        let values: &[T] = if need_piola_values {
            &reference_values[range.clone()]
        } else {
            &[]
        };
        let gradients: &[Tensor1<DIM, T>] = if need_gradients {
            &reference_gradients[range.clone()]
        } else {
            &[]
        };
        let out_values = if need_piola_values {
            Some(&mut physical_values[range.clone()])
        } else {
            None
        };
        let out_gradients = if need_gradients {
            Some(&mut physical_gradients[range])
        } else {
            None
        };
        push_forward_dof(
            dof_kinds[i],
            dof_offsets[i],
            dof_counts[i],
            determinant,
            inverse_jacobian,
            jacobian,
            n_components,
            values,
            gradients,
            out_values,
            out_gradients,
        )?;
    }
    Ok(())
}

/// Evaluates finite-element shape functions, mapped gradients, quadrature
/// points, and `JxW` weights on individual `DIM`-dimensional cells with scalar `T`
/// (`f64` by default). Vertices may live in `SPACEDIM` ambient dimensions;
/// physical gradients are only defined when `SPACEDIM == DIM`.
///
/// Mapping kinds are resolved per local DoF through
/// [`FiniteElement::dof_mapping_kind`]: Lagrange DoFs keep reference values,
/// while Piola-mapped DoFs are pushed forward with `J^{-T}` (covariant) or
/// `J / det J` (contravariant) on the component range reported by
/// [`FiniteElement::dof_component_offset`] and
/// [`FiniteElement::dof_component_count`]. Mixed elements such as a
/// [`FESystem`](crate::fe::FESystem) combining Lagrange and Piola blocks are
/// therefore supported. Piola mappings require `SPACEDIM == DIM` and `DIM`
/// block components.
pub struct FEValues<'a, const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    mapping: &'a dyn Mapping<DIM, SPACEDIM, T>,
    quadrature: &'a Quadrature<DIM, T>,
    flags: UpdateFlags,
    n_q_points: usize,
    n_dofs: usize,
    n_components: usize,
    dof_kinds: Vec<MappingKind>,
    dof_offsets: Vec<usize>,
    dof_counts: Vec<usize>,
    any_piola: bool,
    any_contravariant: bool,
    ref_values: Vec<T>,
    phys_values: Vec<T>,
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
        if mapping.reference_cell() != fe.reference_cell() {
            return Err(error(
                "mapping and finite element disagree on the reference cell",
            ));
        }
        let metadata = mapping_metadata::<DIM, SPACEDIM, T>(fe)?;

        let total_entries = n_q_points
            .checked_mul(n_dofs)
            .and_then(|v| v.checked_mul(n_components))
            .ok_or_else(|| error("FEValues buffer size overflow"))?;

        let mut ref_values = Vec::new();
        let mut phys_values = Vec::new();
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
            if metadata.any_piola {
                phys_values.resize(total_entries, T::zero());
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
            dof_kinds: metadata.kinds,
            dof_offsets: metadata.offsets,
            dof_counts: metadata.counts,
            any_piola: metadata.any_piola,
            any_contravariant: metadata.any_contravariant,
            ref_values,
            phys_values,
            ref_grads,
            shape_grads,
            jxw,
            quadrature_points,
            initialized: false,
        })
    }

    /// Reinitialize mapped quantities (`QUAD_POINTS`, `JXW`, `GRADIENTS`, and
    /// Piola-mapped `VALUES`) on `cell`. Embedded cells reject `GRADIENTS` because
    /// physical gradients need a square Jacobian; their `JxW` is
    /// `sqrt(det(J^T J)) * w_q` instead of `det(J) * w_q`.
    pub fn reinit(&mut self, cell: &CellGeometry<DIM, SPACEDIM, T>) -> Result<()> {
        let need_quad = self.flags.contains(UpdateFlags::QUAD_POINTS);
        let need_jxw = self.flags.contains(UpdateFlags::JXW);
        let need_grads = self.flags.contains(UpdateFlags::GRADIENTS);
        let need_piola_values = self.flags.contains(UpdateFlags::VALUES) && self.any_piola;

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

        if need_jxw || need_grads || need_piola_values {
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
                    let jacobian = if self.any_contravariant && (need_grads || need_piola_values) {
                        Some(
                            self.mapping
                                .jacobian(cell, xi)?
                                .to_square_as::<DIM>()
                                .ok_or_else(|| error("Piola mappings require SPACEDIM == DIM"))?,
                        )
                    } else {
                        None
                    };
                    if need_grads || need_piola_values {
                        push_forward_dofs(
                            &self.dof_kinds,
                            &self.dof_offsets,
                            &self.dof_counts,
                            self.n_dofs,
                            self.n_components,
                            q,
                            det,
                            &inv,
                            jacobian.as_ref(),
                            need_grads,
                            need_piola_values,
                            &self.ref_values,
                            &self.ref_grads,
                            &mut self.phys_values,
                            &mut self.shape_grads,
                        )?;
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
    ///
    /// # Panics
    ///
    /// Panics when the local DoF, component, or quadrature index is out of
    /// range; [`Self::try_shape_value_component`] reports the same failures as
    /// errors instead.
    #[inline]
    fn entry_index(&self, i: usize, comp: usize, q: usize) -> usize {
        checked_entry_index(i, comp, q, self.n_dofs, self.n_components, self.n_q_points)
            .unwrap_or_else(|message| panic!("{message}"))
    }

    /// Fallible flat index into `ref_values` / `shape_grads`.
    #[inline]
    fn try_entry_index(&self, i: usize, comp: usize, q: usize) -> Result<usize> {
        checked_entry_index(i, comp, q, self.n_dofs, self.n_components, self.n_q_points)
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

    /// Update flags this evaluator was constructed with.
    pub fn flags(&self) -> UpdateFlags {
        self.flags
    }

    /// Whether shape values were requested ([`UpdateFlags::VALUES`]).
    pub fn has_values(&self) -> bool {
        self.flags.contains(UpdateFlags::VALUES)
    }

    /// Whether physical gradients were requested ([`UpdateFlags::GRADIENTS`]).
    pub fn has_gradients(&self) -> bool {
        self.flags.contains(UpdateFlags::GRADIENTS)
    }

    /// Whether mapped quadrature weights were requested ([`UpdateFlags::JXW`]).
    pub fn has_jxw(&self) -> bool {
        self.flags.contains(UpdateFlags::JXW)
    }

    /// Whether physical quadrature points were requested
    /// ([`UpdateFlags::QUAD_POINTS`]).
    pub fn has_quadrature_points(&self) -> bool {
        self.flags.contains(UpdateFlags::QUAD_POINTS)
    }

    /// Check that every flag in `required` was requested at construction.
    ///
    /// Returns an error naming the missing flags, e.g.
    /// `missing update flags: GRADIENTS | JXW`. This checks the requested flag
    /// set only: [`UpdateFlags::NORMALS`] is accepted for compatibility on the
    /// cell view but never produces normals, which belong to
    /// [`FEFaceValues`](crate::fe_values::FEFaceValues).
    pub fn validate(&self, required: UpdateFlags) -> Result<()> {
        validate_flags(self.flags, required)
    }

    /// Mapped quadrature weight `det(J(xi_q)) * w_q` for square cells, or
    /// `sqrt(det(J^T J)) * w_q` for embedded cells, at quadrature point `q`.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::JXW`] was not enabled, before
    /// [`Self::reinit`], or when `q` is out of range. [`Self::try_jxw`] reports
    /// the same failures as errors instead.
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

    /// Fallible variant of [`Self::jxw`].
    ///
    /// Returns an error when [`UpdateFlags::JXW`] was not enabled, before
    /// [`Self::reinit`], or when `q` is out of range.
    pub fn try_jxw(&self, q: usize) -> Result<T> {
        self.validate(UpdateFlags::JXW)?;
        if !self.initialized {
            return Err(error("FEValues::reinit must be called before jxw()"));
        }
        self.jxw.get(q).copied().ok_or_else(|| {
            error(&format!(
                "quadrature index {q} out of bounds ({})",
                self.n_q_points
            ))
        })
    }

    /// Physical coordinates of quadrature point `q` on the current cell, in
    /// ambient (`SPACEDIM`-dimensional) coordinates.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::QUAD_POINTS`] was not enabled, before
    /// [`Self::reinit`], or when `q` is out of range. [`Self::try_quadrature_point`]
    /// reports the same failures as errors instead.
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

    /// Fallible variant of [`Self::quadrature_point`].
    ///
    /// Returns an error when [`UpdateFlags::QUAD_POINTS`] was not enabled,
    /// before [`Self::reinit`], or when `q` is out of range.
    pub fn try_quadrature_point(&self, q: usize) -> Result<Point<SPACEDIM, T>> {
        self.validate(UpdateFlags::QUAD_POINTS)?;
        if !self.initialized {
            return Err(error(
                "FEValues::reinit must be called before quadrature_point()",
            ));
        }
        self.quadrature_points.get(q).copied().ok_or_else(|| {
            error(&format!(
                "quadrature index {q} out of bounds ({})",
                self.n_q_points
            ))
        })
    }

    /// Value of component `comp` of local shape function `i` at quadrature point `q`.
    ///
    /// For Piola-mapped DoFs the value is the physical push-forward and
    /// [`Self::reinit`] must have been called on the current cell.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::VALUES`] was not enabled, when `i`, `comp`,
    /// or `q` is out of range, or before [`Self::reinit`] for Piola-mapped DoFs.
    /// [`Self::try_shape_value_component`] reports the same failures as errors
    /// instead.
    pub fn shape_value_component(&self, i: usize, comp: usize, q: usize) -> T {
        assert!(
            self.flags.contains(UpdateFlags::VALUES),
            "UpdateFlags::VALUES was not enabled"
        );
        let idx = self.entry_index(i, comp, q);
        if self.dof_kinds[i] != MappingKind::Lagrange {
            assert!(
                self.initialized,
                "FEValues::reinit must be called before accessing Piola-mapped values"
            );
            self.phys_values[idx]
        } else {
            self.ref_values[idx]
        }
    }

    /// Fallible variant of [`Self::shape_value_component`].
    ///
    /// Returns an error when [`UpdateFlags::VALUES`] was not enabled, when `i`,
    /// `comp`, or `q` is out of range, or before [`Self::reinit`] for
    /// Piola-mapped DoFs.
    pub fn try_shape_value_component(&self, i: usize, comp: usize, q: usize) -> Result<T> {
        self.validate(UpdateFlags::VALUES)?;
        let idx = self.try_entry_index(i, comp, q)?;
        if self.dof_kinds[i] != MappingKind::Lagrange {
            if !self.initialized {
                return Err(error(
                    "FEValues::reinit must be called before accessing Piola-mapped values",
                ));
            }
            Ok(self.phys_values[idx])
        } else {
            Ok(self.ref_values[idx])
        }
    }

    /// Physical gradient of component `comp` of local shape function `i` at quadrature point `q`.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::GRADIENTS`] was not enabled, before
    /// [`Self::reinit`], or when `i`, `comp`, or `q` is out of range.
    /// [`Self::try_shape_grad_component`] reports the same failures as errors
    /// instead.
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

    /// Fallible variant of [`Self::shape_grad_component`].
    ///
    /// Returns an error when [`UpdateFlags::GRADIENTS`] was not enabled,
    /// before [`Self::reinit`], or when `i`, `comp`, or `q` is out of range.
    pub fn try_shape_grad_component(
        &self,
        i: usize,
        comp: usize,
        q: usize,
    ) -> Result<Tensor1<DIM, T>> {
        self.validate(UpdateFlags::GRADIENTS)?;
        if !self.initialized {
            return Err(error(
                "FEValues::reinit must be called before accessing gradients",
            ));
        }
        let idx = self.try_entry_index(i, comp, q)?;
        Ok(self.shape_grads[idx])
    }

    /// Value of component `0` of local shape function `i` at quadrature point `q`.
    ///
    /// # Panics
    ///
    /// See [`Self::shape_value_component`]; use [`Self::try_shape_value`] for
    /// the fallible variant.
    pub fn shape_value(&self, i: usize, q: usize) -> T {
        self.shape_value_component(i, 0, q)
    }

    /// Fallible variant of [`Self::shape_value`].
    pub fn try_shape_value(&self, i: usize, q: usize) -> Result<T> {
        self.try_shape_value_component(i, 0, q)
    }

    /// Physical gradient of component `0` of local shape function `i` at quadrature point `q`.
    ///
    /// # Panics
    ///
    /// See [`Self::shape_grad_component`]; use [`Self::try_shape_grad`] for the
    /// fallible variant.
    pub fn shape_grad(&self, i: usize, q: usize) -> Tensor1<DIM, T> {
        self.shape_grad_component(i, 0, q)
    }

    /// Fallible variant of [`Self::shape_grad`].
    pub fn try_shape_grad(&self, i: usize, q: usize) -> Result<Tensor1<DIM, T>> {
        self.try_shape_grad_component(i, 0, q)
    }

    /// Create a typed scalar view over solution component `comp`.
    ///
    /// # Panics
    ///
    /// Panics when `comp` is outside the element's component range. Use
    /// [`Self::try_scalar`] for the fallible variant.
    pub fn scalar(&self, comp: usize) -> ScalarExtractor<'_, DIM, SPACEDIM, T> {
        assert!(
            comp < self.n_components,
            "scalar component {comp} out of bounds ({})",
            self.n_components
        );
        ScalarExtractor { values: self, comp }
    }

    /// Fallible variant of [`Self::scalar`].
    ///
    /// Returns an error when `comp` is outside the element's component range.
    pub fn try_scalar(&self, comp: usize) -> Result<ScalarExtractor<'_, DIM, SPACEDIM, T>> {
        if comp >= self.n_components {
            return Err(error(&format!(
                "scalar component {comp} out of bounds ({})",
                self.n_components
            )));
        }
        Ok(ScalarExtractor { values: self, comp })
    }

    /// Create a typed `DIM`-component vector view over components `first_comp..first_comp + DIM`.
    ///
    /// # Panics
    ///
    /// Panics when the component range overflows or lies outside the element's
    /// components. Use [`Self::try_vector`] for the fallible variant.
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
            values: self,
            first_comp,
        }
    }

    /// Fallible variant of [`Self::vector`].
    ///
    /// Returns an error when the component range overflows or lies outside the
    /// element's components.
    pub fn try_vector(&self, first_comp: usize) -> Result<VectorExtractor<'_, DIM, SPACEDIM, T>> {
        let end = first_comp
            .checked_add(DIM)
            .ok_or_else(|| error("vector component range overflow"))?;
        if end > self.n_components {
            return Err(error(&format!(
                "vector component range {first_comp}..{end} out of bounds ({})",
                self.n_components
            )));
        }
        Ok(VectorExtractor {
            values: self,
            first_comp,
        })
    }
}

/// Internal abstraction over cell and face evaluators used by the extractor views.
pub(crate) trait ValuesAccess<const DIM: usize, const SPACEDIM: usize, T> {
    /// Value of component `comp` of local shape function `i` at point `q`.
    fn shape_value_component(&self, i: usize, comp: usize, q: usize) -> T;

    /// Physical gradient of component `comp` of local shape function `i` at point `q`.
    fn shape_grad_component(&self, i: usize, comp: usize, q: usize) -> Tensor1<DIM, T>;

    /// Fallible variant of [`Self::shape_value_component`].
    fn try_shape_value_component(&self, i: usize, comp: usize, q: usize) -> Result<T>;

    /// Fallible variant of [`Self::shape_grad_component`].
    fn try_shape_grad_component(&self, i: usize, comp: usize, q: usize) -> Result<Tensor1<DIM, T>>;
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> ValuesAccess<DIM, SPACEDIM, T>
    for FEValues<'_, DIM, SPACEDIM, T>
{
    fn shape_value_component(&self, i: usize, comp: usize, q: usize) -> T {
        FEValues::shape_value_component(self, i, comp, q)
    }

    fn shape_grad_component(&self, i: usize, comp: usize, q: usize) -> Tensor1<DIM, T> {
        FEValues::shape_grad_component(self, i, comp, q)
    }

    fn try_shape_value_component(&self, i: usize, comp: usize, q: usize) -> Result<T> {
        FEValues::try_shape_value_component(self, i, comp, q)
    }

    fn try_shape_grad_component(&self, i: usize, comp: usize, q: usize) -> Result<Tensor1<DIM, T>> {
        FEValues::try_shape_grad_component(self, i, comp, q)
    }
}

/// Typed view extracting a single scalar component from [`FEValues`] or
/// [`FEFaceValues`](crate::fe_values::FEFaceValues).
#[derive(Copy, Clone)]
pub struct ScalarExtractor<'a, const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    values: &'a dyn ValuesAccess<DIM, SPACEDIM, T>,
    comp: usize,
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T: Scalar> ScalarExtractor<'a, DIM, SPACEDIM, T> {
    /// Construct a scalar view over component `comp`.
    pub(crate) fn new(values: &'a dyn ValuesAccess<DIM, SPACEDIM, T>, comp: usize) -> Self {
        Self { values, comp }
    }

    /// Scalar shape value `phi_i[comp](x_q)`.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::VALUES`] was not enabled or an index is out
    /// of range; use [`Self::try_value`] instead.
    pub fn value(&self, i: usize, q: usize) -> T {
        self.values.shape_value_component(i, self.comp, q)
    }

    /// Fallible variant of [`Self::value`].
    pub fn try_value(&self, i: usize, q: usize) -> Result<T> {
        self.values.try_shape_value_component(i, self.comp, q)
    }

    /// Physical gradient `\nabla phi_i[comp](x_q)`.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::GRADIENTS`] was not enabled, before
    /// reinit, or when an index is out of range; use [`Self::try_gradient`]
    /// instead.
    pub fn gradient(&self, i: usize, q: usize) -> Tensor1<DIM, T> {
        self.values.shape_grad_component(i, self.comp, q)
    }

    /// Fallible variant of [`Self::gradient`].
    pub fn try_gradient(&self, i: usize, q: usize) -> Result<Tensor1<DIM, T>> {
        self.values.try_shape_grad_component(i, self.comp, q)
    }
}

/// Typed view extracting a `DIM`-component vector field `first_comp..first_comp + DIM`
/// from [`FEValues`] or [`FEFaceValues`](crate::fe_values::FEFaceValues).
#[derive(Copy, Clone)]
pub struct VectorExtractor<'a, const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    values: &'a dyn ValuesAccess<DIM, SPACEDIM, T>,
    first_comp: usize,
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T: Scalar> VectorExtractor<'a, DIM, SPACEDIM, T> {
    /// Construct a vector view over components `first_comp..first_comp + DIM`.
    pub(crate) fn new(values: &'a dyn ValuesAccess<DIM, SPACEDIM, T>, first_comp: usize) -> Self {
        Self { values, first_comp }
    }

    /// Vector shape value `phi_i(x_q)` in `R^DIM`.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::VALUES`] was not enabled or an index is out
    /// of range; use [`Self::try_value`] instead.
    pub fn value(&self, i: usize, q: usize) -> Tensor1<DIM, T> {
        let mut out = [T::zero(); DIM];
        for (d, slot) in out.iter_mut().enumerate() {
            *slot = self.values.shape_value_component(i, self.first_comp + d, q);
        }
        Tensor1(out)
    }

    /// Fallible variant of [`Self::value`].
    pub fn try_value(&self, i: usize, q: usize) -> Result<Tensor1<DIM, T>> {
        let mut out = [T::zero(); DIM];
        for (d, slot) in out.iter_mut().enumerate() {
            *slot = self
                .values
                .try_shape_value_component(i, self.first_comp + d, q)?;
        }
        Ok(Tensor1(out))
    }

    /// Physical vector gradient `(\nabla phi_i)_{row, col} = d (phi_i)_{first_comp + row} / d x_{col}`.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::GRADIENTS`] was not enabled, before
    /// reinit, or when an index is out of range; use [`Self::try_gradient`]
    /// instead.
    pub fn gradient(&self, i: usize, q: usize) -> Tensor2<DIM, T> {
        let mut rows = [[T::zero(); DIM]; DIM];
        for (d, row) in rows.iter_mut().enumerate() {
            *row = self
                .values
                .shape_grad_component(i, self.first_comp + d, q)
                .0;
        }
        Tensor2(rows)
    }

    /// Fallible variant of [`Self::gradient`].
    pub fn try_gradient(&self, i: usize, q: usize) -> Result<Tensor2<DIM, T>> {
        let mut rows = [[T::zero(); DIM]; DIM];
        for (d, row) in rows.iter_mut().enumerate() {
            *row = self
                .values
                .try_shape_grad_component(i, self.first_comp + d, q)?
                .0;
        }
        Ok(Tensor2(rows))
    }

    /// Symmetric gradient `0.5 * (\nabla phi_i + (\nabla phi_i)^T)`.
    ///
    /// # Panics
    ///
    /// See [`Self::gradient`]; use [`Self::try_symmetric_gradient`] instead.
    pub fn symmetric_gradient(&self, i: usize, q: usize) -> SymmetricTensor2<DIM, T> {
        self.gradient(i, q).symmetrize()
    }

    /// Fallible variant of [`Self::symmetric_gradient`].
    pub fn try_symmetric_gradient(&self, i: usize, q: usize) -> Result<SymmetricTensor2<DIM, T>> {
        Ok(self.try_gradient(i, q)?.symmetrize())
    }

    /// Physical divergence `trace(\nabla phi_i)`.
    ///
    /// # Panics
    ///
    /// See [`Self::gradient`]; use [`Self::try_divergence`] instead.
    pub fn divergence(&self, i: usize, q: usize) -> T {
        self.gradient(i, q).trace()
    }

    /// Fallible variant of [`Self::divergence`].
    pub fn try_divergence(&self, i: usize, q: usize) -> Result<T> {
        Ok(self.try_gradient(i, q)?.trace())
    }

    /// Curl of the vector shape function `i` at quadrature point `q`.
    ///
    /// Writing `G[r][c] = d (phi_i)_{first_comp + r} / d x_c` for the physical
    /// gradient rows returned by [`Self::gradient`], the result is
    /// `curl(u) = (G[2][1] - G[1][2], G[0][2] - G[2][0], G[1][0] - G[0][1])`
    /// in 3D.
    ///
    /// # 2D convention
    ///
    /// In two dimensions the curl of a vector field is the scalar
    /// `curl(u) = G[1][0] - G[0][1] = du_1/dx_0 - du_0/dx_1`. It is returned in
    /// component 0 of the result, and component 1 is exactly zero. This matches
    /// the convention `curl(u) = du_2/dx - du_1/dy` used by deal.II's
    /// `FEValuesViews::Vector::curl` and makes the curl of a 2D `H(curl)` field
    /// an `L2` quantity.
    ///
    /// # Piola mapping
    ///
    /// The curl is assembled from the already mapped physical gradient rows, so
    /// it is exact on affine cells for every mapping kind. With `J = dx/dxi`,
    /// `d = det J`:
    ///
    /// - covariant Piola (`H(curl)`), `v = J^{-T} v_hat`:
    ///   `curl_x v = J curl_hat v_hat / d` in 3D and
    ///   `curl_x v = curl_hat v_hat / d` in 2D. The curl only sees the
    ///   antisymmetric part of the gradient, so this identity holds for any
    ///   smooth mapping, not only affine ones;
    /// - contravariant Piola (`H(div)`), `v = J v_hat / d`:
    ///   `div_x v = div_hat v_hat / d` exactly (the trace identity), while
    ///   `curl_x v = curl(J grad_hat v_hat J^{-1} / d)` is affine-exact;
    /// - Lagrange: each component gradient transforms with `J^{-T}`, which is
    ///   exact for any mapping.
    ///
    /// # Panics
    ///
    /// Panics unless `DIM` is 2 or 3, when `UpdateFlags::GRADIENTS` was not
    /// enabled, or before [`FEValues::reinit`](crate::fe_values::FEValues::reinit)
    /// (also on [`FEFaceValues`](crate::fe_values::FEFaceValues), which shares
    /// this view).
    pub fn curl(&self, i: usize, q: usize) -> Tensor1<DIM, T> {
        assert!(
            DIM == 2 || DIM == 3,
            "curl requires DIM = 2 or 3 (got {DIM})"
        );
        let mut rows = [Tensor1::<DIM, T>::zero(); DIM];
        for (r, row) in rows.iter_mut().enumerate() {
            *row = self.values.shape_grad_component(i, self.first_comp + r, q);
        }
        let mut curl = Tensor1::<DIM, T>::zero();
        if DIM == 2 {
            curl.0[0] = rows[1].0[0] - rows[0].0[1];
        } else {
            curl.0[0] = rows[2].0[1] - rows[1].0[2];
            curl.0[1] = rows[0].0[2] - rows[2].0[0];
            curl.0[2] = rows[1].0[0] - rows[0].0[1];
        }
        curl
    }

    /// Fallible variant of [`Self::curl`].
    ///
    /// Returns an error when `DIM` is not 2 or 3, when
    /// [`UpdateFlags::GRADIENTS`] was not enabled, before reinit, or when an
    /// index is out of range.
    pub fn try_curl(&self, i: usize, q: usize) -> Result<Tensor1<DIM, T>> {
        if DIM != 2 && DIM != 3 {
            return Err(error(&format!("curl requires DIM = 2 or 3 (got {DIM})")));
        }
        let mut rows = [Tensor1::<DIM, T>::zero(); DIM];
        for (r, row) in rows.iter_mut().enumerate() {
            *row = self
                .values
                .try_shape_grad_component(i, self.first_comp + r, q)?;
        }
        let mut curl = Tensor1::<DIM, T>::zero();
        if DIM == 2 {
            curl.0[0] = rows[1].0[0] - rows[0].0[1];
        } else {
            curl.0[0] = rows[2].0[1] - rows[1].0[2];
            curl.0[1] = rows[0].0[2] - rows[2].0[0];
            curl.0[2] = rows[1].0[0] - rows[0].0[1];
        }
        Ok(curl)
    }
}
