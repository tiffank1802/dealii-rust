#![forbid(unsafe_code)]

//! Face evaluation on the reference hypercube: [`FaceQuadrature`] and
//! [`FEFaceValues`].
//!
//! A codimension-1 face of `[0, 1]^DIM` is selected by a local face index
//! `2 * axis + side`, where `side = 0` is the lower face (`xi[axis] = 0`) and
//! `side = 1` the upper face (`xi[axis] = 1`). Face quadrature points are given
//! in intrinsic `(DIM - 1)`-dimensional coordinates and lifted onto the selected
//! face during [`FEFaceValues::reinit`].
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.

use crate::base::{Point, Scalar, Tensor1, gauss_legendre_1d};
use crate::fe::{FiniteElement, MappingKind, ReferenceCell};
use crate::fe_values::extractors::{
    ValuesAccess, checked_entry_index, mapping_metadata, push_forward_dofs, validate_flags,
};
use crate::fe_values::{ScalarExtractor, UpdateFlags, VectorExtractor};
use crate::grid::CellGeometry;
use crate::mapping::Mapping;
use crate::{Result, error};

/// Quadrature rule on a `(DIM - 1)`-dimensional reference face of `[0, 1]^DIM`.
///
/// Points are stored in `DIM` coordinates for uniformity with
/// [`Quadrature`](crate::base::Quadrature): the first `DIM - 1` entries hold the
/// intrinsic face coordinates in ascending axis order and the last entry is
/// ignored. [`FEFaceValues`] inserts the intrinsic coordinates around the fixed
/// normal axis when a face is evaluated.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceQuadrature<const DIM: usize, T = f64> {
    points: Vec<Point<DIM, T>>,
    weights: Vec<T>,
}

impl<const DIM: usize, T: Scalar> FaceQuadrature<DIM, T> {
    /// Construct a face quadrature rule after validating non-emptiness,
    /// matching lengths, and finiteness of all coordinates and weights.
    pub fn new(points: Vec<Point<DIM, T>>, weights: Vec<T>) -> Result<Self> {
        if points.is_empty() {
            return Err(error("face quadrature rule must not be empty"));
        }
        if points.len() != weights.len() {
            return Err(error("face quadrature points and weights length mismatch"));
        }
        if points.iter().any(|p| p.0.iter().any(|c| !T::is_finite(*c))) {
            return Err(error("face quadrature point coordinates must be finite"));
        }
        if weights.iter().any(|w| !T::is_finite(*w)) {
            return Err(error("face quadrature weights must be finite"));
        }
        Ok(Self { points, weights })
    }

    /// Number of quadrature points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the quadrature rule contains no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Slice of all quadrature points.
    pub fn points(&self) -> &[Point<DIM, T>] {
        &self.points
    }

    /// Slice of all quadrature weights.
    pub fn weights(&self) -> &[T] {
        &self.weights
    }

    /// Quadrature point at index `q`.
    pub fn point(&self, q: usize) -> Point<DIM, T> {
        self.points[q]
    }

    /// Quadrature weight at index `q`.
    pub fn weight(&self, q: usize) -> T {
        self.weights[q]
    }

    /// Build a tensor-product Gauss-Legendre rule on the
    /// `(DIM - 1)`-dimensional reference face with `n_1d` points per intrinsic
    /// axis, exact for polynomials of intrinsic degree `<= 2*n_1d - 1`.
    pub fn gauss_legendre(n_1d: usize) -> Result<Self> {
        let rule_1d = gauss_legendre_1d(n_1d)?;
        let n = rule_1d.len();
        let face_dim = DIM.saturating_sub(1);
        let exponent = u32::try_from(face_dim)
            .map_err(|_| error("face dimension exceeds the supported range"))?;
        let total = n
            .checked_pow(exponent)
            .ok_or_else(|| error("face quadrature point count overflow"))?;
        let mut points = Vec::with_capacity(total);
        let mut weights = Vec::with_capacity(total);
        for linear in 0..total {
            let mut coords = [T::zero(); DIM];
            let mut weight = T::one();
            let mut rem = linear;
            for coord in coords.iter_mut().take(face_dim) {
                let i = rem % n;
                rem /= n;
                *coord = T::from_f64(rule_1d[i].point);
                weight *= T::from_f64(rule_1d[i].weight);
            }
            points.push(Point(coords));
            weights.push(weight);
        }
        Self::new(points, weights)
    }
}

/// Widen a `DIM`-vector to `SPACEDIM` coordinates; only used when both are equal.
fn widen<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    vector: Tensor1<DIM, T>,
) -> Tensor1<SPACEDIM, T> {
    debug_assert_eq!(DIM, SPACEDIM);
    let mut out = Tensor1::zero();
    for (slot, &value) in out.0.iter_mut().zip(vector.0.iter()) {
        *slot = value;
    }
    out
}

/// Insert the intrinsic face coordinates of `point` around the fixed normal
/// `axis` (`side = 0` lowers the coordinate to zero, `side = 1` raises it to one).
fn lift_face_point<const DIM: usize, T: Scalar>(
    point: Point<DIM, T>,
    axis: usize,
    side: usize,
) -> Point<DIM, T> {
    let mut xi = [T::zero(); DIM];
    let mut intrinsic = 0;
    for d in 0..DIM {
        if d == axis {
            xi[d] = if side == 0 { T::zero() } else { T::one() };
        } else {
            xi[d] = point.0[intrinsic];
            intrinsic += 1;
        }
    }
    Point(xi)
}

/// Evaluates finite-element shape functions, mapped gradients, quadrature
/// points, `JxW` weights, and outward unit normals on codimension-1 faces of
/// `DIM`-dimensional cells with scalar `T` (`f64` by default).
///
/// The element is evaluated at the lifted face quadrature points with the same
/// per-DoF mapping rules as [`FEValues`](crate::fe_values::FEValues), so mixed
/// Lagrange/Piola systems are supported. Face `JxW` is the physical surface
/// measure element: `det(J) * |J^{-T} n_hat| * w_q` for non-embedded cells and
/// `sqrt(det(J^T J) * (G^{-1})_{axis,axis}) * w_q` for embedded cells, where
/// `G = J^T J`. Outward normals require `SPACEDIM == DIM`; physical gradients
/// require a square Jacobian as well.
pub struct FEFaceValues<'a, const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    mapping: &'a dyn Mapping<DIM, SPACEDIM, T>,
    fe: &'a dyn FiniteElement<DIM, T>,
    quadrature: &'a FaceQuadrature<DIM, T>,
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
    normals: Vec<Tensor1<SPACEDIM, T>>,
    quadrature_points: Vec<Point<SPACEDIM, T>>,
    initialized: bool,
}

impl<'a, const DIM: usize, const SPACEDIM: usize, T: Scalar> FEFaceValues<'a, DIM, SPACEDIM, T> {
    /// Construct a [`FEFaceValues`] evaluator for the face rule `quadrature`.
    ///
    /// The rule is shared by every face: intrinsic coordinates are re-lifted at
    /// each [`Self::reinit`] call, so the same rule can be used on both sides of
    /// an interior face.
    pub fn new(
        mapping: &'a dyn Mapping<DIM, SPACEDIM, T>,
        fe: &'a dyn FiniteElement<DIM, T>,
        quadrature: &'a FaceQuadrature<DIM, T>,
        flags: UpdateFlags,
    ) -> Result<Self> {
        let n_q_points = quadrature.len();
        if n_q_points == 0 {
            return Err(error("face quadrature rule must not be empty"));
        }
        let n_dofs = fe.n_dofs_per_cell();
        if n_dofs == 0 {
            return Err(error("finite element has no degrees of freedom"));
        }
        let n_components = fe.n_components();
        if n_components == 0 {
            return Err(error("finite element has zero components"));
        }
        if mapping.reference_cell() != ReferenceCell::Hypercube
            || fe.reference_cell() != ReferenceCell::Hypercube
        {
            return Err(error("FEFaceValues requires the hypercube reference cell"));
        }
        let metadata = mapping_metadata::<DIM, SPACEDIM, T>(fe)?;
        if flags.contains(UpdateFlags::NORMALS) && SPACEDIM != DIM {
            return Err(error("outward normals require SPACEDIM == DIM"));
        }

        let total_entries = n_q_points
            .checked_mul(n_dofs)
            .and_then(|v| v.checked_mul(n_components))
            .ok_or_else(|| error("FEFaceValues buffer size overflow"))?;

        let ref_values = if flags.contains(UpdateFlags::VALUES) {
            vec![T::zero(); total_entries]
        } else {
            Vec::new()
        };
        let phys_values = if flags.contains(UpdateFlags::VALUES) && metadata.any_piola {
            vec![T::zero(); total_entries]
        } else {
            Vec::new()
        };
        let ref_grads = if flags.contains(UpdateFlags::GRADIENTS) {
            vec![Tensor1::zero(); total_entries]
        } else {
            Vec::new()
        };
        let shape_grads = if flags.contains(UpdateFlags::GRADIENTS) {
            vec![Tensor1::zero(); total_entries]
        } else {
            Vec::new()
        };
        let jxw = if flags.contains(UpdateFlags::JXW) {
            vec![T::zero(); n_q_points]
        } else {
            Vec::new()
        };
        let normals = if flags.contains(UpdateFlags::NORMALS) {
            vec![Tensor1::zero(); n_q_points]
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
            fe,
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
            normals,
            quadrature_points,
            initialized: false,
        })
    }

    /// Reinitialize all requested quantities on local face `local_face`
    /// (`2 * axis + side`) of `cell`.
    ///
    /// The same face rule can be reused for both cells adjacent to an interior
    /// face; each side lifts the intrinsic coordinates onto its own reference
    /// face and produces its own outward normal.
    pub fn reinit(
        &mut self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        local_face: usize,
    ) -> Result<()> {
        let n_faces = DIM
            .checked_mul(2)
            .ok_or_else(|| error("face count overflow"))?;
        if local_face >= n_faces {
            return Err(error("local face index out of bounds"));
        }
        let axis = local_face / 2;
        let side = local_face % 2;

        let need_quad = self.flags.contains(UpdateFlags::QUAD_POINTS);
        let need_values = self.flags.contains(UpdateFlags::VALUES);
        let need_jxw = self.flags.contains(UpdateFlags::JXW);
        let need_grads = self.flags.contains(UpdateFlags::GRADIENTS);
        let need_normals = self.flags.contains(UpdateFlags::NORMALS);
        let need_piola_values = need_values && self.any_piola;

        if need_grads && SPACEDIM != DIM {
            return Err(error(
                "UpdateFlags::GRADIENTS requires SPACEDIM == DIM; embedded cells support VALUES and JXW only",
            ));
        }
        if need_normals && SPACEDIM != DIM {
            return Err(error("UpdateFlags::NORMALS requires SPACEDIM == DIM"));
        }

        let mut normal_hat = Tensor1::<DIM, T>::zero();
        normal_hat.0[axis] = if side == 0 { -T::one() } else { T::one() };

        for q in 0..self.n_q_points {
            let xi = lift_face_point(self.quadrature.point(q), axis, side);

            if need_quad {
                self.quadrature_points[q] = self.mapping.transform_unit_to_real(cell, xi)?;
            }

            if need_values || need_grads {
                let base = q * self.n_dofs * self.n_components;
                for i in 0..self.n_dofs {
                    let dof_base = base + i * self.n_components;
                    if need_values {
                        for comp in 0..self.n_components {
                            let value = self.fe.shape_value(i, comp, xi);
                            if !T::is_finite(value) {
                                return Err(error("non-finite reference shape value"));
                            }
                            self.ref_values[dof_base + comp] = value;
                        }
                    }
                    if need_grads {
                        for comp in 0..self.n_components {
                            let gradient = self.fe.shape_grad(i, comp, xi);
                            if gradient.0.iter().any(|c| !T::is_finite(*c)) {
                                return Err(error("non-finite reference shape gradient"));
                            }
                            self.ref_grads[dof_base + comp] = gradient;
                        }
                    }
                }
            }

            if need_jxw || need_normals || need_grads || need_piola_values {
                let weight = if SPACEDIM == DIM {
                    let (det, inv) = self.mapping.jacobian_det_and_inv(cell, xi)?;
                    if !T::is_finite(det) || det <= T::zero() {
                        return Err(error("Jacobian determinant must be finite and positive"));
                    }
                    let raw_normal = inv.matvec_transpose(normal_hat);
                    let normal_norm = raw_normal.norm();
                    if !T::is_finite(normal_norm) || normal_norm <= T::zero() {
                        return Err(error("degenerate face normal"));
                    }
                    if need_normals {
                        self.normals[q] =
                            widen::<DIM, SPACEDIM, T>(raw_normal.scale(T::one() / normal_norm));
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
                    det * normal_norm * self.quadrature.weight(q)
                } else {
                    let jacobian = self.mapping.jacobian(cell, xi)?;
                    let gram = jacobian.gram();
                    let gram_det = gram.determinant();
                    if !T::is_finite(gram_det) || gram_det <= T::zero() {
                        return Err(error(
                            "Jacobian Gram determinant must be finite and positive",
                        ));
                    }
                    let cofactor = gram.inverse()?.0[axis][axis];
                    if !T::is_finite(cofactor) || cofactor <= T::zero() {
                        return Err(error("degenerate face metric"));
                    }
                    (gram_det * cofactor).sqrt() * self.quadrature.weight(q)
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
    ///
    /// For a face view the set can include [`UpdateFlags::NORMALS`]; passing
    /// [`UpdateFlags::FACE_ALL`] requests every face quantity.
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

    /// Whether mapped face weights were requested ([`UpdateFlags::JXW`]).
    pub fn has_jxw(&self) -> bool {
        self.flags.contains(UpdateFlags::JXW)
    }

    /// Whether outward unit normals were requested ([`UpdateFlags::NORMALS`]).
    pub fn has_normals(&self) -> bool {
        self.flags.contains(UpdateFlags::NORMALS)
    }

    /// Whether physical quadrature points were requested
    /// ([`UpdateFlags::QUAD_POINTS`]).
    pub fn has_quadrature_points(&self) -> bool {
        self.flags.contains(UpdateFlags::QUAD_POINTS)
    }

    /// Check that every flag in `required` was requested at construction.
    ///
    /// Returns an error naming the missing flags, e.g.
    /// `missing update flags: NORMALS | JXW`.
    pub fn validate(&self, required: UpdateFlags) -> Result<()> {
        validate_flags(self.flags, required)
    }

    /// Physical face measure element (`JxW`) at quadrature point `q`.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::JXW`] was not enabled, before [`Self::reinit`],
    /// or when `q` is out of range. [`Self::try_jxw`] reports the same failures
    /// as errors instead.
    pub fn jxw(&self, q: usize) -> T {
        assert!(
            self.flags.contains(UpdateFlags::JXW),
            "UpdateFlags::JXW was not enabled"
        );
        assert!(
            self.initialized,
            "FEFaceValues::reinit must be called before jxw()"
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
            return Err(error("FEFaceValues::reinit must be called before jxw()"));
        }
        self.jxw.get(q).copied().ok_or_else(|| {
            error(&format!(
                "quadrature index {q} out of bounds ({})",
                self.n_q_points
            ))
        })
    }

    /// Outward unit normal at quadrature point `q` in ambient coordinates.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::NORMALS`] was not enabled, before
    /// [`Self::reinit`], or when `q` is out of range. [`Self::try_normal`]
    /// reports the same failures as errors instead.
    pub fn normal(&self, q: usize) -> Tensor1<SPACEDIM, T> {
        assert!(
            self.flags.contains(UpdateFlags::NORMALS),
            "UpdateFlags::NORMALS was not enabled"
        );
        assert!(
            self.initialized,
            "FEFaceValues::reinit must be called before normal()"
        );
        self.normals[q]
    }

    /// Fallible variant of [`Self::normal`].
    ///
    /// Returns an error when [`UpdateFlags::NORMALS`] was not enabled, before
    /// [`Self::reinit`], or when `q` is out of range.
    pub fn try_normal(&self, q: usize) -> Result<Tensor1<SPACEDIM, T>> {
        self.validate(UpdateFlags::NORMALS)?;
        if !self.initialized {
            return Err(error("FEFaceValues::reinit must be called before normal()"));
        }
        self.normals.get(q).copied().ok_or_else(|| {
            error(&format!(
                "quadrature index {q} out of bounds ({})",
                self.n_q_points
            ))
        })
    }

    /// Physical coordinates of quadrature point `q` on the current face.
    ///
    /// # Panics
    ///
    /// Panics when [`UpdateFlags::QUAD_POINTS`] was not enabled, before
    /// [`Self::reinit`], or when `q` is out of range.
    /// [`Self::try_quadrature_point`] reports the same failures as errors
    /// instead.
    pub fn quadrature_point(&self, q: usize) -> Point<SPACEDIM, T> {
        assert!(
            self.flags.contains(UpdateFlags::QUAD_POINTS),
            "UpdateFlags::QUAD_POINTS was not enabled"
        );
        assert!(
            self.initialized,
            "FEFaceValues::reinit must be called before quadrature_point()"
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
                "FEFaceValues::reinit must be called before quadrature_point()",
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
                "FEFaceValues::reinit must be called before accessing Piola-mapped values"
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
                    "FEFaceValues::reinit must be called before accessing Piola-mapped values",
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
            "FEFaceValues::reinit must be called before accessing gradients"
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
                "FEFaceValues::reinit must be called before accessing gradients",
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

    /// Create a typed scalar view over solution component `comp`, or an error
    /// when `comp` is outside the element's component range.
    pub fn scalar(&self, comp: usize) -> Result<ScalarExtractor<'_, DIM, SPACEDIM, T>> {
        if comp >= self.n_components {
            return Err(error("scalar component out of bounds"));
        }
        Ok(ScalarExtractor::new(self, comp))
    }

    /// Alias for [`Self::scalar`] matching the cell view's fallible naming.
    pub fn try_scalar(&self, comp: usize) -> Result<ScalarExtractor<'_, DIM, SPACEDIM, T>> {
        self.scalar(comp)
    }

    /// Create a typed `DIM`-component vector view over components
    /// `first_comp..first_comp + DIM`, or an error when the range is outside
    /// the element's component range.
    pub fn vector(&self, first_comp: usize) -> Result<VectorExtractor<'_, DIM, SPACEDIM, T>> {
        let end = first_comp
            .checked_add(DIM)
            .ok_or_else(|| error("vector component range overflow"))?;
        if end > self.n_components {
            return Err(error("vector component range out of bounds"));
        }
        Ok(VectorExtractor::new(self, first_comp))
    }

    /// Alias for [`Self::vector`] matching the cell view's fallible naming.
    pub fn try_vector(&self, first_comp: usize) -> Result<VectorExtractor<'_, DIM, SPACEDIM, T>> {
        self.vector(first_comp)
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> ValuesAccess<DIM, SPACEDIM, T>
    for FEFaceValues<'_, DIM, SPACEDIM, T>
{
    fn shape_value_component(&self, i: usize, comp: usize, q: usize) -> T {
        FEFaceValues::shape_value_component(self, i, comp, q)
    }

    fn shape_grad_component(&self, i: usize, comp: usize, q: usize) -> Tensor1<DIM, T> {
        FEFaceValues::shape_grad_component(self, i, comp, q)
    }

    fn try_shape_value_component(&self, i: usize, comp: usize, q: usize) -> Result<T> {
        FEFaceValues::try_shape_value_component(self, i, comp, q)
    }

    fn try_shape_grad_component(&self, i: usize, comp: usize, q: usize) -> Result<Tensor1<DIM, T>> {
        FEFaceValues::try_shape_grad_component(self, i, comp, q)
    }
}
