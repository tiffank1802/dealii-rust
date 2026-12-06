#![forbid(unsafe_code)]

use crate::base::{Point, Scalar};
use crate::fe::{DofEntity, FiniteElement, MappingKind, ReferenceCell};
use crate::grid::{
    Triangulation, local_face_axis_side, local_vertex_from_upper, simplex_face_vertices,
};
use crate::lac::CooBuilder;
use crate::mapping::Mapping;
use crate::parallel::par_map_indexed;
use crate::{Result, error};
use std::collections::{BTreeSet, HashMap};

use super::constraints::AffineConstraints;

/// Conservative upper bound strictly within `i64::MIN..=i64::MAX` so scaled
/// coordinates never saturate when cast to `i64`.
const QUANTIZE_MAX_ABS: f64 = 9.0e18;

/// Tolerance used to test whether a reference support point lies on `[0, 1]^DIM`
/// and on a specific reference face.
const FACE_TOL: f64 = 1e-12;

/// Kind of topological entity that owns an orientation-aware DoF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum EntityKind {
    /// A 1D edge of the cell.
    Edge,
    /// A codimension-1 face of the cell.
    Face,
}

/// Identity of a continuous DoF for the deduplication pass.
///
/// Scalar and other Lagrange-mapped DoFs keep the historical
/// `(component, block, support point)` identity. Piola-mapped DoFs owned by an
/// edge or face are identified by the topological entity itself, because the
/// local component of a shared entity depends on the cell's reference frame
/// and must not split the global DoF when two cells order the entity
/// differently.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ContinuousKey<const SPACEDIM: usize> {
    /// Point-based identity used by scalar and vertex-owned DoFs.
    Point {
        component: usize,
        block: usize,
        point: [i64; SPACEDIM],
    },
    /// Entity-based identity used by Piola DoFs on edges and faces.
    Entity {
        block: usize,
        offset: usize,
        kind: EntityKind,
        /// Ascending global vertex ids of the entity.
        vertices: Vec<usize>,
        /// Within-entity DoF index reported by the finite element.
        index: usize,
    },
}

/// Result of the parallel support-point pass for one local DoF.
///
/// The serial dedup pass consumes these in cell/local index order, so global
/// DoF numbers and their support points keep the frozen first-seen order.
struct PreparedSupport<const SPACEDIM: usize, T: Scalar> {
    point: Point<SPACEDIM, T>,
    continuous_key: Option<ContinuousKey<SPACEDIM>>,
    component: usize,
    on_boundary: bool,
    sign: i8,
}

/// Global degree-of-freedom numbering and cell-to-DoF connectivity for a
/// `DIM`-dimensional triangulation and finite element space with scalar `T`
/// (`f64` by default). Support points live in `SPACEDIM` ambient dimensions;
/// boundary detection stays in reference (`DIM`) coordinates.
///
/// `cell_dofs` stores unsigned global indices. `cell_dof_signs` stores the
/// orientation sign of every cell-local DoF relative to the canonical
/// (ascending global vertex id) entity orientation, so that
/// `x_local = sign * x_global`. See the [`crate::dofs`] module documentation
/// for the full convention.
#[derive(Debug, Clone)]
pub struct DoFHandler<const DIM: usize, const SPACEDIM: usize = DIM, T = f64> {
    n_dofs: usize,
    n_cells: usize,
    n_components: usize,
    dofs_per_cell: usize,
    cell_dofs: Vec<usize>,
    cell_dof_signs: Vec<i8>,
    support_points: Vec<Point<SPACEDIM, T>>,
    dof_components: Vec<usize>,
    boundary_dofs: Vec<usize>,
}

/// Quantize a physical coordinate into an integer grid key, rejecting non-finite
/// or out-of-range values before casting. Quantization always happens on `f64`
/// with the scale specific to `T`, so distinct DoFs stay distinct across cells.
fn quantize_coord<T: Scalar>(coord: T) -> Result<i64> {
    let coord = coord.to_f64();
    if !coord.is_finite() {
        return Err(error("DoF support point coordinate must be finite"));
    }
    let scaled = (coord * T::quantize_scale()).round();
    if !scaled.is_finite() || !(-QUANTIZE_MAX_ABS..=QUANTIZE_MAX_ABS).contains(&scaled) {
        return Err(error(
            "DoF support point coordinate out of quantization range",
        ));
    }
    Ok(scaled as i64)
}

/// Quantize all `DIM` coordinates of a physical point into an integer key.
fn quantize_point<const DIM: usize, T: Scalar>(p: Point<DIM, T>) -> Result<[i64; DIM]> {
    let mut key = [0i64; DIM];
    for (slot, &coord) in key.iter_mut().zip(p.0.iter()) {
        *slot = quantize_coord(coord)?;
    }
    Ok(key)
}

/// Return `true` if reference point `xi` lies in the reference cell (within
/// [`FACE_TOL`]) and sits on codimension-1 face `local_face` matching
/// [`Triangulation::cell_faces`].
///
/// On a hypercube the face number is interpreted through
/// [`local_face_axis_side`](crate::grid::local_face_axis_side), the canonical
/// order of [`crate::grid`], so this module never re-encodes a separate 2D
/// convention: `axis = local_face / 2`, `target = local_face % 2` for every
/// dimension (in 2D the canonical order is `x = 0`, `x = 1`, `y = 0`, `y = 1`).
///
/// On a simplex the faces are the `DIM`-vertex subsets in lexicographic order
/// (see [`simplex_face_vertices`]): `xi` is on face `k` when it lies inside the
/// reference simplex and the barycentric coordinate of the omitted vertex
/// vanishes.
fn point_on_reference_face<const DIM: usize, T: Scalar>(
    xi: Point<DIM, T>,
    local_face: usize,
    reference_cell: ReferenceCell,
) -> bool {
    let mut coords = [0.0_f64; DIM];
    for (slot, &coord) in coords.iter_mut().zip(xi.0.iter()) {
        *slot = coord.to_f64();
    }
    if coords
        .iter()
        .any(|&c| !c.is_finite() || c < -FACE_TOL || c > 1.0 + FACE_TOL)
    {
        return false;
    }
    match reference_cell {
        ReferenceCell::Hypercube => {
            if local_face >= 2 * DIM {
                return false;
            }
            let (axis, side) = local_face_axis_side::<DIM>(local_face);
            (coords[axis] - side as f64).abs() <= FACE_TOL
        }
        ReferenceCell::Simplex => {
            let face = simplex_face_vertices(DIM, local_face);
            if face.len() != DIM {
                return false;
            }
            let sum: f64 = coords.iter().sum();
            let barycentric = |vertex: usize| {
                if vertex == 0 {
                    1.0 - sum
                } else {
                    coords[vertex - 1]
                }
            };
            if (0..=DIM).any(|vertex| barycentric(vertex) < -FACE_TOL) {
                return false;
            }
            (0..=DIM)
                .filter(|vertex| !face.contains(vertex))
                .all(|vertex| barycentric(vertex).abs() <= FACE_TOL)
        }
    }
}

/// Signed permutation of within-entity DoF indices induced by the orientation
/// change between an entity's local tensor frame and its canonical
/// ascending-vertex frame.
///
/// `entries()[local] = (canonical, coefficient)` means that the local
/// within-entity DoF `local` equals `coefficient` times the canonical DoF
/// `canonical`, i.e. `x_local = coefficient * x_canonical`. The coefficient is
/// `+1` or `-1`; the index map is a bijection.
///
/// # Moment model
///
/// Within-entity DoF `i` encodes a tensor-product multi-index `m` with axis 0
/// varying fastest: `i = Σ_j m_j * stride_j`, `m_j ∈ 0..moments[j]`,
/// `stride_j = Π_{k<j} moments[k]`. This is the lexicographic ordering used by
/// the tensor-product finite elements in [`crate::fe`]. Under an orientation
/// change local axis `j` plays canonical axis `axis_map[j]`, possibly reversed;
/// the multi-index is transported accordingly and a reversed axis contributes
/// `(-1)^{m_j}`.
///
/// Only functionals whose one-dimensional factors satisfy
/// `f_k(1 - x) = (-1)^k f_k(x)` (Legendre-type moments) are modelled. Nodal
/// point evaluations, which never flip, and component mixing within one entity
/// are outside the model. A moment shape that is not invariant under the axis
/// permutation (for example `[2, 1]` on a quad under a 90 degree rotation) is
/// rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityDoFPermutation {
    entries: Vec<(usize, i8)>,
}

impl EntityDoFPermutation {
    /// Identity permutation of `n` within-entity DoFs.
    pub fn identity(n: usize) -> Self {
        Self {
            entries: (0..n).map(|index| (index, 1)).collect(),
        }
    }

    /// Signed permutation of `moments_per_axis` tensor-product moments induced
    /// by the entity whose global vertex ids are `local_vertices`.
    ///
    /// `local_vertices[position]` is the global vertex id at local tensor
    /// position `position` (bit `k` selects the upper end of the entity's `k`-th
    /// axis). `moments_per_axis` lists the number of moments along each entity
    /// axis, axis 0 fastest.
    ///
    /// # Errors
    ///
    /// Returns an error for a vertex count that is not a positive power of two,
    /// duplicate vertex ids, a moment shape whose length does not match the
    /// entity dimension, zero moments, or a moment shape that is not invariant
    /// under the axis permutation.
    pub fn from_vertices(local_vertices: &[usize], moments_per_axis: &[usize]) -> Result<Self> {
        AxisTransition::from_vertices(local_vertices)?.dof_permutation(moments_per_axis)
    }

    /// `(canonical index, coefficient)` for every local within-entity DoF.
    pub fn entries(&self) -> &[(usize, i8)] {
        &self.entries
    }

    /// Number of within-entity DoFs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the permutation is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// `(canonical index, coefficient)` of local within-entity DoF `local`.
    pub fn get(&self, local: usize) -> Option<(usize, i8)> {
        self.entries.get(local).copied()
    }

    /// Compose two signed permutations of equal size: `self ∘ other`.
    ///
    /// The result maps `local` through `other` and then through `self`, with
    /// the coefficients multiplied.
    pub fn compose(&self, other: &Self) -> Result<Self> {
        if self.len() != other.len() {
            return Err(error("entity DoF permutations must have the same size"));
        }
        let mut entries = Vec::with_capacity(other.len());
        for local in 0..other.len() {
            let (middle, other_coefficient) = other.entries[local];
            let (canonical, self_coefficient) = self.entries[middle];
            entries.push((canonical, self_coefficient * other_coefficient));
        }
        Ok(Self { entries })
    }

    /// Inverse signed permutation: `self.inverse() ∘ self` is the identity.
    pub fn inverse(&self) -> Self {
        let mut entries = vec![(0, 1); self.entries.len()];
        for (local, &(canonical, coefficient)) in self.entries.iter().enumerate() {
            entries[canonical] = (local, coefficient);
        }
        Self { entries }
    }

    /// Whether every local index maps to itself with coefficient `+1`.
    pub fn is_identity(&self) -> bool {
        self.entries
            .iter()
            .enumerate()
            .all(|(local, &(canonical, coefficient))| local == canonical && coefficient == 1)
    }

    /// Product of all coefficients, i.e. the determinant of the signed
    /// permutation matrix.
    pub fn determinant(&self) -> i8 {
        self.entries
            .iter()
            .fold(1i8, |product, &(_, coefficient)| product * coefficient)
    }
}

/// Tensor-product moment structure of the DoFs owned by edges and faces.
///
/// Each vector lists the number of moments along the entity axes, axis 0
/// fastest (see [`EntityDoFPermutation`]). An edge has one axis; a face has
/// `DIM - 1` axes. Entities of the same kind share the same shape; hp-adapted
/// entities with varying counts are not modelled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityMoments {
    /// Moments per axis on an edge.
    pub edge: Vec<usize>,
    /// Moments per axis on a face.
    pub face: Vec<usize>,
}

impl EntityMoments {
    /// Moment shape with `edge` moments on an edge and `face` moments on a face.
    pub fn new(edge: Vec<usize>, face: Vec<usize>) -> Self {
        Self { edge, face }
    }

    /// One DoF per entity: the lowest-order layout of `ND_0` and `RT_0`.
    pub fn lowest_order<const DIM: usize>() -> Self {
        Self {
            edge: vec![1],
            face: vec![1; DIM.saturating_sub(1)],
        }
    }

    /// Validate the shape against the cell dimension.
    fn validate<const DIM: usize>(&self) -> Result<()> {
        if self.edge.len() != 1 {
            return Err(error("an edge has exactly one axis"));
        }
        if self.face.len() != DIM.saturating_sub(1) {
            return Err(error("face moment shape does not match the face dimension"));
        }
        if self.edge.iter().chain(self.face.iter()).any(|&m| m == 0) {
            return Err(error("entity moment counts must be positive"));
        }
        Ok(())
    }

    /// Moments per axis of `kind`.
    fn axes(&self, kind: EntityKind) -> &[usize] {
        match kind {
            EntityKind::Edge => &self.edge,
            EntityKind::Face => &self.face,
        }
    }
}

/// Signed axis transition between an entity's local tensor order and its
/// canonical ascending-vertex tensor order.
///
/// `local_vertices` lists the entity's global vertex ids in the local tensor
/// order induced by the cell: bit `k` of the position selects the neighbour
/// along the entity's `k`-th axis. The canonical tensor order starts at the
/// smallest global id and orders the entity axes by ascending neighbour id.
struct AxisTransition {
    /// `axis_map[j]` is the canonical axis played by local axis `j`.
    axis_map: Vec<usize>,
    /// `reversed[j]` is true when local axis `j` runs opposite to its
    /// canonical axis.
    reversed: Vec<bool>,
}

impl AxisTransition {
    /// Resolve the signed axis transition of an entity.
    ///
    /// # Errors
    ///
    /// Returns an error for a vertex count that is not a positive power of two
    /// or duplicate vertex ids.
    fn from_vertices(local_vertices: &[usize]) -> Result<Self> {
        let n = local_vertices.len();
        if n == 0 || !n.is_power_of_two() {
            return Err(error("entity vertex count must be a positive power of two"));
        }
        let mut sorted = local_vertices.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(error("entity vertices must be distinct"));
        }
        // The entity is a d-dimensional hypercube with n = 2^d vertices.
        let d = n.trailing_zeros() as usize;
        // Origin of the canonical tensor order: the smallest global vertex id.
        let mut origin = 0usize;
        for position in 1..n {
            if local_vertices[position] < local_vertices[origin] {
                origin = position;
            }
        }
        // Canonical axes are the origin's neighbours sorted by global id. Each
        // neighbour differs from the origin in exactly one local bit, so this
        // records which local axis plays canonical axis `j`.
        let mut neighbours: Vec<usize> = (0..d).map(|axis| origin ^ (1usize << axis)).collect();
        neighbours.sort_by_key(|&position| local_vertices[position]);
        let mut axis_map = vec![0usize; d];
        for (canonical_axis, position) in neighbours.into_iter().enumerate() {
            let local_axis = (position ^ origin).trailing_zeros() as usize;
            axis_map[local_axis] = canonical_axis;
        }
        // Bit `j` of the origin flips local axis `j` relative to the canonical
        // frame, i.e. turns it into a reversal.
        let reversed = (0..d).map(|axis| (origin >> axis) & 1 == 1).collect();
        Ok(Self { axis_map, reversed })
    }

    /// Determinant sign of the transition: `+1` when the local and canonical
    /// tensor orders agree, `-1` when they are mirrored.
    fn determinant(&self) -> i8 {
        let mut inversions = 0usize;
        for (i, &axis) in self.axis_map.iter().enumerate() {
            for &later in &self.axis_map[i + 1..] {
                if axis > later {
                    inversions += 1;
                }
            }
        }
        let reversals = self.reversed.iter().filter(|&&reversed| reversed).count();
        if (inversions + reversals) % 2 == 1 {
            -1
        } else {
            1
        }
    }

    /// Signed permutation of a tensor-product moment space.
    fn dof_permutation(&self, moments_per_axis: &[usize]) -> Result<EntityDoFPermutation> {
        let d = self.axis_map.len();
        if moments_per_axis.len() != d {
            return Err(error(
                "entity moment shape does not match the entity dimension",
            ));
        }
        if moments_per_axis.iter().any(|&moments| moments == 0) {
            return Err(error("entity moment counts must be positive"));
        }
        // The index set must be invariant under the axis permutation, otherwise
        // the canonical index could fall outside the local moment space.
        let mut canonical_moments = vec![0usize; d];
        for (local_axis, &canonical_axis) in self.axis_map.iter().enumerate() {
            if moments_per_axis[local_axis] != moments_per_axis[canonical_axis] {
                return Err(error(
                    "entity moment shape is not invariant under the orientation",
                ));
            }
            canonical_moments[canonical_axis] = moments_per_axis[local_axis];
        }
        let mut local_stride = vec![1usize; d];
        let mut canonical_stride = vec![1usize; d];
        for axis in 1..d {
            local_stride[axis] = local_stride[axis - 1]
                .checked_mul(moments_per_axis[axis - 1])
                .ok_or_else(|| error("entity moment shape size overflow"))?;
            canonical_stride[axis] = canonical_stride[axis - 1]
                .checked_mul(canonical_moments[axis - 1])
                .ok_or_else(|| error("entity moment shape size overflow"))?;
        }
        let total = moments_per_axis
            .iter()
            .try_fold(1usize, |product, &moments| product.checked_mul(moments))
            .ok_or_else(|| error("entity moment shape size overflow"))?;
        let mut entries = Vec::with_capacity(total);
        for local in 0..total {
            let mut canonical = 0usize;
            let mut coefficient = 1i8;
            for axis in 0..d {
                let moment = (local / local_stride[axis]) % moments_per_axis[axis];
                canonical += moment * canonical_stride[self.axis_map[axis]];
                if self.reversed[axis] && moment % 2 == 1 {
                    coefficient = -coefficient;
                }
            }
            entries.push((canonical, coefficient));
        }
        Ok(EntityDoFPermutation { entries })
    }
}

/// Canonical identity and local orientation of the topological entity owning
/// one local DoF.
struct EntityOrientation {
    kind: EntityKind,
    /// Ascending global vertex ids of the entity.
    vertices: Vec<usize>,
    /// Within-entity DoF index reported by the finite element.
    index: usize,
    /// Signed axis transition from the local to the canonical tensor order.
    transition: AxisTransition,
}

impl EntityOrientation {
    /// Sign of the local DoF relative to the canonical DoF for `mapping_kind`.
    ///
    /// `H(curl)` DoFs are integrals along the first tangential direction, so
    /// the tangential parity is the full answer. `H(div)` DoFs are fluxes
    /// along the component axis `component`, which is normal to the entity:
    /// the canonical normal is the right-handed completion of the canonical
    /// tangential frame, so the sign picks up the handedness
    /// `(-1)^(DIM - 1 - component)` of the local frame
    /// `[tangential ascending, component]` on top of the tangential parity.
    ///
    /// This is the lowest-order factor only; the within-entity moment
    /// permutation is applied separately by [`Self::dof_permutation`].
    fn dof_sign<const DIM: usize>(&self, mapping_kind: MappingKind, component: usize) -> i8 {
        let tangential_sign = self.transition.determinant();
        match mapping_kind {
            MappingKind::PiolaCovariant => tangential_sign,
            MappingKind::PiolaContravariant => {
                if component < DIM && (DIM - 1 - component) % 2 == 1 {
                    -tangential_sign
                } else {
                    tangential_sign
                }
            }
            MappingKind::Lagrange => 1,
        }
    }

    /// Signed permutation of `moments_per_axis` within-entity moments.
    fn dof_permutation(&self, moments_per_axis: &[usize]) -> Result<EntityDoFPermutation> {
        self.transition.dof_permutation(moments_per_axis)
    }
}

/// Resolve the topological entity of local DoF `entity` on one cell.
///
/// Returns `Ok(None)` for vertex- and cell-owned DoFs, and an error when the
/// finite element reports an entity index the cell does not have.
///
/// `edges` must be [`Triangulation::cell_edges`] and `cell_vertices`
/// [`Triangulation::cell_geometry`] for the same cell, both in the canonical
/// local order documented in [`crate::grid`]. Hypercube faces are numbered in
/// canonical local face order (`2 * axis + side`); simplex faces are the
/// lexicographic vertex subsets of [`simplex_face_vertices`]. The orientation
/// model is tensor-product based, so simplex faces of dimension two and higher
/// (only possible for `DIM >= 3`) are rejected.
fn entity_orientation<const DIM: usize>(
    entity: DofEntity,
    edges: &[[usize; 2]],
    cell_vertices: &[usize],
    reference_cell: ReferenceCell,
) -> Result<Option<EntityOrientation>> {
    match entity {
        DofEntity::Edge(edge, index) => {
            let pair = edges
                .get(edge)
                .ok_or_else(|| error("DoF edge index out of bounds"))?;
            let transition = AxisTransition::from_vertices(pair)?;
            let mut vertices = *pair;
            vertices.sort_unstable();
            Ok(Some(EntityOrientation {
                kind: EntityKind::Edge,
                vertices: vertices.to_vec(),
                index,
                transition,
            }))
        }
        DofEntity::Face(face, index) => {
            let mut vertices = match reference_cell {
                ReferenceCell::Hypercube => hypercube_face_vertex_ids::<DIM>(face, cell_vertices)?,
                ReferenceCell::Simplex => {
                    let local = simplex_face_vertices(DIM, face);
                    if local.is_empty() {
                        return Err(error("DoF face index out of bounds"));
                    }
                    if DIM > 2 {
                        return Err(error(
                            "simplex face DoFs are not supported by the orientation model",
                        ));
                    }
                    local
                        .into_iter()
                        .map(|vertex| {
                            cell_vertices
                                .get(vertex)
                                .copied()
                                .ok_or_else(|| error("cell vertex index out of bounds"))
                        })
                        .collect::<Result<Vec<_>>>()?
                }
            };
            let transition = AxisTransition::from_vertices(&vertices)?;
            vertices.sort_unstable();
            Ok(Some(EntityOrientation {
                kind: EntityKind::Face,
                vertices,
                index,
                transition,
            }))
        }
        DofEntity::Vertex(_) | DofEntity::Cell(_) => Ok(None),
    }
}

/// Global vertex ids of hypercube face `face` in local tensor order.
fn hypercube_face_vertex_ids<const DIM: usize>(
    face: usize,
    cell_vertices: &[usize],
) -> Result<Vec<usize>> {
    if face >= 2 * DIM {
        return Err(error("DoF face index out of bounds"));
    }
    let (axis, side) = local_face_axis_side::<DIM>(face);
    // Local tensor order of the face: position bit `k` selects the upper end of
    // the `k`-th tangential axis in ascending axis order, and the normal axis
    // is pinned to `side`.
    let n_face_vertices = 1usize << (DIM - 1);
    let mut vertices = Vec::with_capacity(n_face_vertices);
    for position in 0..n_face_vertices {
        let mut upper = [false; DIM];
        upper[axis] = side == 1;
        let mut bit = 0;
        for (d, flag) in upper.iter_mut().enumerate() {
            if d == axis {
                continue;
            }
            *flag = (position >> bit) & 1 == 1;
            bit += 1;
        }
        let local = local_vertex_from_upper::<DIM>(upper);
        let global = cell_vertices
            .get(local)
            .ok_or_else(|| error("cell vertex index out of bounds"))?;
        vertices.push(*global);
    }
    Ok(vertices)
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> DoFHandler<DIM, SPACEDIM, T> {
    /// Distribute global degrees of freedom over `triangulation` for finite element
    /// `fe` mapped by `mapping`.
    ///
    /// Entity-owned DoFs are identified by their topological entity and their
    /// raw within-entity index, exactly as before higher-order orientation was
    /// modelled. Use [`Self::distribute_dofs_with_entity_moments`] to permute
    /// within-entity indices across cell orientations.
    pub fn distribute_dofs<TRI, M>(
        triangulation: &TRI,
        fe: &dyn FiniteElement<DIM, T>,
        mapping: &M,
    ) -> Result<Self>
    where
        TRI: Triangulation<DIM, SPACEDIM, T>,
        M: Mapping<DIM, SPACEDIM, T>,
    {
        Self::distribute_with_entity_moments(triangulation, fe, mapping, None)
    }

    /// Distribute global degrees of freedom with a tensor-product moment
    /// structure on edges and faces.
    ///
    /// Continuous DoFs owned by an edge or face and carrying a Piola mapping
    /// are identified by their topological entity and their *canonical*
    /// within-entity index: [`EntityDoFPermutation::from_vertices`] transports
    /// the moment multi-index into the entity's canonical frame, and the
    /// cell-local sign becomes `lowest_order_sign * moment_coefficient`. The
    /// cell-local index is still reported in [`Self::cell_dofs`], while
    /// [`Self::cell_dof_signs`] carries the full signed relation
    /// `x_local = sign * x_global`.
    ///
    /// [`Self::signed_prolongation_constraints`] therefore exposes the
    /// permuted identification to [`AffineConstraints`] unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error when the moment shape does not match the cell
    /// dimension, is not invariant under an entity orientation, or when the
    /// finite element reports a within-entity index outside it.
    pub fn distribute_dofs_with_entity_moments<TRI, M>(
        triangulation: &TRI,
        fe: &dyn FiniteElement<DIM, T>,
        mapping: &M,
        moments: &EntityMoments,
    ) -> Result<Self>
    where
        TRI: Triangulation<DIM, SPACEDIM, T>,
        M: Mapping<DIM, SPACEDIM, T>,
    {
        moments.validate::<DIM>()?;
        Self::distribute_with_entity_moments(triangulation, fe, mapping, Some(moments))
    }

    /// Shared implementation of the two distribution entry points.
    fn distribute_with_entity_moments<TRI, M>(
        triangulation: &TRI,
        fe: &dyn FiniteElement<DIM, T>,
        mapping: &M,
        moments: Option<&EntityMoments>,
    ) -> Result<Self>
    where
        TRI: Triangulation<DIM, SPACEDIM, T>,
        M: Mapping<DIM, SPACEDIM, T>,
    {
        let n_cells = triangulation.n_active_cells();
        if n_cells == 0 {
            return Err(error("triangulation has no active cells"));
        }
        if fe.reference_cell() != mapping.reference_cell() {
            return Err(error(
                "mapping and finite element disagree on the reference cell",
            ));
        }
        let reference_cell = fe.reference_cell();
        let dofs_per_cell = fe.n_dofs_per_cell();
        if dofs_per_cell == 0 {
            return Err(error("finite element has no degrees of freedom"));
        }
        let n_components = fe.n_components();
        if n_components == 0 {
            return Err(error("finite element has zero components"));
        }
        let ref_support_points = fe.support_points();
        if ref_support_points.len() != dofs_per_cell {
            return Err(error(
                "finite element support_points length does not match n_dofs_per_cell",
            ));
        }

        let total_local = n_cells
            .checked_mul(dofs_per_cell)
            .ok_or_else(|| error("DoF table size overflow"))?;

        let mut cell_dofs = Vec::with_capacity(total_local);
        let mut cell_dof_signs = Vec::with_capacity(total_local);
        let mut support_points = Vec::new();
        let mut dof_components = Vec::new();
        let mut continuous_map: HashMap<ContinuousKey<SPACEDIM>, usize> = HashMap::new();
        let mut boundary_set = BTreeSet::new();

        // First pass: geometry, mapped support points, orientation signs and
        // deduplication keys are independent per cell and are collected by
        // cell index. No worker mutates the global DoF tables.
        let prepared = par_map_indexed(n_cells, |cell| {
            let cell_geom = triangulation.cell_geometry(cell)?;
            let faces = triangulation.cell_faces(cell)?;
            let edges = triangulation.cell_edges(cell)?;
            ref_support_points
                .iter()
                .enumerate()
                .map(|(local_i, &xi)| {
                    let comp = fe.component_of_dof(local_i);
                    if comp >= n_components {
                        return Err(error("DoF component index out of bounds"));
                    }
                    let point = mapping.transform_unit_to_real(&cell_geom, xi)?;
                    let continuous = fe.is_dof_continuous(local_i);
                    // Resolve the owning entity even for discontinuous DoFs so
                    // malformed entity indices are always rejected.
                    let entity = entity_orientation::<DIM>(
                        fe.dof_entity(local_i),
                        &edges,
                        &cell_geom.vertex_ids,
                        reference_cell,
                    )?;
                    // Piola-mapped H(curl) edge DoFs and H(div) edge/face DoFs
                    // are identified by their topological entity. Other Piola
                    // entities (e.g. H(curl) faces) keep the point-based
                    // identity.
                    let signed_entity = match (fe.dof_mapping_kind(local_i), entity.as_ref()) {
                        (MappingKind::PiolaCovariant, Some(entity))
                            if entity.kind == EntityKind::Edge =>
                        {
                            Some(entity)
                        }
                        (MappingKind::PiolaContravariant, Some(entity)) => Some(entity),
                        _ => None,
                    };
                    // Canonical within-entity index and moment coefficient.
                    // Without an explicit moment structure the raw index and
                    // coefficient +1 are used, which preserves the
                    // lowest-order behaviour.
                    let (entity_index, moment_sign) = match (moments, signed_entity) {
                        (Some(moment_shape), Some(entity)) => {
                            let permutation =
                                entity.dof_permutation(moment_shape.axes(entity.kind))?;
                            permutation
                                .get(entity.index)
                                .ok_or_else(|| error("DoF index outside the entity moment shape"))?
                        }
                        (_, Some(entity)) => (entity.index, 1),
                        (_, None) => (0, 1),
                    };
                    let sign = if continuous {
                        signed_entity.map_or(1, |entity| {
                            // The component within the owning element block,
                            // not the system-wide one.
                            let block_component =
                                comp.saturating_sub(fe.dof_component_offset(local_i));
                            entity.dof_sign::<DIM>(fe.dof_mapping_kind(local_i), block_component)
                                * moment_sign
                        })
                    } else {
                        1
                    };
                    let continuous_key = if continuous {
                        Some(match signed_entity {
                            Some(entity) => ContinuousKey::Entity {
                                block: fe.dof_block(local_i),
                                offset: fe.dof_component_offset(local_i),
                                kind: entity.kind,
                                vertices: entity.vertices.clone(),
                                index: entity_index,
                            },
                            None => ContinuousKey::Point {
                                component: comp,
                                block: fe.dof_block(local_i),
                                point: quantize_point(point)?,
                            },
                        })
                    } else {
                        None
                    };
                    let on_boundary = continuous
                        && faces.iter().any(|face| {
                            face.is_boundary
                                && point_on_reference_face(xi, face.local_face, reference_cell)
                        });
                    Ok(PreparedSupport {
                        point,
                        continuous_key,
                        component: comp,
                        on_boundary,
                        sign,
                    })
                })
                .collect::<Result<Vec<_>>>()
        });

        // Second pass: deduplication stays serial so the first-seen DoF order
        // cannot depend on worker scheduling.
        for cell_result in prepared {
            for entry in cell_result? {
                let global_dof = if let Some(key) = entry.continuous_key {
                    if let Some(&existing) = continuous_map.get(&key) {
                        existing
                    } else {
                        let id = support_points.len();
                        support_points.push(entry.point);
                        dof_components.push(entry.component);
                        continuous_map.insert(key, id);
                        id
                    }
                } else {
                    let id = support_points.len();
                    support_points.push(entry.point);
                    dof_components.push(entry.component);
                    id
                };

                cell_dofs.push(global_dof);
                cell_dof_signs.push(entry.sign);
                if entry.on_boundary {
                    boundary_set.insert(global_dof);
                }
            }
        }

        let n_dofs = support_points.len();
        let boundary_dofs = boundary_set.into_iter().collect();

        Ok(Self {
            n_dofs,
            n_cells,
            n_components,
            dofs_per_cell,
            cell_dofs,
            cell_dof_signs,
            support_points,
            dof_components,
            boundary_dofs,
        })
    }

    /// Total number of global degrees of freedom.
    pub fn n_dofs(&self) -> usize {
        self.n_dofs
    }

    /// Total number of active cells.
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Number of solution components in the underlying finite element space.
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// Number of local degrees of freedom per cell.
    pub fn dofs_per_cell(&self) -> usize {
        self.dofs_per_cell
    }

    /// Global DoF indices for `cell` in local DoF order.
    pub fn cell_dofs(&self, cell: usize) -> Result<&[usize]> {
        if cell >= self.n_cells {
            return Err(error("cell index out of bounds"));
        }
        let start = cell * self.dofs_per_cell;
        Ok(&self.cell_dofs[start..start + self.dofs_per_cell])
    }

    /// Orientation signs (`+1` or `-1`) for `cell` in local DoF order.
    ///
    /// A sign of `-1` means the local DoF equals the negative of its global
    /// DoF: `x_local = -x_global`. Scalar, vertex, cell-interior, and
    /// discontinuous DoFs always carry `+1`.
    pub fn cell_dof_signs(&self, cell: usize) -> Result<&[i8]> {
        if cell >= self.n_cells {
            return Err(error("cell index out of bounds"));
        }
        let start = cell * self.dofs_per_cell;
        Ok(&self.cell_dof_signs[start..start + self.dofs_per_cell])
    }

    /// Global DoF index and orientation sign of local DoF `local` on `cell`.
    pub fn cell_dof(&self, cell: usize, local: usize) -> Result<(usize, i8)> {
        let dofs = self.cell_dofs(cell)?;
        let signs = self.cell_dof_signs(cell)?;
        let dof = *dofs
            .get(local)
            .ok_or_else(|| error("local DoF index out of bounds"))?;
        let sign = signs[local];
        Ok((dof, sign))
    }

    /// Iterator over `(global DoF, orientation sign)` pairs of `cell`.
    pub fn signed_cell_dofs(&self, cell: usize) -> Result<impl Iterator<Item = (usize, i8)> + '_> {
        let dofs = self.cell_dofs(cell)?;
        let signs = self.cell_dof_signs(cell)?;
        Ok(dofs.iter().copied().zip(signs.iter().copied()))
    }

    /// Ambient coordinates of the support point for every global DoF `0..n_dofs()`.
    pub fn dof_support_points(&self) -> &[Point<SPACEDIM, T>] {
        &self.support_points
    }

    /// Primary solution component associated with global degree of freedom `dof`.
    pub fn dof_component(&self, dof: usize) -> Result<usize> {
        self.dof_components
            .get(dof)
            .copied()
            .ok_or_else(|| error("DoF index out of bounds"))
    }

    /// Sorted unique global indices of continuous DoFs lying on domain boundary faces.
    pub fn boundary_dofs(&self) -> &[usize] {
        &self.boundary_dofs
    }

    /// Sorted unique global indices of continuous boundary DoFs belonging to `comp`.
    pub fn boundary_dofs_for_component(&self, comp: usize) -> Vec<usize> {
        self.boundary_dofs
            .iter()
            .copied()
            .filter(|&dof| self.dof_components[dof] == comp)
            .collect()
    }

    /// Create an empty `n_dofs x n_dofs` COO matrix builder sized for this DoF space.
    pub fn new_coo_builder(&self) -> CooBuilder {
        CooBuilder::new(self.n_dofs, self.n_dofs)
    }

    /// Number of unknowns in the signed prolongation constraint space:
    /// `n_dofs() + n_cells() * dofs_per_cell()`.
    pub fn signed_prolongation_size(&self) -> usize {
        self.n_dofs + self.n_cells * self.dofs_per_cell
    }

    /// Express the signed local-to-global relation as affine constraints.
    ///
    /// The constraint space is the augmented vector
    /// `[global DoFs 0..n_dofs(); cell-local DoFs n_dofs()..signed_prolongation_size()]`,
    /// with cell-local index `n_dofs() + cell * dofs_per_cell() + local`.
    /// Every cell-local unknown is identified with its global DoF:
    ///
    /// ```text
    /// x[n_dofs() + cell * dofs_per_cell() + local] = sign * x[global]
    /// ```
    ///
    /// Condensing a cell-wise assembly over this augmented space with
    /// [`AffineConstraints::condense`] therefore produces the global system
    /// with orientation signs applied, and [`AffineConstraints::reconstruct`]
    /// recovers the signed cell-local vector.
    pub fn signed_prolongation_constraints(&self) -> Result<AffineConstraints<T>> {
        let mut constraints = AffineConstraints::new(self.signed_prolongation_size());
        self.add_signed_prolongation(&mut constraints)?;
        Ok(constraints)
    }

    /// Add the signed local-to-global relation to an existing constraint object.
    ///
    /// `constraints` must have size [`Self::signed_prolongation_size`] and be
    /// open; the layout is documented on [`Self::signed_prolongation_constraints`].
    pub fn add_signed_prolongation(&self, constraints: &mut AffineConstraints<T>) -> Result<()> {
        if constraints.size() != self.signed_prolongation_size() {
            return Err(error("signed prolongation constraint size mismatch"));
        }
        for cell in 0..self.n_cells {
            let dofs = self.cell_dofs(cell)?;
            let signs = self.cell_dof_signs(cell)?;
            for (local, (&dof, &sign)) in dofs.iter().zip(signs).enumerate() {
                let line = self.n_dofs + cell * self.dofs_per_cell + local;
                constraints.add_signed_identification(line, dof, sign)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::Tensor1;
    use crate::fe::{DofTopology, FeDgq, FeQ, MappingKind};
    use crate::grid::{CellGeometry, FaceGeometry, LineMesh};
    use crate::mapping::MappingQ1;

    struct EmptyTriangulation<const DIM: usize>;

    impl<const DIM: usize> Triangulation<DIM> for EmptyTriangulation<DIM> {
        fn n_active_cells(&self) -> usize {
            0
        }

        fn n_vertices(&self) -> usize {
            0
        }

        fn vertex(&self, _id: usize) -> Result<Point<DIM>> {
            Err(error("empty"))
        }

        fn cell_geometry(&self, _cell: usize) -> Result<CellGeometry<DIM>> {
            Err(error("empty"))
        }

        fn cell_edges(&self, _cell: usize) -> Result<Vec<[usize; 2]>> {
            Err(error("empty"))
        }

        fn cell_faces(&self, _cell: usize) -> Result<Vec<FaceGeometry<DIM>>> {
            Err(error("empty"))
        }

        fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<DIM>)> {
            Vec::new()
        }
    }

    struct ZeroDofFe<const DIM: usize>;

    impl<const DIM: usize> FiniteElement<DIM> for ZeroDofFe<DIM> {
        fn topology(&self) -> DofTopology {
            DofTopology::default()
        }

        fn n_dofs_per_cell(&self) -> usize {
            0
        }

        fn n_components(&self) -> usize {
            1
        }

        fn mapping_kind(&self) -> MappingKind {
            MappingKind::Lagrange
        }

        fn component_of_dof(&self, _i: usize) -> usize {
            0
        }

        fn support_points(&self) -> &[Point<DIM>] {
            &[]
        }

        fn is_continuous(&self) -> bool {
            true
        }

        fn shape_value(&self, _i: usize, _comp: usize, _xi: Point<DIM>) -> f64 {
            0.0
        }

        fn shape_grad(&self, _i: usize, _comp: usize, _xi: Point<DIM>) -> Tensor1<DIM> {
            Tensor1::zero()
        }
    }

    #[test]
    fn reject_empty_triangulation_and_zero_dof_fe() {
        let empty = EmptyTriangulation::<2>;
        let fe = FeQ::<2>::new(1).unwrap();
        let mapping = MappingQ1::<2>::new();
        assert!(DoFHandler::distribute_dofs(&empty, &fe, &mapping).is_err());

        let mesh = LineMesh::unit_interval(2).unwrap();
        let zero_fe = ZeroDofFe::<1>;
        let mapping_1d = MappingQ1::<1>::new();
        assert!(DoFHandler::distribute_dofs(&mesh, &zero_fe, &mapping_1d).is_err());
    }

    #[test]
    fn distribute_dofs_1d_continuous_and_dg() {
        let mesh = LineMesh::unit_interval(4).unwrap();
        let mapping = MappingQ1::<1>::new();

        let fe_q2 = FeQ::<1>::new(2).unwrap();
        let dh_q2 = DoFHandler::distribute_dofs(&mesh, &fe_q2, &mapping).unwrap();
        assert_eq!(dh_q2.n_dofs(), 9);
        assert_eq!(dh_q2.n_cells(), 4);
        assert_eq!(dh_q2.n_components(), 1);
        assert_eq!(dh_q2.dofs_per_cell(), 3);
        assert_eq!(dh_q2.boundary_dofs().len(), 2);
        for &b in dh_q2.boundary_dofs() {
            let x = dh_q2.dof_support_points()[b].0[0];
            assert!(x.abs() < 1e-12 || (x - 1.0).abs() < 1e-12);
        }
        assert!(dh_q2.cell_dofs(4).is_err());
        assert!(dh_q2.dof_component(9).is_err());

        let fe_dg1 = FeDgq::<1>::new(1).unwrap();
        let dh_dg1 = DoFHandler::distribute_dofs(&mesh, &fe_dg1, &mapping).unwrap();
        assert_eq!(dh_dg1.n_dofs(), 8);
        assert!(dh_dg1.boundary_dofs().is_empty());
    }

    #[test]
    fn quantize_rejects_non_finite_and_out_of_range() {
        assert!(quantize_coord(f64::NAN).is_err());
        assert!(quantize_coord(f64::INFINITY).is_err());
        assert!(quantize_coord(1e12).is_err());
        assert_eq!(quantize_coord(-0.0).unwrap(), 0);
        assert_eq!(quantize_coord(0.0).unwrap(), 0);
    }

    fn transition_sign(local_vertices: &[usize]) -> i8 {
        AxisTransition::from_vertices(local_vertices)
            .unwrap()
            .determinant()
    }

    #[test]
    fn entity_orientation_sign_uses_ascending_vertex_order() {
        // An edge points from the smaller to the larger global vertex id.
        assert_eq!(transition_sign(&[2, 5]), 1);
        assert_eq!(transition_sign(&[5, 2]), -1);

        // Quad face in tensor order: the identity and rotations agree with the
        // ascending canonical order, reflections flip it.
        assert_eq!(transition_sign(&[0, 1, 2, 3]), 1);
        assert_eq!(transition_sign(&[1, 3, 0, 2]), 1);
        assert_eq!(transition_sign(&[2, 0, 3, 1]), 1);
        assert_eq!(transition_sign(&[1, 0, 3, 2]), -1);
        assert_eq!(transition_sign(&[1, 2, 3, 0]), -1);
    }

    #[test]
    fn entity_dof_permutation_reverses_moments_on_a_flipped_edge() {
        // Local tensor order agrees with the canonical order.
        assert_eq!(
            EntityDoFPermutation::from_vertices(&[2, 5], &[2])
                .unwrap()
                .entries(),
            &[(0, 1), (1, 1)]
        );
        // Flipped edge: the odd Legendre moment changes sign.
        assert_eq!(
            EntityDoFPermutation::from_vertices(&[5, 2], &[2])
                .unwrap()
                .entries(),
            &[(0, 1), (1, -1)]
        );
    }

    #[test]
    fn entity_dof_permutation_composes_and_inverts() {
        let flip = EntityDoFPermutation::from_vertices(&[5, 2], &[2]).unwrap();
        assert!(flip.compose(&flip).unwrap().is_identity());
        assert_eq!(
            flip.inverse().compose(&flip).unwrap(),
            EntityDoFPermutation::identity(2)
        );
        assert_eq!(flip.determinant(), -1);
        assert!(EntityDoFPermutation::identity(4).is_identity());
        assert_eq!(EntityDoFPermutation::identity(4).determinant(), 1);
    }

    #[test]
    fn entity_dof_permutation_rejects_non_invariant_moment_shapes() {
        // A 90 degree rotation swaps the face axes: [2, 1] is not invariant.
        assert!(EntityDoFPermutation::from_vertices(&[1, 3, 0, 2], &[2, 1]).is_err());
        // The identity orientation accepts any shape.
        assert!(EntityDoFPermutation::from_vertices(&[0, 1, 2, 3], &[2, 1]).is_ok());
        // Wrong axis count and zero moments are rejected.
        assert!(EntityDoFPermutation::from_vertices(&[0, 1], &[2, 2]).is_err());
        assert!(EntityDoFPermutation::from_vertices(&[0, 1], &[0]).is_err());
        // Duplicate vertices are rejected.
        assert!(EntityDoFPermutation::from_vertices(&[0, 0], &[2]).is_err());
    }

    #[test]
    fn entity_moment_shapes_are_validated_against_the_cell_dimension() {
        let lowest = EntityMoments::lowest_order::<3>();
        assert_eq!(lowest.edge, vec![1]);
        assert_eq!(lowest.face, vec![1, 1]);
        assert!(lowest.validate::<3>().is_ok());
        assert!(
            EntityMoments::new(vec![1, 1], vec![1, 1])
                .validate::<3>()
                .is_err()
        );
        assert!(
            EntityMoments::new(vec![1], vec![1])
                .validate::<3>()
                .is_err()
        );
        assert!(
            EntityMoments::new(vec![0], vec![1, 1])
                .validate::<3>()
                .is_err()
        );
    }

    #[test]
    fn reference_face_numbering_follows_the_canonical_grid_order() {
        // DIM = 2 canonical order: x=0, x=1, y=0, y=1 (`2 * axis + side`).
        assert!(point_on_reference_face(
            Point([0.0, 0.4]),
            0,
            ReferenceCell::Hypercube
        ));
        assert!(point_on_reference_face(
            Point([1.0, 0.6]),
            1,
            ReferenceCell::Hypercube
        ));
        assert!(point_on_reference_face(
            Point([0.4, 0.0]),
            2,
            ReferenceCell::Hypercube
        ));
        assert!(point_on_reference_face(
            Point([0.7, 1.0]),
            3,
            ReferenceCell::Hypercube
        ));
        // The old 2D order (`y=0`, `x=1`, `y=1`, `x=0`) is gone.
        assert!(!point_on_reference_face(
            Point([0.4, 0.0]),
            0,
            ReferenceCell::Hypercube
        ));
        assert!(!point_on_reference_face(
            Point([0.0, 0.5]),
            1,
            ReferenceCell::Hypercube
        ));

        // DIM = 3 and higher pair faces by axis, `axis = face / 2`.
        assert!(point_on_reference_face(
            Point([0.5, 0.5, 0.0]),
            4,
            ReferenceCell::Hypercube
        ));
        assert!(point_on_reference_face(
            Point([0.5, 0.5, 1.0]),
            5,
            ReferenceCell::Hypercube
        ));
        assert!(point_on_reference_face(
            Point([0.5, 0.5, 0.5, 0.0]),
            6,
            ReferenceCell::Hypercube
        ));
        assert!(point_on_reference_face(
            Point([0.5, 0.5, 0.5, 1.0]),
            7,
            ReferenceCell::Hypercube
        ));
        assert!(!point_on_reference_face(
            Point([0.5, 0.5, 0.5, 0.25]),
            7,
            ReferenceCell::Hypercube
        ));
        assert!(!point_on_reference_face(
            Point([0.5, 0.5, 0.5, 0.5]),
            8,
            ReferenceCell::Hypercube
        ));
    }

    #[test]
    fn simplex_reference_faces_are_lexicographic_vertex_subsets() {
        // Triangle faces: {0,1}, {0,2}, {1,2}.
        assert!(point_on_reference_face(
            Point([0.5, 0.0]),
            0,
            ReferenceCell::Simplex
        ));
        assert!(point_on_reference_face(
            Point([0.0, 0.5]),
            1,
            ReferenceCell::Simplex
        ));
        assert!(point_on_reference_face(
            Point([0.5, 0.5]),
            2,
            ReferenceCell::Simplex
        ));
        assert!(!point_on_reference_face(
            Point([0.5, 0.25]),
            0,
            ReferenceCell::Simplex
        ));
        // Outside the reference simplex is never on a face.
        assert!(!point_on_reference_face(
            Point([-0.5, 0.5]),
            0,
            ReferenceCell::Simplex
        ));

        // Tetrahedron faces: {0,1,2}, {0,1,3}, {0,2,3}, {1,2,3}.
        assert!(point_on_reference_face(
            Point([0.2, 0.2, 0.0]),
            0,
            ReferenceCell::Simplex
        ));
        assert!(point_on_reference_face(
            Point([0.2, 0.0, 0.2]),
            1,
            ReferenceCell::Simplex
        ));
        assert!(point_on_reference_face(
            Point([0.0, 0.2, 0.2]),
            2,
            ReferenceCell::Simplex
        ));
        assert!(point_on_reference_face(
            Point([0.3, 0.3, 0.4]),
            3,
            ReferenceCell::Simplex
        ));
        // An interior point lies on no face.
        for face in 0..4 {
            assert!(!point_on_reference_face(
                Point([0.2, 0.2, 0.2]),
                face,
                ReferenceCell::Simplex
            ));
        }
    }
}
