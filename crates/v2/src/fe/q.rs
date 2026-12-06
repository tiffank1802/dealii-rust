#![forbid(unsafe_code)]

use crate::base::Lagrange1d;
use crate::base::{Point, Scalar, Tensor1};
use crate::fe::{DofEntity, DofTopology, FiniteElement, MappingKind};
use crate::grid::local_edge_from_axis_fixed;
use crate::{Result, error};

/// Compute `FeQ` entity counts per topological entity on `[0, 1]^DIM`.
///
/// Counts are per entity: `per_edge` and `per_face` are only consumed when the
/// hypercube actually has edges (`DIM >= 2`) and 2D faces (`DIM >= 3`).
fn tensor_q_topology<const DIM: usize>(degree: usize) -> DofTopology {
    let interior_1d = degree - 1;
    let mut per_cell = 1usize;
    for _ in 0..DIM {
        per_cell = per_cell.saturating_mul(interior_1d);
    }
    DofTopology {
        per_vertex: 1,
        per_edge: interior_1d,
        per_face: interior_1d.saturating_mul(interior_1d),
        per_cell,
    }
}

/// Number of subsets of `dim` axes with exactly `size` members (a binomial
/// coefficient), used to offset flattened face indices between codimensions.
fn axis_subset_count(dim: usize, size: usize) -> usize {
    if size > dim {
        return 0;
    }
    let size = size.min(dim - size);
    let mut count = 1usize;
    for i in 1..=size {
        count = count.saturating_mul(dim - size + i) / i;
    }
    count
}

/// Index of a fixed-axis subset (`DIM - n_int` axes, each at 0 or 1) in the
/// flattened `DofEntity::Face` space.
///
/// Subsets are ordered by codimension (facet planes first) and then by ascending
/// bit mask; `side_bits` follows the same ascending axis order. For `DIM = 3`
/// this reduces to the frozen `fixed_axis * 2 + side` face numbering. Higher
/// dimensions have several face codimensions, all flattened into `Face(f, k)`
/// because [`DofEntity`] has no separate codimension-2 variant.
fn flattened_face_index<const DIM: usize>(
    indices: &[usize; DIM],
    degree: usize,
    n_int: usize,
) -> usize {
    let codim = DIM - n_int;
    let mut fixed_axes_mask = 0usize;
    let mut side_bits = 0usize;
    let mut side_bit = 0usize;
    for (axis, &idx) in indices.iter().enumerate() {
        if idx == 0 || idx == degree {
            fixed_axes_mask |= 1usize << axis;
            if idx == degree {
                side_bits |= 1usize << side_bit;
            }
            side_bit += 1;
        }
    }

    let mut offset = 0usize;
    for smaller_codim in 1..codim {
        offset += axis_subset_count(DIM, smaller_codim) << smaller_codim;
    }
    let masks = 1usize.checked_shl(DIM as u32).unwrap_or(usize::MAX);
    let mut rank = 0usize;
    for mask in 0..masks {
        if mask == fixed_axes_mask {
            break;
        }
        if mask.count_ones() as usize == codim {
            rank += 1;
        }
    }
    offset + (rank << codim) + side_bits
}

/// Classify a tensor-product index `indices in [0..=degree]^DIM` onto its owning
/// reference hypercube entity. For `DIM >= 4`, all codimension-2 and higher
/// interior faces are flattened into [`DofEntity::Face`] (see
/// [`flattened_face_index`]).
fn classify_tensor_dof<const DIM: usize>(indices: &[usize; DIM], degree: usize) -> DofEntity {
    let mut interior_axes = [0usize; DIM];
    let mut n_int = 0usize;
    for (d, &idx) in indices.iter().enumerate() {
        if idx > 0 && idx < degree {
            interior_axes[n_int] = d;
            n_int += 1;
        }
    }

    if n_int == 0 {
        let mut vertex = 0usize;
        for (d, &idx) in indices.iter().enumerate() {
            if idx == degree {
                vertex |= 1usize << d;
            }
        }
        return DofEntity::Vertex(vertex);
    }

    if n_int == DIM {
        let int_side = degree - 1;
        let mut local = 0usize;
        let mut stride = 1usize;
        for &idx in indices {
            local += (idx - 1) * stride;
            stride *= int_side;
        }
        return DofEntity::Cell(local);
    }

    if n_int == 1 {
        let free_axis = interior_axes[0];
        let mut fixed_bits = 0usize;
        let mut bit = 0usize;
        for (d, &idx) in indices.iter().enumerate() {
            if d != free_axis {
                if idx == degree {
                    fixed_bits |= 1usize << bit;
                }
                bit += 1;
            }
        }
        // Number edges like the triangulation: GeometryInfo line order.
        let edge = local_edge_from_axis_fixed::<DIM>(free_axis, fixed_bits);
        return DofEntity::Edge(edge, indices[free_axis] - 1);
    }

    if n_int >= 2 && n_int < DIM {
        let int_side = degree - 1;
        let mut local = 0usize;
        let mut stride = 1usize;
        for &idx in indices {
            if idx > 0 && idx < degree {
                local += (idx - 1) * stride;
                stride *= int_side;
            }
        }
        return DofEntity::Face(flattened_face_index::<DIM>(indices, degree, n_int), local);
    }

    unreachable!("unsupported dimension or interior axis count")
}

/// Scalar continuous tensor-product Gauss-Lobatto Lagrange finite element
/// `Q_p` on `[0, 1]^DIM` (`p >= 1`) with scalar `T`.
///
/// The frozen `Lagrange1d` basis is evaluated in `f64`; results are converted
/// with [`Scalar::from_f64`], so `T = f32` carries single-precision rounding.
#[derive(Debug, Clone)]
pub struct FeQ<const DIM: usize, T = f64> {
    degree: usize,
    n_1d: usize,
    basis: Lagrange1d,
    support_points: Vec<Point<DIM, T>>,
    entities: Vec<DofEntity>,
    topology: DofTopology,
}

impl<const DIM: usize, T: Scalar> FeQ<DIM, T> {
    /// Construct a continuous `Q_degree` element on `[0, 1]^DIM` (`degree >= 1`).
    pub fn new(degree: usize) -> Result<Self> {
        if degree == 0 {
            return Err(error("FeQ degree must be at least 1"));
        }
        let basis = Lagrange1d::gauss_lobatto(degree)?;
        let n_1d = degree
            .checked_add(1)
            .ok_or_else(|| error("FeQ polynomial degree overflow"))?;
        let n_dofs = n_1d
            .checked_pow(DIM as u32)
            .ok_or_else(|| error("FeQ DoF count overflow"))?;

        let nodes = basis.nodes();
        let mut support_points = Vec::with_capacity(n_dofs);
        let mut entities = Vec::with_capacity(n_dofs);
        for linear in 0..n_dofs {
            let mut rem = linear;
            let mut indices = [0usize; DIM];
            let mut coords = [T::zero(); DIM];
            for d in 0..DIM {
                let idx_d = rem % n_1d;
                rem /= n_1d;
                indices[d] = idx_d;
                coords[d] = T::from_f64(nodes[idx_d]);
            }
            support_points.push(Point::new(coords)?);
            entities.push(classify_tensor_dof(&indices, degree));
        }

        let topology = tensor_q_topology::<DIM>(degree);
        Ok(Self {
            degree,
            n_1d,
            basis,
            support_points,
            entities,
            topology,
        })
    }

    /// Polynomial degree per coordinate direction.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Decode linear DoF index `i` into axis indices `(i_0, ..., i_{DIM-1})`.
    fn decode_indices(&self, i: usize) -> [usize; DIM] {
        assert!(
            i < self.support_points.len(),
            "local DoF index {i} out of range for FeQ({})",
            self.degree
        );
        let mut rem = i;
        let mut indices = [0usize; DIM];
        for slot in &mut indices {
            *slot = rem % self.n_1d;
            rem /= self.n_1d;
        }
        indices
    }
}

impl<const DIM: usize, T: Scalar> FiniteElement<DIM, T> for FeQ<DIM, T> {
    fn topology(&self) -> DofTopology {
        self.topology
    }

    fn n_dofs_per_cell(&self) -> usize {
        self.support_points.len()
    }

    fn n_components(&self) -> usize {
        1
    }

    fn mapping_kind(&self) -> MappingKind {
        MappingKind::Lagrange
    }

    fn component_of_dof(&self, i: usize) -> usize {
        assert!(
            i < self.support_points.len(),
            "local DoF index {i} out of range for FeQ({})",
            self.degree
        );
        0
    }

    fn support_points(&self) -> &[Point<DIM, T>] {
        &self.support_points
    }

    fn is_continuous(&self) -> bool {
        true
    }

    fn dof_entity(&self, i: usize) -> DofEntity {
        self.entities[i]
    }

    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> T {
        let indices = self.decode_indices(i);
        if comp != 0 {
            return T::zero();
        }
        let mut prod = 1.0_f64;
        for d in 0..DIM {
            let vals = self.basis.values(xi.0[d].to_f64());
            prod *= vals[indices[d]];
        }
        T::from_f64(prod)
    }

    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> Tensor1<DIM, T> {
        let indices = self.decode_indices(i);
        if comp != 0 {
            return Tensor1::zero();
        }
        let mut vals_d = [0.0_f64; DIM];
        let mut derivs_d = [0.0_f64; DIM];
        for d in 0..DIM {
            let x = xi.0[d].to_f64();
            let idx = indices[d];
            vals_d[d] = self.basis.values(x)[idx];
            derivs_d[d] = self.basis.derivatives(x)[idx];
        }
        let mut grad = [T::zero(); DIM];
        for k in 0..DIM {
            let mut g = derivs_d[k];
            for (d, &v) in vals_d.iter().enumerate() {
                if d != k {
                    g *= v;
                }
            }
            grad[k] = T::from_f64(g);
        }
        Tensor1(grad)
    }
}

#[derive(Debug, Clone)]
enum DgqInner<const DIM: usize, T = f64> {
    Constant { support_points: Vec<Point<DIM, T>> },
    Tensor(FeQ<DIM, T>),
}

/// Scalar discontinuous tensor-product finite element `DGQ_p` on `[0, 1]^DIM`
/// (`p >= 0`) with scalar `T`.
#[derive(Debug, Clone)]
pub struct FeDgq<const DIM: usize, T = f64> {
    inner: DgqInner<DIM, T>,
}

impl<const DIM: usize, T: Scalar> FeDgq<DIM, T> {
    /// Construct a discontinuous `DGQ_degree` element on `[0, 1]^DIM` (`degree >= 0`).
    pub fn new(degree: usize) -> Result<Self> {
        let inner = if degree == 0 {
            DgqInner::Constant {
                support_points: vec![Point([T::from_f64(0.5); DIM])],
            }
        } else {
            DgqInner::Tensor(FeQ::new(degree)?)
        };
        Ok(Self { inner })
    }

    /// Polynomial degree per coordinate direction.
    pub fn degree(&self) -> usize {
        match &self.inner {
            DgqInner::Constant { .. } => 0,
            DgqInner::Tensor(fe) => fe.degree(),
        }
    }
}

impl<const DIM: usize, T: Scalar> FiniteElement<DIM, T> for FeDgq<DIM, T> {
    fn topology(&self) -> DofTopology {
        DofTopology {
            per_vertex: 0,
            per_edge: 0,
            per_face: 0,
            per_cell: self.n_dofs_per_cell(),
        }
    }

    fn n_dofs_per_cell(&self) -> usize {
        match &self.inner {
            DgqInner::Constant { support_points } => support_points.len(),
            DgqInner::Tensor(fe) => fe.n_dofs_per_cell(),
        }
    }

    fn n_components(&self) -> usize {
        1
    }

    fn mapping_kind(&self) -> MappingKind {
        MappingKind::Lagrange
    }

    fn component_of_dof(&self, i: usize) -> usize {
        assert!(
            i < self.n_dofs_per_cell(),
            "local DoF index {i} out of range for FeDgq({})",
            self.degree()
        );
        0
    }

    fn support_points(&self) -> &[Point<DIM, T>] {
        match &self.inner {
            DgqInner::Constant { support_points } => support_points,
            DgqInner::Tensor(fe) => fe.support_points(),
        }
    }

    fn is_continuous(&self) -> bool {
        false
    }

    fn dof_entity(&self, i: usize) -> DofEntity {
        assert!(
            i < self.n_dofs_per_cell(),
            "local DoF index {i} out of range for FeDgq({})",
            self.degree()
        );
        DofEntity::Cell(i)
    }

    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> T {
        match &self.inner {
            DgqInner::Constant { .. } => {
                assert!(i == 0, "local DoF index {i} out of range for FeDgq(0)");
                let _ = xi;
                if comp == 0 { T::one() } else { T::zero() }
            }
            DgqInner::Tensor(fe) => fe.shape_value(i, comp, xi),
        }
    }

    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> Tensor1<DIM, T> {
        match &self.inner {
            DgqInner::Constant { .. } => {
                assert!(i == 0, "local DoF index {i} out of range for FeDgq(0)");
                let _ = (comp, xi);
                Tensor1::zero()
            }
            DgqInner::Tensor(fe) => fe.shape_grad(i, comp, xi),
        }
    }
}
