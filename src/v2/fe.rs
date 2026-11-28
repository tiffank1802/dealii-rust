//! Dimension-independent finite elements (`FeQ`, `FeDgq`, `FESystem`) on
//! `[0, 1]^DIM` (ADR-0014).
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::high_order::Lagrange1d;
use crate::v2::base::{Point, Tensor1};
use crate::{Result, error};
use std::fmt;

/// Reference-to-physical transformation kind for a finite element's values and
/// derivatives.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum MappingKind {
    /// Standard scalar/vector Lagrange transformation (values preserved).
    Lagrange,
    /// Covariant Piola transformation (`H(curl)`-conforming elements).
    PiolaCovariant,
    /// Contravariant Piola transformation (`H(div)`-conforming elements).
    PiolaContravariant,
}

/// Topological entity on the reference hypercube `[0, 1]^DIM` that owns a
/// local degree of freedom.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum DofEntity {
    /// Owned by reference vertex `v` (`0..2^DIM`).
    Vertex(usize),
    /// Owned by reference edge `e` at within-edge index `k`.
    Edge(usize, usize),
    /// Owned by reference face `f` at within-face index `k`.
    Face(usize, usize),
    /// Owned by the cell interior at within-cell index `k`.
    Cell(usize),
}

/// Number of degrees of freedom associated with each topological entity kind
/// on a single reference cell.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub struct DofTopology {
    /// DoFs located on each vertex.
    pub per_vertex: usize,
    /// DoFs located in the interior of each 1D edge (`DIM >= 2`).
    pub per_edge: usize,
    /// DoFs located in the interior of each 2D face (`DIM >= 3`).
    pub per_face: usize,
    /// DoFs located strictly in the `DIM`-dimensional cell interior.
    pub per_cell: usize,
}

/// Dimension-independent finite element defined on the reference hypercube
/// `[0, 1]^DIM`.
pub trait FiniteElement<const DIM: usize>: Send + Sync {
    /// Distribution of local DoFs over vertices, edges, faces, and cell interior.
    fn topology(&self) -> DofTopology;

    /// Total number of local DoFs on one cell.
    fn n_dofs_per_cell(&self) -> usize;

    /// Number of solution components represented by this element.
    fn n_components(&self) -> usize;

    /// Mapping transformation kind used to push forward values and derivatives.
    fn mapping_kind(&self) -> MappingKind;

    /// Primary solution component owned by local DoF `i`.
    fn component_of_dof(&self, i: usize) -> usize;

    /// Reference coordinates in `[0, 1]^DIM` for every local DoF `0..n_dofs_per_cell()`.
    fn support_points(&self) -> &[Point<DIM>];

    /// Whether all local DoFs of this element are globally continuous across cell interfaces.
    fn is_continuous(&self) -> bool;

    /// Whether local DoF `i` is continuous across cell interfaces.
    fn is_dof_continuous(&self, i: usize) -> bool {
        let _ = i;
        self.is_continuous()
    }

    /// Base element block index that owns local DoF `i`.
    fn dof_block(&self, i: usize) -> usize {
        let _ = i;
        0
    }

    /// Reference topological entity that owns local DoF `i`.
    fn dof_entity(&self, i: usize) -> DofEntity {
        DofEntity::Cell(i)
    }

    /// Mapping transformation kind for local DoF `i`.
    fn dof_mapping_kind(&self, i: usize) -> MappingKind {
        let _ = i;
        self.mapping_kind()
    }

    /// Evaluate component `comp` of local shape function `i` at reference point `xi`.
    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM>) -> f64;

    /// Evaluate the reference gradient of component `comp` of local shape function `i` at `xi`.
    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM>) -> Tensor1<DIM>;
}

/// Compute `FeQ` entity counts per topological entity on `[0, 1]^DIM`.
fn tensor_q_topology<const DIM: usize>(degree: usize) -> DofTopology {
    let interior_1d = degree - 1;
    match DIM {
        1 => DofTopology {
            per_vertex: 1,
            per_edge: 0,
            per_face: 0,
            per_cell: interior_1d,
        },
        2 => DofTopology {
            per_vertex: 1,
            per_edge: interior_1d,
            per_face: 0,
            per_cell: interior_1d * interior_1d,
        },
        3 => DofTopology {
            per_vertex: 1,
            per_edge: interior_1d,
            per_face: interior_1d * interior_1d,
            per_cell: interior_1d * interior_1d * interior_1d,
        },
        _ => unreachable!(),
    }
}

/// Classify a tensor-product index `indices in [0..=degree]^DIM` onto its owning
/// reference hypercube entity.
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
        let edge = free_axis * (1usize << (DIM - 1)) + fixed_bits;
        return DofEntity::Edge(edge, indices[free_axis] - 1);
    }

    if n_int == 2 && DIM == 3 {
        let a0 = interior_axes[0];
        let a1 = interior_axes[1];
        let fixed_axis = 3 - a0 - a1;
        let side = usize::from(indices[fixed_axis] == degree);
        let face = fixed_axis * 2 + side;
        let int_side = degree - 1;
        let local = (indices[a1] - 1) * int_side + (indices[a0] - 1);
        return DofEntity::Face(face, local);
    }

    unreachable!("unsupported dimension or interior axis count")
}

/// Scalar continuous tensor-product Gauss-Lobatto Lagrange finite element
/// `Q_p` on `[0, 1]^DIM` (`1 <= DIM <= 3`, `p >= 1`).
#[derive(Debug, Clone)]
pub struct FeQ<const DIM: usize> {
    degree: usize,
    n_1d: usize,
    basis: Lagrange1d,
    support_points: Vec<Point<DIM>>,
    entities: Vec<DofEntity>,
    topology: DofTopology,
}

impl<const DIM: usize> FeQ<DIM> {
    /// Construct a continuous `Q_degree` element on `[0, 1]^DIM` (`degree >= 1`).
    pub fn new(degree: usize) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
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
            let mut coords = [0.0; DIM];
            for d in 0..DIM {
                let idx_d = rem % n_1d;
                rem /= n_1d;
                indices[d] = idx_d;
                coords[d] = nodes[idx_d];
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

impl<const DIM: usize> FiniteElement<DIM> for FeQ<DIM> {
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

    fn support_points(&self) -> &[Point<DIM>] {
        &self.support_points
    }

    fn is_continuous(&self) -> bool {
        true
    }

    fn dof_entity(&self, i: usize) -> DofEntity {
        self.entities[i]
    }

    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM>) -> f64 {
        let indices = self.decode_indices(i);
        if comp != 0 {
            return 0.0;
        }
        let mut prod = 1.0;
        for d in 0..DIM {
            let vals = self.basis.values(xi.0[d]);
            prod *= vals[indices[d]];
        }
        prod
    }

    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM>) -> Tensor1<DIM> {
        let indices = self.decode_indices(i);
        if comp != 0 {
            return Tensor1::zero();
        }
        let mut vals_d = [0.0; DIM];
        let mut derivs_d = [0.0; DIM];
        for d in 0..DIM {
            let idx = indices[d];
            vals_d[d] = self.basis.values(xi.0[d])[idx];
            derivs_d[d] = self.basis.derivatives(xi.0[d])[idx];
        }
        let mut grad = [0.0; DIM];
        for k in 0..DIM {
            let mut g = derivs_d[k];
            for (d, &v) in vals_d.iter().enumerate() {
                if d != k {
                    g *= v;
                }
            }
            grad[k] = g;
        }
        Tensor1(grad)
    }
}

#[derive(Debug, Clone)]
enum DgqInner<const DIM: usize> {
    Constant { support_points: Vec<Point<DIM>> },
    Tensor(FeQ<DIM>),
}

/// Scalar discontinuous tensor-product finite element `DGQ_p` on `[0, 1]^DIM`
/// (`1 <= DIM <= 3`, `p >= 0`).
#[derive(Debug, Clone)]
pub struct FeDgq<const DIM: usize> {
    inner: DgqInner<DIM>,
}

impl<const DIM: usize> FeDgq<DIM> {
    /// Construct a discontinuous `DGQ_degree` element on `[0, 1]^DIM` (`degree >= 0`).
    pub fn new(degree: usize) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        let inner = if degree == 0 {
            DgqInner::Constant {
                support_points: vec![Point([0.5; DIM])],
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

impl<const DIM: usize> FiniteElement<DIM> for FeDgq<DIM> {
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

    fn support_points(&self) -> &[Point<DIM>] {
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

    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM>) -> f64 {
        match &self.inner {
            DgqInner::Constant { .. } => {
                assert!(i == 0, "local DoF index {i} out of range for FeDgq(0)");
                let _ = xi;
                if comp == 0 { 1.0 } else { 0.0 }
            }
            DgqInner::Tensor(fe) => fe.shape_value(i, comp, xi),
        }
    }

    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM>) -> Tensor1<DIM> {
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

struct SystemBlock<const DIM: usize> {
    fe: Box<dyn FiniteElement<DIM>>,
    multiplicity: usize,
}

#[derive(Debug, Copy, Clone)]
struct SystemDofMeta {
    block_idx: usize,
    local_dof: usize,
    comp_offset: usize,
    component: usize,
    continuous: bool,
    entity: DofEntity,
    mapping_kind: MappingKind,
}

/// Arbitrary multi-field Cartesian-product finite element system analogous to
/// deal.II's `FESystem<dim>`.
///
/// Local DoFs are ordered by `(block_idx, copy_idx, base_local_dof)`.
pub struct FESystem<const DIM: usize> {
    blocks: Vec<SystemBlock<DIM>>,
    dofs: Vec<SystemDofMeta>,
    support_points: Vec<Point<DIM>>,
    total_components: usize,
    topology: DofTopology,
    all_continuous: bool,
    primary_mapping: MappingKind,
}

impl<const DIM: usize> fmt::Debug for FESystem<DIM> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FESystem")
            .field("n_blocks", &self.blocks.len())
            .field("n_dofs_per_cell", &self.dofs.len())
            .field("n_components", &self.total_components)
            .field("topology", &self.topology)
            .field("all_continuous", &self.all_continuous)
            .field("primary_mapping", &self.primary_mapping)
            .finish()
    }
}

impl<const DIM: usize> FESystem<DIM> {
    /// Construct a coupled finite element system from `(base_fe, multiplicity)`
    /// blocks, rejecting empty block lists, zero multiplicities, or invalid
    /// base elements.
    pub fn new(blocks: Vec<(Box<dyn FiniteElement<DIM>>, usize)>) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        if blocks.is_empty() {
            return Err(error("FESystem requires at least one base element block"));
        }

        let mut total_components = 0usize;
        let mut total_dofs = 0usize;
        let mut topology = DofTopology::default();

        for (fe, mult) in &blocks {
            if *mult == 0 {
                return Err(error("FESystem block multiplicity must be at least 1"));
            }
            let base_comps = fe.n_components();
            let base_dofs = fe.n_dofs_per_cell();
            if base_comps == 0 || base_dofs == 0 {
                return Err(error(
                    "FESystem base element must have positive component and DoF counts",
                ));
            }
            if fe.support_points().len() != base_dofs {
                return Err(error(
                    "FESystem base element support_points length does not match n_dofs_per_cell",
                ));
            }

            let block_comps = base_comps
                .checked_mul(*mult)
                .ok_or_else(|| error("FESystem component count overflow"))?;
            total_components = total_components
                .checked_add(block_comps)
                .ok_or_else(|| error("FESystem component count overflow"))?;

            let block_dofs = base_dofs
                .checked_mul(*mult)
                .ok_or_else(|| error("FESystem DoF count overflow"))?;
            total_dofs = total_dofs
                .checked_add(block_dofs)
                .ok_or_else(|| error("FESystem DoF count overflow"))?;

            let base_topo = fe.topology();
            topology.per_vertex = base_topo
                .per_vertex
                .checked_mul(*mult)
                .and_then(|v| topology.per_vertex.checked_add(v))
                .ok_or_else(|| error("FESystem vertex DoF topology overflow"))?;
            topology.per_edge = base_topo
                .per_edge
                .checked_mul(*mult)
                .and_then(|v| topology.per_edge.checked_add(v))
                .ok_or_else(|| error("FESystem edge DoF topology overflow"))?;
            topology.per_face = base_topo
                .per_face
                .checked_mul(*mult)
                .and_then(|v| topology.per_face.checked_add(v))
                .ok_or_else(|| error("FESystem face DoF topology overflow"))?;
            topology.per_cell = base_topo
                .per_cell
                .checked_mul(*mult)
                .and_then(|v| topology.per_cell.checked_add(v))
                .ok_or_else(|| error("FESystem cell DoF topology overflow"))?;
        }

        let primary_mapping = blocks[0].0.mapping_kind();
        let mut sys_blocks = Vec::with_capacity(blocks.len());
        let mut dofs = Vec::with_capacity(total_dofs);
        let mut support_points = Vec::with_capacity(total_dofs);
        let mut comp_cursor = 0usize;
        let mut all_continuous = true;

        for (block_idx, (fe, mult)) in blocks.into_iter().enumerate() {
            let base_comps = fe.n_components();
            let base_dofs = fe.n_dofs_per_cell();
            let pts = fe.support_points();
            for _copy_idx in 0..mult {
                for (local_dof, &pt) in pts.iter().enumerate().take(base_dofs) {
                    let continuous = fe.is_dof_continuous(local_dof);
                    all_continuous &= continuous;
                    support_points.push(pt);
                    dofs.push(SystemDofMeta {
                        block_idx,
                        local_dof,
                        comp_offset: comp_cursor,
                        component: comp_cursor + fe.component_of_dof(local_dof),
                        continuous,
                        entity: fe.dof_entity(local_dof),
                        mapping_kind: fe.dof_mapping_kind(local_dof),
                    });
                }
                comp_cursor += base_comps;
            }
            sys_blocks.push(SystemBlock {
                fe,
                multiplicity: mult,
            });
        }

        Ok(Self {
            blocks: sys_blocks,
            dofs,
            support_points,
            total_components,
            topology,
            all_continuous,
            primary_mapping,
        })
    }

    /// Convenience constructor for a `DIM`-component continuous vector Lagrange
    /// element `(FeQ<DIM>(degree))^DIM` (e.g., linear elasticity).
    pub fn vector_q(degree: usize) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        let fe = FeQ::<DIM>::new(degree)?;
        Self::new(vec![(Box::new(fe), DIM)])
    }

    /// Convenience constructor for the inf-sup stable Taylor-Hood mixed element
    /// `Q_p^DIM x Q_{p-1}` (`velocity_degree >= 2`) for incompressible Stokes flow.
    pub fn taylor_hood(velocity_degree: usize) -> Result<Self> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        if velocity_degree < 2 {
            return Err(error("Taylor-Hood element requires velocity_degree >= 2"));
        }
        let vel_fe = FeQ::<DIM>::new(velocity_degree)?;
        let pres_fe = FeQ::<DIM>::new(velocity_degree - 1)?;
        Self::new(vec![(Box::new(vel_fe), DIM), (Box::new(pres_fe), 1)])
    }

    /// Number of base element blocks in this system.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Multiplicity of base element block `block`.
    pub fn block_multiplicity(&self, block: usize) -> usize {
        self.blocks[block].multiplicity
    }

    /// Borrow the base finite element for `block`.
    pub fn block_element(&self, block: usize) -> &dyn FiniteElement<DIM> {
        self.blocks[block].fe.as_ref()
    }
}

impl<const DIM: usize> FiniteElement<DIM> for FESystem<DIM> {
    fn topology(&self) -> DofTopology {
        self.topology
    }

    fn n_dofs_per_cell(&self) -> usize {
        self.dofs.len()
    }

    fn n_components(&self) -> usize {
        self.total_components
    }

    fn mapping_kind(&self) -> MappingKind {
        self.primary_mapping
    }

    fn component_of_dof(&self, i: usize) -> usize {
        self.dofs[i].component
    }

    fn support_points(&self) -> &[Point<DIM>] {
        &self.support_points
    }

    fn is_continuous(&self) -> bool {
        self.all_continuous
    }

    fn is_dof_continuous(&self, i: usize) -> bool {
        self.dofs[i].continuous
    }

    fn dof_block(&self, i: usize) -> usize {
        self.dofs[i].block_idx
    }

    fn dof_entity(&self, i: usize) -> DofEntity {
        self.dofs[i].entity
    }

    fn dof_mapping_kind(&self, i: usize) -> MappingKind {
        self.dofs[i].mapping_kind
    }

    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM>) -> f64 {
        let meta = self.dofs[i];
        let base = self.blocks[meta.block_idx].fe.as_ref();
        let base_comps = base.n_components();
        if comp < meta.comp_offset || comp >= meta.comp_offset + base_comps {
            return 0.0;
        }
        base.shape_value(meta.local_dof, comp - meta.comp_offset, xi)
    }

    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM>) -> Tensor1<DIM> {
        let meta = self.dofs[i];
        let base = self.blocks[meta.block_idx].fe.as_ref();
        let base_comps = base.n_components();
        if comp < meta.comp_offset || comp >= meta.comp_offset + base_comps {
            return Tensor1::zero();
        }
        base.shape_grad(meta.local_dof, comp - meta.comp_offset, xi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::{Point2, Point3};
    use crate::high_order::{FeQ2d, FeQ3d};
    use std::collections::BTreeSet;

    fn assert_fe_kronecker_and_unity<const DIM: usize>(
        fe: &dyn FiniteElement<DIM>,
        xi: Point<DIM>,
    ) {
        let n_dofs = fe.n_dofs_per_cell();
        let n_comp = fe.n_components();
        let pts = fe.support_points();
        assert_eq!(pts.len(), n_dofs);

        // Kronecker delta at support points: L_j(phi_i) = phi_i[comp(j)](x_j) == delta_{ij}.
        for (j, &p) in pts.iter().enumerate() {
            let comp_j = fe.component_of_dof(j);
            for i in 0..n_dofs {
                let expected = if i == j { 1.0 } else { 0.0 };
                let val = fe.shape_value(i, comp_j, p);
                assert!(
                    (val - expected).abs() < 1e-12,
                    "Kronecker delta mismatch at dof ({i},{j}) comp {comp_j}: got {val}, expected {expected}"
                );
            }
        }

        // Partition of unity per component at interior point `xi`.
        for comp in 0..n_comp {
            let mut val_sum = 0.0;
            let mut grad_sum = Tensor1::<DIM>::zero();
            for i in 0..n_dofs {
                val_sum += fe.shape_value(i, comp, xi);
                grad_sum = grad_sum + fe.shape_grad(i, comp, xi);
            }
            assert!(
                (val_sum - 1.0).abs() < 1e-12,
                "partition of unity failed for comp {comp}: sum = {val_sum}"
            );
            assert!(
                grad_sum.norm() < 1e-11,
                "gradient sum non-zero for comp {comp}: {:?}",
                grad_sum
            );
        }

        // Out-of-range components evaluate to zero.
        for i in 0..n_dofs {
            assert_eq!(fe.shape_value(i, n_comp, xi), 0.0);
            assert_eq!(fe.shape_grad(i, n_comp, xi), Tensor1::zero());
        }
    }

    fn assert_fe_grad_matches_fd<const DIM: usize>(fe: &dyn FiniteElement<DIM>, xi: Point<DIM>) {
        let h = 1e-7;
        for i in 0..fe.n_dofs_per_cell() {
            for comp in 0..fe.n_components() {
                let g = fe.shape_grad(i, comp, xi);
                for d in 0..DIM {
                    let mut p_plus = xi.0;
                    let mut p_minus = xi.0;
                    p_plus[d] += h;
                    p_minus[d] -= h;
                    let fd = (fe.shape_value(i, comp, Point(p_plus))
                        - fe.shape_value(i, comp, Point(p_minus)))
                        / (2.0 * h);
                    assert!(
                        (g.0[d] - fd).abs() < 1e-7,
                        "grad mismatch dof {i} comp {comp} axis {d}: analytic {}, fd {fd}",
                        g.0[d]
                    );
                }
            }
        }
    }

    #[test]
    fn fe_q_rejects_degree_zero_and_matches_properties_1d_2d_3d() {
        assert!(FeQ::<1>::new(0).is_err());
        assert!(FeQ::<2>::new(0).is_err());
        assert!(FeQ::<3>::new(0).is_err());

        for degree in 1..=3 {
            let fe1 = FeQ::<1>::new(degree).unwrap();
            assert_eq!(fe1.n_dofs_per_cell(), degree + 1);
            assert_eq!(fe1.n_components(), 1);
            assert_eq!(fe1.mapping_kind(), MappingKind::Lagrange);
            assert!(fe1.is_continuous());
            assert_fe_kronecker_and_unity(&fe1, Point([0.37]));
            assert_fe_grad_matches_fd(&fe1, Point([0.37]));

            let fe2 = FeQ::<2>::new(degree).unwrap();
            assert_eq!(fe2.n_dofs_per_cell(), (degree + 1).pow(2));
            assert_fe_kronecker_and_unity(&fe2, Point([0.31, 0.73]));
            assert_fe_grad_matches_fd(&fe2, Point([0.31, 0.73]));

            let fe3 = FeQ::<3>::new(degree).unwrap();
            assert_eq!(fe3.n_dofs_per_cell(), (degree + 1).pow(3));
            assert_fe_kronecker_and_unity(&fe3, Point([0.23, 0.47, 0.81]));
            assert_fe_grad_matches_fd(&fe3, Point([0.23, 0.47, 0.81]));
        }
    }

    #[test]
    fn fe_q_matches_v1_feq2d_and_feq3d() {
        for degree in 1..=3 {
            let v2_2d = FeQ::<2>::new(degree).unwrap();
            let v1_2d = FeQ2d::new(degree).unwrap();
            assert_eq!(v2_2d.n_dofs_per_cell(), v1_2d.dof_count());
            let p2 = Point2::new(0.29, 0.61).unwrap();
            let vals_v1 = v1_2d.shape_values(p2);
            let grads_v1 = v1_2d.reference_gradients(p2);
            for i in 0..v2_2d.n_dofs_per_cell() {
                assert!((v2_2d.shape_value(i, 0, Point([0.29, 0.61])) - vals_v1[i]).abs() < 1e-13);
                let g = v2_2d.shape_grad(i, 0, Point([0.29, 0.61]));
                assert!((g.0[0] - grads_v1[i][0]).abs() < 1e-12);
                assert!((g.0[1] - grads_v1[i][1]).abs() < 1e-12);
            }

            let v2_3d = FeQ::<3>::new(degree).unwrap();
            let v1_3d = FeQ3d::new(degree).unwrap();
            assert_eq!(v2_3d.n_dofs_per_cell(), v1_3d.dof_count());
            let p3 = Point3::new(0.19, 0.53, 0.77).unwrap();
            let vals_v1_3 = v1_3d.shape_values(p3);
            let grads_v1_3 = v1_3d.reference_gradients(p3);
            for i in 0..v2_3d.n_dofs_per_cell() {
                assert!(
                    (v2_3d.shape_value(i, 0, Point([0.19, 0.53, 0.77])) - vals_v1_3[i]).abs()
                        < 1e-13
                );
                let g = v2_3d.shape_grad(i, 0, Point([0.19, 0.53, 0.77]));
                assert!((g.0[0] - grads_v1_3[i][0]).abs() < 1e-12);
                assert!((g.0[1] - grads_v1_3[i][1]).abs() < 1e-12);
                assert!((g.0[2] - grads_v1_3[i][2]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn fe_q_topology_and_entities_are_bijective() {
        for degree in 1..=3 {
            let fe1 = FeQ::<1>::new(degree).unwrap();
            let t1 = fe1.topology();
            assert_eq!(2 * t1.per_vertex + t1.per_cell, fe1.n_dofs_per_cell());
            let set1: BTreeSet<_> = (0..fe1.n_dofs_per_cell())
                .map(|i| match fe1.dof_entity(i) {
                    DofEntity::Vertex(v) => (0usize, v, 0usize),
                    DofEntity::Cell(k) => (3, 0, k),
                    _ => panic!("unexpected entity in 1D"),
                })
                .collect();
            assert_eq!(set1.len(), fe1.n_dofs_per_cell());

            let fe2 = FeQ::<2>::new(degree).unwrap();
            let t2 = fe2.topology();
            assert_eq!(
                4 * t2.per_vertex + 4 * t2.per_edge + t2.per_cell,
                fe2.n_dofs_per_cell()
            );
            let set2: BTreeSet<_> = (0..fe2.n_dofs_per_cell())
                .map(|i| match fe2.dof_entity(i) {
                    DofEntity::Vertex(v) => (0usize, v, 0usize),
                    DofEntity::Edge(e, k) => (1, e, k),
                    DofEntity::Cell(k) => (3, 0, k),
                    DofEntity::Face(..) => panic!("unexpected face in 2D"),
                })
                .collect();
            assert_eq!(set2.len(), fe2.n_dofs_per_cell());

            let fe3 = FeQ::<3>::new(degree).unwrap();
            let t3 = fe3.topology();
            assert_eq!(
                8 * t3.per_vertex + 12 * t3.per_edge + 6 * t3.per_face + t3.per_cell,
                fe3.n_dofs_per_cell()
            );
            let set3: BTreeSet<_> = (0..fe3.n_dofs_per_cell())
                .map(|i| match fe3.dof_entity(i) {
                    DofEntity::Vertex(v) => (0usize, v, 0usize),
                    DofEntity::Edge(e, k) => (1, e, k),
                    DofEntity::Face(f, k) => (2, f, k),
                    DofEntity::Cell(k) => (3, 0, k),
                })
                .collect();
            assert_eq!(set3.len(), fe3.n_dofs_per_cell());
        }
    }

    #[test]
    fn fe_dgq_supports_degree_zero_and_higher() {
        let dg0 = FeDgq::<2>::new(0).unwrap();
        assert_eq!(dg0.degree(), 0);
        assert_eq!(dg0.n_dofs_per_cell(), 1);
        assert!(!dg0.is_continuous());
        assert!(!dg0.is_dof_continuous(0));
        assert_eq!(dg0.support_points(), &[Point([0.5, 0.5])]);
        assert_eq!(
            dg0.topology(),
            DofTopology {
                per_vertex: 0,
                per_edge: 0,
                per_face: 0,
                per_cell: 1,
            }
        );
        assert_eq!(dg0.dof_entity(0), DofEntity::Cell(0));
        assert_eq!(dg0.shape_value(0, 0, Point([0.1, 0.9])), 1.0);
        assert_eq!(dg0.shape_value(0, 1, Point([0.1, 0.9])), 0.0);
        assert_eq!(dg0.shape_grad(0, 0, Point([0.1, 0.9])), Tensor1::zero());

        let dg2 = FeDgq::<3>::new(2).unwrap();
        assert_eq!(dg2.degree(), 2);
        assert_eq!(dg2.n_dofs_per_cell(), 27);
        assert!(!dg2.is_continuous());
        assert_eq!(
            dg2.topology(),
            DofTopology {
                per_vertex: 0,
                per_edge: 0,
                per_face: 0,
                per_cell: 27,
            }
        );
        assert_fe_kronecker_and_unity(&dg2, Point([0.2, 0.4, 0.8]));
        assert_fe_grad_matches_fd(&dg2, Point([0.2, 0.4, 0.8]));
    }

    #[test]
    fn fe_system_vector_q_taylor_hood_and_mixed_continuity() {
        assert!(FESystem::<2>::new(vec![]).is_err());
        let bad_q = FeQ::<2>::new(1).unwrap();
        assert!(FESystem::<2>::new(vec![(Box::new(bad_q), 0)]).is_err());
        assert!(FESystem::<2>::taylor_hood(1).is_err());

        let vec_q = FESystem::<2>::vector_q(2).unwrap();
        assert_eq!(vec_q.n_components(), 2);
        assert_eq!(vec_q.n_dofs_per_cell(), 18);
        assert!(vec_q.is_continuous());
        for i in 0..9 {
            assert_eq!(vec_q.component_of_dof(i), 0);
            assert_eq!(vec_q.dof_block(i), 0);
        }
        for i in 9..18 {
            assert_eq!(vec_q.component_of_dof(i), 1);
            assert_eq!(vec_q.dof_block(i), 0);
        }
        assert_fe_kronecker_and_unity(&vec_q, Point([0.27, 0.63]));
        assert_fe_grad_matches_fd(&vec_q, Point([0.27, 0.63]));

        let th3 = FESystem::<3>::taylor_hood(2).unwrap();
        assert_eq!(th3.n_blocks(), 2);
        assert_eq!(th3.block_multiplicity(0), 3);
        assert_eq!(th3.block_multiplicity(1), 1);
        assert_eq!(th3.n_components(), 4);
        assert_eq!(th3.n_dofs_per_cell(), 3 * 27 + 8);
        assert_eq!(
            th3.topology(),
            DofTopology {
                per_vertex: 4,
                per_edge: 3,
                per_face: 3,
                per_cell: 3,
            }
        );
        for i in 0..81 {
            assert_eq!(th3.dof_block(i), 0);
            assert_eq!(th3.component_of_dof(i), i / 27);
        }
        for i in 81..89 {
            assert_eq!(th3.dof_block(i), 1);
            assert_eq!(th3.component_of_dof(i), 3);
        }
        assert_fe_kronecker_and_unity(&th3, Point([0.17, 0.41, 0.83]));

        let mixed = FESystem::<2>::new(vec![
            (Box::new(FeQ::<2>::new(1).unwrap()), 1),
            (Box::new(FeDgq::<2>::new(0).unwrap()), 1),
        ])
        .unwrap();
        assert_eq!(mixed.n_dofs_per_cell(), 5);
        assert_eq!(mixed.n_components(), 2);
        assert!(!mixed.is_continuous());
        for i in 0..4 {
            assert!(mixed.is_dof_continuous(i));
            assert_eq!(mixed.dof_block(i), 0);
            assert_eq!(mixed.component_of_dof(i), 0);
        }
        assert!(!mixed.is_dof_continuous(4));
        assert_eq!(mixed.dof_block(4), 1);
        assert_eq!(mixed.component_of_dof(4), 1);
        assert_fe_kronecker_and_unity(&mixed, Point([0.33, 0.71]));
    }
}
