#![forbid(unsafe_code)]

use crate::base::{Point, Scalar, Tensor1};
use crate::fe::{DofEntity, DofTopology, FeQ, FiniteElement, MappingKind, ReferenceCell};
use crate::{Result, error};
use std::fmt;

struct SystemBlock<const DIM: usize, T = f64> {
    fe: Box<dyn FiniteElement<DIM, T>>,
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
pub struct FESystem<const DIM: usize, T = f64> {
    blocks: Vec<SystemBlock<DIM, T>>,
    dofs: Vec<SystemDofMeta>,
    support_points: Vec<Point<DIM, T>>,
    total_components: usize,
    topology: DofTopology,
    all_continuous: bool,
    primary_mapping: MappingKind,
}

impl<const DIM: usize, T> fmt::Debug for FESystem<DIM, T> {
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

impl<const DIM: usize, T: Scalar> FESystem<DIM, T> {
    /// Construct a coupled finite element system from `(base_fe, multiplicity)`
    /// blocks, rejecting empty block lists, zero multiplicities, or invalid
    /// base elements.
    pub fn new(blocks: Vec<(Box<dyn FiniteElement<DIM, T>>, usize)>) -> Result<Self> {
        if blocks.is_empty() {
            return Err(error("FESystem requires at least one base element block"));
        }
        let reference_cell = blocks[0].0.reference_cell();

        let mut total_components = 0usize;
        let mut total_dofs = 0usize;
        let mut topology = DofTopology::default();

        for (fe, mult) in &blocks {
            if *mult == 0 {
                return Err(error("FESystem block multiplicity must be at least 1"));
            }
            if fe.reference_cell() != reference_cell {
                return Err(error(
                    "FESystem blocks must all use the same reference cell",
                ));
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
        let fe = FeQ::<DIM, T>::new(degree)?;
        Self::new(vec![(Box::new(fe), DIM)])
    }

    /// Convenience constructor for the inf-sup stable Taylor-Hood mixed element
    /// `Q_p^DIM x Q_{p-1}` (`velocity_degree >= 2`) for incompressible Stokes flow.
    pub fn taylor_hood(velocity_degree: usize) -> Result<Self> {
        if velocity_degree < 2 {
            return Err(error("Taylor-Hood element requires velocity_degree >= 2"));
        }
        let vel_fe = FeQ::<DIM, T>::new(velocity_degree)?;
        let pres_fe = FeQ::<DIM, T>::new(velocity_degree - 1)?;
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
    pub fn block_element(&self, block: usize) -> &dyn FiniteElement<DIM, T> {
        self.blocks[block].fe.as_ref()
    }
}

impl<const DIM: usize, T: Scalar> FiniteElement<DIM, T> for FESystem<DIM, T> {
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

    fn reference_cell(&self) -> ReferenceCell {
        self.blocks[0].fe.reference_cell()
    }

    fn component_of_dof(&self, i: usize) -> usize {
        self.dofs[i].component
    }

    fn support_points(&self) -> &[Point<DIM, T>] {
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

    fn dof_component_offset(&self, i: usize) -> usize {
        let meta = self.dofs[i];
        let base = self.blocks[meta.block_idx].fe.as_ref();
        meta.comp_offset + base.dof_component_offset(meta.local_dof)
    }

    fn dof_component_count(&self, i: usize) -> usize {
        let meta = self.dofs[i];
        self.blocks[meta.block_idx]
            .fe
            .dof_component_count(meta.local_dof)
    }

    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> T {
        let meta = self.dofs[i];
        let base = self.blocks[meta.block_idx].fe.as_ref();
        let base_comps = base.n_components();
        if comp < meta.comp_offset || comp >= meta.comp_offset + base_comps {
            return T::zero();
        }
        base.shape_value(meta.local_dof, comp - meta.comp_offset, xi)
    }

    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> Tensor1<DIM, T> {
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
    use crate::fe::{FeDgq, FeNedelec, FeRaviartThomas};
    use crate::grid::{local_edge_axis, local_edge_vertices, local_vertex_upper};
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

    /// Every edge-owned DoF must sit on the `GeometryInfo` line carrying the
    /// same index, i.e. the index the triangulation uses for `cell_edges`.
    fn assert_edge_entities_follow_geometry_info<const DIM: usize>(fe: &dyn FiniteElement<DIM>) {
        let n_edges = DIM * (1usize << (DIM - 1));
        let mut seen = BTreeSet::new();
        for i in 0..fe.n_dofs_per_cell() {
            let DofEntity::Edge(edge, _) = fe.dof_entity(i) else {
                continue;
            };
            assert!(edge < n_edges, "edge {edge} out of range");
            seen.insert(edge);
            let [lower, upper] = local_edge_vertices::<DIM>(edge);
            let lower_upper = local_vertex_upper::<DIM>(lower);
            let upper_upper = local_vertex_upper::<DIM>(upper);
            let axis = local_edge_axis::<DIM>(edge);
            let point = fe.support_points()[i];
            for d in 0..DIM {
                if d == axis {
                    // Interior of the edge along its free axis.
                    assert!(
                        point.0[d] > 0.0 && point.0[d] < 1.0,
                        "dof {i} on edge {edge} is not interior along axis {d}"
                    );
                } else {
                    // Fixed coordinate of the line.
                    assert_eq!(lower_upper[d], upper_upper[d]);
                    let expected = if lower_upper[d] { 1.0 } else { 0.0 };
                    assert!(
                        (point.0[d] - expected).abs() < 1e-12,
                        "dof {i} on edge {edge} has coordinate {} on axis {d}, expected {expected}",
                        point.0[d]
                    );
                }
            }
        }
        if fe.topology().per_edge > 0 {
            assert_eq!(seen.len(), n_edges, "every reference edge must own a DoF");
        }
    }

    #[test]
    fn fe_edge_entities_follow_the_geometry_info_line_order() {
        assert_edge_entities_follow_geometry_info(&FeQ::<2>::new(2).unwrap());
        assert_edge_entities_follow_geometry_info(&FeQ::<3>::new(2).unwrap());
        assert_edge_entities_follow_geometry_info(&FeNedelec::<2>::new().unwrap());
        assert_edge_entities_follow_geometry_info(&FeNedelec::<3>::new().unwrap());
        assert_edge_entities_follow_geometry_info(&FeRaviartThomas::<2>::new().unwrap());
        assert_edge_entities_follow_geometry_info(&FeRaviartThomas::<3>::new().unwrap());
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
