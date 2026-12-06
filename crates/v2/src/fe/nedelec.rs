#![forbid(unsafe_code)]

use crate::base::{Point, Scalar, Tensor1, gauss_legendre_1d};
use crate::fe::hierarchical::{basis_derivative, basis_value, validate_order};
use crate::fe::{DofEntity, DofTopology, FiniteElement, MappingKind};
use crate::grid::local_edge_from_axis_fixed;
use crate::{Result, error};

/// Nedelec finite element `ND_order` on the reference hypercube `[0, 1]^DIM`
/// (`DIM >= 2`) with scalar `T`.
///
/// `ND_0` (the lowest order, returned by [`Self::new`]) is the conforming
/// `H(curl)` element whose local DoFs are the line integrals
/// `\int_e v . t ds` along the `DIM * 2^(DIM-1)` reference edges. The shape
/// function of an edge pointing along axis `d` has a single nonzero component
/// `d`, is constant along `d`, and is multilinear in the remaining coordinates.
/// Edge `e` follows the canonical `GeometryInfo` line order of [`crate::grid`]
/// (see [`local_edge_vertices`](crate::grid::local_edge_vertices)): in 2D the
/// lines are `2 * normal_axis + side`; in 3D they are face-major, the four lines
/// of `z = 0` then `z = 1` in 2D order, then the vertical lines.
///
/// # Higher order
///
/// [`Self::with_order`] additionally supports `ND_1` and `ND_2` in `DIM = 2`
/// and `3`. The
/// polynomial space is the tensor-product first family: component `d` is a
/// polynomial of degree at most `order` in `x_d` and at most `order + 1` in
/// every other coordinate, i.e. `Q_{1,2,2}` for `d = 0` in 3D. It has
/// `DIM * (order + 1) * (order + 2)^(DIM - 1)` local DoFs: `order + 1` per
/// edge, `2 * order * (order + 1)` per face (`DIM >= 3`), and
/// `DIM * (order + 1) * order^(DIM - 1)` in the cell interior.
///
/// The basis is a hierarchical tensor product of 1D polynomial bases: a DoF of
/// component `d` whose interior-index axes are `S` belongs to the entity
/// spanned by `{d} union S`; all other axes carry endpoint indices and fix the
/// entity's side. Consequently the tangential trace on a face only involves DoFs
/// attached to the closure of that face, which is what makes the element
/// `H(curl)`-conforming.
#[derive(Debug, Clone)]
pub struct FeNedelec<const DIM: usize, T = f64> {
    order: usize,
    topology: DofTopology,
    support_points: Vec<Point<DIM, T>>,
    entities: Vec<DofEntity>,
    axes: Vec<usize>,
    indices: Vec<[usize; DIM]>,
}

impl<const DIM: usize, T: Scalar> FeNedelec<DIM, T> {
    /// Construct the lowest-order element `ND_0` on `[0, 1]^DIM` (`DIM >= 2`).
    pub fn new() -> Result<Self> {
        Self::with_order(0)
    }

    /// Construct `ND_order` on `[0, 1]^DIM` (`DIM >= 2`, `order` in `0..=2`).
    ///
    /// Order `0` reproduces [`Self::new`] exactly, including DoF ordering and
    /// support points. Orders `1` and `2` are available for `DIM = 2` and `3`
    /// only.
    pub fn with_order(order: usize) -> Result<Self> {
        if DIM < 2 {
            return Err(error("FeNedelec requires DIM >= 2"));
        }
        validate_order(order, DIM, "FeNedelec")?;

        let shift = u32::try_from(DIM - 1)
            .map_err(|_| error("FeNedelec dimension exceeds the supported range"))?;
        let edges_per_axis = 1usize
            .checked_shl(shift)
            .ok_or_else(|| error("FeNedelec edge count overflow"))?;
        let n_edges = DIM
            .checked_mul(edges_per_axis)
            .ok_or_else(|| error("FeNedelec DoF count overflow"))?;
        let n_faces = if DIM >= 3 { DIM * 2 } else { 0 };
        let per_component = (order + 1)
            .checked_mul(
                (order + 2)
                    .checked_pow(shift)
                    .ok_or_else(|| error("FeNedelec DoF count overflow"))?,
            )
            .ok_or_else(|| error("FeNedelec DoF count overflow"))?;
        let n_dofs = DIM
            .checked_mul(per_component)
            .ok_or_else(|| error("FeNedelec DoF count overflow"))?;

        let per_edge = order + 1;
        let per_face = if DIM >= 3 { 2 * order * (order + 1) } else { 0 };
        let per_cell = if order == 0 {
            0
        } else {
            DIM * (order + 1) * order.pow(shift)
        };
        let topology = DofTopology {
            per_vertex: 0,
            per_edge,
            per_face,
            per_cell,
        };

        let edge_rule = gauss_legendre_1d(per_edge)?;
        let face_rule = if per_face > 0 {
            Some(gauss_legendre_1d(per_face)?)
        } else {
            None
        };
        let cell_rule = if per_cell > 0 {
            Some(gauss_legendre_1d(per_cell)?)
        } else {
            None
        };

        let mut support_points = Vec::with_capacity(n_dofs);
        let mut entities = Vec::with_capacity(n_dofs);
        let mut axes = Vec::with_capacity(n_dofs);
        let mut indices = Vec::with_capacity(n_dofs);
        let mut edge_counter = vec![0usize; n_edges];
        let mut face_counter = vec![0usize; n_faces];
        let mut cell_counter = 0usize;

        for axis in 0..DIM {
            let mut radices = [1usize; DIM];
            for (a, radix) in radices.iter_mut().enumerate() {
                let degree = if a == axis { order } else { order + 1 };
                *radix = degree + 1;
            }
            let component_dofs: usize = radices.iter().product();
            for linear in 0..component_dofs {
                let mut dof_indices = [0usize; DIM];
                let mut rem = linear;
                for (a, index) in dof_indices.iter_mut().enumerate() {
                    *index = rem % radices[a];
                    rem /= radices[a];
                }

                // Entity axes: the component axis plus every axis carrying an
                // interior (bubble) index. Endpoint indices on the remaining
                // axes fix the entity's side.
                let mut in_entity = [false; DIM];
                in_entity[axis] = true;
                for a in 0..DIM {
                    if a != axis && dof_indices[a] >= 2 {
                        in_entity[a] = true;
                    }
                }
                let entity_axes: Vec<usize> = (0..DIM).filter(|&a| in_entity[a]).collect();
                let mut coords = [T::from_f64(0.5); DIM];

                let entity = match entity_axes.len() {
                    1 => {
                        let mut fixed_bits = 0usize;
                        let mut bit = 0usize;
                        for a in 0..DIM {
                            if a == axis {
                                continue;
                            }
                            if dof_indices[a] == 1 {
                                fixed_bits |= 1usize << bit;
                            }
                            bit += 1;
                            coords[a] = T::from_f64(dof_indices[a] as f64);
                        }
                        // Number edges like the triangulation: GeometryInfo
                        // line order, not tensor-product order.
                        let edge = local_edge_from_axis_fixed::<DIM>(axis, fixed_bits);
                        let within = edge_counter[edge];
                        edge_counter[edge] += 1;
                        coords[axis] = T::from_f64(edge_rule[within].point);
                        DofEntity::Edge(edge, within)
                    }
                    2 if DIM == 2 => {
                        let within = cell_counter;
                        cell_counter += 1;
                        coords[0] =
                            T::from_f64(cell_rule.as_ref().expect("cell rule")[within].point);
                        DofEntity::Cell(within)
                    }
                    2 => {
                        let normal = (0..DIM)
                            .find(|&a| !in_entity[a])
                            .expect("2D face has one normal axis");
                        let side = dof_indices[normal];
                        let face = normal * 2 + side;
                        let within = face_counter[face];
                        face_counter[face] += 1;
                        coords[normal] = T::from_f64(side as f64);
                        coords[entity_axes[0]] =
                            T::from_f64(face_rule.as_ref().expect("face rule")[within].point);
                        DofEntity::Face(face, within)
                    }
                    _ => {
                        let within = cell_counter;
                        cell_counter += 1;
                        coords[0] =
                            T::from_f64(cell_rule.as_ref().expect("cell rule")[within].point);
                        DofEntity::Cell(within)
                    }
                };

                support_points.push(Point::new(coords)?);
                entities.push(entity);
                axes.push(axis);
                indices.push(dof_indices);
            }
        }

        debug_assert_eq!(support_points.len(), n_dofs);
        Ok(Self {
            order,
            topology,
            support_points,
            entities,
            axes,
            indices,
        })
    }

    /// Polynomial order of the element (`0` = lowest order).
    pub fn order(&self) -> usize {
        self.order
    }

    /// Assert that local DoF `i` exists.
    fn check_index(&self, i: usize) {
        assert!(
            i < self.axes.len(),
            "local DoF index {i} out of range for FeNedelec({})",
            self.order
        );
    }

    /// Polynomial degree of the 1D factor along `axis` for component `component`.
    fn degree(&self, component: usize, axis: usize) -> usize {
        if axis == component {
            self.order
        } else {
            self.order + 1
        }
    }
}

impl<const DIM: usize, T: Scalar> FiniteElement<DIM, T> for FeNedelec<DIM, T> {
    fn topology(&self) -> DofTopology {
        self.topology
    }

    fn n_dofs_per_cell(&self) -> usize {
        self.support_points.len()
    }

    fn n_components(&self) -> usize {
        DIM
    }

    fn mapping_kind(&self) -> MappingKind {
        MappingKind::PiolaCovariant
    }

    fn component_of_dof(&self, i: usize) -> usize {
        self.check_index(i);
        self.axes[i]
    }

    fn support_points(&self) -> &[Point<DIM, T>] {
        &self.support_points
    }

    fn is_continuous(&self) -> bool {
        true
    }

    fn dof_entity(&self, i: usize) -> DofEntity {
        self.check_index(i);
        self.entities[i]
    }

    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> T {
        self.check_index(i);
        let axis = self.axes[i];
        if comp != axis {
            return T::zero();
        }
        let mut product = 1.0_f64;
        for a in 0..DIM {
            let degree = self.degree(axis, a);
            product *= basis_value(degree, self.indices[i][a], xi.0[a].to_f64());
        }
        T::from_f64(product)
    }

    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> Tensor1<DIM, T> {
        self.check_index(i);
        let axis = self.axes[i];
        let mut grad = [T::zero(); DIM];
        if comp != axis {
            return Tensor1(grad);
        }
        for (k, slot) in grad.iter_mut().enumerate() {
            let mut value = 1.0_f64;
            for a in 0..DIM {
                let degree = self.degree(axis, a);
                value *= if a == k {
                    basis_derivative(degree, self.indices[i][a], xi.0[a].to_f64())
                } else {
                    basis_value(degree, self.indices[i][a], xi.0[a].to_f64())
                };
            }
            *slot = T::from_f64(value);
        }
        Tensor1(grad)
    }
}
