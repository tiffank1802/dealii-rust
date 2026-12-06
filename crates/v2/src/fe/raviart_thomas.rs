#![forbid(unsafe_code)]

use crate::base::{Point, Scalar, Tensor1, gauss_legendre_1d};
use crate::fe::hierarchical::{basis_derivative, basis_value, validate_order};
use crate::fe::{DofEntity, DofTopology, FiniteElement, MappingKind};
use crate::{Result, error};

/// Raviart-Thomas finite element `RT_order` on the reference hypercube
/// `[0, 1]^DIM` (`DIM >= 2`) with scalar `T`.
///
/// `RT_0` (the lowest order, returned by [`Self::new`]) is the conforming
/// `H(div)` element whose local DoFs are the normal fluxes
/// `\int_f v . n dA` through the `2 * DIM` reference faces, with reference
/// normal `+e_axis` on every face. The shape function of a face with normal
/// axis `d` has a single nonzero component `d` that is linear in `x_d` and
/// independent of the other coordinates. In `DIM = 2` faces are edges numbered
/// in the canonical `GeometryInfo` line order of [`crate::grid`]
/// (`2 * normal_axis + side`); in `DIM >= 3` the face index is
/// `2 * axis + side`.
///
/// # Higher order
///
/// [`Self::with_order`] additionally supports `RT_1` and `RT_2` in `DIM = 2`
/// and `3`. The
/// polynomial space is the tensor-product first family: component `d` is a
/// polynomial of degree at most `order + 1` in `x_d` and at most `order` in
/// every other coordinate, i.e. `Q_{2,1,1}` for `d = 0` in 3D. It has
/// `DIM * (order + 2) * (order + 1)^(DIM - 1)` local DoFs: `(order + 1)^(DIM-1)`
/// per face, and `DIM * order * (order + 1)^(DIM - 1)` in the cell interior.
///
/// The basis is a hierarchical tensor product of 1D polynomial bases. A DoF of
/// component `d` with an interior (bubble) index along `d` is a cell-interior
/// DoF; every other DoF of component `d` belongs to the face normal to `d` on
/// the side selected by its endpoint index. Hence the normal trace on a face only
/// involves DoFs attached to that face, which is what makes the element
/// `H(div)`-conforming.
#[derive(Debug, Clone)]
pub struct FeRaviartThomas<const DIM: usize, T = f64> {
    order: usize,
    topology: DofTopology,
    support_points: Vec<Point<DIM, T>>,
    entities: Vec<DofEntity>,
    axes: Vec<usize>,
    indices: Vec<[usize; DIM]>,
}

impl<const DIM: usize, T: Scalar> FeRaviartThomas<DIM, T> {
    /// Construct the lowest-order element `RT_0` on `[0, 1]^DIM` (`DIM >= 2`).
    pub fn new() -> Result<Self> {
        Self::with_order(0)
    }

    /// Construct `RT_order` on `[0, 1]^DIM` (`DIM >= 2`, `order` in `0..=2`).
    ///
    /// Order `0` reproduces [`Self::new`] exactly, including DoF ordering and
    /// support points. Orders `1` and `2` are available for `DIM = 2` and `3`
    /// only.
    pub fn with_order(order: usize) -> Result<Self> {
        if DIM < 2 {
            return Err(error("FeRaviartThomas requires DIM >= 2"));
        }
        validate_order(order, DIM, "FeRaviartThomas")?;

        let shift = u32::try_from(DIM - 1)
            .map_err(|_| error("FeRaviartThomas dimension exceeds the supported range"))?;
        let per_component = (order + 2)
            .checked_mul(
                (order + 1)
                    .checked_pow(shift)
                    .ok_or_else(|| error("FeRaviartThomas DoF count overflow"))?,
            )
            .ok_or_else(|| error("FeRaviartThomas DoF count overflow"))?;
        let n_dofs = DIM
            .checked_mul(per_component)
            .ok_or_else(|| error("FeRaviartThomas DoF count overflow"))?;

        let (per_edge, per_face) = if DIM == 2 {
            (order + 1, 0)
        } else {
            (0, (order + 1) * (order + 1))
        };
        let per_cell = if order == 0 {
            0
        } else {
            DIM * order * (order + 1).pow(shift)
        };
        let topology = DofTopology {
            per_vertex: 0,
            per_edge,
            per_face,
            per_cell,
        };

        let edge_rule = if per_edge > 0 {
            Some(gauss_legendre_1d(per_edge)?)
        } else {
            None
        };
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
        let mut face_counter = vec![0usize; DIM * 2];
        let mut cell_counter = 0usize;

        for axis in 0..DIM {
            let mut radices = [1usize; DIM];
            for (a, radix) in radices.iter_mut().enumerate() {
                let degree = if a == axis { order + 1 } else { order };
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

                let mut coords = [T::from_f64(0.5); DIM];
                let entity = if dof_indices[axis] >= 2 {
                    let within = cell_counter;
                    cell_counter += 1;
                    coords[0] = T::from_f64(cell_rule.as_ref().expect("cell rule")[within].point);
                    DofEntity::Cell(within)
                } else {
                    let side = dof_indices[axis];
                    let face = axis * 2 + side;
                    let within = face_counter[face];
                    face_counter[face] += 1;
                    coords[axis] = T::from_f64(side as f64);
                    if DIM == 2 {
                        // A face of a 2D cell is an edge whose free axis is the
                        // other coordinate axis. GeometryInfo numbers lines as
                        // `2 * normal_axis + side`, and the normal is `axis`.
                        let free = 1 - axis;
                        coords[free] =
                            T::from_f64(edge_rule.as_ref().expect("edge rule")[within].point);
                        DofEntity::Edge(2 * axis + side, within)
                    } else {
                        let first_free = (0..DIM).find(|&a| a != axis).expect("free axis");
                        coords[first_free] =
                            T::from_f64(face_rule.as_ref().expect("face rule")[within].point);
                        DofEntity::Face(face, within)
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
            "local DoF index {i} out of range for FeRaviartThomas({})",
            self.order
        );
    }

    /// Polynomial degree of the 1D factor along `axis` for component `component`.
    fn degree(&self, component: usize, axis: usize) -> usize {
        if axis == component {
            self.order + 1
        } else {
            self.order
        }
    }
}

impl<const DIM: usize, T: Scalar> FiniteElement<DIM, T> for FeRaviartThomas<DIM, T> {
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
        MappingKind::PiolaContravariant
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
