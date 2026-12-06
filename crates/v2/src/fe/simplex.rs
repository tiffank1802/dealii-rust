#![forbid(unsafe_code)]

//! Lagrange elements on the reference simplex.
//!
//! The reference simplex in `DIM` dimensions is
//! `{xi in [0, 1]^DIM : sum_d xi_d <= 1}` with `DIM + 1` vertices numbered
//! `v_0 = 0` and `v_i = e_i` (`i = 1..=DIM`). Its barycentric coordinates are
//! `lambda_0 = 1 - sum_d xi_d` and `lambda_i = xi_{i-1}`, so `sum_i lambda_i = 1`
//! and every `lambda_i >= 0` exactly on the cell.
//!
//! [`FeSimplex`] implements the complete polynomial Lagrange families
//! - `P_1`: one DoF per vertex, `N_i = lambda_i`;
//! - `P_2`: one DoF per vertex and per edge midpoint,
//!   `N_i = lambda_i (2 lambda_i - 1)` and `N_{(i,j)} = 4 lambda_i lambda_j`.
//!
//! Edges are numbered lexicographically by their vertex pair: for `DIM = 3`
//! the edges `(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)` have indices `0..5`.
//! Local DoFs are ordered with all vertex DoFs first (in vertex order) and all
//! edge DoFs afterwards (in edge order), matching the [`DofTopology`] split.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.

use crate::base::{Point, Scalar, Tensor1};
use crate::fe::{DofEntity, DofTopology, FiniteElement, MappingKind, ReferenceCell};
use crate::{Result, error};

/// Node of the reference simplex that owns a local DoF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimplexNode {
    /// Vertex `i` (`0..=DIM`).
    Vertex(usize),
    /// Midpoint of the edge between vertices `a < b`.
    Edge(usize, usize),
}

/// Coordinate `d` of vertex `i` of the reference simplex.
fn vertex_coordinate(i: usize, d: usize) -> f64 {
    if i > 0 && i - 1 == d { 1.0 } else { 0.0 }
}

/// Lexicographic index of the edge `(a, b)` (`a < b`) among all vertex pairs.
fn edge_index<const DIM: usize>(a: usize, b: usize) -> usize {
    debug_assert!(a < b && b <= DIM);
    let n = DIM + 1;
    let mut index = 0;
    for i in 0..a {
        index += n - 1 - i;
    }
    index + (b - a - 1)
}

/// Scalar nodal Lagrange element `P_degree` on the `DIM`-dimensional reference
/// simplex (`degree` 1 or 2) with scalar `T`.
///
/// `P_1` has `DIM + 1` local DoFs (one per vertex) and `P_2` has
/// `(DIM + 1)(DIM + 2) / 2` (one per vertex and one per edge midpoint). Both
/// are continuous `H^1`-conforming elements using the Lagrange mapping.
#[derive(Debug, Clone)]
pub struct FeSimplex<const DIM: usize, T = f64> {
    degree: usize,
    topology: DofTopology,
    support_points: Vec<Point<DIM, T>>,
    entities: Vec<DofEntity>,
    nodes: Vec<SimplexNode>,
}

impl<const DIM: usize, T: Scalar> FeSimplex<DIM, T> {
    /// Construct `P_degree` on the `DIM`-dimensional reference simplex.
    ///
    /// Requires `DIM >= 1` and `degree` in `1..=2`; any other combination is
    /// rejected with an error.
    pub fn new(degree: usize) -> Result<Self> {
        if DIM == 0 {
            return Err(error("FeSimplex requires DIM >= 1"));
        }
        if degree == 0 || degree > 2 {
            return Err(error(&format!(
                "FeSimplex supports degrees 1 and 2 only (requested {degree})"
            )));
        }

        let n_vertices = DIM
            .checked_add(1)
            .ok_or_else(|| error("FeSimplex vertex count overflow"))?;
        let n_nodes = if degree == 1 {
            n_vertices
        } else {
            n_vertices
                .checked_mul(
                    n_vertices
                        .checked_add(1)
                        .ok_or_else(|| error("FeSimplex node count overflow"))?,
                )
                .map(|product| product / 2)
                .ok_or_else(|| error("FeSimplex node count overflow"))?
        };
        let mut support_points = Vec::with_capacity(n_nodes);
        let mut entities = Vec::with_capacity(n_nodes);
        let mut nodes = Vec::with_capacity(n_nodes);

        for v in 0..n_vertices {
            let mut coords = [T::zero(); DIM];
            for (d, slot) in coords.iter_mut().enumerate() {
                *slot = T::from_f64(vertex_coordinate(v, d));
            }
            support_points.push(Point::new(coords)?);
            entities.push(DofEntity::Vertex(v));
            nodes.push(SimplexNode::Vertex(v));
        }

        if degree == 2 {
            for a in 0..n_vertices {
                for b in (a + 1)..n_vertices {
                    let mut coords = [T::zero(); DIM];
                    for (d, slot) in coords.iter_mut().enumerate() {
                        *slot =
                            T::from_f64(0.5 * (vertex_coordinate(a, d) + vertex_coordinate(b, d)));
                    }
                    support_points.push(Point::new(coords)?);
                    entities.push(DofEntity::Edge(edge_index::<DIM>(a, b), 0));
                    nodes.push(SimplexNode::Edge(a, b));
                }
            }
        }

        let topology = DofTopology {
            per_vertex: 1,
            per_edge: degree - 1,
            per_face: 0,
            per_cell: 0,
        };
        Ok(Self {
            degree,
            topology,
            support_points,
            entities,
            nodes,
        })
    }

    /// Polynomial degree of the element (`1` or `2`).
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Assert that local DoF `i` exists.
    fn check_index(&self, i: usize) {
        assert!(
            i < self.nodes.len(),
            "local DoF index {i} out of range for FeSimplex({})",
            self.degree
        );
    }

    /// Barycentric coordinate `i` (`0..=DIM`) at `xi`.
    fn barycentric(&self, i: usize, xi: Point<DIM, T>) -> f64 {
        if i == 0 {
            1.0 - xi.0.iter().map(|c| c.to_f64()).sum::<f64>()
        } else {
            xi.0[i - 1].to_f64()
        }
    }

    /// Reference gradient of barycentric coordinate `i`.
    fn barycentric_grad(&self, i: usize) -> [f64; DIM] {
        let mut grad = [0.0; DIM];
        if i == 0 {
            for slot in &mut grad {
                *slot = -1.0;
            }
        } else {
            grad[i - 1] = 1.0;
        }
        grad
    }
}

impl<const DIM: usize, T: Scalar> FiniteElement<DIM, T> for FeSimplex<DIM, T> {
    fn topology(&self) -> DofTopology {
        self.topology
    }

    fn n_dofs_per_cell(&self) -> usize {
        self.nodes.len()
    }

    fn n_components(&self) -> usize {
        1
    }

    fn mapping_kind(&self) -> MappingKind {
        MappingKind::Lagrange
    }

    fn reference_cell(&self) -> ReferenceCell {
        ReferenceCell::Simplex
    }

    fn component_of_dof(&self, i: usize) -> usize {
        self.check_index(i);
        0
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
        if comp != 0 {
            return T::zero();
        }
        let value = match self.nodes[i] {
            SimplexNode::Vertex(v) => {
                let l = self.barycentric(v, xi);
                if self.degree == 1 {
                    l
                } else {
                    l * (2.0 * l - 1.0)
                }
            }
            SimplexNode::Edge(a, b) => 4.0 * self.barycentric(a, xi) * self.barycentric(b, xi),
        };
        T::from_f64(value)
    }

    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> Tensor1<DIM, T> {
        self.check_index(i);
        let mut out = [T::zero(); DIM];
        if comp != 0 {
            return Tensor1(out);
        }
        let mut grad = [0.0; DIM];
        match self.nodes[i] {
            SimplexNode::Vertex(v) => {
                let l = self.barycentric(v, xi);
                let factor = if self.degree == 1 { 1.0 } else { 4.0 * l - 1.0 };
                let g = self.barycentric_grad(v);
                for (slot, &g_d) in grad.iter_mut().zip(g.iter()) {
                    *slot = factor * g_d;
                }
            }
            SimplexNode::Edge(a, b) => {
                let la = self.barycentric(a, xi);
                let lb = self.barycentric(b, xi);
                let ga = self.barycentric_grad(a);
                let gb = self.barycentric_grad(b);
                for d in 0..DIM {
                    grad[d] = 4.0 * (la * gb[d] + lb * ga[d]);
                }
            }
        }
        for (slot, value) in out.iter_mut().zip(grad.iter()) {
            *slot = T::from_f64(*value);
        }
        Tensor1(out)
    }
}
