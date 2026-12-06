#![forbid(unsafe_code)]

use crate::v2::base::{Point, Tensor1};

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
/// `[0, 1]^DIM`, with scalar `T` (`f64` by default).
pub trait FiniteElement<const DIM: usize, T = f64>: Send + Sync {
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
    fn support_points(&self) -> &[Point<DIM, T>];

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
    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> T;

    /// Evaluate the reference gradient of component `comp` of local shape function `i` at `xi`.
    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> Tensor1<DIM, T>;
}
