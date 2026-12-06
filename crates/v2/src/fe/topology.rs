#![forbid(unsafe_code)]

use crate::base::{Point, Tensor1};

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

/// Shape of a finite element's reference cell.
///
/// The finite-element layer is written once for both reference cells:
/// - [`ReferenceCell::Hypercube`] is the unit hypercube `[0, 1]^DIM`, used by
///   [`FeQ`](crate::fe::FeQ), [`FeDgq`](crate::fe::FeDgq),
///   [`FeNedelec`](crate::fe::FeNedelec), and
///   [`FeRaviartThomas`](crate::fe::FeRaviartThomas);
/// - [`ReferenceCell::Simplex`] is the unit simplex
///   `{xi in [0, 1]^DIM : sum xi <= 1}`, used by
///   [`FeSimplex`](crate::fe::FeSimplex).
///
/// Entity indices in [`DofEntity`] are interpreted relative to the reference
/// cell: the hypercube numbers its vertices by the corner bit pattern (bit `d`
/// set when coordinate `d` equals one), while the simplex numbers vertex `0`
/// at the origin and vertex `i` at `e_i`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ReferenceCell {
    /// Unit hypercube `[0, 1]^DIM`.
    Hypercube,
    /// Unit simplex `{xi in [0, 1]^DIM : sum xi <= 1}`.
    Simplex,
}

impl ReferenceCell {
    /// Whether this is the reference simplex.
    pub const fn is_simplex(self) -> bool {
        matches!(self, Self::Simplex)
    }

    /// Number of vertices (0-dimensional entities) of the `dim`-dimensional cell.
    pub const fn n_vertices(self, dim: usize) -> usize {
        match self {
            Self::Hypercube => {
                if dim >= usize::BITS as usize {
                    usize::MAX
                } else {
                    1usize << dim
                }
            }
            Self::Simplex => dim.saturating_add(1),
        }
    }

    /// Number of 1D edges (1-dimensional entities) of the `dim`-dimensional cell.
    pub const fn n_edges(self, dim: usize) -> usize {
        match self {
            Self::Hypercube => {
                if dim == 0 {
                    0
                } else if dim > usize::BITS as usize {
                    usize::MAX
                } else {
                    dim.saturating_mul(1usize << (dim - 1))
                }
            }
            Self::Simplex => dim.saturating_mul(dim.saturating_add(1)) / 2,
        }
    }

    /// Number of 2D faces (2-dimensional entities) of the `dim`-dimensional cell.
    ///
    /// For `dim == 2` the sole 2D face is the cell itself; [`DofTopology::per_face`]
    /// is only meaningful for `dim >= 3`.
    pub const fn n_faces(self, dim: usize) -> usize {
        match self {
            Self::Hypercube => {
                if dim < 2 {
                    0
                } else if dim - 2 >= usize::BITS as usize {
                    usize::MAX
                } else {
                    (dim.saturating_mul(dim - 1) / 2).saturating_mul(1usize << (dim - 2))
                }
            }
            Self::Simplex => {
                if dim < 2 {
                    0
                } else {
                    dim.saturating_add(1)
                        .saturating_mul(dim)
                        .saturating_mul(dim - 1)
                        / 6
                }
            }
        }
    }
}

/// Topological entity on the reference cell that owns a local degree of
/// freedom.
///
/// The reference cell is a hypercube by default ([`ReferenceCell::Hypercube`]);
/// simplex elements interpret the same variants on the reference simplex.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum DofEntity {
    /// Owned by reference vertex `v`, numbered as on the reference cell
    /// (`0..2^DIM` on the hypercube, `0..=DIM` on the simplex).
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

    /// Shape of the reference cell this element is defined on.
    ///
    /// Defaults to [`ReferenceCell::Hypercube`]; simplex elements override it.
    fn reference_cell(&self) -> ReferenceCell {
        ReferenceCell::Hypercube
    }

    /// Primary solution component owned by local DoF `i`.
    fn component_of_dof(&self, i: usize) -> usize;

    /// Reference coordinates inside the reference cell for every local DoF
    /// `0..n_dofs_per_cell()`.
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

    /// First solution component of the element block that owns local DoF `i`.
    ///
    /// For a standalone element this is always `0`. Composite elements such as
    /// [`FESystem`](crate::fe::FESystem) return the offset of the block copy
    /// that contains the DoF, so mapping-aware evaluators can apply Piola
    /// push-forwards to the correct component range.
    fn dof_component_offset(&self, i: usize) -> usize {
        let _ = i;
        0
    }

    /// Number of solution components in the element block that owns local DoF `i`.
    ///
    /// For a standalone element this is [`Self::n_components`]. Composite
    /// elements return the component count of the owning base element, which
    /// can be smaller than the system's total component count.
    fn dof_component_count(&self, i: usize) -> usize {
        let _ = i;
        self.n_components()
    }

    /// Evaluate component `comp` of local shape function `i` at reference point `xi`.
    fn shape_value(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> T;

    /// Evaluate the reference gradient of component `comp` of local shape function `i` at `xi`.
    fn shape_grad(&self, i: usize, comp: usize, xi: Point<DIM, T>) -> Tensor1<DIM, T>;
}
