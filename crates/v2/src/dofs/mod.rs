//! Dimension-independent degree-of-freedom distribution and indexing (`v2::dofs`, ADR-0014).
//!
//! Defines [`DoFHandler`] over [`Triangulation`](crate::grid::Triangulation)
//! and [`FiniteElement`](crate::fe::FiniteElement), supporting continuous and
//! discontinuous fields, multi-component systems, boundary DoF extraction, and
//! orientation-aware sharing of edge and face degrees of freedom.
//!
//! # Orientation convention
//!
//! A continuous DoF owned by an edge or face of a Piola-mapped element is a
//! *directed* functional: a line integral along the edge (`H(curl)`) or a
//! normal flux through the face (`H(div)`). Two cells sharing the entity may
//! therefore see the DoF with the same or with the opposite sign.
//!
//! Each entity has a canonical frame defined by **ascending global vertex
//! ids**: the origin is the smallest vertex id and the tangential axes are
//! ordered by ascending neighbour id. The canonical normal is the right-handed
//! completion of that tangential frame in the reference coordinate system.
//!
//! The sign stored for a cell-local DoF is the determinant of the map from the
//! canonical frame to the local frame of the cell:
//!
//! - `H(curl)` edge DoFs compare the local edge direction `[lower, upper]` with
//!   the canonical direction, so the sign is the tangential parity;
//! - `H(div)` edge and face DoFs compare the local component axis (the normal)
//!   with the canonical normal, which adds the handedness
//!   `(-1)^(DIM - 1 - component)` of the local frame
//!   `[tangential ascending, component]`.
//!
//! It is `+1` when the frames agree and `-1` when they differ, so
//! `x_local = sign * x_global`. Scalar (`Lagrange`), vertex, cell-interior, and
//! discontinuous DoFs always carry `+1`, which keeps the pre-existing
//! point-based sharing unchanged.
//!
//! # Higher-order orientation
//!
//! When an entity carries more than one DoF, an orientation change also
//! permutes the within-entity indices. [`EntityDoFPermutation`] models a
//! tensor-product moment structure over the entity axes (axis 0 fastest):
//! local axis `j` plays canonical axis `axis_map[j]`, a reversed axis
//! contributes `(-1)^{m_j}` to the coefficient, and the canonical index is the
//! transported multi-index. [`DoFHandler::distribute_dofs_with_entity_moments`]
//! applies it to continuous Piola-mapped edge and face DoFs, so
//! [`DoFHandler::cell_dof_signs`] reports the full signed relation and
//! [`AffineConstraints`] receives the permuted identification through
//! [`DoFHandler::signed_prolongation_constraints`]. Only Legendre-type moment
//! functionals (`f_k(1 - x) = (-1)^k f_k(x)`) are modelled; nodal point
//! evaluations and component mixing within one entity are not.
//!
//! # Reference ordering
//!
//! Entity vertices are consumed in the canonical local order of [`crate::grid`]
//! (see its ordering helpers such as `local_vertex_upper`): the tensor order
//! induced by the cell, with bit `k` selecting the upper end of the `k`-th
//! tangential axis in ascending axis order. deal.II 9.9 numbers hypercube
//! vertices lexicographically (`x` fastest) and orders 2D faces
//! `-x, +x, -y, +y`; the crate's canonical order is defined in one place,
//! [`crate::grid`], and is consumed here and by [`crate::mapping::MappingQ1`]
//! rather than re-encoded.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod constraints;
mod distribute;

pub use constraints::*;
pub use distribute::*;
