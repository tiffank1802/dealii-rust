//! Dimension-independent reference-to-physical mappings (`v2::mapping`, ADR-0014).
//!
//! Defines [`Mapping`], [`MappingQ1`] over `[0, 1]^DIM` for `DIM = 1, 2, 3`, and
//! [`MappingSimplex`] over the reference simplex, matching the canonical local
//! vertex ordering of [`LineMesh`](crate::grid::LineMesh), hypercube cells, and
//! simplex cells, plus the covariant and contravariant [Piola
//! push-forwards](piola_covariant_value) used by `H(curl)` and `H(div)` elements.
//! Vertices may live in `SPACEDIM >= DIM`; rectangular Jacobians and embedded
//! surface elements remain available when the cell is not square.
//!
//! All types and algorithms are implemented from first principles under ADR-0002
//! with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod piola;
mod q1;
mod simplex;

pub use piola::*;
pub use q1::*;
pub use simplex::*;
