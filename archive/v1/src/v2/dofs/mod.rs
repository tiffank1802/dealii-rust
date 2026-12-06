//! Dimension-independent degree-of-freedom distribution and indexing (`v2::dofs`, ADR-0014).
//!
//! Defines [`DoFHandler`] over [`Triangulation`] and [`FiniteElement`],
//! supporting continuous and discontinuous fields, multi-component systems,
//! and boundary DoF extraction.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod distribute;

pub use distribute::*;
