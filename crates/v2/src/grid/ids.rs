#![forbid(unsafe_code)]

//! Opaque, typed handles into a [`FlatTriangulation`](crate::grid::FlatTriangulation).
//!
//! All ids are newtypes over a zero-based storage index. They exist to keep
//! vertex, cell, and face indices from being mixed up at call sites; they carry
//! no dimension parameter and no ownership.
//!
//! # Validity rules
//!
//! - An id is only meaningful for the triangulation instance that produced it.
//!   Using it with another triangulation is not detected: accessors only
//!   validate the index against the current storage.
//! - [`VertexId`] and [`CellId`] survive uniform refinement. Vertex and cell
//!   storage is append-only, so an id keeps naming the same entity; a refined
//!   cell keeps its id and simply becomes an inactive parent.
//! - [`FaceId`] is scoped to the current face table. Every refinement, uniform
//!   or local, rebuilds the faces of the active mesh, so a face id obtained
//!   before refinement must not be used afterwards, even if its numeric index
//!   still happens to be in range.
//! - [`CellId::from_index`], [`FaceId::from_index`], and [`VertexId::from_index`]
//!   are unchecked constructors. Every triangulation accessor validates the id
//!   and returns [`Err`](crate::Error) when it is out of range.

use std::fmt;

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(usize);

        impl $name {
            /// Wrap a raw zero-based storage index without validation.
            pub const fn from_index(index: usize) -> Self {
                Self(index)
            }

            /// Return the raw zero-based storage index.
            pub const fn index(self) -> usize {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0)
            }
        }
    };
}

define_id! {
    /// Handle to a vertex stored in one triangulation.
    ///
    /// Stays valid across uniform refinement because vertex storage is
    /// append-only. See the `grid::ids` module documentation for the full
    /// rules.
    VertexId
}

define_id! {
    /// Handle to a cell stored in one triangulation.
    ///
    /// Stays valid across uniform refinement: a refined cell becomes an
    /// inactive parent but keeps its id. See the `grid::ids` module
    /// documentation for the full rules.
    CellId
}

define_id! {
    /// Handle to a codimension-1 face of the current active mesh.
    ///
    /// Invalidated by uniform refinement, which rebuilds the face table. See
    /// the `grid::ids` module documentation for the full rules.
    FaceId
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip_their_index() {
        assert_eq!(VertexId::from_index(4).index(), 4);
        assert_eq!(CellId::from_index(0).index(), 0);
        assert_eq!(FaceId::from_index(9).index(), 9);
    }

    #[test]
    fn ids_display_their_kind_and_index() {
        assert_eq!(CellId::from_index(3).to_string(), "CellId(3)");
        assert_eq!(FaceId::from_index(2).to_string(), "FaceId(2)");
        assert_eq!(VertexId::from_index(7).to_string(), "VertexId(7)");
    }
}
