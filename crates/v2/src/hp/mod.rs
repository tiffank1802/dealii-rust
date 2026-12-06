//! hp-finite-element collections and order adaptation (`v2::hp`, ADR-0014).
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod fe_collection;

pub use fe_collection::*;
