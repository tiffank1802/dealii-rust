#![forbid(unsafe_code)]
//! Zero-dependency, standalone v2 core (`dealii-rust-v2`).
//!
//! This crate owns its own error type and linear-algebra primitives. It must
//! never import the v1 crate: the dependency direction is inverted in the root
//! crate, not here. The `parallel` feature is reserved
//! for deterministic, std-only execution and is a no-op at this stage.

pub mod assemble;
pub mod base;
pub mod distributed;
pub mod dofs;
#[path = "error.rs"]
mod error_mod;
pub mod fe;
pub mod fe_values;
pub mod grid;
pub mod hp;
pub mod integrators;
pub mod lac;
pub mod mapping;
pub mod matrix_free;
pub mod multigrid;
pub mod parallel;
pub mod physics;

pub use assemble::{CellContribution, assemble_cells, assemble_cells_signed};
pub(crate) use error_mod::error;
pub use error_mod::{Error, Result};
pub use parallel::par_map_indexed;
