//! Generic dimension-independent finite-element architecture (`dealii-rust` v2, ADR-0014).
//!
//! Provides orthogonal abstractions parameterized by `const DIM: usize` and
//! generic linear-algebra traits (`VectorSpace`, `LinearOperator`, `Preconditioner`)
//! following deal.II's design in safe, zero-dependency Rust 2024.

pub mod assemble;
pub mod base;
pub mod dofs;
pub mod fe;
pub mod fe_values;
pub mod grid;
pub mod lac;
pub mod mapping;
pub mod parallel;

pub use assemble::{CellContribution, assemble_cells};
pub use parallel::par_map_indexed;
