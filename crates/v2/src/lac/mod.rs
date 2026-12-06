//! Dimension-independent generic linear algebra abstractions and iterative
//! solvers (`v2::lac`), inspired by deal.II's `VectorSpace` / `LinearOperator`
//! / `SolverCG` / `SolverGMRES` / `SolverBiCGStab` architecture (ADR-0014).
//!
//! All algorithms and trait adapters are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod operators;
mod solvers;
mod sparse;
mod vector;

pub use operators::*;
pub use solvers::*;
pub use sparse::*;
pub use vector::*;
