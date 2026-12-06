//! Dimension-independent finite elements (`FeQ`, `FeDgq`, `FeNedelec`,
//! `FeRaviartThomas`, `FeSimplex`, `FESystem`) on the reference hypercube
//! `[0, 1]^DIM` or the reference simplex, plus the `H(curl)` / `H(div)`
//! conformity markers (ADR-0014). [`ReferenceCell`] documents which cell an
//! element is defined on.
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod em;
mod hierarchical;
mod nedelec;
mod q;
mod raviart_thomas;
mod simplex;
mod system;
mod topology;

pub use em::*;
pub use nedelec::*;
pub use q::*;
pub use raviart_thomas::*;
pub use simplex::*;
pub use system::*;
pub use topology::*;
