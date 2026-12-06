//! Dimension-independent finite elements (`FeQ`, `FeDgq`, `FESystem`) on
//! `[0, 1]^DIM` (ADR-0014).
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod q;
mod system;
mod topology;

pub use q::*;
pub use system::*;
pub use topology::*;
