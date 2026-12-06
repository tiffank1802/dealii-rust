//! Geometric multigrid: level hierarchies, transfers, smoothers and cycles
//! (`v2::multigrid`, ADR-0014).
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]
