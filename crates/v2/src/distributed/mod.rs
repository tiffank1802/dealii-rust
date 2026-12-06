//! Distributed meshes, vectors and communication (`v2::distributed`, ADR-0014).
//!
//! The layer is built around a single message-passing boundary,
//! [`Communicator`], so every algorithm stays testable without MPI:
//!
//! - [`MemoryWorld`] simulates `N` ranks in one process and drives collectives
//!   through a shared registry; [`MemoryCommunicator`] is one rank of it.
//! - [`CellPartition`] assigns the active cells of a
//!   [`FlatTriangulation`](crate::grid::FlatTriangulation) to ranks along a
//!   Morton space-filling curve, balanced to within one cell.
//! - [`DistributedTriangulation`] exposes the cells owned by one rank plus one
//!   ghost layer of off-rank face neighbours.
//! - [`DistributedVector`] stores the owned local range and ghost entries,
//!   and implements [`VectorSpace`](crate::lac::VectorSpace) with global
//!   reductions through the communicator.
//!
//! A real MPI backend only has to implement [`Communicator`] (for example an
//! `MpiCommunicator` wrapping `MPI_Allreduce`, `MPI_Allgatherv`, and
//! `MPI_Barrier` behind a future `mpi` feature). No algorithm in this module
//! names a transport, and no MPI dependency is required today.
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod communicator;
mod partition;
mod tria;
mod vector;

pub use communicator::{Communicator, MemoryCommunicator, MemoryWorld};
pub use partition::CellPartition;
pub use tria::DistributedTriangulation;
pub use vector::{DistributedVector, VectorLayout};
