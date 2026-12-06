//! Small, safe finite-element building blocks inspired by deal.II.
//!
//! The current scope is serial, scalar P1 triangles and tetrahedra and Q1 quadrilaterals.
//! Hexahedral Q1 3D support is in progress (RFC-0007 / ADR-0010).
//! It is not yet a replacement for deal.II.
#![forbid(unsafe_code)]

pub mod algorithms;
pub mod base;
pub mod block_lac;
pub mod constraints;
pub mod dg;
pub mod dg_hex;
pub mod direct_solver;
pub mod dofs;
pub mod eigensolver;
pub mod elliptic;
pub mod elliptic_hex;
pub mod elliptic_quad;
pub mod elliptic_tetra;
pub mod estimator;
pub mod fe;
pub mod fe_system;
pub mod fe_system_3d;
pub mod field;
pub mod gmsh;
pub mod grid;
pub mod hex;
mod hex_refinement;
pub mod high_order;
pub mod hp;
pub mod hp_hex;
pub mod integrators;
pub mod lac;
mod local_refinement;
pub mod mapping_q;
pub mod mapping_q_3d;
pub mod matrix_free;
pub mod matrix_free_hex;
pub mod multigrid;
pub mod multigrid_3d;
pub mod nedelec;
pub mod nedelec_3d;
pub mod neumann;
pub mod neumann3d;
mod neumann_core;
pub mod neumann_quad;
mod nonconforming_hex;
mod nonconforming_quad;
mod nonconforming_refinement;
mod nonconforming_tetra;
pub mod numerics;
pub mod optimization;
pub mod quad;
pub mod quad_field;
mod quad_refinement;
pub mod quadrature;
pub mod raviart_thomas;
pub mod raviart_thomas_3d;
mod refinement_history;
pub mod solution_transfer;
pub mod spatial;
pub mod stokes;
pub mod stokes_3d;
pub mod tetra;
pub mod tetra_field;
mod tetra_refinement;
pub mod time_stepping;
pub mod v2;
mod v2_adapters;
pub mod vtk;
pub mod vtu;

/// An invalid input or numerical failure.
#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Error {}

/// Result type used by the numerical components.
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn error(message: &str) -> Error {
    Error(message.to_string())
}
