//! Local integration kernels for finite-element assembly (`v2::integrators`, ADR-0014).
//!
//! Provides the dense [`LocalMatrix`] container, cell-level bilinear forms
//! ([`MassIntegrator`], [`DiffusionIntegrator`], [`AdvectionIntegrator`],
//! [`DivergenceIntegrator`]) built on [`FEValues`](crate::fe_values::FEValues),
//! the Taylor-Hood [`StokesIntegrator`] returning saddle-point blocks, the
//! nonlinear [`NavierStokesIntegrator`] with its Newton tangent, the
//! [`OseenIntegrator`] pressure blocks, the coupled unsteady
//! [`NavierStokesCoupledIntegrator`] with its [`TimeScheme`] weights, and the
//! discontinuous Galerkin face terms [`InteriorPenaltyIntegrator`] (SIPG) and
//! [`UpwindIntegrator`] (upwind/Rusanov).
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

mod cell;
mod dg;
mod local_matrix;
mod navier_stokes;
mod ns_coupled;
mod stokes;

pub use cell::*;
pub use dg::*;
pub use local_matrix::*;
pub use navier_stokes::*;
pub use ns_coupled::*;
pub use stokes::*;
