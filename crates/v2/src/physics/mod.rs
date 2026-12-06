//! Physics utilities: kinematics, tensor transformations, invariants and
//! material models (`v2::physics`, ADR-0014).
//!
//! All types and algorithms in this module are implemented from first principles
//! under ADR-0002 with zero external dependencies and `#![forbid(unsafe_code)]`.
//!
//! The module is organized like deal.II's `deal.II/physics` tree:
//! [`kinematics`] holds deformation and strain measures,
//! [`invariants`](mod@invariants) the principal invariants and their
//! derivatives, [`transformations`] the push-forward / pull-back maps between
//! reference and spatial configurations, [`materials`] the constitutive
//! models, [`newton`] the material-point Newton iteration and [`assembly`] the
//! element-level residual/tangent kernels built on [`FEValues`](crate::fe_values::FEValues).
//! [`Tensor4`] completes the base tensor types with the rank-4 tensors needed by
//! constitutive tangents.
#![forbid(unsafe_code)]

pub mod assembly;
pub mod invariants;
pub mod kinematics;
pub mod materials;
pub mod newton;
pub mod tensor4;
pub mod transformations;

pub use assembly::{
    DirichletCondition, ElementResponse, J2ElementResponse, element_newton_solve,
    hyperelastic_element, hyperelastic_element_newton, j2_plasticity_element,
};
pub use invariants::{
    InvariantDerivatives, Invariants, i1, i1_derivative, i2, i2_derivative, i3, i3_derivative,
    invariants, invariants_and_derivatives,
};
pub use kinematics::{
    almansi_strain, cofactor, deformation_gradient, green_lagrange_strain, inverse, jacobian,
    left_cauchy_green, rate_of_deformation, right_cauchy_green, small_strain, spin_tensor,
    velocity_gradient,
};
pub use materials::{
    HyperelasticMaterial, J2Plasticity, J2Response, J2State, LinearElasticity, MaterialScalar,
    NeoHookean, SaintVenantKirchhoff,
};
pub use newton::{NewtonOptions, NewtonSolution, NewtonTrace, newton_solve, newton_solve_traced};
pub use tensor4::Tensor4;
pub use transformations::{basis_transformation, basis_transformation_symmetric, nansons_formula};
