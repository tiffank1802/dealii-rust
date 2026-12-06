#![forbid(unsafe_code)]

//! Shared one-dimensional hierarchical polynomial basis for the higher-order
//! electromagnetic elements.
//!
//! On `[0, 1]` the basis of `P_degree` is
//! - `degree = 0`: `[1]`,
//! - `degree >= 1`: `[1 - x, x, x(1 - x), ...]`,
//!
//! with one bubble per degree above one. The degree-3 bubble is scaled to the
//! `L2` norm of `x(1 - x)` for numerical conditioning.
//!
//! Index `0` and `1` are the two endpoint functions and every index `>= 2` is
//! an interior bubble vanishing at both endpoints. That split is what makes the
//! entity classification of the tensor-product DoFs in
//! [`FeNedelec`](crate::fe::FeNedelec) and
//! [`FeRaviartThomas`](crate::fe::FeRaviartThomas) exact: a tensor-product
//! function is supported on the closure of the entity spanned by its component
//! axis and the axes carrying interior indices.

use crate::{Result, error};

/// Highest supported order of the hierarchical electromagnetic elements.
pub(crate) const MAX_ORDER: usize = 2;

/// Validate that `order` is supported for `name` in `dim` dimensions.
///
/// Orders `0` (lowest), `1`, and `2` are implemented; orders `1` and `2` are
/// available in two and three dimensions only, where the reference hypercube
/// has at most one face kind per codimension.
pub(crate) fn validate_order(order: usize, dim: usize, name: &str) -> Result<()> {
    if order > MAX_ORDER {
        return Err(error(&format!(
            "{name} supports orders 0 to {MAX_ORDER} only (requested {order})"
        )));
    }
    if order > 0 && dim > 3 {
        return Err(error(&format!(
            "{name} supports orders 1 and 2 only for DIM = 2 and 3"
        )));
    }
    Ok(())
}

/// Degree-3 hierarchical bubble on `[0, 1]`.
///
/// The factor `sqrt(28)` gives it the same `L2` norm as the degree-2 bubble
/// `x(1 - x)`; scaling the basis does not change the element space but keeps
/// the element mass matrix well conditioned.
fn bubble3(x: f64) -> f64 {
    28.0_f64.sqrt() * x * (1.0 - x) * (x - 0.5)
}

/// Derivative of [`bubble3`].
fn bubble3_derivative(x: f64) -> f64 {
    28.0_f64.sqrt() * (-3.0 * x * x + 3.0 * x - 0.5)
}

/// Value at `x` of hierarchical basis function `index` of `P_degree`.
pub(crate) fn basis_value(degree: usize, index: usize, x: f64) -> f64 {
    match (degree, index) {
        (0, 0) => 1.0,
        (_, 0) => 1.0 - x,
        (_, 1) => x,
        (2 | 3, 2) => x * (1.0 - x),
        (3, 3) => bubble3(x),
        _ => unreachable!("unsupported hierarchical basis function ({degree}, {index})"),
    }
}

/// Derivative at `x` of hierarchical basis function `index` of `P_degree`.
pub(crate) fn basis_derivative(degree: usize, index: usize, x: f64) -> f64 {
    match (degree, index) {
        (0, 0) => 0.0,
        (_, 0) => -1.0,
        (_, 1) => 1.0,
        (2 | 3, 2) => 1.0 - 2.0 * x,
        (3, 3) => bubble3_derivative(x),
        _ => unreachable!("unsupported hierarchical basis function ({degree}, {index})"),
    }
}
