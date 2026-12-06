#![forbid(unsafe_code)]

//! Newton iteration for material-point residuals.

use crate::base::{Scalar, Tensor1, Tensor2};
use crate::{Result, error};

/// Options of the material-point Newton iteration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonOptions<T = f64> {
    tolerance: T,
    max_iterations: usize,
}

impl<T: Scalar> NewtonOptions<T> {
    /// Construct validated options.
    ///
    /// Requires a finite, positive residual tolerance and at least one
    /// iteration.
    pub fn new(tolerance: T, max_iterations: usize) -> Result<Self> {
        if !tolerance.is_finite() || tolerance <= T::zero() {
            return Err(error("Newton tolerance must be finite and positive"));
        }
        if max_iterations == 0 {
            return Err(error("Newton iteration requires at least one step"));
        }
        Ok(Self {
            tolerance,
            max_iterations,
        })
    }

    /// Residual tolerance.
    pub fn tolerance(&self) -> T {
        self.tolerance
    }

    /// Maximum number of Newton steps.
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }
}

/// Converged Newton solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonSolution<const N: usize, T = f64> {
    /// Solution vector.
    pub solution: Tensor1<N, T>,
    /// Residual at the solution, with norm at most the tolerance.
    pub residual: Tensor1<N, T>,
    /// Number of Newton steps performed.
    pub iterations: usize,
}

/// Newton solution together with the residual norm at every iterate.
///
/// The trace starts with the norm at the initial guess and appends one entry
/// per Newton step, so a quadratically converging solve shows the expected
/// squaring of the residual norms in the tail of `residual_norms`.
#[derive(Debug, Clone, PartialEq)]
pub struct NewtonTrace<const N: usize, T = f64> {
    /// Converged solution and its residual.
    pub solution: NewtonSolution<N, T>,
    /// Euclidean residual norms at the iterates `x_0, x_1, ...`, ending with
    /// the norm at the accepted solution.
    pub residual_norms: Vec<T>,
}

/// Solve `residual(x) = 0` at a material point by Newton's method.
///
/// `residual` returns the residual vector and `jacobian` its derivative
/// `d residual / d x`; both are evaluated at the current iterate. The
/// iteration stops when the Euclidean residual norm is at most
/// [`NewtonOptions::tolerance`].
///
/// This is the residual/tangent convention used by material models: a model
/// provides the stress as the residual and the consistent tangent as the
/// Jacobian, so a local Newton solve can drive an internal-variable residual
/// (or an equilibrium residual at the point) to zero.
///
/// Returns an error when the residual or the Jacobian is non-finite, when the
/// Jacobian is singular, or when the iteration does not converge within
/// [`NewtonOptions::max_iterations`] steps.
pub fn newton_solve<const N: usize, T: Scalar>(
    initial: Tensor1<N, T>,
    options: &NewtonOptions<T>,
    residual: impl Fn(&Tensor1<N, T>) -> Result<Tensor1<N, T>>,
    jacobian: impl Fn(&Tensor1<N, T>) -> Result<Tensor2<N, T>>,
) -> Result<NewtonSolution<N, T>> {
    Ok(newton_solve_traced(initial, options, residual, jacobian)?.solution)
}

/// [`newton_solve`] that also reports the residual norm at every iterate.
///
/// Returns the same solution and the same errors as [`newton_solve`]; the
/// trace additionally records the convergence history for diagnostics and
/// for verifying the quadratic convergence rate in tests.
pub fn newton_solve_traced<const N: usize, T: Scalar>(
    initial: Tensor1<N, T>,
    options: &NewtonOptions<T>,
    residual: impl Fn(&Tensor1<N, T>) -> Result<Tensor1<N, T>>,
    jacobian: impl Fn(&Tensor1<N, T>) -> Result<Tensor2<N, T>>,
) -> Result<NewtonTrace<N, T>> {
    let mut solution = initial;
    let mut residual_norms = Vec::new();
    for iteration in 0..options.max_iterations {
        let current = residual(&solution)?;
        if current.0.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("Newton residual must be finite"));
        }
        let norm = current.norm();
        residual_norms.push(norm);
        if norm <= options.tolerance {
            return Ok(NewtonTrace {
                solution: NewtonSolution {
                    solution,
                    residual: current,
                    iterations: iteration,
                },
                residual_norms,
            });
        }
        let derivative = jacobian(&solution)?;
        if derivative
            .0
            .iter()
            .flatten()
            .any(|value| !T::is_finite(*value))
        {
            return Err(error("Newton Jacobian must be finite"));
        }
        let inverse = derivative
            .inverse()
            .map_err(|_| error("Newton Jacobian is singular"))?;
        let step = inverse.matvec(current);
        if step.0.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("Newton step must be finite"));
        }
        solution = solution.sub(step);
    }
    // The last step may have landed on the solution: accept it if so.
    let current = residual(&solution)?;
    if current.0.iter().all(|value| T::is_finite(*value)) && current.norm() <= options.tolerance {
        let norm = current.norm();
        residual_norms.push(norm);
        Ok(NewtonTrace {
            solution: NewtonSolution {
                solution,
                residual: current,
                iterations: options.max_iterations,
            },
            residual_norms,
        })
    } else {
        Err(error("Newton iteration did not converge"))
    }
}
