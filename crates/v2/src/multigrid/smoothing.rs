#![forbid(unsafe_code)]

//! Smoothers for the geometric multigrid.
//!
//! [`SmootherKind`] selects a damped Jacobi or a symmetric successive
//! over-relaxation (SSOR) smoother. Both are applied as a correction
//! `x <- x + M^{-1} (b - A x)` on one level, where `M` is the smoother's
//! preconditioning matrix.

use crate::base::Scalar;
use crate::{Result, error};

use super::level::LevelMatrix;

/// Smoother used before and after the coarse-grid correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SmootherKind<T = f64> {
    /// Damped Jacobi with relaxation factor `omega`: `x += omega * D^{-1} r`.
    Jacobi {
        /// Relaxation factor.
        omega: T,
    },
    /// Symmetric Gauss-Seidel / SSOR with relaxation factor `omega`.
    ///
    /// One application computes `M^{-1} r` with
    /// `M^{-1} = (D/omega + U)^{-1} (D/omega) (D/omega + L)^{-1}`, which is
    /// symmetric when `A` is symmetric.
    Ssor {
        /// Relaxation factor.
        omega: T,
    },
}

impl<T: Scalar> Default for SmootherKind<T> {
    fn default() -> Self {
        Self::Ssor { omega: T::one() }
    }
}

/// Apply the smoother selected by `kind` as a correction step on `x`.
///
/// `diagonal` must be the diagonal of `matrix`.
pub(crate) fn smooth<T: Scalar>(
    matrix: &LevelMatrix<T>,
    diagonal: &[T],
    kind: &SmootherKind<T>,
    x: &mut [T],
    b: &[T],
) -> Result<()> {
    match kind {
        SmootherKind::Jacobi { omega } => jacobi(matrix, diagonal, *omega, x, b),
        SmootherKind::Ssor { omega } => ssor(matrix, diagonal, *omega, x, b),
    }
}

/// Residual `r = b - A x`.
fn residual<T: Scalar>(matrix: &LevelMatrix<T>, x: &[T], b: &[T], ax: &mut [T]) -> Result<Vec<T>> {
    matrix.mul(ax, x)?;
    Ok(b.iter().zip(ax.iter()).map(|(&bi, &ai)| bi - ai).collect())
}

/// Damped Jacobi correction.
fn jacobi<T: Scalar>(
    matrix: &LevelMatrix<T>,
    diagonal: &[T],
    omega: T,
    x: &mut [T],
    b: &[T],
) -> Result<()> {
    if !T::is_finite(omega) || omega <= T::zero() {
        return Err(error(
            "Jacobi smoother requires a finite positive relaxation",
        ));
    }
    let mut ax = vec![T::zero(); b.len()];
    let r = residual(matrix, x, b, &mut ax)?;
    for i in 0..b.len() {
        let d = diagonal[i];
        if !T::is_finite(d) || d == T::zero() {
            return Err(error("Jacobi smoother encountered a zero diagonal"));
        }
        x[i] += omega * r[i] / d;
    }
    Ok(())
}

/// SSOR correction: `x += M^{-1} r` with
/// `M^{-1} = (D/omega + U)^{-1} (D/omega) (D/omega + L)^{-1}`.
fn ssor<T: Scalar>(
    matrix: &LevelMatrix<T>,
    diagonal: &[T],
    omega: T,
    x: &mut [T],
    b: &[T],
) -> Result<()> {
    if !T::is_finite(omega) || omega <= T::zero() {
        return Err(error("SSOR smoother requires a finite positive relaxation"));
    }
    let n = b.len();
    let mut ax = vec![T::zero(); n];
    let r = residual(matrix, x, b, &mut ax)?;

    // Forward solve (D/omega + L) y = r.
    let mut y = vec![T::zero(); n];
    for i in 0..n {
        let mut sum = r[i];
        for &(column, value) in matrix.row(i) {
            if column < i {
                sum -= value * y[column];
            }
        }
        let d = diagonal[i] / omega;
        if !T::is_finite(d) || d == T::zero() {
            return Err(error("SSOR smoother encountered a zero diagonal"));
        }
        y[i] = sum / d;
    }

    // Backward solve (D/omega + U) delta = (D/omega) y.
    let mut delta = vec![T::zero(); n];
    for i in (0..n).rev() {
        let d = diagonal[i] / omega;
        if !T::is_finite(d) || d == T::zero() {
            return Err(error("SSOR smoother encountered a zero diagonal"));
        }
        let mut sum = d * y[i];
        for &(column, value) in matrix.row(i) {
            if column > i {
                sum -= value * delta[column];
            }
        }
        delta[i] = sum / d;
    }

    for (xi, di) in x.iter_mut().zip(delta) {
        *xi += di;
    }
    Ok(())
}
