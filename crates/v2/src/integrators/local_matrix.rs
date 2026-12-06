#![forbid(unsafe_code)]

//! Dense local matrix container used by the cell-level integrators.
//!
//! [`LocalMatrix`] is a small row-major dense matrix with runtime dimensions:
//! local DoF counts are only known when an element is instantiated, so
//! compile-time `ROWS`/`COLS` parameters would force every caller into the same
//! const-generic gymnastics the assembly layer avoids. It interoperates with
//! [`CellContribution`](crate::assemble::CellContribution) through
//! [`LocalMatrix::as_slice`] / [`LocalMatrix::into_row_major`].

use crate::base::Scalar;
use crate::{Result, error};
use std::ops::{Index, IndexMut};

/// Small dense matrix in row-major order with scalar `T` (`f64` by default).
///
/// Entries are addressed by a `(row, column)` tuple through [`Index`] and
/// [`IndexMut`], which panic on out-of-range indices exactly like slice
/// indexing. Fallible accessors ([`Self::get`], [`Self::set`], [`Self::add`])
/// return an error instead and are meant for boundary code.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalMatrix<T = f64> {
    rows: usize,
    cols: usize,
    entries: Vec<T>,
}

impl<T: Scalar> LocalMatrix<T> {
    /// Zero-initialized `rows` by `cols` matrix.
    pub fn zero(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            entries: vec![T::zero(); rows * cols],
        }
    }

    /// Construct from row-major `entries`, requiring `entries.len() == rows * cols`.
    pub fn from_row_major(rows: usize, cols: usize, entries: Vec<T>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| error("LocalMatrix dimensions overflow"))?;
        if entries.len() != expected {
            return Err(error(
                "LocalMatrix entry count does not match its dimensions",
            ));
        }
        Ok(Self {
            rows,
            cols,
            entries,
        })
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Whether the matrix has as many rows as columns.
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Total number of stored entries (`rows * cols`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the matrix stores no entries at all.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Entry at `(row, col)`, or an error when the index is out of range.
    pub fn get(&self, row: usize, col: usize) -> Result<T> {
        self.check_index(row, col)?;
        Ok(self.entries[row * self.cols + col])
    }

    /// Overwrite the entry at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, value: T) -> Result<()> {
        self.check_index(row, col)?;
        self.entries[row * self.cols + col] = value;
        Ok(())
    }

    /// Accumulate `value` into the entry at `(row, col)`.
    pub fn add(&mut self, row: usize, col: usize, value: T) -> Result<()> {
        self.check_index(row, col)?;
        self.entries[row * self.cols + col] += value;
        Ok(())
    }

    /// Validate a `(row, col)` index against the matrix dimensions.
    fn check_index(&self, row: usize, col: usize) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(error("LocalMatrix index out of bounds"));
        }
        Ok(())
    }

    /// Borrow all entries in row-major order.
    pub fn as_slice(&self) -> &[T] {
        &self.entries
    }

    /// Consume the matrix and return its row-major entries.
    pub fn into_row_major(self) -> Vec<T> {
        self.entries
    }

    /// Transpose, swapping rows and columns.
    pub fn transpose(&self) -> Self {
        let mut entries = vec![T::zero(); self.entries.len()];
        for row in 0..self.rows {
            for col in 0..self.cols {
                entries[col * self.rows + row] = self.entries[row * self.cols + col];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            entries,
        }
    }

    /// Matrix-vector product `A * x`; `x` must have `cols` entries.
    pub fn matvec(&self, x: &[T]) -> Result<Vec<T>> {
        if x.len() != self.cols {
            return Err(error(
                "LocalMatrix::matvec input length does not match column count",
            ));
        }
        let mut out = vec![T::zero(); self.rows];
        for (row, slot) in out.iter_mut().enumerate() {
            let mut sum = T::zero();
            for (col, &value) in x.iter().enumerate() {
                sum += self.entries[row * self.cols + col] * value;
            }
            *slot = sum;
        }
        Ok(out)
    }

    /// Quadratic form `x^T * A * x`; requires a square matrix and `x.len() == rows`.
    pub fn quadratic_form(&self, x: &[T]) -> Result<T> {
        if !self.is_square() {
            return Err(error(
                "LocalMatrix::quadratic_form requires a square matrix",
            ));
        }
        if x.len() != self.rows {
            return Err(error(
                "LocalMatrix::quadratic_form input length does not match the dimension",
            ));
        }
        let mut sum = T::zero();
        for row in 0..self.rows {
            for col in 0..self.cols {
                sum += x[row] * self.entries[row * self.cols + col] * x[col];
            }
        }
        Ok(sum)
    }

    /// Whether every entry is finite (`NaN` and infinities are rejected).
    pub fn is_finite(&self) -> bool {
        self.entries.iter().all(|&value| T::is_finite(value))
    }

    /// Whether the matrix is square and `|A(i,j) - A(j,i)| <= tolerance` everywhere.
    pub fn is_symmetric(&self, tolerance: T) -> bool {
        if !self.is_square() {
            return false;
        }
        for row in 0..self.rows {
            for col in 0..row {
                let difference =
                    self.entries[row * self.cols + col] - self.entries[col * self.cols + row];
                if difference.abs() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    /// Whether the matrix is symmetric positive definite, decided by an
    /// unpivoted Cholesky factorization.
    ///
    /// A non-square matrix, a non-positive pivot, or a zero off-diagonal pivot
    /// divisor all return `false`. The check has no tolerance: a matrix that is
    /// only positive semi-definite may pass when rounding leaves a tiny
    /// positive pivot, so callers with borderline spectra should also inspect
    /// the smallest pivot themselves.
    pub fn is_positive_definite(&self) -> bool {
        if !self.is_square() {
            return false;
        }
        let n = self.rows;
        // Lower-triangular Cholesky factor, row-major.
        let mut lower = vec![T::zero(); n * n];
        for row in 0..n {
            for col in 0..=row {
                let mut sum = self.entries[row * n + col];
                for k in 0..col {
                    sum -= lower[row * n + k] * lower[col * n + k];
                }
                if row == col {
                    if !T::is_finite(sum) || sum <= T::zero() {
                        return false;
                    }
                    lower[row * n + row] = sum.sqrt();
                } else {
                    let pivot = lower[col * n + col];
                    if !T::is_finite(pivot) || pivot <= T::zero() {
                        return false;
                    }
                    lower[row * n + col] = sum / pivot;
                }
            }
        }
        true
    }

    /// Multiply every entry by `factor` in place.
    pub fn scale(&mut self, factor: T) {
        for value in &mut self.entries {
            *value *= factor;
        }
    }
}

impl<T> Index<(usize, usize)> for LocalMatrix<T> {
    type Output = T;

    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        assert!(
            row < self.rows && col < self.cols,
            "LocalMatrix index ({row}, {col}) out of bounds ({}x{})",
            self.rows,
            self.cols
        );
        &self.entries[row * self.cols + col]
    }
}

impl<T> IndexMut<(usize, usize)> for LocalMatrix<T> {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        assert!(
            row < self.rows && col < self.cols,
            "LocalMatrix index ({row}, {col}) out of bounds ({}x{})",
            self.rows,
            self.cols
        );
        &mut self.entries[row * self.cols + col]
    }
}
