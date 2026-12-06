//! V2-native sparse matrix assembly and CSR storage.
//!
//! All algorithms are implemented from first principles with std only and no
//! unsafe code. Compression is deterministic: entries are stably sorted by
//! `(row, col)`, so duplicate contributions are summed in insertion order.

use crate::Result;
use crate::error;

/// Incremental sparse matrix builder in COO form.
///
/// Duplicates are summed during [`Self::finalize`]. Out-of-range indices and
/// non-finite values are rejected by [`Self::add`]; non-finite duplicate sums
/// and dimension overflow are rejected by [`Self::finalize`]. Empty rows are
/// preserved in the resulting CSR matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseBuilder {
    rows: usize,
    cols: usize,
    entries: Vec<(usize, usize, f64)>,
}

impl SparseBuilder {
    /// Create an empty builder for a `rows` by `cols` matrix.
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            entries: Vec::new(),
        }
    }

    /// Matrix row count.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Matrix column count.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of insertions, including duplicates and stored zeros.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entry has been inserted.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Add an entry, rejecting out-of-range indices and non-finite values.
    pub fn add(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(error("matrix index out of bounds"));
        }
        if !value.is_finite() {
            return Err(error("matrix entry must be finite"));
        }
        self.entries.push((row, col, value));
        Ok(())
    }

    /// Compress the builder into deterministic CSR form.
    pub fn finalize(self) -> Result<SparseMatrix> {
        self.into_csr_impl()
    }

    /// Compatibility alias for the v1 `CooBuilder::into_csr` API.
    pub fn into_csr(self) -> Result<SparseMatrix> {
        self.finalize()
    }

    fn into_csr_impl(mut self) -> Result<SparseMatrix> {
        self.entries.sort_by_key(|entry| (entry.0, entry.1));
        let mut merged: Vec<(usize, usize, f64)> = Vec::with_capacity(self.entries.len());
        for (row, col, value) in self.entries {
            if let Some(last) = merged.last_mut() {
                if last.0 == row && last.1 == col {
                    last.2 += value;
                    if !last.2.is_finite() {
                        return Err(error("nonfinite sum of matrix entries"));
                    }
                    continue;
                }
            }
            merged.push((row, col, value));
        }

        let row_ptr_len = self
            .rows
            .checked_add(1)
            .ok_or_else(|| error("matrix size overflow"))?;
        let mut row_ptr = vec![0; row_ptr_len];
        let mut col_idx = Vec::with_capacity(merged.len());
        let mut values = Vec::with_capacity(merged.len());
        for (row, col, value) in merged {
            row_ptr[row + 1] += 1;
            col_idx.push(col);
            values.push(value);
        }
        for row in 0..self.rows {
            row_ptr[row + 1] += row_ptr[row];
        }

        Ok(SparseMatrix {
            rows: self.rows,
            cols: self.cols,
            row_ptr,
            col_idx,
            values,
        })
    }
}

/// Compressed sparse row matrix with sorted column indices.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl SparseMatrix {
    /// Matrix row count.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Matrix column count.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of explicitly stored entries, including stored numerical zeros.
    pub fn stored_entries(&self) -> usize {
        self.values.len()
    }

    /// CSR row offsets; length is `rows() + 1`.
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Column index of each stored entry.
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Value of each stored entry.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Iterate stored `(col, value)` pairs in row `row`.
    pub fn row_entries(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        self.col_idx[start..end]
            .iter()
            .copied()
            .zip(self.values[start..end].iter().copied())
    }

    /// Read one entry, returning zero for an unstored position.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(error("matrix index out of bounds"));
        }
        for k in self.row_ptr[row]..self.row_ptr[row + 1] {
            if self.col_idx[k] == col {
                return Ok(self.values[k]);
            }
        }
        Ok(0.0)
    }

    /// Multiply by a vector, with validation at the public boundary.
    pub fn mul(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(error("matrix/vector dimension mismatch"));
        }
        if x.iter().any(|value| !value.is_finite()) {
            return Err(error("vector must be finite"));
        }
        let mut result = vec![0.0; self.rows];
        for (row, output) in result.iter_mut().enumerate() {
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                *output += self.values[k] * x[self.col_idx[k]];
            }
            if !output.is_finite() {
                return Err(error("nonfinite matrix/vector product"));
            }
        }
        Ok(result)
    }
}

/// Compatibility alias for the v1 `CooBuilder` name.
pub type CooBuilder = SparseBuilder;
/// Compatibility alias for the v1 `CsrMatrix` name.
pub type CsrMatrix = SparseMatrix;
