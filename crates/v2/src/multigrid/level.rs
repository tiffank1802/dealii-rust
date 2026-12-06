#![forbid(unsafe_code)]

//! Per-level sparse operator used by [`GeometricMultigrid`](crate::multigrid::GeometricMultigrid).
//!
//! [`LevelMatrix`] is a minimal row-wise sparse matrix over the generic scalar
//! `T`: it stores sorted `(column, value)` pairs per row and offers the
//! operations the multigrid needs -- matrix-vector product, diagonal, and a
//! dense direct solve used on the coarsest level. It is intentionally small;
//! the general-purpose CSR type lives in [`crate::lac`].

use std::collections::{BTreeMap, BTreeSet};

use crate::base::{Quadrature, Scalar};
use crate::dofs::DoFHandler;
use crate::fe::FiniteElement;
use crate::fe_values::{FEValues, UpdateFlags};
use crate::grid::Triangulation;
use crate::lac::{LinearOperator, VectorSpace};
use crate::mapping::Mapping;
use crate::{Result, error};

/// Row-wise sparse matrix over scalar `T` used as the level operator of the
/// geometric multigrid.
///
/// Rows are sorted by column and contain no duplicate or stored-zero entries;
/// [`LevelMatrix::new`] enforces these invariants.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelMatrix<T = f64> {
    rows: Vec<Vec<(usize, T)>>,
    n: usize,
}

impl<T: Scalar> LevelMatrix<T> {
    /// Build a matrix from explicit rows.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] when a row index is out of range, a column is not sorted
    /// strictly increasing, or a value is non-finite.
    pub fn new(rows: Vec<Vec<(usize, T)>>) -> Result<Self> {
        let n = rows.len();
        for row in &rows {
            let mut previous = None;
            for &(column, value) in row {
                if column >= n {
                    return Err(error("LevelMatrix: column index out of bounds"));
                }
                if previous.is_some_and(|previous| column <= previous) {
                    return Err(error(
                        "LevelMatrix: columns must be sorted and unique within a row",
                    ));
                }
                if !T::is_finite(value) {
                    return Err(error("LevelMatrix: entries must be finite"));
                }
                previous = Some(column);
            }
        }
        Ok(Self { rows, n })
    }

    /// Number of rows (and columns).
    pub fn rows(&self) -> usize {
        self.n
    }

    /// Stored `(column, value)` pairs of row `i`.
    pub fn row(&self, i: usize) -> &[(usize, T)] {
        &self.rows[i]
    }

    /// Diagonal entries; a missing diagonal entry is reported as zero.
    pub fn diagonal(&self) -> Vec<T> {
        (0..self.n)
            .map(|i| {
                self.rows[i]
                    .iter()
                    .find(|(column, _)| *column == i)
                    .map_or(T::zero(), |&(_, value)| value)
            })
            .collect()
    }

    /// Compute `dst = A * src`, overwriting `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] on vector dimension mismatch, non-finite input, or a
    /// non-finite row sum.
    pub fn mul(&self, dst: &mut [T], src: &[T]) -> Result<()> {
        if src.len() != self.n || dst.len() != self.n {
            return Err(error("LevelMatrix: vector dimension mismatch"));
        }
        if src.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("LevelMatrix: input vector must be finite"));
        }
        for (i, output) in dst.iter_mut().enumerate() {
            let mut sum = T::zero();
            for &(column, value) in &self.rows[i] {
                sum += value * src[column];
            }
            if !T::is_finite(sum) {
                return Err(error("LevelMatrix: non-finite matrix-vector product"));
            }
            *output = sum;
        }
        Ok(())
    }

    /// Solve `A * dst = rhs` by dense Gaussian elimination with partial
    /// pivoting, overwriting `dst`.
    ///
    /// The multigrid only calls this on the coarsest level, where the problem
    /// is small; the cost is cubic in the coarse DoF count.
    ///
    /// # Errors
    ///
    /// Returns [`Err`] on vector dimension mismatch, non-finite input, or a
    /// singular/ill-conditioned matrix.
    pub fn solve(&self, dst: &mut [T], rhs: &[T]) -> Result<()> {
        let n = self.n;
        if rhs.len() != n || dst.len() != n {
            return Err(error("LevelMatrix: solve vector dimension mismatch"));
        }
        if rhs.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("LevelMatrix: solve input must be finite"));
        }
        let mut dense = vec![vec![T::zero(); n]; n];
        let mut scale = T::zero();
        for (i, row) in self.rows.iter().enumerate() {
            for &(column, value) in row {
                dense[i][column] = value;
                if value.abs() > scale {
                    scale = value.abs();
                }
            }
        }
        if !T::is_finite(scale) || scale == T::zero() {
            return Err(error("LevelMatrix: cannot solve a zero matrix"));
        }
        let tolerance = T::epsilon() * T::from_f64(8.0 * n as f64) * scale;
        let mut b = rhs.to_vec();

        for k in 0..n {
            let mut pivot = k;
            let mut pivot_magnitude = dense[k][k].abs();
            for row in (k + 1)..n {
                let magnitude = dense[row][k].abs();
                if magnitude > pivot_magnitude {
                    pivot_magnitude = magnitude;
                    pivot = row;
                }
            }
            if !T::is_finite(pivot_magnitude) || pivot_magnitude <= tolerance {
                return Err(error("LevelMatrix: singular or ill-conditioned matrix"));
            }
            if pivot != k {
                dense.swap(k, pivot);
                b.swap(k, pivot);
            }
            let diagonal = dense[k][k];
            for row in (k + 1)..n {
                let factor = dense[row][k] / diagonal;
                if factor == T::zero() {
                    continue;
                }
                let bk = b[k];
                let (upper, lower) = dense.split_at_mut(row);
                let target = &mut lower[0];
                let source = &upper[k];
                for column in k..n {
                    target[column] -= factor * source[column];
                }
                b[row] -= factor * bk;
            }
        }

        for i in (0..n).rev() {
            let mut sum = b[i];
            for j in (i + 1)..n {
                sum -= dense[i][j] * dst[j];
            }
            dst[i] = sum / dense[i][i];
        }
        if dst.iter().any(|value| !T::is_finite(*value)) {
            return Err(error("LevelMatrix: non-finite solution"));
        }
        Ok(())
    }
}

/// Assemble the Poisson level operator
/// `A_ij = sum_cells sum_q JxW_q grad(phi_i) . grad(phi_j)` in `T`.
///
/// Orientation signs of the DoF handler are applied, and homogeneous Dirichlet
/// conditions are imposed on the boundary DoFs reported by
/// [`DoFHandler::boundary_dofs`]: each boundary row becomes the identity and the
/// corresponding columns are removed from the interior rows. The resulting
/// matrix is symmetric positive definite.
pub(crate) fn assemble_level<const DIM: usize, const SPACEDIM: usize, T, TRI, M>(
    triangulation: &TRI,
    dof_handler: &DoFHandler<DIM, SPACEDIM, T>,
    fe: &dyn FiniteElement<DIM, T>,
    quadrature: &Quadrature<DIM, T>,
    mapping: &M,
) -> Result<LevelMatrix<T>>
where
    T: Scalar,
    TRI: Triangulation<DIM, SPACEDIM, T>,
    M: Mapping<DIM, SPACEDIM, T>,
{
    if triangulation.n_active_cells() != dof_handler.n_cells() {
        return Err(error(
            "multigrid: DoFHandler cell count does not match the level triangulation",
        ));
    }
    let n_dofs = dof_handler.n_dofs();
    let n_components = fe.n_components();
    let n_local = dof_handler.dofs_per_cell();
    let mut rows: Vec<BTreeMap<usize, T>> = (0..n_dofs).map(|_| BTreeMap::new()).collect();

    for cell in 0..triangulation.n_active_cells() {
        let geometry = triangulation.cell_geometry(cell)?;
        let mut fe_values = FEValues::new(
            mapping,
            fe,
            quadrature,
            UpdateFlags::GRADIENTS | UpdateFlags::JXW,
        )?;
        fe_values.reinit(&geometry)?;
        let dofs = dof_handler.cell_dofs(cell)?;
        let signs = dof_handler.cell_dof_signs(cell)?;
        let mut local = vec![T::zero(); n_local * n_local];
        for q in 0..fe_values.n_quadrature_points() {
            let jxw = fe_values.jxw(q);
            for i in 0..n_local {
                for j in 0..n_local {
                    let mut dot = T::zero();
                    for comp in 0..n_components {
                        dot += fe_values
                            .shape_grad_component(i, comp, q)
                            .dot(fe_values.shape_grad_component(j, comp, q));
                    }
                    local[i * n_local + j] += jxw * dot;
                }
            }
        }
        for i in 0..n_local {
            let si = T::from_f64(signs[i] as f64);
            for j in 0..n_local {
                let sj = T::from_f64(signs[j] as f64);
                let value = si * sj * local[i * n_local + j];
                let entry = rows[dofs[i]].entry(dofs[j]).or_insert(T::zero());
                *entry += value;
            }
        }
    }

    // Homogeneous Dirichlet elimination: boundary rows become the identity and
    // boundary columns disappear from the interior rows. This keeps the level
    // operator symmetric positive definite.
    let boundary: BTreeSet<usize> = dof_handler.boundary_dofs().iter().copied().collect();
    for &b in &boundary {
        let row = &mut rows[b];
        row.clear();
        row.insert(b, T::one());
    }
    for (i, row) in rows.iter_mut().enumerate() {
        if boundary.contains(&i) {
            continue;
        }
        for b in &boundary {
            row.remove(b);
        }
    }

    let rows: Vec<Vec<(usize, T)>> = rows
        .into_iter()
        .map(|row| row.into_iter().collect())
        .collect();
    LevelMatrix::new(rows)
}

impl<T> LinearOperator<Vec<T>, T> for LevelMatrix<T>
where
    T: Scalar,
    Vec<T>: VectorSpace<T>,
{
    fn dim(&self) -> usize {
        self.n
    }

    fn vmult(&self, dst: &mut Vec<T>, src: &Vec<T>) -> Result<()> {
        LevelMatrix::mul(self, dst.as_mut_slice(), src.as_slice())
    }
}
