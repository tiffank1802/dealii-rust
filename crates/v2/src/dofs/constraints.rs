#![forbid(unsafe_code)]

//! Algebraic affine constraints `x = C y + g` on the original DoF vector.
//!
//! Constraints are collected line by line (`x_i = g_i + Σ c_ij x_j`), then
//! resolved by [`AffineConstraints::close`], which expands chained relations
//! and rejects cycles. Condensation assembles the reduced system
//! `Cᵀ A C y = Cᵀ (b − A g)` over the free degrees of freedom, preserving
//! symmetry for symmetric `A`; [`AffineConstraints::reconstruct`] recovers the
//! full vector `x = C y + g`.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.

use crate::base::Scalar;
use crate::lac::{SparseBuilder, SparseMatrix};
use crate::{Result, error};
use std::collections::{BTreeMap, BTreeSet};

/// One constrained degree of freedom: `x[index] = inhomogeneity + Σ entries`.
///
/// Entries are `(master, coefficient)` pairs. Before [`AffineConstraints::close`]
/// they are raw insertions; afterwards they are merged, sorted by master index,
/// and every master is itself unconstrained.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintLine<T = f64> {
    entries: Vec<(usize, T)>,
    inhomogeneity: T,
}

impl<T> ConstraintLine<T> {
    /// Master `(index, coefficient)` pairs of this relation.
    pub fn entries(&self) -> &[(usize, T)] {
        &self.entries
    }

    /// Constant offset of this relation.
    pub fn inhomogeneity(&self) -> T
    where
        T: Copy,
    {
        self.inhomogeneity
    }
}

/// Builder and container for affine constraints `x = C y + g`.
///
/// Each line starts unconstrained. [`Self::add_line`] declares a constrained
/// index, [`Self::add_entry`] adds a master term, and [`Self::set_inhomogeneity`]
/// sets its offset. [`Self::add_constraint`] performs all three in one call.
/// [`Self::close`] resolves dependency chains and must succeed before any
/// condensation method is used.
#[derive(Debug, Clone, PartialEq)]
pub struct AffineConstraints<T: Scalar = f64> {
    lines: Vec<Option<ConstraintLine<T>>>,
    closed: bool,
}

impl<T: Scalar> AffineConstraints<T> {
    /// Create constraints for `size` original degrees of freedom.
    pub fn new(size: usize) -> Self {
        Self {
            lines: vec![None; size],
            closed: false,
        }
    }

    /// Number of original degrees of freedom.
    pub fn size(&self) -> usize {
        self.lines.len()
    }

    /// Whether [`Self::close`] has completed successfully.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Whether degree of freedom `index` is constrained.
    ///
    /// Returns `false` for indices outside `0..size()`.
    pub fn is_constrained(&self, index: usize) -> bool {
        self.lines.get(index).is_some_and(Option::is_some)
    }

    /// Whether at least one line has a nonzero inhomogeneity.
    pub fn has_inhomogeneities(&self) -> bool {
        self.lines
            .iter()
            .flatten()
            .any(|line| line.inhomogeneity != T::zero())
    }

    /// Constraint line of degree of freedom `index`.
    ///
    /// Returns `Ok(None)` when the index is unconstrained and an error when it
    /// is outside `0..size()`. Before [`Self::close`] the line is the raw
    /// insertion; afterwards it is the resolved relation.
    pub fn get(&self, index: usize) -> Result<Option<&ConstraintLine<T>>> {
        self.lines
            .get(index)
            .map(Option::as_ref)
            .ok_or_else(|| error("constraint index out of bounds"))
    }

    /// Declare degree of freedom `index` constrained.
    ///
    /// Re-declaring an already constrained line is a no-op, matching deal.II.
    pub fn add_line(&mut self, index: usize) -> Result<()> {
        self.ensure_open()?;
        let line = self
            .lines
            .get_mut(index)
            .ok_or_else(|| error("constraint index out of bounds"))?;
        if line.is_none() {
            *line = Some(ConstraintLine {
                entries: Vec::new(),
                inhomogeneity: T::zero(),
            });
        }
        Ok(())
    }

    /// Add the term `weight * x[column]` to the constraint on `line`.
    ///
    /// The line must have been declared with [`Self::add_line`]. Duplicate
    /// columns are merged by [`Self::close`] and zero weights are discarded
    /// there, so repeated insertions are harmless.
    pub fn add_entry(&mut self, line: usize, column: usize, weight: T) -> Result<()> {
        self.ensure_open()?;
        if column >= self.lines.len() {
            return Err(error("constraint index out of bounds"));
        }
        if !weight.is_finite() {
            return Err(error("constraint entry must be finite"));
        }
        let target = self
            .lines
            .get_mut(line)
            .ok_or_else(|| error("constraint index out of bounds"))?
            .as_mut()
            .ok_or_else(|| error("cannot add entry to unconstrained line"))?;
        target.entries.push((column, weight));
        Ok(())
    }

    /// Add a complete constraint `x[line] = inhomogeneity + Σ entries`.
    ///
    /// Validates every index and value before mutating, so a rejected call
    /// leaves the builder unchanged.
    pub fn add_constraint(
        &mut self,
        line: usize,
        entries: &[(usize, T)],
        inhomogeneity: T,
    ) -> Result<()> {
        self.ensure_open()?;
        if line >= self.lines.len() {
            return Err(error("constraint index out of bounds"));
        }
        if !inhomogeneity.is_finite() {
            return Err(error("constraint inhomogeneity must be finite"));
        }
        for &(column, weight) in entries {
            if column >= self.lines.len() {
                return Err(error("constraint index out of bounds"));
            }
            if !weight.is_finite() {
                return Err(error("constraint entry must be finite"));
            }
        }

        let target = self.lines[line].get_or_insert_with(|| ConstraintLine {
            entries: Vec::new(),
            inhomogeneity: T::zero(),
        });
        target.entries.extend_from_slice(entries);
        target.inhomogeneity = inhomogeneity;
        Ok(())
    }

    /// Add the signed identification `x[line] = sign * x[master]`.
    ///
    /// This is the constraint form of an orientation relation: a cell-local
    /// DoF that equals the negative of its global counterpart becomes a line
    /// with a single master entry of weight `-1`. `sign` must be `+1` or `-1`;
    /// any other value is rejected before the builder is mutated.
    pub fn add_signed_identification(
        &mut self,
        line: usize,
        master: usize,
        sign: i8,
    ) -> Result<()> {
        let weight = match sign {
            1 => T::one(),
            -1 => -T::one(),
            _ => return Err(error("signed identification requires sign +1 or -1")),
        };
        self.add_constraint(line, &[(master, weight)], T::zero())
    }

    /// Set the inhomogeneity `g[line]` of an already constrained line.
    pub fn set_inhomogeneity(&mut self, line: usize, value: T) -> Result<()> {
        self.ensure_open()?;
        if !value.is_finite() {
            return Err(error("constraint inhomogeneity must be finite"));
        }
        let target = self
            .lines
            .get_mut(line)
            .ok_or_else(|| error("constraint index out of bounds"))?
            .as_mut()
            .ok_or_else(|| error("cannot set inhomogeneity of unconstrained line"))?;
        target.inhomogeneity = value;
        Ok(())
    }

    /// Resolve all dependency chains and reject cycles.
    ///
    /// Entries of each line are sorted, duplicate columns are summed, and zero
    /// coefficients are discarded. A line whose master is itself constrained is
    /// expanded iteratively (no recursion) until every remaining master is
    /// free; inhomogeneities are expanded the same way. Calling `close` on an
    /// already closed object is a no-op.
    ///
    /// # Errors
    ///
    /// Returns an error for a cycle (including a nonzero self-dependency) or
    /// when an expanded coefficient or inhomogeneity overflows to a non-finite
    /// value.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }

        let n = self.lines.len();
        let mut lines = self.lines.clone();

        // Normalize each line: sort by master, merge duplicates, drop zeros.
        for line in lines.iter_mut().flatten() {
            line.entries.sort_by_key(|&(column, _)| column);
            let mut merged: Vec<(usize, T)> = Vec::with_capacity(line.entries.len());
            for &(column, weight) in &line.entries {
                if let Some(last) = merged.last_mut() {
                    if last.0 == column {
                        last.1 += weight;
                        if !last.1.is_finite() {
                            return Err(error("nonfinite constraint coefficient"));
                        }
                        continue;
                    }
                }
                merged.push((column, weight));
            }
            merged.retain(|&(_, weight)| weight != T::zero());
            line.entries = merged;
        }

        // Kahn topological order over constrained lines: a line becomes ready
        // only once every constrained master has been resolved.
        let mut indegree = vec![0usize; n];
        let mut dependents = vec![Vec::new(); n];
        for (line, constraint) in lines.iter().enumerate() {
            if let Some(constraint) = constraint {
                for &(master, _) in &constraint.entries {
                    if lines[master].is_some() {
                        indegree[line] += 1;
                        dependents[master].push(line);
                    }
                }
            }
        }
        let mut ready: BTreeSet<usize> = (0..n)
            .filter(|&line| lines[line].is_some() && indegree[line] == 0)
            .collect();
        let n_constrained = lines.iter().flatten().count();
        let mut resolved: Vec<Option<ConstraintLine<T>>> = vec![None; n];
        let mut completed = 0usize;

        while let Some(&line) = ready.iter().next() {
            ready.remove(&line);
            let constraint = lines[line]
                .as_ref()
                .ok_or_else(|| error("invalid constraint state"))?;
            let mut inhomogeneity = constraint.inhomogeneity;
            let mut combined: BTreeMap<usize, T> = BTreeMap::new();
            for &(master, weight) in &constraint.entries {
                match &resolved[master] {
                    Some(master_line) => {
                        inhomogeneity += weight * master_line.inhomogeneity;
                        if !inhomogeneity.is_finite() {
                            return Err(error("nonfinite expanded constraint inhomogeneity"));
                        }
                        for &(column, value) in &master_line.entries {
                            let entry = combined.entry(column).or_insert(T::zero());
                            *entry += weight * value;
                            if !entry.is_finite() {
                                return Err(error("nonfinite expanded constraint coefficient"));
                            }
                        }
                    }
                    None => {
                        let entry = combined.entry(master).or_insert(T::zero());
                        *entry += weight;
                    }
                }
            }
            combined.retain(|_, value| *value != T::zero());
            resolved[line] = Some(ConstraintLine {
                entries: combined.into_iter().collect(),
                inhomogeneity,
            });
            completed += 1;
            for &next in &dependents[line] {
                indegree[next] -= 1;
                if indegree[next] == 0 {
                    ready.insert(next);
                }
            }
        }

        if completed != n_constrained {
            return Err(error("cyclic affine constraints"));
        }

        self.lines = resolved;
        self.closed = true;
        Ok(())
    }

    /// Original indices of the reduced unknowns, in ascending order.
    ///
    /// The reduced vector and matrix use this order: reduced index `r`
    /// corresponds to original degree of freedom `free_dofs()[r]`.
    pub fn free_dofs(&self) -> Vec<usize> {
        (0..self.lines.len())
            .filter(|&index| self.lines[index].is_none())
            .collect()
    }

    /// Map every original index to its reduced index, or `None` when constrained.
    fn reduced_index_map(&self) -> (Vec<usize>, Vec<Option<usize>>) {
        let free_dofs = self.free_dofs();
        let mut reduced_of = vec![None; self.lines.len()];
        for (reduced, &dof) in free_dofs.iter().enumerate() {
            reduced_of[dof] = Some(reduced);
        }
        (free_dofs, reduced_of)
    }

    /// Row `row` of the transformation matrix `C` in reduced coordinates.
    fn reduced_row(&self, reduced_of: &[Option<usize>], row: usize) -> Result<Vec<(usize, f64)>> {
        match &self.lines[row] {
            Some(line) => line
                .entries
                .iter()
                .map(|&(master, weight)| {
                    reduced_of[master]
                        .map(|reduced| (reduced, weight.to_f64()))
                        .ok_or_else(|| error("invalid constraint dependency"))
                })
                .collect(),
            None => Ok(vec![(
                reduced_of[row].ok_or_else(|| error("invalid constraint state"))?,
                1.0,
            )]),
        }
    }

    /// Assemble the reduced system `(Cᵀ A C, Cᵀ (b − A g))`.
    ///
    /// The reduced matrix has dimension `free_dofs().len()` and is symmetric
    /// whenever `A` is symmetric. Inhomogeneities are handled by shifting the
    /// right hand side by `A g` before the projection. After solving, use
    /// [`Self::reconstruct`] to recover the full vector.
    ///
    /// # Errors
    ///
    /// Requires a successful [`Self::close`], matching dimensions (`matrix` is
    /// `size() × size()` and `rhs.len() == size()`), a finite right hand side,
    /// and finite condensed arithmetic.
    pub fn condense(&self, matrix: &SparseMatrix, rhs: &[T]) -> Result<(SparseMatrix, Vec<T>)> {
        self.ensure_closed()?;
        let n = self.lines.len();
        if matrix.rows() != n || matrix.cols() != n {
            return Err(error("constraint/matrix dimension mismatch"));
        }
        if rhs.len() != n {
            return Err(error("constraint/vector dimension mismatch"));
        }
        if rhs.iter().any(|value| !value.is_finite()) {
            return Err(error("right hand side must be finite"));
        }

        let (free_dofs, reduced_of) = self.reduced_index_map();
        let m = free_dofs.len();

        let offsets: Vec<f64> = self
            .lines
            .iter()
            .map(|line| {
                line.as_ref()
                    .map_or(0.0, |line| line.inhomogeneity.to_f64())
            })
            .collect();
        let ag = matrix.mul(&offsets)?;

        let mut builder = SparseBuilder::new(m, m);
        let mut reduced_rhs = vec![0.0_f64; m];

        for row in 0..n {
            let row_terms = self.reduced_row(&reduced_of, row)?;
            let residual = rhs[row].to_f64() - ag[row];
            if !residual.is_finite() {
                return Err(error("nonfinite shifted right hand side"));
            }
            for &(reduced, left) in &row_terms {
                reduced_rhs[reduced] += left * residual;
                if !reduced_rhs[reduced].is_finite() {
                    return Err(error("nonfinite reduced right hand side"));
                }
            }

            for (column, entry) in matrix.row_entries(row) {
                if entry == 0.0 {
                    continue;
                }
                let column_terms = self.reduced_row(&reduced_of, column)?;
                for &(row_reduced, left) in &row_terms {
                    for &(column_reduced, right) in &column_terms {
                        let value = left * entry * right;
                        if !value.is_finite() {
                            return Err(error("nonfinite condensed matrix entry"));
                        }
                        if value != 0.0 {
                            builder.add(row_reduced, column_reduced, value)?;
                        }
                    }
                }
            }
        }

        let reduced_rhs = reduced_rhs
            .into_iter()
            .map(|value| {
                let converted = T::from_f64(value);
                if converted.is_finite() {
                    Ok(converted)
                } else {
                    Err(error("nonfinite reduced right hand side"))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        Ok((builder.finalize()?, reduced_rhs))
    }

    /// Condense a residual vector with homogeneous constraints.
    ///
    /// Returns `Cᵀ v` restricted to the reduced unknowns, in [`Self::free_dofs`]
    /// order: free entries are kept, constrained entries are distributed to
    /// their masters and dropped. Inhomogeneities are not supported here; use
    /// [`Self::condense`] with a matrix for those.
    pub fn condense_vector(&self, vector: &[T]) -> Result<Vec<T>> {
        self.ensure_closed()?;
        let n = self.lines.len();
        if vector.len() != n {
            return Err(error("constraint/vector dimension mismatch"));
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(error("vector must be finite"));
        }
        if self.has_inhomogeneities() {
            return Err(error(
                "vector condensation requires homogeneous constraints",
            ));
        }

        let (free_dofs, reduced_of) = self.reduced_index_map();
        let mut reduced = vec![T::zero(); free_dofs.len()];
        for (index, &dof) in free_dofs.iter().enumerate() {
            reduced[index] = vector[dof];
        }
        for (index, line) in self.lines.iter().enumerate() {
            if let Some(line) = line {
                let value = vector[index];
                for &(master, weight) in &line.entries {
                    let target =
                        reduced_of[master].ok_or_else(|| error("invalid constraint dependency"))?;
                    reduced[target] += weight * value;
                }
            }
        }
        if reduced.iter().any(|value| !value.is_finite()) {
            return Err(error("nonfinite condensed vector entry"));
        }
        Ok(reduced)
    }

    /// Recover the full vector from a reduced solution: `x = C y + g`.
    ///
    /// `reduced` is indexed in [`Self::free_dofs`] order. Free entries are
    /// copied and every constrained line is evaluated from its masters.
    pub fn reconstruct(&self, reduced: &[T]) -> Result<Vec<T>> {
        self.ensure_closed()?;
        let (free_dofs, _) = self.reduced_index_map();
        if reduced.len() != free_dofs.len() {
            return Err(error("constraint/reduced vector dimension mismatch"));
        }
        if reduced.iter().any(|value| !value.is_finite()) {
            return Err(error("reduced vector must be finite"));
        }

        let mut full = vec![T::zero(); self.lines.len()];
        for (index, &dof) in free_dofs.iter().enumerate() {
            full[dof] = reduced[index];
        }
        for (index, line) in self.lines.iter().enumerate() {
            if let Some(line) = line {
                let mut value = line.inhomogeneity;
                for &(master, weight) in &line.entries {
                    value += weight * full[master];
                }
                if !value.is_finite() {
                    return Err(error("nonfinite constraint reconstruction"));
                }
                full[index] = value;
            }
        }
        Ok(full)
    }

    fn ensure_open(&self) -> Result<()> {
        if self.closed {
            return Err(error("affine constraints are already closed"));
        }
        Ok(())
    }

    fn ensure_closed(&self) -> Result<()> {
        if !self.closed {
            return Err(error(
                "affine constraints must be closed before condensation",
            ));
        }
        Ok(())
    }
}
