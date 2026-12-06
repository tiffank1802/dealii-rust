#![forbid(unsafe_code)]

//! Affine mappings on the reference simplex.
//!
//! The reference simplex in `DIM` dimensions is
//! `{xi in [0, 1]^DIM : sum xi <= 1}` with vertices `v_0 = 0` and `v_i = e_i`
//! (`i = 1..=DIM`), the same numbering used by
//! [`FeSimplex`](crate::fe::FeSimplex). [`MappingSimplex`] maps it affinely onto
//! a physical simplex:
//!
//! ```text
//! x(xi) = v_0 + sum_{k=0}^{DIM-1} (v_{k+1} - v_0) xi_k,   J[:, k] = v_{k+1} - v_0
//! ```
//!
//! The Jacobian is constant, so the determinant, inverse, and Gram-based
//! pseudo-inverse are exact for every reference point. Vertices may live in
//! `SPACEDIM >= DIM` ambient dimensions: square cells expose `det J` and
//! `J^{-1}`, embedded cells expose `det(J^T J)` and the pseudo-inverse
//! `J^+ = (J^T J)^{-1} J^T` with `J^+ J = I`.
//!
//! All algorithms are implemented from first principles under ADR-0002 with
//! zero external dependencies and `#![forbid(unsafe_code)]`.

use std::fmt;
use std::marker::PhantomData;

use crate::base::{Point, Scalar, Tensor2, TensorRect};
use crate::fe::ReferenceCell;
use crate::grid::CellGeometry;
use crate::{Result, error};

use super::q1::Mapping;

/// Affine mapping between the reference simplex and a physical simplex whose
/// vertices live in `SPACEDIM` dimensions (`SPACEDIM = DIM` by default).
///
/// The physical cell is given by a [`CellGeometry`] with `DIM + 1` vertices in
/// canonical reference-simplex order (see [`crate::grid::SimplexTriangulation`]).
pub struct MappingSimplex<const DIM: usize, const SPACEDIM: usize = DIM, T = f64>(
    PhantomData<fn() -> T>,
);

impl<const DIM: usize, const SPACEDIM: usize, T> Copy for MappingSimplex<DIM, SPACEDIM, T> {}

impl<const DIM: usize, const SPACEDIM: usize, T> Clone for MappingSimplex<DIM, SPACEDIM, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> fmt::Debug for MappingSimplex<DIM, SPACEDIM, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MappingSimplex").finish()
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> PartialEq for MappingSimplex<DIM, SPACEDIM, T> {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> Eq for MappingSimplex<DIM, SPACEDIM, T> {}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> Default
    for MappingSimplex<DIM, SPACEDIM, T>
{
    fn default() -> Self {
        Self::new()
    }
}

/// Validate that `cell` has `DIM + 1` finite vertices and `xi` is finite.
fn validate_inputs<const DIM: usize, const SPACEDIM: usize, T: Scalar>(
    cell: &CellGeometry<DIM, SPACEDIM, T>,
    xi: Point<DIM, T>,
) -> Result<()> {
    if DIM == 0 {
        return Err(error("simplex mapping requires DIM >= 1"));
    }
    let expected = DIM
        .checked_add(1)
        .ok_or_else(|| error("simplex vertex count overflow"))?;
    if cell.vertices.len() != expected {
        return Err(error("simplex cell must have exactly DIM + 1 vertices"));
    }
    if cell
        .vertices
        .iter()
        .any(|point| point.0.iter().any(|coordinate| !T::is_finite(*coordinate)))
    {
        return Err(error("cell vertex coordinates must be finite"));
    }
    if xi.0.iter().any(|coordinate| !T::is_finite(*coordinate)) {
        return Err(error("reference coordinates must be finite"));
    }
    Ok(())
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> MappingSimplex<DIM, SPACEDIM, T> {
    /// Construct an affine simplex mapping for a `DIM`-dimensional reference
    /// simplex with vertices in `SPACEDIM` dimensions.
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Evaluate `det(J^T J)` and the pseudo-inverse `J^+ = (J^T J)^{-1} J^T`
    /// of the affine Jacobian at `xi`.
    ///
    /// This is the embedded-cell counterpart of
    /// [`Mapping::jacobian_det_and_inv`]: `J^+ J = I_DIM`, and `J J^+` is the
    /// orthogonal projection onto the tangent space of the cell. The returned
    /// determinant is the squared surface element factor used for `JxW`.
    ///
    /// # Errors
    ///
    /// Returns an error for a malformed cell (wrong vertex count, non-finite
    /// coordinates) or a degenerate cell (`det(J^T J)` not finite and
    /// positive).
    pub fn jacobian_gram_det_and_pseudo_inverse(
        &self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        xi: Point<DIM, T>,
    ) -> Result<(T, TensorRect<DIM, SPACEDIM, T>)> {
        let jacobian = self.jacobian(cell, xi)?;
        let gram = jacobian.gram();
        let determinant = gram.determinant();
        if !T::is_finite(determinant) || determinant <= T::zero() {
            return Err(error(
                "simplex Jacobian Gram determinant must be finite and positive",
            ));
        }
        let gram_inverse = gram.inverse()?;
        let mut data = [[T::zero(); SPACEDIM]; DIM];
        for i in 0..DIM {
            for row in 0..SPACEDIM {
                let mut sum = T::zero();
                for k in 0..DIM {
                    sum += gram_inverse.0[i][k] * jacobian.0[row][k];
                }
                data[i][row] = sum;
            }
        }
        Ok((determinant, TensorRect(data)))
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> Mapping<DIM, SPACEDIM, T>
    for MappingSimplex<DIM, SPACEDIM, T>
{
    fn reference_cell(&self) -> ReferenceCell {
        ReferenceCell::Simplex
    }

    fn transform_unit_to_real(
        &self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        xi: Point<DIM, T>,
    ) -> Result<Point<SPACEDIM, T>> {
        validate_inputs(cell, xi)?;
        let base = cell.vertices[0];
        let mut out = base.0;
        for (k, vertex) in cell.vertices.iter().skip(1).enumerate() {
            for (row, slot) in out.iter_mut().enumerate() {
                *slot += (vertex.0[row] - base.0[row]) * xi.0[k];
            }
        }
        Point::new(out)
    }

    fn jacobian(
        &self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        xi: Point<DIM, T>,
    ) -> Result<TensorRect<SPACEDIM, DIM, T>> {
        validate_inputs(cell, xi)?;
        let base = cell.vertices[0];
        let mut jacobian = [[T::zero(); DIM]; SPACEDIM];
        for (k, vertex) in cell.vertices.iter().skip(1).enumerate() {
            for (row, column) in jacobian.iter_mut().enumerate() {
                column[k] = vertex.0[row] - base.0[row];
            }
        }
        if jacobian.iter().flatten().any(|entry| !T::is_finite(*entry)) {
            return Err(error("non-finite Jacobian entry"));
        }
        Ok(TensorRect(jacobian))
    }

    fn jacobian_det_and_inv(
        &self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        xi: Point<DIM, T>,
    ) -> Result<(T, Tensor2<DIM, T>)> {
        if SPACEDIM != DIM {
            return Err(error(
                "jacobian_det_and_inv() requires SPACEDIM == DIM; embedded cells have no square Jacobian",
            ));
        }
        let jacobian = self
            .jacobian(cell, xi)?
            .to_square_as::<DIM>()
            .ok_or_else(|| error("jacobian_det_and_inv() requires SPACEDIM == DIM"))?;
        let determinant = jacobian.determinant();
        if !T::is_finite(determinant) || determinant <= T::zero() {
            return Err(error(
                "simplex Jacobian determinant must be finite and positive",
            ));
        }
        let inverse = jacobian.inverse()?;
        Ok((determinant, inverse))
    }
}
