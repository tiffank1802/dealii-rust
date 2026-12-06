#![forbid(unsafe_code)]

//! Prolongation and restriction between two uniformly refined levels.
//!
//! The coarse space is embedded in the fine space by evaluating the coarse
//! shape functions at the fine support points. For every fine DoF the transfer
//! stores the coarse DoFs of the containing coarse cell together with the
//! coarse shape values at that point, which is exact for nested Lagrange
//! spaces (Q1, Q2, ...) and reproduces constants. Restriction is the adjoint of
//! prolongation, which keeps the V-cycle symmetric.

use crate::base::{Point, Scalar};
use crate::dofs::DoFHandler;
use crate::fe::{FiniteElement, MappingKind};
use crate::grid::{CellGeometry, Triangulation};
use crate::mapping::Mapping;
use crate::{Result, error};

/// Tolerance on the reference coordinates when locating a point in a coarse cell.
const LOCATE_TOL: f64 = 1e-10;

/// One row of the prolongation: `(coarse DoF, weight)` pairs of a fine DoF.
pub(crate) type ProlongationRow<T> = Vec<(usize, T)>;

/// Invert the mapping of `cell` at `target` by Newton iteration.
///
/// Returns `Ok(None)` when `target` is not inside the cell (or the iteration
/// leaves the reference cell). Requires `SPACEDIM == DIM` at runtime; embedded
/// cells simply yield `None` because their Jacobian is not square.
fn inverse_map<const DIM: usize, const SPACEDIM: usize, T, M>(
    mapping: &M,
    cell: &CellGeometry<DIM, SPACEDIM, T>,
    target: Point<SPACEDIM, T>,
) -> Result<Option<Point<DIM, T>>>
where
    T: Scalar,
    M: Mapping<DIM, SPACEDIM, T>,
{
    let mut xi = Point([T::from_f64(0.5); DIM]);
    let tolerance = T::from_f64(1e-13);
    for _ in 0..20 {
        let value = mapping.transform_unit_to_real(cell, xi)?;
        let residual = value.sub_point(target);
        if residual.norm() <= tolerance {
            break;
        }
        let Ok((_, inverse)) = mapping.jacobian_det_and_inv(cell, xi) else {
            return Ok(None);
        };
        // `inverse` lives in reference space; keep the first `DIM` components
        // of the residual (they coincide when SPACEDIM == DIM).
        let mut reference_residual = crate::base::Tensor1::<DIM, T>::zero();
        for (slot, value) in reference_residual.0.iter_mut().zip(residual.0.iter()) {
            *slot = *value;
        }
        let step = inverse.matvec(reference_residual);
        for (coordinate, delta) in xi.0.iter_mut().zip(step.0.iter()) {
            *coordinate -= *delta;
        }
        if xi.0.iter().any(|coordinate| !T::is_finite(*coordinate)) {
            return Ok(None);
        }
    }
    let value = mapping.transform_unit_to_real(cell, xi)?;
    if value.distance_to(target) > T::from_f64(1e-9) {
        return Ok(None);
    }
    if xi.0.iter().any(|&coordinate| {
        coordinate.to_f64() < -LOCATE_TOL || coordinate.to_f64() > 1.0 + LOCATE_TOL
    }) {
        return Ok(None);
    }
    Ok(Some(xi))
}

/// Locate the coarse cell containing `point` and return its reference coordinates.
fn locate<const DIM: usize, const SPACEDIM: usize, T, TRI, M>(
    triangulation: &TRI,
    mapping: &M,
    point: Point<SPACEDIM, T>,
) -> Result<(usize, Point<DIM, T>)>
where
    T: Scalar,
    TRI: Triangulation<DIM, SPACEDIM, T>,
    M: Mapping<DIM, SPACEDIM, T>,
{
    for cell in 0..triangulation.n_active_cells() {
        let geometry = triangulation.cell_geometry(cell)?;
        if let Some(xi) = inverse_map(mapping, &geometry, point)? {
            return Ok((cell, xi));
        }
    }
    Err(error(
        "multigrid: no coarse cell contains a fine support point",
    ))
}

/// Build the prolongation from `coarse` to `fine` by evaluating the coarse
/// shape functions at every fine support point.
///
/// `coarse_triangulation` must belong to `coarse`. The element must be
/// Lagrange-mapped and the cells square (`SPACEDIM == DIM`), because the
/// reference coordinates of a fine support point are found by inverting the
/// coarse mapping.
///
/// # Errors
///
/// Returns [`Err`] for embedded cells, Piola-mapped elements, a coarse cell
/// count mismatch, a fine support point outside every coarse cell, or a
/// support point whose component does not exist on the coarse cell.
pub(crate) fn build_prolongation<const DIM: usize, const SPACEDIM: usize, T, TRI, M>(
    coarse_triangulation: &TRI,
    coarse: &DoFHandler<DIM, SPACEDIM, T>,
    fine: &DoFHandler<DIM, SPACEDIM, T>,
    fe: &dyn FiniteElement<DIM, T>,
    mapping: &M,
) -> Result<Vec<ProlongationRow<T>>>
where
    T: Scalar,
    TRI: Triangulation<DIM, SPACEDIM, T>,
    M: Mapping<DIM, SPACEDIM, T>,
{
    if SPACEDIM != DIM {
        return Err(error(
            "multigrid: transfers require SPACEDIM == DIM to invert the coarse mapping",
        ));
    }
    if coarse_triangulation.n_active_cells() != coarse.n_cells() {
        return Err(error(
            "multigrid: coarse DoFHandler does not belong to the coarse triangulation",
        ));
    }
    if coarse.n_components() != fine.n_components() {
        return Err(error(
            "multigrid: coarse and fine DoFHandlers disagree on component count",
        ));
    }
    if !fe.is_continuous() {
        return Err(error(
            "multigrid: transfers require a continuous finite element",
        ));
    }

    let mut rows = Vec::with_capacity(fine.n_dofs());
    for fine_dof in 0..fine.n_dofs() {
        let point = fine.dof_support_points()[fine_dof];
        let component = fine.dof_component(fine_dof)?;
        let (cell, xi) = locate(coarse_triangulation, mapping, point)?;
        let cell_dofs = coarse.cell_dofs(cell)?;
        let mut row = ProlongationRow::new();
        for (local, &coarse_dof) in cell_dofs.iter().enumerate() {
            if fe.dof_mapping_kind(local) != MappingKind::Lagrange {
                return Err(error(
                    "multigrid: transfers only support Lagrange-mapped elements",
                ));
            }
            if coarse.dof_component(coarse_dof)? != component {
                continue;
            }
            let weight = fe.shape_value(local, component, xi);
            if weight != T::zero() {
                row.push((coarse_dof, weight));
            }
        }
        if row.is_empty() {
            return Err(error(
                "multigrid: fine support point has no coarse shape function",
            ));
        }
        rows.push(row);
    }
    Ok(rows)
}
