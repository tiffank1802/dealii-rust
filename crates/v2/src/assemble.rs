#![forbid(unsafe_code)]

//! Additive parallel cell assembly for the dimension-independent v2 API.
//!
//! Local contributions are computed independently per cell through
//! [`par_map_indexed`] and then scattered serially in cell/local order. The
//! caller supplies a pure per-cell closure: it receives only a cell geometry,
//! so it can build its own `FEValues` locally and never touches global state.
//!
//! Two scatter variants are offered: [`assemble_cells`] ignores orientation
//! signs, while [`assemble_cells_signed`] applies the per-cell signs exposed by
//! [`DoFHandler::cell_dof_signs`]. The signed variant is the one to use for
//! `H(curl)` and `H(div)` elements; the two agree bit for bit on scalar spaces,
//! whose signs are all `+1`.

use crate::dofs::DoFHandler;
use crate::grid::{CellGeometry, Triangulation};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::parallel::par_map_indexed;
use crate::{Result, error};

/// Dense local contribution of one cell, in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct CellContribution {
    /// `n_local * n_local` local matrix entries, indexed by `i * n_local + j`.
    pub local_matrix: Vec<f64>,
    /// `n_local` local right-hand-side entries.
    pub local_rhs: Vec<f64>,
}

/// Whether the scatter applies the orientation signs of the `DoFHandler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Orientation {
    /// Treat every local DoF as positively aligned with its global DoF.
    Ignore,
    /// Apply `x_local = sign * x_global` when scattering.
    Apply,
}

/// Assemble a sparse matrix and right-hand side from independent cell work.
///
/// Every cell is mapped by [`par_map_indexed`] to a [`CellContribution`]. The
/// contributions are then scattered into a [`CooBuilder`] in cell order, local
/// row order and local column order; duplicate entries are summed in exactly
/// that order by `CooBuilder::into_csr`. Results are therefore bit-identical
/// with and without the `parallel` feature.
///
/// Orientation signs are ignored: use [`assemble_cells_signed`] when the
/// finite element is Piola-mapped and shared edge or face DoFs may flip sign.
///
/// The closure must be deterministic and must not share mutable state: it is
/// called concurrently when the feature is enabled. `dof_handler` must belong
/// to `triangulation` (equal cell counts).
pub fn assemble_cells<const DIM: usize, const SPACEDIM: usize, TRI, F>(
    triangulation: &TRI,
    dof_handler: &DoFHandler<DIM, SPACEDIM, f64>,
    local_contribution: F,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    TRI: Triangulation<DIM, SPACEDIM, f64>,
    F: Fn(&CellGeometry<DIM, SPACEDIM, f64>) -> Result<CellContribution> + Sync,
{
    assemble_cells_impl(
        triangulation,
        dof_handler,
        local_contribution,
        Orientation::Ignore,
    )
}

/// Assemble a sparse matrix and right-hand side, applying orientation signs.
///
/// This is the orientation-conforming counterpart of [`assemble_cells`]. Each
/// local contribution is expressed in the cell-local basis of the finite
/// element, and [`DoFHandler::cell_dof_signs`] reports `x_local = s * x_global`
/// for every local DoF. Scattering therefore applies the change of basis
///
/// ```text
/// A[g_i][g_j] += s_i * s_j * A_local[i][j]
/// b[g_i]      += s_i * b_local[i]
/// ```
///
/// Scalar, vertex-owned and discontinuous DoFs carry `s = +1`, so the result
/// equals [`assemble_cells`] bit for bit on those spaces. For `H(curl)` and
/// `H(div)` elements it makes shared edge and face DoFs conforming across
/// cells with opposite orientations. Signs are `+1` or `-1` by construction of
/// [`DoFHandler`]; the closure contract and the `triangulation`/`dof_handler`
/// matching requirement are the same as in [`assemble_cells`].
pub fn assemble_cells_signed<const DIM: usize, const SPACEDIM: usize, TRI, F>(
    triangulation: &TRI,
    dof_handler: &DoFHandler<DIM, SPACEDIM, f64>,
    local_contribution: F,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    TRI: Triangulation<DIM, SPACEDIM, f64>,
    F: Fn(&CellGeometry<DIM, SPACEDIM, f64>) -> Result<CellContribution> + Sync,
{
    assemble_cells_impl(
        triangulation,
        dof_handler,
        local_contribution,
        Orientation::Apply,
    )
}

/// Shared implementation of [`assemble_cells`] and [`assemble_cells_signed`].
fn assemble_cells_impl<const DIM: usize, const SPACEDIM: usize, TRI, F>(
    triangulation: &TRI,
    dof_handler: &DoFHandler<DIM, SPACEDIM, f64>,
    local_contribution: F,
    orientation: Orientation,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    TRI: Triangulation<DIM, SPACEDIM, f64>,
    F: Fn(&CellGeometry<DIM, SPACEDIM, f64>) -> Result<CellContribution> + Sync,
{
    let n_cells = triangulation.n_active_cells();
    if n_cells != dof_handler.n_cells() {
        return Err(error("assembly cell count does not match DoFHandler"));
    }
    let n_local = dof_handler.dofs_per_cell();
    let matrix_len = n_local
        .checked_mul(n_local)
        .ok_or_else(|| error("local matrix size overflow"))?;

    let contributions = par_map_indexed(n_cells, |cell| {
        let geometry = triangulation.cell_geometry(cell)?;
        local_contribution(&geometry)
    });

    let mut builder: CooBuilder = dof_handler.new_coo_builder();
    let mut rhs = vec![0.0; dof_handler.n_dofs()];
    for (cell, contribution) in contributions.into_iter().enumerate() {
        let contribution = contribution?;
        if contribution.local_matrix.len() != matrix_len || contribution.local_rhs.len() != n_local
        {
            return Err(error("local contribution has an unexpected size"));
        }
        if contribution
            .local_matrix
            .iter()
            .chain(contribution.local_rhs.iter())
            .any(|value| !value.is_finite())
        {
            return Err(error("local contribution must be finite"));
        }

        let dofs = dof_handler.cell_dofs(cell)?;
        let signs = match orientation {
            Orientation::Ignore => None,
            Orientation::Apply => Some(dof_handler.cell_dof_signs(cell)?),
        };
        // Multiplying by a `+1` sign is exact in IEEE arithmetic, so the
        // unsigned path stays bit-identical while sharing this loop.
        let scale = |local: usize| signs.map_or(1.0, |signs| signs[local] as f64);
        for (i, &row) in dofs.iter().enumerate() {
            let si = scale(i);
            rhs[row] += si * contribution.local_rhs[i];
            for (j, &col) in dofs.iter().enumerate() {
                builder.add(
                    row,
                    col,
                    si * scale(j) * contribution.local_matrix[i * n_local + j],
                )?;
            }
        }
    }

    Ok((builder.into_csr()?, rhs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fe::FeQ;
    use crate::grid::LineMesh;
    use crate::mapping::MappingQ1;

    fn fixture() -> (LineMesh, DoFHandler<1>) {
        let mesh = LineMesh::unit_interval(4).unwrap();
        let fe = FeQ::<1>::new(1).unwrap();
        let mapping = MappingQ1::<1>::new();
        let dh = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();
        (mesh, dh)
    }

    #[test]
    fn assemble_cells_rejects_cell_count_mismatch() {
        let (mesh, dh) = fixture();
        let other = LineMesh::unit_interval(3).unwrap();
        let result = assemble_cells(&other, &dh, |_| {
            Ok(CellContribution {
                local_matrix: vec![1.0; 4],
                local_rhs: vec![1.0; 2],
            })
        });
        assert!(result.is_err());
        let _ = mesh;
    }

    #[test]
    fn assemble_cells_rejects_malformed_and_nonfinite_contributions() {
        let (mesh, dh) = fixture();
        let bad_size = assemble_cells(&mesh, &dh, |_| {
            Ok(CellContribution {
                local_matrix: vec![1.0; 3],
                local_rhs: vec![1.0; 2],
            })
        });
        assert!(bad_size.is_err());

        let nonfinite = assemble_cells(&mesh, &dh, |_| {
            Ok(CellContribution {
                local_matrix: vec![1.0, 0.0, 0.0, f64::NAN],
                local_rhs: vec![1.0; 2],
            })
        });
        assert!(nonfinite.is_err());

        let failed_cell = assemble_cells(&mesh, &dh, |cell| {
            if cell.cell_index == 2 {
                Err(crate::Error("local failure".to_string()))
            } else {
                Ok(CellContribution {
                    local_matrix: vec![1.0; 4],
                    local_rhs: vec![1.0; 2],
                })
            }
        });
        assert!(failed_cell.is_err());
    }
}
