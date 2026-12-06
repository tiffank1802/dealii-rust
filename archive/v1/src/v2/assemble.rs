#![forbid(unsafe_code)]

//! Additive parallel cell assembly for the dimension-independent v2 API.
//!
//! Local contributions are computed independently per cell through
//! [`par_map_indexed`] and then scattered serially in cell/local order. The
//! caller supplies a pure per-cell closure: it receives only a cell geometry,
//! so it can build its own `FEValues` locally and never touches global state.

use crate::lac::{CooBuilder, CsrMatrix};
use crate::v2::dofs::DoFHandler;
use crate::v2::grid::{CellGeometry, Triangulation};
use crate::v2::parallel::par_map_indexed;
use crate::{Result, error};

/// Dense local contribution of one cell, in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct CellContribution {
    /// `n_local * n_local` local matrix entries, indexed by `i * n_local + j`.
    pub local_matrix: Vec<f64>,
    /// `n_local` local right-hand-side entries.
    pub local_rhs: Vec<f64>,
}

/// Assemble a sparse matrix and right-hand side from independent cell work.
///
/// Every cell is mapped by [`par_map_indexed`] to a [`CellContribution`]. The
/// contributions are then scattered into a [`CooBuilder`] in cell order, local
/// row order and local column order; duplicate entries are summed in exactly
/// that order by `CooBuilder::into_csr`. Results are therefore bit-identical
/// with and without the `parallel` feature.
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
        for (i, &row) in dofs.iter().enumerate() {
            rhs[row] += contribution.local_rhs[i];
            for (j, &col) in dofs.iter().enumerate() {
                builder.add(row, col, contribution.local_matrix[i * n_local + j])?;
            }
        }
    }

    Ok((builder.into_csr()?, rhs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::fe::FeQ;
    use crate::v2::grid::LineMesh;
    use crate::v2::mapping::MappingQ1;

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
