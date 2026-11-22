//! Conforming Q1 Poisson assembly on trilinearly mapped hex meshes
//! (RFC-0007 / ADR-0010).
//!
//! The local system uses the 27-point tensor rule and an identity diffusion
//! tensor with zero reaction. Physical gradients are obtained by transposed
//! Jacobian inversion at each quadrature point. Positivity of the Jacobian is
//! checked only at the samples used by [`crate::hex::TrilinearHex`]; this is not
//! a certificate of global injectivity, and mesh conformity and non-overlap
//! remain caller obligations. No boundary conditions, variable coefficients or
//! Neumann terms are integrated here; Dirichlet values are imposed by the
//! assembly entry points on mesh boundary vertices only, with one rule per
//! vertex and no hanging-node handling (plan 008 owns constraints).

use crate::base::Point3;
use crate::dofs::DofHandler;
use crate::grid::CellId;
use crate::hex::{self, HexMesh, TrilinearHex};
use crate::lac::{CooBuilder, CsrMatrix};
use crate::quadrature::hex_degree_5;
use crate::{error, Error, Result};

/// Local Q1 volume matrix and load in canonical hex vertex order.
#[derive(Debug, Clone)]
pub struct LocalSystem {
    pub matrix: [[f64; 8]; 8],
    pub rhs: [f64; 8],
}

/// Cofactor matrix `C` of `j`, so `j.inverse().transpose() = C / det(j)`
/// when `j` has columns indexed by reference coordinate and rows by physical
/// coordinate.
fn cofactors(j: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [
            j[1][1] * j[2][2] - j[1][2] * j[2][1],
            j[1][2] * j[2][0] - j[1][0] * j[2][2],
            j[1][0] * j[2][1] - j[1][1] * j[2][0],
        ],
        [
            j[0][2] * j[2][1] - j[0][1] * j[2][2],
            j[0][0] * j[2][2] - j[0][2] * j[2][0],
            j[0][1] * j[2][0] - j[0][0] * j[2][1],
        ],
        [
            j[0][1] * j[1][2] - j[0][2] * j[1][1],
            j[0][2] * j[1][0] - j[0][0] * j[1][2],
            j[0][0] * j[1][1] - j[0][1] * j[1][0],
        ],
    ]
}

/// Solve `Jᵀ ∇_x N_i = ∇_ξ N_i` for each physical gradient.
fn physical_gradients(
    jacobian: &[[f64; 3]; 3],
    determinant: f64,
    reference: [[f64; 3]; 8],
) -> Result<[[f64; 3]; 8]> {
    let cofactor = cofactors(jacobian);
    let mut physical = [[0.0; 3]; 8];
    for i in 0..8 {
        for axis in 0..3 {
            let value = (cofactor[axis][0] * reference[i][0]
                + cofactor[axis][1] * reference[i][1]
                + cofactor[axis][2] * reference[i][2])
                / determinant;
            if !value.is_finite() {
                return Err(error("nonfinite physical Q1 gradient"));
            }
            physical[i][axis] = value;
        }
    }
    Ok(physical)
}

/// Integrate `∫∇φ_i·∇φ_j` and `∫fφ_i` on one validated trilinear hex with the
/// 27-point rule. This is identity diffusion with zero reaction. Coefficients
/// are not sampled: positivity at the sampled quadrature points does not
/// establish coercivity, conditioning or positivity between samples. No
/// boundary terms are included; nonfinite geometry, weights, source samples,
/// local entries and determinants are rejected.
pub fn poisson_q1<F>(points: [Point3; 8], source: F) -> Result<LocalSystem>
where
    F: Fn(Point3) -> f64,
{
    let cell = TrilinearHex::new(points)?;
    let mut matrix = [[0.0; 8]; 8];
    let mut rhs = [0.0; 8];
    for q in hex_degree_5().iter() {
        if !q.weight.is_finite() || q.weight <= 0.0 {
            return Err(error("invalid quadrature weight"));
        }
        let point = cell.map(q.point)?;
        let f = source(point);
        if !f.is_finite() {
            return Err(error("source function returned a nonfinite value"));
        }
        let determinant = cell.determinant(q.point)?;
        if !determinant.is_finite() || determinant <= 0.0 {
            return Err(error("nonfinite or non-positive hex Jacobian determinant"));
        }
        let weight = q.weight * determinant;
        if !weight.is_finite() || weight <= 0.0 {
            return Err(error("invalid quadrature weight"));
        }
        let shape = hex::shape_values(q.point);
        let gradients = physical_gradients(
            &cell.jacobian(q.point)?,
            determinant,
            hex::reference_gradients(q.point),
        )?;
        for i in 0..8 {
            rhs[i] += f * shape[i] * weight;
            for j in i..8 {
                let term = gradients[i][0] * gradients[j][0]
                    + gradients[i][1] * gradients[j][1]
                    + gradients[i][2] * gradients[j][2];
                matrix[i][j] += term * weight;
            }
        }
    }
    for i in 0..8 {
        if !rhs[i].is_finite() {
            return Err(error("nonfinite local right hand side"));
        }
        for j in i..8 {
            if !matrix[i][j].is_finite() {
                return Err(error("nonfinite local matrix entry"));
            }
            matrix[j][i] = matrix[i][j];
        }
    }
    Ok(LocalSystem { matrix, rhs })
}

/// Assemble the conforming Q1 Poisson system on `mesh` and impose one
/// Dirichlet rule per boundary vertex, with values sampled from `dirichlet` at
/// the physical vertex. There are no hanging nodes or slave rules; the matrix
/// is symmetric and the constrained system is ready for a symmetric solver.
/// Source and Dirichlet callbacks are evaluated at physical points. Nonfinite
/// sources, boundary values, local entries and assembled coefficients are
/// rejected. Pass `|_| 0.0` as `dirichlet` for homogeneous data.
pub fn assemble_poisson<F, G>(
    mesh: &HexMesh,
    source: F,
    dirichlet: G,
) -> Result<(CsrMatrix, Vec<f64>)>
where
    F: Fn(Point3) -> f64,
    G: Fn(Point3) -> f64,
{
    let dofs = DofHandler::from_vertex_count(mesh.vertices().len());
    let n = dofs.count();
    let mut matrix = CooBuilder::new(n, n);
    let mut rhs = vec![0.0; n];
    for (i, cell) in mesh.cells().iter().enumerate() {
        let id = CellId(i);
        let local = poisson_q1(mesh.cell_points(id)?, |p| source(p))
            .map_err(|e| Error(format!("cell {}: {}", i, e)))?;
        for r in 0..8 {
            let row = cell[r].0;
            if row >= n {
                return Err(error("cell vertex index out of bounds"));
            }
            rhs[row] += local.rhs[r];
            if !rhs[row].is_finite() {
                return Err(error("nonfinite assembled right hand side"));
            }
            for c in 0..8 {
                let col = cell[c].0;
                if col >= n {
                    return Err(error("cell vertex index out of bounds"));
                }
                matrix.add(row, col, local.matrix[r][c])?;
            }
        }
    }
    let mut constraints = Vec::with_capacity(mesh.boundary_vertices().len());
    for &vertex in mesh.boundary_vertices() {
        if vertex.0 >= n {
            return Err(error("boundary vertex index out of bounds"));
        }
        let value = dirichlet(mesh.vertices()[vertex.0]);
        if !value.is_finite() {
            return Err(error("Dirichlet value must be finite"));
        }
        constraints.push((vertex.0, value));
    }
    let (matrix, rhs) = matrix.into_csr()?.with_dirichlet(&rhs, &constraints)?;
    Ok((matrix, rhs))
}

/// Homogeneous Dirichlet version of [`assemble_poisson`]: zero value at every
/// mesh boundary vertex, still one rule per vertex and no slave handling.
pub fn assemble_poisson_homogeneous<F>(mesh: &HexMesh, source: F) -> Result<(CsrMatrix, Vec<f64>)>
where
    F: Fn(Point3) -> f64,
{
    assemble_poisson(mesh, source, |_| 0.0)
}
