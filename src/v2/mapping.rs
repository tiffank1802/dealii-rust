//! Dimension-independent reference-to-physical mappings (`v2::mapping`, ADR-0014).
//!
//! Defines [`Mapping`] and [`MappingQ1`] over `[0, 1]^DIM` for `DIM = 1, 2, 3`,
//! matching the canonical local vertex ordering of [`LineMesh`](crate::v2::grid::LineMesh),
//! [`QuadMesh`](crate::quad::QuadMesh), and [`HexMesh`](crate::hex::HexMesh).
//!
//! All types and algorithms are implemented from first principles under ADR-0002
//! with zero external dependencies and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use crate::v2::base::{Point, Tensor2};
use crate::v2::grid::CellGeometry;
use crate::{Result, error};

/// Mapping between the unit reference hypercube `[0, 1]^DIM` and a physical cell.
pub trait Mapping<const DIM: usize> {
    /// Map reference point `xi` in `[0, 1]^DIM` to physical coordinates `x(xi)`.
    fn transform_unit_to_real(
        &self,
        cell: &CellGeometry<DIM>,
        xi: Point<DIM>,
    ) -> Result<Point<DIM>>;

    /// Evaluate the Jacobian `J[phys_row][ref_col] = d x_{phys_row} / d xi_{ref_col}` at `xi`.
    fn jacobian(&self, cell: &CellGeometry<DIM>, xi: Point<DIM>) -> Result<Tensor2<DIM>>;

    /// Evaluate `(det(J), J^{-1})` at `xi`, validating `det > 0.0` and a finite inverse.
    fn jacobian_det_and_inv(
        &self,
        cell: &CellGeometry<DIM>,
        xi: Point<DIM>,
    ) -> Result<(f64, Tensor2<DIM>)>;
}

/// Isoparametric multilinear Q1 mapping on `[0, 1]^DIM` for `DIM = 1, 2, 3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappingQ1<const DIM: usize>;

impl<const DIM: usize> Default for MappingQ1<DIM> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const DIM: usize> MappingQ1<DIM> {
    /// Construct a Q1 mapping for `DIM = 1, 2, 3`.
    pub const fn new() -> Self {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        Self
    }
}

/// Validate that `cell` has `2^DIM` finite vertices and `xi` has finite coordinates.
fn validate_inputs<const DIM: usize>(cell: &CellGeometry<DIM>, xi: Point<DIM>) -> Result<()> {
    const {
        assert!(DIM >= 1 && DIM <= 3);
    }
    let expected = 1usize << DIM;
    if cell.vertices.len() != expected {
        return Err(error("cell vertex count does not match 2^DIM"));
    }
    if cell
        .vertices
        .iter()
        .any(|p| p.0.iter().any(|c| !c.is_finite()))
    {
        return Err(error("cell vertex coordinates must be finite"));
    }
    if xi.0.iter().any(|c| !c.is_finite()) {
        return Err(error("reference coordinates must be finite"));
    }
    Ok(())
}

/// Return whether local vertex `local` sits at `xi[axis] = 1` (`true`) or `0` (`false`).
///
/// Follows the canonical deal.II-aligned vertex ordering:
/// - `DIM = 1`: `0:(0), 1:(1)`
/// - `DIM = 2`: `0:(0,0), 1:(1,0), 2:(1,1), 3:(0,1)`
/// - `DIM = 3`: `0..4` on `z=0` CCW, `4..8` on `z=1` CCW
const fn q1_corner_upper<const DIM: usize>(local: usize) -> [bool; DIM] {
    let mut upper = [false; DIM];
    let quad = local & 0b11;
    if DIM >= 1 {
        upper[0] = quad == 1 || quad == 2;
    }
    if DIM >= 2 {
        upper[1] = quad == 2 || quad == 3;
    }
    if DIM >= 3 {
        upper[2] = (local & 0b100) != 0;
    }
    upper
}

/// Evaluate Q1 shape function value `N_local(xi)`.
fn q1_shape_value<const DIM: usize>(local: usize, xi: Point<DIM>) -> f64 {
    let upper = q1_corner_upper::<DIM>(local);
    let mut value = 1.0;
    for d in 0..DIM {
        value *= if upper[d] { xi.0[d] } else { 1.0 - xi.0[d] };
    }
    value
}

/// Evaluate Q1 reference gradient `dN_local / d xi` at `xi`.
fn q1_shape_grad<const DIM: usize>(local: usize, xi: Point<DIM>) -> [f64; DIM] {
    let upper = q1_corner_upper::<DIM>(local);
    let mut grad = [0.0; DIM];
    for axis in 0..DIM {
        let mut factor = if upper[axis] { 1.0 } else { -1.0 };
        for other in 0..DIM {
            if other != axis {
                factor *= if upper[other] {
                    xi.0[other]
                } else {
                    1.0 - xi.0[other]
                };
            }
        }
        grad[axis] = factor;
    }
    grad
}

impl<const DIM: usize> Mapping<DIM> for MappingQ1<DIM> {
    fn transform_unit_to_real(
        &self,
        cell: &CellGeometry<DIM>,
        xi: Point<DIM>,
    ) -> Result<Point<DIM>> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        validate_inputs(cell, xi)?;
        let mut out = [0.0; DIM];
        for (local, vertex) in cell.vertices.iter().enumerate() {
            let n = q1_shape_value(local, xi);
            for (slot, coord) in out.iter_mut().zip(vertex.0.iter()) {
                *slot += n * coord;
            }
        }
        Point::new(out)
    }

    fn jacobian(&self, cell: &CellGeometry<DIM>, xi: Point<DIM>) -> Result<Tensor2<DIM>> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        validate_inputs(cell, xi)?;
        let mut jac = [[0.0; DIM]; DIM];
        for (local, vertex) in cell.vertices.iter().enumerate() {
            let d_n = q1_shape_grad(local, xi);
            for phys_row in 0..DIM {
                let x_row = vertex.0[phys_row];
                for ref_col in 0..DIM {
                    jac[phys_row][ref_col] += x_row * d_n[ref_col];
                }
            }
        }
        if jac.iter().flatten().any(|v| !v.is_finite()) {
            return Err(error("non-finite Jacobian entry"));
        }
        Ok(Tensor2(jac))
    }

    fn jacobian_det_and_inv(
        &self,
        cell: &CellGeometry<DIM>,
        xi: Point<DIM>,
    ) -> Result<(f64, Tensor2<DIM>)> {
        const {
            assert!(DIM >= 1 && DIM <= 3);
        }
        let j = self.jacobian(cell, xi)?;
        let det = j.determinant();
        if !det.is_finite() || det <= 0.0 {
            return Err(error("Jacobian determinant must be finite and positive"));
        }
        let inv = j.inverse()?;
        Ok((det, inv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hex::HexMesh;
    use crate::quad::QuadMesh;
    use crate::v2::grid::{LineMesh, Triangulation};

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
    }

    #[test]
    fn mapping_q1_1d_segment() {
        let mesh = LineMesh::new(vec![1.0, 4.0], vec![[0, 1]]).unwrap();
        let cell = mesh.cell_geometry(0).unwrap();
        let mapping = MappingQ1::<1>::new();

        let p = mapping
            .transform_unit_to_real(&cell, Point([0.25]))
            .unwrap();
        assert_close(p.0[0], 1.75, 1e-14);

        let j = mapping.jacobian(&cell, Point([0.5])).unwrap();
        assert_close(j.0[0][0], 3.0, 1e-14);

        let (det, inv) = mapping.jacobian_det_and_inv(&cell, Point([0.5])).unwrap();
        assert_close(det, 3.0, 1e-14);
        assert_close(inv.0[0][0], 1.0 / 3.0, 1e-14);
    }

    #[test]
    fn mapping_q1_2d_nonaffine_quad() {
        let cell = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1, 2, 3],
            vertices: vec![
                Point([0.0, 0.0]),
                Point([2.0, 0.0]),
                Point([1.8, 1.5]),
                Point([0.2, 1.0]),
            ],
        };
        let mapping = MappingQ1::<2>::default();
        let xi = Point([0.3, 0.7]);
        let x = mapping.transform_unit_to_real(&cell, xi).unwrap();

        // Exact bilinear formula: x = (1-xi)(1-eta)v0 + xi(1-eta)v1 + xi*eta*v2 + (1-xi)eta*v3
        let expected_x = 0.3 * 0.3 * 2.0 + 0.3 * 0.7 * 1.8 + 0.7 * 0.7 * 0.2;
        let expected_y = 0.3 * 0.7 * 1.5 + 0.7 * 0.7 * 1.0;
        assert_close(x.0[0], expected_x, 1e-14);
        assert_close(x.0[1], expected_y, 1e-14);

        let j = mapping.jacobian(&cell, xi).unwrap();
        let (det, inv) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        assert!(det > 0.0);
        let prod = j.matmul(&inv);
        assert_close(prod.0[0][0], 1.0, 1e-13);
        assert_close(prod.0[0][1], 0.0, 1e-13);
        assert_close(prod.0[1][0], 0.0, 1e-13);
        assert_close(prod.0[1][1], 1.0, 1e-13);

        let mesh = QuadMesh::unit_square(2).unwrap();
        let qcell = mesh.cell_geometry(3).unwrap();
        let center = mapping
            .transform_unit_to_real(&qcell, Point([0.5, 0.5]))
            .unwrap();
        assert_close(center.0[0], 0.75, 1e-14);
        assert_close(center.0[1], 0.75, 1e-14);
    }

    #[test]
    fn mapping_q1_3d_hex() {
        let mesh = HexMesh::unit_cube(2).unwrap();
        let cell = mesh.cell_geometry(0).unwrap();
        let mapping = MappingQ1::<3>::new();
        let p = mapping
            .transform_unit_to_real(&cell, Point([0.5, 0.5, 0.5]))
            .unwrap();
        assert_close(p.0[0], 0.25, 1e-14);
        assert_close(p.0[1], 0.25, 1e-14);
        assert_close(p.0[2], 0.25, 1e-14);

        let (det, inv) = mapping
            .jacobian_det_and_inv(&cell, Point([0.5, 0.5, 0.5]))
            .unwrap();
        assert_close(det, 0.125, 1e-14);
        assert_close(inv.0[0][0], 2.0, 1e-14);
        assert_close(inv.0[1][1], 2.0, 1e-14);
        assert_close(inv.0[2][2], 2.0, 1e-14);
    }

    #[test]
    fn mapping_q1_rejects_inverted_and_degenerate_cells() {
        let inverted_1d = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1],
            vertices: vec![Point([1.0]), Point([0.0])],
        };
        assert!(
            MappingQ1::<1>::new()
                .jacobian_det_and_inv(&inverted_1d, Point([0.5]))
                .is_err()
        );

        let inverted_2d = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1, 2, 3],
            vertices: vec![
                Point([0.0, 0.0]),
                Point([0.0, 1.0]),
                Point([1.0, 1.0]),
                Point([1.0, 0.0]),
            ],
        };
        assert!(
            MappingQ1::<2>::new()
                .jacobian_det_and_inv(&inverted_2d, Point([0.5, 0.5]))
                .is_err()
        );

        let wrong_count = CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1],
            vertices: vec![Point([0.0, 0.0]), Point([1.0, 0.0])],
        };
        assert!(
            MappingQ1::<2>::new()
                .transform_unit_to_real(&wrong_count, Point([0.5, 0.5]))
                .is_err()
        );
    }
}
