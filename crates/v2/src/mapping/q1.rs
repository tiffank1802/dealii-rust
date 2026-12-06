#![forbid(unsafe_code)]

use std::fmt;
use std::marker::PhantomData;

use crate::base::{Point, Scalar, Tensor2, TensorRect};
use crate::fe::ReferenceCell;
use crate::grid::{CellGeometry, local_vertex_upper};
use crate::{Result, error};

/// Mapping between a reference cell (the unit reference hypercube
/// `[0, 1]^DIM` or the reference simplex) and a physical cell whose vertices
/// live in `SPACEDIM` dimensions (`SPACEDIM = DIM` by default).
pub trait Mapping<const DIM: usize, const SPACEDIM: usize = DIM, T = f64>:
    crate::parallel::ThreadSafe
{
    /// Shape of the reference cell this mapping is defined on.
    ///
    /// Defaults to [`ReferenceCell::Hypercube`]; the simplex mapping
    /// [`MappingSimplex`](crate::mapping::MappingSimplex) overrides it.
    fn reference_cell(&self) -> ReferenceCell {
        ReferenceCell::Hypercube
    }

    /// Map reference point `xi` of the reference cell to ambient coordinates `x(xi)`.
    fn transform_unit_to_real(
        &self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        xi: Point<DIM, T>,
    ) -> Result<Point<SPACEDIM, T>>;

    /// Evaluate the rectangular Jacobian
    /// `J[ambient_row][ref_col] = d x_{ambient_row} / d xi_{ref_col}` at `xi`.
    ///
    /// Use [`TensorRect::to_square`] for square cells that need a [`Tensor2`].
    fn jacobian(
        &self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        xi: Point<DIM, T>,
    ) -> Result<TensorRect<SPACEDIM, DIM, T>>;

    /// Evaluate `(det(J), J^{-1})` at `xi`, validating `det > 0.0` and a finite inverse.
    /// Embedded cells (`SPACEDIM != DIM`) have no square Jacobian and are rejected.
    fn jacobian_det_and_inv(
        &self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        xi: Point<DIM, T>,
    ) -> Result<(T, Tensor2<DIM, T>)>;
}

/// Isoparametric multilinear Q1 mapping on the reference hypercube `[0, 1]^DIM`.
pub struct MappingQ1<const DIM: usize, const SPACEDIM: usize = DIM, T = f64>(
    PhantomData<fn() -> T>,
);

impl<const DIM: usize, const SPACEDIM: usize, T> Copy for MappingQ1<DIM, SPACEDIM, T> {}

impl<const DIM: usize, const SPACEDIM: usize, T> Clone for MappingQ1<DIM, SPACEDIM, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> fmt::Debug for MappingQ1<DIM, SPACEDIM, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MappingQ1").finish()
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> PartialEq for MappingQ1<DIM, SPACEDIM, T> {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T> Eq for MappingQ1<DIM, SPACEDIM, T> {}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> Default for MappingQ1<DIM, SPACEDIM, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> MappingQ1<DIM, SPACEDIM, T> {
    /// Construct a Q1 mapping for a `DIM`-dimensional reference hypercube with
    /// vertices in `SPACEDIM` dimensions.
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Validate that `cell` has `2^DIM` finite vertices and `xi` has finite coordinates.
fn validate_inputs<T: Scalar, const DIM: usize, const SPACEDIM: usize>(
    cell: &CellGeometry<DIM, SPACEDIM, T>,
    xi: Point<DIM, T>,
) -> Result<()> {
    let expected = 1usize
        .checked_shl(
            u32::try_from(DIM)
                .map_err(|_| error("dimension exceeds the supported hypercube range"))?,
        )
        .ok_or_else(|| error("hypercube vertex count overflow"))?;
    if cell.vertices.len() != expected {
        return Err(error("cell vertex count does not match 2^DIM"));
    }
    if cell
        .vertices
        .iter()
        .any(|p| p.0.iter().any(|c| !T::is_finite(*c)))
    {
        return Err(error("cell vertex coordinates must be finite"));
    }
    if xi.0.iter().any(|c| !T::is_finite(*c)) {
        return Err(error("reference coordinates must be finite"));
    }
    Ok(())
}

/// Return whether local vertex `local` sits at `xi[axis] = 1` (`true`) or `0` (`false`).
///
/// This is exactly [`local_vertex_upper`]: [`CellGeometry`] hands the mapping
/// its vertices in the canonical local order of [`crate::grid`], so the corner
/// pattern is defined in one place and never re-encoded here. The authentic
/// deal.II reference hypercube numbers vertices lexicographically (`x` fastest,
/// see `GeometryInfo`); whichever convention `crate::grid` exposes is applied
/// unchanged, which keeps [`MappingQ1`], [`crate::dofs::DoFHandler`], and the
/// grid geometry mutually consistent.
const fn q1_corner_upper<const DIM: usize>(local: usize) -> [bool; DIM] {
    local_vertex_upper::<DIM>(local)
}

/// Evaluate Q1 shape function value `N_local(xi)`.
fn q1_shape_value<T: Scalar, const DIM: usize>(local: usize, xi: Point<DIM, T>) -> T {
    let upper = q1_corner_upper::<DIM>(local);
    let mut value = T::one();
    for d in 0..DIM {
        value *= if upper[d] {
            xi.0[d]
        } else {
            T::one() - xi.0[d]
        };
    }
    value
}

/// Evaluate Q1 reference gradient `dN_local / d xi` at `xi`.
fn q1_shape_grad<T: Scalar, const DIM: usize>(local: usize, xi: Point<DIM, T>) -> [T; DIM] {
    let upper = q1_corner_upper::<DIM>(local);
    let mut grad = [T::zero(); DIM];
    for axis in 0..DIM {
        let mut factor = if upper[axis] { T::one() } else { -T::one() };
        for other in 0..DIM {
            if other != axis {
                factor *= if upper[other] {
                    xi.0[other]
                } else {
                    T::one() - xi.0[other]
                };
            }
        }
        grad[axis] = factor;
    }
    grad
}

impl<const DIM: usize, const SPACEDIM: usize, T: Scalar> Mapping<DIM, SPACEDIM, T>
    for MappingQ1<DIM, SPACEDIM, T>
{
    fn transform_unit_to_real(
        &self,
        cell: &CellGeometry<DIM, SPACEDIM, T>,
        xi: Point<DIM, T>,
    ) -> Result<Point<SPACEDIM, T>> {
        validate_inputs(cell, xi)?;
        let mut out = [T::zero(); SPACEDIM];
        for (local, vertex) in cell.vertices.iter().enumerate() {
            let n = q1_shape_value(local, xi);
            for (slot, coord) in out.iter_mut().zip(vertex.0.iter()) {
                *slot += n * *coord;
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
        let mut jac = [[T::zero(); DIM]; SPACEDIM];
        for (local, vertex) in cell.vertices.iter().enumerate() {
            let d_n = q1_shape_grad(local, xi);
            for phys_row in 0..SPACEDIM {
                let x_row = vertex.0[phys_row];
                for ref_col in 0..DIM {
                    jac[phys_row][ref_col] += x_row * d_n[ref_col];
                }
            }
        }
        if jac.iter().flatten().any(|v| !T::is_finite(*v)) {
            return Err(error("non-finite Jacobian entry"));
        }
        Ok(TensorRect(jac))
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
        let j = self
            .jacobian(cell, xi)?
            .to_square_as::<DIM>()
            .ok_or_else(|| error("jacobian_det_and_inv() requires SPACEDIM == DIM"))?;
        let det = j.determinant();
        if !T::is_finite(det) || det <= T::zero() {
            return Err(error("Jacobian determinant must be finite and positive"));
        }
        let inv = j.inverse()?;
        Ok((det, inv))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{LineMesh, Triangulation, local_vertex_upper};

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
    }

    /// Build a cell geometry from a corner map: `corner(upper)` gives the
    /// physical position of the reference corner with the given upper flags.
    ///
    /// This keeps the fixtures independent of the canonical vertex numbering:
    /// whatever order [`local_vertex_upper`] encodes, the mapping sees a cell
    /// whose vertices match its own corner convention.
    fn cell_from_corners<const DIM: usize>(
        corner: impl Fn([bool; DIM]) -> Point<DIM>,
    ) -> CellGeometry<DIM, DIM> {
        let n = 1usize << DIM;
        let mut vertices = Vec::with_capacity(n);
        for local in 0..n {
            vertices.push(corner(local_vertex_upper::<DIM>(local)));
        }
        CellGeometry {
            cell_index: 0,
            vertex_ids: (0..n).collect(),
            vertices,
        }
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

        let j = mapping
            .jacobian(&cell, Point([0.5]))
            .unwrap()
            .to_square()
            .unwrap();
        assert_close(j.0[0][0], 3.0, 1e-14);

        let (det, inv) = mapping.jacobian_det_and_inv(&cell, Point([0.5])).unwrap();
        assert_close(det, 3.0, 1e-14);
        assert_close(inv.0[0][0], 1.0 / 3.0, 1e-14);
    }

    #[test]
    fn mapping_q1_2d_nonaffine_quad() {
        let cell = cell_from_corners(|upper: [bool; 2]| match upper {
            [false, false] => Point([0.0, 0.0]),
            [true, false] => Point([2.0, 0.0]),
            [false, true] => Point([0.2, 1.0]),
            [true, true] => Point([1.8, 1.5]),
        });
        let mapping = MappingQ1::<2>::default();
        let xi = Point([0.3, 0.7]);
        let x = mapping.transform_unit_to_real(&cell, xi).unwrap();

        // Exact bilinear formula in canonical corner order:
        // x = Σ_local Π_d (upper[d] ? xi_d : 1 - xi_d) * v_local.
        let mut expected = [0.0_f64; 2];
        for local in 0..4 {
            let upper = local_vertex_upper::<2>(local);
            let mut weight = 1.0;
            for (d, &is_upper) in upper.iter().enumerate() {
                weight *= if is_upper { xi.0[d] } else { 1.0 - xi.0[d] };
            }
            for (slot, &coordinate) in expected.iter_mut().zip(cell.vertices[local].0.iter()) {
                *slot += weight * coordinate;
            }
        }
        assert_close(x.0[0], expected[0], 1e-14);
        assert_close(x.0[1], expected[1], 1e-14);

        let j = mapping.jacobian(&cell, xi).unwrap().to_square().unwrap();
        let (det, inv) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        assert!(det > 0.0);
        let prod = j.matmul(&inv);
        assert_close(prod.0[0][0], 1.0, 1e-13);
        assert_close(prod.0[0][1], 0.0, 1e-13);
        assert_close(prod.0[1][0], 0.0, 1e-13);
        assert_close(prod.0[1][1], 1.0, 1e-13);

        let qcell = cell_from_corners(|upper: [bool; 2]| match upper {
            [false, false] => Point([0.5, 0.5]),
            [true, false] => Point([1.0, 0.5]),
            [false, true] => Point([0.5, 1.0]),
            [true, true] => Point([1.0, 1.0]),
        });
        let center = mapping
            .transform_unit_to_real(&qcell, Point([0.5, 0.5]))
            .unwrap();
        assert_close(center.0[0], 0.75, 1e-14);
        assert_close(center.0[1], 0.75, 1e-14);
    }

    #[test]
    fn mapping_q1_3d_hex() {
        let cell = cell_from_corners(|upper: [bool; 3]| {
            Point([
                if upper[0] { 0.5 } else { 0.0 },
                if upper[1] { 0.5 } else { 0.0 },
                if upper[2] { 0.5 } else { 0.0 },
            ])
        });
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
