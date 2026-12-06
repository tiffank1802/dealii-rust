//! Conformance checks for a reference dimension embedded in a larger ambient
//! space (`DIM = 2`, `SPACEDIM = 3`).
//!
//! Generic arguments follow the order `<DIM, SPACEDIM, T>` so both the ambient
//! dimension and the scalar may be omitted and default to `DIM` and `f64`.

use dealii_rust_v2::Result;
use dealii_rust_v2::base::{Point, Quadrature, Tensor2, TensorRect};
use dealii_rust_v2::dofs::DoFHandler;
use dealii_rust_v2::fe::FeQ;
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, FaceGeometry, Triangulation};
use dealii_rust_v2::mapping::{Mapping, MappingQ1};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (tol {tol})"
    );
}

/// Two cells in the plane `z = y`, spanning `x in [0, 2]`, `y in [0, 1]`.
/// Reference axis 0 maps to `(1,0,0)` and axis 1 maps to `(0,1,1)`.
struct TiltedPlane;

const VERTICES: [[f64; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 1.0],
    [0.0, 1.0, 1.0],
    [2.0, 0.0, 0.0],
    [2.0, 1.0, 1.0],
];

const CELLS: [[usize; 4]; 2] = [[0, 1, 3, 2], [1, 4, 2, 5]];

fn boundary_edge(a: usize, b: usize) -> bool {
    let lo = a.min(b);
    let hi = a.max(b);
    // Bottom y=0, top y=1, left x=0, right x=2.
    matches!(
        (lo, hi),
        (0, 1) | (1, 4) | (2, 3) | (2, 5) | (0, 2) | (4, 5)
    )
}

impl Triangulation<2, 3, f64> for TiltedPlane {
    fn n_active_cells(&self) -> usize {
        CELLS.len()
    }

    fn n_vertices(&self) -> usize {
        VERTICES.len()
    }

    fn vertex(&self, id: usize) -> Result<Point<3>> {
        VERTICES
            .get(id)
            .copied()
            .and_then(|c| Point::new(c).ok())
            .ok_or_else(|| dealii_rust_v2::Error("vertex index out of bounds".to_string()))
    }

    fn cell_geometry(&self, cell: usize) -> Result<CellGeometry<2, 3, f64>> {
        let ids = *CELLS
            .get(cell)
            .ok_or_else(|| dealii_rust_v2::Error("cell index out of bounds".to_string()))?;
        let mut vertices = Vec::with_capacity(ids.len());
        for id in ids {
            vertices.push(self.vertex(id)?);
        }
        Ok(CellGeometry {
            cell_index: cell,
            vertex_ids: ids.to_vec(),
            vertices,
        })
    }

    fn cell_edges(&self, cell: usize) -> Result<Vec<[usize; 2]>> {
        let ids = *CELLS
            .get(cell)
            .ok_or_else(|| dealii_rust_v2::Error("cell index out of bounds".to_string()))?;
        // deal.II GeometryInfo<2>::line_to_cell_vertices = {{0,2},{1,3},{0,1},{2,3}}.
        Ok(vec![
            [ids[0], ids[2]],
            [ids[1], ids[3]],
            [ids[0], ids[1]],
            [ids[2], ids[3]],
        ])
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<2, 3, f64>>> {
        let edges = self.cell_edges(cell)?;
        Ok(edges
            .iter()
            .enumerate()
            .map(|(local_face, &[a, b])| {
                FaceGeometry::new(local_face, vec![a, b], boundary_edge(a, b))
            })
            .collect())
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<2, 3, f64>)> {
        let mut out = Vec::new();
        for cell in 0..self.n_active_cells() {
            for face in self
                .cell_faces(cell)
                .expect("fixture cells are valid")
                .into_iter()
                .filter(|f| f.is_boundary)
            {
                out.push((cell, face));
            }
        }
        out
    }
}

/// One bilinear cell `r(xi, eta) = (xi, eta, xi * eta)` with a varying surface
/// element `sqrt(1 + xi^2 + eta^2)`.
struct BilinearPatch;

impl Triangulation<2, 3, f64> for BilinearPatch {
    fn n_active_cells(&self) -> usize {
        1
    }

    fn n_vertices(&self) -> usize {
        4
    }

    fn vertex(&self, id: usize) -> Result<Point<3>> {
        let coords = match id {
            0 => [0.0, 0.0, 0.0],
            1 => [1.0, 0.0, 0.0],
            2 => [0.0, 1.0, 0.0],
            3 => [1.0, 1.0, 1.0],
            _ => {
                return Err(dealii_rust_v2::Error(
                    "vertex index out of bounds".to_string(),
                ));
            }
        };
        Point::new(coords)
    }

    fn cell_geometry(&self, _cell: usize) -> Result<CellGeometry<2, 3, f64>> {
        let mut vertices = Vec::new();
        for id in 0..4 {
            vertices.push(self.vertex(id)?);
        }
        Ok(CellGeometry {
            cell_index: 0,
            vertex_ids: vec![0, 1, 2, 3],
            vertices,
        })
    }

    fn cell_edges(&self, _cell: usize) -> Result<Vec<[usize; 2]>> {
        // deal.II GeometryInfo<2>::line_to_cell_vertices = {{0,2},{1,3},{0,1},{2,3}}.
        Ok(vec![[0, 2], [1, 3], [0, 1], [2, 3]])
    }

    fn cell_faces(&self, cell: usize) -> Result<Vec<FaceGeometry<2, 3, f64>>> {
        Ok(self
            .cell_edges(cell)?
            .into_iter()
            .enumerate()
            .map(|(local_face, edge)| FaceGeometry::new(local_face, edge.to_vec(), true))
            .collect())
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<2, 3, f64>)> {
        self.cell_faces(0)
            .unwrap()
            .into_iter()
            .map(|face| (0, face))
            .collect()
    }
}

#[test]
fn tensor_rect_keeps_rectangular_data_and_converts_only_square_storage() {
    let rect = TensorRect::<3, 2>::new([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
    assert_eq!(rect.0[2][1], 6.0);
    assert!(rect.to_square().is_none());
    assert_eq!(rect.transpose().0, [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]);

    let gram: Tensor2<2> = rect.gram();
    assert_eq!(gram.0, [[35.0, 44.0], [44.0, 56.0]]);

    let square = TensorRect::<2, 2>::new([[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(square.to_square().unwrap().0, [[1.0, 2.0], [3.0, 4.0]]);
}

#[test]
fn embedded_mapping_maps_into_ambient_space_and_rejects_square_only_queries() {
    let mapping = MappingQ1::<2, 3, f64>::new();
    let cell = TiltedPlane.cell_geometry(0).unwrap();
    let xi = Point([0.25, 0.75]);

    let x = mapping.transform_unit_to_real(&cell, xi).unwrap();
    assert_eq!(x.0, [0.25, 0.75, 0.75]);

    let jacobian = mapping.jacobian(&cell, xi).unwrap();
    assert_eq!(jacobian.0, [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]);
    assert!(jacobian.to_square().is_none());

    let error = mapping.jacobian_det_and_inv(&cell, xi).unwrap_err();
    assert!(
        error.0.contains("SPACEDIM"),
        "unexpected error: {}",
        error.0
    );
}

#[test]
fn embedded_fe_values_integrates_the_gram_determinant_and_rejects_gradients() {
    let mapping = MappingQ1::<2, 3, f64>::new();
    let cell = TiltedPlane.cell_geometry(0).unwrap();
    let fe = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let flags = UpdateFlags::VALUES | UpdateFlags::JXW | UpdateFlags::QUAD_POINTS;

    let mut values = FEValues::<2, 3, f64>::new(&mapping, &fe, &quadrature, flags).unwrap();
    values.reinit(&cell).unwrap();

    // Surface element of the plane z = y with x in [0,1], y in [0,1]: sqrt(2).
    let area: f64 = (0..values.n_quadrature_points())
        .map(|q| values.jxw(q))
        .sum();
    assert_close(area, 2.0_f64.sqrt(), 1e-12);

    for q in 0..values.n_quadrature_points() {
        let x = values.quadrature_point(q);
        assert_eq!(x.0.len(), 3);
        assert_close(x.0[2], x.0[1], 1e-14);
        let sum: f64 = (0..values.dofs_per_cell())
            .map(|i| values.shape_value(i, q))
            .sum();
        assert_close(sum, 1.0, 1e-13);
    }

    let mut with_gradients =
        FEValues::<2, 3, f64>::new(&mapping, &fe, &quadrature, flags | UpdateFlags::GRADIENTS)
            .unwrap();
    let error = with_gradients.reinit(&cell).unwrap_err();
    assert!(
        error.0.contains("SPACEDIM") && error.0.contains("GRADIENTS"),
        "unexpected error: {}",
        error.0
    );
}

#[test]
fn embedded_fe_values_jxw_matches_the_local_surface_element() {
    let mapping = MappingQ1::<2, 3, f64>::new();
    let cell = BilinearPatch.cell_geometry(0).unwrap();
    let fe = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let flags = UpdateFlags::JXW | UpdateFlags::QUAD_POINTS;
    let mut values = FEValues::<2, 3, f64>::new(&mapping, &fe, &quadrature, flags).unwrap();
    values.reinit(&cell).unwrap();

    for q in 0..values.n_quadrature_points() {
        let x = values.quadrature_point(q);
        let analytic = (1.0 + x.0[0] * x.0[0] + x.0[1] * x.0[1]).sqrt();
        assert_close(values.jxw(q), quadrature.weight(q) * analytic, 1e-12);
    }
}

#[test]
fn embedded_dof_handler_quantizes_ambient_points_and_uses_reference_faces() {
    let mapping = MappingQ1::<2, 3, f64>::new();
    let fe = FeQ::<2>::new(1).unwrap();
    let dh = DoFHandler::<2, 3, f64>::distribute_dofs(&TiltedPlane, &fe, &mapping).unwrap();

    assert_eq!(dh.n_dofs(), 6);
    assert_eq!(dh.n_cells(), 2);
    assert_eq!(dh.boundary_dofs().len(), 6);

    for point in dh.dof_support_points() {
        assert_eq!(point.0.len(), 3);
        assert_close(point.0[2], point.0[1], 1e-14);
    }

    let shared: Vec<usize> = dh
        .cell_dofs(0)
        .unwrap()
        .iter()
        .copied()
        .filter(|d| dh.cell_dofs(1).unwrap().contains(d))
        .collect();
    assert_eq!(shared.len(), 2);
}
