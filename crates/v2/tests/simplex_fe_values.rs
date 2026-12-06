//! `FEValues` on simplex cells: mapped quadrature weights, quadrature points,
//! shape values and physical gradients with `MappingSimplex` and `FeSimplex`,
//! linear/quadratic reproduction, embedded surface cells, and error paths.

use dealii_rust_v2::base::{Point, Quadrature, Tensor1};
use dealii_rust_v2::fe::{FeQ, FeSimplex, FiniteElement};
use dealii_rust_v2::fe_values::{FEFaceValues, FEValues, FaceQuadrature, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, TetrahedronMesh, Triangulation};
use dealii_rust_v2::mapping::{Mapping, MappingQ1, MappingSimplex};

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
}

fn scaled_triangle() -> CellGeometry<2, 2> {
    CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2],
        vertices: vec![Point([0.0, 0.0]), Point([2.0, 0.0]), Point([0.0, 1.0])],
    }
}

/// Nodal coefficients of `u` at the support points of `fe` mapped to the cell.
fn nodal_values<const DIM: usize, const SPACEDIM: usize>(
    mapping: &MappingSimplex<DIM, SPACEDIM>,
    fe: &FeSimplex<DIM>,
    cell: &CellGeometry<DIM, SPACEDIM>,
    u: impl Fn(Point<SPACEDIM>) -> f64,
) -> Vec<f64> {
    fe.support_points()
        .iter()
        .map(|&xi| u(mapping.transform_unit_to_real(cell, xi).unwrap()))
        .collect()
}

#[test]
fn triangle_area_and_quadrature_points() {
    let cell = scaled_triangle();
    let mapping = MappingSimplex::<2>::new();
    let fe = FeSimplex::<2>::new(1).unwrap();
    let quad: Quadrature<2> = Quadrature::<2>::simplex(2).unwrap();
    let mut values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL).unwrap();
    values.reinit(&cell).unwrap();

    let area: f64 = (0..values.n_quadrature_points())
        .map(|q| values.jxw(q))
        .sum();
    assert_close(area, 1.0, 1e-14);

    for (q, &xi) in quad.points().iter().enumerate() {
        let point = values.quadrature_point(q);
        let expected = mapping.transform_unit_to_real(&cell, xi).unwrap();
        assert_close(point.0[0], expected.0[0], 1e-15);
        assert_close(point.0[1], expected.0[1], 1e-15);
    }

    // Partition of unity of the P1 basis.
    for q in 0..values.n_quadrature_points() {
        let sum: f64 = (0..values.dofs_per_cell())
            .map(|i| values.shape_value(i, q))
            .sum();
        assert_close(sum, 1.0, 1e-15);
    }
}

#[test]
fn p1_reproduces_linear_functions_on_a_triangle() {
    let cell = scaled_triangle();
    let mapping = MappingSimplex::<2>::new();
    let fe = FeSimplex::<2>::new(1).unwrap();
    let quad: Quadrature<2> = Quadrature::<2>::simplex(2).unwrap();
    let mut values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL).unwrap();
    values.reinit(&cell).unwrap();

    let u = |p: Point<2>| 3.0 * p.0[0] - 2.0 * p.0[1] + 5.0;
    let coefficients = nodal_values(&mapping, &fe, &cell, u);
    for q in 0..values.n_quadrature_points() {
        let point = values.quadrature_point(q);
        let mut value = 0.0;
        let mut gradient = Tensor1::<2>::zero();
        for (i, &coefficient) in coefficients.iter().enumerate() {
            value += coefficient * values.shape_value(i, q);
            gradient = gradient + values.shape_grad(i, q).scale(coefficient);
        }
        assert_close(value, u(point), 1e-13);
        assert_close(gradient.0[0], 3.0, 1e-13);
        assert_close(gradient.0[1], -2.0, 1e-13);
    }
}

#[test]
fn p2_reproduces_quadratic_functions_on_a_triangle() {
    let cell = scaled_triangle();
    let mapping = MappingSimplex::<2>::new();
    let fe = FeSimplex::<2>::new(2).unwrap();
    let quad: Quadrature<2> = Quadrature::<2>::simplex(2).unwrap();
    let mut values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL).unwrap();
    values.reinit(&cell).unwrap();

    let u = |p: Point<2>| p.0[0] * p.0[0] + p.0[0] * p.0[1] - p.0[1] * p.0[1] + 1.0;
    let grad = |p: Point<2>| Tensor1([2.0 * p.0[0] + p.0[1], p.0[0] - 2.0 * p.0[1]]);
    let coefficients = nodal_values(&mapping, &fe, &cell, u);
    for q in 0..values.n_quadrature_points() {
        let point = values.quadrature_point(q);
        let mut value = 0.0;
        let mut gradient = Tensor1::<2>::zero();
        for (i, &coefficient) in coefficients.iter().enumerate() {
            value += coefficient * values.shape_value(i, q);
            gradient = gradient + values.shape_grad(i, q).scale(coefficient);
        }
        assert_close(value, u(point), 1e-12);
        let exact = grad(point);
        assert_close(gradient.0[0], exact.0[0], 1e-12);
        assert_close(gradient.0[1], exact.0[1], 1e-12);
    }
}

#[test]
fn tetrahedron_volume_and_p2_reproduction() {
    let mesh = TetrahedronMesh::<3, f64>::unit_simplex().unwrap();
    let cell = mesh.cell_geometry(0).unwrap();
    let mapping = MappingSimplex::<3>::new();
    let fe = FeSimplex::<3>::new(2).unwrap();
    let quad: Quadrature<3> = Quadrature::<3>::simplex(2).unwrap();
    let mut values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL).unwrap();
    values.reinit(&cell).unwrap();

    let volume: f64 = (0..values.n_quadrature_points())
        .map(|q| values.jxw(q))
        .sum();
    assert_close(volume, 1.0 / 6.0, 1e-14);

    let u = |p: Point<3>| p.0[0] * p.0[0] + p.0[1] * p.0[2] - p.0[2] + 2.0;
    let coefficients = nodal_values(&mapping, &fe, &cell, u);
    for q in 0..values.n_quadrature_points() {
        let point = values.quadrature_point(q);
        let mut value = 0.0;
        for (i, &coefficient) in coefficients.iter().enumerate() {
            value += coefficient * values.shape_value(i, q);
        }
        assert_close(value, u(point), 1e-11);
    }
}

#[test]
fn embedded_triangle_uses_the_gram_determinant_for_jxw() {
    let cell = CellGeometry::<2, 3> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2],
        vertices: vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 1.0]),
        ],
    };
    // Legs have length 1 and sqrt(2), so the area is sqrt(2) / 2.
    let mapping = MappingSimplex::<2, 3>::new();
    let fe = FeSimplex::<2>::new(1).unwrap();
    let quad: Quadrature<2> = Quadrature::<2>::simplex(2).unwrap();
    let mut values = FEValues::new(
        &mapping,
        &fe,
        &quad,
        UpdateFlags::VALUES | UpdateFlags::JXW | UpdateFlags::QUAD_POINTS,
    )
    .unwrap();
    values.reinit(&cell).unwrap();
    let area: f64 = (0..values.n_quadrature_points())
        .map(|q| values.jxw(q))
        .sum();
    assert_close(area, 2.0_f64.sqrt() / 2.0, 1e-14);

    let mut with_gradients = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL).unwrap();
    assert!(with_gradients.reinit(&cell).is_err());
}

#[test]
fn mapping_and_element_must_agree_on_the_reference_cell() {
    let quad: Quadrature<2> = Quadrature::<2>::simplex(2).unwrap();
    let fe = FeSimplex::<2>::new(1).unwrap();
    let hypercube_mapping = MappingQ1::<2>::new();
    let message = match FEValues::new(&hypercube_mapping, &fe, &quad, UpdateFlags::VALUES) {
        Ok(_) => panic!("expected a reference-cell mismatch"),
        Err(error) => error.to_string(),
    };
    assert_eq!(
        message,
        "mapping and finite element disagree on the reference cell"
    );

    let q_fe = FeQ::<2>::new(1).unwrap();
    let simplex_mapping = MappingSimplex::<2>::new();
    let hypercube_quad: Quadrature<2> = Quadrature::<2>::gauss_legendre(2).unwrap();
    assert!(
        FEValues::new(
            &simplex_mapping,
            &q_fe,
            &hypercube_quad,
            UpdateFlags::VALUES
        )
        .is_err()
    );
}

#[test]
fn face_values_reject_simplex_cells() {
    // Face lifting assumes the hypercube face numbering, so simplex elements
    // and mappings are rejected instead of silently evaluated on the wrong face.
    let mapping = MappingSimplex::<2>::new();
    let fe = FeSimplex::<2>::new(1).unwrap();
    let face_quadrature: FaceQuadrature<2> = FaceQuadrature::gauss_legendre(2).unwrap();
    let message = match FEFaceValues::new(&mapping, &fe, &face_quadrature, UpdateFlags::VALUES) {
        Ok(_) => panic!("expected a reference-cell rejection"),
        Err(error) => error.to_string(),
    };
    assert_eq!(
        message,
        "FEFaceValues requires the hypercube reference cell"
    );
}

#[test]
fn reinit_rejects_degenerate_simplex_cells() {
    let cell = CellGeometry::<2, 2> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2],
        vertices: vec![Point([0.0, 0.0]), Point([1.0, 0.0]), Point([2.0, 0.0])],
    };
    let mapping = MappingSimplex::<2>::new();
    let fe = FeSimplex::<2>::new(1).unwrap();
    let quad: Quadrature<2> = Quadrature::<2>::simplex(2).unwrap();
    let mut values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::JXW).unwrap();
    assert!(values.reinit(&cell).is_err());
}
