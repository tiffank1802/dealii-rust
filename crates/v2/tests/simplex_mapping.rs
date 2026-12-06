//! Affine simplex mappings: exact transformation of the reference simplex,
//! constant Jacobians, determinants and inverses, Gram-based pseudo-inverses for
//! embedded cells, and rejection of degenerate or malformed cells.

use dealii_rust_v2::base::{Point, Tensor1, TensorRect};
use dealii_rust_v2::grid::{CellGeometry, TriangleMesh, Triangulation};
use dealii_rust_v2::mapping::{Mapping, MappingQ1, MappingSimplex};

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
}

fn triangle_cell(vertices: Vec<Point<2>>) -> CellGeometry<2, 2> {
    CellGeometry {
        cell_index: 0,
        vertex_ids: (0..vertices.len()).collect(),
        vertices,
    }
}

#[test]
fn mapping_simplex_triangle_is_exact_and_affine() {
    let cell = triangle_cell(vec![
        Point([0.0, 0.0]),
        Point([2.0, 0.0]),
        Point([0.0, 3.0]),
    ]);
    let mapping = MappingSimplex::<2>::new();
    assert_eq!(
        mapping.reference_cell(),
        dealii_rust_v2::fe::ReferenceCell::Simplex
    );

    let xi = Point([0.25, 0.5]);
    let x = mapping.transform_unit_to_real(&cell, xi).unwrap();
    assert_close(x.0[0], 0.5, 1e-15);
    assert_close(x.0[1], 1.5, 1e-15);

    // Affinity: the image of the general point equals v0 + J xi.
    let jac = mapping.jacobian(&cell, xi).unwrap().to_square().unwrap();
    for row in 0..2 {
        let mut expected = cell.vertices[0].0[row];
        for col in 0..2 {
            expected += jac.0[row][col] * xi.0[col];
        }
        assert_close(x.0[row], expected, 1e-15);
    }
    assert_close(jac.0[0][0], 2.0, 1e-15);
    assert_close(jac.0[1][1], 3.0, 1e-15);
    assert_close(jac.0[0][1], 0.0, 1e-15);

    let (det, inv) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
    assert_close(det, 6.0, 1e-14);
    assert_close(inv.0[0][0], 0.5, 1e-15);
    assert_close(inv.0[1][1], 1.0 / 3.0, 1e-15);
    let product = jac.matmul(&inv);
    for i in 0..2 {
        for j in 0..2 {
            assert_close(product.0[i][j], if i == j { 1.0 } else { 0.0 }, 1e-14);
        }
    }
}

#[test]
fn mapping_simplex_tetrahedron_is_exact() {
    let cell = CellGeometry::<3, 3> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0, 0.0]),
            Point([2.0, 0.0, 0.0]),
            Point([0.0, 4.0, 0.0]),
            Point([0.0, 0.0, 8.0]),
        ],
    };
    let mapping = MappingSimplex::<3>::new();
    let x = mapping
        .transform_unit_to_real(&cell, Point([0.5, 0.25, 0.125]))
        .unwrap();
    assert_close(x.0[0], 1.0, 1e-15);
    assert_close(x.0[1], 1.0, 1e-15);
    assert_close(x.0[2], 1.0, 1e-15);

    let (det, _) = mapping
        .jacobian_det_and_inv(&cell, Point([0.25, 0.25, 0.25]))
        .unwrap();
    assert_close(det, 64.0, 1e-13);
}

#[test]
fn embedded_triangle_has_a_gram_based_pseudo_inverse() {
    // Triangle in the plane spanned by (1, 0, 0) and (0, 1, 1).
    let cell = CellGeometry::<2, 3> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2],
        vertices: vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 1.0]),
        ],
    };
    let mapping = MappingSimplex::<2, 3>::new();

    let jacobian: TensorRect<3, 2> = mapping.jacobian(&cell, Point([0.5, 0.5])).unwrap();
    let (gram_det, pseudo_inverse) = mapping
        .jacobian_gram_det_and_pseudo_inverse(&cell, Point([0.5, 0.5]))
        .unwrap();
    assert_close(gram_det, 2.0, 1e-14);

    // J^+ J = I.
    let identity = TensorRect::<2, 2>::new([[1.0, 0.0], [0.0, 1.0]]);
    let mut product = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for row in 0..3 {
                product[i][j] += pseudo_inverse.0[i][row] * jacobian.0[row][j];
            }
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            assert_close(product[i][j], identity.0[i][j], 1e-14);
        }
    }

    // J J^+ is the symmetric tangent-space projection and is idempotent.
    let mut projection = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for col in 0..2 {
                projection[i][j] += jacobian.0[i][col] * pseudo_inverse.0[col][j];
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            assert_close(projection[i][j], projection[j][i], 1e-14);
            let mut squared = 0.0;
            for k in 0..3 {
                squared += projection[i][k] * projection[k][j];
            }
            assert_close(squared, projection[i][j], 1e-14);
        }
    }

    // Embedded cells have no square Jacobian.
    assert!(
        mapping
            .jacobian_det_and_inv(&cell, Point([0.5, 0.5]))
            .is_err()
    );

    // A linear ambient function c.x has reference gradient J^T c; the
    // pseudo-inverse projects it back onto the tangential component of c.
    let c = Tensor1([0.0, 1.0, 1.0]);
    let reference_gradient = Tensor1([c.0[0], c.0[1] + c.0[2]]);
    let mut reconstructed = Tensor1([0.0; 3]);
    for row in 0..3 {
        for col in 0..2 {
            reconstructed.0[row] += pseudo_inverse.0[col][row] * reference_gradient.0[col];
        }
    }
    // c itself lies in the tangent plane here, so it is recovered exactly.
    for d in 0..3 {
        assert_close(reconstructed.0[d], c.0[d], 1e-14);
    }
}

#[test]
fn mapping_simplex_rejects_malformed_and_degenerate_cells() {
    let mapping = MappingSimplex::<2>::new();

    let wrong_count = triangle_cell(vec![Point([0.0, 0.0]), Point([1.0, 0.0])]);
    assert!(
        mapping
            .transform_unit_to_real(&wrong_count, Point([0.5, 0.5]))
            .is_err()
    );
    assert!(mapping.jacobian(&wrong_count, Point([0.5, 0.5])).is_err());

    let degenerate = triangle_cell(vec![
        Point([0.0, 0.0]),
        Point([1.0, 0.0]),
        Point([2.0, 0.0]),
    ]);
    assert!(
        mapping
            .jacobian_det_and_inv(&degenerate, Point([0.25, 0.25]))
            .is_err()
    );

    let inverted = triangle_cell(vec![
        Point([0.0, 0.0]),
        Point([0.0, 1.0]),
        Point([1.0, 0.0]),
    ]);
    let message = mapping
        .jacobian_det_and_inv(&inverted, Point([0.25, 0.25]))
        .unwrap_err()
        .to_string();
    assert_eq!(
        message,
        "simplex Jacobian determinant must be finite and positive"
    );

    let non_finite = triangle_cell(vec![
        Point([0.0, 0.0]),
        Point([f64::INFINITY, 0.0]),
        Point([0.0, 1.0]),
    ]);
    assert!(
        mapping
            .transform_unit_to_real(&non_finite, Point([0.5, 0.5]))
            .is_err()
    );
    assert!(
        mapping
            .jacobian_det_and_inv(&non_finite, Point([0.5, 0.5]))
            .is_err()
    );

    let nan_xi = triangle_cell(vec![
        Point([0.0, 0.0]),
        Point([1.0, 0.0]),
        Point([0.0, 1.0]),
    ]);
    assert!(
        mapping
            .transform_unit_to_real(&nan_xi, Point([f64::NAN, 0.0]))
            .is_err()
    );
}

#[test]
fn embedded_degenerate_triangle_is_rejected() {
    let cell = CellGeometry::<2, 3> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2],
        vertices: vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([2.0, 0.0, 0.0]),
        ],
    };
    let mapping = MappingSimplex::<2, 3>::new();
    let message = mapping
        .jacobian_gram_det_and_pseudo_inverse(&cell, Point([0.5, 0.5]))
        .unwrap_err()
        .to_string();
    assert_eq!(
        message,
        "simplex Jacobian Gram determinant must be finite and positive"
    );
}

#[test]
fn mapping_q1_reports_the_hypercube_reference_cell() {
    assert_eq!(
        MappingQ1::<2>::new().reference_cell(),
        dealii_rust_v2::fe::ReferenceCell::Hypercube
    );
}

#[test]
fn mapping_simplex_works_on_a_mesh_cell_and_as_a_trait_object() {
    let mesh = TriangleMesh::<2, f64>::unit_simplex().unwrap();
    let cell = mesh.cell_geometry(0).unwrap();
    let mapping = MappingSimplex::<2>::new();
    let dynamic: &dyn Mapping<2> = &mapping;
    let x = dynamic
        .transform_unit_to_real(&cell, Point([0.25, 0.25]))
        .unwrap();
    assert_close(x.0[0], 0.25, 1e-15);
    assert_close(x.0[1], 0.25, 1e-15);
}
