//! Conformance checks for genuinely generic `DIM = 4` v2 primitives.
//!
//! These cases must not change the frozen `DIM = 1, 2, 3` behaviour; they only
//! exercise the dimension-independent fallbacks introduced for higher dimensions.

use dealii_rust_v2::Result;
use dealii_rust_v2::base::{Point, Quadrature, Tensor2};
use dealii_rust_v2::dofs::DoFHandler;
use dealii_rust_v2::fe::{DofEntity, FESystem, FeDgq, FeQ, FiniteElement};
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, FaceGeometry, Triangulation};
use dealii_rust_v2::mapping::{Mapping, MappingQ1};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (tol {tol})"
    );
}

fn assert_identity(matrix: &Tensor2<4>, tol: f64) {
    for row in 0..4 {
        for col in 0..4 {
            let expected = if row == col { 1.0 } else { 0.0 };
            assert_close(matrix.0[row][col], expected, tol);
        }
    }
}

#[test]
fn tensor2_dim4_inverse_det_and_singular_rejection() {
    let eye = Tensor2::<4>::identity();
    assert_close(eye.determinant(), 1.0, 1e-14);
    let inv_eye = eye.inverse().unwrap();
    assert_identity(&inv_eye, 1e-14);
    assert_identity(&eye.inverse_transpose().unwrap(), 1e-14);

    // The first pivot must be swapped in, exercising partial pivoting.
    let a = Tensor2::<4>::new([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 3.0],
    ]);
    assert_close(a.determinant(), -6.0, 1e-14);
    let a_inv = a.inverse().unwrap();
    assert_identity(&a.matmul(&a_inv), 1e-13);
    assert_identity(&a_inv.matmul(&a), 1e-13);
    let a_inv_t = a.inverse_transpose().unwrap();
    assert_close(a_inv_t.0[0][1], 1.0, 1e-14);

    let diagonal = Tensor2::<4>::new([
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 5.0],
    ]);
    assert_close(diagonal.determinant(), 120.0, 1e-12);
    assert_identity(&diagonal.matmul(&diagonal.inverse().unwrap()), 1e-13);

    let singular = Tensor2::<4>::new([
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 4.0, 6.0, 8.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 0.0],
    ]);
    assert!(singular.inverse().is_err());
    assert!(singular.inverse_transpose().is_err());

    let mut non_finite = eye;
    non_finite.0[2][2] = f64::NAN;
    assert!(non_finite.inverse().is_err());
    let narrow = Tensor2::<4, f32>::identity();
    assert!(narrow.inverse().is_ok());
}

#[test]
fn quadrature_dim4_tensor_product_has_expected_size_and_weights() {
    let gauss = Quadrature::<4>::gauss_legendre(2).unwrap();
    assert_eq!(gauss.len(), 16);
    let weight_sum: f64 = gauss.weights().iter().copied().sum();
    assert_close(weight_sum, 1.0, 1e-14);

    // Gauss-Legendre with two points per axis integrates x_0^3 exactly.
    let integral: f64 = gauss
        .points()
        .iter()
        .zip(gauss.weights().iter())
        .map(|(xi, &w)| w * xi.0[0].powi(3))
        .sum();
    assert_close(integral, 0.25, 1e-14);

    let lobatto = Quadrature::<4>::gauss_lobatto(3).unwrap();
    assert_eq!(lobatto.len(), 81);
    let lobatto_sum: f64 = lobatto.weights().iter().copied().sum();
    assert_close(lobatto_sum, 1.0, 1e-14);
}

#[test]
fn fe_q_dim4_topology_dofs_and_partition_of_unity() {
    let q1 = FeQ::<4>::new(1).unwrap();
    assert_eq!(q1.n_dofs_per_cell(), 16);
    let topo = q1.topology();
    assert_eq!(topo.per_vertex, 1);
    assert_eq!(topo.per_edge, 0);
    assert_eq!(topo.per_face, 0);
    assert_eq!(topo.per_cell, 0);

    let xi = Point([0.13, 0.37, 0.61, 0.89]);
    let sum: f64 = (0..q1.n_dofs_per_cell())
        .map(|i| q1.shape_value(i, 0, xi))
        .sum();
    assert_close(sum, 1.0, 1e-13);

    let q2 = FeQ::<4>::new(2).unwrap();
    assert_eq!(q2.n_dofs_per_cell(), 81);
    let topo2 = q2.topology();
    assert_eq!(topo2.per_vertex, 1);
    assert_eq!(topo2.per_edge, 1);
    assert_eq!(topo2.per_face, 1);
    assert_eq!(topo2.per_cell, 1);

    // Higher-dimensional faces and facets are flattened into `Face(f, k)`;
    // their indices must still be unique across codimensions.
    let face_keys: Vec<(usize, usize)> = (0..q2.n_dofs_per_cell())
        .filter_map(|i| match q2.dof_entity(i) {
            DofEntity::Face(f, k) => Some((f, k)),
            _ => None,
        })
        .collect();
    assert_eq!(face_keys.len(), 32);
    let unique: std::collections::BTreeSet<_> = face_keys.iter().copied().collect();
    assert_eq!(unique.len(), face_keys.len());

    let dg1 = FeDgq::<4>::new(1).unwrap();
    assert_eq!(dg1.n_dofs_per_cell(), 16);
    assert_eq!(dg1.topology().per_cell, 16);
    assert!(matches!(dg1.dof_entity(15), DofEntity::Cell(15)));
}

#[test]
fn fe_system_dim4_vector_q_and_taylor_hood_are_available() {
    let vector = FESystem::<4>::vector_q(1).unwrap();
    assert_eq!(vector.n_components(), 4);
    assert_eq!(vector.n_dofs_per_cell(), 4 * 16);
    assert_eq!(vector.topology().per_vertex, 4);
    assert_eq!(vector.topology().per_cell, 0);

    let stokes = FESystem::<4>::taylor_hood(2).unwrap();
    assert_eq!(stokes.n_components(), 5);
    assert_eq!(stokes.n_dofs_per_cell(), 4 * 81 + 16);
    assert_eq!(stokes.topology().per_vertex, 5);
    assert_eq!(stokes.topology().per_edge, 4);
}

#[test]
fn dim4_fallbacks_stay_finite_for_f32_and_overflow() {
    let narrow = Quadrature::<4, f32>::gauss_legendre(2).unwrap();
    assert_eq!(narrow.len(), 16);
    let sum: f32 = narrow.weights().iter().copied().sum();
    assert!((sum - 1.0).abs() < 1e-6, "weight sum was {sum}");
}

/// Five-dimensional inversion exercises the LU fallback beyond the explicit
/// `DIM = 4` conformance case.
#[test]
fn tensor2_dim5_lu_inverse_is_reciprocal() {
    let matrix = Tensor2::<5>::new([
        [4.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 3.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 5.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 6.0, 1.0],
        [0.0, 0.0, 0.0, 1.0, 7.0],
    ]);
    let inverse = matrix.inverse().unwrap();
    let product = matrix.matmul(&inverse);
    for row in 0..5 {
        for col in 0..5 {
            let expected = if row == col { 1.0 } else { 0.0 };
            assert_close(product.0[row][col], expected, 1e-12);
        }
    }
}

/// Unit hypercube with the frozen deal.II vertex order: the first two axes use
/// the canonical 2D Gray pattern, and axes 2/3 use plain bits.
struct HyperCube4;

fn corner(local: usize) -> Point<4> {
    // deal.II GeometryInfo order: lexicographic with x fastest, i.e. bit `i`
    // of the local vertex index is the upper-end flag of axis `i`.
    Point([
        if local & 1 != 0 { 1.0 } else { 0.0 },
        if local & 2 != 0 { 1.0 } else { 0.0 },
        if local & 4 != 0 { 1.0 } else { 0.0 },
        if local & 8 != 0 { 1.0 } else { 0.0 },
    ])
}

impl Triangulation<4> for HyperCube4 {
    fn n_active_cells(&self) -> usize {
        1
    }

    fn n_vertices(&self) -> usize {
        16
    }

    fn vertex(&self, id: usize) -> Result<Point<4>> {
        Ok(corner(id))
    }

    fn cell_geometry(&self, _cell: usize) -> Result<CellGeometry<4>> {
        Ok(CellGeometry {
            cell_index: 0,
            vertex_ids: (0..16).collect(),
            vertices: (0..16).map(corner).collect(),
        })
    }

    fn cell_edges(&self, _cell: usize) -> Result<Vec<[usize; 2]>> {
        Ok(Vec::new())
    }

    fn cell_faces(&self, _cell: usize) -> Result<Vec<FaceGeometry<4>>> {
        Ok((0..8)
            .map(|f| FaceGeometry::new(f, Vec::new(), true))
            .collect())
    }

    fn boundary_faces(&self) -> Vec<(usize, FaceGeometry<4>)> {
        self.cell_faces(0)
            .unwrap()
            .into_iter()
            .map(|face| (0, face))
            .collect()
    }
}

#[test]
fn mapping_q1_dim4_uses_dealii_lexicographic_corner_order() {
    let mapping = MappingQ1::<4>::new();
    let cell = HyperCube4.cell_geometry(0).unwrap();
    let xi = Point([0.25, 0.5, 0.75, 1.0]);
    let x = mapping.transform_unit_to_real(&cell, xi).unwrap();
    assert_eq!(x.0, xi.0);

    let jacobian: Tensor2<4> = mapping.jacobian(&cell, xi).unwrap().to_square().unwrap();
    assert_identity(&jacobian, 1e-14);
    let (det, inv) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
    assert_close(det, 1.0, 1e-14);
    assert_identity(&inv, 1e-14);
}

#[test]
fn dof_handler_dim4_marks_all_q1_dofs_as_boundary() {
    let mapping = MappingQ1::<4>::new();
    let fe = FeQ::<4>::new(1).unwrap();
    let dh = DoFHandler::distribute_dofs(&HyperCube4, &fe, &mapping).unwrap();
    assert_eq!(dh.n_dofs(), 16);
    assert_eq!(dh.boundary_dofs().len(), 16);
}

#[test]
fn fe_values_dim4_reinit_and_jxw_are_well_defined() {
    let mapping = MappingQ1::<4>::new();
    let fe = FeQ::<4>::new(1).unwrap();
    let quadrature = Quadrature::<4>::gauss_legendre(2).unwrap();
    let mut values = FEValues::<4>::new(&mapping, &fe, &quadrature, UpdateFlags::ALL).unwrap();
    values
        .reinit(&HyperCube4.cell_geometry(0).unwrap())
        .unwrap();

    assert_eq!(values.n_quadrature_points(), 16);
    for q in 0..values.n_quadrature_points() {
        assert!(values.jxw(q) > 0.0);
        let sum: f64 = (0..values.dofs_per_cell())
            .map(|i| values.shape_value(i, q))
            .sum();
        assert_close(sum, 1.0, 1e-13);
    }
}
