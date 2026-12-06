//! Cell-level integration kernels for fluids: mass, diffusion, advection,
//! divergence, and Taylor-Hood Stokes blocks.
//!
//! These tests describe the public `v2::integrators` contract before the
//! implementation exists (TDD red phase). They cover 2D/3D affine cells, a
//! non-affine cell, an embedded line, `f32`, hand-computed tensor-product
//! integrals, the divergence theorem through `FEFaceValues`, and invalid-input
//! error paths.

// Index loops mirror the (row, column) notation of the hand-computed
// reference matrices in these tests.
#![allow(clippy::needless_range_loop)]

use dealii_rust_v2::base::{Point, Quadrature, Tensor1};
use dealii_rust_v2::fe::{DofEntity, FESystem, FeDgq, FeQ, FiniteElement};
use dealii_rust_v2::fe_values::{FEFaceValues, FEValues, FaceQuadrature, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, local_vertex_upper};
use dealii_rust_v2::integrators::{
    AdvectionIntegrator, DiffusionIntegrator, DivergenceIntegrator, LocalMatrix, MassIntegrator,
    StokesIntegrator,
};
use dealii_rust_v2::mapping::MappingQ1;

const TOL: f64 = 1e-12;

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{label}: expected {expected}, got {actual}"
    );
}

/// Hand-computed 1D Q1 mass matrix on `[0, 1]`.
const M1: [[f64; 2]; 2] = [[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]];
/// Hand-computed 1D Q1 stiffness matrix on `[0, 1]`.
const K1: [[f64; 2]; 2] = [[1.0, -1.0], [-1.0, 1.0]];
/// Hand-computed 1D Q1 advection matrix `∫ φ_i φ_j'` on `[0, 1]`.
const A1: [[f64; 2]; 2] = [[-0.5, 0.5], [-0.5, 0.5]];

/// Kronecker product `a ⊗ b` with the `FeQ` linear index `i = i0 + 2 * i1`.
fn kron2(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> Vec<f64> {
    let mut out = vec![0.0; 16];
    for i0 in 0..2 {
        for i1 in 0..2 {
            for j0 in 0..2 {
                for j1 in 0..2 {
                    out[(i0 + 2 * i1) * 4 + (j0 + 2 * j1)] = a[i0][j0] * b[i1][j1];
                }
            }
        }
    }
    out
}

/// Kronecker product `a ⊗ b ⊗ c` with `i = i0 + 2 * i1 + 4 * i2`.
fn kron3(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2], c: &[[f64; 2]; 2]) -> Vec<f64> {
    let mut out = vec![0.0; 64];
    for i0 in 0..2 {
        for i1 in 0..2 {
            for i2 in 0..2 {
                for j0 in 0..2 {
                    for j1 in 0..2 {
                        for j2 in 0..2 {
                            out[(i0 + 2 * i1 + 4 * i2) * 8 + (j0 + 2 * j1 + 4 * j2)] =
                                a[i0][j0] * b[i1][j1] * c[i2][j2];
                        }
                    }
                }
            }
        }
    }
    out
}

fn scaled(entries: &[f64], factor: f64) -> Vec<f64> {
    entries.iter().map(|&v| v * factor).collect()
}

fn sum2(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}

fn assert_matrix_close(
    m: &LocalMatrix<f64>,
    expected: &[f64],
    rows: usize,
    cols: usize,
    label: &str,
) {
    assert_eq!(m.rows(), rows, "{label}: row count");
    assert_eq!(m.cols(), cols, "{label}: column count");
    for i in 0..rows {
        for j in 0..cols {
            let actual = m.get(i, j).unwrap();
            let want = expected[i * cols + j];
            assert!(
                (actual - want).abs() <= TOL,
                "{label}: entry ({i},{j}) expected {want}, got {actual}"
            );
        }
    }
}

/// `CellGeometry` with local vertex `local` at `corner(local_vertex_upper(local))`,
/// i.e. in the canonical deal.II local order.
fn cell_from_corners<const DIM: usize, T>(
    corner: impl Fn([bool; DIM]) -> Point<DIM, T>,
) -> CellGeometry<DIM, DIM, T> {
    let n = 1usize << DIM;
    CellGeometry {
        cell_index: 0,
        vertex_ids: (0..n).collect(),
        vertices: (0..n)
            .map(|local| corner(local_vertex_upper::<DIM>(local)))
            .collect(),
    }
}

fn unit_square() -> CellGeometry<2> {
    cell_from_corners(|upper: [bool; 2]| {
        Point([
            if upper[0] { 1.0 } else { 0.0 },
            if upper[1] { 1.0 } else { 0.0 },
        ])
    })
}

/// Axis-aligned affine rectangle `[0, hx] x [0, hy]`.
fn affine_quad(hx: f64, hy: f64) -> CellGeometry<2> {
    cell_from_corners(|upper: [bool; 2]| {
        Point([
            if upper[0] { hx } else { 0.0 },
            if upper[1] { hy } else { 0.0 },
        ])
    })
}

/// Non-affine quad with shoelace area `2.25`.
fn distorted_quad() -> CellGeometry<2> {
    cell_from_corners(|upper: [bool; 2]| match upper {
        [false, false] => Point([0.0, 0.0]),
        [true, false] => Point([2.0, 0.0]),
        [false, true] => Point([0.2, 1.0]),
        [true, true] => Point([1.8, 1.5]),
    })
}

fn unit_cube() -> CellGeometry<3> {
    cell_from_corners(|upper: [bool; 3]| {
        Point([
            if upper[0] { 1.0 } else { 0.0 },
            if upper[1] { 1.0 } else { 0.0 },
            if upper[2] { 1.0 } else { 0.0 },
        ])
    })
}

fn evaluate<'a, const DIM: usize>(
    mapping: &'a MappingQ1<DIM>,
    fe: &'a dyn FiniteElement<DIM>,
    quadrature: &'a Quadrature<DIM>,
    cell: &CellGeometry<DIM>,
    flags: UpdateFlags,
) -> FEValues<'a, DIM, DIM, f64> {
    let mut fe_values = FEValues::new(mapping, fe, quadrature, flags).unwrap();
    fe_values.reinit(cell).unwrap();
    fe_values
}

fn evaluate_face<'a, const DIM: usize>(
    mapping: &'a MappingQ1<DIM>,
    fe: &'a dyn FiniteElement<DIM>,
    quadrature: &'a FaceQuadrature<DIM>,
    cell: &CellGeometry<DIM>,
    local_face: usize,
) -> FEFaceValues<'a, DIM, DIM, f64> {
    let mut fe_values = FEFaceValues::new(
        mapping,
        fe,
        quadrature,
        UpdateFlags::VALUES | UpdateFlags::JXW | UpdateFlags::NORMALS,
    )
    .unwrap();
    fe_values.reinit(cell, local_face).unwrap();
    fe_values
}

// ---------------------------------------------------------------------------
// LocalMatrix container
// ---------------------------------------------------------------------------

#[test]
fn local_matrix_container_roundtrips_and_rejects_invalid_shapes() {
    let mut m = LocalMatrix::<f64>::zero(2, 3);
    assert_eq!((m.rows(), m.cols()), (2, 3));
    assert!(!m.is_square());
    m.set(0, 1, 2.0).unwrap();
    m.add(0, 1, 0.5).unwrap();
    m.set(1, 2, -1.0).unwrap();
    assert_eq!(m.get(0, 1).unwrap(), 2.5);
    assert_eq!(m.get(1, 2).unwrap(), -1.0);
    assert_eq!(m.get(1, 1).unwrap(), 0.0);
    assert!(m.set(2, 0, 1.0).is_err());
    assert!(m.add(0, 3, 1.0).is_err());
    assert!(m.get(0, 3).is_err());
    assert!(LocalMatrix::<f64>::from_row_major(2, 2, vec![1.0, 2.0, 3.0]).is_err());
    assert!(m.matvec(&[1.0, 2.0]).is_err());
    assert!(m.quadratic_form(&[1.0, 2.0]).is_err());

    let identity = LocalMatrix::<f64>::from_row_major(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    assert!(identity.is_square());
    assert!(identity.is_symmetric(0.0));
    assert!(identity.is_positive_definite());
    assert_eq!(identity.matvec(&[3.0, -2.0]).unwrap(), vec![3.0, -2.0]);
    assert_eq!(identity.quadratic_form(&[3.0, -2.0]).unwrap(), 13.0);
    assert_eq!(
        identity.transpose().into_row_major(),
        vec![1.0, 0.0, 0.0, 1.0]
    );

    let indefinite = LocalMatrix::<f64>::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 1.0]).unwrap();
    assert!(!indefinite.is_positive_definite());
    assert!(indefinite.is_symmetric(0.0));

    let mut scaled_m = LocalMatrix::<f64>::from_row_major(1, 2, vec![1.0, -2.0]).unwrap();
    scaled_m.scale(2.5);
    assert_eq!(scaled_m.as_slice(), &[2.5, -5.0]);

    // Indexing is unchecked and mirrors `Vec`: valid indices read and write.
    let mut indexed = LocalMatrix::<f64>::zero(1, 2);
    indexed[(0, 1)] += 4.0;
    assert_eq!(indexed[(0, 1)], 4.0);
}

#[test]
#[should_panic(expected = "LocalMatrix index")]
fn local_matrix_indexing_panics_out_of_bounds() {
    let m = LocalMatrix::<f64>::zero(1, 1);
    let _ = m[(1, 0)];
}

// ---------------------------------------------------------------------------
// Mass
// ---------------------------------------------------------------------------

#[test]
fn mass_matrix_entries_sum_to_cell_measure() {
    let mapping = MappingQ1::<2>::new();
    let quadrature = Quadrature::<2>::gauss_legendre(4).unwrap();

    // Scalar Q2 on a non-affine quad: sum_{i,j} M_ij = ∫ (Σ φ_i)² = area.
    let q2 = FeQ::<2>::new(2).unwrap();
    let cell = distorted_quad();
    let fe_values = evaluate(&mapping, &q2, &quadrature, &cell, UpdateFlags::ALL);
    let mass = MassIntegrator::cell_matrix(&fe_values).unwrap();
    let total: f64 = mass.as_slice().iter().sum();
    assert_close(total, 2.25, "scalar Q2 mass sum");

    // Vector-valued (Q2)² on the unit square: one partition of unity per
    // component, so the total is DIM * |cell|.
    let vector = FESystem::<2>::vector_q(2).unwrap();
    let square = unit_square();
    let fe_values = evaluate(&mapping, &vector, &quadrature, &square, UpdateFlags::ALL);
    let mass = MassIntegrator::cell_matrix(&fe_values).unwrap();
    let total: f64 = mass.as_slice().iter().sum();
    assert_close(total, 2.0, "vector Q2 mass sum");

    // DGQ0: the single entry is exactly the cell measure.
    let dg0 = FeDgq::<2>::new(0).unwrap();
    let fe_values = evaluate(&mapping, &dg0, &quadrature, &cell, UpdateFlags::ALL);
    let mass = MassIntegrator::cell_matrix(&fe_values).unwrap();
    assert_close(mass.get(0, 0).unwrap(), 2.25, "DGQ0 mass entry");
}

#[test]
fn mass_matrix_matches_hand_computed_q1_in_2d_and_3d() {
    let mapping = MappingQ1::<2>::new();
    let q1 = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let cell = affine_quad(2.0, 3.0);
    let fe_values = evaluate(&mapping, &q1, &quadrature, &cell, UpdateFlags::ALL);
    let mass = MassIntegrator::cell_matrix(&fe_values).unwrap();
    assert_matrix_close(&mass, &scaled(&kron2(&M1, &M1), 6.0), 4, 4, "2D Q1 mass");

    let mapping = MappingQ1::<3>::new();
    let q1 = FeQ::<3>::new(1).unwrap();
    let quadrature = Quadrature::<3>::gauss_legendre(2).unwrap();
    let cell = unit_cube();
    let fe_values = evaluate(&mapping, &q1, &quadrature, &cell, UpdateFlags::ALL);
    let mass = MassIntegrator::cell_matrix(&fe_values).unwrap();
    assert_matrix_close(&mass, &kron3(&M1, &M1, &M1), 8, 8, "3D Q1 mass");
}

// ---------------------------------------------------------------------------
// Diffusion
// ---------------------------------------------------------------------------

#[test]
fn diffusion_matrix_matches_hand_computed_q1_in_2d_and_3d() {
    let mapping = MappingQ1::<2>::new();
    let q1 = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let cell = affine_quad(2.0, 3.0);
    let fe_values = evaluate(&mapping, &q1, &quadrature, &cell, UpdateFlags::ALL);
    let stiffness = DiffusionIntegrator::cell_matrix(&fe_values).unwrap();
    let expected = sum2(
        &scaled(&kron2(&K1, &M1), 1.5),       // hy / hx
        &scaled(&kron2(&M1, &K1), 2.0 / 3.0), // hx / hy
    );
    assert_matrix_close(&stiffness, &expected, 4, 4, "2D Q1 diffusion");

    let mapping = MappingQ1::<3>::new();
    let q1 = FeQ::<3>::new(1).unwrap();
    let quadrature = Quadrature::<3>::gauss_legendre(2).unwrap();
    let cell = unit_cube();
    let fe_values = evaluate(&mapping, &q1, &quadrature, &cell, UpdateFlags::ALL);
    let stiffness = DiffusionIntegrator::cell_matrix(&fe_values).unwrap();
    let expected = sum2(
        &sum2(&kron3(&K1, &M1, &M1), &kron3(&M1, &K1, &M1)),
        &kron3(&M1, &M1, &K1),
    );
    assert_matrix_close(&stiffness, &expected, 8, 8, "3D Q1 diffusion");
}

#[test]
fn diffusion_annihilates_constants_and_linear_field_matches_boundary_flux() {
    let mapping = MappingQ1::<2>::new();
    let q2 = FeQ::<2>::new(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let face_quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let cell = unit_square();
    let fe_values = evaluate(&mapping, &q2, &quadrature, &cell, UpdateFlags::ALL);
    let stiffness = DiffusionIntegrator::cell_matrix(&fe_values).unwrap();
    let n_dofs = q2.n_dofs_per_cell();

    // Constants are annihilated exactly.
    for i in 0..n_dofs {
        let row_sum: f64 = (0..n_dofs).map(|j| stiffness.get(i, j).unwrap()).sum();
        assert!(row_sum.abs() <= TOL, "constant row {i}: {row_sum}");
    }

    // For u(x, y) = 2x - y the residual equals the boundary flux
    // ∮ φ_i (∇u · n) ds by Green's identity.
    let slope = Tensor1([2.0, -1.0]);
    let nodal: Vec<f64> = q2
        .support_points()
        .iter()
        .map(|p| slope.dot(Tensor1(p.0)))
        .collect();
    let mut boundary_flux = vec![0.0; n_dofs];
    for local_face in 0..4 {
        let face_values = evaluate_face(&mapping, &q2, &face_quadrature, &cell, local_face);
        for q in 0..face_values.n_quadrature_points() {
            let normal = face_values.normal(q);
            let normal_derivative = slope.dot(normal);
            for i in 0..n_dofs {
                boundary_flux[i] +=
                    face_values.shape_value(i, q) * normal_derivative * face_values.jxw(q);
            }
        }
    }
    for i in 0..n_dofs {
        let residual: f64 = (0..n_dofs)
            .map(|j| stiffness.get(i, j).unwrap() * nodal[j])
            .sum();
        assert!(
            (residual - boundary_flux[i]).abs() <= 1e-11,
            "row {i}: residual {residual} vs boundary flux {}",
            boundary_flux[i]
        );
    }

    // Interior (cell-owned) shape functions vanish on the boundary, so both
    // the residual and the flux must be zero there: the linear field is
    // annihilated in the interior.
    let mut saw_interior = false;
    for i in 0..n_dofs {
        if let DofEntity::Cell(_) = q2.dof_entity(i) {
            saw_interior = true;
            assert!(boundary_flux[i].abs() <= 1e-12, "interior flux {i}");
            let residual: f64 = (0..n_dofs)
                .map(|j| stiffness.get(i, j).unwrap() * nodal[j])
                .sum();
            assert!(residual.abs() <= 1e-11, "interior residual {i}: {residual}");
        }
    }
    assert!(saw_interior, "Q2 on a quad must have a cell-interior DoF");
}

// ---------------------------------------------------------------------------
// Advection
// ---------------------------------------------------------------------------

#[test]
fn advection_matrix_matches_hand_computed_q1_in_2d() {
    let mapping = MappingQ1::<2>::new();
    let q1 = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let cell = affine_quad(2.0, 3.0);
    let fe_values = evaluate(&mapping, &q1, &quadrature, &cell, UpdateFlags::ALL);

    let velocity = Tensor1([1.5, -0.5]);
    let advection = AdvectionIntegrator::cell_matrix(&fe_values, &[velocity]).unwrap();
    let expected = sum2(
        &scaled(&kron2(&A1, &M1), 3.0 * 1.5),  // hy * wx
        &scaled(&kron2(&M1, &A1), 2.0 * -0.5), // hx * wy
    );
    assert_matrix_close(&advection, &expected, 4, 4, "2D Q1 advection");

    // A quadrature-point velocity array with the same constant values gives
    // the identical matrix.
    let per_point = vec![velocity; quadrature.len()];
    let advection_at_points = AdvectionIntegrator::cell_matrix(&fe_values, &per_point).unwrap();
    assert_eq!(advection, advection_at_points);
}

#[test]
fn advection_plus_transpose_equals_boundary_flux_in_2d_and_3d() {
    // For constant w and any test/trial pair:
    //   M(i,j) + M(j,i) = ∫ w·∇(φ_i φ_j) = ∮ φ_i φ_j (w·n) ds.
    // This is the exact skew-symmetry statement on a single cell (the boundary
    // term does not vanish without boundary conditions).
    fn check<const DIM: usize>(
        cell: &CellGeometry<DIM>,
        velocity: Tensor1<DIM>,
        quadrature_order: usize,
    ) {
        let mapping = MappingQ1::<DIM>::new();
        let q2 = FeQ::<DIM>::new(2).unwrap();
        let quadrature = Quadrature::<DIM>::gauss_legendre(quadrature_order).unwrap();
        let face_quadrature = FaceQuadrature::<DIM>::gauss_legendre(quadrature_order).unwrap();
        let fe_values = evaluate(&mapping, &q2, &quadrature, cell, UpdateFlags::ALL);
        let advection = AdvectionIntegrator::cell_matrix(&fe_values, &[velocity]).unwrap();
        let n_dofs = q2.n_dofs_per_cell();

        let mut boundary = LocalMatrix::<f64>::zero(n_dofs, n_dofs);
        for local_face in 0..2 * DIM {
            let face_values = evaluate_face(&mapping, &q2, &face_quadrature, cell, local_face);
            for q in 0..face_values.n_quadrature_points() {
                let normal_velocity = velocity.dot(face_values.normal(q));
                for i in 0..n_dofs {
                    let value_i = face_values.shape_value(i, q);
                    for j in 0..n_dofs {
                        boundary[(i, j)] += value_i
                            * face_values.shape_value(j, q)
                            * normal_velocity
                            * face_values.jxw(q);
                    }
                }
            }
        }

        for i in 0..n_dofs {
            for j in 0..n_dofs {
                let pair = advection.get(i, j).unwrap() + advection.get(j, i).unwrap();
                let flux = boundary.get(i, j).unwrap();
                assert!(
                    (pair - flux).abs() <= 1e-11,
                    "{DIM}D pair ({i},{j}): {} vs boundary {}",
                    pair,
                    flux
                );
            }
        }
    }

    check(&distorted_quad(), Tensor1([0.7, -1.3]), 4);
    check(&unit_cube(), Tensor1([0.4, 0.9, -0.2]), 3);
}

#[test]
fn vector_valued_mass_and_diffusion_are_component_wise() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::vector_q(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let cell = unit_square();
    let fe_values = evaluate(&mapping, &fe, &quadrature, &cell, UpdateFlags::ALL);
    let mass = MassIntegrator::cell_matrix(&fe_values).unwrap();
    let stiffness = DiffusionIntegrator::cell_matrix(&fe_values).unwrap();
    let scalar_mass = kron2(&M1, &M1);
    let scalar_stiffness = sum2(&kron2(&K1, &M1), &kron2(&M1, &K1));

    // (Q1)² orders DoFs by component copy: 0..4 is component 0, 4..8 is
    // component 1. Both forms are component-wise, hence block diagonal.
    for i in 0..8 {
        for j in 0..8 {
            let same_component = i / 4 == j / 4;
            let base = (i % 4) * 4 + j % 4;
            let expected_mass = if same_component {
                scalar_mass[base]
            } else {
                0.0
            };
            let expected_stiffness = if same_component {
                scalar_stiffness[base]
            } else {
                0.0
            };
            assert!(
                (mass.get(i, j).unwrap() - expected_mass).abs() <= TOL,
                "vector mass ({i},{j})"
            );
            assert!(
                (stiffness.get(i, j).unwrap() - expected_stiffness).abs() <= TOL,
                "vector diffusion ({i},{j})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Divergence and the divergence theorem
// ---------------------------------------------------------------------------

#[test]
fn divergence_theorem_matches_boundary_flux_through_face_values() {
    let mapping = MappingQ1::<2>::new();
    let vector_q1 = FESystem::<2>::vector_q(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let face_quadrature = FaceQuadrature::<2>::gauss_legendre(2).unwrap();
    let cell = unit_square();
    let fe_values = evaluate(&mapping, &vector_q1, &quadrature, &cell, UpdateFlags::ALL);
    let divergence = DivergenceIntegrator::cell_matrix(&fe_values, 0, 0).unwrap();
    let n_dofs = vector_q1.n_dofs_per_cell();

    // u(x, y) = (x, y): exactly representable by Q1 and div u = 2.
    let nodal: Vec<f64> = (0..n_dofs)
        .map(|i| {
            let component = vector_q1.component_of_dof(i);
            vector_q1.support_points()[i].0[component]
        })
        .collect();

    // ∫ div u = Σ_j u_j Σ_i D(i, j), because Σ_i φ_i[0] = 1.
    let mut cell_integral = 0.0;
    for j in 0..n_dofs {
        let column_sum: f64 = (0..n_dofs).map(|i| divergence.get(i, j).unwrap()).sum();
        cell_integral += nodal[j] * column_sum;
    }
    assert_close(cell_integral, 2.0, "integral of div u");

    // ∮ u · n ds over the four faces of the unit square.
    let mut flux = 0.0;
    for local_face in 0..4 {
        let face_values = evaluate_face(&mapping, &vector_q1, &face_quadrature, &cell, local_face);
        let view = face_values.vector(0).unwrap();
        for q in 0..face_values.n_quadrature_points() {
            let mut u = Tensor1::<2>::zero();
            for (j, &value) in nodal.iter().enumerate() {
                u = u + view.value(j, q).scale(value);
            }
            flux += u.dot(face_values.normal(q)) * face_values.jxw(q);
        }
    }
    assert_close(flux, 2.0, "boundary flux");

    // A constant field has zero divergence and zero flux.
    let constant = Tensor1([1.0, 0.0]);
    let nodal: Vec<f64> = (0..n_dofs)
        .map(|i| constant.0[vector_q1.component_of_dof(i)])
        .collect();
    let mut integral = 0.0;
    for j in 0..n_dofs {
        let column_sum: f64 = (0..n_dofs).map(|i| divergence.get(i, j).unwrap()).sum();
        integral += nodal[j] * column_sum;
    }
    assert!(
        integral.abs() <= TOL,
        "constant divergence integral: {integral}"
    );
}

// ---------------------------------------------------------------------------
// Stokes blocks
// ---------------------------------------------------------------------------

fn check_stokes_blocks<const DIM: usize>(cell: &CellGeometry<DIM>, expected_pressure_mass: &[f64]) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::taylor_hood(2).unwrap();
    let quadrature = Quadrature::<DIM>::gauss_legendre(3).unwrap();
    let blocks = StokesIntegrator::cell_blocks(&mapping, &fe, &quadrature, cell).unwrap();

    let n_velocity = DIM * 3usize.pow(DIM as u32);
    let n_pressure = 2usize.pow(DIM as u32);
    assert_eq!(blocks.n_velocity_dofs(), n_velocity);
    assert_eq!(blocks.n_pressure_dofs(), n_pressure);
    assert_eq!(blocks.velocity_laplacian.rows(), n_velocity);
    assert_eq!(blocks.divergence.rows(), n_pressure);
    assert_eq!(blocks.divergence.cols(), n_velocity);
    assert_eq!(blocks.divergence_transpose.rows(), n_velocity);
    assert_eq!(blocks.pressure_mass.rows(), n_pressure);

    // Velocity Laplacian: symmetric with zero row sums (constants in its kernel).
    assert!(
        blocks.velocity_laplacian.is_symmetric(1e-12),
        "{DIM}D A symmetric"
    );
    for i in 0..n_velocity {
        let row_sum: f64 = (0..n_velocity)
            .map(|j| blocks.velocity_laplacian.get(i, j).unwrap())
            .sum();
        assert!(row_sum.abs() <= 1e-11, "{DIM}D A row {i} sum {row_sum}");
    }

    // B^T is exactly the transpose of B.
    assert_eq!(blocks.divergence_transpose, blocks.divergence.transpose());

    // Pressure mass is SPD and equals the hand-computed Q1 mass matrix.
    assert!(
        blocks.pressure_mass.is_positive_definite(),
        "{DIM}D M_p SPD"
    );
    assert_matrix_close(
        &blocks.pressure_mass,
        expected_pressure_mass,
        n_pressure,
        n_pressure,
        &format!("{DIM}D pressure mass"),
    );

    // B applied to the linear velocity u(x) = x yields ∫ q div(x) = DIM * ∫ q.
    let velocity_values: Vec<f64> = (0..n_velocity)
        .map(|i| {
            let component = fe.component_of_dof(i);
            fe.support_points()[i].0[component]
        })
        .collect();
    let expected = DIM as f64 / n_pressure as f64;
    for k in 0..n_pressure {
        let value: f64 = (0..n_velocity)
            .map(|j| blocks.divergence.get(k, j).unwrap() * velocity_values[j])
            .sum();
        assert!(
            (value - expected).abs() <= 1e-11,
            "{DIM}D (B u)_k at {k}: expected {expected}, got {value}"
        );
    }

    // Saddle-point operator [A, -B^T; B, 0].
    let saddle = blocks.saddle_point_matrix();
    assert_eq!(saddle.rows(), n_velocity + n_pressure);
    assert_eq!(saddle.cols(), n_velocity + n_pressure);
    for i in 0..n_velocity {
        for j in 0..n_velocity {
            assert_eq!(
                saddle.get(i, j).unwrap(),
                blocks.velocity_laplacian.get(i, j).unwrap()
            );
        }
    }
    for k in 0..n_pressure {
        for j in 0..n_velocity {
            assert_eq!(
                saddle.get(n_velocity + k, j).unwrap(),
                blocks.divergence.get(k, j).unwrap()
            );
            assert_eq!(
                saddle.get(j, n_velocity + k).unwrap(),
                -blocks.divergence.get(k, j).unwrap()
            );
        }
        for l in 0..n_pressure {
            assert_eq!(saddle.get(n_velocity + k, n_velocity + l).unwrap(), 0.0);
        }
    }
}

#[test]
fn stokes_blocks_2d_have_expected_structure() {
    check_stokes_blocks(&unit_square(), &kron2(&M1, &M1));
}

#[test]
fn stokes_blocks_3d_have_expected_structure() {
    check_stokes_blocks(&unit_cube(), &kron3(&M1, &M1, &M1));
}

// ---------------------------------------------------------------------------
// Generic scalar and embedded cells
// ---------------------------------------------------------------------------

#[test]
fn mass_matrix_supports_f32_and_embedded_cells() {
    // f32 tensor-product Q1 mass on the unit square sums to the measure.
    let mapping = MappingQ1::<2, 2, f32>::new();
    let q1 = FeQ::<2, f32>::new(1).unwrap();
    let quadrature = Quadrature::<2, f32>::gauss_legendre(2).unwrap();
    let cell = cell_from_corners::<2, f32>(|upper: [bool; 2]| {
        Point([
            if upper[0] { 1.0 } else { 0.0 },
            if upper[1] { 1.0 } else { 0.0 },
        ])
    });
    let mut fe_values = FEValues::new(&mapping, &q1, &quadrature, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();
    let mass = MassIntegrator::cell_matrix(&fe_values).unwrap();
    let total: f32 = mass.as_slice().iter().sum();
    assert!((total - 1.0).abs() <= 1e-6, "f32 mass sum {total}");

    // 1D line of length 5 embedded in 2D: JxW uses sqrt(det(J^T J)).
    let mapping = MappingQ1::<1, 2>::new();
    let q1 = FeQ::<1>::new(1).unwrap();
    let quadrature = Quadrature::<1>::gauss_legendre(2).unwrap();
    let cell = CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1],
        vertices: vec![Point([0.0, 0.0]), Point([3.0, 4.0])],
    };
    let mut fe_values = FEValues::new(
        &mapping,
        &q1,
        &quadrature,
        UpdateFlags::VALUES | UpdateFlags::JXW,
    )
    .unwrap();
    fe_values.reinit(&cell).unwrap();
    let mass = MassIntegrator::cell_matrix(&fe_values).unwrap();
    let total: f64 = mass.as_slice().iter().sum();
    assert_close(total, 5.0, "embedded line mass sum");

    // Gradients are undefined on embedded cells, so the gradient-based forms
    // reject them while mass stays available.
    assert!(DiffusionIntegrator::cell_matrix(&fe_values).is_err());
    assert!(DivergenceIntegrator::cell_matrix(&fe_values, 0, 0).is_err());
    assert!(AdvectionIntegrator::cell_matrix(&fe_values, &[Tensor1([1.0])]).is_err());
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[test]
fn invalid_kernel_inputs_return_errors() {
    let mapping = MappingQ1::<2>::new();
    let scalar = FeQ::<2>::new(1).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let cell = unit_square();
    let fe_values = evaluate(&mapping, &scalar, &quadrature, &cell, UpdateFlags::ALL);

    // Advection needs exactly one velocity or one per quadrature point.
    assert!(AdvectionIntegrator::cell_matrix(&fe_values, &[]).is_err());
    let too_many = vec![Tensor1([1.0, 0.0]); quadrature.len() + 1];
    assert!(AdvectionIntegrator::cell_matrix(&fe_values, &too_many).is_err());
    let valid = vec![Tensor1([1.0, 0.0]); quadrature.len()];
    assert!(AdvectionIntegrator::cell_matrix(&fe_values, &valid).is_ok());

    // Divergence component ranges must lie inside the element. A scalar Q1
    // element has one component, so a DIM-component vector block is invalid
    // in 2D, as is a scalar component past the end.
    assert!(DivergenceIntegrator::cell_matrix(&fe_values, 0, 0).is_err());
    assert!(DivergenceIntegrator::cell_matrix(&fe_values, 0, 1).is_err());
    assert!(DivergenceIntegrator::cell_matrix(&fe_values, 1, 0).is_err());

    let vector = FESystem::<2>::vector_q(1).unwrap();
    let vector_values = evaluate(&mapping, &vector, &quadrature, &cell, UpdateFlags::ALL);
    assert!(DivergenceIntegrator::cell_matrix(&vector_values, 0, 0).is_ok());
    assert!(DivergenceIntegrator::cell_matrix(&vector_values, 0, 2).is_err());
}

#[test]
fn invalid_stokes_elements_return_errors() {
    let mapping = MappingQ1::<2>::new();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let cell = unit_square();

    // Not a two-block system.
    let vector_only = FESystem::<2>::vector_q(1).unwrap();
    assert!(StokesIntegrator::cell_blocks(&mapping, &vector_only, &quadrature, &cell).is_err());

    // Block multiplicities must match (velocity^DIM, pressure).
    let two_scalars = FESystem::<2>::new(vec![
        (Box::new(FeQ::<2>::new(1).unwrap()), 1),
        (Box::new(FeQ::<2>::new(1).unwrap()), 1),
    ])
    .unwrap();
    assert!(StokesIntegrator::cell_blocks(&mapping, &two_scalars, &quadrature, &cell).is_err());

    // Stokes gradients require a square Jacobian.
    let embedded_mapping = MappingQ1::<2, 3>::new();
    let embedded_cell = CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 0.0]),
            Point([1.0, 1.0, 0.0]),
        ],
    };
    let taylor_hood = FESystem::<2>::taylor_hood(2).unwrap();
    assert!(
        StokesIntegrator::cell_blocks(&embedded_mapping, &taylor_hood, &quadrature, &embedded_cell)
            .is_err()
    );

    // A valid Taylor-Hood system succeeds.
    assert!(StokesIntegrator::cell_blocks(&mapping, &taylor_hood, &quadrature, &cell).is_ok());
}
