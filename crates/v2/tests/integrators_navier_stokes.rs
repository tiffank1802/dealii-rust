//! Integration kernels for incompressible flow: Navier-Stokes convection with
//! its Newton linearization, Oseen pressure blocks, and discontinuous
//! Galerkin face terms (SIPG diffusion and upwind/Rusanov advection).
//!
//! These tests describe the public `v2::integrators` contract before the
//! implementation exists (TDD red phase). They cover:
//!
//! - consistency of the convective residual for constant velocity fields;
//! - the Newton tangent against central finite differences in 2D and 3D;
//! - hand-computed Oseen blocks on an affine 2D rectangle;
//! - SIPG consistency for linear fields, symmetry, and penalty positivity;
//! - upwind flux conservation, constant-field exactness, and Rusanov
//!   dissipation;
//! - invalid-input error paths.

// Index loops mirror the (row, column) notation of the hand-computed
// reference matrices in these tests.
#![allow(clippy::needless_range_loop)]

use dealii_rust_v2::base::{Point, Quadrature, Tensor1};
use dealii_rust_v2::fe::{FESystem, FeDgq, FeQ, FiniteElement};
use dealii_rust_v2::fe_values::{FEFaceValues, FEValues, FaceQuadrature, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, local_vertex_upper};
use dealii_rust_v2::integrators::{
    AdvectionIntegrator, InteriorPenaltyIntegrator, LocalMatrix, NavierStokesIntegrator,
    OseenIntegrator, UpwindIntegrator,
};
use dealii_rust_v2::mapping::{Mapping, MappingQ1};

const TOL: f64 = 1e-12;

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{label}: expected {expected}, got {actual}"
    );
}

/// Hand-computed 1D Q1 mass matrix on `[0, 1]`.
const M1: [[f64; 2]; 2] = [[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]];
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

/// Two unit squares sharing the face `x = 1`. The returned face indices are
/// `(left, right) = (1, 0)` in the canonical `2 * axis + side` numbering.
fn two_unit_squares() -> (CellGeometry<2>, CellGeometry<2>, usize, usize) {
    let left = unit_square();
    let right = CellGeometry {
        cell_index: 1,
        vertex_ids: vec![1, 4, 2, 5],
        vertices: vec![
            Point([1.0, 0.0]),
            Point([2.0, 0.0]),
            Point([1.0, 1.0]),
            Point([2.0, 1.0]),
        ],
    };
    (left, right, 1, 0)
}

fn evaluate<'a, const DIM: usize>(
    mapping: &'a MappingQ1<DIM>,
    fe: &'a dyn FiniteElement<DIM>,
    quadrature: &'a Quadrature<DIM>,
    cell: &CellGeometry<DIM>,
) -> FEValues<'a, DIM, DIM, f64> {
    let mut fe_values = FEValues::new(mapping, fe, quadrature, UpdateFlags::ALL).unwrap();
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
        UpdateFlags::VALUES | UpdateFlags::GRADIENTS | UpdateFlags::JXW | UpdateFlags::NORMALS,
    )
    .unwrap();
    fe_values.reinit(cell, local_face).unwrap();
    fe_values
}

/// Deterministic pseudo-random values in `[-1, 1]` (64-bit LCG).
fn pseudo_random(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            2.0 * unit - 1.0
        })
        .collect()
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
                (actual - want).abs() <= 1e-11,
                "{label}: entry ({i},{j}) expected {want}, got {actual}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Navier-Stokes convection residual and Newton tangent
// ---------------------------------------------------------------------------

fn check_newton_tangent<const DIM: usize>(cell: &CellGeometry<DIM>) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::vector_q(2).unwrap();
    let quadrature = Quadrature::<DIM>::gauss_legendre(3).unwrap();
    let fe_values = evaluate(&mapping, &fe, &quadrature, cell);
    let n = fe_values.dofs_per_cell();

    let u = pseudo_random(n, 42 + DIM as u64);
    let direction = pseudo_random(n, 7 + 3 * DIM as u64);
    let tangent = NavierStokesIntegrator::convection_tangent(&fe_values, &u).unwrap();

    let eps = 1e-6;
    let plus: Vec<f64> = u
        .iter()
        .zip(&direction)
        .map(|(&value, &delta)| value + eps * delta)
        .collect();
    let minus: Vec<f64> = u
        .iter()
        .zip(&direction)
        .map(|(&value, &delta)| value - eps * delta)
        .collect();
    let residual_plus = NavierStokesIntegrator::convection_residual(&fe_values, &plus).unwrap();
    let residual_minus = NavierStokesIntegrator::convection_residual(&fe_values, &minus).unwrap();
    let directional = tangent.matvec(&direction).unwrap();

    for i in 0..n {
        let finite_difference = (residual_plus[i] - residual_minus[i]) / (2.0 * eps);
        assert!(
            (finite_difference - directional[i]).abs() <= 1e-6,
            "{DIM}D tangent entry {i}: finite difference {finite_difference}, tangent {}",
            directional[i]
        );
    }
}

#[test]
fn newton_tangent_matches_finite_differences_2d() {
    check_newton_tangent(&distorted_quad());
    check_newton_tangent(&unit_square());
}

#[test]
fn newton_tangent_matches_finite_differences_3d() {
    check_newton_tangent(&unit_cube());
}

#[test]
fn convection_of_constant_field_vanishes() {
    fn check<const DIM: usize>(cell: &CellGeometry<DIM>) {
        let mapping = MappingQ1::<DIM>::new();
        let fe = FESystem::<DIM>::vector_q(2).unwrap();
        let quadrature = Quadrature::<DIM>::gauss_legendre(3).unwrap();
        let fe_values = evaluate(&mapping, &fe, &quadrature, cell);
        let n = fe_values.dofs_per_cell();

        // A constant field is exactly representable: u_h = c, so grad u_h = 0.
        let constant = Tensor1::<DIM>::new([1.0; DIM]);
        let values: Vec<f64> = (0..n).map(|i| constant.0[fe.component_of_dof(i)]).collect();
        let residual = NavierStokesIntegrator::convection_residual(&fe_values, &values).unwrap();
        for (i, &value) in residual.iter().enumerate() {
            assert!(
                value.abs() <= 1e-11,
                "{DIM}D constant-field residual {i}: {value}"
            );
        }
    }
    check(&unit_square());
    check(&unit_cube());
}

#[test]
fn newton_tangent_splits_into_trial_and_test_parts() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::vector_q(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let cell = distorted_quad();
    let fe_values = evaluate(&mapping, &fe, &quadrature, &cell);
    let n = fe_values.dofs_per_cell();
    let n_q = fe_values.n_quadrature_points();

    let u = pseudo_random(n, 11);
    let full = NavierStokesIntegrator::convection_tangent(&fe_values, &u).unwrap();

    // The advecting field u_h at every quadrature point.
    let view = fe_values.vector(0);
    let velocity: Vec<Tensor1<2>> = (0..n_q)
        .map(|q| {
            let mut value = Tensor1::<2>::zero();
            for (k, &coefficient) in u.iter().enumerate() {
                value = value + view.value(k, q) * coefficient;
            }
            value
        })
        .collect();
    let trial = NavierStokesIntegrator::convection_tangent_trial(&fe_values, &velocity).unwrap();
    let test = NavierStokesIntegrator::convection_tangent_test(&fe_values, &u).unwrap();

    for i in 0..n {
        for j in 0..n {
            assert_close(
                full.get(i, j).unwrap(),
                trial.get(i, j).unwrap() + test.get(i, j).unwrap(),
                &format!("tangent split ({i},{j})"),
            );
        }
    }

    // The trial part is the existing advection matrix for the same field.
    let advection = AdvectionIntegrator::cell_matrix(&fe_values, &velocity).unwrap();
    assert_eq!(trial, advection);
}

// ---------------------------------------------------------------------------
// Oseen blocks on an affine 2D cell
// ---------------------------------------------------------------------------

#[test]
fn oseen_blocks_match_hand_computed_integrals_on_affine_2d_cell() {
    let hx = 2.0;
    let hy = 3.0;
    let mapping = MappingQ1::<2>::new();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let cell = affine_quad(hx, hy);
    let fe = FESystem::<2>::new(vec![
        (Box::new(FeQ::<2>::new(1).unwrap()), 2),
        (Box::new(FeQ::<2>::new(1).unwrap()), 1),
    ])
    .unwrap();
    let velocity = Tensor1([1.5, -0.5]);
    let blocks =
        OseenIntegrator::cell_blocks(&mapping, &fe, &quadrature, &cell, &[velocity]).unwrap();

    assert_eq!(blocks.n_velocity_dofs(), 8);
    assert_eq!(blocks.n_pressure_dofs(), 4);

    // Convection A(i,j) = int (w . grad phi_j) phi_i, component-wise:
    //   wx * hy * (A1 x M1) + wy * hx * (M1 x A1)
    let convection_x = kron2(&A1, &M1);
    let convection_y = kron2(&M1, &A1);
    let mut expected_convection = vec![0.0; 64];
    for i in 0..8 {
        for j in 0..8 {
            if i / 4 != j / 4 {
                continue;
            }
            let base = (i % 4) * 4 + j % 4;
            expected_convection[i * 8 + j] =
                velocity.0[0] * hy * convection_x[base] + velocity.0[1] * hx * convection_y[base];
        }
    }
    assert_matrix_close(
        &blocks.convection,
        &expected_convection,
        8,
        8,
        "Oseen convection",
    );

    // Pressure gradient G(i,k) = int grad p_k . v_i:
    //   component 0: hy * (A1 x M1), component 1: hx * (M1 x A1)
    let mut expected_gradient = vec![0.0; 32];
    for i in 0..8 {
        let (i0, i1) = (i % 2, (i / 2) % 2);
        for k in 0..4 {
            let (k0, k1) = (k % 2, k / 2);
            expected_gradient[i * 4 + k] = if i / 4 == 0 {
                hy * A1[i0][k0] * M1[i1][k1]
            } else {
                hx * M1[i0][k0] * A1[i1][k1]
            };
        }
    }
    assert_matrix_close(
        &blocks.pressure_gradient,
        &expected_gradient,
        8,
        4,
        "Oseen pressure gradient",
    );

    // Continuity B(k,i) = int q_k div v_i:
    //   component 0: hy * (A1 x M1), component 1: hx * (M1 x A1)
    let mut expected_continuity = vec![0.0; 32];
    for k in 0..4 {
        let (k0, k1) = (k % 2, k / 2);
        for i in 0..8 {
            let (i0, i1) = (i % 2, (i / 2) % 2);
            expected_continuity[k * 8 + i] = if i / 4 == 0 {
                hy * A1[k0][i0] * M1[k1][i1]
            } else {
                hx * M1[k0][i0] * A1[k1][i1]
            };
        }
    }
    assert_matrix_close(
        &blocks.continuity,
        &expected_continuity,
        4,
        8,
        "Oseen continuity",
    );
}

// ---------------------------------------------------------------------------
// SIPG face terms
// ---------------------------------------------------------------------------

#[test]
fn sipg_face_matrix_is_consistent_for_linear_fields() {
    let mapping = MappingQ1::<2>::new();
    let quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let fe = FeDgq::<2>::new(1).unwrap();
    let (left, right, left_face, right_face) = two_unit_squares();
    let fe1 = evaluate_face(&mapping, &fe, &quadrature, &left, left_face);
    let fe2 = evaluate_face(&mapping, &fe, &quadrature, &right, right_face);
    let blocks = InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, 4.0).unwrap();
    let n1 = fe1.dofs_per_cell();
    let n2 = fe2.dofs_per_cell();

    // Linear field u(x, y) = 1 + 2x - 3y, whose gradient (2, -3) is exact.
    let gradient = Tensor1([2.0, -3.0]);
    let u1: Vec<f64> = fe
        .support_points()
        .iter()
        .map(|&xi| {
            let x = mapping.transform_unit_to_real(&left, xi).unwrap();
            1.0 + gradient.dot(Tensor1(x.0))
        })
        .collect();
    let u2: Vec<f64> = fe
        .support_points()
        .iter()
        .map(|&xi| {
            let x = mapping.transform_unit_to_real(&right, xi).unwrap();
            1.0 + gradient.dot(Tensor1(x.0))
        })
        .collect();
    assert_eq!(u1.len(), n1);
    assert_eq!(u2.len(), n2);

    // Consistency: the face terms reproduce -int dn(u) v1 on side 1 and
    // +int dn(u) v2 on side 2.
    for i in 0..n1 {
        let mut expected = 0.0;
        for q in 0..fe1.n_quadrature_points() {
            expected -= gradient.dot(fe1.normal(q)) * fe1.shape_value(i, q) * fe1.jxw(q);
        }
        let mut actual = 0.0;
        for j in 0..n1 {
            actual += blocks.m11.get(i, j).unwrap() * u1[j];
        }
        for j in 0..n2 {
            actual += blocks.m12.get(i, j).unwrap() * u2[j];
        }
        assert!(
            (actual - expected).abs() <= 1e-11,
            "side 1 row {i}: {actual} vs {expected}"
        );
    }
    for i in 0..n2 {
        let mut expected = 0.0;
        for q in 0..fe2.n_quadrature_points() {
            expected += gradient.dot(fe1.normal(q)) * fe2.shape_value(i, q) * fe2.jxw(q);
        }
        let mut actual = 0.0;
        for j in 0..n1 {
            actual += blocks.m21.get(i, j).unwrap() * u1[j];
        }
        for j in 0..n2 {
            actual += blocks.m22.get(i, j).unwrap() * u2[j];
        }
        assert!(
            (actual - expected).abs() <= 1e-11,
            "side 2 row {i}: {actual} vs {expected}"
        );
    }
}

#[test]
fn sipg_face_matrix_is_symmetric() {
    let mapping = MappingQ1::<2>::new();
    let quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let fe = FeDgq::<2>::new(1).unwrap();
    let (left, right, left_face, right_face) = two_unit_squares();
    let fe1 = evaluate_face(&mapping, &fe, &quadrature, &left, left_face);
    let fe2 = evaluate_face(&mapping, &fe, &quadrature, &right, right_face);
    let blocks = InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, 4.0).unwrap();

    assert!(blocks.m11.is_symmetric(1e-12), "M11 symmetric");
    assert!(blocks.m22.is_symmetric(1e-12), "M22 symmetric");
    assert_eq!(blocks.m12, blocks.m21.transpose(), "M12 = M21^T");
}

#[test]
fn sipg_penalty_term_is_positive_definite() {
    let mapping = MappingQ1::<2>::new();
    let quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let fe = FeDgq::<2>::new(1).unwrap();
    let (left, right, left_face, right_face) = two_unit_squares();
    let fe1 = evaluate_face(&mapping, &fe, &quadrature, &left, left_face);
    let fe2 = evaluate_face(&mapping, &fe, &quadrature, &right, right_face);
    let low = InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, 3.5).unwrap();
    let high = InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, 4.5).unwrap();

    let n = fe1.dofs_per_cell();
    let x1 = pseudo_random(n, 5);
    let x2 = pseudo_random(n, 9);

    // The penalty matrix is the gamma-derivative of the blocks, i.e. the
    // outer product of the jump: P = int [u][v].
    let mut difference = 0.0;
    for i in 0..n {
        for j in 0..n {
            let d11 = high.m11.get(i, j).unwrap() - low.m11.get(i, j).unwrap();
            let d12 = high.m12.get(i, j).unwrap() - low.m12.get(i, j).unwrap();
            let d21 = high.m21.get(i, j).unwrap() - low.m21.get(i, j).unwrap();
            let d22 = high.m22.get(i, j).unwrap() - low.m22.get(i, j).unwrap();
            difference += x1[i] * d11 * x1[j]
                + x1[i] * d12 * x2[j]
                + x2[i] * d21 * x1[j]
                + x2[i] * d22 * x2[j];
        }
    }

    let mut expected = 0.0;
    for q in 0..fe1.n_quadrature_points() {
        let mut jump = 0.0;
        for i in 0..n {
            jump += x1[i] * fe1.shape_value(i, q) - x2[i] * fe2.shape_value(i, q);
        }
        expected += jump * jump * fe1.jxw(q);
    }
    assert!(
        (difference - expected).abs() <= 1e-11,
        "penalty form {difference} vs {expected}"
    );
    assert!(
        expected > 0.01,
        "random vector must have a nonzero jump: {expected}"
    );
    assert!(difference > 0.0, "penalty form must be positive");
}

#[test]
fn sipg_large_penalty_makes_face_matrix_positive() {
    let mapping = MappingQ1::<2>::new();
    let quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let fe = FeDgq::<2>::new(1).unwrap();
    let (left, right, left_face, right_face) = two_unit_squares();
    let fe1 = evaluate_face(&mapping, &fe, &quadrature, &left, left_face);
    let fe2 = evaluate_face(&mapping, &fe, &quadrature, &right, right_face);
    let blocks = InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, 500.0).unwrap();

    let n = fe1.dofs_per_cell();
    let x1 = pseudo_random(n, 13);
    let x2 = pseudo_random(n, 17);
    let value = blocks.quadratic_form(&x1, &x2).unwrap();
    assert!(value > 0.0, "SIPG form at large penalty: {value}");
}

// ---------------------------------------------------------------------------
// Upwind and Rusanov face terms
// ---------------------------------------------------------------------------

#[test]
fn upwind_flux_conserves_total_flux() {
    let mapping = MappingQ1::<2>::new();
    let quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let fe = FeDgq::<2>::new(1).unwrap();
    let (left, right, left_face, right_face) = two_unit_squares();
    let fe1 = evaluate_face(&mapping, &fe, &quadrature, &left, left_face);
    let fe2 = evaluate_face(&mapping, &fe, &quadrature, &right, right_face);
    let blocks = UpwindIntegrator::face_matrix(&fe1, &fe2, &[Tensor1([0.7, -1.3])]).unwrap();
    let n1 = fe1.dofs_per_cell();
    let n2 = fe2.dofs_per_cell();

    // Whatever enters one side leaves the other: the column sums of the
    // [test1; test2] blocks vanish for every trial function.
    for j in 0..n1 {
        let mut total = 0.0;
        for i in 0..n1 {
            total += blocks.m11.get(i, j).unwrap();
        }
        for i in 0..n2 {
            total += blocks.m21.get(i, j).unwrap();
        }
        assert!(total.abs() <= 1e-12, "trial1 column {j}: {total}");
    }
    for j in 0..n2 {
        let mut total = 0.0;
        for i in 0..n1 {
            total += blocks.m12.get(i, j).unwrap();
        }
        for i in 0..n2 {
            total += blocks.m22.get(i, j).unwrap();
        }
        assert!(total.abs() <= 1e-12, "trial2 column {j}: {total}");
    }
}

#[test]
fn upwind_flux_is_exact_for_constant_advected_field() {
    let velocity = Tensor1([0.7, -1.3]);
    let mapping = MappingQ1::<2>::new();
    let quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let fe = FeDgq::<2>::new(1).unwrap();
    let (left, right, left_face, right_face) = two_unit_squares();
    let fe1 = evaluate_face(&mapping, &fe, &quadrature, &left, left_face);
    let fe2 = evaluate_face(&mapping, &fe, &quadrature, &right, right_face);
    let blocks = UpwindIntegrator::face_matrix(&fe1, &fe2, &[velocity]).unwrap();
    let n1 = fe1.dofs_per_cell();
    let n2 = fe2.dofs_per_cell();

    // Constant field on both sides: the upwind value is the constant and the
    // residual is int beta * c * v on each side, beta = w . n.
    let constant = 1.75_f64;
    let u1 = vec![constant; n1];
    let u2 = vec![constant; n2];
    for i in 0..n1 {
        let mut expected = 0.0;
        for q in 0..fe1.n_quadrature_points() {
            expected += velocity.dot(fe1.normal(q)) * constant * fe1.shape_value(i, q) * fe1.jxw(q);
        }
        let mut actual = 0.0;
        for j in 0..n1 {
            actual += blocks.m11.get(i, j).unwrap() * u1[j];
        }
        for j in 0..n2 {
            actual += blocks.m12.get(i, j).unwrap() * u2[j];
        }
        assert!(
            (actual - expected).abs() <= 1e-12,
            "side 1 row {i}: {actual} vs {expected}"
        );
    }
    for i in 0..n2 {
        let mut expected = 0.0;
        for q in 0..fe2.n_quadrature_points() {
            expected -= velocity.dot(fe1.normal(q)) * constant * fe2.shape_value(i, q) * fe2.jxw(q);
        }
        let mut actual = 0.0;
        for j in 0..n1 {
            actual += blocks.m21.get(i, j).unwrap() * u1[j];
        }
        for j in 0..n2 {
            actual += blocks.m22.get(i, j).unwrap() * u2[j];
        }
        assert!(
            (actual - expected).abs() <= 1e-12,
            "side 2 row {i}: {actual} vs {expected}"
        );
    }
}

#[test]
fn upwind_matches_rusanov_at_spectral_radius_and_rusanov_is_more_dissipative() {
    let velocity = Tensor1([0.7, -1.3]);
    let mapping = MappingQ1::<2>::new();
    let quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let fe = FeDgq::<2>::new(1).unwrap();
    let (left, right, left_face, right_face) = two_unit_squares();
    let fe1 = evaluate_face(&mapping, &fe, &quadrature, &left, left_face);
    let fe2 = evaluate_face(&mapping, &fe, &quadrature, &right, right_face);

    // With lambda = |w . n| the Rusanov flux is the upwind flux.
    let radius: Vec<f64> = (0..fe1.n_quadrature_points())
        .map(|q| velocity.dot(fe1.normal(q)).abs())
        .collect();
    let upwind = UpwindIntegrator::face_matrix(&fe1, &fe2, &[velocity]).unwrap();
    let rusanov = UpwindIntegrator::rusanov_face_matrix(&fe1, &fe2, &[velocity], &radius).unwrap();
    assert_eq!(upwind, rusanov);

    // Extra dissipation only adds the positive form (lambda - |beta|)/2 int [x]^2.
    let more: Vec<f64> = radius.iter().map(|r| r + 2.0).collect();
    let dissipative =
        UpwindIntegrator::rusanov_face_matrix(&fe1, &fe2, &[velocity], &more).unwrap();
    let n = fe1.dofs_per_cell();
    let x1 = pseudo_random(n, 21);
    let x2 = pseudo_random(n, 23);
    let q_upwind = upwind.quadratic_form(&x1, &x2).unwrap();
    let q_rusanov = dissipative.quadratic_form(&x1, &x2).unwrap();
    assert!(
        q_rusanov >= q_upwind - 1e-12,
        "Rusanov must be at least as dissipative: {q_rusanov} vs {q_upwind}"
    );
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[test]
fn invalid_navier_stokes_inputs_return_errors() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::vector_q(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let cell = unit_square();
    let fe_values = evaluate(&mapping, &fe, &quadrature, &cell);
    let n = fe_values.dofs_per_cell();

    assert!(NavierStokesIntegrator::convection_residual(&fe_values, &[]).is_err());
    assert!(NavierStokesIntegrator::convection_residual(&fe_values, &vec![0.0; n + 1]).is_err());
    assert!(NavierStokesIntegrator::convection_tangent(&fe_values, &[]).is_err());
    assert!(NavierStokesIntegrator::convection_tangent_test(&fe_values, &[]).is_err());
    assert!(NavierStokesIntegrator::convection_tangent_trial(&fe_values, &[]).is_err());
    assert!(NavierStokesIntegrator::convection_residual(&fe_values, &vec![0.0; n]).is_ok());

    // Physical gradients require a square Jacobian.
    let embedded_mapping = MappingQ1::<1, 2>::new();
    let line_fe = FeQ::<1>::new(1).unwrap();
    let line_quadrature = Quadrature::<1>::gauss_legendre(2).unwrap();
    let line = CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1],
        vertices: vec![Point([0.0, 0.0]), Point([3.0, 4.0])],
    };
    let mut embedded = FEValues::new(
        &embedded_mapping,
        &line_fe,
        &line_quadrature,
        UpdateFlags::VALUES | UpdateFlags::JXW,
    )
    .unwrap();
    embedded.reinit(&line).unwrap();
    assert!(NavierStokesIntegrator::convection_residual(&embedded, &[1.0, 0.0]).is_err());
    assert!(NavierStokesIntegrator::convection_tangent(&embedded, &[1.0, 0.0]).is_err());

    // Oseen blocks require the Taylor-Hood block structure.
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    assert!(
        OseenIntegrator::cell_blocks(
            &mapping,
            &FESystem::<2>::vector_q(2).unwrap(),
            &quadrature,
            &cell,
            &[Tensor1([1.0, 0.0])]
        )
        .is_err()
    );
    assert!(
        OseenIntegrator::cell_blocks(
            &mapping,
            &FESystem::<2>::taylor_hood(2).unwrap(),
            &quadrature,
            &cell,
            &[]
        )
        .is_err()
    );
}

#[test]
fn invalid_face_kernel_inputs_return_errors() {
    let mapping = MappingQ1::<2>::new();
    let quadrature = FaceQuadrature::<2>::gauss_legendre(2).unwrap();
    let finer = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let scalar = FeDgq::<2>::new(1).unwrap();
    let vector = FESystem::<2>::new(vec![(Box::new(FeDgq::<2>::new(1).unwrap()), 2)]).unwrap();
    let (left, right, left_face, right_face) = two_unit_squares();

    let fe1 = evaluate_face(&mapping, &scalar, &quadrature, &left, left_face);
    let fe2 = evaluate_face(&mapping, &scalar, &quadrature, &right, right_face);
    let fe2_finer = evaluate_face(&mapping, &scalar, &finer, &right, right_face);
    let fe2_vector = evaluate_face(&mapping, &vector, &quadrature, &right, right_face);

    // Invalid penalties: negative and non-finite.
    assert!(InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, -1.0).is_err());
    assert!(InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, f64::NAN).is_err());
    assert!(InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, f64::INFINITY).is_err());
    assert!(InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2, 1.0).is_ok());

    // Invalid diffusion coefficients.
    assert!(
        InteriorPenaltyIntegrator::face_matrix_with_coefficients(&fe1, &fe2, 1.0, -1.0, 1.0)
            .is_err()
    );

    // Mismatched face data: different quadrature sizes or component counts.
    assert!(InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2_finer, 1.0).is_err());
    assert!(InteriorPenaltyIntegrator::face_matrix(&fe1, &fe2_vector, 1.0).is_err());
    assert!(UpwindIntegrator::face_matrix(&fe1, &fe2_finer, &[Tensor1([1.0, 0.0])]).is_err());

    // Advection velocity must be constant or per quadrature point.
    assert!(UpwindIntegrator::face_matrix(&fe1, &fe2, &[]).is_err());
    let too_many = vec![Tensor1([1.0, 0.0]); fe1.n_quadrature_points() + 1];
    assert!(UpwindIntegrator::face_matrix(&fe1, &fe2, &too_many).is_err());
    assert!(UpwindIntegrator::face_matrix(&fe1, &fe2, &[Tensor1([1.0, 0.0])]).is_ok());

    // The Rusanov spectral radius must be finite, non-negative, and bound
    // |w . n|.
    assert!(
        UpwindIntegrator::rusanov_face_matrix(&fe1, &fe2, &[Tensor1([1.0, 0.0])], &[-1.0]).is_err()
    );
    assert!(
        UpwindIntegrator::rusanov_face_matrix(&fe1, &fe2, &[Tensor1([1.0, 0.0])], &[f64::NAN])
            .is_err()
    );
    assert!(
        UpwindIntegrator::rusanov_face_matrix(&fe1, &fe2, &[Tensor1([1.0, 0.0])], &[0.5]).is_err()
    );
    assert!(
        UpwindIntegrator::rusanov_face_matrix(&fe1, &fe2, &[Tensor1([1.0, 0.0])], &[2.0]).is_ok()
    );
}

#[test]
fn missing_quadrature_is_rejected() {
    assert!(Quadrature::<2>::new(vec![], vec![]).is_err());
    assert!(FaceQuadrature::<2>::new(vec![], vec![]).is_err());
    assert!(Quadrature::<2>::gauss_legendre(0).is_err());
}
