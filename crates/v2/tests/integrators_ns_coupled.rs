//! Coupled unsteady Navier-Stokes kernels on Taylor-Hood elements.
//!
//! These tests describe the public `v2::integrators` contract before the
//! implementation exists (TDD red phase). They cover:
//!
//! - the Stokes limit reproducing the existing `StokesIntegrator` blocks;
//! - the full Newton tangent against central finite differences of the
//!   element residual in 2D and 3D;
//! - theta weights and the assembled time-step matrix for theta = 0, 0.5, 1;
//! - second-order accuracy of Crank-Nicolson (theta = 0.5) on a linear ODE;
//! - BDF2 weights annihilating constants and second-order behavior;
//! - symmetry of the Stokes-limit Newton tangent and the saddle structure;
//! - a divergence-free velocity field producing a zero pressure residual;
//! - invalid time steps, missing update flags, mismatched block sizes, and
//!   non-Taylor-Hood elements.

// Index loops mirror the (row, column) block notation used in the tests.
#![allow(clippy::needless_range_loop)]

use dealii_rust_v2::base::{Point, Quadrature};
use dealii_rust_v2::fe::{FESystem, FiniteElement};
use dealii_rust_v2::fe_values::{FEFaceValues, FEValues, FaceQuadrature, UpdateFlags};
use dealii_rust_v2::grid::CellGeometry;
use dealii_rust_v2::integrators::{
    LocalMatrix, NavierStokesCoupledIntegrator, StokesIntegrator, TimeScheme,
};
use dealii_rust_v2::mapping::MappingQ1;

const TOL: f64 = 1e-12;

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{label}: expected {expected}, got {actual}"
    );
}

fn assert_matrix_close(actual: &LocalMatrix<f64>, expected: &LocalMatrix<f64>, label: &str) {
    assert_eq!(actual.rows(), expected.rows(), "{label}: row count");
    assert_eq!(actual.cols(), expected.cols(), "{label}: column count");
    for i in 0..actual.rows() {
        for j in 0..actual.cols() {
            let (got, want) = (actual[(i, j)], expected[(i, j)]);
            assert!(
                (got - want).abs() <= TOL,
                "{label}: entry ({i},{j}) expected {want}, got {got}"
            );
        }
    }
}

fn unit_square() -> CellGeometry<2> {
    CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
        ],
    }
}

/// Non-affine quad with shoelace area `2.25`.
fn distorted_quad() -> CellGeometry<2> {
    CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([2.0, 0.0]),
            Point([0.2, 1.0]),
            Point([1.8, 1.5]),
        ],
    }
}

fn unit_cube() -> CellGeometry<3> {
    CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3, 4, 5, 6, 7],
        vertices: vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 0.0]),
            Point([1.0, 1.0, 0.0]),
            Point([0.0, 0.0, 1.0]),
            Point([1.0, 0.0, 1.0]),
            Point([0.0, 1.0, 1.0]),
            Point([1.0, 1.0, 1.0]),
        ],
    }
}

fn taylor_hood_values<'a, const DIM: usize>(
    mapping: &'a MappingQ1<DIM>,
    fe: &'a FESystem<DIM>,
    quadrature: &'a Quadrature<DIM>,
    cell: &CellGeometry<DIM>,
) -> FEValues<'a, DIM, DIM, f64> {
    let mut fe_values = FEValues::new(mapping, fe, quadrature, UpdateFlags::ALL).unwrap();
    fe_values.reinit(cell).unwrap();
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

// ---------------------------------------------------------------------------
// Stokes limit
// ---------------------------------------------------------------------------

fn check_stokes_limit<const DIM: usize>(cell: &CellGeometry<DIM>) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::taylor_hood(2).unwrap();
    let quadrature = Quadrature::<DIM>::gauss_legendre(3).unwrap();
    let values = vec![0.0; fe.n_dofs_per_cell()];

    let coupled = NavierStokesCoupledIntegrator::cell_blocks(
        &mapping,
        &fe,
        &quadrature,
        cell,
        &values,
        UpdateFlags::ALL,
    )
    .unwrap();
    let stokes = StokesIntegrator::cell_blocks(&mapping, &fe, &quadrature, cell).unwrap();

    assert_eq!(coupled.n_velocity_dofs(), stokes.n_velocity_dofs());
    assert_eq!(coupled.n_pressure_dofs(), stokes.n_pressure_dofs());
    assert_matrix_close(
        &coupled.velocity_laplacian,
        &stokes.velocity_laplacian,
        "Stokes-limit velocity Laplacian",
    );
    assert_matrix_close(
        &coupled.continuity,
        &stokes.divergence,
        "Stokes-limit continuity",
    );
    assert_matrix_close(
        &coupled.continuity_transpose,
        &stokes.divergence_transpose,
        "Stokes-limit continuity transpose",
    );
    assert_matrix_close(
        &coupled.pressure_mass,
        &stokes.pressure_mass,
        "Stokes-limit pressure mass",
    );
    assert_matrix_close(
        &coupled.saddle_point_matrix(),
        &stokes.saddle_point_matrix(),
        "Stokes-limit saddle operator",
    );

    // Zero convection: no matrix entries and no residual.
    for entry in coupled.convection.as_slice() {
        assert_eq!(*entry, 0.0, "Stokes-limit convection must vanish");
    }
    for entry in coupled.convection_tangent.as_slice() {
        assert_eq!(*entry, 0.0, "Stokes-limit tangent must vanish");
    }
    for entry in &coupled.convection_residual {
        assert_eq!(*entry, 0.0, "Stokes-limit convection residual must vanish");
    }

    // The velocity mass matrix is SPD, as required by the transient term.
    assert!(
        coupled.velocity_mass.is_positive_definite(),
        "{DIM}D velocity mass must be SPD"
    );
}

#[test]
fn stokes_limit_reproduces_existing_stokes_blocks_2d() {
    check_stokes_limit(&unit_square());
    check_stokes_limit(&distorted_quad());
}

#[test]
fn stokes_limit_reproduces_existing_stokes_blocks_3d() {
    check_stokes_limit(&unit_cube());
}

// ---------------------------------------------------------------------------
// Newton residual and tangent
// ---------------------------------------------------------------------------

fn check_newton_tangent<const DIM: usize>(cell: &CellGeometry<DIM>) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::taylor_hood(2).unwrap();
    let quadrature = Quadrature::<DIM>::gauss_legendre(3).unwrap();
    let fe_values = taylor_hood_values(&mapping, &fe, &quadrature, cell);
    let n = fe_values.dofs_per_cell();

    let values = pseudo_random(n, 42 + DIM as u64);
    let direction = pseudo_random(n, 7 + 3 * DIM as u64);
    let viscosity = 1.3;
    let system =
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &values, viscosity).unwrap();

    assert_eq!(system.residual().len(), n);
    assert_eq!(system.tangent().rows(), n);
    assert_eq!(system.tangent().cols(), n);
    assert_eq!(system.residual_velocity().len(), system.n_velocity_dofs());
    assert_eq!(system.residual_pressure().len(), system.n_pressure_dofs());

    let eps = 1e-6;
    let plus: Vec<f64> = values
        .iter()
        .zip(&direction)
        .map(|(&value, &delta)| value + eps * delta)
        .collect();
    let minus: Vec<f64> = values
        .iter()
        .zip(&direction)
        .map(|(&value, &delta)| value - eps * delta)
        .collect();
    let residual_plus =
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &plus, viscosity)
            .unwrap()
            .residual()
            .to_vec();
    let residual_minus =
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &minus, viscosity)
            .unwrap()
            .residual()
            .to_vec();
    let directional = system.tangent().matvec(&direction).unwrap();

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
    check_newton_tangent(&unit_square());
    check_newton_tangent(&distorted_quad());
}

#[test]
fn newton_tangent_matches_finite_differences_3d() {
    check_newton_tangent(&unit_cube());
}

// ---------------------------------------------------------------------------
// Theta scheme
// ---------------------------------------------------------------------------

#[test]
fn theta_scheme_produces_expected_mass_and_operator_weights() {
    let dt = 0.25;
    for (theta, expected_operator) in [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)] {
        let scheme = TimeScheme::theta(theta, dt).unwrap();
        assert_close(scheme.dt(), dt, "theta dt");

        let mass = scheme.mass_coefficients();
        assert_close(mass[0], 1.0 / dt, "theta mass new");
        assert_close(mass[1], -1.0 / dt, "theta mass old");
        assert_eq!(mass[2], 0.0, "theta has no second old level");
        // The mass weights annihilate a constant state.
        assert!(mass.iter().sum::<f64>().abs() <= TOL, "theta mass sum");

        let operator = scheme.operator_weights();
        assert_close(operator[0], expected_operator, "theta operator new");
        assert_close(operator[1], 1.0 - expected_operator, "theta operator old");
        assert_eq!(operator[2], 0.0, "theta has no second old level");
        assert_eq!(scheme.theta_weight(), Some(theta));

        assert_eq!(scheme.is_second_order(), theta == 0.5);
    }
    assert_eq!(TimeScheme::bdf2(dt).unwrap().theta_weight(), None);
}

#[test]
fn time_step_matrix_combines_mass_diffusion_and_pressure_coupling() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::taylor_hood(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let cell = distorted_quad();
    let values = pseudo_random(fe.n_dofs_per_cell(), 99);
    let blocks = NavierStokesCoupledIntegrator::cell_blocks(
        &mapping,
        &fe,
        &quadrature,
        &cell,
        &values,
        UpdateFlags::ALL,
    )
    .unwrap();

    let viscosity = 2.0;
    let dt = 0.5;
    let n_velocity = blocks.n_velocity_dofs();
    let n_pressure = blocks.n_pressure_dofs();

    // The stored convective residual is C(u)u.
    let velocity_values: Vec<f64> = (0..fe.n_dofs_per_cell())
        .filter(|&i| fe.dof_block(i) == 0)
        .map(|i| values[i])
        .collect();
    let residual = blocks.convection.matvec(&velocity_values).unwrap();
    for (a, b) in residual.iter().zip(&blocks.convection_residual) {
        assert_close(*a, *b, "convective residual vs C(u)u");
    }

    for theta in [0.0, 0.5, 1.0] {
        let scheme = TimeScheme::theta(theta, dt).unwrap();
        let matrix = blocks.time_step_matrix(&scheme, viscosity).unwrap();
        assert_eq!(matrix.rows(), n_velocity + n_pressure);
        assert_eq!(matrix.cols(), n_velocity + n_pressure);

        let mass_weight = 1.0 / dt;
        for i in 0..n_velocity {
            for j in 0..n_velocity {
                let expected = mass_weight * blocks.velocity_mass[(i, j)]
                    + theta
                        * (viscosity * blocks.velocity_laplacian[(i, j)]
                            + blocks.convection_tangent[(i, j)]);
                assert_close(matrix[(i, j)], expected, "time-step velocity block");
            }
            for k in 0..n_pressure {
                assert_close(
                    matrix[(i, n_velocity + k)],
                    -theta * blocks.continuity_transpose[(i, k)],
                    "time-step pressure-gradient block",
                );
                assert_close(
                    matrix[(n_velocity + k, i)],
                    -theta * blocks.continuity[(k, i)],
                    "time-step continuity block",
                );
            }
        }
        for k in 0..n_pressure {
            for l in 0..n_pressure {
                assert_eq!(
                    matrix[(n_velocity + k, n_velocity + l)],
                    0.0,
                    "time-step pressure-pressure block"
                );
            }
        }

        // The Newton tangent matrix is the theta = 1 operator without mass.
        let tangent = blocks.newton_tangent_matrix(viscosity).unwrap();
        for i in 0..n_velocity {
            for j in 0..n_velocity {
                assert_close(
                    tangent[(i, j)],
                    viscosity * blocks.velocity_laplacian[(i, j)]
                        + blocks.convection_tangent[(i, j)],
                    "Newton tangent velocity block",
                );
            }
        }
        assert_close(
            tangent[(0, n_velocity)],
            -blocks.continuity_transpose[(0, 0)],
            "Newton tangent pressure-gradient block",
        );
        assert_close(
            tangent[(n_velocity, 0)],
            -blocks.continuity[(0, 0)],
            "Newton tangent continuity block",
        );

        // The element-level Newton system agrees with the block tangent.
        let fe_values = taylor_hood_values(&mapping, &fe, &quadrature, &cell);
        let system =
            NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &values, viscosity)
                .unwrap();
        assert_matrix_close(system.tangent(), &tangent, "Newton system vs block tangent");
    }
}

#[test]
fn crank_nicolson_is_second_order_on_the_linear_ode() {
    // Local amplification error |g(z) - e^z|: third order for theta = 0.5,
    // second order for theta = 0 and theta = 1.
    let z = -0.02;
    let error = |theta: f64, z: f64| {
        let scheme = TimeScheme::theta(theta, 1.0).unwrap();
        (scheme.amplification_factor(z).unwrap() - z.exp()).abs()
    };
    let ratio = |theta: f64| error(theta, z) / error(theta, z / 2.0);

    assert!(error(0.5, z) > 0.0);
    assert!(
        (ratio(0.5) - 8.0).abs() < 0.5,
        "Crank-Nicolson local error ratio: {}",
        ratio(0.5)
    );
    assert!(
        (ratio(0.0) - 4.0).abs() < 0.5,
        "explicit Euler local error ratio: {}",
        ratio(0.0)
    );
    assert!(
        (ratio(1.0) - 4.0).abs() < 0.5,
        "implicit Euler local error ratio: {}",
        ratio(1.0)
    );

    // Global convergence on y' = -y over [0, 1]: halving dt divides the
    // Crank-Nicolson error by about four.
    let integrate = |theta: f64, dt: f64| {
        let steps = (1.0 / dt).round() as usize;
        let scheme = TimeScheme::theta(theta, dt).unwrap();
        let z = -dt;
        let mut y = 1.0;
        for _ in 0..steps {
            y *= scheme.amplification_factor(z).unwrap();
        }
        y
    };
    let exact = (-1.0f64).exp();
    let coarse = (integrate(0.5, 0.1) - exact).abs();
    let fine = (integrate(0.5, 0.05) - exact).abs();
    assert!(
        (coarse / fine - 4.0).abs() < 0.5,
        "Crank-Nicolson global error ratio: {}",
        coarse / fine
    );
}

// ---------------------------------------------------------------------------
// BDF2
// ---------------------------------------------------------------------------

#[test]
fn bdf2_coefficients_annihilate_constants_and_are_second_order() {
    let dt = 0.1;
    let scheme = TimeScheme::bdf2(dt).unwrap();
    assert_close(scheme.dt(), dt, "BDF2 dt");

    let mass = scheme.mass_coefficients();
    assert_close(mass[0], 1.5 / dt, "BDF2 mass new");
    assert_close(mass[1], -2.0 / dt, "BDF2 mass old");
    assert_close(mass[2], 0.5 / dt, "BDF2 mass older");
    assert!(
        mass.iter().sum::<f64>().abs() <= TOL,
        "BDF2 mass coefficients must sum to zero"
    );

    // A constant solution has zero discrete time derivative.
    let constant = 3.25;
    let derivative = mass[0] * constant + mass[1] * constant + mass[2] * constant;
    assert!(
        derivative.abs() <= TOL,
        "BDF2 constant derivative: {derivative}"
    );

    let operator = scheme.operator_weights();
    assert_eq!(operator, [1.0, 0.0, 0.0]);
    assert_eq!(scheme.amplification_factor(0.0).unwrap(), 1.0);
    assert!(scheme.is_second_order());

    let z = -0.02;
    let error = |z: f64| (scheme.amplification_factor(z).unwrap() - z.exp()).abs();
    let ratio = error(z) / error(z / 2.0);
    assert!((ratio - 8.0).abs() < 0.5, "BDF2 local error ratio: {ratio}");
}

// ---------------------------------------------------------------------------
// Saddle structure and symmetry
// ---------------------------------------------------------------------------

#[test]
fn stokes_limit_tangent_is_symmetric_with_saddle_structure() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::taylor_hood(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let cell = unit_square();
    let values = vec![0.0; fe.n_dofs_per_cell()];
    let blocks = NavierStokesCoupledIntegrator::cell_blocks(
        &mapping,
        &fe,
        &quadrature,
        &cell,
        &values,
        UpdateFlags::ALL,
    )
    .unwrap();
    let n_velocity = blocks.n_velocity_dofs();
    let n_pressure = blocks.n_pressure_dofs();

    // The Oseen/Stokes saddle operator is [A, -B^T; B, 0].
    let saddle = blocks.saddle_point_matrix();
    for i in 0..n_velocity {
        for j in 0..n_velocity {
            assert_close(
                saddle[(i, j)],
                blocks.velocity_laplacian[(i, j)],
                "saddle velocity block",
            );
        }
        for k in 0..n_pressure {
            assert_close(
                saddle[(i, n_velocity + k)],
                -blocks.continuity_transpose[(i, k)],
                "saddle pressure-gradient block",
            );
            assert_close(
                saddle[(n_velocity + k, i)],
                blocks.continuity[(k, i)],
                "saddle continuity block",
            );
        }
    }
    for k in 0..n_pressure {
        for l in 0..n_pressure {
            assert_eq!(
                saddle[(n_velocity + k, n_velocity + l)],
                0.0,
                "saddle pressure-pressure block"
            );
        }
    }

    // The Newton tangent of the Stokes limit is symmetric:
    // [A, -B^T; -B, 0].
    let fe_values = taylor_hood_values(&mapping, &fe, &quadrature, &cell);
    let system =
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &values, 1.0).unwrap();
    let tangent = system.tangent();
    assert!(tangent.is_symmetric(1e-12), "Stokes-limit tangent symmetry");
    for i in 0..n_velocity {
        for k in 0..n_pressure {
            assert_close(
                tangent[(i, n_velocity + k)],
                -blocks.continuity_transpose[(i, k)],
                "tangent pressure-gradient block",
            );
            assert_close(
                tangent[(n_velocity + k, i)],
                -blocks.continuity[(k, i)],
                "tangent continuity block",
            );
        }
    }
    for k in 0..n_pressure {
        for l in 0..n_pressure {
            assert_eq!(tangent[(n_velocity + k, n_velocity + l)], 0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Pressure gradient
// ---------------------------------------------------------------------------

#[test]
fn pressure_gradient_differs_from_transposed_continuity_by_the_boundary_flux() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::taylor_hood(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let face_quadrature = FaceQuadrature::<2>::gauss_legendre(3).unwrap();
    let cell = unit_square();
    let values = vec![0.0; fe.n_dofs_per_cell()];
    let blocks = NavierStokesCoupledIntegrator::cell_blocks(
        &mapping,
        &fe,
        &quadrature,
        &cell,
        &values,
        UpdateFlags::ALL,
    )
    .unwrap();

    let mut velocity_dofs = Vec::new();
    let mut pressure_dofs = Vec::new();
    for i in 0..fe.n_dofs_per_cell() {
        match fe.dof_block(i) {
            0 => velocity_dofs.push(i),
            _ => pressure_dofs.push(i),
        }
    }

    // Integration by parts: G = -B^T + ∮ q φ·n, so G + B^T is the boundary
    // flux computed directly from the four faces.
    let mut boundary = LocalMatrix::<f64>::zero(velocity_dofs.len(), pressure_dofs.len());
    for local_face in 0..4 {
        let mut face_values = FEFaceValues::new(
            &mapping,
            &fe,
            &face_quadrature,
            UpdateFlags::VALUES | UpdateFlags::JXW | UpdateFlags::NORMALS,
        )
        .unwrap();
        face_values.reinit(&cell, local_face).unwrap();
        let velocity = face_values.vector(0).unwrap();
        let pressure = face_values.scalar(2).unwrap();
        for q in 0..face_values.n_quadrature_points() {
            let normal = face_values.normal(q);
            for (a, &i) in velocity_dofs.iter().enumerate() {
                let flux = velocity.value(i, q).dot(normal);
                for (k, &l) in pressure_dofs.iter().enumerate() {
                    boundary[(a, k)] += pressure.value(l, q) * flux * face_values.jxw(q);
                }
            }
        }
    }

    for a in 0..velocity_dofs.len() {
        for k in 0..pressure_dofs.len() {
            assert_close(
                blocks.pressure_gradient[(a, k)] + blocks.continuity_transpose[(a, k)],
                boundary[(a, k)],
                "pressure gradient boundary identity",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Divergence-free velocity
// ---------------------------------------------------------------------------

#[test]
fn divergence_free_velocity_has_zero_pressure_residual() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::taylor_hood(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(4).unwrap();
    let cell = unit_square();
    let fe_values = taylor_hood_values(&mapping, &fe, &quadrature, &cell);

    // u = (x, -y) is divergence free and exactly representable by Q2.
    let values: Vec<f64> = (0..fe.n_dofs_per_cell())
        .map(|i| {
            let point = fe.support_points()[i];
            match fe.component_of_dof(i) {
                0 => point.0[0],
                1 => -point.0[1],
                _ => 0.3,
            }
        })
        .collect();
    let system =
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &values, 1.0).unwrap();
    for (k, &entry) in system.residual_pressure().iter().enumerate() {
        assert!(
            entry.abs() <= 1e-11,
            "divergence-free pressure residual {k}: {entry}"
        );
    }

    // Control: u = (x, y) has div u = 2 and a nonzero pressure residual.
    let values: Vec<f64> = (0..fe.n_dofs_per_cell())
        .map(|i| {
            let point = fe.support_points()[i];
            match fe.component_of_dof(i) {
                0 => point.0[0],
                1 => point.0[1],
                _ => 0.0,
            }
        })
        .collect();
    let system =
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &values, 1.0).unwrap();
    let norm_sq: f64 = system.residual_pressure().iter().map(|r| r * r).sum();
    assert!(
        norm_sq > 1e-3,
        "non-divergence-free control must have a nonzero pressure residual: {norm_sq}"
    );
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[test]
fn invalid_time_schemes_return_errors() {
    assert!(TimeScheme::theta(-0.1, 0.1).is_err());
    assert!(TimeScheme::theta(1.1, 0.1).is_err());
    assert!(TimeScheme::theta(f64::NAN, 0.1).is_err());
    assert!(TimeScheme::theta(0.5, 0.0).is_err());
    assert!(TimeScheme::theta(0.5, -1.0).is_err());
    assert!(TimeScheme::theta(0.5, f64::INFINITY).is_err());
    assert!(TimeScheme::bdf2(0.0).is_err());
    assert!(TimeScheme::bdf2(f64::NAN).is_err());

    assert!(TimeScheme::theta(0.0, 0.1).is_ok());
    assert!(TimeScheme::theta(1.0, 0.1).is_ok());
    assert!(TimeScheme::bdf2(0.1).is_ok());

    // Singular amplification denominators and non-real BDF2 roots.
    assert!(
        TimeScheme::theta(1.0, 0.1)
            .unwrap()
            .amplification_factor(1.0)
            .is_err()
    );
    assert!(
        TimeScheme::bdf2(0.1)
            .unwrap()
            .amplification_factor(1.5)
            .is_err()
    );
    assert!(
        TimeScheme::bdf2(0.1)
            .unwrap()
            .amplification_factor(-1.0)
            .is_err()
    );
}

#[test]
fn invalid_coupled_inputs_return_errors() {
    let mapping = MappingQ1::<2>::new();
    let fe = FESystem::<2>::taylor_hood(2).unwrap();
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let cell = unit_square();
    let n = fe.n_dofs_per_cell();
    let values = vec![0.0; n];

    // Missing update flags: the kernel needs values, gradients, and JxW.
    let without_gradients = UpdateFlags::VALUES | UpdateFlags::JXW;
    let without_jxw = UpdateFlags::VALUES | UpdateFlags::GRADIENTS;
    assert!(
        NavierStokesCoupledIntegrator::cell_blocks(
            &mapping,
            &fe,
            &quadrature,
            &cell,
            &values,
            without_gradients,
        )
        .is_err()
    );
    assert!(
        NavierStokesCoupledIntegrator::cell_blocks(
            &mapping,
            &fe,
            &quadrature,
            &cell,
            &values,
            without_jxw,
        )
        .is_err()
    );
    assert!(
        NavierStokesCoupledIntegrator::cell_blocks(
            &mapping,
            &fe,
            &quadrature,
            &cell,
            &values,
            UpdateFlags::ALL,
        )
        .is_ok()
    );

    // Wrong local DoF vector length.
    assert!(
        NavierStokesCoupledIntegrator::cell_blocks(
            &mapping,
            &fe,
            &quadrature,
            &cell,
            &vec![0.0; n + 1],
            UpdateFlags::ALL,
        )
        .is_err()
    );

    // Not a two-block Taylor-Hood system.
    let vector_only = FESystem::<2>::vector_q(2).unwrap();
    let vector_values = vec![0.0; vector_only.n_dofs_per_cell()];
    assert!(
        NavierStokesCoupledIntegrator::cell_blocks(
            &mapping,
            &vector_only,
            &quadrature,
            &cell,
            &vector_values,
            UpdateFlags::ALL,
        )
        .is_err()
    );

    // Embedded cells have no physical gradients.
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
    assert!(
        NavierStokesCoupledIntegrator::cell_blocks(
            &embedded_mapping,
            &fe,
            &quadrature,
            &embedded_cell,
            &values,
            UpdateFlags::ALL,
        )
        .is_err()
    );

    // Newton evaluator: mismatched vector, non-finite viscosity, and a
    // FEValues object that does not belong to the given element.
    let fe_values = taylor_hood_values(&mapping, &fe, &quadrature, &cell);
    let mut partial = FEValues::new(
        &mapping,
        &fe,
        &quadrature,
        UpdateFlags::VALUES | UpdateFlags::JXW,
    )
    .unwrap();
    partial.reinit(&cell).unwrap();
    assert!(
        NavierStokesCoupledIntegrator::newton_system(&partial, &fe, &values, 1.0).is_err(),
        "newton_system must reject missing gradient flags"
    );
    assert!(
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &vec![0.0; n + 1], 1.0)
            .is_err()
    );
    assert!(
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &values, f64::NAN).is_err()
    );
    assert!(NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &values, -1.0).is_err());
    assert!(NavierStokesCoupledIntegrator::newton_system(&fe_values, &fe, &values, 0.0).is_ok());

    let other_fe = FESystem::<2>::taylor_hood(3).unwrap();
    assert!(
        NavierStokesCoupledIntegrator::newton_system(&fe_values, &other_fe, &values, 1.0).is_err()
    );
}
