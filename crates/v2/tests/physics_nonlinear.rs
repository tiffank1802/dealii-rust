//! Nonlinear material models of `v2::physics`: St. Venant-Kirchhoff
//! hyperelasticity, small-strain J2 elastoplasticity with isotropic hardening,
//! and the material-point Newton helper.
//!
//! Every case is checked against a hand-computed value, an exact identity or a
//! finite-difference reference. Tolerances are absolute unless a test states a
//! relative bound.

use dealii_rust_v2::base::{SymmetricTensor2, Tensor1, Tensor2};
use dealii_rust_v2::physics::{
    Tensor4,
    kinematics::{deformation_gradient, small_strain},
    materials::{J2Plasticity, J2Response, J2State, LinearElasticity, SaintVenantKirchhoff},
    newton::{NewtonOptions, newton_solve},
};

const TOL: f64 = 1e-12;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: expected {expected}, got {actual} (tol {tol})"
    );
}

/// `a - b` for rank-2 tensors; the base tensor has no `Sub` operator yet.
fn mat_sub<const DIM: usize>(a: &Tensor2<DIM>, b: &Tensor2<DIM>) -> Tensor2<DIM> {
    a.add(&b.scale(-1.0))
}

/// Frobenius norm induced by the tensor double contraction.
fn frobenius<const DIM: usize>(a: &Tensor2<DIM>) -> f64 {
    a.double_contract(a).sqrt()
}

/// Rotation matrix for 2D, counter-clockwise by `angle` radians.
fn rotation_2d(angle: f64) -> Tensor2<2> {
    let (c, s) = (angle.cos(), angle.sin());
    Tensor2::new([[c, -s], [s, c]])
}

/// Rodrigues rotation matrix for 3D about `axis` (normalized here) by `angle`.
fn rotation_3d(axis: [f64; 3], angle: f64) -> Tensor2<3> {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [x, y, z] = axis.map(|component| component / norm);
    let (c, s) = (angle.cos(), angle.sin());
    let t = 1.0 - c;
    Tensor2::new([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])
}

/// A well-conditioned, non-symmetric rank-2 tensor with positive determinant.
fn sample_tensor<const DIM: usize>() -> Tensor2<DIM> {
    let mut data = [[0.0; DIM]; DIM];
    for i in 0..DIM {
        for j in 0..DIM {
            data[i][j] = 0.5 + 0.3 * i as f64 - 0.2 * j as f64 + if i == j { 0.7 } else { 0.0 };
        }
    }
    Tensor2::new(data)
}

/// A deformation gradient `I + H` with a moderate, non-symmetric `H`.
fn sample_deformation<const DIM: usize>() -> Tensor2<DIM> {
    let mut data = [[0.0; DIM]; DIM];
    for i in 0..DIM {
        data[i][i] = 1.0 + 0.05 * (i as f64 + 1.0);
        for j in 0..DIM {
            if i != j {
                data[i][j] = 0.03 * (i as f64 + 1.0) - 0.02 * j as f64;
            }
        }
    }
    Tensor2::new(data)
}

/// Equivalent von Mises stress `q = sqrt(3/2 ||dev sigma||^2)` in `DIM`
/// dimensions, the quantity the J2 yield function compares with the radius.
fn equivalent_stress<const DIM: usize>(stress: &SymmetricTensor2<DIM>) -> f64 {
    let mean = stress.trace() / DIM as f64;
    let mut sum = 0.0;
    for i in 0..DIM {
        for j in 0..DIM {
            let deviator = stress.0[i][j] - if i == j { mean } else { 0.0 };
            sum += deviator * deviator;
        }
    }
    (1.5 * sum).sqrt()
}

// ---------------------------------------------------------------------------
// St. Venant-Kirchhoff
// ---------------------------------------------------------------------------

fn check_svk_small_strain_limit<const DIM: usize>() {
    let material = SaintVenantKirchhoff::<DIM>::new(2.5, 1.7).expect("valid Lame parameters");
    let linear = LinearElasticity::<DIM>::new(2.5, 1.7).expect("valid Lame parameters");
    let h = sample_tensor::<DIM>().scale(0.1);
    let norm_h = frobenius(&h);
    let mut previous = f64::INFINITY;
    for &t in &[1e-2, 5e-3] {
        let grad_u = h.scale(t);
        let deformation = deformation_gradient(&grad_u);
        let pk1 = material
            .pk1_stress(&deformation)
            .expect("admissible deformation");
        let linear_stress = linear.stress(&small_strain(&grad_u));
        let difference = frobenius(&mat_sub(&pk1, &linear_stress.as_tensor2()));
        // P - sigma = O(||H||^2 t^2): the quadratic remainder of the
        // Green-Lagrange strain.
        assert!(
            difference <= 20.0 * norm_h * norm_h * t * t,
            "DIM={DIM}: P and linear stress differ by {difference} at t={t}"
        );
        if previous.is_finite() {
            let ratio = previous / difference;
            assert!(
                (ratio - 4.0).abs() < 0.1,
                "DIM={DIM}: expected quadratic convergence, ratio {ratio}"
            );
        }
        previous = difference;
    }

    // At F = I the consistent tangent is exactly the linear elasticity tensor.
    let tangent = material
        .tangent(&Tensor2::identity())
        .expect("identity is admissible");
    let linear_tangent = linear.tangent();
    for i in 0..DIM {
        for j in 0..DIM {
            for k in 0..DIM {
                for l in 0..DIM {
                    assert_close(
                        tangent.0[i][j][k][l],
                        linear_tangent.0[i][j][k][l],
                        TOL,
                        "tangent at F = I",
                    );
                }
            }
        }
    }
    // The reference configuration stores no energy and carries no stress.
    assert_close(
        material
            .strain_energy(&Tensor2::identity())
            .expect("identity is admissible"),
        0.0,
        TOL,
        "energy at F = I",
    );
    let pk2 = material
        .pk2_stress(&Tensor2::identity())
        .expect("identity is admissible");
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(pk2.0[i][j], 0.0, TOL, "PK2 at F = I");
        }
    }
}

#[test]
fn saint_venant_kirchhoff_reduces_to_linear_elasticity() {
    check_svk_small_strain_limit::<2>();
    check_svk_small_strain_limit::<3>();
}

fn check_svk_tangent<const DIM: usize>() {
    let material = SaintVenantKirchhoff::<DIM>::new(2.5, 1.7).expect("valid Lame parameters");
    let deformation = sample_deformation::<DIM>();
    let direction = sample_tensor::<DIM>().scale(0.1);
    let tangent = material
        .tangent(&deformation)
        .expect("admissible deformation");
    let analytic = tangent.double_contract(&direction);
    let h = 1e-6;
    let plus = material
        .pk1_stress(&deformation.add(&direction.scale(h)))
        .expect("admissible deformation");
    let minus = material
        .pk1_stress(&deformation.add(&direction.scale(-h)))
        .expect("admissible deformation");
    let finite_difference = plus.add(&minus.scale(-1.0)).scale(0.5 / h);
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                finite_difference.0[i][j],
                analytic.0[i][j],
                1e-8,
                "St. Venant-Kirchhoff tangent",
            );
        }
    }
    // Hyperelastic tangents are major-symmetric: A_{iJkL} = A_{kLiJ}.
    let major = tangent.major_transpose();
    for i in 0..DIM {
        for j in 0..DIM {
            for k in 0..DIM {
                for l in 0..DIM {
                    assert_close(
                        tangent.0[i][j][k][l],
                        major.0[i][j][k][l],
                        TOL,
                        "St. Venant-Kirchhoff major symmetry",
                    );
                }
            }
        }
    }
    // The combined evaluation agrees with the separate ones.
    let (combined_pk1, combined_tangent) = material
        .pk1_stress_and_tangent(&deformation)
        .expect("admissible deformation");
    let pk1 = material
        .pk1_stress(&deformation)
        .expect("admissible deformation");
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(combined_pk1.0[i][j], pk1.0[i][j], TOL, "combined PK1");
            for k in 0..DIM {
                for l in 0..DIM {
                    assert_close(
                        combined_tangent.0[i][j][k][l],
                        tangent.0[i][j][k][l],
                        TOL,
                        "combined tangent",
                    );
                }
            }
        }
    }
}

#[test]
fn saint_venant_kirchhoff_tangent_matches_finite_differences() {
    check_svk_tangent::<2>();
    check_svk_tangent::<3>();
}

fn check_svk_frame_invariance<const DIM: usize>(rotation: Tensor2<DIM>) {
    let material = SaintVenantKirchhoff::<DIM>::new(2.0, 3.0).expect("valid Lame parameters");
    let deformation = sample_deformation::<DIM>();
    let energy = material
        .strain_energy(&deformation)
        .expect("admissible deformation");
    let pk2 = material
        .pk2_stress(&deformation)
        .expect("admissible deformation");
    let pk1 = material
        .pk1_stress(&deformation)
        .expect("admissible deformation");
    let tangent = material
        .tangent(&deformation)
        .expect("admissible deformation");

    // Spatial rotation F -> Q F leaves the Green-Lagrange strain unchanged,
    // hence S -> S, P -> Q P and A_{iJkL} -> Q_{im} Q_{kn} A_{mJnL}.
    let rotated_deformation = rotation.matmul(&deformation);
    assert_close(
        material
            .strain_energy(&rotated_deformation)
            .expect("admissible deformation"),
        energy,
        1e-12,
        "energy under spatial rotation",
    );
    let rotated_pk2 = material
        .pk2_stress(&rotated_deformation)
        .expect("admissible deformation");
    let rotated_pk1 = material
        .pk1_stress(&rotated_deformation)
        .expect("admissible deformation");
    let expected_pk1 = rotation.matmul(&pk1);
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(rotated_pk2.0[i][j], pk2.0[i][j], 1e-12, "PK2 invariance");
            assert_close(
                rotated_pk1.0[i][j],
                expected_pk1.0[i][j],
                1e-12,
                "PK1 rotates with Q",
            );
        }
    }
    let rotated_tangent = material
        .tangent(&rotated_deformation)
        .expect("admissible deformation");
    for i in 0..DIM {
        for j in 0..DIM {
            for k in 0..DIM {
                for l in 0..DIM {
                    let mut expected = 0.0;
                    for m in 0..DIM {
                        for n in 0..DIM {
                            expected += rotation.0[i][m] * rotation.0[k][n] * tangent.0[m][j][n][l];
                        }
                    }
                    assert_close(
                        rotated_tangent.0[i][j][k][l],
                        expected,
                        1e-12,
                        "tangent rotates with Q",
                    );
                }
            }
        }
    }

    // Material rotation F -> F Q: E -> Q^T E Q, so the energy is unchanged.
    let material_rotated = deformation.matmul(&rotation);
    assert_close(
        material
            .strain_energy(&material_rotated)
            .expect("admissible deformation"),
        energy,
        1e-12,
        "energy under material rotation",
    );
}

#[test]
fn saint_venant_kirchhoff_is_frame_invariant() {
    check_svk_frame_invariance::<2>(rotation_2d(0.7));
    check_svk_frame_invariance::<3>(rotation_3d([1.0, 2.0, 3.0], 0.7));
}

fn check_svk_energy_gradient<const DIM: usize>() {
    let material = SaintVenantKirchhoff::<DIM>::new(2.0, 3.0).expect("valid Lame parameters");
    let deformation = sample_deformation::<DIM>();
    let direction = sample_tensor::<DIM>().scale(0.1);
    let h = 1e-6;
    let energy_plus = material
        .strain_energy(&deformation.add(&direction.scale(h)))
        .expect("admissible deformation");
    let energy_minus = material
        .strain_energy(&deformation.add(&direction.scale(-h)))
        .expect("admissible deformation");
    let gradient = (energy_plus - energy_minus) / (2.0 * h);
    assert_close(
        gradient,
        material
            .pk1_stress(&deformation)
            .expect("admissible deformation")
            .double_contract(&direction),
        1e-7,
        "PK1 as energy gradient",
    );
    // At small strain the energy matches the linearised expression
    // W = lambda (tr eps)^2 / 2 + mu eps : eps.
    let small = sample_deformation::<DIM>()
        .add(&Tensor2::identity().scale(-1.0))
        .scale(1e-3);
    let small_deformation = Tensor2::identity().add(&small);
    let finite_energy = material
        .strain_energy(&small_deformation)
        .expect("admissible deformation");
    let strain = small_strain(&small);
    let trace = strain.trace();
    let linearised = 0.5 * 2.0 * trace * trace + 3.0 * strain.double_contract(&strain);
    assert_close(
        finite_energy,
        linearised,
        1e-7,
        "strain energy at small strain",
    );
}

#[test]
fn saint_venant_kirchhoff_stress_is_the_energy_gradient() {
    check_svk_energy_gradient::<2>();
    check_svk_energy_gradient::<3>();
}

#[test]
fn saint_venant_kirchhoff_invalid_inputs_return_errors() {
    assert!(
        SaintVenantKirchhoff::<2>::new(f64::NAN, 1.0).is_err(),
        "non-finite lambda"
    );
    assert!(
        SaintVenantKirchhoff::<2>::new(1.0, 0.0).is_err(),
        "non-positive mu"
    );
    assert!(
        SaintVenantKirchhoff::<2>::new(-10.0, 1.0).is_err(),
        "negative bulk modulus"
    );
    let material = SaintVenantKirchhoff::<2>::new(2.5, 1.7).expect("valid Lame parameters");
    assert!(material.validate().is_ok());

    let singular = Tensor2::<2>::zero();
    let reversed = Tensor2::<2>::new([[-1.0, 0.0], [0.0, 1.0]]);
    let non_finite = Tensor2::<2>::new([[f64::NAN, 0.0], [0.0, 1.0]]);
    assert!(material.pk1_stress(&singular).is_err(), "J = 0");
    assert!(material.pk1_stress(&reversed).is_err(), "J < 0");
    assert!(material.pk1_stress(&non_finite).is_err(), "NaN");
    assert!(material.pk2_stress(&singular).is_err());
    assert!(material.tangent(&non_finite).is_err());
    assert!(material.strain_energy(&reversed).is_err());
    assert!(material.pk1_stress_and_tangent(&singular).is_err());

    // Young's modulus / Poisson ratio conversion matches the Lame closed form.
    let converted =
        SaintVenantKirchhoff::<3>::from_young_poisson(210.0, 0.3).expect("valid parameters");
    assert_close(converted.mu(), 210.0 / (2.0 * 1.3), 1e-10, "mu from E, nu");
    assert_close(
        converted.lambda(),
        210.0 * 0.3 / (1.3 * 0.4),
        1e-10,
        "lambda from E, nu",
    );
    assert!(SaintVenantKirchhoff::<3>::from_young_poisson(-1.0, 0.3).is_err());
    assert!(SaintVenantKirchhoff::<3>::from_young_poisson(210.0, 0.5).is_err());
}

// ---------------------------------------------------------------------------
// J2 elastoplasticity
// ---------------------------------------------------------------------------

fn check_j2_elastic_regime<const DIM: usize>() {
    // A yield stress far above the applied stress keeps the response elastic.
    let material = J2Plasticity::<DIM>::new(2.5, 1.7, 5.0, 1.0).expect("valid parameters");
    let linear = LinearElasticity::<DIM>::new(2.5, 1.7).expect("valid Lame parameters");
    let strain = SymmetricTensor2::from_symmetric_part(&sample_tensor::<DIM>().scale(0.01));
    let state = J2State::<DIM>::zero();
    let response = material
        .return_mapping(&strain, &state)
        .expect("finite strain");
    assert!(!response.yielded);
    assert_eq!(response.plastic_multiplier, 0.0);
    assert_eq!(response.dissipated_energy, 0.0);
    assert_eq!(response.state, state, "elastic response leaves the state");

    let expected = linear.stress(&strain);
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                response.stress.0[i][j],
                expected.0[i][j],
                TOL,
                "elastic stress",
            );
        }
    }
    let elastic_tangent = material.elastic_tangent();
    let linear_tangent = linear.tangent();
    for i in 0..DIM {
        for j in 0..DIM {
            for k in 0..DIM {
                for l in 0..DIM {
                    assert_close(
                        elastic_tangent.0[i][j][k][l],
                        linear_tangent.0[i][j][k][l],
                        TOL,
                        "elastic tangent",
                    );
                    assert_close(
                        response.tangent.0[i][j][k][l],
                        linear_tangent.0[i][j][k][l],
                        TOL,
                        "response tangent in the elastic regime",
                    );
                }
            }
        }
    }
    let stress = material.elastic_stress(&strain);
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(stress.0[i][j], expected.0[i][j], TOL, "elastic_stress");
        }
    }
}

#[test]
fn j2_elastic_regime_matches_linear_elasticity() {
    check_j2_elastic_regime::<2>();
    check_j2_elastic_regime::<3>();
}

fn check_j2_yield_surface_and_hardening<const DIM: usize>() {
    let (lambda, mu, yield_stress, hardening) = (2.5, 1.7, 0.5, 0.8);
    let material =
        J2Plasticity::<DIM>::new(lambda, mu, yield_stress, hardening).expect("valid parameters");
    let mut state = J2State::<DIM>::zero();
    let mut saw_plastic = false;
    for scale in [0.1, 0.2, 0.3, 0.25, 0.45] {
        let strain = SymmetricTensor2::from_symmetric_part(&sample_tensor::<DIM>().scale(scale));
        let response = material
            .return_mapping(&strain, &state)
            .expect("finite strain");
        let q = equivalent_stress(&response.stress);
        let radius = yield_stress + hardening * response.state.equivalent_plastic_strain;
        assert!(
            q <= radius + 1e-12,
            "DIM={DIM}: stress q={q} outside the yield surface {radius}"
        );
        if response.yielded {
            saw_plastic = true;
            assert_close(q, radius, 1e-10, "stress stays on the yield surface");
            assert_close(
                response.state.equivalent_plastic_strain,
                state.equivalent_plastic_strain + response.plastic_multiplier,
                1e-12,
                "equivalent plastic strain grows by the plastic multiplier",
            );
            assert_close(
                material.yield_function(&response.stress, &response.state),
                0.0,
                1e-10,
                "yield function vanishes after return mapping",
            );
            assert!(response.plastic_multiplier > 0.0);
        } else {
            assert_eq!(response.plastic_multiplier, 0.0);
            assert_eq!(response.state, state);
        }
        // Plastic flow is isochoric: the trace of the stress is purely elastic.
        assert_close(
            response.stress.trace(),
            (DIM as f64 * lambda + 2.0 * mu) * strain.trace(),
            1e-10,
            "trace preserved by the return mapping",
        );
        assert_close(
            response.state.plastic_strain.trace(),
            0.0,
            1e-12,
            "plastic strain is deviatoric",
        );
        state = response.state;
    }
    assert!(saw_plastic, "the loading history must yield");
    assert!(state.equivalent_plastic_strain > 0.0);
}

#[test]
fn j2_return_mapping_stays_on_the_yield_surface_and_hardens() {
    check_j2_yield_surface_and_hardening::<2>();
    check_j2_yield_surface_and_hardening::<3>();
}

fn check_j2_tangent<const DIM: usize>(
    material: &J2Plasticity<DIM>,
    strain: &SymmetricTensor2<DIM>,
    state: &J2State<DIM>,
    response: &J2Response<DIM>,
    direction: &SymmetricTensor2<DIM>,
) {
    assert!(response.yielded, "tangent check expects a plastic point");
    let analytic = response.tangent.double_contract_symmetric(direction);
    let h = 1e-7;
    let plus = material
        .return_mapping(&strain.add(&direction.scale(h)), state)
        .expect("finite strain")
        .stress;
    let minus = material
        .return_mapping(&strain.add(&direction.scale(-h)), state)
        .expect("finite strain")
        .stress;
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                (plus.0[i][j] - minus.0[i][j]) / (2.0 * h),
                analytic.0[i][j],
                1e-7,
                "J2 algorithmic tangent",
            );
        }
    }
}

fn check_j2_tangent_families<const DIM: usize>(hardening: f64) {
    let material = J2Plasticity::<DIM>::new(2.5, 1.7, 0.5, hardening).expect("valid parameters");
    let state = J2State::<DIM>::zero();
    let strain = SymmetricTensor2::from_symmetric_part(&sample_tensor::<DIM>().scale(0.2));
    let response = material
        .return_mapping(&strain, &state)
        .expect("finite strain");
    let direction = SymmetricTensor2::from_symmetric_part(&sample_tensor::<DIM>().scale(0.003));
    check_j2_tangent(&material, &strain, &state, &response, &direction);

    if hardening > 0.0 {
        // A second increment from a non-zero state: the tangent is taken with
        // the previous state frozen.
        let strain2 = strain.add(&direction.scale(2.0));
        let response2 = material
            .return_mapping(&strain2, &response.state)
            .expect("finite strain");
        let direction2 =
            SymmetricTensor2::from_symmetric_part(&sample_tensor::<DIM>().scale(0.002));
        check_j2_tangent(
            &material,
            &strain2,
            &response.state,
            &response2,
            &direction2,
        );
    }
}

#[test]
fn j2_algorithmic_tangent_matches_finite_differences() {
    check_j2_tangent_families::<2>(2.0);
    check_j2_tangent_families::<3>(2.0);
    check_j2_tangent_families::<2>(0.0);
    check_j2_tangent_families::<3>(0.0);
}

fn check_j2_uniaxial<const DIM: usize>(hardening: f64, axial: f64) {
    // Only the three-dimensional uniaxial state has the classical closed form.
    assert_eq!(DIM, 3);
    let (lambda, mu, yield_stress) = (2.5, 1.7, 0.5);
    let material =
        J2Plasticity::<3>::new(lambda, mu, yield_stress, hardening).expect("valid parameters");
    let young = mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);
    let poisson = lambda / (2.0 * (lambda + mu));

    let elastic_stress = young * axial;
    let (sigma, alpha) = if elastic_stress <= yield_stress {
        (elastic_stress, 0.0)
    } else if hardening > 0.0 {
        let sigma = (hardening * axial + yield_stress) / (1.0 + hardening / young);
        (sigma, (sigma - yield_stress) / hardening)
    } else {
        (yield_stress, axial - yield_stress / young)
    };
    let lateral = -poisson * sigma / young - alpha / 2.0;

    let mut strain = SymmetricTensor2::<3>::zero();
    strain.0[0][0] = axial;
    strain.0[1][1] = lateral;
    strain.0[2][2] = lateral;
    let response = material
        .return_mapping(&strain, &J2State::zero())
        .expect("finite strain");
    assert_close(response.stress.0[0][0], sigma, 1e-10, "axial stress");
    assert_close(response.stress.0[1][1], 0.0, 1e-10, "lateral stress 22");
    assert_close(response.stress.0[2][2], 0.0, 1e-10, "lateral stress 33");
    assert_close(
        response.state.equivalent_plastic_strain,
        alpha,
        1e-10,
        "uniaxial equivalent plastic strain",
    );
    assert_close(
        response.state.plastic_strain.0[0][0],
        alpha,
        1e-10,
        "axial plastic strain",
    );
    assert_close(
        response.state.plastic_strain.0[1][1],
        -alpha / 2.0,
        1e-10,
        "lateral plastic strain",
    );
}

#[test]
fn j2_uniaxial_tension_matches_the_known_solution() {
    for axial in [0.05, 0.2, 0.5] {
        check_j2_uniaxial::<3>(2.0, axial);
    }
    // Perfectly plastic limit: the stress saturates at the yield stress.
    for axial in [0.2, 0.5, 2.0] {
        check_j2_uniaxial::<3>(0.0, axial);
    }
}

#[test]
fn j2_perfectly_plastic_limit_and_radial_tangent() {
    let (lambda, mu, yield_stress) = (2.5, 1.7, 0.5);
    let perfect = J2Plasticity::<3>::new(lambda, mu, yield_stress, 0.0).expect("valid parameters");
    let strain = SymmetricTensor2::from_symmetric_part(&sample_tensor::<3>().scale(0.5));
    let response = perfect
        .return_mapping(&strain, &J2State::zero())
        .expect("finite strain");
    assert!(response.yielded);
    assert_close(
        equivalent_stress(&response.stress),
        yield_stress,
        1e-12,
        "perfectly plastic stress stays on the yield surface",
    );
    let mean = response.stress.trace() / 3.0;
    let mut deviator = response.stress;
    for i in 0..3 {
        deviator.0[i][i] -= mean;
    }
    // For perfect plasticity the radial tangent vanishes: C_ep : s = 0.
    let radial = response.tangent.double_contract(&deviator.as_tensor2());
    for i in 0..3 {
        for j in 0..3 {
            assert_close(radial.0[i][j], 0.0, 1e-12, "radial tangent vanishes");
        }
    }
    // A larger strain does not increase the stress.
    let larger = perfect
        .return_mapping(&strain.scale(2.0), &J2State::zero())
        .expect("finite strain");
    assert_close(
        equivalent_stress(&larger.stress),
        yield_stress,
        1e-12,
        "stress cannot exceed the yield stress",
    );

    // With hardening the radial tangent is 2 mu H / (3 mu + H) times s.
    let hardening = 2.0;
    let material =
        J2Plasticity::<3>::new(lambda, mu, yield_stress, hardening).expect("valid parameters");
    let response = material
        .return_mapping(&strain, &J2State::zero())
        .expect("finite strain");
    let mean = response.stress.trace() / 3.0;
    let mut deviator = response.stress;
    for i in 0..3 {
        deviator.0[i][i] -= mean;
    }
    let radial = response.tangent.double_contract(&deviator.as_tensor2());
    let factor = 2.0 * mu * hardening / (3.0 * mu + hardening);
    for i in 0..3 {
        for j in 0..3 {
            assert_close(
                radial.0[i][j],
                factor * deviator.0[i][j],
                1e-12,
                "hardening radial tangent",
            );
        }
    }
}

#[test]
fn j2_invalid_inputs_return_errors() {
    // Negative hardening modulus.
    assert!(
        J2Plasticity::<3>::new(2.5, 1.7, 0.5, -0.1).is_err(),
        "negative hardening"
    );
    // Negative yield stress.
    assert!(
        J2Plasticity::<3>::new(2.5, 1.7, -0.5, 0.1).is_err(),
        "negative yield stress"
    );
    // Invalid Lame parameters.
    assert!(J2Plasticity::<2>::new(1.0, 0.0, 0.5, 0.1).is_err());
    assert!(J2Plasticity::<2>::new(f64::NAN, 1.0, 0.5, 0.1).is_err());
    // Non-finite hardening or yield stress.
    assert!(J2Plasticity::<2>::new(2.5, 1.7, f64::INFINITY, 0.1).is_err());
    assert!(J2Plasticity::<2>::new(2.5, 1.7, 0.5, f64::NAN).is_err());

    let material = J2Plasticity::<2>::new(2.5, 1.7, 0.5, 0.1).expect("valid parameters");
    let state = J2State::<2>::zero();
    let non_finite = SymmetricTensor2::<2>([[f64::NAN, 0.0], [0.0, 0.0]]);
    assert!(material.return_mapping(&non_finite, &state).is_err());
    let infinite = SymmetricTensor2::<2>([[f64::INFINITY, 0.0], [0.0, 0.0]]);
    assert!(material.return_mapping(&infinite, &state).is_err());
    assert!(material.stress(&non_finite).is_err());

    // Invalid states.
    assert!(J2State::<2>::new(SymmetricTensor2::zero(), -1.0).is_err());
    assert!(J2State::<2>::new(SymmetricTensor2::zero(), f64::NAN).is_err());
    assert!(J2State::<2>::new(SymmetricTensor2([[f64::NAN, 0.0], [0.0, 0.0]]), 0.0).is_err());
}

#[test]
fn j2_dissipated_energy_is_non_negative_and_consistent() {
    let (lambda, mu, yield_stress, hardening) = (2.5, 1.7, 0.5, 2.0);
    let material =
        J2Plasticity::<3>::new(lambda, mu, yield_stress, hardening).expect("valid parameters");
    let mut state = J2State::<3>::zero();
    let mut total = 0.0;
    for scale in [0.2, 0.35, 0.1, 0.4, 0.05] {
        let strain = SymmetricTensor2::from_symmetric_part(&sample_tensor::<3>().scale(scale));
        let alpha_old = state.equivalent_plastic_strain;
        let response = material
            .return_mapping(&strain, &state)
            .expect("finite strain");
        assert!(
            response.dissipated_energy >= 0.0,
            "dissipated energy must be non-negative, got {}",
            response.dissipated_energy
        );
        let dg = response.plastic_multiplier;
        let q = equivalent_stress(&response.stress);
        // Plastic work of the increment minus the energy stored by hardening.
        let plastic_work = dg * (q + 1.5 * mu * dg);
        let stored = yield_stress * dg + hardening * (alpha_old * dg + 0.5 * dg * dg);
        assert_close(
            plastic_work - stored,
            response.dissipated_energy,
            1e-12,
            "dissipated energy = plastic work - stored hardening energy",
        );
        assert_close(
            response.dissipated_energy,
            0.5 * dg * dg * (3.0 * mu + hardening),
            1e-12,
            "closed-form dissipation",
        );
        total += response.dissipated_energy;
        state = response.state;
    }
    assert!(total > 0.0, "a plastic history must dissipate energy");

    // An elastic reload dissipates nothing and leaves the state untouched.
    let elastic_strain = SymmetricTensor2::from_symmetric_part(&sample_tensor::<3>().scale(0.05));
    let elastic = material
        .return_mapping(&elastic_strain, &state)
        .expect("finite strain");
    assert!(!elastic.yielded);
    assert_eq!(elastic.dissipated_energy, 0.0);
    assert_eq!(elastic.plastic_multiplier, 0.0);
    assert_eq!(elastic.state, state);
}

#[test]
fn nonlinear_materials_are_generic_over_the_scalar() {
    // St. Venant-Kirchhoff: f32 and f64 agree to single precision.
    let svk_32 = SaintVenantKirchhoff::<2, f32>::new(2.5, 1.7).expect("valid parameters");
    let svk_64 = SaintVenantKirchhoff::<2, f64>::new(2.5, 1.7).expect("valid parameters");
    let deformation_32 = Tensor2::<2, f32>::new([[1.05, 0.01], [0.02, 0.98]]);
    let deformation_64 = Tensor2::<2, f64>::new([[1.05, 0.01], [0.02, 0.98]]);
    let pk1_32 = svk_32.pk1_stress(&deformation_32).expect("admissible");
    let pk1_64 = svk_64.pk1_stress(&deformation_64).expect("admissible");
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (pk1_32.0[i][j] as f64 - pk1_64.0[i][j]).abs() < 1e-5,
                "f32 and f64 St. Venant-Kirchhoff stress disagree at ({i}, {j})"
            );
        }
    }

    // J2: the return mapping is generic over the scalar as well.
    let j2_32 = J2Plasticity::<2, f32>::new(2.5, 1.7, 0.5, 2.0).expect("valid parameters");
    let j2_64 = J2Plasticity::<2, f64>::new(2.5, 1.7, 0.5, 2.0).expect("valid parameters");
    let strain_32 = SymmetricTensor2::<2, f32>([[0.5, 0.2], [0.2, 0.4]]);
    let strain_64 = SymmetricTensor2::<2, f64>([[0.5, 0.2], [0.2, 0.4]]);
    let state_32 = J2State::<2, f32>::zero();
    let state_64 = J2State::<2, f64>::zero();
    let response_32 = j2_32.return_mapping(&strain_32, &state_32).expect("finite");
    let response_64 = j2_64.return_mapping(&strain_64, &state_64).expect("finite");
    assert_eq!(response_32.yielded, response_64.yielded);
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (response_32.stress.0[i][j] as f64 - response_64.stress.0[i][j]).abs() < 1e-4,
                "f32 and f64 J2 stress disagree at ({i}, {j})"
            );
        }
    }
    assert!(
        (response_32.state.equivalent_plastic_strain as f64
            - response_64.state.equivalent_plastic_strain)
            .abs()
            < 1e-4
    );
}

// ---------------------------------------------------------------------------
// Material-point Newton helper
// ---------------------------------------------------------------------------

#[test]
fn newton_solver_converges_on_a_nonlinear_system() {
    let options = NewtonOptions::<f64>::new(1e-12, 25).expect("valid options");
    // Root of x0^2 + x1 = 3 and x0 + x1^2 = 3, i.e. x0 = x1 = (-1 + sqrt 13)/2.
    let residual = |x: &Tensor1<2>| {
        Ok(Tensor1::new([
            x.0[0] * x.0[0] + x.0[1] - 3.0,
            x.0[0] + x.0[1] * x.0[1] - 3.0,
        ]))
    };
    let jacobian = |x: &Tensor1<2>| Ok(Tensor2::new([[2.0 * x.0[0], 1.0], [1.0, 2.0 * x.0[1]]]));
    let solution = newton_solve(Tensor1::new([1.0, 1.0]), &options, residual, jacobian)
        .expect("Newton must converge");
    let root = (-1.0 + 13.0_f64.sqrt()) / 2.0;
    assert_close(solution.solution.0[0], root, 1e-10, "root x0");
    assert_close(solution.solution.0[1], root, 1e-10, "root x1");
    assert!(
        solution.residual.norm() <= 1e-12,
        "final residual {} exceeds the tolerance",
        solution.residual.norm()
    );
    assert!(solution.iterations >= 1);
    assert!(solution.iterations <= 25);
}

#[test]
fn newton_solver_reports_failures() {
    // One iteration is not enough from a far initial guess.
    let options = NewtonOptions::<f64>::new(1e-14, 1).expect("valid options");
    let residual = |x: &Tensor1<1>| Ok(Tensor1::new([x.0[0] * x.0[0] - 2.0]));
    let jacobian = |x: &Tensor1<1>| Ok(Tensor2::new([[2.0 * x.0[0]]]));
    assert!(
        newton_solve(Tensor1::new([100.0]), &options, residual, jacobian).is_err(),
        "must report non-convergence"
    );

    // A singular Jacobian is rejected.
    let options = NewtonOptions::<f64>::new(1e-12, 10).expect("valid options");
    let residual = |x: &Tensor1<2>| {
        Ok(Tensor1::new([
            x.0[0] + x.0[1] - 1.0,
            2.0 * (x.0[0] + x.0[1]) - 2.0,
        ]))
    };
    let jacobian = |_: &Tensor1<2>| Ok(Tensor2::new([[1.0, 1.0], [2.0, 2.0]]));
    assert!(
        newton_solve(Tensor1::new([0.0, 0.0]), &options, residual, jacobian).is_err(),
        "singular Jacobian"
    );

    // A residual that returns an error or a non-finite value is propagated.
    let broken = |_: &Tensor1<1>| Ok(Tensor1::new([f64::NAN]));
    let identity = |_: &Tensor1<1>| Ok(Tensor2::new([[1.0]]));
    assert!(newton_solve(Tensor1::new([0.0]), &options, broken, identity).is_err());
}

#[test]
fn newton_options_are_validated() {
    assert!(
        NewtonOptions::<f64>::new(-1.0, 10).is_err(),
        "negative tolerance"
    );
    assert!(
        NewtonOptions::<f64>::new(0.0, 10).is_err(),
        "zero tolerance"
    );
    assert!(
        NewtonOptions::<f64>::new(f64::NAN, 10).is_err(),
        "NaN tolerance"
    );
    assert!(
        NewtonOptions::<f64>::new(1e-12, 0).is_err(),
        "zero iterations"
    );
    let options = NewtonOptions::<f64>::new(1e-12, 10).expect("valid options");
    assert_eq!(options.tolerance(), 1e-12);
    assert_eq!(options.max_iterations(), 10);
}

// Keep the Tensor4 import meaningful: the tangents are rank-4 tensors.
#[test]
fn tangents_are_rank_four_tensors() {
    let material = SaintVenantKirchhoff::<2>::new(2.5, 1.7).expect("valid parameters");
    let tangent: Tensor4<2> = material.tangent(&Tensor2::identity()).expect("admissible");
    assert_eq!(tangent, tangent.major_transpose());
}
