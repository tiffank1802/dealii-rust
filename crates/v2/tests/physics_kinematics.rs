//! Mechanics foundation of `v2::physics`: kinematics, invariants, second-order
//! tensor transformations and constitutive models.
//!
//! Every case is checked against a hand-computed value, an exact identity or a
//! finite-difference reference. Tolerances are absolute unless a test states a
//! relative bound.

use dealii_rust_v2::base::{SymmetricTensor2, Tensor1, Tensor2};
use dealii_rust_v2::physics::{
    Tensor4,
    invariants::{
        i1, i1_derivative, i2, i2_derivative, i3, i3_derivative, invariants,
        invariants_and_derivatives,
    },
    kinematics::{
        almansi_strain, cofactor, deformation_gradient, green_lagrange_strain, inverse, jacobian,
        left_cauchy_green, rate_of_deformation, right_cauchy_green, small_strain, spin_tensor,
        velocity_gradient,
    },
    materials::{LinearElasticity, NeoHookean},
    transformations::{
        basis_transformation, basis_transformation_symmetric, contravariant, covariant,
        nansons_formula, piola,
    },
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

fn check_second_order_agreement<const DIM: usize>() {
    let h = sample_tensor::<DIM>().scale(0.1);
    let norm_h = frobenius(&h);
    let mut previous = f64::INFINITY;
    for &t in &[1e-2, 5e-3] {
        let grad_u = h.scale(t);
        let small = small_strain(&grad_u);
        let green = green_lagrange_strain(&deformation_gradient(&grad_u));
        let difference = frobenius(&mat_sub(&green.as_tensor2(), &small.as_tensor2()));
        // E - epsilon = 0.5 * H^T H, hence the quadratic bound.
        assert!(
            difference <= 0.5 * norm_h * norm_h * t * t + 1e-15,
            "DIM={DIM}: Green-Lagrange and small strain differ by {difference} at t={t}"
        );
        if previous.is_finite() {
            assert!(
                (previous / difference - 4.0).abs() < 0.2,
                "DIM={DIM}: expected quadratic convergence, ratio {}",
                previous / difference
            );
        }
        previous = difference;
    }
}

#[test]
fn small_strain_and_green_lagrange_agree_to_second_order() {
    check_second_order_agreement::<2>();
    check_second_order_agreement::<3>();
}

fn check_stress_symmetry<const DIM: usize>() {
    let material = NeoHookean::<DIM>::new(2.0, 3.0).expect("valid Lame parameters");
    let f = sample_deformation::<DIM>();
    let p = material.pk1_stress(&f).expect("admissible deformation");
    // The first Piola-Kirchhoff stress is not symmetric, but F S F^T and
    // P F^T are for a hyperelastic material.
    let kirchhoff = p.matmul(&f.transpose());
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                kirchhoff.0[i][j],
                kirchhoff.0[j][i],
                1e-12,
                "Kirchhoff stress symmetry",
            );
        }
    }
    let jac = jacobian(&f).expect("positive Jacobian");
    let cauchy = material.cauchy_stress(&f).expect("admissible deformation");
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                cauchy.0[i][j],
                kirchhoff.0[i][j] / jac,
                1e-12,
                "Cauchy stress",
            );
        }
    }
    let second = material.pk2_stress(&f).expect("admissible deformation");
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                second.0[i][j],
                second.0[j][i],
                1e-12,
                "second Piola-Kirchhoff symmetry",
            );
        }
    }
    // The combined stress/tangent evaluation agrees with the separate ones.
    let tangent = material.tangent(&f).expect("admissible deformation");
    let (p_combined, tangent_combined) = material
        .pk1_stress_and_tangent(&f)
        .expect("admissible deformation");
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(p_combined.0[i][j], p.0[i][j], TOL, "combined PK1");
            for k in 0..DIM {
                for l in 0..DIM {
                    assert_close(
                        tangent_combined.0[i][j][k][l],
                        tangent.0[i][j][k][l],
                        TOL,
                        "combined tangent",
                    );
                }
            }
        }
    }
    // The reference configuration stores no energy.
    assert_close(
        material
            .strain_energy(&Tensor2::<DIM>::identity())
            .expect("identity is admissible"),
        0.0,
        TOL,
        "energy at F = I",
    );
    // Young's modulus / Poisson ratio conversion matches the closed form.
    let converted = NeoHookean::<DIM>::from_young_poisson(210.0, 0.3).expect("valid parameters");
    assert_close(
        converted.mu(),
        210.0 / (2.0 * 1.3),
        1e-10,
        "Neo-Hookean mu from E, nu",
    );
    assert_close(
        converted.lambda(),
        210.0 * 0.3 / (1.3 * 0.4),
        1e-10,
        "Neo-Hookean lambda from E, nu",
    );
}

#[test]
fn hyperelastic_stress_is_symmetric() {
    check_stress_symmetry::<2>();
    check_stress_symmetry::<3>();
}

fn uniaxial_strain<const DIM: usize>(value: f64) -> SymmetricTensor2<DIM> {
    let mut data = [[0.0; DIM]; DIM];
    data[0][0] = value;
    SymmetricTensor2(data)
}

fn check_uniaxial_strain<const DIM: usize>() {
    let (lambda, mu) = (2.5, 1.7);
    let material = LinearElasticity::<DIM>::new(lambda, mu).expect("valid Lame parameters");
    let value = 1e-3;
    let strain = uniaxial_strain::<DIM>(value);
    let stress = material.stress(&strain);
    assert_close(
        stress.0[0][0],
        (lambda + 2.0 * mu) * value,
        TOL,
        "axial stress",
    );
    for i in 1..DIM {
        assert_close(stress.0[i][i], lambda * value, TOL, "lateral stress");
    }
    for i in 0..DIM {
        for j in 0..DIM {
            if i != j {
                assert_close(stress.0[i][j], 0.0, TOL, "shear stress");
            }
        }
    }
    // The consistent tangent must reproduce the stress.
    let from_tangent = material.tangent().double_contract_symmetric(&strain);
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                from_tangent.0[i][j],
                stress.0[i][j],
                TOL,
                "tangent-stress consistency",
            );
        }
    }
    // The combined evaluation agrees with the separate ones.
    let (stress_combined, tangent_combined) = material.stress_and_tangent(&strain);
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                stress_combined.0[i][j],
                stress.0[i][j],
                TOL,
                "combined stress",
            );
            for k in 0..DIM {
                for l in 0..DIM {
                    assert_close(
                        tangent_combined.0[i][j][k][l],
                        material.tangent().0[i][j][k][l],
                        TOL,
                        "combined tangent",
                    );
                }
            }
        }
    }
    // Energy identity W = sigma : epsilon / 2 for linear elasticity.
    assert_close(
        material.strain_energy(&strain),
        0.5 * stress.double_contract(&strain),
        TOL,
        "strain energy",
    );
    assert!(material.validate().is_ok());
    // Young's modulus / Poisson ratio conversion matches the closed form.
    let converted =
        LinearElasticity::<DIM>::from_young_poisson(210.0, 0.3).expect("valid parameters");
    assert_close(converted.mu(), 210.0 / (2.0 * 1.3), 1e-10, "mu from E, nu");
    assert_close(
        converted.lambda(),
        210.0 * 0.3 / (1.3 * 0.4),
        1e-10,
        "lambda from E, nu",
    );
}

#[test]
fn analytic_uniaxial_strain_stress_matches_lame_formula() {
    check_uniaxial_strain::<2>();
    check_uniaxial_strain::<3>();
}

fn check_linear_tangent<const DIM: usize>() {
    let material = LinearElasticity::<DIM>::new(2.5, 1.7).expect("valid Lame parameters");
    let strain = SymmetricTensor2::from_symmetric_part(&sample_tensor::<DIM>().scale(1e-2));
    let direction = SymmetricTensor2::from_symmetric_part(&sample_tensor::<DIM>().scale(2e-2));
    let analytic = material.tangent().double_contract_symmetric(&direction);
    let h = 1e-6;
    let plus = SymmetricTensor2::from_symmetric_part(
        &strain.as_tensor2().add(&direction.as_tensor2().scale(h)),
    );
    let minus = SymmetricTensor2::from_symmetric_part(
        &strain.as_tensor2().add(&direction.as_tensor2().scale(-h)),
    );
    let finite_difference = material
        .stress(&plus)
        .as_tensor2()
        .add(&material.stress(&minus).as_tensor2().scale(-1.0))
        .scale(0.5 / h);
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                finite_difference.0[i][j],
                analytic.0[i][j],
                1e-8,
                "linear elasticity tangent",
            );
        }
    }
}

fn check_neo_hookean_tangent<const DIM: usize>() {
    let material = NeoHookean::<DIM>::new(2.0, 3.0).expect("valid Lame parameters");
    let f = sample_deformation::<DIM>();
    let direction = sample_tensor::<DIM>().scale(0.1);
    let tangent = material.tangent(&f).expect("admissible deformation");
    let analytic = tangent.double_contract(&direction);
    let h = 1e-6;
    let plus = material
        .pk1_stress(&f.add(&direction.scale(h)))
        .expect("admissible deformation");
    let minus = material
        .pk1_stress(&f.add(&direction.scale(-h)))
        .expect("admissible deformation");
    let finite_difference = plus.add(&minus.scale(-1.0)).scale(0.5 / h);
    for i in 0..DIM {
        for j in 0..DIM {
            assert_close(
                finite_difference.0[i][j],
                analytic.0[i][j],
                1e-8,
                &format!("neo-Hookean tangent ({i}, {j})"),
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
                        1e-12,
                        "neo-Hookean major symmetry",
                    );
                }
            }
        }
    }
    // The first Piola-Kirchhoff stress is the gradient of the strain energy.
    let energy_plus = material
        .strain_energy(&f.add(&direction.scale(h)))
        .expect("admissible deformation");
    let energy_minus = material
        .strain_energy(&f.add(&direction.scale(-h)))
        .expect("admissible deformation");
    let energy_gradient = (energy_plus - energy_minus) / (2.0 * h);
    assert_close(
        energy_gradient,
        material
            .pk1_stress(&f)
            .expect("admissible deformation")
            .double_contract(&direction),
        1e-7,
        "PK1 as energy gradient",
    );
}

#[test]
fn finite_difference_tangent_matches_analytic_tangent() {
    check_linear_tangent::<2>();
    check_linear_tangent::<3>();
    check_neo_hookean_tangent::<2>();
    check_neo_hookean_tangent::<3>();
}

fn check_frame_invariance<const DIM: usize>(q: Tensor2<DIM>) {
    let f = sample_deformation::<DIM>();
    let material = NeoHookean::<DIM>::new(2.0, 3.0).expect("valid Lame parameters");
    let c = right_cauchy_green(&f);
    let b = left_cauchy_green(&f);
    let e = green_lagrange_strain(&f);
    let energy = material.strain_energy(&f).expect("admissible deformation");
    let reference = invariants(&c.as_tensor2());

    // Material rotation F -> F Q: C -> Q^T C Q, so the invariants of C and the
    // energy are unchanged.
    let f_right = f.matmul(&q);
    let c_right = right_cauchy_green(&f_right);
    let expected_c = q.transpose().matmul(&c.as_tensor2()).matmul(&q);
    assert!(
        frobenius(&mat_sub(&c_right.as_tensor2(), &expected_c)) < TOL,
        "DIM={DIM}: C does not rotate as Q^T C Q"
    );
    let rotated = invariants(&c_right.as_tensor2());
    assert_close(rotated.i1, reference.i1, TOL, "I1 under material rotation");
    assert_close(rotated.i2, reference.i2, TOL, "I2 under material rotation");
    assert_close(rotated.i3, reference.i3, TOL, "I3 under material rotation");
    assert_close(
        material
            .strain_energy(&f_right)
            .expect("admissible deformation"),
        energy,
        1e-12,
        "energy under material rotation",
    );
    let e_right = green_lagrange_strain(&f_right);
    let expected_e = q.transpose().matmul(&e.as_tensor2()).matmul(&q);
    assert!(
        frobenius(&mat_sub(&e_right.as_tensor2(), &expected_e)) < TOL,
        "DIM={DIM}: Green-Lagrange strain does not rotate as Q^T E Q"
    );

    // Spatial rotation F -> Q F: b -> Q b Q^T, same invariants and energy.
    let f_left = q.matmul(&f);
    let b_left = left_cauchy_green(&f_left);
    let expected_b = q.matmul(&b.as_tensor2()).matmul(&q.transpose());
    assert!(
        frobenius(&mat_sub(&b_left.as_tensor2(), &expected_b)) < TOL,
        "DIM={DIM}: b does not rotate as Q b Q^T"
    );
    let rotated_b = invariants(&b_left.as_tensor2());
    let reference_b = invariants(&b.as_tensor2());
    assert_close(
        rotated_b.i1,
        reference_b.i1,
        TOL,
        "I1 under spatial rotation",
    );
    assert_close(
        rotated_b.i2,
        reference_b.i2,
        TOL,
        "I2 under spatial rotation",
    );
    assert_close(
        rotated_b.i3,
        reference_b.i3,
        TOL,
        "I3 under spatial rotation",
    );
    assert_close(
        material
            .strain_energy(&f_left)
            .expect("admissible deformation"),
        energy,
        1e-12,
        "energy under spatial rotation",
    );
}

#[test]
fn frame_invariance_of_strains_invariants_and_energy() {
    check_frame_invariance::<2>(rotation_2d(0.7));
    check_frame_invariance::<3>(rotation_3d([1.0, 2.0, 3.0], 0.7));
}

#[test]
fn invalid_deformation_gradients_return_errors() {
    let singular = Tensor2::<2>::zero();
    assert!(jacobian(&singular).is_err(), "J = 0 must be rejected");
    let reversed = Tensor2::<2>::new([[-1.0, 0.0], [0.0, 1.0]]);
    assert!(jacobian(&reversed).is_err(), "J < 0 must be rejected");
    let non_finite = Tensor2::<2>::new([[f64::NAN, 0.0], [0.0, 1.0]]);
    assert!(
        jacobian(&non_finite).is_err(),
        "NaN entries must be rejected"
    );
    let infinite = Tensor2::<3>::new([[1.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0], [0.0, 0.0, 1.0]]);
    assert!(
        jacobian(&infinite).is_err(),
        "infinite entries must be rejected"
    );

    assert!(inverse(&singular).is_err());
    assert!(cofactor(&singular).is_err());
    assert!(almansi_strain(&singular).is_err());

    let material = NeoHookean::<2>::new(1.0, 1.0).expect("valid Lame parameters");
    assert!(material.pk1_stress(&singular).is_err());
    assert!(material.tangent(&singular).is_err());
    assert!(material.strain_energy(&reversed).is_err());
    assert!(material.cauchy_stress(&non_finite).is_err());

    let identity = Tensor2::<2>::identity();
    assert!(contravariant::pull_back(&identity, &singular).is_err());
    assert!(covariant::push_forward(&identity, &singular).is_err());
    assert!(piola::push_forward(&identity, &reversed).is_err());
    assert!(piola::pull_back(&identity, &singular).is_err());
}

fn check_invariant_values<const DIM: usize>() {
    let a = sample_tensor::<DIM>();
    let all = invariants(&a);
    assert_close(all.i1, i1(&a), TOL, "I1 accessor");
    assert_close(all.i2, i2(&a), TOL, "I2 accessor");
    assert_close(all.i3, i3(&a), TOL, "I3 accessor");
    assert_close(all.i1, a.trace(), TOL, "I1 = trace");
    assert_close(all.i3, a.determinant(), TOL, "I3 = determinant");

    let direction = sample_deformation::<DIM>();
    let h = 1e-6;
    let plus = a.add(&direction.scale(h));
    let minus = a.add(&direction.scale(-h));
    let finite_difference =
        |f: fn(&Tensor2<DIM>) -> f64, derivative: &Tensor2<DIM>, label: &str| {
            let fd = (f(&plus) - f(&minus)) / (2.0 * h);
            let analytic = derivative.double_contract(&direction);
            assert_close(fd, analytic, 1e-6, label);
        };
    finite_difference(i1, &i1_derivative::<DIM, f64>(), "dI1/dA");
    finite_difference(i2, &i2_derivative(&a), "dI2/dA");
    finite_difference(i3, &i3_derivative(&a).expect("invertible tensor"), "dI3/dA");

    let (values, derivatives) = invariants_and_derivatives(&a).expect("invertible tensor");
    assert_close(values.i1, all.i1, TOL, "combined I1");
    assert_close(values.i2, all.i2, TOL, "combined I2");
    assert_close(values.i3, all.i3, TOL, "combined I3");
    let d1 = derivatives.d_i1.double_contract(&direction);
    let d2 = derivatives.d_i2.double_contract(&direction);
    let d3 = derivatives.d_i3.double_contract(&direction);
    assert_close(
        d1,
        i1_derivative::<DIM, f64>().double_contract(&direction),
        TOL,
        "combined dI1",
    );
    assert_close(
        d2,
        i2_derivative(&a).double_contract(&direction),
        TOL,
        "combined dI2",
    );
    assert_close(
        d3,
        i3_derivative(&a)
            .expect("invertible tensor")
            .double_contract(&direction),
        TOL,
        "combined dI3",
    );
}

#[test]
fn invariants_match_hand_computed_values_and_derivatives() {
    // Diagonal 3x3: I1 = 9, I2 = 2*3 + 3*4 + 4*2 = 26, I3 = 24.
    let diagonal = Tensor2::<3>::new([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]);
    let inv = invariants(&diagonal);
    assert_close(inv.i1, 9.0, TOL, "diagonal I1");
    assert_close(inv.i2, 26.0, TOL, "diagonal I2");
    assert_close(inv.i3, 24.0, TOL, "diagonal I3");

    // General 3x3: trace 11, I2 = (11^2 - 59)/2 = 31, determinant 22.
    let general = Tensor2::<3>::new([[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [1.0, 0.0, 6.0]]);
    let inv = invariants(&general);
    assert_close(inv.i1, 11.0, TOL, "general I1");
    assert_close(inv.i2, 31.0, TOL, "general I2");
    assert_close(inv.i3, 22.0, TOL, "general I3");

    // 2x2: I2 equals the determinant.
    let planar = Tensor2::<2>::new([[1.0, 2.0], [3.0, 4.0]]);
    let inv = invariants(&planar);
    assert_close(inv.i1, 5.0, TOL, "planar I1");
    assert_close(inv.i2, -2.0, TOL, "planar I2");
    assert_close(inv.i3, -2.0, TOL, "planar I3");

    check_invariant_values::<2>();
    check_invariant_values::<3>();
}

fn check_transformations<const DIM: usize>() {
    let f = sample_deformation::<DIM>();
    let t = sample_tensor::<DIM>();
    let s = SymmetricTensor2::from_symmetric_part(&t);
    let inverse_transpose = inverse(&f).expect("invertible").transpose();

    // Contravariant: F T F^T.
    let pushed = contravariant::push_forward(&t, &f);
    let contravariant_push = f.matmul(&t).matmul(&f.transpose());
    let expected = contravariant_push;
    assert!(
        frobenius(&mat_sub(&pushed, &expected)) < TOL,
        "contravariant push-forward"
    );
    let pulled = contravariant::pull_back(&pushed, &f).expect("invertible");
    assert!(
        frobenius(&mat_sub(&pulled, &t)) < TOL,
        "contravariant round trip"
    );
    let pushed_symmetric = contravariant::push_forward_symmetric(&s, &f);
    let expected_symmetric = expected.symmetrize();
    assert!(
        frobenius(&mat_sub(
            &pushed_symmetric.as_tensor2(),
            &expected_symmetric.as_tensor2()
        )) < TOL,
        "contravariant symmetric push-forward"
    );
    let pulled_symmetric =
        contravariant::pull_back_symmetric(&pushed_symmetric, &f).expect("invertible");
    assert!(
        frobenius(&mat_sub(&pulled_symmetric.as_tensor2(), &s.as_tensor2())) < TOL,
        "contravariant symmetric round trip"
    );

    // Covariant: F^-T T F^-1.
    let pushed = covariant::push_forward(&t, &f).expect("invertible");
    let expected = inverse_transpose
        .matmul(&t)
        .matmul(&inverse_transpose.transpose());
    assert!(
        frobenius(&mat_sub(&pushed, &expected)) < TOL,
        "covariant push-forward"
    );
    let pulled = covariant::pull_back(&pushed, &f);
    assert!(
        frobenius(&mat_sub(&pulled, &t)) < TOL,
        "covariant round trip"
    );
    let pushed_symmetric = covariant::push_forward_symmetric(&s, &f).expect("invertible");
    let pulled_symmetric = covariant::pull_back_symmetric(&pushed_symmetric, &f);
    assert!(
        frobenius(&mat_sub(&pulled_symmetric.as_tensor2(), &s.as_tensor2())) < TOL,
        "covariant symmetric round trip"
    );

    // Piola: J^-1 F T F^T and its inverse J F^-1 T F^-T.
    let j = jacobian(&f).expect("positive Jacobian");
    let pushed = piola::push_forward(&t, &f).expect("admissible deformation");
    assert!(
        frobenius(&mat_sub(&pushed, &contravariant_push.scale(1.0 / j))) < TOL,
        "Piola push-forward"
    );
    let pulled = piola::pull_back(&pushed, &f).expect("admissible deformation");
    assert!(frobenius(&mat_sub(&pulled, &t)) < TOL, "Piola round trip");
    let pushed_symmetric = piola::push_forward_symmetric(&s, &f).expect("admissible deformation");
    let pulled_symmetric = piola::pull_back_symmetric(&pushed_symmetric, &f).expect("admissible");
    assert!(
        frobenius(&mat_sub(&pulled_symmetric.as_tensor2(), &s.as_tensor2())) < TOL,
        "Piola symmetric round trip"
    );

    // Basis transformation is the contravariant push-forward.
    let basis = basis_transformation(&t, &f);
    assert!(frobenius(&mat_sub(&basis, &f.matmul(&t).matmul(&f.transpose()))) < TOL);
    let basis_symmetric = basis_transformation_symmetric(&s, &f);
    assert!(
        frobenius(&mat_sub(
            &basis_symmetric.as_tensor2(),
            &expected_symmetric.as_tensor2()
        )) < TOL
    );

    // Nanson's formula: n da/dA = cof(F) N.
    let mut normal = [0.0; DIM];
    normal[0] = 1.0;
    if DIM > 1 {
        normal[1] = 0.5;
    }
    if DIM > 2 {
        normal[2] = -0.25;
    }
    let n = Tensor1(normal);
    let transformed = nansons_formula(n, &f).expect("invertible");
    let expected_normal = cofactor(&f).expect("invertible").matvec(n);
    for i in 0..DIM {
        assert_close(
            transformed.0[i],
            expected_normal.0[i],
            TOL,
            "Nanson's formula",
        );
    }
}

#[test]
fn tensor_transformations_push_forward_and_pull_back() {
    check_transformations::<2>();
    check_transformations::<3>();
}

fn check_kinematics_identities<const DIM: usize>() {
    let f = sample_deformation::<DIM>();
    let identity = Tensor2::<DIM>::identity();

    let c = right_cauchy_green(&f);
    let expected_c = f.transpose().matmul(&f);
    assert!(
        frobenius(&mat_sub(&c.as_tensor2(), &expected_c)) < TOL,
        "C = F^T F"
    );
    let b = left_cauchy_green(&f);
    let expected_b = f.matmul(&f.transpose());
    assert!(
        frobenius(&mat_sub(&b.as_tensor2(), &expected_b)) < TOL,
        "b = F F^T"
    );
    let e = green_lagrange_strain(&f);
    let expected_e = c
        .as_tensor2()
        .add(&identity.scale(-1.0))
        .scale(0.5)
        .symmetrize();
    assert!(
        frobenius(&mat_sub(&e.as_tensor2(), &expected_e.as_tensor2())) < TOL,
        "E = (C - I) / 2"
    );

    let j = jacobian(&f).expect("positive Jacobian");
    assert_close(j, f.determinant(), TOL, "J = det F");
    let inv = inverse(&f).expect("invertible");
    assert!(
        frobenius(&mat_sub(&inv.matmul(&f), &identity)) < 1e-12,
        "F^-1 F = I"
    );
    let cof = cofactor(&f).expect("invertible");
    assert!(
        frobenius(&mat_sub(&cof.matmul(&f.transpose()), &identity.scale(j))) < 1e-12,
        "cof(F) F^T = J I"
    );

    let almansi = almansi_strain(&f).expect("invertible");
    let inverse_transpose = inv.transpose();
    let expected_almansi = identity
        .add(&inverse_transpose.matmul(&inv).scale(-1.0))
        .scale(0.5)
        .symmetrize();
    assert!(
        frobenius(&mat_sub(
            &almansi.as_tensor2(),
            &expected_almansi.as_tensor2()
        )) < TOL,
        "e = (I - F^-T F^-1) / 2"
    );

    // Velocity gradient decomposition l = d + w.
    let rate = sample_tensor::<DIM>().scale(0.01);
    let l = velocity_gradient(&f, &rate).expect("invertible");
    let expected_l = rate.matmul(&inv);
    assert!(frobenius(&mat_sub(&l, &expected_l)) < TOL, "l = dF/dt F^-1");
    let d = rate_of_deformation(&f, &rate).expect("invertible");
    let w = spin_tensor(&f, &rate).expect("invertible");
    assert!(
        frobenius(&mat_sub(&d.as_tensor2().add(&w), &l)) < TOL,
        "l = d + w"
    );
    let expected_d = l.symmetrize();
    assert!(
        frobenius(&mat_sub(&d.as_tensor2(), &expected_d.as_tensor2())) < TOL,
        "d = sym(l)"
    );
    let expected_w = l.add(&l.transpose().scale(-1.0)).scale(0.5);
    assert!(frobenius(&mat_sub(&w, &expected_w)) < TOL, "w = skew(l)");
}

#[test]
fn kinematics_identities_hold_in_2d_and_3d() {
    check_kinematics_identities::<2>();
    check_kinematics_identities::<3>();
}

#[test]
fn mechanics_are_generic_over_the_scalar() {
    let grad_32 = Tensor2::<2, f32>::new([[0.01, 0.02], [-0.03, 0.04]]);
    let grad_64 = Tensor2::<2, f64>::new([[0.01, 0.02], [-0.03, 0.04]]);
    let c_32 = right_cauchy_green(&deformation_gradient(&grad_32));
    let c_64 = right_cauchy_green(&deformation_gradient(&grad_64));
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (c_32.0[i][j] as f64 - c_64.0[i][j]).abs() < 1e-6,
                "f32 and f64 kinematics disagree at ({i}, {j})"
            );
        }
    }

    // Material models are generic over every `MaterialScalar`, including f32.
    let material_32 = NeoHookean::<2, f32>::new(2.0, 3.0).expect("valid Lame parameters");
    let material_64 = NeoHookean::<2, f64>::new(2.0, 3.0).expect("valid Lame parameters");
    let p_32 = material_32
        .pk1_stress(&Tensor2::<2, f32>::new([[1.05, 0.01], [0.06, 1.10]]))
        .expect("admissible deformation");
    let p_64 = material_64
        .pk1_stress(&Tensor2::<2, f64>::new([[1.05, 0.01], [0.06, 1.10]]))
        .expect("admissible deformation");
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (p_32.0[i][j] as f64 - p_64.0[i][j]).abs() < 1e-5,
                "f32 and f64 Neo-Hookean stress disagree at ({i}, {j})"
            );
        }
    }
}

#[test]
fn tensor4_identities() {
    let a = sample_tensor::<3>();
    let symmetric = SymmetricTensor2::from_symmetric_part(&a);

    let identity = Tensor4::<3>::identity();
    assert!(frobenius(&mat_sub(&identity.double_contract(&a), &a)) < TOL);

    let symmetric_identity = Tensor4::<3>::symmetric_identity();
    let symmetrized = symmetric_identity.double_contract(&a);
    assert!(
        frobenius(&mat_sub(&symmetrized, &a.symmetrize().as_tensor2())) < TOL,
        "S : A = sym(A)"
    );
    let preserved = symmetric_identity.double_contract_symmetric(&symmetric);
    assert!(
        frobenius(&mat_sub(&preserved, &symmetric.as_tensor2())) < TOL,
        "S : eps = eps"
    );

    let outer = Tensor4::outer_product(&a, &a);
    let expected = a.scale(a.double_contract(&a));
    assert!(
        frobenius(&mat_sub(&outer.double_contract(&a), &expected)) < TOL,
        "(a (x) a) : a = (a : a) a"
    );
    let major = outer.major_transpose();
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    assert_close(
                        outer.0[i][j][k][l],
                        major.0[k][l][i][j],
                        TOL,
                        "major transpose",
                    );
                }
            }
        }
    }

    // Algebraic constructors and combinators.
    assert_eq!(Tensor4::<3>::zero(), Tensor4::<3>::default());
    assert_eq!(Tensor4::<3>::new(identity.0), identity);
    let doubled = identity.add(&identity);
    assert!(
        frobenius(&mat_sub(&doubled.double_contract(&a), &a.scale(2.0))) < TOL,
        "(I + I) : A = 2 A"
    );
    let scaled = identity.scale(0.5);
    assert!(
        frobenius(&mat_sub(&scaled.double_contract(&a), &a.scale(0.5))) < TOL,
        "(0.5 I) : A = 0.5 A"
    );
}
