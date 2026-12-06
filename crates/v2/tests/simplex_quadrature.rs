//! Simplex quadrature: the rules constructed through `Quadrature::simplex`
//! integrate the reference triangle and tetrahedron exactly up to the
//! requested degree, and unsupported degrees are rejected.

use dealii_rust_v2::base::Quadrature;

fn factorial(n: usize) -> f64 {
    (2..=n).map(|k| k as f64).product::<f64>().max(1.0)
}

/// Exact `∫_{triangle} x^a y^b dA` over `{x, y >= 0, x + y <= 1}`.
fn exact_triangle(a: usize, b: usize) -> f64 {
    factorial(a) * factorial(b) / factorial(a + b + 2)
}

/// Exact `∫_{tetrahedron} x^a y^b z^c dV` over `{x, y, z >= 0, x + y + z <= 1}`.
fn exact_tetrahedron(a: usize, b: usize, c: usize) -> f64 {
    factorial(a) * factorial(b) * factorial(c) / factorial(a + b + c + 3)
}

fn triangle_moment(quad: &Quadrature<2>, a: usize, b: usize) -> f64 {
    quad.points()
        .iter()
        .zip(quad.weights())
        .map(|(p, &w)| w * p.0[0].powi(a as i32) * p.0[1].powi(b as i32))
        .sum()
}

fn tetrahedron_moment(quad: &Quadrature<3>, a: usize, b: usize, c: usize) -> f64 {
    quad.points()
        .iter()
        .zip(quad.weights())
        .map(|(p, &w)| w * p.0[0].powi(a as i32) * p.0[1].powi(b as i32) * p.0[2].powi(c as i32))
        .sum()
}

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-14, "{actual} != {expected}");
}

#[test]
fn triangle_rules_integrate_quadratics_exactly() {
    for degree in [1, 2] {
        let quad: Quadrature<2> = Quadrature::<2>::simplex(degree).unwrap();
        assert_eq!(quad.weights().iter().sum::<f64>(), 0.5);
        for a in 0..=degree {
            for b in 0..=(degree - a) {
                assert_close(triangle_moment(&quad, a, b), exact_triangle(a, b));
            }
        }
        // Degree-1 rules are not exact for quadratics in general.
        if degree == 1 {
            assert!((triangle_moment(&quad, 2, 0) - exact_triangle(2, 0)).abs() > 1e-3);
        }
    }
}

#[test]
fn tetrahedron_rules_integrate_quadratics_exactly() {
    for degree in [1, 2] {
        let quad: Quadrature<3> = Quadrature::<3>::simplex(degree).unwrap();
        assert_close(quad.weights().iter().sum::<f64>(), 1.0 / 6.0);
        for a in 0..=degree {
            for b in 0..=(degree - a) {
                for c in 0..=(degree - a - b) {
                    assert_close(
                        tetrahedron_moment(&quad, a, b, c),
                        exact_tetrahedron(a, b, c),
                    );
                }
            }
        }
        if degree == 1 {
            assert!((tetrahedron_moment(&quad, 2, 0, 0) - exact_tetrahedron(2, 0, 0)).abs() > 1e-3);
        }
    }
}

#[test]
fn one_dimensional_simplex_rules_integrate_polynomials() {
    for degree in [1, 2] {
        let quad: Quadrature<1> = Quadrature::<1>::simplex(degree).unwrap();
        assert_close(quad.weights().iter().sum::<f64>(), 1.0);
        for a in 0..=degree {
            let moment: f64 = quad
                .points()
                .iter()
                .zip(quad.weights())
                .map(|(p, &w)| w * p.0[0].powi(a as i32))
                .sum();
            assert_close(moment, 1.0 / (a as f64 + 1.0));
        }
    }
}

#[test]
fn higher_dimensional_simplex_rules_integrate_quadratics() {
    // The generic degree-2 construction (centroid plus vertices) is exact on
    // any simplex: check the 4-simplex volume and the x_0^2 moment.
    let quad: Quadrature<4> = Quadrature::<4>::simplex(2).unwrap();
    assert_close(quad.weights().iter().sum::<f64>(), 1.0 / 24.0);
    let x0_sq: f64 = quad
        .points()
        .iter()
        .zip(quad.weights())
        .map(|(p, &w)| w * p.0[0] * p.0[0])
        .sum();
    // ∫ x_0^2 over the 4-simplex = 2 V / (5 * 6) = 2 / (24 * 30).
    assert_close(x0_sq, 2.0 / (24.0 * 30.0));
}

#[test]
fn simplex_quadrature_rejects_unsupported_degrees_and_dimensions() {
    assert!(Quadrature::<2>::simplex(0).is_err());
    assert!(Quadrature::<2>::simplex(3).is_err());
    assert!(Quadrature::<3>::simplex(4).is_err());
    assert!(Quadrature::<0>::simplex(1).is_err());
}
