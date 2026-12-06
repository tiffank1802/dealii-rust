//! Cross-crate parity for the standalone 1D numerical core.
//!
//! `dealii-rust-v2` must stay independent of v1, so the comparison lives in
//! this conformance crate, which is allowed to depend on both crates. Every
//! case uses an explicit tolerance instead of exact equality so a future,
//! mathematically equivalent re-derivation is not rejected for rounding noise.

use dealii_rust::high_order::{
    Lagrange1d as V1Lagrange1d, gauss_legendre_1d as v1_gauss_legendre_1d,
    gauss_lobatto_1d as v1_gauss_lobatto_1d,
};
use dealii_rust_v2::base::{Lagrange1d, gauss_legendre_1d, gauss_lobatto_1d};

/// Relative tolerance with a unit floor, so nodes close to zero are compared
/// with the same absolute accuracy as weights and interior nodes.
const F64_TOL: f64 = 1e-12;
const F32_TOL: f64 = 1e-6;

fn assert_close(actual: f64, expected: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= F64_TOL * scale,
        "{label}: expected {expected}, got {actual} (tol {F64_TOL})"
    );
}

/// Check both that the narrowed v2 value matches the narrowed reference and
/// that single-precision rounding stays within `F32_TOL` (relative, unit floor)
/// of the full v1 value. Derivatives of degree-8 bases reach magnitude ~38,
/// where one f32 ulp already exceeds an absolute `1e-6`.
fn assert_close_f32(actual: f64, expected: f64, label: &str) {
    let narrow = actual as f32;
    let reference = expected as f32;
    let scale = expected.abs().max(1.0);
    assert!(
        (narrow - reference).abs() <= F32_TOL as f32 * scale as f32,
        "{label}: expected f32 {reference}, got {narrow}"
    );
    assert!(
        ((narrow as f64) - expected).abs() <= F32_TOL * scale,
        "{label}: f32 rounding of {actual} drifted from {expected}"
    );
}

type Rule = Vec<(f64, f64)>;

fn v1_rule(rule: Vec<dealii_rust::quadrature::LineQuadraturePoint>) -> Rule {
    rule.into_iter().map(|q| (q.point, q.weight)).collect()
}

fn v2_rule(rule: Vec<dealii_rust_v2::base::LineQuadraturePoint>) -> Rule {
    rule.into_iter().map(|q| (q.point, q.weight)).collect()
}

fn assert_rule_parity(v2: &Rule, v1: &Rule, rule: &str, n: usize) {
    assert_eq!(v2.len(), v1.len(), "{rule} n={n}: point count");
    for (k, (&(x2, w2), &(x1, w1))) in v2.iter().zip(v1.iter()).enumerate() {
        assert_close(x2, x1, &format!("{rule} n={n} node[{k}]"));
        assert_close(w2, w1, &format!("{rule} n={n} weight[{k}]"));
        assert_close_f32(x2, x1, &format!("{rule} n={n} f32 node[{k}]"));
        assert_close_f32(w2, w1, &format!("{rule} n={n} f32 weight[{k}]"));
    }
}

#[test]
fn gauss_legendre_nodes_and_weights_match_v1_for_degrees_1_to_8() {
    for degree in 1..=8 {
        let n = degree + 1;
        let v1 = v1_rule(v1_gauss_legendre_1d(n).unwrap());
        let v2 = v2_rule(gauss_legendre_1d(n).unwrap());
        assert_rule_parity(&v2, &v1, "Gauss-Legendre", n);
    }
}

#[test]
fn gauss_lobatto_nodes_and_weights_match_v1_for_degrees_1_to_8() {
    for degree in 1..=8 {
        let n = degree + 1;
        let v1 = v1_rule(v1_gauss_lobatto_1d(n).unwrap());
        let v2 = v2_rule(gauss_lobatto_1d(n).unwrap());
        assert_rule_parity(&v2, &v1, "Gauss-Lobatto", n);
    }
}

fn sample_points(basis: &V1Lagrange1d) -> Vec<f64> {
    let mut points = basis.nodes().to_vec();
    points.extend([0.123_456_789, 0.37, 0.5, 0.987_654_321]);
    points
}

#[test]
fn lagrange1d_values_match_v1_for_degrees_1_to_8() {
    for degree in 1..=8 {
        let v1 = V1Lagrange1d::gauss_lobatto(degree).unwrap();
        let v2 = Lagrange1d::gauss_lobatto(degree).unwrap();
        assert_eq!(v2.nodes(), v1.nodes(), "degree {degree}: support points");
        assert_eq!(v2.degree(), v1.degree(), "degree {degree}: degree");

        for x in sample_points(&v1) {
            let expected = v1.values(x);
            let actual = v2.values(x);
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_close(*a, *e, &format!("values degree={degree} x={x} i={i}"));
                assert_close_f32(*a, *e, &format!("f32 values degree={degree} x={x} i={i}"));
            }
        }
    }
}

#[test]
fn lagrange1d_derivatives_match_v1_for_degrees_1_to_8() {
    for degree in 1..=8 {
        let v1 = V1Lagrange1d::gauss_lobatto(degree).unwrap();
        let v2 = Lagrange1d::gauss_lobatto(degree).unwrap();

        for x in sample_points(&v1) {
            let expected = v1.derivatives(x);
            let actual = v2.derivatives(x);
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_close(*a, *e, &format!("derivative degree={degree} x={x} i={i}"));
                assert_close_f32(
                    *a,
                    *e,
                    &format!("f32 derivative degree={degree} x={x} i={i}"),
                );
            }
        }
    }
}

#[test]
fn quadrature_error_contracts_match_v1() {
    assert_eq!(
        gauss_legendre_1d(0).unwrap_err().to_string(),
        v1_gauss_legendre_1d(0).unwrap_err().to_string()
    );
    for n in [0, 1] {
        assert_eq!(
            gauss_lobatto_1d(n).unwrap_err().to_string(),
            v1_gauss_lobatto_1d(n).unwrap_err().to_string()
        );
    }
}

#[test]
fn lagrange1d_error_contracts_match_v1() {
    let invalid_sets = [
        vec![],
        vec![0.5],
        vec![0.0, f64::NAN],
        vec![0.0, f64::INFINITY],
        vec![0.0, 0.5, 0.5],
        vec![0.5, 0.25],
        vec![1.0, 0.0],
    ];
    for nodes in invalid_sets {
        assert_eq!(
            Lagrange1d::new(nodes.clone()).unwrap_err().to_string(),
            V1Lagrange1d::new(nodes).unwrap_err().to_string()
        );
    }
    assert_eq!(
        Lagrange1d::gauss_lobatto(0).unwrap_err().to_string(),
        V1Lagrange1d::gauss_lobatto(0).unwrap_err().to_string()
    );
}
