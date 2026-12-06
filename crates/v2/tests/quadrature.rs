//! Pure numerical properties of the standalone 1D quadrature core.

use dealii_rust_v2::base::{gauss_legendre_1d, gauss_lobatto_1d};

const TOL: f64 = 1e-12;

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{label}: expected {expected}, got {actual}"
    );
}

fn assert_rule_shape(rule: &[(f64, f64)], label: &str) {
    assert!(!rule.is_empty(), "{label}: rule must not be empty");
    for (k, &(x, w)) in rule.iter().enumerate() {
        assert!(x.is_finite(), "{label}: node[{k}] is not finite");
        assert!(w.is_finite(), "{label}: weight[{k}] is not finite");
        assert!(w > 0.0, "{label}: weight[{k}] must be positive");
        assert!(
            (0.0..=1.0).contains(&x),
            "{label}: node[{k}] outside [0, 1]"
        );
        if k > 0 {
            assert!(
                rule[k - 1].0 < x,
                "{label}: nodes must be strictly increasing at {k}"
            );
        }
    }
    let sum: f64 = rule.iter().map(|&(_, w)| w).sum();
    assert_close(sum, 1.0, &format!("{label}: weight sum"));

    let n = rule.len();
    for k in 0..n {
        let (x, w) = rule[k];
        let (x_mirror, w_mirror) = rule[n - 1 - k];
        assert_close(x + x_mirror, 1.0, &format!("{label}: node symmetry {k}"));
        assert_close(w, w_mirror, &format!("{label}: weight symmetry {k}"));
    }
}

fn assert_exact_for_degrees(rule: &[(f64, f64)], max_degree: usize, label: &str) {
    for degree in 0..=max_degree {
        let integral: f64 = rule.iter().map(|&(x, w)| w * x.powi(degree as i32)).sum();
        assert_close(
            integral,
            1.0 / (degree + 1) as f64,
            &format!("{label}: integral of x^{degree}"),
        );
    }
}

#[test]
fn gauss_legendre_rules_are_well_formed_and_exact_to_2n_minus_1() {
    for n in 1..=16 {
        let rule = gauss_legendre_1d(n).unwrap();
        let pairs: Vec<(f64, f64)> = rule.iter().map(|q| (q.point, q.weight)).collect();
        assert_eq!(pairs.len(), n, "Gauss-Legendre n={n}: node count");
        assert_rule_shape(&pairs, &format!("Gauss-Legendre n={n}"));
        assert!(pairs[0].0 > 0.0 && pairs[n - 1].0 < 1.0);
        assert_exact_for_degrees(&pairs, 2 * n - 1, &format!("Gauss-Legendre n={n}"));
    }
}

#[test]
fn one_point_gauss_legendre_is_the_midpoint_rule() {
    let rule = gauss_legendre_1d(1).unwrap();
    assert_eq!(rule.len(), 1);
    assert_eq!(rule[0].point, 0.5);
    assert_eq!(rule[0].weight, 1.0);
}

#[test]
fn gauss_lobatto_rules_are_well_formed_and_exact_to_2n_minus_3() {
    for n in 2..=16 {
        let rule = gauss_lobatto_1d(n).unwrap();
        let pairs: Vec<(f64, f64)> = rule.iter().map(|q| (q.point, q.weight)).collect();
        assert_eq!(pairs.len(), n, "Gauss-Lobatto n={n}: node count");
        assert_rule_shape(&pairs, &format!("Gauss-Lobatto n={n}"));
        assert_eq!(pairs[0].0, 0.0, "Gauss-Lobatto n={n}: left endpoint");
        assert_eq!(pairs[n - 1].0, 1.0, "Gauss-Lobatto n={n}: right endpoint");
        assert_exact_for_degrees(&pairs, 2 * n - 3, &format!("Gauss-Lobatto n={n}"));
    }
}

#[test]
fn low_order_gauss_lobatto_rules_have_equidistant_nodes() {
    let two = gauss_lobatto_1d(2).unwrap();
    assert_eq!(two[0].point, 0.0);
    assert_eq!(two[1].point, 1.0);
    assert_close(two[0].weight, 0.5, "n=2 weight[0]");
    assert_close(two[1].weight, 0.5, "n=2 weight[1]");

    let three = gauss_lobatto_1d(3).unwrap();
    assert_eq!(three[0].point, 0.0);
    assert_eq!(three[1].point, 0.5);
    assert_eq!(three[2].point, 1.0);
    assert_close(three[0].weight, 1.0 / 6.0, "n=3 weight[0]");
    assert_close(three[1].weight, 2.0 / 3.0, "n=3 weight[1]");
    assert_close(three[2].weight, 1.0 / 6.0, "n=3 weight[2]");
}

#[test]
fn quadrature_rejects_underdetermined_rules() {
    assert_eq!(
        gauss_legendre_1d(0).unwrap_err().to_string(),
        "Gauss-Legendre quadrature requires at least 1 point"
    );
    for n in [0, 1] {
        assert_eq!(
            gauss_lobatto_1d(n).unwrap_err().to_string(),
            "Gauss-Lobatto quadrature requires at least 2 points"
        );
    }
}
