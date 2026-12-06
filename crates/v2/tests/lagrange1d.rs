//! Pure numerical properties of the standalone support-point Lagrange basis.

use dealii_rust_v2::base::Lagrange1d;

const TOL: f64 = 1e-12;

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{label}: expected {expected}, got {actual}"
    );
}

#[test]
fn lobatto_basis_has_nodal_property_and_partition_of_unity() {
    for degree in 1..=16 {
        let basis = Lagrange1d::gauss_lobatto(degree).unwrap();
        assert_eq!(basis.degree(), degree);
        assert_eq!(basis.nodes().len(), degree + 1);
        assert_eq!(basis.nodes()[0], 0.0);
        assert_eq!(basis.nodes()[degree], 1.0);

        for (j, &node) in basis.nodes().iter().enumerate() {
            let values = basis.values(node);
            for (i, &value) in values.iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_close(
                    value,
                    expected,
                    &format!("degree {degree}: l_{i}(node {j})"),
                );
            }
        }

        for x in [0.013, 0.125, 0.37, 0.5, 0.811, 0.999] {
            let values = basis.values(x);
            let sum: f64 = values.iter().sum();
            assert_close(
                sum,
                1.0,
                &format!("degree {degree}: partition of unity at {x}"),
            );
        }
    }
}

#[test]
fn values_match_the_direct_lagrange_formula() {
    let nodes = vec![0.0, 0.2, 0.55, 0.9, 1.0];
    let basis = Lagrange1d::new(nodes.clone()).unwrap();
    let x = 0.417;

    for (i, &xi) in nodes.iter().enumerate() {
        let mut expected = 1.0;
        for (j, &xj) in nodes.iter().enumerate() {
            if i != j {
                expected *= (x - xj) / (xi - xj);
            }
        }
        assert_close(
            basis.values(x)[i],
            expected,
            &format!("direct formula for l_{i}"),
        );
    }
}

#[test]
fn derivatives_sum_to_zero_at_interior_points() {
    for degree in 1..=12 {
        let basis = Lagrange1d::gauss_lobatto(degree).unwrap();
        for x in [0.013, 0.37, 0.5, 0.811, 0.999] {
            let derivatives = basis.derivatives(x);
            let sum: f64 = derivatives.iter().sum();
            assert_close(sum, 0.0, &format!("degree {degree}: derivative sum at {x}"));
        }
    }
}

#[test]
fn lagrange1d_rejects_invalid_support_points() {
    let cases = [
        (vec![], "Lagrange1d requires at least 2 support points"),
        (vec![0.5], "Lagrange1d requires at least 2 support points"),
        (
            vec![0.0, f64::NAN],
            "Lagrange1d support points must be finite",
        ),
        (
            vec![0.0, f64::INFINITY],
            "Lagrange1d support points must be finite",
        ),
        (
            vec![0.0, 0.5, 0.5],
            "Lagrange1d support points must be strictly increasing",
        ),
        (
            vec![1.0, 0.0],
            "Lagrange1d support points must be strictly increasing",
        ),
        (
            vec![0.0, f64::MAX, f64::MAX],
            "Lagrange1d support points must be strictly increasing",
        ),
        (
            vec![-f64::MAX, 0.0, f64::MAX],
            "degenerate Lagrange1d support points",
        ),
    ];
    for (nodes, message) in cases {
        assert_eq!(Lagrange1d::new(nodes).unwrap_err().to_string(), message);
    }
    assert_eq!(
        Lagrange1d::gauss_lobatto(0).unwrap_err().to_string(),
        "Lagrange degree must be at least 1"
    );
}
