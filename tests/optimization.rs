//! Contract and convergence tests for forward-mode automatic differentiation
//! (`Dual`, `gradient_forward`, `jacobian_forward`) and quasi-Newton BFGS
//! unconstrained optimization (`bfgs_minimize`, `bfgs_minimize_ad`).
use std::cell::Cell;

use dealii_rust::optimization::{
    bfgs_minimize, bfgs_minimize_ad, gradient_forward, jacobian_forward, BfgsOptions, Dual,
};
use dealii_rust::{Error, Result};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{}: actual={:.16e}, expected={:.16e}, diff={:.3e} > tol={:.3e}",
        label,
        actual,
        expected,
        diff,
        tol
    );
}

#[test]
fn dual_arithmetic_and_transcendentals_match_analytic_derivatives() {
    let c = Dual::constant(3.5);
    assert_eq!(c.value, 3.5);
    assert_eq!(c.deriv, 0.0);

    let v = Dual::variable(2.0);
    assert_eq!(v.value, 2.0);
    assert_eq!(v.deriv, 1.0);

    let custom = Dual::new(1.5, -2.5);
    assert_eq!(custom.value, 1.5);
    assert_eq!(custom.deriv, -2.5);

    // Basic arithmetic across Dual, &Dual, f64, and compound assignments.
    let u = Dual::variable(1.3);
    let w = 2.0 * u + 1.0; // (3.6, 2.0)
    assert_close((u + w).value, 4.9, 1e-14, "u+w val");
    assert_close((u + w).deriv, 3.0, 1e-14, "u+w deriv");
    assert_close((u - w).value, -2.3, 1e-14, "u-w val");
    assert_close((u - w).deriv, -1.0, 1e-14, "u-w deriv");
    assert_close((u * w).value, 1.3 * 3.6, 1e-14, "u*w val");
    assert_close((u * w).deriv, 3.6 + 1.3 * 2.0, 1e-14, "u*w deriv");
    assert_close((u / w).value, 1.3 / 3.6, 1e-14, "u/w val");
    assert_close(
        (u / w).deriv,
        (3.6 - 1.3 * 2.0) / (3.6 * 3.6),
        1e-14,
        "u/w deriv",
    );

    assert_close((3.0 - &u).value, 1.7, 1e-14, "3-u val");
    assert_close((3.0 - &u).deriv, -1.0, 1e-14, "3-u deriv");
    assert_close((3.0 / u).value, 3.0 / 1.3, 1e-14, "3/u val");
    assert_close((3.0 / u).deriv, -3.0 / (1.3 * 1.3), 1e-14, "3/u deriv");
    assert_close((-&u).value, -1.3, 1e-14, "-u val");
    assert_close((-&u).deriv, -1.0, 1e-14, "-u deriv");

    let mut acc = u;
    acc += w;
    acc -= 1.0;
    acc *= 2.0;
    acc /= Dual::new(2.0, 0.0);
    assert_close(acc.value, 3.9, 1e-14, "assign chain val");
    assert_close(acc.deriv, 3.0, 1e-14, "assign chain deriv");

    // Composite transcendental expression at x = 1.2.
    let xv = 1.2_f64;
    let x = Dual::variable(xv);
    let actual = ((x * x + 1.0).sin() * (-0.5 * x).exp() + (x + 2.0).sqrt()) / (x + 3.0).ln()
        - (x - 0.5).abs()
        + x.powi(-2)
        + x.powf(1.5)
        + (2.0 * x).cos();

    let a = (xv * xv + 1.0).sin();
    let da = 2.0 * xv * (xv * xv + 1.0).cos();
    let b = (-0.5 * xv).exp();
    let db = -0.5 * b;
    let c_val = (xv + 2.0).sqrt();
    let dc = 0.5 / c_val;
    let d = (xv + 3.0).ln();
    let dd = 1.0 / (xv + 3.0);
    let e = (a * b + c_val) / d;
    let de = ((da * b + a * db + dc) * d - (a * b + c_val) * dd) / (d * d);
    let expected_val = e - (xv - 0.5).abs() + xv.powi(-2) + xv.powf(1.5) + (2.0 * xv).cos();
    let expected_deriv = de - 1.0 - 2.0 * xv.powi(-3) + 1.5 * xv.powf(0.5) - 2.0 * (2.0 * xv).sin();

    assert_close(actual.value, expected_val, 1e-13, "composite value");
    assert_close(actual.deriv, expected_deriv, 1e-13, "composite deriv");

    // Edge cases for abs, powi, powf, sqrt on constants/zeros.
    let neg = Dual::variable(-1.5).abs();
    assert_close(neg.value, 1.5, 1e-15, "abs(-1.5) val");
    assert_close(neg.deriv, -1.0, 1e-15, "abs(-1.5) deriv");

    let at_zero = Dual::variable(0.0).abs();
    assert_eq!(at_zero.value, 0.0);
    assert_eq!(at_zero.deriv, 0.0);

    let z_pow0 = Dual::variable(0.0).powi(0);
    assert_eq!(z_pow0, Dual::new(1.0, 0.0));
    let z_powf0 = Dual::variable(0.0).powf(0.0);
    assert_eq!(z_powf0, Dual::new(1.0, 0.0));
    let c_sqrt0 = Dual::constant(0.0).sqrt();
    assert_eq!(c_sqrt0, Dual::new(0.0, 0.0));
}

#[test]
fn forward_gradient_and_jacobian_match_exact_formulas() {
    let pt = [0.7, -0.4, 1.1];
    let (val, grad) = gradient_forward(
        |x| {
            (x[0] * x[1]).sin() + (x[1] * x[2]).exp() - x[0].powi(2) * x[2]
                + (1.0 + x[2] * x[2]).ln()
        },
        &pt,
    )
    .expect("forward gradient should succeed");

    let [x, y, z] = pt;
    let exact_val = (x * y).sin() + (y * z).exp() - x * x * z + (1.0 + z * z).ln();
    let exact_grad = [
        y * (x * y).cos() - 2.0 * x * z,
        x * (x * y).cos() + z * (y * z).exp(),
        y * (y * z).exp() - x * x + (2.0 * z) / (1.0 + z * z),
    ];

    assert_close(val, exact_val, 1e-13, "gradient_forward value");
    assert_eq!(grad.len(), 3);
    for (i, (&g, &eg)) in grad.iter().zip(exact_grad.iter()).enumerate() {
        assert_close(g, eg, 1e-13, &format!("grad[{i}]"));
    }

    // Non-square Jacobian R^3 -> R^4.
    let jpt = [0.8, 1.2, 0.5];
    let (fvals, jac) = jacobian_forward(
        |v| {
            vec![
                v[0].powi(2) * v[1] + v[2].sin(),
                (v[0] - v[1]).exp() * (v[2] + 1.0).sqrt(),
                (v[0] + 2.0 * v[1]) / (1.0 + v[2].powi(2)),
                (v[1] * v[2]).powf(1.5) - v[0].cos(),
            ]
        },
        &jpt,
    )
    .expect("forward Jacobian should succeed");

    let [jx, jy, jz] = jpt;
    let f1 = (jx - jy).exp() * (jz + 1.0).sqrt();
    let denom = 1.0 + jz * jz;
    let exact_f = [
        jx * jx * jy + jz.sin(),
        f1,
        (jx + 2.0 * jy) / denom,
        (jy * jz).powf(1.5) - jx.cos(),
    ];
    let exact_j = [
        [2.0 * jx * jy, jx * jx, jz.cos()],
        [f1, -f1, (jx - jy).exp() / (2.0 * (jz + 1.0).sqrt())],
        [
            1.0 / denom,
            2.0 / denom,
            -2.0 * jz * (jx + 2.0 * jy) / (denom * denom),
        ],
        [
            jx.sin(),
            1.5 * (jy * jz).sqrt() * jz,
            1.5 * (jy * jz).sqrt() * jy,
        ],
    ];

    assert_eq!(fvals.len(), 4);
    assert_eq!(jac.len(), 4);
    for r in 0..4 {
        assert_close(fvals[r], exact_f[r], 1e-13, &format!("f[{r}]"));
        assert_eq!(jac[r].len(), 3);
        for c in 0..3 {
            assert_close(jac[r][c], exact_j[r][c], 1e-13, &format!("J[{r}][{c}]"));
        }
    }

    // Error cases for gradient_forward / jacobian_forward.
    assert!(gradient_forward(|v| v[0], &[]).is_err());
    assert!(gradient_forward(|v| v[0], &[f64::NAN]).is_err());
    assert!(gradient_forward(|v| v[0].ln(), &[-1.0]).is_err());
    assert!(jacobian_forward(|v| vec![v[0]], &[]).is_err());
    assert!(jacobian_forward(|v| vec![v[0]], &[f64::INFINITY]).is_err());
    assert!(jacobian_forward(|_| Vec::new(), &[1.0]).is_err());

    let pass = Cell::new(0usize);
    let inconsistent = jacobian_forward(
        |v| {
            let p = pass.get();
            pass.set(p + 1);
            if p == 0 {
                vec![v[0], v[1]]
            } else {
                vec![v[0]]
            }
        },
        &[1.0, 2.0],
    );
    assert!(inconsistent.is_err());
}

#[test]
fn bfgs_minimizes_quadratic_and_rosenbrock_with_ad() {
    // 1. Anisotropic 3D SPD quadratic via analytic callback.
    let target = [1.5, -2.0, 0.75];
    let shift = 3.25;
    let mat = [[4.0, 1.0, 0.0], [1.0, 3.0, -0.5], [0.0, -0.5, 2.0]];

    let (x_quad, rep_quad) = bfgs_minimize(
        |x| {
            let d = [x[0] - target[0], x[1] - target[1], x[2] - target[2]];
            let mut g = [0.0; 3];
            for i in 0..3 {
                g[i] = mat[i][0] * d[0] + mat[i][1] * d[1] + mat[i][2] * d[2];
            }
            let val = shift + 0.5 * (d[0] * g[0] + d[1] * g[1] + d[2] * g[2]);
            Ok((val, g.to_vec()))
        },
        &[-5.0, 4.0, -3.0],
        BfgsOptions::default(),
    )
    .expect("BFGS should minimize SPD quadratic");

    assert!(rep_quad.iterations > 0);
    assert_close(rep_quad.value, shift, 1e-15, "quadratic min value");
    assert!(rep_quad.gradient_norm <= BfgsOptions::default().gradient_tolerance);
    for i in 0..3 {
        assert_close(x_quad[i], target[i], 1e-9, &format!("x_quad[{i}]"));
    }

    // 2. 2D Rosenbrock with forward AD starting at (-1.2, 1.0).
    let rosenbrock = |v: &[Dual]| -> Dual {
        let one_minus_x = 1.0 - v[0];
        let y_minus_x2 = v[1] - v[0] * v[0];
        one_minus_x * one_minus_x + 100.0 * y_minus_x2 * y_minus_x2
    };

    let opts = BfgsOptions::default();
    let (x_rosen, rep_rosen) = bfgs_minimize_ad(rosenbrock, &[-1.2, 1.0], opts)
        .expect("BFGS+AD should minimize 2D Rosenbrock");

    assert!(rep_rosen.iterations > 0 && rep_rosen.iterations <= opts.max_iterations);
    assert!(rep_rosen.gradient_norm <= opts.gradient_tolerance);
    assert!(rep_rosen.value < 1e-16, "value={}", rep_rosen.value);
    assert_close(x_rosen[0], 1.0, 1e-8, "Rosenbrock x");
    assert_close(x_rosen[1], 1.0, 1e-8, "Rosenbrock y");

    // 3. Starting at an already-optimal point takes 0 iterations.
    let (x_opt, rep_opt) =
        bfgs_minimize_ad(rosenbrock, &[1.0, 1.0], opts).expect("exact start should succeed");
    assert_eq!(rep_opt.iterations, 0);
    assert_close(x_opt[0], 1.0, 1e-15, "exact start x");
    assert_close(x_opt[1], 1.0, 1e-15, "exact start y");

    // 4. 4D strictly convex non-quadratic problem via AD.
    let t4 = [0.5, -1.0, 1.5, -0.25];
    let (x_4d, rep_4d) = bfgs_minimize_ad(
        |v| {
            let mut sum = Dual::constant(0.0);
            for i in 0..4 {
                let d = v[i] - t4[i];
                sum += d * d + 0.1 * (d.exp() - 1.0 - d);
            }
            sum
        },
        &[2.0, 2.0, -2.0, 3.0],
        opts,
    )
    .expect("BFGS+AD should minimize 4D convex problem");

    assert_close(rep_4d.value, 0.0, 1e-15, "4D value");
    for i in 0..4 {
        assert_close(x_4d[i], t4[i], 1e-8, &format!("x_4d[{i}]"));
    }
}

#[test]
fn bfgs_rejects_invalid_inputs_and_reports_nonconvergence() {
    let valid_eval = |x: &[f64]| -> Result<(f64, Vec<f64>)> {
        Ok((0.5 * (x[0] * x[0] + x[1] * x[1]), vec![x[0], x[1]]))
    };
    let valid_opts = BfgsOptions::default();

    // Empty and nonfinite x0.
    assert!(bfgs_minimize(valid_eval, &[], valid_opts).is_err());
    assert!(bfgs_minimize(valid_eval, &[f64::NAN, 0.0], valid_opts).is_err());
    assert!(bfgs_minimize(valid_eval, &[0.0, f64::INFINITY], valid_opts).is_err());
    assert!(bfgs_minimize(valid_eval, &[f64::NEG_INFINITY, 0.0], valid_opts).is_err());

    // Invalid options.
    assert!(bfgs_minimize(
        valid_eval,
        &[1.0, 1.0],
        BfgsOptions {
            max_iterations: 0,
            ..valid_opts
        }
    )
    .is_err());
    assert!(bfgs_minimize(
        valid_eval,
        &[1.0, 1.0],
        BfgsOptions {
            gradient_tolerance: 0.0,
            ..valid_opts
        }
    )
    .is_err());
    assert!(bfgs_minimize(
        valid_eval,
        &[1.0, 1.0],
        BfgsOptions {
            gradient_tolerance: -1e-6,
            ..valid_opts
        }
    )
    .is_err());
    assert!(bfgs_minimize(
        valid_eval,
        &[1.0, 1.0],
        BfgsOptions {
            gradient_tolerance: f64::NAN,
            ..valid_opts
        }
    )
    .is_err());
    assert!(bfgs_minimize(
        valid_eval,
        &[1.0, 1.0],
        BfgsOptions {
            step_tolerance: -1e-12,
            ..valid_opts
        }
    )
    .is_err());
    assert!(bfgs_minimize(
        valid_eval,
        &[1.0, 1.0],
        BfgsOptions {
            step_tolerance: f64::INFINITY,
            ..valid_opts
        }
    )
    .is_err());
    assert!(bfgs_minimize(
        valid_eval,
        &[1.0, 1.0],
        BfgsOptions {
            max_line_search: 0,
            ..valid_opts
        }
    )
    .is_err());

    // Callback errors and malformed outputs.
    assert!(bfgs_minimize(
        |_| Err(Error("eval failure".to_string())),
        &[1.0],
        valid_opts
    )
    .is_err());
    assert!(bfgs_minimize(|x| Ok((f64::NAN, vec![x[0]])), &[1.0], valid_opts).is_err());
    assert!(bfgs_minimize(|x| Ok((x[0] * x[0], vec![x[0], 0.0])), &[1.0], valid_opts).is_err());
    assert!(bfgs_minimize(
        |x| Ok((x[0] * x[0], vec![f64::INFINITY])),
        &[1.0],
        valid_opts
    )
    .is_err());

    // Non-convergence within too few iterations on Rosenbrock.
    let rosenbrock = |v: &[Dual]| -> Dual {
        let a = 1.0 - v[0];
        let b = v[1] - v[0] * v[0];
        a * a + 100.0 * b * b
    };
    assert!(bfgs_minimize_ad(
        rosenbrock,
        &[-1.2, 1.0],
        BfgsOptions {
            max_iterations: 2,
            ..valid_opts
        }
    )
    .is_err());

    // Line-search failure when max_line_search = 1 cannot backtrack an overshooting step.
    assert!(bfgs_minimize_ad(
        rosenbrock,
        &[-1.2, 1.0],
        BfgsOptions {
            max_line_search: 1,
            ..valid_opts
        }
    )
    .is_err());

    // AD rejects invalid x0 and domain errors.
    assert!(bfgs_minimize_ad(|v| v[0] * v[0], &[], valid_opts).is_err());
    assert!(bfgs_minimize_ad(|v| v[0] * v[0], &[f64::NAN], valid_opts).is_err());
    assert!(bfgs_minimize_ad(|v| v[0].ln(), &[-1.0], valid_opts).is_err());
}
