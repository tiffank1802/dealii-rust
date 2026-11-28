//! Contract and convergence tests for nonlinear Newton Poisson and
//! theta-timestepping heat equation solvers on 2D quadrilateral `Q_p` meshes.
use dealii_rust::{
    algorithms::{
        assemble_mass_quad_q, solve_heat_quad_theta, solve_nonlinear_poisson_quad, NewtonOptions,
        ThetaOptions,
    },
    base::Point2,
    high_order::{quad_q_errors, QuadDofHandler},
    quad::QuadMesh,
};

fn zero_2d(_p: Point2) -> f64 {
    0.0
}

fn zero_2d_t(_p: Point2, _t: f64) -> f64 {
    0.0
}

fn bubble_poly(p: Point2) -> f64 {
    p.x * (1.0 - p.x) * p.y * (1.0 - p.y)
}

fn bubble_poly_grad(p: Point2) -> [f64; 2] {
    [
        (1.0 - 2.0 * p.x) * p.y * (1.0 - p.y),
        p.x * (1.0 - p.x) * (1.0 - 2.0 * p.y),
    ]
}

#[test]
fn algorithms_reject_invalid_options_and_negative_alpha() {
    let mesh = QuadMesh::unit_square(2).unwrap();
    let valid_newton = NewtonOptions {
        max_iterations: 20,
        residual_tolerance: 1e-11,
        step_tolerance: 1e-12,
        max_line_search: 10,
    };

    // Negative and nonfinite alpha
    assert!(solve_nonlinear_poisson_quad(&mesh, 2, -0.1, zero_2d, zero_2d, valid_newton).is_err());
    assert!(
        solve_nonlinear_poisson_quad(&mesh, 2, f64::NAN, zero_2d, zero_2d, valid_newton).is_err()
    );
    assert!(
        solve_nonlinear_poisson_quad(&mesh, 2, f64::INFINITY, zero_2d, zero_2d, valid_newton)
            .is_err()
    );

    // Invalid polynomial degree
    assert!(solve_nonlinear_poisson_quad(&mesh, 0, 1.0, zero_2d, zero_2d, valid_newton).is_err());

    // Invalid NewtonOptions
    assert!(solve_nonlinear_poisson_quad(
        &mesh,
        2,
        1.0,
        zero_2d,
        zero_2d,
        NewtonOptions {
            max_iterations: 0,
            ..valid_newton
        }
    )
    .is_err());
    assert!(solve_nonlinear_poisson_quad(
        &mesh,
        2,
        1.0,
        zero_2d,
        zero_2d,
        NewtonOptions {
            residual_tolerance: 0.0,
            ..valid_newton
        }
    )
    .is_err());
    assert!(solve_nonlinear_poisson_quad(
        &mesh,
        2,
        1.0,
        zero_2d,
        zero_2d,
        NewtonOptions {
            residual_tolerance: -1e-8,
            ..valid_newton
        }
    )
    .is_err());
    assert!(solve_nonlinear_poisson_quad(
        &mesh,
        2,
        1.0,
        zero_2d,
        zero_2d,
        NewtonOptions {
            residual_tolerance: f64::NAN,
            ..valid_newton
        }
    )
    .is_err());
    assert!(solve_nonlinear_poisson_quad(
        &mesh,
        2,
        1.0,
        zero_2d,
        zero_2d,
        NewtonOptions {
            step_tolerance: -1e-12,
            ..valid_newton
        }
    )
    .is_err());
    assert!(solve_nonlinear_poisson_quad(
        &mesh,
        2,
        1.0,
        zero_2d,
        zero_2d,
        NewtonOptions {
            max_line_search: 0,
            ..valid_newton
        }
    )
    .is_err());

    // Nonfinite source or Dirichlet callback
    assert!(
        solve_nonlinear_poisson_quad(&mesh, 2, 1.0, |_| f64::NAN, zero_2d, valid_newton).is_err()
    );
    assert!(
        solve_nonlinear_poisson_quad(&mesh, 2, 1.0, zero_2d, |_| f64::INFINITY, valid_newton)
            .is_err()
    );

    // Invalid ThetaOptions
    let valid_theta = ThetaOptions {
        theta: 0.5,
        dt: 0.1,
        num_steps: 2,
    };
    for bad_theta in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(solve_heat_quad_theta(
            &mesh,
            2,
            ThetaOptions {
                theta: bad_theta,
                ..valid_theta
            },
            zero_2d,
            zero_2d_t,
            zero_2d_t
        )
        .is_err());
    }
    for bad_dt in [0.0, -0.05, f64::NAN, f64::INFINITY] {
        assert!(solve_heat_quad_theta(
            &mesh,
            2,
            ThetaOptions {
                dt: bad_dt,
                ..valid_theta
            },
            zero_2d,
            zero_2d_t,
            zero_2d_t
        )
        .is_err());
    }
    assert!(solve_heat_quad_theta(
        &mesh,
        2,
        ThetaOptions {
            num_steps: 0,
            ..valid_theta
        },
        zero_2d,
        zero_2d_t,
        zero_2d_t
    )
    .is_err());
    assert!(solve_heat_quad_theta(&mesh, 0, valid_theta, zero_2d, zero_2d_t, zero_2d_t).is_err());

    // Nonfinite callbacks in heat solver
    assert!(
        solve_heat_quad_theta(&mesh, 2, valid_theta, |_| f64::NAN, zero_2d_t, zero_2d_t).is_err()
    );
    assert!(solve_heat_quad_theta(
        &mesh,
        2,
        valid_theta,
        zero_2d,
        |_, _| f64::INFINITY,
        zero_2d_t
    )
    .is_err());
    assert!(
        solve_heat_quad_theta(&mesh, 2, valid_theta, zero_2d, zero_2d_t, |_, _| f64::NAN).is_err()
    );

    // Mismatched DoF handler in assemble_mass_quad_q
    let other_mesh = QuadMesh::unit_square(3).unwrap();
    let other_dofs = QuadDofHandler::new(&other_mesh, 2).unwrap();
    assert!(assemble_mass_quad_q(&mesh, &other_dofs).is_err());

    // Consistent mass matrix integrates constant 1 to domain area 1.0
    let dofs = QuadDofHandler::new(&mesh, 2).unwrap();
    let mass = assemble_mass_quad_q(&mesh, &dofs).unwrap();
    let ones = vec![1.0; dofs.dof_count()];
    let m_ones = mass.mul(&ones).unwrap();
    let area: f64 = m_ones.iter().sum();
    assert!((area - 1.0).abs() < 1e-13, "mass integral {} != 1.0", area);

    // Non-convergent max_iterations = 1 returns Err on nonlinear problem
    assert!(solve_nonlinear_poisson_quad(
        &mesh,
        2,
        10.0,
        |p| 1.0 + 10.0 * p.x * p.y,
        zero_2d,
        NewtonOptions {
            max_iterations: 1,
            residual_tolerance: 1e-12,
            step_tolerance: 1e-12,
            max_line_search: 10,
        }
    )
    .is_err());

    // Boundary theta = 0.0 (Forward Euler) is accepted for valid small dt
    let (u_fe, rep_fe) = solve_heat_quad_theta(
        &mesh,
        1,
        ThetaOptions {
            theta: 0.0,
            dt: 1e-4,
            num_steps: 2,
        },
        zero_2d,
        zero_2d_t,
        zero_2d_t,
    )
    .unwrap();
    assert_eq!(rep_fe.steps, 2);
    assert!(u_fe.iter().all(|&v| v.abs() < 1e-15));
}

#[test]
fn newton_solves_cubic_nonlinear_poisson_quadratically_and_converges() {
    let pi = std::f64::consts::PI;
    let exact = |p: Point2| (pi * p.x).sin() * (pi * p.y).sin();
    let exact_grad = |p: Point2| {
        [
            pi * (pi * p.x).cos() * (pi * p.y).sin(),
            pi * (pi * p.x).sin() * (pi * p.y).cos(),
        ]
    };
    let alpha = 5.0;
    let source = |p: Point2| {
        let u = exact(p);
        2.0 * pi * pi * u + alpha * u * u * u
    };
    let options = NewtonOptions {
        max_iterations: 20,
        residual_tolerance: 1e-11,
        step_tolerance: 1e-13,
        max_line_search: 12,
    };

    // Q1 convergence on unit_square(4) and unit_square(8)
    let mesh4 = QuadMesh::unit_square(4).unwrap();
    let mesh8 = QuadMesh::unit_square(8).unwrap();

    let dofs_q1_4 = QuadDofHandler::new(&mesh4, 1).unwrap();
    let (u_q1_4, rep_q1_4) =
        solve_nonlinear_poisson_quad(&mesh4, 1, alpha, source, exact, options).unwrap();
    assert!(
        rep_q1_4.iterations <= 8,
        "Q1(n=4) took {} Newton iterations",
        rep_q1_4.iterations
    );
    assert!(rep_q1_4.residual_norm <= 1e-11);
    let (l2_q1_4, h1_q1_4) = quad_q_errors(&mesh4, &dofs_q1_4, &u_q1_4, exact, exact_grad).unwrap();

    let dofs_q1_8 = QuadDofHandler::new(&mesh8, 1).unwrap();
    let (u_q1_8, rep_q1_8) =
        solve_nonlinear_poisson_quad(&mesh8, 1, alpha, source, exact, options).unwrap();
    assert!(
        rep_q1_8.iterations <= 8,
        "Q1(n=8) took {} Newton iterations",
        rep_q1_8.iterations
    );
    assert!(rep_q1_8.residual_norm <= 1e-11);
    let (l2_q1_8, h1_q1_8) = quad_q_errors(&mesh8, &dofs_q1_8, &u_q1_8, exact, exact_grad).unwrap();

    let q1_l2_ratio = l2_q1_4 / l2_q1_8;
    let q1_h1_ratio = h1_q1_4 / h1_q1_8;
    assert!(
        q1_l2_ratio > 3.5,
        "expected O(h^2) Q1 L2 ratio > 3.5, got {}",
        q1_l2_ratio
    );
    assert!(
        q1_h1_ratio > 1.8,
        "expected O(h) Q1 H1 ratio > 1.8, got {}",
        q1_h1_ratio
    );

    // Q2 convergence on unit_square(4) and unit_square(8)
    let dofs_q2_4 = QuadDofHandler::new(&mesh4, 2).unwrap();
    let (u_q2_4, rep_q2_4) =
        solve_nonlinear_poisson_quad(&mesh4, 2, alpha, source, exact, options).unwrap();
    assert!(
        rep_q2_4.iterations <= 8,
        "Q2(n=4) took {} Newton iterations",
        rep_q2_4.iterations
    );
    assert!(rep_q2_4.residual_norm <= 1e-11);
    let (l2_q2_4, h1_q2_4) = quad_q_errors(&mesh4, &dofs_q2_4, &u_q2_4, exact, exact_grad).unwrap();
    assert!(l2_q2_4 < 2.5e-3, "Q2(n=4) L2 error too large: {}", l2_q2_4);
    assert!(h1_q2_4 < 6e-2, "Q2(n=4) H1 error too large: {}", h1_q2_4);

    let dofs_q2_8 = QuadDofHandler::new(&mesh8, 2).unwrap();
    let (u_q2_8, rep_q2_8) =
        solve_nonlinear_poisson_quad(&mesh8, 2, alpha, source, exact, options).unwrap();
    assert!(
        rep_q2_8.iterations <= 8,
        "Q2(n=8) took {} Newton iterations",
        rep_q2_8.iterations
    );
    assert!(rep_q2_8.residual_norm <= 1e-11);
    let (l2_q2_8, h1_q2_8) = quad_q_errors(&mesh8, &dofs_q2_8, &u_q2_8, exact, exact_grad).unwrap();

    let q2_l2_ratio = l2_q2_4 / l2_q2_8;
    let q2_h1_ratio = h1_q2_4 / h1_q2_8;
    assert!(
        q2_l2_ratio > 7.0,
        "expected O(h^3) Q2 L2 ratio > 7.0, got {}",
        q2_l2_ratio
    );
    assert!(
        q2_h1_ratio > 3.6,
        "expected O(h^2) Q2 H1 ratio > 3.6, got {}",
        q2_h1_ratio
    );

    // Exact Q2 polynomial reproduction with inhomogeneous Dirichlet BC
    let poly = |p: Point2| 1.0 + p.x * p.x + p.y * p.y;
    let poly_grad = |p: Point2| [2.0 * p.x, 2.0 * p.y];
    let poly_source = |p: Point2| {
        let u = poly(p);
        -4.0 + 2.0 * u * u * u
    };
    let (u_poly, rep_poly) =
        solve_nonlinear_poisson_quad(&mesh4, 2, 2.0, poly_source, poly, options).unwrap();
    assert!(rep_poly.iterations <= 8);
    assert!(rep_poly.residual_norm <= 1e-11);
    let (l2_poly, h1_poly) = quad_q_errors(&mesh4, &dofs_q2_4, &u_poly, poly, poly_grad).unwrap();
    assert!(l2_poly < 1e-11, "Q2 polynomial L2 error {}", l2_poly);
    assert!(h1_poly < 1e-10, "Q2 polynomial H1 error {}", h1_poly);

    // Linear limit alpha = 0.0 converges in 1 Newton step
    let lin_source = |_p: Point2| -4.0;
    let (u_lin, rep_lin) =
        solve_nonlinear_poisson_quad(&mesh4, 2, 0.0, lin_source, poly, options).unwrap();
    assert_eq!(rep_lin.iterations, 1);
    let (l2_lin, h1_lin) = quad_q_errors(&mesh4, &dofs_q2_4, &u_lin, poly, poly_grad).unwrap();
    assert!(l2_lin < 1e-11, "Q2 linear L2 error {}", l2_lin);
    assert!(h1_lin < 1e-10, "Q2 linear H1 error {}", h1_lin);
}

fn run_heat_bubble_error(theta: f64, dt: f64, num_steps: usize) -> f64 {
    // Spatial factor x(1-x)y(1-y) belongs to Q2, so spatial error is zero.
    let mesh = QuadMesh::unit_square(2).unwrap();
    let degree = 2;
    let dofs = QuadDofHandler::new(&mesh, degree).unwrap();
    let final_time = (num_steps as f64) * dt;

    let initial = bubble_poly;
    let source = |p: Point2, t: f64| {
        let laplacian_neg = 2.0 * (p.x * (1.0 - p.x) + p.y * (1.0 - p.y));
        (-t).exp() * (laplacian_neg - bubble_poly(p))
    };
    let dirichlet = |p: Point2, t: f64| (-t).exp() * bubble_poly(p);
    let exact_final = |p: Point2| (-final_time).exp() * bubble_poly(p);
    let exact_final_grad = |p: Point2| {
        let g = bubble_poly_grad(p);
        let s = (-final_time).exp();
        [s * g[0], s * g[1]]
    };

    let (u, report) = solve_heat_quad_theta(
        &mesh,
        degree,
        ThetaOptions {
            theta,
            dt,
            num_steps,
        },
        initial,
        source,
        dirichlet,
    )
    .unwrap();
    assert_eq!(report.steps, num_steps);
    assert!((report.final_time - final_time).abs() < 1e-14);
    assert!(report.total_cg_iterations > 0);
    let (l2, _) = quad_q_errors(&mesh, &dofs, &u, exact_final, exact_final_grad).unwrap();
    l2
}

#[test]
fn heat_backward_euler_is_first_order_in_time() {
    let err_coarse = run_heat_bubble_error(1.0, 0.1, 10);
    let err_fine = run_heat_bubble_error(1.0, 0.05, 20);
    let ratio = err_coarse / err_fine;
    assert!(
        ratio > 1.8 && ratio < 2.2,
        "Backward Euler temporal error ratio {} (coarse={}, fine={}) not ~2.0",
        ratio,
        err_coarse,
        err_fine
    );
}

#[test]
fn heat_crank_nicolson_is_second_order_in_time() {
    let err_coarse = run_heat_bubble_error(0.5, 0.1, 10);
    let err_fine = run_heat_bubble_error(0.5, 0.05, 20);
    let ratio = err_coarse / err_fine;
    assert!(
        ratio > 3.7 && ratio < 4.3,
        "Crank-Nicolson temporal error ratio {} (coarse={}, fine={}) not ~4.0",
        ratio,
        err_coarse,
        err_fine
    );
}
