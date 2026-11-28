//! Integration and convergence tests for `dealii_rust::time_stepping`.

use std::f64::consts::PI;

use dealii_rust::{
    base::Point2,
    eigensolver::assemble_mass_quad_high_order,
    high_order::{assemble_poisson_quad_q, quad_q_errors, QuadDofHandler},
    lac::CooBuilder,
    quad::QuadMesh,
    time_stepping::{
        bdf2_parabolic_integrate, newmark_wave_integrate, rk4_integrate, rk4_step,
        sdirk2_linear_fem_step, sdirk2_parabolic_integrate, sdirk2_step, wave_energy,
        NewmarkConfig, SDIRK2_GAMMA,
    },
    Error,
};

fn l2_vec_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x - y)
        .fold(0.0_f64, |acc, d| acc.hypot(d))
}

#[test]
fn rk4_achieves_fourth_order_convergence_on_nonlinear_ode() {
    // Autonomous coupled nonlinear ODE:
    //   y0' = -y0^2,       y0(0) = 1.0  => y0(t) = 1 / (1 + t)
    //   y1' = -2 * y0 * y1, y1(0) = 1.0  => y1(t) = 1 / (1 + t)^2
    let rhs = |_t: f64, y: &[f64]| Ok(vec![-y[0] * y[0], -2.0 * y[0] * y[1]]);
    let y0 = [1.0, 1.0];
    let t0 = 0.0;
    let t_end = 2.0;
    let exact = [1.0 / (1.0 + t_end), 1.0 / ((1.0 + t_end) * (1.0 + t_end))];

    let step_counts = [16usize, 32, 64];
    let mut errors = Vec::with_capacity(step_counts.len());
    for &n_steps in &step_counts {
        let y_final = rk4_integrate(t0, t_end, n_steps, &y0, rhs).unwrap();
        errors.push(l2_vec_diff(&y_final, &exact));
    }

    let ratio_1 = errors[0] / errors[1];
    let ratio_2 = errors[1] / errors[2];
    assert!(
        ratio_1 > 15.0,
        "expected ~16x RK4 convergence (16 -> 32 steps), got ratio {} (errors: {:?})",
        ratio_1,
        errors
    );
    assert!(
        ratio_2 > 15.0,
        "expected ~16x RK4 convergence (32 -> 64 steps), got ratio {} (errors: {:?})",
        ratio_2,
        errors
    );

    // Verify single-step rk4_step matches one step of rk4_integrate.
    let single = rk4_step(0.0, 0.25, &y0, rhs).unwrap();
    let single_int = rk4_integrate(0.0, 0.25, 1, &y0, rhs).unwrap();
    assert!(l2_vec_diff(&single, &single_int) < 1e-15);
}

#[test]
fn sdirk2_and_bdf2_achieve_second_order_convergence_on_stiff_heat_equation() {
    // Verify L-stability of sdirk2_step on a stiff scalar test y' = -1000 y, dt = 0.1 (z = -100).
    let lambda = -1000.0;
    let y_stiff = sdirk2_step(
        0.0,
        0.1,
        &[1.0],
        |_t, y| Ok(vec![lambda * y[0]]),
        |_t_stage, gamma_dt, rhs| Ok(vec![rhs[0] / (1.0 - gamma_dt * lambda)]),
    )
    .unwrap();
    let z = lambda * 0.1;
    let exact_r = (1.0 + (1.0 - 2.0 * SDIRK2_GAMMA) * z) / (1.0 - SDIRK2_GAMMA * z).powi(2);
    assert!(
        (y_stiff[0] - exact_r).abs() < 1e-14 && y_stiff[0].abs() < 0.05,
        "expected exact L-stable R(-100) = {}, got {}",
        exact_r,
        y_stiff[0]
    );

    // Verify O(dt^2) on non-autonomous stiff linear ODE: y' = -10 y + 11 e^t, y(0) = 1 => y(t) = e^t.
    let mut ode_errors = Vec::new();
    for &n_steps in &[20usize, 40] {
        let dt = 1.0 / (n_steps as f64);
        let mut y = vec![1.0];
        for step in 0..n_steps {
            let t = (step as f64) * dt;
            y = sdirk2_step(
                t,
                dt,
                &y,
                |ts, ys| Ok(vec![-10.0 * ys[0] + 11.0 * ts.exp()]),
                |_ts, gamma_dt, rhs| Ok(vec![rhs[0] / (1.0 + 10.0 * gamma_dt)]),
            )
            .unwrap();
        }
        ode_errors.push((y[0] - 1.0_f64.exp()).abs());
    }
    let ode_ratio = ode_errors[0] / ode_errors[1];
    assert!(
        ode_ratio > 3.7,
        "expected O(dt^2) for sdirk2_step on forced ODE, got ratio {}",
        ode_ratio
    );

    // 2D stiff heat equation u_t - Delta u = f(x, y, t) on unit_square(8) with Q2:
    //   u(x, y, t) = exp(-t) * x(1-x)y(1-y)
    // Spatial factor belongs exactly to Q2 so spatial error is zero.
    let mesh = QuadMesh::unit_square(8).unwrap();
    let dofs = QuadDofHandler::new(&mesh, 2).unwrap();
    let mass = assemble_mass_quad_high_order(&mesh, &dofs).unwrap();
    let bubble = |p: Point2| p.x * (1.0 - p.x) * p.y * (1.0 - p.y);
    let bubble_grad = |p: Point2| {
        [
            (1.0 - 2.0 * p.x) * p.y * (1.0 - p.y),
            p.x * (1.0 - p.x) * (1.0 - 2.0 * p.y),
        ]
    };
    let spatial_rhs_fn = |p: Point2| {
        let laplacian_neg = 2.0 * (p.x * (1.0 - p.x) + p.y * (1.0 - p.y));
        laplacian_neg - bubble(p)
    };
    let (stiffness, load_spatial) = assemble_poisson_quad_q(&mesh, &dofs, spatial_rhs_fn).unwrap();

    let u0: Vec<f64> = dofs.dof_points().iter().copied().map(bubble).collect();
    let t0: f64 = 0.0;
    let t_end: f64 = 1.0;
    let exact_final = |p: Point2| (-t_end).exp() * bubble(p);
    let exact_final_grad = |p: Point2| {
        let g = bubble_grad(p);
        let s = (-t_end).exp();
        [s * g[0], s * g[1]]
    };

    let rhs_fn = |t: f64| -> dealii_rust::Result<Vec<f64>> {
        let scale = (-t).exp();
        Ok(load_spatial.iter().map(|&v| scale * v).collect())
    };
    let dirichlet_fn = |_t: f64, _dof: usize| Ok(0.0);

    let step_counts = [10usize, 20, 40];
    let mut sdirk2_errors = Vec::with_capacity(step_counts.len());
    let mut bdf2_errors = Vec::with_capacity(step_counts.len());

    for &n_steps in &step_counts {
        let u_sdirk2 = sdirk2_parabolic_integrate(
            &mass,
            &stiffness,
            dofs.boundary_dofs(),
            t0,
            t_end,
            n_steps,
            &u0,
            rhs_fn,
            dirichlet_fn,
        )
        .unwrap();
        let (l2_sdirk2, _) =
            quad_q_errors(&mesh, &dofs, &u_sdirk2, exact_final, exact_final_grad).unwrap();
        sdirk2_errors.push(l2_sdirk2);

        let u_bdf2 = bdf2_parabolic_integrate(
            &mass,
            &stiffness,
            dofs.boundary_dofs(),
            t0,
            t_end,
            n_steps,
            &u0,
            rhs_fn,
            dirichlet_fn,
        )
        .unwrap();
        let (l2_bdf2, _) =
            quad_q_errors(&mesh, &dofs, &u_bdf2, exact_final, exact_final_grad).unwrap();
        bdf2_errors.push(l2_bdf2);
    }

    let sdirk2_r1 = sdirk2_errors[0] / sdirk2_errors[1];
    let sdirk2_r2 = sdirk2_errors[1] / sdirk2_errors[2];
    assert!(
        sdirk2_r1 > 3.7 && sdirk2_r2 > 3.7,
        "expected O(dt^2) SDIRK2 convergence (~4x), got ratios ({}, {}) from {:?}",
        sdirk2_r1,
        sdirk2_r2,
        sdirk2_errors
    );

    let bdf2_r1 = bdf2_errors[0] / bdf2_errors[1];
    let bdf2_r2 = bdf2_errors[1] / bdf2_errors[2];
    assert!(
        bdf2_r1 > 3.7 && bdf2_r2 > 3.7,
        "expected O(dt^2) BDF2 convergence (~4x), got ratios ({}, {}) from {:?}",
        bdf2_r1,
        bdf2_r2,
        bdf2_errors
    );
}

#[test]
fn newmark_conserves_energy_and_converges_second_order_on_2d_wave_equation() {
    let sin_mode = |p: Point2| (PI * p.x).sin() * (PI * p.y).sin();
    let sin_mode_grad = |p: Point2| {
        [
            PI * (PI * p.x).cos() * (PI * p.y).sin(),
            PI * (PI * p.x).sin() * (PI * p.y).cos(),
        ]
    };

    // Part 1: Energy conservation over 200 steps on Q2 unit_square(4)
    let mesh_e = QuadMesh::unit_square(4).unwrap();
    let dofs_e = QuadDofHandler::new(&mesh_e, 2).unwrap();
    let n_e = dofs_e.dof_count();
    let (stiff_e, _) = assemble_poisson_quad_q(&mesh_e, &dofs_e, |_| 0.0).unwrap();
    let mass_e = assemble_mass_quad_high_order(&mesh_e, &dofs_e).unwrap();

    let mut u0_e: Vec<f64> = dofs_e.dof_points().iter().copied().map(sin_mode).collect();
    for &d in dofs_e.boundary_dofs() {
        u0_e[d] = 0.0;
    }
    let v0_e = vec![0.0; n_e];
    let e0 = wave_energy(&mass_e, &stiff_e, &u0_e, &v0_e).unwrap();

    let state_e = newmark_wave_integrate(
        &mass_e,
        &stiff_e,
        dofs_e.boundary_dofs(),
        NewmarkConfig::default(),
        0.0,
        2.0,
        200,
        &u0_e,
        &v0_e,
        |_| Ok(vec![0.0; n_e]),
        |_, _| Ok(0.0),
    )
    .unwrap();
    let e_final = wave_energy(&mass_e, &stiff_e, &state_e.u, &state_e.v).unwrap();
    let drift = (e_final - e0).abs();
    assert!(
        drift < 1e-11,
        "expected discrete wave energy drift < 1e-11, got {} (e0={}, e_final={})",
        drift,
        e0,
        e_final
    );

    // Part 2: Second-order O(dt^2) temporal convergence on Q4 unit_square(6)
    let mesh = QuadMesh::unit_square(6).unwrap();
    let dofs = QuadDofHandler::new(&mesh, 4).unwrap();
    let n = dofs.dof_count();
    let (stiffness, _) = assemble_poisson_quad_q(&mesh, &dofs, |_| 0.0).unwrap();
    let mass = assemble_mass_quad_high_order(&mesh, &dofs).unwrap();

    let mut u0: Vec<f64> = dofs.dof_points().iter().copied().map(sin_mode).collect();
    for &d in dofs.boundary_dofs() {
        u0[d] = 0.0;
    }
    let v0 = vec![0.0; n];

    let t_end = 1.0;
    let omega = std::f64::consts::SQRT_2 * PI;
    let time_factor = (omega * t_end).cos();
    let exact_u = |p: Point2| time_factor * sin_mode(p);
    let exact_grad = |p: Point2| {
        let g = sin_mode_grad(p);
        [time_factor * g[0], time_factor * g[1]]
    };

    let step_counts = [10usize, 20, 40];
    let mut l2_errors = Vec::with_capacity(step_counts.len());
    for &n_steps in &step_counts {
        let state = newmark_wave_integrate(
            &mass,
            &stiffness,
            dofs.boundary_dofs(),
            NewmarkConfig::default(),
            0.0,
            t_end,
            n_steps,
            &u0,
            &v0,
            |_| Ok(vec![0.0; n]),
            |_, _| Ok(0.0),
        )
        .unwrap();
        let (l2, _) = quad_q_errors(&mesh, &dofs, &state.u, exact_u, exact_grad).unwrap();
        l2_errors.push(l2);
    }

    let ratio_1 = l2_errors[0] / l2_errors[1];
    let ratio_2 = l2_errors[1] / l2_errors[2];
    assert!(
        ratio_1 > 3.8 && ratio_2 > 3.8,
        "expected O(dt^2) Newmark convergence (~4x), got ratios ({}, {}) from {:?}",
        ratio_1,
        ratio_2,
        l2_errors
    );
}

#[test]
fn time_stepping_rejects_invalid_inputs() {
    let mut coo_id = CooBuilder::new(2, 2);
    coo_id.add(0, 0, 1.0).unwrap();
    coo_id.add(1, 1, 1.0).unwrap();
    let id2 = coo_id.into_csr().unwrap();

    let mut coo_3 = CooBuilder::new(3, 3);
    coo_3.add(0, 0, 1.0).unwrap();
    coo_3.add(1, 1, 1.0).unwrap();
    coo_3.add(2, 2, 1.0).unwrap();
    let id3 = coo_3.into_csr().unwrap();

    let rect = CooBuilder::new(2, 3).into_csr().unwrap();
    let u2 = [1.0, 2.0];
    let v2 = [0.0, 0.0];
    let ok_rhs_ode = |_t: f64, y: &[f64]| Ok(y.to_vec());
    let ok_rhs_fem = |_t: f64| Ok(vec![0.0, 0.0]);
    let ok_bc = |_t: f64, _d: usize| Ok(0.0);

    // Invalid n_steps == 0
    assert!(rk4_integrate(0.0, 1.0, 0, &u2, ok_rhs_ode).is_err());
    assert!(
        sdirk2_parabolic_integrate(&id2, &id2, &[], 0.0, 1.0, 0, &u2, ok_rhs_fem, ok_bc).is_err()
    );
    assert!(
        bdf2_parabolic_integrate(&id2, &id2, &[], 0.0, 1.0, 0, &u2, ok_rhs_fem, ok_bc).is_err()
    );
    assert!(newmark_wave_integrate(
        &id2,
        &id2,
        &[],
        NewmarkConfig::default(),
        0.0,
        1.0,
        0,
        &u2,
        &v2,
        ok_rhs_fem,
        ok_bc
    )
    .is_err());

    // Invalid t_end <= t0 or non-finite time bounds
    for (t0, t_end) in [
        (1.0, 1.0),
        (2.0, 1.0),
        (f64::NAN, 1.0),
        (0.0, f64::INFINITY),
    ] {
        assert!(rk4_integrate(t0, t_end, 4, &u2, ok_rhs_ode).is_err());
        assert!(
            sdirk2_parabolic_integrate(&id2, &id2, &[], t0, t_end, 4, &u2, ok_rhs_fem, ok_bc)
                .is_err()
        );
        assert!(
            bdf2_parabolic_integrate(&id2, &id2, &[], t0, t_end, 4, &u2, ok_rhs_fem, ok_bc)
                .is_err()
        );
        assert!(newmark_wave_integrate(
            &id2,
            &id2,
            &[],
            NewmarkConfig::default(),
            t0,
            t_end,
            4,
            &u2,
            &v2,
            ok_rhs_fem,
            ok_bc
        )
        .is_err());
    }

    // Invalid dt in single-step functions
    for bad_dt in [0.0, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(rk4_step(0.0, bad_dt, &u2, ok_rhs_ode).is_err());
        assert!(sdirk2_step(0.0, bad_dt, &u2, ok_rhs_ode, |_, _, r| Ok(r.to_vec())).is_err());
        assert!(
            sdirk2_linear_fem_step(0.0, bad_dt, &u2, &id2, ok_rhs_fem, |_, _, r| Ok(r.to_vec()))
                .is_err()
        );
    }
    assert!(SDIRK2_GAMMA > 0.29 && SDIRK2_GAMMA < 0.30);

    // Invalid Newmark beta/gamma
    for bad_cfg in [
        NewmarkConfig {
            beta: -0.1,
            gamma: 0.5,
        },
        NewmarkConfig {
            beta: 0.25,
            gamma: -0.1,
        },
        NewmarkConfig {
            beta: f64::NAN,
            gamma: 0.5,
        },
        NewmarkConfig {
            beta: 0.25,
            gamma: f64::INFINITY,
        },
    ] {
        assert!(newmark_wave_integrate(
            &id2,
            &id2,
            &[],
            bad_cfg,
            0.0,
            1.0,
            4,
            &u2,
            &v2,
            ok_rhs_fem,
            ok_bc
        )
        .is_err());
    }

    // Dimension mismatches
    assert!(
        sdirk2_parabolic_integrate(&id2, &id3, &[], 0.0, 1.0, 2, &u2, ok_rhs_fem, ok_bc).is_err()
    );
    assert!(
        bdf2_parabolic_integrate(&rect, &rect, &[], 0.0, 1.0, 2, &u2, ok_rhs_fem, ok_bc).is_err()
    );
    assert!(
        sdirk2_parabolic_integrate(&id2, &id2, &[], 0.0, 1.0, 2, &[1.0], ok_rhs_fem, ok_bc)
            .is_err()
    );
    assert!(newmark_wave_integrate(
        &id2,
        &id2,
        &[],
        NewmarkConfig::default(),
        0.0,
        1.0,
        2,
        &u2,
        &[0.0],
        ok_rhs_fem,
        ok_bc
    )
    .is_err());
    assert!(wave_energy(&id2, &id3, &u2, &v2).is_err());
    assert!(wave_energy(&rect, &rect, &u2, &v2).is_err());
    assert!(wave_energy(&id2, &id2, &[1.0], &v2).is_err());
    assert!(wave_energy(&id2, &id2, &u2, &[0.0, f64::NAN]).is_err());

    // Invalid boundary_dofs (out of bounds or duplicate)
    assert!(
        sdirk2_parabolic_integrate(&id2, &id2, &[2], 0.0, 1.0, 2, &u2, ok_rhs_fem, ok_bc).is_err()
    );
    assert!(
        bdf2_parabolic_integrate(&id2, &id2, &[0, 0], 0.0, 1.0, 2, &u2, ok_rhs_fem, ok_bc).is_err()
    );

    // Callback errors / mismatched RHS length / non-finite values
    assert!(rk4_step(0.0, 0.1, &u2, |_, _| Ok(vec![1.0])).is_err());
    assert!(rk4_step(0.0, 0.1, &[f64::NAN, 1.0], ok_rhs_ode).is_err());
    assert!(rk4_step(0.0, 0.1, &u2, |_, _| Err(Error("boom".to_string()))).is_err());
    assert!(sdirk2_step(
        0.0,
        0.1,
        &u2,
        |_, _| Ok(vec![1.0, 2.0]),
        |_, _, _| Ok(vec![1.0])
    )
    .is_err());
    assert!(
        sdirk2_parabolic_integrate(&id2, &id2, &[0], 0.0, 1.0, 2, &u2, ok_rhs_fem, |_, _| Ok(
            f64::NAN
        ))
        .is_err()
    );
}
