//! Integration tests for the v2 geometric multigrid.

use std::sync::Arc;

use dealii_rust_v2::base::Quadrature;
use dealii_rust_v2::fe::{FeDgq, FeQ};
use dealii_rust_v2::grid::FlatTriangulation;
use dealii_rust_v2::lac::{
    IdentityPreconditioner, LinearOperator, Preconditioner, SolverControl, solve_cg,
};
use dealii_rust_v2::mapping::MappingQ1;
use dealii_rust_v2::multigrid::{GeometricMultigrid, SmootherKind};

/// Deterministic pseudo-random values in `[-1, 1]`.
fn pseudo_random(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
            2.0 * unit - 1.0
        })
        .collect()
}

fn norm2(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// Coarse mesh: the unit square split into a 2x2 grid of quads.
fn coarse_mesh() -> FlatTriangulation<2> {
    let mut tria = FlatTriangulation::<2>::unit_hypercube().unwrap();
    tria.refine_global(1).unwrap();
    tria
}

fn multigrid(n_levels: usize, smoother: SmootherKind<f64>) -> GeometricMultigrid<2> {
    multigrid_from(1, n_levels, smoother)
}

/// Hierarchy whose coarse mesh is the unit square refined `coarse_refinements`
/// times.
fn multigrid_from(
    coarse_refinements: usize,
    n_levels: usize,
    smoother: SmootherKind<f64>,
) -> GeometricMultigrid<2> {
    let mut coarse = FlatTriangulation::<2>::unit_hypercube().unwrap();
    coarse.refine_global(coarse_refinements).unwrap();
    let fe = Arc::new(FeQ::<2>::new(1).unwrap());
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mapping = MappingQ1::<2>::new();
    let mut mg = GeometricMultigrid::new(coarse, fe, quadrature, mapping, n_levels).unwrap();
    mg.set_smoother(smoother);
    mg
}

/// Residual `b - A x` on `level`.
fn residual(mg: &GeometricMultigrid<2>, level: usize, x: &[f64], b: &[f64]) -> Vec<f64> {
    let matrix = mg.level_matrix(level).unwrap();
    let mut ax = vec![0.0; b.len()];
    matrix.mul(&mut ax, x).unwrap();
    b.iter().zip(ax.iter()).map(|(&bi, &ai)| bi - ai).collect()
}

/// Run `cycles` V-cycles as an iterative method and return the residual norms.
fn residual_history(mg: &GeometricMultigrid<2>, b: &[f64], cycles: usize) -> Vec<f64> {
    let finest = mg.finest_level();
    let n = b.len();
    let mut x = vec![0.0; n];
    let mut history = Vec::with_capacity(cycles + 1);
    history.push(norm2(&residual(mg, finest, &x, b)));
    for _ in 0..cycles {
        let r = residual(mg, finest, &x, b);
        let mut correction = vec![0.0; n];
        mg.cycle(&mut correction, &r).unwrap();
        for (xi, ci) in x.iter_mut().zip(correction) {
            *xi += ci;
        }
        history.push(norm2(&residual(mg, finest, &x, b)));
    }
    history
}

/// Asymptotic convergence factor over the last half of `cycles` iterations.
///
/// The first V-cycles also remove the high-frequency part of the initial error,
/// which makes the average over all cycles depend on the starting guess; the
/// tail ratio measures the asymptotic rate instead.
fn convergence_factor(
    coarse_refinements: usize,
    n_levels: usize,
    smoother: SmootherKind<f64>,
    cycles: usize,
) -> f64 {
    let mg = multigrid_from(coarse_refinements, n_levels, smoother);
    let n = mg.level_matrix(mg.finest_level()).unwrap().rows();
    let b = pseudo_random(n, 1234 + n_levels as u64);
    let history = residual_history(&mg, &b, cycles);
    let tail = cycles / 2;
    (history[cycles] / history[tail]).powf(1.0 / (cycles - tail) as f64)
}

#[test]
fn two_and_three_level_vcycles_reduce_residual() {
    for n_levels in [2, 3] {
        let mg = multigrid(n_levels, SmootherKind::Ssor { omega: 1.0 });
        let n = mg.level_matrix(mg.finest_level()).unwrap().rows();
        let b = pseudo_random(n, 99);
        let history = residual_history(&mg, &b, 5);
        assert!(history[0] > 0.0);
        for window in history.windows(2) {
            assert!(
                window[1] < window[0],
                "residual must decrease at {n_levels} levels: {history:?}"
            );
        }
        assert!(history[5] < 1e-2 * history[0], "history: {history:?}");
    }
}

#[test]
fn asymptotic_factor_is_below_one_and_improves_with_levels() {
    // Both hierarchies have the same finest mesh (8x8 quads): a 2-level cycle
    // with a 4x4 coarse mesh versus a 3-level cycle with a 2x2 coarse mesh.
    let smoother = SmootherKind::Ssor { omega: 1.0 };
    let factor_2 = convergence_factor(2, 2, smoother, 12);
    let factor_3 = convergence_factor(1, 3, smoother, 12);
    assert!(factor_2 < 1.0, "2-level factor {factor_2}");
    assert!(factor_3 < 1.0, "3-level factor {factor_3}");
    assert!(
        factor_3 <= factor_2,
        "3-level factor {factor_3} should not be worse than 2-level {factor_2}"
    );
}

#[test]
fn jacobi_and_ssor_smoothers_both_converge() {
    for smoother in [
        SmootherKind::Jacobi { omega: 0.7 },
        SmootherKind::Ssor { omega: 1.0 },
    ] {
        let factor = convergence_factor(1, 3, smoother, 12);
        assert!(factor < 1.0, "{smoother:?} factor {factor}");
    }
}

#[test]
fn vcycle_preconditions_cg() {
    let mg = multigrid(3, SmootherKind::Ssor { omega: 1.0 });
    let finest = mg.finest_level();
    let matrix = mg.level_matrix(finest).unwrap();
    let n = matrix.rows();
    let b = pseudo_random(n, 5);
    let control = SolverControl {
        max_iters: 500,
        tol: 1e-8,
    };

    let mut x_plain = vec![0.0; n];
    let plain = solve_cg(matrix, &b, &mut x_plain, &IdentityPreconditioner, control).unwrap();

    let mut x_preconditioned = vec![0.0; n];
    let preconditioned = solve_cg(matrix, &b, &mut x_preconditioned, &mg, control).unwrap();

    assert!(
        preconditioned.iterations < plain.iterations,
        "MG-preconditioned CG took {} iterations, unpreconditioned took {}",
        preconditioned.iterations,
        plain.iterations
    );
    assert!(preconditioned.residual_norm <= control.tol);
    let final_residual = norm2(&residual(&mg, finest, &x_preconditioned, &b));
    assert!(final_residual <= 1e-6, "final residual {final_residual}");
}

#[test]
fn prolongation_and_restriction_are_adjoint() {
    let mg = multigrid(3, SmootherKind::Ssor { omega: 1.0 });
    for level in 0..mg.n_levels() - 1 {
        let coarse = mg.level_dof_handler(level).unwrap().n_dofs();
        let fine = mg.level_dof_handler(level + 1).unwrap().n_dofs();
        let x = pseudo_random(coarse, 11 + level as u64);
        let y = pseudo_random(fine, 22 + level as u64);
        let mut px = vec![0.0; fine];
        mg.prolongate(level, &mut px, &x).unwrap();
        let mut pty = vec![0.0; coarse];
        mg.restrict(level, &mut pty, &y).unwrap();
        let lhs: f64 = px.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = x.iter().zip(pty.iter()).map(|(a, b)| a * b).sum();
        let scale = lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            (lhs - rhs).abs() <= 1e-12 * scale,
            "level {level}: <Px, y> = {lhs} but <x, P^T y> = {rhs}"
        );
    }
}

#[test]
fn prolongation_reproduces_constants() {
    let mg = multigrid(3, SmootherKind::Ssor { omega: 1.0 });
    for level in 0..mg.n_levels() - 1 {
        let coarse = mg.level_dof_handler(level).unwrap().n_dofs();
        let fine = mg.level_dof_handler(level + 1).unwrap().n_dofs();
        let ones = vec![1.0; coarse];
        let mut interpolated = vec![0.0; fine];
        mg.prolongate(level, &mut interpolated, &ones).unwrap();
        for (dof, &value) in interpolated.iter().enumerate() {
            assert!(
                (value - 1.0).abs() <= 1e-12,
                "level {level} fine DoF {dof}: {value} != 1"
            );
        }
    }
}

#[test]
fn single_level_cycle_solves_exactly() {
    let mg = multigrid(1, SmootherKind::Ssor { omega: 1.0 });
    let finest = mg.finest_level();
    let matrix = mg.level_matrix(finest).unwrap();
    let n = matrix.rows();
    let b = pseudo_random(n, 7);
    let mut x = vec![0.0; n];
    mg.cycle(&mut x, &b).unwrap();
    let r = residual(&mg, finest, &x, &b);
    assert!(norm2(&r) <= 1e-10, "residual {}", norm2(&r));
}

#[test]
fn tuning_accessors_are_exposed() {
    let mut mg = multigrid(2, SmootherKind::Ssor { omega: 1.0 });
    assert_eq!(mg.n_levels(), 2);
    assert_eq!(mg.finest_level(), 1);
    assert_eq!(mg.pre_smoothing_steps(), 1);
    assert_eq!(mg.post_smoothing_steps(), 1);
    mg.set_smoothing_steps(2, 3);
    assert_eq!(mg.pre_smoothing_steps(), 2);
    assert_eq!(mg.post_smoothing_steps(), 3);
    mg.set_smoother(SmootherKind::Jacobi { omega: 0.5 });
    assert_eq!(mg.smoother(), &SmootherKind::Jacobi { omega: 0.5 });

    // The LinearOperator adapter applies one V-cycle and reports the finest
    // dimension.
    let n = mg.level_matrix(1).unwrap().rows();
    let operator: &dyn LinearOperator<Vec<f64>, f64> = &mg;
    assert_eq!(operator.dim(), n);
    let src = pseudo_random(n, 3);
    let mut via_trait = vec![0.0; n];
    operator.vmult(&mut via_trait, &src).unwrap();
    let mut via_preconditioner = vec![0.0; n];
    Preconditioner::apply(&mg, &mut via_preconditioner, &src).unwrap();
    assert_eq!(via_trait, via_preconditioner);
}

#[test]
fn rejects_zero_levels() {
    let fe = Arc::new(FeQ::<2>::new(1).unwrap());
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mapping = MappingQ1::<2>::new();
    let result = GeometricMultigrid::new(coarse_mesh(), fe, quadrature, mapping, 0);
    assert!(result.is_err());
}

#[test]
fn rejects_non_nested_element() {
    // Discontinuous support points are not nested under uniform refinement.
    let fe = Arc::new(FeDgq::<2>::new(1).unwrap());
    let quadrature = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mapping = MappingQ1::<2>::new();
    let result = GeometricMultigrid::new(coarse_mesh(), fe, quadrature, mapping, 2);
    assert!(result.is_err());
}

#[test]
fn rejects_bad_level_and_vector_indices() {
    let mg = multigrid(2, SmootherKind::Ssor { omega: 1.0 });
    assert!(mg.level_matrix(2).is_err());
    assert!(mg.level_dof_handler(2).is_err());
    assert!(mg.prolongation(1).is_err());

    let coarse = mg.level_dof_handler(0).unwrap().n_dofs();
    let fine = mg.level_dof_handler(1).unwrap().n_dofs();
    let x = vec![0.0; coarse];
    let mut wrong = vec![0.0; fine - 1];
    assert!(mg.prolongate(0, &mut wrong, &x).is_err());
    let y = vec![0.0; fine];
    let mut wrong_coarse = vec![0.0; coarse + 1];
    assert!(mg.restrict(0, &mut wrong_coarse, &y).is_err());

    let n = mg.level_matrix(1).unwrap().rows();
    let mut dst = vec![0.0; n - 1];
    assert!(mg.cycle(&mut dst, &vec![0.0; n]).is_err());
    let mut dst = vec![0.0; n];
    let mut nonfinite = vec![0.0; n];
    nonfinite[0] = f64::INFINITY;
    assert!(mg.cycle(&mut dst, &nonfinite).is_err());
}
