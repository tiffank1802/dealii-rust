use dealii_rust_v2::Result;
use dealii_rust_v2::dofs::AffineConstraints;
use dealii_rust_v2::lac::{
    IdentityPreconditioner, SolverControl, SparseBuilder, SparseMatrix, solve_cg,
};

fn expect_error<T>(result: Result<T>, expected: &str) {
    match result {
        Ok(_) => panic!("expected error {expected:?}, got Ok"),
        Err(error) => assert_eq!(error.to_string(), expected),
    }
}

fn near(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

/// Small symmetric positive definite matrix.
fn spd_matrix() -> SparseMatrix {
    let mut builder = SparseBuilder::new(3, 3);
    builder.add(0, 0, 4.0).unwrap();
    builder.add(0, 1, 1.0).unwrap();
    builder.add(1, 0, 1.0).unwrap();
    builder.add(1, 1, 3.0).unwrap();
    builder.add(1, 2, 1.0).unwrap();
    builder.add(2, 1, 1.0).unwrap();
    builder.add(2, 2, 2.0).unwrap();
    builder.finalize().unwrap()
}

fn identity(size: usize) -> SparseMatrix {
    let mut builder = SparseBuilder::new(size, size);
    for i in 0..size {
        builder.add(i, i, 1.0).unwrap();
    }
    builder.finalize().unwrap()
}

#[test]
fn single_constraint_records_entries_and_inhomogeneity() {
    let mut constraints = AffineConstraints::<f64>::new(4);
    constraints.add_line(2).unwrap();
    constraints.add_line(2).unwrap();
    constraints.add_entry(2, 0, 0.5).unwrap();
    constraints.add_entry(2, 1, 0.25).unwrap();
    constraints.set_inhomogeneity(2, 1.5).unwrap();

    assert!(constraints.is_constrained(2));
    assert!(!constraints.is_constrained(0));
    assert!(!constraints.is_constrained(9));
    assert!(!constraints.is_closed());

    constraints.close().unwrap();
    constraints.close().unwrap();
    assert!(constraints.is_closed());

    let line = constraints.get(2).unwrap().unwrap();
    assert_eq!(line.entries(), &[(0, 0.5), (1, 0.25)]);
    assert_eq!(line.inhomogeneity(), 1.5);
    assert!(constraints.get(0).unwrap().is_none());
}

#[test]
fn close_resolves_chains_of_entries_and_inhomogeneities() {
    let mut constraints = AffineConstraints::new(3);
    constraints.add_constraint(2, &[(1, 0.5)], 1.0).unwrap();
    constraints.add_constraint(1, &[(0, 2.0)], 3.0).unwrap();
    constraints.close().unwrap();

    let line1 = constraints.get(1).unwrap().unwrap();
    assert_eq!(line1.entries(), &[(0, 2.0)]);
    assert_eq!(line1.inhomogeneity(), 3.0);

    let line2 = constraints.get(2).unwrap().unwrap();
    assert_eq!(line2.entries(), &[(0, 1.0)]);
    assert_eq!(line2.inhomogeneity(), 2.5);
}

#[test]
fn close_merges_duplicate_entries_and_discards_zeros() {
    let mut constraints = AffineConstraints::new(2);
    constraints.add_line(1).unwrap();
    constraints.add_entry(1, 0, 0.5).unwrap();
    constraints.add_entry(1, 0, 0.25).unwrap();
    constraints.add_entry(1, 0, -0.75).unwrap();
    constraints.close().unwrap();

    assert!(constraints.get(1).unwrap().unwrap().entries().is_empty());
}

#[test]
fn close_detects_direct_and_indirect_cycles() {
    let mut self_loop = AffineConstraints::new(1);
    self_loop.add_constraint(0, &[(0, 1.0)], 0.0).unwrap();
    expect_error(self_loop.close(), "cyclic affine constraints");

    let mut indirect = AffineConstraints::new(3);
    indirect.add_constraint(0, &[(1, 1.0)], 0.0).unwrap();
    indirect.add_constraint(1, &[(2, 1.0)], 0.0).unwrap();
    indirect.add_constraint(2, &[(0, 1.0)], 0.0).unwrap();
    expect_error(indirect.close(), "cyclic affine constraints");
}

#[test]
fn zero_self_entry_is_not_a_cycle() {
    let mut constraints = AffineConstraints::new(1);
    constraints.add_constraint(0, &[(0, 0.0)], 1.0).unwrap();
    constraints.close().unwrap();

    let line = constraints.get(0).unwrap().unwrap();
    assert!(line.entries().is_empty());
    assert_eq!(line.inhomogeneity(), 1.0);
}

#[test]
fn condense_preserves_symmetry_and_projects_the_right_hand_side() {
    let matrix = spd_matrix();
    let mut constraints = AffineConstraints::new(3);
    constraints.add_constraint(2, &[], 1.0).unwrap();
    constraints.close().unwrap();

    assert_eq!(constraints.free_dofs(), vec![0, 1]);
    let (reduced, reduced_rhs) = constraints.condense(&matrix, &[1.0, 2.0, 3.0]).unwrap();

    assert_eq!((reduced.rows(), reduced.cols()), (2, 2));
    near(reduced.get(0, 0).unwrap(), 4.0);
    near(reduced.get(0, 1).unwrap(), 1.0);
    near(reduced.get(1, 0).unwrap(), 1.0);
    near(reduced.get(1, 1).unwrap(), 3.0);
    // b - A g = [1, 1, 1] and the constrained dof is projected away.
    near(reduced_rhs[0], 1.0);
    near(reduced_rhs[1], 1.0);
}

#[test]
fn condensed_spd_system_solves_and_reconstructs_the_constrained_solution() {
    let matrix = spd_matrix();
    let mut constraints = AffineConstraints::new(3);
    constraints.add_constraint(2, &[], 1.0).unwrap();
    constraints.close().unwrap();

    let (reduced, reduced_rhs) = constraints.condense(&matrix, &[1.0, 2.0, 3.0]).unwrap();
    let mut solution = vec![0.0; reduced.rows()];
    solve_cg(
        &reduced,
        &reduced_rhs,
        &mut solution,
        &IdentityPreconditioner,
        SolverControl {
            max_iters: 50,
            tol: 1e-13,
        },
    )
    .unwrap();

    let full = constraints.reconstruct(&solution).unwrap();
    near(full[2], 1.0);
    let residual = matrix.mul(&full).unwrap();
    near(residual[0], 1.0);
    near(residual[1], 2.0);
}

#[test]
fn chained_inhomogeneous_constraints_condense_and_reconstruct() {
    let matrix = identity(3);
    let mut constraints = AffineConstraints::new(3);
    constraints.add_constraint(2, &[(1, 0.5)], 1.0).unwrap();
    constraints.add_constraint(1, &[(0, 2.0)], 3.0).unwrap();
    constraints.close().unwrap();

    assert_eq!(constraints.free_dofs(), vec![0]);
    let (reduced, reduced_rhs) = constraints.condense(&matrix, &[1.0, 2.0, 3.0]).unwrap();
    // C = [1, 2, 1]^T, g = [0, 3, 2.5], so CᵀAC = 6 and Cᵀ(b - Ag) = -0.5.
    near(reduced.get(0, 0).unwrap(), 6.0);
    near(reduced_rhs[0], -0.5);

    let full = constraints.reconstruct(&[-0.5 / 6.0]).unwrap();
    near(full[0], -1.0 / 12.0);
    near(full[1], 17.0 / 6.0);
    near(full[2], 29.0 / 12.0);
    near(full[2], 0.5 * full[1] + 1.0);
}

#[test]
fn fully_constrained_system_has_an_empty_reduced_system() {
    let mut constraints = AffineConstraints::new(2);
    constraints.add_constraint(0, &[], 3.0).unwrap();
    constraints.add_constraint(1, &[(0, 2.0)], 1.0).unwrap();
    constraints.close().unwrap();

    assert!(constraints.free_dofs().is_empty());
    let (reduced, reduced_rhs) = constraints.condense(&identity(2), &[5.0, 6.0]).unwrap();
    assert_eq!((reduced.rows(), reduced.cols()), (0, 0));
    assert!(reduced_rhs.is_empty());

    let full = constraints.reconstruct(&[]).unwrap();
    assert_eq!(full, vec![3.0, 7.0]);
}

#[test]
fn zero_dimensional_constraints_condense_to_empty() {
    let mut constraints = AffineConstraints::<f64>::new(0);
    constraints.close().unwrap();
    assert!(constraints.free_dofs().is_empty());

    let empty = SparseBuilder::new(0, 0).finalize().unwrap();
    let (reduced, reduced_rhs) = constraints.condense(&empty, &[]).unwrap();
    assert_eq!((reduced.rows(), reduced.cols()), (0, 0));
    assert!(reduced_rhs.is_empty());
    assert!(constraints.reconstruct(&[]).unwrap().is_empty());
}

#[test]
fn condense_vector_projects_onto_the_reduced_space() {
    let mut constraints = AffineConstraints::new(3);
    constraints
        .add_constraint(2, &[(0, 0.5), (1, 0.25)], 0.0)
        .unwrap();
    constraints.close().unwrap();

    assert_eq!(
        constraints.condense_vector(&[1.0, 2.0, 4.0]).unwrap(),
        vec![3.0, 3.0]
    );

    let mut inhomogeneous = AffineConstraints::new(1);
    inhomogeneous.add_constraint(0, &[], 2.0).unwrap();
    inhomogeneous.close().unwrap();
    expect_error(
        inhomogeneous.condense_vector(&[1.0]),
        "vector condensation requires homogeneous constraints",
    );
}

#[test]
fn invalid_entries_are_rejected_explicitly() {
    let mut constraints = AffineConstraints::<f64>::new(2);

    expect_error(constraints.add_line(2), "constraint index out of bounds");
    expect_error(
        constraints.add_entry(0, 0, 1.0),
        "cannot add entry to unconstrained line",
    );

    constraints.add_line(0).unwrap();
    expect_error(
        constraints.add_entry(0, 2, 1.0),
        "constraint index out of bounds",
    );
    expect_error(
        constraints.add_entry(0, 1, f64::NAN),
        "constraint entry must be finite",
    );
    expect_error(
        constraints.set_inhomogeneity(0, f64::INFINITY),
        "constraint inhomogeneity must be finite",
    );
    expect_error(
        constraints.set_inhomogeneity(1, 0.0),
        "cannot set inhomogeneity of unconstrained line",
    );
    expect_error(constraints.get(2), "constraint index out of bounds");

    let mut other = AffineConstraints::<f64>::new(2);
    expect_error(
        other.add_constraint(1, &[(3, 1.0)], 0.0),
        "constraint index out of bounds",
    );
    expect_error(
        other.add_constraint(1, &[(0, f64::NAN)], 0.0),
        "constraint entry must be finite",
    );
    expect_error(
        other.add_constraint(1, &[(0, 1.0)], f64::NAN),
        "constraint inhomogeneity must be finite",
    );
}

#[test]
fn mutators_and_condense_reject_invalid_state() {
    let matrix = spd_matrix();
    let mut constraints = AffineConstraints::new(3);
    constraints.add_line(0).unwrap();

    expect_error(
        constraints.condense(&matrix, &[0.0; 3]),
        "affine constraints must be closed before condensation",
    );
    expect_error(
        constraints.reconstruct(&[0.0; 2]),
        "affine constraints must be closed before condensation",
    );

    constraints.close().unwrap();
    expect_error(
        constraints.add_line(1),
        "affine constraints are already closed",
    );
    expect_error(
        constraints.add_entry(0, 1, 1.0),
        "affine constraints are already closed",
    );
    expect_error(
        constraints.set_inhomogeneity(0, 1.0),
        "affine constraints are already closed",
    );
    expect_error(
        constraints.add_constraint(1, &[], 0.0),
        "affine constraints are already closed",
    );
}

#[test]
fn condense_rejects_dimension_and_finiteness_mismatches() {
    let mut constraints = AffineConstraints::new(2);
    constraints.close().unwrap();

    expect_error(
        constraints.condense(&spd_matrix(), &[0.0, 0.0]),
        "constraint/matrix dimension mismatch",
    );
    expect_error(
        constraints.condense(&identity(2), &[0.0]),
        "constraint/vector dimension mismatch",
    );
    expect_error(
        constraints.condense(&identity(2), &[f64::NAN, 0.0]),
        "right hand side must be finite",
    );
    expect_error(
        constraints.condense_vector(&[0.0]),
        "constraint/vector dimension mismatch",
    );
    expect_error(
        constraints.condense_vector(&[f64::INFINITY, 0.0]),
        "vector must be finite",
    );
    expect_error(
        constraints.reconstruct(&[0.0]),
        "constraint/reduced vector dimension mismatch",
    );
    expect_error(
        constraints.reconstruct(&[f64::NAN, 0.0]),
        "reduced vector must be finite",
    );
}
