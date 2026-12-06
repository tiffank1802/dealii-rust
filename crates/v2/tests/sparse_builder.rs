use dealii_rust_v2::Result;
use dealii_rust_v2::lac::{SparseBuilder, SparseMatrix};

fn expect_error<T>(result: Result<T>, expected: &str) {
    match result {
        Ok(_) => panic!("expected error {expected:?}, got Ok"),
        Err(error) => assert_eq!(error.to_string(), expected),
    }
}

#[test]
fn finalize_preserves_dimensions_and_empty_rows() {
    let mut builder = SparseBuilder::new(3, 2);
    builder.add(2, 1, 4.5).unwrap();

    let matrix = builder.finalize().unwrap();

    assert_eq!(matrix.rows(), 3);
    assert_eq!(matrix.cols(), 2);
    assert_eq!(matrix.row_ptr(), &[0, 0, 0, 1]);
    assert_eq!(matrix.col_idx(), &[1]);
    assert_eq!(matrix.values(), &[4.5]);
    assert_eq!(matrix.stored_entries(), 1);
}

#[test]
fn finalize_sums_duplicates_in_insertion_order() {
    let mut builder = SparseBuilder::new(2, 2);
    builder.add(0, 0, 1.0).unwrap();
    builder.add(0, 0, 2.0).unwrap();
    builder.add(0, 0, -0.5).unwrap();
    builder.add(1, 1, 7.0).unwrap();

    let matrix = builder.finalize().unwrap();

    assert_eq!(matrix.row_ptr(), &[0, 1, 2]);
    assert_eq!(matrix.col_idx(), &[0, 1]);
    assert_eq!(matrix.values(), &[2.5, 7.0]);
}

#[test]
fn finalize_is_deterministic_for_same_entries_in_different_order() {
    let mut first = SparseBuilder::new(2, 2);
    first.add(0, 1, 1.0).unwrap();
    first.add(0, 0, 2.0).unwrap();
    first.add(0, 1, 3.0).unwrap();

    let mut second = SparseBuilder::new(2, 2);
    second.add(0, 1, 3.0).unwrap();
    second.add(0, 0, 2.0).unwrap();
    second.add(0, 1, 1.0).unwrap();

    assert_eq!(first.finalize().unwrap(), second.finalize().unwrap());
}

#[test]
fn finalize_of_empty_builder_has_one_row_pointer() {
    let matrix = SparseBuilder::new(0, 0).finalize().unwrap();

    assert_eq!(matrix.row_ptr(), &[0]);
    assert_eq!(matrix.col_idx(), &[]);
    assert_eq!(matrix.values(), &[]);
}

#[test]
fn add_rejects_row_out_of_bounds() {
    let mut builder = SparseBuilder::new(2, 3);

    expect_error(builder.add(2, 0, 1.0), "matrix index out of bounds");
}

#[test]
fn add_rejects_column_out_of_bounds() {
    let mut builder = SparseBuilder::new(2, 3);

    expect_error(builder.add(0, 3, 1.0), "matrix index out of bounds");
}

#[test]
fn add_rejects_nonfinite_values() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut builder = SparseBuilder::new(1, 1);
        expect_error(builder.add(0, 0, value), "matrix entry must be finite");
    }
}

#[test]
fn finalize_rejects_nonfinite_duplicate_sum() {
    let mut builder = SparseBuilder::new(1, 1);
    builder.add(0, 0, f64::MAX).unwrap();
    builder.add(0, 0, f64::MAX).unwrap();

    expect_error(builder.finalize(), "nonfinite sum of matrix entries");
}

#[test]
fn finalize_rejects_dimension_overflow() {
    expect_error(
        SparseBuilder::new(usize::MAX, 1).finalize(),
        "matrix size overflow",
    );
}

#[test]
fn builder_exposes_dimensions_and_entry_count() {
    let mut builder = SparseBuilder::new(2, 4);
    assert_eq!((builder.rows(), builder.cols(), builder.len()), (2, 4, 0));

    builder.add(1, 3, 1.0).unwrap();
    assert_eq!(builder.len(), 1);
}

#[test]
fn get_returns_stored_and_implicit_zero_entries() {
    let mut builder = SparseBuilder::new(2, 2);
    builder.add(0, 1, 3.0).unwrap();
    let matrix = builder.finalize().unwrap();

    assert_eq!(matrix.get(0, 1).unwrap(), 3.0);
    assert_eq!(matrix.get(1, 0).unwrap(), 0.0);
    expect_error(matrix.get(0, 2), "matrix index out of bounds");
}

#[test]
fn mul_uses_the_finalized_csr_layout() {
    let mut builder = SparseBuilder::new(3, 2);
    builder.add(0, 1, 2.0).unwrap();
    builder.add(2, 0, -1.0).unwrap();
    builder.add(2, 0, 4.0).unwrap();
    let matrix = builder.finalize().unwrap();

    assert_eq!(matrix.mul(&[5.0, 7.0]).unwrap(), [14.0, 0.0, 15.0]);
    expect_error(matrix.mul(&[1.0]), "matrix/vector dimension mismatch");
    expect_error(matrix.mul(&[f64::NAN, 1.0]), "vector must be finite");
}

#[test]
fn sparse_matrix_is_debug_clone_and_comparable() {
    let mut builder = SparseBuilder::new(1, 1);
    builder.add(0, 0, 2.0).unwrap();
    let matrix = builder.finalize().unwrap();

    assert_eq!(matrix.clone(), matrix);
    assert!(format!("{matrix:?}").contains("SparseMatrix"));
}

#[test]
fn sparse_builder_type_is_from_the_standalone_crate() {
    fn accepts_v2_matrix(_matrix: &SparseMatrix) {}

    accepts_v2_matrix(&SparseBuilder::new(1, 1).finalize().unwrap());
}
