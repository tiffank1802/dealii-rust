use dealii_rust_v2::{Error, Result};

#[test]
fn error_display_preserves_the_validation_message() {
    let error = Error("matrix index out of bounds".to_string());

    assert_eq!(error.to_string(), "matrix index out of bounds");
}

#[test]
fn error_implements_the_std_error_trait() {
    fn assert_std_error<E: std::error::Error>() {}

    assert_std_error::<Error>();
}

#[test]
fn result_alias_uses_the_crate_local_error() {
    let ok: Result<u8> = Ok(7);
    let err: Result<u8> = Err(Error("local failure".to_string()));

    assert_eq!(ok.unwrap(), 7);
    assert_eq!(err.unwrap_err().0, "local failure");
}
