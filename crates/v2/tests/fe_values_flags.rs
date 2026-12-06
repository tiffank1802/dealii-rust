//! Integration tests for `UpdateFlags` introspection, required-flag
//! validation, and the fallible accessors of [`FEValues`] and
//! [`FEFaceValues`].
//!
//! The panicking accessors stay part of the public API for compatibility;
//! these tests pin their documented behavior next to the `try_*` variants that
//! report the same failures as `Err` values instead.

use dealii_rust_v2::base::{Point, Quadrature};
use dealii_rust_v2::fe::{FESystem, FeQ};
use dealii_rust_v2::fe_values::{FEFaceValues, FEValues, FaceQuadrature, UpdateFlags};
use dealii_rust_v2::grid::CellGeometry;
use dealii_rust_v2::mapping::MappingQ1;

/// Unit square `[0, 1]^2` in the canonical lexicographic local vertex order
/// (axis 0 fastest: `(0,0)`, `(1,0)`, `(0,1)`, `(1,1)`).
fn unit_square() -> CellGeometry<2, 2> {
    CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
        ],
    }
}

fn cell_values(flags: UpdateFlags) -> FEValues<'static, 2, 2> {
    // The mapping, element, and quadrature are leaked through `Box::leak` only
    // to keep the helper's return type free of three lifetimes; the objects are
    // tiny and live for the duration of the test process.
    let mapping: &'static MappingQ1<2> = Box::leak(Box::new(MappingQ1::<2>::new()));
    let fe: &'static FeQ<2> = Box::leak(Box::new(FeQ::<2>::new(1).unwrap()));
    let quadrature: &'static Quadrature<2> =
        Box::leak(Box::new(Quadrature::<2>::gauss_legendre(2).unwrap()));
    FEValues::new(mapping, fe, quadrature, flags).unwrap()
}

fn taylor_hood_values(flags: UpdateFlags) -> FEValues<'static, 2, 2> {
    let mapping: &'static MappingQ1<2> = Box::leak(Box::new(MappingQ1::<2>::new()));
    let fe: &'static FESystem<2> = Box::leak(Box::new(FESystem::<2>::taylor_hood(2).unwrap()));
    let quadrature: &'static Quadrature<2> =
        Box::leak(Box::new(Quadrature::<2>::gauss_legendre(2).unwrap()));
    FEValues::new(mapping, fe, quadrature, flags).unwrap()
}

fn face_values(
    fe: &'static dyn dealii_rust_v2::fe::FiniteElement<2>,
    flags: UpdateFlags,
) -> FEFaceValues<'static, 2, 2> {
    let mapping: &'static MappingQ1<2> = Box::leak(Box::new(MappingQ1::<2>::new()));
    let quadrature: &'static FaceQuadrature<2> =
        Box::leak(Box::new(FaceQuadrature::<2>::gauss_legendre(2).unwrap()));
    FEFaceValues::new(mapping, fe, quadrature, flags).unwrap()
}

#[test]
fn update_flags_name_themselves_and_compute_missing_bits() {
    assert!(UpdateFlags::NONE.is_empty());
    assert!(!UpdateFlags::VALUES.is_empty());

    let have = UpdateFlags::VALUES | UpdateFlags::JXW;
    assert_eq!(
        have.missing(UpdateFlags::VALUES | UpdateFlags::JXW | UpdateFlags::GRADIENTS),
        UpdateFlags::GRADIENTS
    );
    assert!(have.missing(have).is_empty());
    assert_eq!(UpdateFlags::NONE.missing(have), have);

    assert_eq!(format!("{}", UpdateFlags::NONE), "NONE");
    let text = format!("{}", UpdateFlags::VALUES | UpdateFlags::GRADIENTS);
    assert!(text.contains("VALUES"), "{text}");
    assert!(text.contains("GRADIENTS"), "{text}");
    assert!(!text.contains("JXW"), "{text}");
}

#[test]
fn cell_flags_reflect_constructor_flags() {
    let partial = cell_values(UpdateFlags::VALUES | UpdateFlags::JXW);
    assert_eq!(partial.flags(), UpdateFlags::VALUES | UpdateFlags::JXW);
    assert!(partial.has_values());
    assert!(!partial.has_gradients());
    assert!(partial.has_jxw());
    assert!(!partial.has_quadrature_points());

    let all = cell_values(UpdateFlags::ALL);
    assert_eq!(all.flags(), UpdateFlags::ALL);
    assert!(all.has_values());
    assert!(all.has_gradients());
    assert!(all.has_jxw());
    assert!(all.has_quadrature_points());

    let none = cell_values(UpdateFlags::NONE);
    assert_eq!(none.flags(), UpdateFlags::NONE);
    assert!(!none.has_values());
    assert!(!none.has_gradients());
    assert!(!none.has_jxw());
    assert!(!none.has_quadrature_points());
}

#[test]
fn face_flags_reflect_constructor_flags_and_face_all_semantics() {
    assert_eq!(
        UpdateFlags::FACE_ALL,
        UpdateFlags::ALL | UpdateFlags::NORMALS
    );
    assert!(UpdateFlags::FACE_ALL.contains(UpdateFlags::ALL));
    assert!(UpdateFlags::FACE_ALL.contains(UpdateFlags::NORMALS));

    let fe: &'static FeQ<2> = Box::leak(Box::new(FeQ::<2>::new(1).unwrap()));
    let face_all = face_values(fe, UpdateFlags::FACE_ALL);
    assert_eq!(face_all.flags(), UpdateFlags::FACE_ALL);
    assert!(face_all.has_values());
    assert!(face_all.has_gradients());
    assert!(face_all.has_jxw());
    assert!(face_all.has_normals());
    assert!(face_all.has_quadrature_points());

    let partial = face_values(fe, UpdateFlags::VALUES | UpdateFlags::JXW);
    assert_eq!(partial.flags(), UpdateFlags::VALUES | UpdateFlags::JXW);
    assert!(partial.has_values());
    assert!(!partial.has_gradients());
    assert!(partial.has_jxw());
    assert!(!partial.has_normals());
    assert!(!partial.has_quadrature_points());
}

#[test]
fn validate_succeeds_when_all_required_flags_are_present() {
    let all = cell_values(UpdateFlags::ALL);
    assert!(all.validate(UpdateFlags::NONE).is_ok());
    assert!(all.validate(UpdateFlags::VALUES).is_ok());
    assert!(
        all.validate(UpdateFlags::VALUES | UpdateFlags::GRADIENTS)
            .is_ok()
    );
    assert!(all.validate(UpdateFlags::ALL).is_ok());

    let fe: &'static FeQ<2> = Box::leak(Box::new(FeQ::<2>::new(1).unwrap()));
    let face_all = face_values(fe, UpdateFlags::FACE_ALL);
    assert!(face_all.validate(UpdateFlags::ALL).is_ok());
    assert!(face_all.validate(UpdateFlags::NORMALS).is_ok());
    assert!(face_all.validate(UpdateFlags::FACE_ALL).is_ok());
}

#[test]
fn validate_names_every_missing_flag() {
    let partial = cell_values(UpdateFlags::VALUES);
    let error = partial
        .validate(UpdateFlags::VALUES | UpdateFlags::GRADIENTS | UpdateFlags::JXW)
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("GRADIENTS"), "{message}");
    assert!(message.contains("JXW"), "{message}");
    assert!(!message.contains("VALUES"), "{message}");

    for (flag, name) in [
        (UpdateFlags::GRADIENTS, "GRADIENTS"),
        (UpdateFlags::JXW, "JXW"),
        (UpdateFlags::QUAD_POINTS, "QUAD_POINTS"),
        (UpdateFlags::NORMALS, "NORMALS"),
    ] {
        let error = partial.validate(flag).unwrap_err();
        assert!(
            error.to_string().contains(name),
            "missing {name} not named in {error}"
        );
    }

    let fe: &'static FeQ<2> = Box::leak(Box::new(FeQ::<2>::new(1).unwrap()));
    let face = face_values(fe, UpdateFlags::VALUES | UpdateFlags::JXW);
    let error = face.validate(UpdateFlags::NORMALS).unwrap_err();
    assert!(error.to_string().contains("NORMALS"), "{error}");
}

#[test]
fn try_scalar_and_try_vector_check_component_ranges() {
    let values = taylor_hood_values(UpdateFlags::VALUES | UpdateFlags::JXW);
    assert!(values.try_scalar(0).is_ok());
    assert!(values.try_scalar(values.n_components() - 1).is_ok());
    assert!(values.try_scalar(values.n_components()).is_err());
    assert!(values.try_scalar(usize::MAX).is_err());

    assert!(values.try_vector(0).is_ok());
    assert!(values.try_vector(1).is_ok());
    assert!(values.try_vector(values.n_components() - 1).is_err());
    assert!(values.try_vector(usize::MAX).is_err());

    // A scalar element has a single component, so no 2-wide vector fits.
    let scalar = cell_values(UpdateFlags::VALUES);
    assert!(scalar.try_scalar(0).is_ok());
    assert!(scalar.try_scalar(1).is_err());
    assert!(scalar.try_vector(0).is_err());
}

#[test]
fn try_extractors_report_missing_values_and_gradients() {
    let values = taylor_hood_values(UpdateFlags::VALUES | UpdateFlags::JXW);
    let scalar = values.try_scalar(0).unwrap();
    assert!(scalar.try_value(0, 0).is_ok());
    let error = scalar.try_gradient(0, 0).unwrap_err();
    assert!(error.to_string().contains("GRADIENTS"), "{error}");

    let vector = values.try_vector(0).unwrap();
    assert!(vector.try_value(0, 0).is_ok());
    for error in [
        vector.try_gradient(0, 0).unwrap_err(),
        vector.try_symmetric_gradient(0, 0).unwrap_err(),
        vector.try_divergence(0, 0).unwrap_err(),
        vector.try_curl(0, 0).unwrap_err(),
    ] {
        assert!(error.to_string().contains("GRADIENTS"), "{error}");
    }

    // Gradients need a reinitialized cell even when the flag is enabled.
    let gradients = taylor_hood_values(UpdateFlags::GRADIENTS);
    let scalar = gradients.try_scalar(0).unwrap();
    let error = scalar.try_gradient(0, 0).unwrap_err();
    assert!(error.to_string().contains("reinit"), "{error}");
    let error = scalar.try_value(0, 0).unwrap_err();
    assert!(error.to_string().contains("VALUES"), "{error}");
}

#[test]
fn try_extractors_check_dof_component_and_quadrature_indices() {
    let mut values = taylor_hood_values(UpdateFlags::ALL);
    values.reinit(&unit_square()).unwrap();
    let n_dofs = values.dofs_per_cell();
    let n_q_points = values.n_quadrature_points();

    let scalar = values.try_scalar(0).unwrap();
    assert!(scalar.try_value(0, 0).is_ok());
    assert!(scalar.try_value(n_dofs, 0).is_err());
    assert!(scalar.try_value(0, n_q_points).is_err());
    assert!(scalar.try_value(0, usize::MAX).is_err());

    let vector = values.try_vector(0).unwrap();
    assert!(vector.try_gradient(0, 0).is_ok());
    assert!(vector.try_gradient(n_dofs, 0).is_err());
    assert!(vector.try_gradient(0, n_q_points).is_err());
    assert!(vector.try_symmetric_gradient(0, n_q_points).is_err());
    assert!(vector.try_divergence(0, n_q_points).is_err());
    assert!(vector.try_curl(0, n_q_points).is_err());
}

#[test]
fn try_component_accessors_check_flags_bounds_and_reinit() {
    let mut all = taylor_hood_values(UpdateFlags::ALL);
    all.reinit(&unit_square()).unwrap();
    let n_dofs = all.dofs_per_cell();
    let n_components = all.n_components();
    let n_q_points = all.n_quadrature_points();

    assert!(all.try_shape_value_component(0, 0, 0).is_ok());
    assert!(all.try_shape_grad_component(0, 0, 0).is_ok());
    assert!(all.try_shape_value(0, 0).is_ok());
    assert!(all.try_shape_grad(0, 0).is_ok());
    assert!(all.try_jxw(0).is_ok());
    assert!(all.try_quadrature_point(0).is_ok());

    assert!(all.try_shape_value_component(n_dofs, 0, 0).is_err());
    assert!(all.try_shape_value_component(0, n_components, 0).is_err());
    assert!(all.try_shape_value_component(0, 0, n_q_points).is_err());
    assert!(all.try_shape_grad_component(n_dofs, 0, 0).is_err());
    assert!(all.try_shape_grad_component(0, n_components, 0).is_err());
    assert!(all.try_shape_grad_component(0, 0, n_q_points).is_err());
    assert!(all.try_jxw(n_q_points).is_err());
    assert!(all.try_quadrature_point(n_q_points).is_err());

    let values_only = taylor_hood_values(UpdateFlags::VALUES);
    let error = values_only.try_shape_grad_component(0, 0, 0).unwrap_err();
    assert!(error.to_string().contains("GRADIENTS"), "{error}");
    let error = values_only.try_jxw(0).unwrap_err();
    assert!(error.to_string().contains("JXW"), "{error}");
    let error = values_only.try_quadrature_point(0).unwrap_err();
    assert!(error.to_string().contains("QUAD_POINTS"), "{error}");

    let gradients = taylor_hood_values(UpdateFlags::GRADIENTS);
    let error = gradients.try_shape_grad_component(0, 0, 0).unwrap_err();
    assert!(error.to_string().contains("reinit"), "{error}");
}

#[test]
fn face_try_accessors_require_their_flags() {
    let fe: &'static FeQ<2> = Box::leak(Box::new(FeQ::<2>::new(1).unwrap()));

    let mut normals_only = face_values(fe, UpdateFlags::NORMALS);
    normals_only.reinit(&unit_square(), 1).unwrap();
    assert!(normals_only.try_normal(0).is_ok());
    let normal = normals_only.try_normal(0).unwrap();
    let norm = (normal.0[0] * normal.0[0] + normal.0[1] * normal.0[1]).sqrt();
    assert!((norm - 1.0).abs() < 1e-12, "normal is not unit: {normal:?}");
    let error = normals_only.try_jxw(0).unwrap_err();
    assert!(error.to_string().contains("JXW"), "{error}");
    let error = normals_only.try_quadrature_point(0).unwrap_err();
    assert!(error.to_string().contains("QUAD_POINTS"), "{error}");

    let mut jxw_only = face_values(fe, UpdateFlags::JXW);
    jxw_only.reinit(&unit_square(), 1).unwrap();
    assert!(jxw_only.try_jxw(0).is_ok());
    let error = jxw_only.try_normal(0).unwrap_err();
    assert!(error.to_string().contains("NORMALS"), "{error}");

    let mut face_all = face_values(fe, UpdateFlags::FACE_ALL);
    assert!(face_all.try_normal(0).is_err(), "normals need reinit");
    face_all.reinit(&unit_square(), 1).unwrap();
    let n_q_points = face_all.n_quadrature_points();
    assert!(face_all.try_normal(0).is_ok());
    assert!(face_all.try_normal(n_q_points).is_err());
    assert!(face_all.try_jxw(n_q_points).is_err());
    assert!(face_all.try_quadrature_point(n_q_points).is_err());

    assert!(face_all.try_scalar(0).is_ok());
    assert!(face_all.try_scalar(1).is_err());
    assert!(face_all.try_vector(0).is_err(), "one-component element");

    let error = face_all.try_shape_value_component(0, 1, 0).unwrap_err();
    assert!(error.to_string().contains("component"), "{error}");
    let error = face_all
        .try_shape_grad_component(0, 0, n_q_points)
        .unwrap_err();
    assert!(error.to_string().contains("quadrature"), "{error}");
}

#[test]
#[should_panic(expected = "UpdateFlags::JXW was not enabled")]
fn cell_jxw_still_panics_without_the_jxw_flag() {
    let values = cell_values(UpdateFlags::VALUES);
    let _ = values.jxw(0);
}

#[test]
#[should_panic(expected = "UpdateFlags::GRADIENTS was not enabled")]
fn cell_gradient_still_panics_without_the_gradients_flag() {
    let values = cell_values(UpdateFlags::VALUES);
    let _ = values.shape_grad(0, 0);
}

#[test]
#[should_panic(expected = "scalar component 2 out of bounds")]
fn cell_scalar_still_panics_on_an_out_of_range_component() {
    let values = cell_values(UpdateFlags::VALUES);
    let _ = values.scalar(2);
}

#[test]
#[should_panic(expected = "UpdateFlags::NORMALS was not enabled")]
fn face_normal_still_panics_without_the_normals_flag() {
    let fe: &'static FeQ<2> = Box::leak(Box::new(FeQ::<2>::new(1).unwrap()));
    let values = face_values(fe, UpdateFlags::VALUES | UpdateFlags::JXW);
    let _ = values.normal(0);
}

#[test]
fn face_view_reports_outward_normals_and_measure_with_face_all() {
    let fe: &'static FeQ<2> = Box::leak(Box::new(FeQ::<2>::new(1).unwrap()));
    let mut values = face_values(fe, UpdateFlags::FACE_ALL);
    // Upper face in y (local face 3): outward normal (0, 1), length 1.
    values.reinit(&unit_square(), 3).unwrap();
    let normal = values.normal(0);
    assert!(normal.0[0].abs() < 1e-12, "{normal:?}");
    assert!((normal.0[1] - 1.0).abs() < 1e-12, "{normal:?}");
    let measure: f64 = (0..values.n_quadrature_points())
        .map(|q| values.jxw(q))
        .sum();
    assert!((measure - 1.0).abs() < 1e-12, "{measure}");
}
