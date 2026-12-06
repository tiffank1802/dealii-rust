//! Integration tests for per-block mappings in mixed `FESystem` elements and
//! for face evaluation with [`FEFaceValues`].
//!
//! The mixed-system checks rebuild the expected physical value and gradient of
//! every local DoF from its own block metadata (mapping kind, component offset,
//! component count) and compare against the Piola push-forwards directly. The
//! face checks cover boundary faces in 2D and 3D (outward normal orientation,
//! `JxW` summing to the face measure, value reproduction), two-sided interior
//! faces (opposite normals, matching physical quadrature points), and the
//! documented error paths.

use dealii_rust_v2::base::{Point, Quadrature, Tensor1, Tensor2};
use dealii_rust_v2::fe::{FESystem, FeNedelec, FeQ, FeRaviartThomas, FiniteElement, MappingKind};
use dealii_rust_v2::fe_values::{FEFaceValues, FEValues, FaceQuadrature, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, local_vertex_upper};
use dealii_rust_v2::mapping::{
    Mapping, MappingQ1, piola_contravariant_gradient, piola_contravariant_value,
    piola_covariant_gradient, piola_covariant_value,
};

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
}

/// Affine cell with Jacobian columns `j[row][axis]` and the given origin,
/// with vertices in the canonical deal.II local order.
fn affine_cell<const DIM: usize, const SPACEDIM: usize>(
    origin: [f64; SPACEDIM],
    j: [[f64; DIM]; SPACEDIM],
) -> CellGeometry<DIM, SPACEDIM> {
    let n = 1usize << DIM;
    let mut vertices = Vec::with_capacity(n);
    for local in 0..n {
        let upper = local_vertex_upper::<DIM>(local);
        let mut coords = origin;
        for (axis, &is_upper) in upper.iter().enumerate() {
            if is_upper {
                for (slot, row) in coords.iter_mut().zip(j.iter()) {
                    *slot += row[axis];
                }
            }
        }
        vertices.push(Point(coords));
    }
    CellGeometry {
        cell_index: 0,
        vertex_ids: (0..n).collect(),
        vertices,
    }
}

/// Affine parallelogram with `J = [[2, 1], [0, 2]]` and `det J = 4`.
fn affine_quad_2d() -> CellGeometry<2, 2> {
    affine_cell([0.5, -1.0], [[2.0, 1.0], [0.0, 2.0]])
}

/// Axis-aligned box `[0, 2] x [0, 3]`.
fn box_quad_2d() -> CellGeometry<2, 2> {
    affine_cell([0.0; 2], [[2.0, 0.0], [0.0, 3.0]])
}

/// Axis-aligned box `[0, 2] x [0, 1] x [0, 3]`.
fn box_hex_3d() -> CellGeometry<3, 3> {
    affine_cell(
        [0.0; 3],
        [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]],
    )
}

/// Insert the intrinsic face coordinates of `point` around the fixed normal
/// `axis` (`0` on the lower side, `1` on the upper side).
fn lift<const DIM: usize>(point: Point<DIM>, axis: usize, side: usize) -> Point<DIM> {
    let mut xi = [0.0; DIM];
    let mut k = 0;
    for d in 0..DIM {
        if d == axis {
            xi[d] = if side == 0 { 0.0 } else { 1.0 };
        } else {
            xi[d] = point.0[k];
            k += 1;
        }
    }
    Point(xi)
}

/// Lift a face rule onto the reference cell face `(axis, side)`.
fn lifted_quadrature<const DIM: usize>(
    face_quadrature: &FaceQuadrature<DIM>,
    axis: usize,
    side: usize,
) -> Quadrature<DIM> {
    let points = face_quadrature
        .points()
        .iter()
        .map(|&p| lift(p, axis, side))
        .collect();
    Quadrature::new(points, face_quadrature.weights().to_vec()).unwrap()
}

/// Rebuild the expected mapped value and gradient of every local DoF from its
/// own block metadata and compare against `fe_values`.
fn check_mixed_mapping<const DIM: usize>(
    fe: &FESystem<DIM>,
    fe_values: &FEValues<'_, DIM, DIM>,
    mapping: &MappingQ1<DIM>,
    cell: &CellGeometry<DIM, DIM>,
    quadrature: &Quadrature<DIM>,
) {
    for q in 0..fe_values.n_quadrature_points() {
        let xi = quadrature.point(q);
        let jacobian = mapping.jacobian(cell, xi).unwrap().to_square().unwrap();
        let (det, inv) = mapping.jacobian_det_and_inv(cell, xi).unwrap();
        assert_close(fe_values.jxw(q), det * quadrature.weight(q), 1e-12);

        for i in 0..fe.n_dofs_per_cell() {
            let kind = fe.dof_mapping_kind(i);
            let offset = fe.dof_component_offset(i);
            let count = fe.dof_component_count(i);
            assert!(count > 0);
            assert!(offset + count <= fe.n_components());

            match kind {
                MappingKind::Lagrange => {
                    for comp in 0..fe.n_components() {
                        assert_close(
                            fe_values.shape_value_component(i, comp, q),
                            fe.shape_value(i, comp, xi),
                            1e-13,
                        );
                        let expected = inv.matvec_transpose(fe.shape_grad(i, comp, xi));
                        let got = fe_values.shape_grad_component(i, comp, q);
                        for d in 0..DIM {
                            assert_close(got.0[d], expected.0[d], 1e-11);
                        }
                    }
                }
                MappingKind::PiolaCovariant => {
                    let mut hat_value: Tensor1<DIM> = Tensor1::zero();
                    let mut hat_gradient: Tensor2<DIM> = Tensor2::zero();
                    for k in 0..count {
                        hat_value.0[k] = fe.shape_value(i, offset + k, xi);
                        hat_gradient.0[k] = fe.shape_grad(i, offset + k, xi).0;
                    }
                    let expected_value = piola_covariant_value(&inv, hat_value);
                    let expected_gradient = piola_covariant_gradient(&inv, &hat_gradient);
                    for k in 0..count {
                        assert_close(
                            fe_values.shape_value_component(i, offset + k, q),
                            expected_value.0[k],
                            1e-12,
                        );
                        let got = fe_values.shape_grad_component(i, offset + k, q);
                        for d in 0..DIM {
                            assert_close(got.0[d], expected_gradient.0[k][d], 1e-11);
                        }
                    }
                    for comp in 0..fe.n_components() {
                        if comp < offset || comp >= offset + count {
                            assert_eq!(fe_values.shape_value_component(i, comp, q), 0.0);
                            for d in 0..DIM {
                                assert_eq!(fe_values.shape_grad_component(i, comp, q).0[d], 0.0);
                            }
                        }
                    }
                }
                MappingKind::PiolaContravariant => {
                    let mut hat_value: Tensor1<DIM> = Tensor1::zero();
                    let mut hat_gradient: Tensor2<DIM> = Tensor2::zero();
                    for k in 0..count {
                        hat_value.0[k] = fe.shape_value(i, offset + k, xi);
                        hat_gradient.0[k] = fe.shape_grad(i, offset + k, xi).0;
                    }
                    let expected_value =
                        piola_contravariant_value(&jacobian, det, hat_value).unwrap();
                    let expected_gradient =
                        piola_contravariant_gradient(&jacobian, &inv, det, &hat_gradient).unwrap();
                    for k in 0..count {
                        assert_close(
                            fe_values.shape_value_component(i, offset + k, q),
                            expected_value.0[k],
                            1e-12,
                        );
                        let got = fe_values.shape_grad_component(i, offset + k, q);
                        for d in 0..DIM {
                            assert_close(got.0[d], expected_gradient.0[k][d], 1e-11);
                        }
                    }
                    for comp in 0..fe.n_components() {
                        if comp < offset || comp >= offset + count {
                            assert_eq!(fe_values.shape_value_component(i, comp, q), 0.0);
                            for d in 0..DIM {
                                assert_eq!(fe_values.shape_grad_component(i, comp, q).0[d], 0.0);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Mixed systems: per-block mapping metadata drives FEValues
// ---------------------------------------------------------------------------

#[test]
fn mixed_q1_nedelec_system_maps_each_block_with_its_own_kind() {
    let mixed = FESystem::<2>::new(vec![
        (Box::new(FeQ::<2>::new(1).unwrap()), 1),
        (Box::new(FeNedelec::<2>::new().unwrap()), 1),
    ])
    .unwrap();
    assert_eq!(mixed.n_components(), 3);

    // Block 0 is Lagrange on component 0; block 1 is covariant Piola on
    // components 1..3.
    for i in 0..mixed.n_dofs_per_cell() {
        assert_eq!(
            mixed.dof_component_count(i),
            if mixed.dof_block(i) == 0 { 1 } else { 2 }
        );
        match mixed.dof_block(i) {
            0 => {
                assert_eq!(mixed.dof_mapping_kind(i), MappingKind::Lagrange);
                assert_eq!(mixed.dof_component_offset(i), 0);
            }
            1 => {
                assert_eq!(mixed.dof_mapping_kind(i), MappingKind::PiolaCovariant);
                assert_eq!(mixed.dof_component_offset(i), 1);
            }
            _ => unreachable!(),
        }
    }

    let cell = affine_quad_2d();
    let mapping = MappingQ1::<2>::new();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let mut fe_values = FEValues::new(&mapping, &mixed, &quadrature, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();
    check_mixed_mapping(&mixed, &fe_values, &mapping, &cell, &quadrature);
}

#[test]
fn mixed_q1_raviart_thomas_system_maps_contravariant_block() {
    let mixed = FESystem::<2>::new(vec![
        (Box::new(FeQ::<2>::new(2).unwrap()), 1),
        (Box::new(FeRaviartThomas::<2>::new().unwrap()), 1),
    ])
    .unwrap();
    assert_eq!(mixed.n_components(), 3);
    for i in 0..mixed.n_dofs_per_cell() {
        if mixed.dof_block(i) == 1 {
            assert_eq!(mixed.dof_mapping_kind(i), MappingKind::PiolaContravariant);
            assert_eq!(mixed.dof_component_offset(i), 1);
            assert_eq!(mixed.dof_component_count(i), 2);
        }
    }

    let cell = affine_quad_2d();
    let mapping = MappingQ1::<2>::new();
    let quadrature = Quadrature::<2>::gauss_legendre(3).unwrap();
    let mut fe_values = FEValues::new(&mapping, &mixed, &quadrature, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();
    check_mixed_mapping(&mixed, &fe_values, &mapping, &cell, &quadrature);
}

// ---------------------------------------------------------------------------
// Face values: boundary faces in 2D and 3D
// ---------------------------------------------------------------------------

#[test]
fn boundary_face_values_2d_normals_measure_and_values() {
    let cell = box_quad_2d();
    let mapping = MappingQ1::<2>::new();
    let fe = FeQ::<2>::new(1).unwrap();
    let face_quadrature = FaceQuadrature::<2>::gauss_legendre(2).unwrap();
    let mut face_values =
        FEFaceValues::new(&mapping, &fe, &face_quadrature, UpdateFlags::FACE_ALL).unwrap();

    // Nodal values of u(x, y) = 1.2 + 2.5 x - 0.7 y at the physical support points.
    let nodal_values: Vec<f64> = fe
        .support_points()
        .iter()
        .map(|&xi| {
            let x = mapping.transform_unit_to_real(&cell, xi).unwrap();
            1.2 + 2.5 * x.0[0] - 0.7 * x.0[1]
        })
        .collect();

    for face in 0..4 {
        face_values.reinit(&cell, face).unwrap();
        let axis = face / 2;
        let side = face % 2;
        let expected_measure = if axis == 0 { 3.0 } else { 2.0 };
        let face_coordinate = if side == 0 {
            0.0
        } else if axis == 0 {
            2.0
        } else {
            3.0
        };
        let mut measure = 0.0;

        for q in 0..face_values.n_quadrature_points() {
            measure += face_values.jxw(q);
            let normal = face_values.normal(q);
            assert_close(normal.0[axis], if side == 0 { -1.0 } else { 1.0 }, 1e-13);
            assert_close(normal.0[1 - axis], 0.0, 1e-13);

            let xq = face_values.quadrature_point(q);
            assert_close(xq.0[axis], face_coordinate, 1e-13);
            assert!(xq.0[1 - axis] >= -1e-13 && xq.0[1 - axis] <= expected_measure + 1e-13);

            let mut value_sum = 0.0;
            let mut u = 0.0;
            let mut grad_u = Tensor1::<2>::zero();
            for (i, &ui) in nodal_values.iter().enumerate() {
                value_sum += face_values.shape_value(i, q);
                u += ui * face_values.shape_value(i, q);
                grad_u = grad_u + ui * face_values.shape_grad(i, q);
            }
            assert_close(value_sum, 1.0, 1e-12);
            assert_close(u, 1.2 + 2.5 * xq.0[0] - 0.7 * xq.0[1], 1e-12);
            assert_close(grad_u.0[0], 2.5, 1e-12);
            assert_close(grad_u.0[1], -0.7, 1e-12);
        }
        assert_close(measure, expected_measure, 1e-13);
    }
}

#[test]
fn boundary_face_values_3d_normals_measure_and_values() {
    let cell = box_hex_3d();
    let mapping = MappingQ1::<3>::new();
    let fe = FeQ::<3>::new(1).unwrap();
    let face_quadrature = FaceQuadrature::<3>::gauss_legendre(2).unwrap();
    let mut face_values =
        FEFaceValues::new(&mapping, &fe, &face_quadrature, UpdateFlags::FACE_ALL).unwrap();

    for face in 0..6 {
        face_values.reinit(&cell, face).unwrap();
        let axis = face / 2;
        let side = face % 2;
        let expected_area = match axis {
            0 => 3.0,
            1 => 6.0,
            2 => 2.0,
            _ => unreachable!(),
        };
        let mut area = 0.0;
        for q in 0..face_values.n_quadrature_points() {
            area += face_values.jxw(q);
            let normal = face_values.normal(q);
            for d in 0..3 {
                let expected = if d == axis {
                    if side == 0 { -1.0 } else { 1.0 }
                } else {
                    0.0
                };
                assert_close(normal.0[d], expected, 1e-13);
            }
            let mut value_sum = 0.0;
            for i in 0..face_values.dofs_per_cell() {
                value_sum += face_values.shape_value(i, q);
            }
            assert_close(value_sum, 1.0, 1e-12);
        }
        assert_close(area, expected_area, 1e-13);
    }
}

// ---------------------------------------------------------------------------
// Face values: interior face shared by two cells
// ---------------------------------------------------------------------------

#[test]
fn interior_face_two_sided_evaluation_has_opposite_normals() {
    let left = affine_cell([0.0; 2], [[1.0, 0.0], [0.0, 1.0]]);
    let mut right = affine_cell([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]);
    // Shared interface vertices keep the same ids on both sides.
    right.cell_index = 1;
    right.vertex_ids = vec![1, 4, 3, 5];
    let mapping = MappingQ1::<2>::new();
    let fe = FeQ::<2>::new(1).unwrap();
    let face_quadrature = FaceQuadrature::<2>::gauss_legendre(2).unwrap();
    let flags = UpdateFlags::ALL | UpdateFlags::NORMALS;
    let mut left_values = FEFaceValues::new(&mapping, &fe, &face_quadrature, flags).unwrap();
    let mut right_values = FEFaceValues::new(&mapping, &fe, &face_quadrature, flags).unwrap();

    // Shared plane x = 1: upper face of the left cell, lower face of the right cell.
    left_values.reinit(&left, 1).unwrap();
    right_values.reinit(&right, 0).unwrap();

    // Nodal values of the global linear function u(x, y) = 1 + 2 x - 3 y.
    let interpolate = |fv: &FEFaceValues<'_, 2, 2>, cell: &CellGeometry<2, 2>, q: usize| {
        let mut u = 0.0;
        for (i, &xi) in fe.support_points().iter().enumerate() {
            let x = mapping.transform_unit_to_real(cell, xi).unwrap();
            u += (1.0 + 2.0 * x.0[0] - 3.0 * x.0[1]) * fv.shape_value(i, q);
        }
        u
    };

    let mut left_measure = 0.0;
    let mut right_measure = 0.0;
    for q in 0..left_values.n_quadrature_points() {
        left_measure += left_values.jxw(q);
        right_measure += right_values.jxw(q);
        assert_close(left_values.jxw(q), right_values.jxw(q), 1e-13);

        let left_normal = left_values.normal(q);
        let right_normal = right_values.normal(q);
        assert_close(left_normal.0[0], 1.0, 1e-13);
        assert_close(right_normal.0[0], -1.0, 1e-13);
        assert_close((left_normal + right_normal).norm(), 0.0, 1e-13);

        let left_point = left_values.quadrature_point(q);
        let right_point = right_values.quadrature_point(q);
        assert_close(left_point.0[0], 1.0, 1e-13);
        assert_close(right_point.0[0], 1.0, 1e-13);
        assert_close(left_point.0[1], right_point.0[1], 1e-13);

        let expected = 1.0 + 2.0 * left_point.0[0] - 3.0 * left_point.0[1];
        assert_close(interpolate(&left_values, &left, q), expected, 1e-12);
        assert_close(interpolate(&right_values, &right, q), expected, 1e-12);
    }
    assert_close(left_measure, 1.0, 1e-13);
    assert_close(right_measure, 1.0, 1e-13);
}

// ---------------------------------------------------------------------------
// Face values: mixed system and extractors
// ---------------------------------------------------------------------------

#[test]
fn face_values_on_mixed_system_matches_cell_fe_values() {
    let mixed = FESystem::<2>::new(vec![
        (Box::new(FeQ::<2>::new(1).unwrap()), 1),
        (Box::new(FeNedelec::<2>::new().unwrap()), 1),
    ])
    .unwrap();
    let cell = affine_quad_2d();
    let mapping = MappingQ1::<2>::new();
    let face_quadrature = FaceQuadrature::<2>::gauss_legendre(2).unwrap();
    let mut face_values =
        FEFaceValues::new(&mapping, &mixed, &face_quadrature, UpdateFlags::FACE_ALL).unwrap();

    for face in 0..4 {
        face_values.reinit(&cell, face).unwrap();
        let axis = face / 2;
        let side = face % 2;
        let quadrature = lifted_quadrature(&face_quadrature, axis, side);
        let mut cell_values =
            FEValues::new(&mapping, &mixed, &quadrature, UpdateFlags::ALL).unwrap();
        cell_values.reinit(&cell).unwrap();

        for q in 0..face_values.n_quadrature_points() {
            for i in 0..mixed.n_dofs_per_cell() {
                for comp in 0..mixed.n_components() {
                    assert_close(
                        face_values.shape_value_component(i, comp, q),
                        cell_values.shape_value_component(i, comp, q),
                        1e-12,
                    );
                    let face_grad = face_values.shape_grad_component(i, comp, q);
                    let cell_grad = cell_values.shape_grad_component(i, comp, q);
                    for d in 0..2 {
                        assert_close(face_grad.0[d], cell_grad.0[d], 1e-11);
                    }
                }
            }
        }
    }
}

#[test]
fn face_extractors_expose_scalar_and_vector_views() {
    let cell = box_quad_2d();
    let mapping = MappingQ1::<2>::new();
    let th = FESystem::<2>::taylor_hood(2).unwrap();
    let face_quadrature = FaceQuadrature::<2>::gauss_legendre(2).unwrap();
    let mut face_values =
        FEFaceValues::new(&mapping, &th, &face_quadrature, UpdateFlags::FACE_ALL).unwrap();
    face_values.reinit(&cell, 3).unwrap();

    let velocity = face_values.vector(0).unwrap();
    let pressure = face_values.scalar(2).unwrap();
    for q in 0..face_values.n_quadrature_points() {
        let mut divergence = 0.0;
        let mut pressure_sum = 0.0;
        for i in 0..face_values.dofs_per_cell() {
            divergence += velocity.divergence(i, q);
            pressure_sum += pressure.value(i, q);
        }
        assert_close(divergence, 0.0, 1e-11);
        assert_close(pressure_sum, 1.0, 1e-12);
    }
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[test]
fn face_values_error_paths() {
    let mapping = MappingQ1::<2>::new();
    let fe = FeQ::<2>::new(1).unwrap();
    let face_quadrature = FaceQuadrature::<2>::gauss_legendre(2).unwrap();
    let mut face_values =
        FEFaceValues::new(&mapping, &fe, &face_quadrature, UpdateFlags::FACE_ALL).unwrap();
    let cell = box_quad_2d();

    // Invalid face index: a 2D cell has 2 * DIM = 4 faces.
    assert!(face_values.reinit(&cell, 4).is_err());

    // Degenerate (collapsed) cell: zero Jacobian determinant.
    let degenerate = CellGeometry::<2, 2> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([2.0, 0.0]),
            Point([2.0, 0.0]),
            Point([0.0, 0.0]),
        ],
    };
    assert!(face_values.reinit(&degenerate, 0).is_err());

    // Unsupported extractors: component ranges outside the element.
    assert!(face_values.scalar(0).is_ok());
    assert!(face_values.scalar(1).is_err());
    // A scalar element has one component, so a DIM-wide vector view cannot fit.
    assert!(face_values.vector(0).is_err());
    assert!(face_values.vector(1).is_err());

    // Outward normals are only defined for non-embedded cells.
    let embedded_mapping = MappingQ1::<2, 3>::new();
    assert!(
        FEFaceValues::<2, 3>::new(
            &embedded_mapping,
            &fe,
            &face_quadrature,
            UpdateFlags::NORMALS
        )
        .is_err()
    );
    // Values and face measure still work on an embedded cell.
    let embedded_cell = affine_cell([0.0; 3], [[2.0, 0.0], [0.0, 3.0], [0.0, 0.0]]);
    let mut embedded = FEFaceValues::<2, 3>::new(
        &embedded_mapping,
        &fe,
        &face_quadrature,
        UpdateFlags::VALUES | UpdateFlags::JXW | UpdateFlags::QUAD_POINTS,
    )
    .unwrap();
    embedded.reinit(&embedded_cell, 1).unwrap();
    let measure: f64 = (0..embedded.n_quadrature_points())
        .map(|q| embedded.jxw(q))
        .sum();
    assert_close(measure, 3.0, 1e-13);
}
