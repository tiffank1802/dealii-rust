//! Electromagnetic extractors: curl of vector-valued fields, divergence, and
//! the `H(curl)` / `H(div)` conformity markers.
//!
//! The 2D convention under test is the one documented on
//! `VectorExtractor::curl`: for a vector field `u = (u_0, u_1)` the curl is the
//! scalar `du_1/dx_0 - du_0/dx_1`, returned in component 0 with component 1
//! exactly zero. In 3D the usual vector curl is returned.
//!
//! Independent reference values are recomputed here from the element shape
//! functions and from the mapping's Jacobian; no library-internal curl helper
//! is reused.

use dealii_rust_v2::base::{Point, Quadrature, Tensor1, Tensor2};
use dealii_rust_v2::fe::{
    ElementFamily, FESystem, FeNedelec, FeQ, FeRaviartThomas, FiniteElement, HcurlElement,
    HdivElement, element_family,
};
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, CellId, FlatTriangulation, local_vertex_upper};
use dealii_rust_v2::mapping::{
    Mapping, MappingQ1, piola_contravariant_value, piola_covariant_value,
};

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
}

/// Independent curl of the rows of a vector gradient.
///
/// `rows[r]` is the gradient of component `r`, so `rows[r].0[c] = du_r/dx_c`.
fn curl_of_rows<const DIM: usize>(rows: &[Tensor1<DIM>; DIM]) -> Tensor1<DIM> {
    let mut out = Tensor1::zero();
    match DIM {
        2 => out.0[0] = rows[1].0[0] - rows[0].0[1],
        3 => {
            out.0[0] = rows[2].0[1] - rows[1].0[2];
            out.0[1] = rows[0].0[2] - rows[2].0[0];
            out.0[2] = rows[1].0[0] - rows[0].0[1];
        }
        _ => panic!("curl is only defined for DIM = 2 or 3"),
    }
    out
}

/// Reference-cell curl of shape function `i`, computed directly from the
/// element's reference gradients.
fn direct_curl<const DIM: usize>(
    fe: &dyn FiniteElement<DIM>,
    i: usize,
    xi: Point<DIM>,
) -> Tensor1<DIM> {
    let mut rows = [Tensor1::zero(); DIM];
    for (r, row) in rows.iter_mut().enumerate() {
        *row = fe.shape_grad(i, r, xi);
    }
    curl_of_rows(&rows)
}

/// Reference-cell gradient rows of shape function `i`.
fn gradient_rows<const DIM: usize>(
    fe: &dyn FiniteElement<DIM>,
    i: usize,
    xi: Point<DIM>,
) -> [Tensor1<DIM>; DIM] {
    let mut rows = [Tensor1::zero(); DIM];
    for (r, row) in rows.iter_mut().enumerate() {
        *row = fe.shape_grad(i, r, xi);
    }
    rows
}

/// Reference-cell vector value of shape function `i`.
fn reference_value<const DIM: usize>(
    fe: &dyn FiniteElement<DIM>,
    i: usize,
    xi: Point<DIM>,
) -> Tensor1<DIM> {
    let mut value = [0.0; DIM];
    for (c, slot) in value.iter_mut().enumerate() {
        *slot = fe.shape_value(i, c, xi);
    }
    Tensor1(value)
}

fn unit_square() -> CellGeometry<2, 2> {
    FlatTriangulation::<2, 2>::unit_hypercube()
        .unwrap()
        .cell_geometry_at(CellId::from_index(0))
        .unwrap()
}

fn unit_cube() -> CellGeometry<3, 3> {
    FlatTriangulation::<3, 3>::unit_hypercube()
        .unwrap()
        .cell_geometry_at(CellId::from_index(0))
        .unwrap()
}

/// `CellGeometry` whose local vertex `local` sits at
/// `corner(local_vertex_upper(local))`, i.e. in the canonical deal.II order.
fn cell_from_corners<const DIM: usize>(
    corner: impl Fn([bool; DIM]) -> Point<DIM>,
) -> CellGeometry<DIM, DIM> {
    let n = 1usize << DIM;
    CellGeometry {
        cell_index: 0,
        vertex_ids: (0..n).collect(),
        vertices: (0..n)
            .map(|local| corner(local_vertex_upper::<DIM>(local)))
            .collect(),
    }
}

/// Affine cell with Jacobian columns `j[row][axis]` and the given origin.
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

/// Affine parallelepiped with `J = [[2, 0, 1], [0, 1, 0.5], [0, 0, 2]]` and `det J = 4`.
fn affine_hex_3d() -> CellGeometry<3, 3> {
    affine_cell(
        [0.0; 3],
        [[2.0, 0.0, 1.0], [0.0, 1.0, 0.5], [0.0, 0.0, 2.0]],
    )
}

// ---------------------------------------------------------------------------
// curl(grad phi) = 0 for Q1 scalar fields
// ---------------------------------------------------------------------------

/// Interpolate `grad phi` (`phi` a Q1 field with arbitrary coefficients) into
/// the `DIM`-component Q1 vector element and check that its curl vanishes.
fn check_curl_of_gradient<const DIM: usize>(cell: CellGeometry<DIM, DIM>) {
    let mapping = MappingQ1::<DIM>::new();
    let fe_q = FeQ::<DIM>::new(1).unwrap();
    let fe_v = FESystem::<DIM>::vector_q(1).unwrap();
    let quad = Quadrature::<DIM>::gauss_legendre(2).unwrap();
    let mut fe_values = FEValues::new(&mapping, &fe_v, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();

    let coefficients: Vec<f64> = (0..fe_q.n_dofs_per_cell())
        .map(|j| 0.7 + 0.3 * j as f64)
        .collect();

    // Nodal values of the physical gradient of phi on the vector element.
    let mut dof_values = vec![0.0; fe_v.n_dofs_per_cell()];
    for (i, slot) in dof_values.iter_mut().enumerate() {
        let xi = fe_v.support_points()[i];
        let comp = fe_v.component_of_dof(i);
        let (_, inverse) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        let mut grad = 0.0;
        for (j, &coefficient) in coefficients.iter().enumerate() {
            let reference_grad = fe_q.shape_grad(j, 0, xi);
            grad += coefficient * inverse.matvec_transpose(reference_grad).0[comp];
        }
        *slot = grad;
    }

    let velocity = fe_values.vector(0);
    for q in 0..fe_values.n_quadrature_points() {
        let xi = quad.point(q);
        let (_, inverse) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        let mut expected_grad = Tensor1::<DIM>::zero();
        for (j, &coefficient) in coefficients.iter().enumerate() {
            let reference_grad = fe_q.shape_grad(j, 0, xi);
            expected_grad =
                expected_grad + inverse.matvec_transpose(reference_grad).scale(coefficient);
        }

        let mut value = Tensor1::<DIM>::zero();
        let mut curl = Tensor1::<DIM>::zero();
        for (i, &coefficient) in dof_values.iter().enumerate() {
            value = value + velocity.value(i, q).scale(coefficient);
            curl = curl + velocity.curl(i, q).scale(coefficient);
        }
        for d in 0..DIM {
            assert_close(value.0[d], expected_grad.0[d], 1e-11);
            assert_close(curl.0[d], 0.0, 1e-11);
        }
    }
}

#[test]
fn curl_of_q1_gradient_is_zero_2d() {
    check_curl_of_gradient(affine_quad_2d());
}

#[test]
fn curl_of_q1_gradient_is_zero_3d() {
    check_curl_of_gradient(affine_hex_3d());
}

// ---------------------------------------------------------------------------
// div(curl u) = 0 for ND0 fields in 3D
// ---------------------------------------------------------------------------

#[test]
fn div_curl_of_nedelec_is_zero_3d() {
    let nd = FeNedelec::<3>::new().unwrap();
    let mapping = MappingQ1::<3>::new();
    let quad = Quadrature::<3>::gauss_legendre(2).unwrap();
    let mut fe_values = FEValues::new(&mapping, &nd, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&unit_cube()).unwrap();

    let velocity = fe_values.vector(0);
    let h = 1e-5;
    for i in 0..nd.n_dofs_per_cell() {
        for q in 0..fe_values.n_quadrature_points() {
            let xi = quad.point(q);

            // FEValues curl agrees with the direct element curl.
            let curl = velocity.curl(i, q);
            let curl_direct = direct_curl(&nd, i, xi);
            for d in 0..3 {
                assert_close(curl.0[d], curl_direct.0[d], 1e-12);
            }

            // div(curl) by central differences of the direct curl.
            let mut divergence = 0.0;
            for d in 0..3 {
                let mut plus = xi.0;
                let mut minus = xi.0;
                plus[d] += h;
                minus[d] -= h;
                let curl_plus = direct_curl(&nd, i, Point(plus));
                let curl_minus = direct_curl(&nd, i, Point(minus));
                divergence += (curl_plus.0[d] - curl_minus.0[d]) / (2.0 * h);
            }
            assert_close(divergence, 0.0, 1e-8);
        }
    }
}

// ---------------------------------------------------------------------------
// curl of a known linear vector field
// ---------------------------------------------------------------------------

/// Interpolate the linear field `u(x) = A x + b` into the vector Q1 element on
/// an affine cell and compare values and curls with the analytic expressions.
fn check_linear_field_curl<const DIM: usize>(
    a: Tensor2<DIM>,
    b: Tensor1<DIM>,
    cell: CellGeometry<DIM, DIM>,
    expected_curl: Tensor1<DIM>,
) {
    let mapping = MappingQ1::<DIM>::new();
    let fe = FESystem::<DIM>::vector_q(1).unwrap();
    let quad = Quadrature::<DIM>::gauss_legendre(2).unwrap();
    let mut fe_values = FEValues::new(&mapping, &fe, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();

    let dof_values: Vec<f64> = (0..fe.n_dofs_per_cell())
        .map(|i| {
            let x = mapping
                .transform_unit_to_real(&cell, fe.support_points()[i])
                .unwrap();
            let comp = fe.component_of_dof(i);
            (0..DIM).map(|j| a.0[comp][j] * x.0[j]).sum::<f64>() + b.0[comp]
        })
        .collect();

    let velocity = fe_values.vector(0);
    for q in 0..fe_values.n_quadrature_points() {
        let x = fe_values.quadrature_point(q);
        let mut value = Tensor1::<DIM>::zero();
        let mut curl = Tensor1::<DIM>::zero();
        for (i, &coefficient) in dof_values.iter().enumerate() {
            value = value + velocity.value(i, q).scale(coefficient);
            curl = curl + velocity.curl(i, q).scale(coefficient);
        }
        for d in 0..DIM {
            let expected_value = (0..DIM).map(|j| a.0[d][j] * x.0[j]).sum::<f64>() + b.0[d];
            assert_close(value.0[d], expected_value, 1e-12);
            assert_close(curl.0[d], expected_curl.0[d], 1e-12);
        }
    }
}

#[test]
fn curl_of_linear_field_2d() {
    // u = (2y + 1, -3x - 2) => curl = du_1/dx - du_0/dy = -3 - 2 = -5.
    check_linear_field_curl(
        Tensor2([[0.0, 2.0], [-3.0, 0.0]]),
        Tensor1([1.0, -2.0]),
        affine_quad_2d(),
        Tensor1([-5.0, 0.0]),
    );
}

#[test]
fn curl_of_linear_field_3d() {
    // u = (2y + z, -x + 3z, 5x + y)
    // curl = (du_2/dy - du_1/dz, du_0/dz - du_2/dx, du_1/dx - du_0/dy)
    //      = (1 - 3, 1 - 5, -1 - 2) = (-2, -4, -3).
    check_linear_field_curl(
        Tensor2([[0.0, 2.0, 1.0], [-1.0, 0.0, 3.0], [5.0, 1.0, 0.0]]),
        Tensor1([0.5, -1.5, 2.0]),
        affine_hex_3d(),
        Tensor1([-2.0, -4.0, -3.0]),
    );
}

// ---------------------------------------------------------------------------
// 2D convention consistency
// ---------------------------------------------------------------------------

fn check_2d_curl_consistency(fe: &dyn FiniteElement<2>) {
    // Identity mapping: physical gradients equal the reference gradients, so
    // the direct computation is exactly the element's shape-function data.
    let cell = unit_square();
    let mapping = MappingQ1::<2>::new();
    let quad = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mut fe_values = FEValues::new(&mapping, fe, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();
    let velocity = fe_values.vector(0);

    for q in 0..fe_values.n_quadrature_points() {
        let xi = quad.point(q);
        for i in 0..fe_values.dofs_per_cell() {
            let curl = velocity.curl(i, q);
            let grad_0 = fe.shape_grad(i, 0, xi);
            let grad_1 = fe.shape_grad(i, 1, xi);
            // Scalar curl in component 0, exact zero in component 1.
            assert_close(curl.0[0], grad_1.0[0] - grad_0.0[1], 1e-12);
            assert_eq!(curl.0[1], 0.0);
        }
    }
}

#[test]
fn curl_2d_convention_matches_direct_shape_computation() {
    check_2d_curl_consistency(&FeNedelec::<2>::new().unwrap());
    check_2d_curl_consistency(&FeRaviartThomas::<2>::new().unwrap());
    check_2d_curl_consistency(&FESystem::<2>::vector_q(1).unwrap());
}

// ---------------------------------------------------------------------------
// H(curl) / H(div) markers
// ---------------------------------------------------------------------------

#[test]
fn marker_traits_accept_nd_rt_and_reject_incompatible() {
    // Compile-time acceptance: the generic bounds only hold for marker types.
    fn hcurl_size<E: HcurlElement<2>>(element: &E) -> usize {
        element.n_dofs_per_cell()
    }
    fn hdiv_size<E: HdivElement<2>>(element: &E) -> usize {
        element.n_dofs_per_cell()
    }

    let nd = FeNedelec::<2>::new().unwrap();
    let rt = FeRaviartThomas::<2>::new().unwrap();
    let q = FeQ::<2>::new(1).unwrap();

    assert_eq!(hcurl_size(&nd), 4);
    assert_eq!(hdiv_size(&rt), 4);
    assert!(nd.is_hcurl_conforming());
    assert!(rt.is_hdiv_conforming());
    assert_eq!(element_family(&nd), ElementFamily::Hcurl);
    assert_eq!(element_family(&rt), ElementFamily::Hdiv);
    assert_eq!(element_family(&q), ElementFamily::Other);

    // A type-erased FESystem qualifies only when every block does.
    let sys_nd = FESystem::<2>::new(vec![(Box::new(FeNedelec::<2>::new().unwrap()), 1)]).unwrap();
    assert!(sys_nd.is_hcurl_conforming());
    assert!(!sys_nd.is_hdiv_conforming());

    let sys_rt =
        FESystem::<2>::new(vec![(Box::new(FeRaviartThomas::<2>::new().unwrap()), 1)]).unwrap();
    assert!(sys_rt.is_hdiv_conforming());
    assert!(!sys_rt.is_hcurl_conforming());

    let sys_q = FESystem::<2>::new(vec![(Box::new(FeQ::<2>::new(1).unwrap()), 2)]).unwrap();
    assert!(!sys_q.is_hcurl_conforming());
    assert!(!sys_q.is_hdiv_conforming());

    let sys_mixed = FESystem::<2>::new(vec![
        (Box::new(FeNedelec::<2>::new().unwrap()), 1),
        (Box::new(FeRaviartThomas::<2>::new().unwrap()), 1),
    ])
    .unwrap();
    assert!(!sys_mixed.is_hcurl_conforming());
    assert!(!sys_mixed.is_hdiv_conforming());
}

// ---------------------------------------------------------------------------
// Piola-mapped curl and divergence on affine cells
// ---------------------------------------------------------------------------

#[test]
fn covariant_curl_identity_holds_on_nonaffine_quad() {
    // The covariant Piola curl identity curl_x v = J * curl_hat v / det J only
    // sees the antisymmetric part of the gradient, so it is exact for any
    // smooth mapping, not only affine ones.
    let cell = cell_from_corners(|upper: [bool; 2]| match upper {
        [false, false] => Point([0.0, 0.0]),
        [true, false] => Point([2.0, 0.0]),
        [false, true] => Point([0.2, 1.0]),
        [true, true] => Point([1.8, 1.5]),
    });
    let nd = FeNedelec::<2>::new().unwrap();
    let mapping = MappingQ1::<2>::new();
    let quad = Quadrature::<2>::gauss_legendre(3).unwrap();
    let mut fe_values = FEValues::new(&mapping, &nd, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();
    let velocity = fe_values.vector(0);
    for q in 0..fe_values.n_quadrature_points() {
        let xi = quad.point(q);
        let (det, _) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        for i in 0..nd.n_dofs_per_cell() {
            let expected = direct_curl(&nd, i, xi).0[0] / det;
            assert_close(velocity.curl(i, q).0[0], expected, 1e-11);
        }
    }
}

#[test]
fn piola_curl_and_div_match_reference_on_affine_cells() {
    // ND0 in 3D: curl v = J * curl_hat v / det J.
    let nd = FeNedelec::<3>::new().unwrap();
    let cell = affine_hex_3d();
    let mapping = MappingQ1::<3>::new();
    let quad = Quadrature::<3>::gauss_legendre(2).unwrap();
    let mut fe_values = FEValues::new(&mapping, &nd, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();
    let velocity = fe_values.vector(0);
    for q in 0..fe_values.n_quadrature_points() {
        let xi = quad.point(q);
        let jacobian = mapping.jacobian(&cell, xi).unwrap().to_square().unwrap();
        let (det, _) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        for i in 0..nd.n_dofs_per_cell() {
            let expected = jacobian.matvec(direct_curl(&nd, i, xi)).scale(1.0 / det);
            let curl = velocity.curl(i, q);
            for d in 0..3 {
                assert_close(curl.0[d], expected.0[d], 1e-11);
            }
        }
    }

    // ND0 in 2D: scalar curl v = scalar curl_hat v / det J.
    let nd2 = FeNedelec::<2>::new().unwrap();
    let cell2 = affine_quad_2d();
    let mapping2 = MappingQ1::<2>::new();
    let quad2 = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mut fe_values2 = FEValues::new(&mapping2, &nd2, &quad2, UpdateFlags::ALL).unwrap();
    fe_values2.reinit(&cell2).unwrap();
    let velocity2 = fe_values2.vector(0);
    for q in 0..fe_values2.n_quadrature_points() {
        let xi = quad2.point(q);
        let (det, _) = mapping2.jacobian_det_and_inv(&cell2, xi).unwrap();
        for i in 0..nd2.n_dofs_per_cell() {
            let expected = direct_curl(&nd2, i, xi).0[0] / det;
            assert_close(velocity2.curl(i, q).0[0], expected, 1e-11);
        }
    }

    // RT0 in 3D: div v = div_hat v / det J (exact trace identity) and
    // curl v = curl(J * grad_hat * J^{-1} / det J).
    let rt = FeRaviartThomas::<3>::new().unwrap();
    let mut fe_values = FEValues::new(&mapping, &rt, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();
    let velocity = fe_values.vector(0);
    for q in 0..fe_values.n_quadrature_points() {
        let xi = quad.point(q);
        let jacobian = mapping.jacobian(&cell, xi).unwrap().to_square().unwrap();
        let (det, inverse) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        for i in 0..rt.n_dofs_per_cell() {
            let rows = gradient_rows(&rt, i, xi);
            let reference_gradient = Tensor2([rows[0].0, rows[1].0, rows[2].0]);
            let divergence_hat = reference_gradient.trace();
            assert_close(velocity.divergence(i, q), divergence_hat / det, 1e-11);

            let pushed = jacobian
                .matmul(&reference_gradient)
                .matmul(&inverse)
                .scale(1.0 / det);
            let pushed_rows = [
                Tensor1(pushed.0[0]),
                Tensor1(pushed.0[1]),
                Tensor1(pushed.0[2]),
            ];
            let expected = curl_of_rows(&pushed_rows);
            let curl = velocity.curl(i, q);
            for d in 0..3 {
                assert_close(curl.0[d], expected.0[d], 1e-11);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Finite-difference verification on affine cells
// ---------------------------------------------------------------------------

#[test]
fn piola_curl_matches_finite_differences_on_affine_cells() {
    let h = 1e-6;

    // Covariant Piola (ND0, 3D): FD of J^{-T} v_hat in physical directions.
    let nd = FeNedelec::<3>::new().unwrap();
    let cell = affine_hex_3d();
    let mapping = MappingQ1::<3>::new();
    let quad = Quadrature::<3>::gauss_legendre(2).unwrap();
    let mut fe_values = FEValues::new(&mapping, &nd, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(&cell).unwrap();
    let velocity = fe_values.vector(0);
    for i in 0..nd.n_dofs_per_cell() {
        for q in 0..fe_values.n_quadrature_points() {
            let xi = quad.point(q);
            let (_, inverse) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
            let mut fd_gradient = Tensor2::<3>::zero();
            for d in 0..3 {
                let mut unit = Tensor1::<3>::zero();
                unit.0[d] = 1.0;
                let reference_direction = inverse.matvec(unit);
                let mut plus = xi.0;
                let mut minus = xi.0;
                for m in 0..3 {
                    plus[m] += h * reference_direction.0[m];
                    minus[m] -= h * reference_direction.0[m];
                }
                let v_plus = piola_covariant_value(&inverse, reference_value(&nd, i, Point(plus)));
                let v_minus =
                    piola_covariant_value(&inverse, reference_value(&nd, i, Point(minus)));
                for c in 0..3 {
                    fd_gradient.0[c][d] = (v_plus.0[c] - v_minus.0[c]) / (2.0 * h);
                }
            }
            let fd_curl = curl_of_rows(&[
                Tensor1(fd_gradient.0[0]),
                Tensor1(fd_gradient.0[1]),
                Tensor1(fd_gradient.0[2]),
            ]);
            let curl = velocity.curl(i, q);
            for d in 0..3 {
                assert_close(curl.0[d], fd_curl.0[d], 1e-7);
            }
        }
    }

    // Contravariant Piola (RT0, 2D): FD of J v_hat / det J in physical directions.
    let rt = FeRaviartThomas::<2>::new().unwrap();
    let cell2 = affine_quad_2d();
    let mapping2 = MappingQ1::<2>::new();
    let quad2 = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mut fe_values2 = FEValues::new(&mapping2, &rt, &quad2, UpdateFlags::ALL).unwrap();
    fe_values2.reinit(&cell2).unwrap();
    let velocity2 = fe_values2.vector(0);
    for i in 0..rt.n_dofs_per_cell() {
        for q in 0..fe_values2.n_quadrature_points() {
            let xi = quad2.point(q);
            let jacobian = mapping2.jacobian(&cell2, xi).unwrap().to_square().unwrap();
            let (det, inverse) = mapping2.jacobian_det_and_inv(&cell2, xi).unwrap();
            let mut fd_gradient = Tensor2::<2>::zero();
            for d in 0..2 {
                let mut unit = Tensor1::<2>::zero();
                unit.0[d] = 1.0;
                let reference_direction = inverse.matvec(unit);
                let mut plus = xi.0;
                let mut minus = xi.0;
                for m in 0..2 {
                    plus[m] += h * reference_direction.0[m];
                    minus[m] -= h * reference_direction.0[m];
                }
                let v_plus =
                    piola_contravariant_value(&jacobian, det, reference_value(&rt, i, Point(plus)))
                        .unwrap();
                let v_minus = piola_contravariant_value(
                    &jacobian,
                    det,
                    reference_value(&rt, i, Point(minus)),
                )
                .unwrap();
                for c in 0..2 {
                    fd_gradient.0[c][d] = (v_plus.0[c] - v_minus.0[c]) / (2.0 * h);
                }
            }
            let fd_curl = curl_of_rows(&[Tensor1(fd_gradient.0[0]), Tensor1(fd_gradient.0[1])]);
            let curl = velocity2.curl(i, q);
            assert_close(curl.0[0], fd_curl.0[0], 1e-7);
            assert_eq!(curl.0[1], 0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[test]
fn error_paths_for_curl_extraction() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    // Unsupported dimension: curl has no meaning in 1D.
    let line = CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1],
        vertices: vec![Point([0.0]), Point([1.0])],
    };
    let mapping1 = MappingQ1::<1>::new();
    let fe1 = FeQ::<1>::new(1).unwrap();
    let quad1 = Quadrature::<1>::gauss_legendre(2).unwrap();
    let mut fe_values1 = FEValues::new(&mapping1, &fe1, &quad1, UpdateFlags::ALL).unwrap();
    fe_values1.reinit(&line).unwrap();
    assert!(
        catch_unwind(AssertUnwindSafe(|| fe_values1.vector(0).curl(0, 0))).is_err(),
        "curl in 1D must panic"
    );

    // Wrong element family: a scalar-only element has no DIM-component vector view.
    let mapping2 = MappingQ1::<2>::new();
    let fe2 = FeQ::<2>::new(1).unwrap();
    let quad2 = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mut fe_values2 = FEValues::new(&mapping2, &fe2, &quad2, UpdateFlags::ALL).unwrap();
    fe_values2.reinit(&unit_square()).unwrap();
    assert!(
        catch_unwind(AssertUnwindSafe(|| fe_values2.vector(0))).is_err(),
        "vector view on a scalar element must panic"
    );

    // Scalar-only extractor used on a vector field: component outside the range.
    let mapping3 = MappingQ1::<3>::new();
    let fe3 = FeNedelec::<3>::new().unwrap();
    let quad3 = Quadrature::<3>::gauss_legendre(2).unwrap();
    let mut fe_values3 = FEValues::new(&mapping3, &fe3, &quad3, UpdateFlags::ALL).unwrap();
    fe_values3.reinit(&unit_cube()).unwrap();
    assert!(
        catch_unwind(AssertUnwindSafe(|| fe_values3.scalar(3))).is_err(),
        "scalar component 3 of a 3-component field must panic"
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| fe_values3.vector(1))).is_err(),
        "vector range 1..4 of a 3-component field must panic"
    );

    // Missing GRADIENTS update flag: curl needs the physical gradients.
    let nd2 = FeNedelec::<2>::new().unwrap();
    let mut fe_values4 = FEValues::new(&mapping2, &nd2, &quad2, UpdateFlags::VALUES).unwrap();
    fe_values4.reinit(&unit_square()).unwrap();
    assert!(
        catch_unwind(AssertUnwindSafe(|| fe_values4.vector(0).curl(0, 0))).is_err(),
        "curl without UpdateFlags::GRADIENTS must panic"
    );
}
