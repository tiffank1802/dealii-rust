//! End-to-end tests for the lowest-order Nedelec (`ND_0`, `H(curl)`) and
//! Raviart-Thomas (`RT_0`, `H(div)`) elements and their covariant /
//! contravariant Piola mappings in `FEValues`.
//!
//! Geometry of a DoF is decoded from its support point instead of hard-coding
//! the element's internal entity numbering: an edge midpoint has exactly one
//! `0.5` coordinate (the edge direction) and a face centroid has exactly one
//! `0`/`1` coordinate (the fixed normal axis).

use dealii_rust_v2::base::{Point, Quadrature, Tensor1, Tensor2, gauss_legendre_1d};
use dealii_rust_v2::fe::{
    DofEntity, FESystem, FeDgq, FeNedelec, FeQ, FeRaviartThomas, FiniteElement, MappingKind,
};
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, local_vertex_upper};
use dealii_rust_v2::mapping::{
    Mapping, MappingQ1, piola_contravariant_gradient, piola_contravariant_value,
    piola_covariant_gradient, piola_covariant_value,
};

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
}

fn unit<const DIM: usize>(axis: usize) -> Tensor1<DIM> {
    let mut v = [0.0; DIM];
    v[axis] = 1.0;
    Tensor1(v)
}

/// Decode `(direction axis, fixed-at-one flags)` from an edge-midpoint support point.
fn edge_geometry<const DIM: usize>(p: Point<DIM>) -> (usize, [bool; DIM]) {
    let mut axis = usize::MAX;
    let mut fixed = [false; DIM];
    for d in 0..DIM {
        if (p.0[d] - 0.5).abs() < 1e-12 {
            axis = d;
        } else {
            fixed[d] = p.0[d] > 0.5;
        }
    }
    assert!(axis < DIM, "support point {p:?} is not an edge midpoint");
    (axis, fixed)
}

/// Decode `(normal axis, upper side)` from a face-centroid support point.
fn face_geometry<const DIM: usize>(p: Point<DIM>) -> (usize, bool) {
    let mut axis = usize::MAX;
    let mut side = false;
    for d in 0..DIM {
        if (p.0[d] - 0.5).abs() > 1e-12 {
            axis = d;
            side = p.0[d] > 0.5;
        }
    }
    assert!(axis < DIM, "support point {p:?} is not a face centroid");
    (axis, side)
}

fn edge_point<const DIM: usize>(axis: usize, fixed: [bool; DIM], t: f64) -> Point<DIM> {
    let mut xi = [0.0; DIM];
    for d in 0..DIM {
        xi[d] = if d == axis {
            t
        } else if fixed[d] {
            1.0
        } else {
            0.0
        };
    }
    Point(xi)
}

fn face_point<const DIM: usize>(axis: usize, side: bool, t: &[f64]) -> Point<DIM> {
    let mut xi = [0.0; DIM];
    let mut k = 0;
    for d in 0..DIM {
        if d == axis {
            xi[d] = if side { 1.0 } else { 0.0 };
        } else {
            xi[d] = t[k];
            k += 1;
        }
    }
    Point(xi)
}

/// Visit a tensor-product 3-point Gauss rule on a reference face (`DIM - 1` free axes).
fn for_each_face_quadrature<const DIM: usize>(mut f: impl FnMut(&[f64], f64)) {
    let rule = gauss_legendre_1d(3).unwrap();
    let n = rule.len();
    let m = DIM - 1;
    let total = n.pow(m as u32);
    for linear in 0..total {
        let mut rem = linear;
        let mut t = [0.0; DIM];
        let mut w = 1.0;
        for slot in t.iter_mut().take(m) {
            let idx = rem % n;
            rem /= n;
            *slot = rule[idx].point;
            w *= rule[idx].weight;
        }
        f(&t[..m], w);
    }
}

fn edge_integral_of<const DIM: usize>(
    axis: usize,
    fixed: [bool; DIM],
    f: impl Fn(Point<DIM>) -> f64,
) -> f64 {
    let rule = gauss_legendre_1d(3).unwrap();
    let mut total = 0.0;
    for q in &rule {
        total += q.weight * f(edge_point::<DIM>(axis, fixed, q.point));
    }
    total
}

fn face_flux_of<const DIM: usize>(axis: usize, side: bool, f: impl Fn(Point<DIM>) -> f64) -> f64 {
    let mut total = 0.0;
    for_each_face_quadrature::<DIM>(|t, w| {
        total += w * f(face_point::<DIM>(axis, side, t));
    });
    total
}

fn edge_integral<const DIM: usize>(
    fe: &dyn FiniteElement<DIM>,
    i: usize,
    axis: usize,
    fixed: [bool; DIM],
) -> f64 {
    edge_integral_of::<DIM>(axis, fixed, |xi| fe.shape_value(i, axis, xi))
}

fn face_flux<const DIM: usize>(
    fe: &dyn FiniteElement<DIM>,
    i: usize,
    axis: usize,
    side: bool,
) -> f64 {
    face_flux_of::<DIM>(axis, side, |xi| fe.shape_value(i, axis, xi))
}

fn assert_grad_matches_fd<const DIM: usize>(fe: &dyn FiniteElement<DIM>, xi: Point<DIM>) {
    let h = 1e-6;
    for i in 0..fe.n_dofs_per_cell() {
        for comp in 0..fe.n_components() {
            let g = fe.shape_grad(i, comp, xi);
            for d in 0..DIM {
                let mut plus = xi.0;
                let mut minus = xi.0;
                plus[d] += h;
                minus[d] -= h;
                let fd = (fe.shape_value(i, comp, Point(plus))
                    - fe.shape_value(i, comp, Point(minus)))
                    / (2.0 * h);
                assert!(
                    (g.0[d] - fd).abs() < 1e-5,
                    "gradient mismatch dof {i} comp {comp} axis {d}: analytic {} vs finite difference {fd}",
                    g.0[d]
                );
            }
        }
    }
}

fn cell_average<const DIM: usize>(quad: &Quadrature<DIM>, f: impl Fn(Point<DIM>) -> f64) -> f64 {
    let mut total = 0.0;
    let mut weight_sum = 0.0;
    for (xi, w) in quad.points().iter().zip(quad.weights()) {
        total += w * f(*xi);
        weight_sum += *w;
    }
    total / weight_sum
}

fn curl_3d(fe: &FeNedelec<3>, i: usize, xi: Point<3>) -> Tensor1<3> {
    let gx = fe.shape_grad(i, 0, xi);
    let gy = fe.shape_grad(i, 1, xi);
    let gz = fe.shape_grad(i, 2, xi);
    Tensor1([gz.0[1] - gy.0[2], gx.0[2] - gz.0[0], gy.0[0] - gx.0[1]])
}

fn scalar_curl_2d(fe: &FeNedelec<2>, i: usize, xi: Point<2>) -> f64 {
    let gx = fe.shape_grad(i, 0, xi);
    let gy = fe.shape_grad(i, 1, xi);
    gy.0[0] - gx.0[1]
}

fn divergence<const DIM: usize>(fe: &dyn FiniteElement<DIM>, i: usize, xi: Point<DIM>) -> f64 {
    (0..DIM).map(|c| fe.shape_grad(i, c, xi).0[c]).sum()
}

// ---------------------------------------------------------------------------
// Element contract: topology, support points, components, mapping kind
// ---------------------------------------------------------------------------

#[test]
fn nedelec_contract_2d_3d() {
    let nd2 = FeNedelec::<2>::new().unwrap();
    assert_eq!(nd2.n_dofs_per_cell(), 4);
    assert_eq!(nd2.n_components(), 2);
    assert_eq!(nd2.mapping_kind(), MappingKind::PiolaCovariant);
    assert_eq!(nd2.topology().per_edge, 1);
    assert_eq!(nd2.topology().per_face, 0);
    assert_eq!(nd2.topology().per_cell, 0);
    assert_eq!(nd2.support_points().len(), nd2.n_dofs_per_cell());
    assert!(nd2.is_continuous());

    let nd3 = FeNedelec::<3>::new().unwrap();
    assert_eq!(nd3.n_dofs_per_cell(), 12);
    assert_eq!(nd3.n_components(), 3);
    assert_eq!(nd3.mapping_kind(), MappingKind::PiolaCovariant);
    assert_eq!(nd3.topology().per_edge, 1);
    for i in 0..nd3.n_dofs_per_cell() {
        assert!(matches!(nd3.dof_entity(i), DofEntity::Edge(..)));
    }

    // The construction is dimension-generic: 4D has 4 * 2^3 edges.
    let nd4 = FeNedelec::<4>::new().unwrap();
    assert_eq!(nd4.n_dofs_per_cell(), 32);
    assert_eq!(nd4.n_components(), 4);

    assert!(FeNedelec::<1>::new().is_err());
}

#[test]
fn raviart_thomas_contract_2d_3d() {
    let rt2 = FeRaviartThomas::<2>::new().unwrap();
    assert_eq!(rt2.n_dofs_per_cell(), 4);
    assert_eq!(rt2.n_components(), 2);
    assert_eq!(rt2.mapping_kind(), MappingKind::PiolaContravariant);
    assert_eq!(rt2.topology().per_edge, 1);
    assert_eq!(rt2.topology().per_face, 0);
    assert!(rt2.is_continuous());
    for i in 0..rt2.n_dofs_per_cell() {
        assert!(matches!(rt2.dof_entity(i), DofEntity::Edge(..)));
    }

    let rt3 = FeRaviartThomas::<3>::new().unwrap();
    assert_eq!(rt3.n_dofs_per_cell(), 6);
    assert_eq!(rt3.n_components(), 3);
    assert_eq!(rt3.mapping_kind(), MappingKind::PiolaContravariant);
    assert_eq!(rt3.topology().per_face, 1);
    for i in 0..rt3.n_dofs_per_cell() {
        assert!(matches!(rt3.dof_entity(i), DofEntity::Face(..)));
    }

    // 4D: one DoF per facet (`2 * DIM`), flattened into `Face(2 * axis + side, 0)`.
    let rt4 = FeRaviartThomas::<4>::new().unwrap();
    assert_eq!(rt4.n_dofs_per_cell(), 8);
    assert_eq!(rt4.topology().per_face, 1);

    assert!(FeRaviartThomas::<1>::new().is_err());
}

// ---------------------------------------------------------------------------
// Shape values: polynomial space, constant reproduction, gradients
// ---------------------------------------------------------------------------

#[test]
fn shape_sums_reproduce_constant_vector_fields() {
    fn check<const DIM: usize>(fe: &dyn FiniteElement<DIM>, samples: &[Point<DIM>]) {
        for &xi in samples {
            for comp in 0..DIM {
                let sum: f64 = (0..fe.n_dofs_per_cell())
                    .map(|i| fe.shape_value(i, comp, xi))
                    .sum();
                assert_close(sum, 1.0, 1e-12);
            }
            for i in 0..fe.n_dofs_per_cell() {
                assert_eq!(fe.shape_value(i, DIM, xi), 0.0);
            }
        }
    }

    check(
        &FeNedelec::<2>::new().unwrap(),
        &[Point([0.13, 0.27]), Point([0.5, 0.5]), Point([0.81, 0.19])],
    );
    check(
        &FeNedelec::<3>::new().unwrap(),
        &[
            Point([0.13, 0.27, 0.41]),
            Point([0.5, 0.5, 0.5]),
            Point([0.81, 0.19, 0.67]),
        ],
    );
    check(
        &FeRaviartThomas::<2>::new().unwrap(),
        &[Point([0.13, 0.27]), Point([0.5, 0.5]), Point([0.81, 0.19])],
    );
    check(
        &FeRaviartThomas::<3>::new().unwrap(),
        &[
            Point([0.13, 0.27, 0.41]),
            Point([0.5, 0.5, 0.5]),
            Point([0.81, 0.19, 0.67]),
        ],
    );
}

#[test]
fn nedelec_components_are_independent_of_their_own_axis() {
    let fe = FeNedelec::<3>::new().unwrap();
    let xi = Point([0.2, 0.4, 0.6]);
    for i in 0..fe.n_dofs_per_cell() {
        let axis = fe.component_of_dof(i);
        for comp in 0..3 {
            if comp != axis {
                assert_eq!(fe.shape_value(i, comp, xi), 0.0);
            }
            let mut shifted = xi.0;
            shifted[axis] = 0.9;
            assert_close(
                fe.shape_value(i, comp, xi),
                fe.shape_value(i, comp, Point(shifted)),
                1e-14,
            );
        }
        assert_eq!(fe.shape_grad(i, axis, xi).0[axis], 0.0);
    }
}

#[test]
fn shape_gradients_match_finite_differences() {
    assert_grad_matches_fd(&FeNedelec::<2>::new().unwrap(), Point([0.31, 0.73]));
    assert_grad_matches_fd(&FeNedelec::<3>::new().unwrap(), Point([0.31, 0.47, 0.73]));
    assert_grad_matches_fd(&FeRaviartThomas::<2>::new().unwrap(), Point([0.31, 0.73]));
    assert_grad_matches_fd(
        &FeRaviartThomas::<3>::new().unwrap(),
        Point([0.31, 0.47, 0.73]),
    );
}

// ---------------------------------------------------------------------------
// Conformity: edge line integrals for ND0, face normal fluxes for RT0
// ---------------------------------------------------------------------------

#[test]
fn nedelec_edge_functionals_are_kronecker() {
    fn check<const DIM: usize>() {
        let fe = FeNedelec::<DIM>::new().unwrap();
        for j in 0..fe.n_dofs_per_cell() {
            let (axis, fixed) = edge_geometry(fe.support_points()[j]);
            for i in 0..fe.n_dofs_per_cell() {
                let value = edge_integral(&fe, i, axis, fixed);
                assert_close(value, if i == j { 1.0 } else { 0.0 }, 1e-12);
            }
        }
    }
    check::<2>();
    check::<3>();
}

#[test]
fn nedelec_tangential_traces_are_owned_by_face_edges() {
    // 2D: the tangential trace on an edge is exactly the Kronecker delta.
    let nd2 = FeNedelec::<2>::new().unwrap();
    for j in 0..nd2.n_dofs_per_cell() {
        let (axis, fixed) = edge_geometry(nd2.support_points()[j]);
        for i in 0..nd2.n_dofs_per_cell() {
            for t in [0.1, 0.4, 0.9] {
                let xi = edge_point::<2>(axis, fixed, t);
                assert_close(
                    nd2.shape_value(i, axis, xi),
                    if i == j { 1.0 } else { 0.0 },
                    1e-12,
                );
            }
        }
    }

    // 3D: a face's tangential trace only involves edges contained in that face.
    let nd3 = FeNedelec::<3>::new().unwrap();
    let samples = [[0.13, 0.29], [0.5, 0.5], [0.81, 0.67], [0.2, 0.9]];
    for face_axis in 0..3 {
        for side in [false, true] {
            for i in 0..nd3.n_dofs_per_cell() {
                let (edge_axis, fixed) = edge_geometry(nd3.support_points()[i]);
                let edge_in_face = edge_axis != face_axis && fixed[face_axis] == side;
                let mut nonzero = false;
                for sample in &samples {
                    let xi = face_point::<3>(face_axis, side, sample);
                    for comp in 0..3 {
                        if comp == face_axis {
                            continue;
                        }
                        let value = nd3.shape_value(i, comp, xi);
                        if !edge_in_face {
                            assert_close(value, 0.0, 1e-12);
                        }
                        if value.abs() > 1e-12 {
                            nonzero = true;
                        }
                    }
                }
                assert_eq!(
                    nonzero, edge_in_face,
                    "edge {i} tangential trace on face ({face_axis}, {side})"
                );
            }
        }
    }
}

#[test]
fn raviart_thomas_normal_traces_are_kronecker_on_faces() {
    fn check<const DIM: usize>() {
        let fe = FeRaviartThomas::<DIM>::new().unwrap();
        let samples = [[0.13, 0.29], [0.5, 0.5], [0.81, 0.67]];
        for j in 0..fe.n_dofs_per_cell() {
            let (axis, side) = face_geometry(fe.support_points()[j]);
            for i in 0..fe.n_dofs_per_cell() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_close(face_flux(&fe, i, axis, side), expected, 1e-12);
                for sample in &samples {
                    let xi = face_point::<DIM>(axis, side, &sample[..DIM - 1]);
                    assert_close(fe.shape_value(i, axis, xi), expected, 1e-12);
                }
            }
        }
    }
    check::<2>();
    check::<3>();
}

// ---------------------------------------------------------------------------
// de Rham sequence on one reference cell
// ---------------------------------------------------------------------------

#[test]
fn de_rham_grad_q1_is_in_nedelec() {
    fn check<const DIM: usize>() {
        let q = FeQ::<DIM>::new(1).unwrap();
        let nd = FeNedelec::<DIM>::new().unwrap();
        let coefficients: Vec<f64> = (0..q.n_dofs_per_cell())
            .map(|j| 0.25 + 0.5 * j as f64)
            .collect();
        let u = |xi: Point<DIM>| -> f64 {
            (0..q.n_dofs_per_cell())
                .map(|j| coefficients[j] * q.shape_value(j, 0, xi))
                .sum()
        };
        // The ND0 DoF is the line integral of the tangential component, which is
        // the potential difference for a gradient field.
        let nd_coefficients: Vec<f64> = (0..nd.n_dofs_per_cell())
            .map(|i| {
                let (axis, fixed) = edge_geometry(nd.support_points()[i]);
                u(edge_point(axis, fixed, 1.0)) - u(edge_point(axis, fixed, 0.0))
            })
            .collect();
        for xi in [
            Point([0.13; DIM]),
            Point([0.27; DIM]),
            Point([0.5; DIM]),
            Point([0.81; DIM]),
        ] {
            for comp in 0..DIM {
                let grad: f64 = (0..q.n_dofs_per_cell())
                    .map(|j| coefficients[j] * q.shape_grad(j, 0, xi).0[comp])
                    .sum();
                let recon: f64 = (0..nd.n_dofs_per_cell())
                    .map(|i| nd_coefficients[i] * nd.shape_value(i, comp, xi))
                    .sum();
                assert_close(recon, grad, 1e-12);
            }
        }
    }
    check::<2>();
    check::<3>();
    check::<4>();
}

#[test]
fn de_rham_curl_nedelec_is_in_raviart_thomas_3d() {
    let nd = FeNedelec::<3>::new().unwrap();
    let rt = FeRaviartThomas::<3>::new().unwrap();
    let samples = [
        Point([0.13, 0.27, 0.41]),
        Point([0.5, 0.5, 0.5]),
        Point([0.81, 0.19, 0.67]),
    ];
    for i in 0..nd.n_dofs_per_cell() {
        let coefficients: Vec<f64> = (0..rt.n_dofs_per_cell())
            .map(|f| {
                let (axis, side) = face_geometry(rt.support_points()[f]);
                face_flux_of::<3>(axis, side, |xi| curl_3d(&nd, i, xi).0[axis])
            })
            .collect();
        for xi in samples {
            let expected = curl_3d(&nd, i, xi);
            for comp in 0..3 {
                let recon: f64 = (0..rt.n_dofs_per_cell())
                    .map(|f| coefficients[f] * rt.shape_value(f, comp, xi))
                    .sum();
                assert_close(recon, expected.0[comp], 1e-11);
            }
        }
    }
}

#[test]
fn de_rham_curl_nedelec_is_in_dgq0_2d() {
    let nd = FeNedelec::<2>::new().unwrap();
    let dg = FeDgq::<2>::new(0).unwrap();
    let quad = Quadrature::<2>::gauss_legendre(2).unwrap();
    for i in 0..nd.n_dofs_per_cell() {
        let coefficient = cell_average(&quad, |xi| scalar_curl_2d(&nd, i, xi));
        for xi in [Point([0.13, 0.71]), Point([0.5, 0.5]), Point([0.9, 0.2])] {
            let value = scalar_curl_2d(&nd, i, xi);
            assert_close(value, coefficient, 1e-12);
            assert_close(dg.shape_value(0, 0, xi) * coefficient, value, 1e-12);
        }
    }
}

#[test]
fn de_rham_div_raviart_thomas_is_in_dgq0() {
    fn check<const DIM: usize>() {
        let rt = FeRaviartThomas::<DIM>::new().unwrap();
        let dg = FeDgq::<DIM>::new(0).unwrap();
        let quad = Quadrature::<DIM>::gauss_legendre(2).unwrap();
        for i in 0..rt.n_dofs_per_cell() {
            let coefficient = cell_average(&quad, |xi| divergence(&rt, i, xi));
            for xi in [Point([0.13; DIM]), Point([0.5; DIM]), Point([0.9; DIM])] {
                let value = divergence(&rt, i, xi);
                assert_close(value, coefficient, 1e-12);
                assert_close(dg.shape_value(0, 0, xi) * coefficient, value, 1e-12);
            }
        }
    }
    check::<2>();
    check::<3>();
}

// ---------------------------------------------------------------------------
// Piola mappings inside FEValues
// ---------------------------------------------------------------------------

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

fn unit_quad_2d() -> CellGeometry<2, 2> {
    affine_cell([0.0; 2], [[1.0, 0.0], [0.0, 1.0]])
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

fn assert_piola_matches_chain_rule<const DIM: usize>(
    fe: &dyn FiniteElement<DIM>,
    cell: &CellGeometry<DIM, DIM>,
) {
    let mapping = MappingQ1::<DIM>::new();
    let quad = Quadrature::<DIM>::gauss_legendre(2).unwrap();
    let mut fe_values = FEValues::new(&mapping, fe, &quad, UpdateFlags::ALL).unwrap();
    fe_values.reinit(cell).unwrap();
    let kind = fe.mapping_kind();
    for q in 0..fe_values.n_quadrature_points() {
        let xi = quad.point(q);
        let jacobian = mapping.jacobian(cell, xi).unwrap().to_square().unwrap();
        let (det, inv) = mapping.jacobian_det_and_inv(cell, xi).unwrap();
        assert_close(fe_values.jxw(q), det * quad.weight(q), 1e-12);
        for i in 0..fe.n_dofs_per_cell() {
            let mut hat_value = Tensor1::zero();
            for comp in 0..DIM {
                hat_value.0[comp] = fe.shape_value(i, comp, xi);
            }
            let expected_value = match kind {
                MappingKind::PiolaCovariant => piola_covariant_value(&inv, hat_value),
                MappingKind::PiolaContravariant => {
                    piola_contravariant_value(&jacobian, det, hat_value).unwrap()
                }
                MappingKind::Lagrange => unreachable!(),
            };
            for comp in 0..DIM {
                assert_close(
                    fe_values.shape_value_component(i, comp, q),
                    expected_value.0[comp],
                    1e-12,
                );
            }

            let mut hat_gradient = Tensor2::zero();
            for comp in 0..DIM {
                hat_gradient.0[comp] = fe.shape_grad(i, comp, xi).0;
            }
            let expected_gradient = match kind {
                MappingKind::PiolaCovariant => piola_covariant_gradient(&inv, &hat_gradient),
                MappingKind::PiolaContravariant => {
                    piola_contravariant_gradient(&jacobian, &inv, det, &hat_gradient).unwrap()
                }
                MappingKind::Lagrange => unreachable!(),
            };
            for comp in 0..DIM {
                let gradient = fe_values.shape_grad_component(i, comp, q);
                for d in 0..DIM {
                    assert_close(gradient.0[d], expected_gradient.0[comp][d], 1e-11);
                }
            }
        }
    }
}

#[test]
fn piola_matches_chain_rule_on_reference_and_affine_cells() {
    assert_piola_matches_chain_rule(&FeNedelec::<2>::new().unwrap(), &unit_quad_2d());
    assert_piola_matches_chain_rule(&FeRaviartThomas::<2>::new().unwrap(), &unit_quad_2d());
    assert_piola_matches_chain_rule(&FeNedelec::<2>::new().unwrap(), &affine_quad_2d());
    assert_piola_matches_chain_rule(&FeRaviartThomas::<2>::new().unwrap(), &affine_quad_2d());
    assert_piola_matches_chain_rule(&FeNedelec::<3>::new().unwrap(), &affine_hex_3d());
    assert_piola_matches_chain_rule(&FeRaviartThomas::<3>::new().unwrap(), &affine_hex_3d());
}

#[test]
fn piola_works_through_fesystem() {
    let fe = FESystem::<2>::new(vec![(Box::new(FeNedelec::<2>::new().unwrap()), 1)]).unwrap();
    assert_eq!(fe.n_components(), 2);
    assert_piola_matches_chain_rule(&fe, &affine_quad_2d());
}

#[test]
fn piola_preserves_edge_circulation_and_face_flux() {
    let cell = affine_quad_2d();
    let mapping = MappingQ1::<2>::new();
    let rule = gauss_legendre_1d(3).unwrap();

    // Covariant: the circulation along a mapped edge equals the reference one.
    let nd = FeNedelec::<2>::new().unwrap();
    for j in 0..nd.n_dofs_per_cell() {
        let (axis, fixed) = edge_geometry(nd.support_points()[j]);
        let points: Vec<Point<2>> = rule
            .iter()
            .map(|q| edge_point::<2>(axis, fixed, q.point))
            .collect();
        let weights: Vec<f64> = rule.iter().map(|q| q.weight).collect();
        let quad = Quadrature::<2>::new(points, weights).unwrap();
        let mut fe_values = FEValues::new(&mapping, &nd, &quad, UpdateFlags::VALUES).unwrap();
        fe_values.reinit(&cell).unwrap();
        for i in 0..nd.n_dofs_per_cell() {
            let mut total = 0.0;
            for q in 0..fe_values.n_quadrature_points() {
                let xi = quad.point(q);
                let jacobian = mapping.jacobian(&cell, xi).unwrap().to_square().unwrap();
                let tangent = jacobian.matvec(unit::<2>(axis));
                let value = Tensor1([
                    fe_values.shape_value_component(i, 0, q),
                    fe_values.shape_value_component(i, 1, q),
                ]);
                total += quad.weight(q) * value.dot(tangent);
            }
            assert_close(total, if i == j { 1.0 } else { 0.0 }, 1e-12);
        }
    }

    // Contravariant: the flux through a mapped face equals the reference one
    // (Nanson's formula `n dA = det(J) J^{-T} n_ref dA_ref`).
    let rt = FeRaviartThomas::<2>::new().unwrap();
    for j in 0..rt.n_dofs_per_cell() {
        let (axis, side) = face_geometry(rt.support_points()[j]);
        let points: Vec<Point<2>> = rule
            .iter()
            .map(|q| face_point::<2>(axis, side, &[q.point]))
            .collect();
        let weights: Vec<f64> = rule.iter().map(|q| q.weight).collect();
        let quad = Quadrature::<2>::new(points, weights).unwrap();
        let mut fe_values = FEValues::new(&mapping, &rt, &quad, UpdateFlags::VALUES).unwrap();
        fe_values.reinit(&cell).unwrap();
        for i in 0..rt.n_dofs_per_cell() {
            let mut total = 0.0;
            for q in 0..fe_values.n_quadrature_points() {
                let xi = quad.point(q);
                let (det, inv) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
                let normal_measure = inv.matvec_transpose(unit::<2>(axis)).scale(det);
                let value = Tensor1([
                    fe_values.shape_value_component(i, 0, q),
                    fe_values.shape_value_component(i, 1, q),
                ]);
                total += quad.weight(q) * value.dot(normal_measure);
            }
            assert_close(total, if i == j { 1.0 } else { 0.0 }, 1e-12);
        }
    }
}

// ---------------------------------------------------------------------------
// Invalid inputs
// ---------------------------------------------------------------------------

#[test]
fn invalid_and_degenerate_mapping_inputs_return_errors() {
    let mapping = MappingQ1::<2>::new();
    let quad = Quadrature::<2>::gauss_legendre(2).unwrap();
    let nd = FeNedelec::<2>::new().unwrap();

    // Piola mappings require SPACEDIM == DIM.
    let embedded_mapping = MappingQ1::<2, 3>::new();
    assert!(FEValues::<2, 3>::new(&embedded_mapping, &nd, &quad, UpdateFlags::VALUES).is_err());

    let mut fe_values = FEValues::new(&mapping, &nd, &quad, UpdateFlags::JXW).unwrap();

    // Inverted cell: negative determinant.
    let inverted = CellGeometry::<2, 2> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
            Point([1.0, 0.0]),
        ],
    };
    assert!(fe_values.reinit(&inverted).is_err());

    // Degenerate (collapsed) cell: zero determinant.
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
    assert!(fe_values.reinit(&degenerate).is_err());

    // Non-finite vertex coordinate.
    let nonfinite = CellGeometry::<2, 2> {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([f64::NAN, 0.0]),
            Point([1.0, 1.0]),
            Point([0.0, 1.0]),
        ],
    };
    assert!(fe_values.reinit(&nonfinite).is_err());

    // Degenerate determinant in the raw Piola push-forward.
    assert!(
        piola_contravariant_value(&Tensor2::<2>::identity(), 0.0, Tensor1([1.0, 2.0])).is_err()
    );
    assert!(
        piola_contravariant_value(&Tensor2::<2>::identity(), f64::NAN, Tensor1([1.0, 2.0]))
            .is_err()
    );
}
