//! Higher-order electromagnetic elements (`ND_1`, `RT_1`) on the reference
//! hypercube: DoF counts and topology, de Rham inclusions, exact reproduction
//! of linear fields, tangential/normal continuity across two affine cells,
//! mapped `FEValues` evaluation, and error paths.
//!
//! The 2D de Rham sequence is tested through the Hodge rotation: in two
//! dimensions `H(curl)` and `H(div)` are rotations of each other, so the
//! analogue of `curl ND_1 subset RT_1` is `rot(ND_1) = RT_1` with
//! `rot(a, b) = (b, -a)`. The `curl ND_1 subset RT_1` inclusion itself is
//! tested in 3D, and `div RT_1 subset DG_1` in both dimensions.
//!
//! Every subspace inclusion is verified with an independent `L2` projection
//! computed from the element shape functions and a Gauss quadrature: a field
//! belongs to the space exactly when its projection residual vanishes. The
//! projection matrix is assembled and inverted here; no library-internal
//! interpolation helper is reused.

use dealii_rust_v2::base::{Point, Quadrature, Tensor1};
use dealii_rust_v2::fe::{
    DofEntity, ElementFamily, FeDgq, FeNedelec, FeQ, FeRaviartThomas, FiniteElement, HcurlElement,
    HdivElement, MappingKind, element_family,
};
use dealii_rust_v2::fe_values::{FEValues, UpdateFlags};
use dealii_rust_v2::grid::{CellGeometry, local_vertex_upper};
use dealii_rust_v2::mapping::{Mapping, MappingQ1};

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
}

/// Vector value of shape function `i`, gathering every component.
fn vector_value<const DIM: usize>(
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

/// Gradient rows of shape function `i`: `rows[r].0[c] = d phi_i[r] / d x_c`.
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

/// Reference curl of shape function `i` (scalar in 2D, vector in 3D).
fn curl<const DIM: usize>(fe: &dyn FiniteElement<DIM>, i: usize, xi: Point<DIM>) -> Tensor1<DIM> {
    let rows = gradient_rows(fe, i, xi);
    let mut out = Tensor1::zero();
    match DIM {
        2 => out.0[0] = rows[1].0[0] - rows[0].0[1],
        3 => {
            out.0[0] = rows[2].0[1] - rows[1].0[2];
            out.0[1] = rows[0].0[2] - rows[2].0[0];
            out.0[2] = rows[1].0[0] - rows[0].0[1];
        }
        _ => panic!("curl requires DIM = 2 or 3"),
    }
    out
}

/// Reference divergence of shape function `i`.
fn divergence<const DIM: usize>(fe: &dyn FiniteElement<DIM>, i: usize, xi: Point<DIM>) -> f64 {
    (0..DIM).map(|c| fe.shape_grad(i, c, xi).0[c]).sum()
}

/// Invert a small dense matrix by Gauss-Jordan elimination with partial pivoting.
fn invert(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = matrix.len();
    let mut a = matrix.to_vec();
    let mut inv = vec![vec![0.0; n]; n];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for k in 0..n {
        let mut pivot = k;
        for r in (k + 1)..n {
            if a[r][k].abs() > a[pivot][k].abs() {
                pivot = r;
            }
        }
        assert!(
            a[pivot][k].abs() > 1e-12,
            "Gram matrix is singular: shape functions are linearly dependent"
        );
        a.swap(k, pivot);
        inv.swap(k, pivot);
        let p = a[k][k];
        for c in 0..n {
            a[k][c] /= p;
            inv[k][c] /= p;
        }
        for r in 0..n {
            if r == k {
                continue;
            }
            let f = a[r][k];
            if f == 0.0 {
                continue;
            }
            for c in 0..n {
                a[r][c] -= f * a[k][c];
                inv[r][c] -= f * inv[k][c];
            }
        }
    }
    inv
}

/// Independent `L2` projector onto the span of an element's shape functions.
struct Projector<'a, const DIM: usize> {
    fe: &'a dyn FiniteElement<DIM>,
    quad: &'a Quadrature<DIM>,
    inv_gram: Vec<Vec<f64>>,
}

impl<'a, const DIM: usize> Projector<'a, DIM> {
    fn new(fe: &'a dyn FiniteElement<DIM>, quad: &'a Quadrature<DIM>) -> Self {
        let n = fe.n_dofs_per_cell();
        let mut gram = vec![vec![0.0; n]; n];
        for (xi, w) in quad.points().iter().zip(quad.weights()) {
            let phi: Vec<Tensor1<DIM>> = (0..n).map(|i| vector_value(fe, i, *xi)).collect();
            for i in 0..n {
                for j in 0..n {
                    gram[i][j] += w * phi[i].dot(phi[j]);
                }
            }
        }
        Self {
            fe,
            quad,
            inv_gram: invert(&gram),
        }
    }

    /// Project `field` and return `(coefficients, relative residual)`.
    ///
    /// The relative residual is `(||v||^2 - c . b) / ||v||^2`, which is zero
    /// (up to rounding) exactly when `field` lies in the element space.
    fn project(&self, field: impl Fn(Point<DIM>) -> Tensor1<DIM>) -> (Vec<f64>, f64) {
        let n = self.fe.n_dofs_per_cell();
        let mut rhs = vec![0.0; n];
        let mut norm_sq = 0.0;
        for (xi, w) in self.quad.points().iter().zip(self.quad.weights()) {
            let v = field(*xi);
            norm_sq += w * v.dot(v);
            for (i, slot) in rhs.iter_mut().enumerate() {
                *slot += w * vector_value(self.fe, i, *xi).dot(v);
            }
        }
        let mut coeffs = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                coeffs[i] += self.inv_gram[i][j] * rhs[j];
            }
        }
        let mut residual = norm_sq;
        for i in 0..n {
            residual -= coeffs[i] * rhs[i];
        }
        let relative = if norm_sq > 0.0 {
            residual.max(0.0) / norm_sq
        } else {
            0.0
        };
        (coeffs, relative)
    }
}

// ---------------------------------------------------------------------------
// DoF counts, topology, and per-DoF metadata
// ---------------------------------------------------------------------------

#[test]
fn nedelec_order_one_dof_counts_and_topology() {
    // Standard first-family counts: DIM * (k + 1) * (k + 2)^(DIM - 1).
    let nd2 = FeNedelec::<2>::with_order(1).unwrap();
    assert_eq!(nd2.order(), 1);
    assert_eq!(nd2.n_dofs_per_cell(), 12);
    assert_eq!(nd2.topology().per_edge, 2);
    assert_eq!(nd2.topology().per_face, 0);
    assert_eq!(nd2.topology().per_cell, 4);
    assert_eq!(4 * 2 + 4, nd2.n_dofs_per_cell());

    let nd3 = FeNedelec::<3>::with_order(1).unwrap();
    assert_eq!(nd3.n_dofs_per_cell(), 54);
    assert_eq!(nd3.topology().per_edge, 2);
    assert_eq!(nd3.topology().per_face, 4);
    assert_eq!(nd3.topology().per_cell, 6);
    assert_eq!(12 * 2 + 6 * 4 + 6, nd3.n_dofs_per_cell());

    // The lowest order is unchanged: `new()` is order 0.
    assert_eq!(FeNedelec::<2>::new().unwrap().n_dofs_per_cell(), 4);
    assert_eq!(FeNedelec::<3>::new().unwrap().n_dofs_per_cell(), 12);
    assert_eq!(FeNedelec::<2>::new().unwrap().order(), 0);
}

#[test]
fn raviart_thomas_order_one_dof_counts_and_topology() {
    // Standard first-family counts: DIM * (k + 2) * (k + 1)^(DIM - 1).
    let rt2 = FeRaviartThomas::<2>::with_order(1).unwrap();
    assert_eq!(rt2.order(), 1);
    assert_eq!(rt2.n_dofs_per_cell(), 12);
    assert_eq!(rt2.topology().per_edge, 2);
    assert_eq!(rt2.topology().per_cell, 4);
    assert_eq!(4 * 2 + 4, rt2.n_dofs_per_cell());

    let rt3 = FeRaviartThomas::<3>::with_order(1).unwrap();
    assert_eq!(rt3.n_dofs_per_cell(), 36);
    assert_eq!(rt3.topology().per_face, 4);
    assert_eq!(rt3.topology().per_cell, 12);
    assert_eq!(6 * 4 + 12, rt3.n_dofs_per_cell());

    assert_eq!(FeRaviartThomas::<2>::new().unwrap().n_dofs_per_cell(), 4);
    assert_eq!(FeRaviartThomas::<3>::new().unwrap().n_dofs_per_cell(), 6);
}

#[test]
fn higher_order_dof_metadata_is_consistent() {
    let nd3 = FeNedelec::<3>::with_order(1).unwrap();
    let (mut edges, mut faces, mut cells) = (0, 0, 0);
    for i in 0..nd3.n_dofs_per_cell() {
        assert!(nd3.component_of_dof(i) < 3);
        assert_eq!(nd3.dof_mapping_kind(i), MappingKind::PiolaCovariant);
        assert_eq!(nd3.dof_component_count(i), 3);
        assert_eq!(nd3.dof_component_offset(i), 0);
        match nd3.dof_entity(i) {
            DofEntity::Edge(..) => edges += 1,
            DofEntity::Face(..) => faces += 1,
            DofEntity::Cell(..) => cells += 1,
            other => panic!("unexpected Nedelec entity {other:?}"),
        }
    }
    assert_eq!((edges, faces, cells), (24, 24, 6));

    let rt3 = FeRaviartThomas::<3>::with_order(1).unwrap();
    let (mut faces, mut cells) = (0, 0);
    for i in 0..rt3.n_dofs_per_cell() {
        assert!(rt3.component_of_dof(i) < 3);
        assert_eq!(rt3.dof_mapping_kind(i), MappingKind::PiolaContravariant);
        assert_eq!(rt3.dof_component_count(i), 3);
        match rt3.dof_entity(i) {
            DofEntity::Face(..) => faces += 1,
            DofEntity::Cell(..) => cells += 1,
            other => panic!("unexpected Raviart-Thomas entity {other:?}"),
        }
    }
    assert_eq!((faces, cells), (24, 12));

    // Support points are distinct so global DoF identification cannot collide.
    for fe in [&nd3 as &dyn FiniteElement<3>, &rt3] {
        let points = fe.support_points();
        for a in 0..points.len() {
            for b in (a + 1)..points.len() {
                assert!(
                    points[a].distance_to(points[b]) > 1e-9,
                    "support points {a} and {b} coincide"
                );
            }
        }
    }
}

#[test]
fn order_zero_matches_the_lowest_order_element() {
    let xi2 = Point([0.31, 0.77]);
    let nd_new = FeNedelec::<2>::new().unwrap();
    let nd_zero = FeNedelec::<2>::with_order(0).unwrap();
    assert_eq!(nd_new.n_dofs_per_cell(), nd_zero.n_dofs_per_cell());
    assert_eq!(nd_new.support_points(), nd_zero.support_points());
    for i in 0..nd_new.n_dofs_per_cell() {
        assert_eq!(nd_new.dof_entity(i), nd_zero.dof_entity(i));
        for comp in 0..2 {
            assert_close(
                nd_new.shape_value(i, comp, xi2),
                nd_zero.shape_value(i, comp, xi2),
                0.0,
            );
            let ga = nd_new.shape_grad(i, comp, xi2);
            let gb = nd_zero.shape_grad(i, comp, xi2);
            for d in 0..2 {
                assert_close(ga.0[d], gb.0[d], 0.0);
            }
        }
    }

    let rt_new = FeRaviartThomas::<3>::new().unwrap();
    let rt_zero = FeRaviartThomas::<3>::with_order(0).unwrap();
    let xi3 = Point([0.2, 0.6, 0.9]);
    assert_eq!(rt_new.support_points(), rt_zero.support_points());
    for i in 0..rt_new.n_dofs_per_cell() {
        assert_eq!(rt_new.dof_entity(i), rt_zero.dof_entity(i));
        for comp in 0..3 {
            assert_close(
                rt_new.shape_value(i, comp, xi3),
                rt_zero.shape_value(i, comp, xi3),
                0.0,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// de Rham inclusions
// ---------------------------------------------------------------------------

#[test]
fn de_rham_inclusions_2d() {
    let quad = Quadrature::<2>::gauss_legendre(4).unwrap();
    let nd1 = FeNedelec::<2>::with_order(1).unwrap();
    let rt1 = FeRaviartThomas::<2>::with_order(1).unwrap();
    let q2 = FeQ::<2>::new(2).unwrap();
    let dg1 = FeDgq::<2>::new(1).unwrap();

    // grad Q2 subset ND1.
    let nd = Projector::new(&nd1, &quad);
    for i in 0..q2.n_dofs_per_cell() {
        let (_, residual) = nd.project(|xi| q2.shape_grad(i, 0, xi));
        assert!(
            residual < 1e-9,
            "grad of Q2 basis {i} is not in ND1 (relative residual {residual})"
        );
    }

    // In 2D the H(curl) and H(div) sequences are Hodge rotations: RT1 = rot(ND1).
    let rt = Projector::new(&rt1, &quad);
    for i in 0..nd1.n_dofs_per_cell() {
        let (_, residual) = rt.project(|xi| {
            let v = vector_value(&nd1, i, xi);
            Tensor1([v.0[1], -v.0[0]])
        });
        assert!(
            residual < 1e-9,
            "rot of ND1 basis {i} is not in RT1 (relative residual {residual})"
        );
    }
    let nd = Projector::new(&nd1, &quad);
    for i in 0..rt1.n_dofs_per_cell() {
        let (_, residual) = nd.project(|xi| {
            let v = vector_value(&rt1, i, xi);
            Tensor1([-v.0[1], v.0[0]])
        });
        assert!(
            residual < 1e-9,
            "rot of RT1 basis {i} is not in ND1 (relative residual {residual})"
        );
    }

    // div RT1 subset DG1.
    let dg = Projector::new(&dg1, &quad);
    for i in 0..rt1.n_dofs_per_cell() {
        let (_, residual) = dg.project(|xi| Tensor1([divergence(&rt1, i, xi), 0.0]));
        assert!(
            residual < 1e-9,
            "div of RT1 basis {i} is not in DG1 (relative residual {residual})"
        );
    }
}

#[test]
fn de_rham_inclusions_3d() {
    let quad = Quadrature::<3>::gauss_legendre(4).unwrap();
    let nd1 = FeNedelec::<3>::with_order(1).unwrap();
    let rt1 = FeRaviartThomas::<3>::with_order(1).unwrap();
    let q2 = FeQ::<3>::new(2).unwrap();
    let dg1 = FeDgq::<3>::new(1).unwrap();

    // grad Q2 subset ND1.
    let nd = Projector::new(&nd1, &quad);
    for i in 0..q2.n_dofs_per_cell() {
        let (_, residual) = nd.project(|xi| q2.shape_grad(i, 0, xi));
        assert!(
            residual < 1e-9,
            "grad of Q2 basis {i} is not in ND1 (relative residual {residual})"
        );
    }

    // curl ND1 subset RT1.
    let rt = Projector::new(&rt1, &quad);
    for i in 0..nd1.n_dofs_per_cell() {
        let (_, residual) = rt.project(|xi| curl(&nd1, i, xi));
        assert!(
            residual < 1e-9,
            "curl of ND1 basis {i} is not in RT1 (relative residual {residual})"
        );
    }

    // div RT1 subset DG1.
    let dg = Projector::new(&dg1, &quad);
    for i in 0..rt1.n_dofs_per_cell() {
        let (_, residual) = dg.project(|xi| Tensor1([divergence(&rt1, i, xi), 0.0, 0.0]));
        assert!(
            residual < 1e-9,
            "div of RT1 basis {i} is not in DG1 (relative residual {residual})"
        );
    }
}

#[test]
fn de_rham_inclusions_are_strict() {
    let quad = Quadrature::<2>::gauss_legendre(5).unwrap();

    // grad Q3 is not contained in ND1: the cubic x^3 has grad (3x^2, 0) and
    // ND1 component 0 is only linear in x.
    let nd1 = FeNedelec::<2>::with_order(1).unwrap();
    let q3 = FeQ::<2>::new(3).unwrap();
    let nd = Projector::new(&nd1, &quad);
    let outside = (0..q3.n_dofs_per_cell())
        .filter(|&i| nd.project(|xi| q3.shape_grad(i, 0, xi)).1 > 1e-4)
        .count();
    assert!(outside > 0, "grad Q3 should not be contained in ND1");

    // ND0 subset ND1, but ND1 is strictly larger.
    let nd0 = FeNedelec::<2>::new().unwrap();
    let nd = Projector::new(&nd1, &quad);
    for i in 0..nd0.n_dofs_per_cell() {
        let (_, residual) = nd.project(|xi| vector_value(&nd0, i, xi));
        assert!(residual < 1e-9, "ND0 basis {i} is not in ND1");
    }
    let nd0_projector = Projector::new(&nd0, &quad);
    let outside = (0..nd1.n_dofs_per_cell())
        .filter(|&i| nd0_projector.project(|xi| vector_value(&nd1, i, xi)).1 > 1e-4)
        .count();
    assert!(outside > 0, "ND1 should strictly contain ND0");

    // RT0 subset RT1, but RT1 is strictly larger.
    let rt0 = FeRaviartThomas::<2>::new().unwrap();
    let rt1 = FeRaviartThomas::<2>::with_order(1).unwrap();
    let rt = Projector::new(&rt1, &quad);
    for i in 0..rt0.n_dofs_per_cell() {
        let (_, residual) = rt.project(|xi| vector_value(&rt0, i, xi));
        assert!(residual < 1e-9, "RT0 basis {i} is not in RT1");
    }
    let rt0_projector = Projector::new(&rt0, &quad);
    let outside = (0..rt1.n_dofs_per_cell())
        .filter(|&i| rt0_projector.project(|xi| vector_value(&rt1, i, xi)).1 > 1e-4)
        .count();
    assert!(outside > 0, "RT1 should strictly contain RT0");
}

// ---------------------------------------------------------------------------
// Exact reproduction of linear fields
// ---------------------------------------------------------------------------

#[test]
fn linear_vector_field_is_reproduced_exactly() {
    let quad2 = Quadrature::<2>::gauss_legendre(4).unwrap();
    let field2 = |x: Point<2>| {
        Tensor1([
            1.0 + 2.0 * x.0[0] - 0.5 * x.0[1],
            -0.3 + 1.5 * x.0[1] + 0.7 * x.0[0],
        ])
    };
    let nd1 = FeNedelec::<2>::with_order(1).unwrap();
    let rt1 = FeRaviartThomas::<2>::with_order(1).unwrap();
    for fe in [&nd1 as &dyn FiniteElement<2>, &rt1] {
        let projector = Projector::new(fe, &quad2);
        let (coeffs, residual) = projector.project(field2);
        assert!(
            residual < 1e-12,
            "linear field not in the space: {residual}"
        );
        for xi in [Point([0.13, 0.27]), Point([0.5, 0.5]), Point([0.91, 0.06])] {
            let mut approx = Tensor1::zero();
            for (i, &c) in coeffs.iter().enumerate() {
                approx = approx.add(vector_value(fe, i, xi).scale(c));
            }
            let exact = field2(xi);
            for d in 0..2 {
                assert_close(approx.0[d], exact.0[d], 1e-10);
            }
        }
    }

    let quad3 = Quadrature::<3>::gauss_legendre(4).unwrap();
    let field3 = |x: Point<3>| {
        Tensor1([
            1.0 + 0.5 * x.0[0] - 2.0 * x.0[1] + x.0[2],
            -0.3 + 1.5 * x.0[1] + 0.7 * x.0[0],
            0.2 - x.0[2] + 0.4 * x.0[1],
        ])
    };
    let nd3 = FeNedelec::<3>::with_order(1).unwrap();
    let rt3 = FeRaviartThomas::<3>::with_order(1).unwrap();
    for fe in [&nd3 as &dyn FiniteElement<3>, &rt3] {
        let projector = Projector::new(fe, &quad3);
        let (coeffs, residual) = projector.project(field3);
        assert!(
            residual < 1e-12,
            "linear field not in the space: {residual}"
        );
        let xi = Point([0.37, 0.11, 0.83]);
        let mut approx = Tensor1::zero();
        for (i, &c) in coeffs.iter().enumerate() {
            approx = approx.add(vector_value(fe, i, xi).scale(c));
        }
        let exact = field3(xi);
        for d in 0..3 {
            assert_close(approx.0[d], exact.0[d], 1e-10);
        }
    }
}

// ---------------------------------------------------------------------------
// Continuity across two cells
// ---------------------------------------------------------------------------

/// Axis-aligned unit cell `[x0, x0 + 1] x [0, 1]^(DIM - 1)` in the canonical
/// local vertex order of the grid module.
fn box_cell<const DIM: usize>(x0: f64) -> CellGeometry<DIM, DIM> {
    let mut vertices = Vec::new();
    for local in 0..(1usize << DIM) {
        let upper = local_vertex_upper::<DIM>(local);
        let mut coords = [0.0; DIM];
        for d in 0..DIM {
            coords[d] = if upper[d] { 1.0 } else { 0.0 };
        }
        coords[0] += x0;
        vertices.push(Point(coords));
    }
    CellGeometry {
        cell_index: 0,
        vertex_ids: (0..(1usize << DIM)).collect(),
        vertices,
    }
}

/// Quadrature rule whose points lie on the interface `x_0 = side`.
fn interface_quadrature<const DIM: usize>(side: f64) -> Quadrature<DIM> {
    let rule = dealii_rust_v2::base::gauss_legendre_1d(2).unwrap();
    let n = rule.len();
    let mut points = Vec::new();
    for linear in 0..n.pow((DIM - 1) as u32) {
        let mut coords = [0.5; DIM];
        coords[0] = side;
        let mut rem = linear;
        for coord in coords.iter_mut().skip(1) {
            *coord = rule[rem % n].point;
            rem /= n;
        }
        points.push(Point(coords));
    }
    let weights = vec![1.0; points.len()];
    Quadrature::new(points, weights).unwrap()
}

/// Check the tangential (`H(curl)`) or normal (`H(div)`) trace continuity of
/// `fe` across the shared face of two adjacent cells.
fn check_trace_continuity<const DIM: usize>(fe: &dyn FiniteElement<DIM>, covariant: bool) {
    let map = MappingQ1::<DIM>::new();
    let cell_a = box_cell::<DIM>(0.0);
    let cell_b = box_cell::<DIM>(1.0);
    let quad_a = interface_quadrature::<DIM>(1.0);
    let quad_b = interface_quadrature::<DIM>(0.0);
    let mut fv_a = FEValues::new(&map, fe, &quad_a, UpdateFlags::VALUES).unwrap();
    let mut fv_b = FEValues::new(&map, fe, &quad_b, UpdateFlags::VALUES).unwrap();
    fv_a.reinit(&cell_a).unwrap();
    fv_b.reinit(&cell_b).unwrap();

    let n = fe.n_dofs_per_cell();
    let coeff_a: Vec<f64> = (0..n)
        .map(|i| 0.25 + ((7 * i + 3) % 13) as f64 / 13.0)
        .collect();

    // Match local DoFs across the two cells by their physical support point.
    // The two cells share the interface x_0 = 1 and use the same global
    // parameterization on it, so matched DoFs carry the same coefficient.
    let mut coeff_b = vec![0.0; n];
    for i in 0..n {
        let p = map
            .transform_unit_to_real(&cell_a, fe.support_points()[i])
            .unwrap();
        let mut hits = 0;
        for j in 0..n {
            let q = map
                .transform_unit_to_real(&cell_b, fe.support_points()[j])
                .unwrap();
            if p.distance_to(q) < 1e-12 {
                coeff_b[j] = coeff_a[i];
                hits += 1;
            }
        }
        assert!(hits <= 1, "ambiguous support point matching");
        if (p.0[0] - 1.0).abs() < 1e-12 {
            assert_eq!(
                hits, 1,
                "interface DoF {i} was not matched on the neighbour"
            );
        }
    }

    // H(curl): all tangential components (the interface normal is axis 0).
    // H(div): the normal component only.
    let components: Vec<usize> = if covariant {
        (1..DIM).collect()
    } else {
        vec![0]
    };
    for q in 0..fv_a.n_quadrature_points() {
        for &c in &components {
            let mut sum_a = 0.0;
            let mut sum_b = 0.0;
            for i in 0..n {
                sum_a += coeff_a[i] * fv_a.shape_value_component(i, c, q);
                sum_b += coeff_b[i] * fv_b.shape_value_component(i, c, q);
            }
            assert_close(sum_a, sum_b, 1e-12);
        }
    }
}

#[test]
fn nedelec_tangential_trace_is_continuous() {
    check_trace_continuity(&FeNedelec::<2>::with_order(1).unwrap(), true);
    check_trace_continuity(&FeNedelec::<3>::with_order(1).unwrap(), true);
}

#[test]
fn raviart_thomas_normal_trace_is_continuous() {
    check_trace_continuity(&FeRaviartThomas::<2>::with_order(1).unwrap(), false);
    check_trace_continuity(&FeRaviartThomas::<3>::with_order(1).unwrap(), false);
}

// ---------------------------------------------------------------------------
// Mapped evaluation and gradients
// ---------------------------------------------------------------------------

/// Affine parallelogram with `J = [[2, 1], [0, 2]]` and `det J = 4`.
fn affine_quad_2d() -> CellGeometry<2, 2> {
    let j = [[2.0, 1.0], [0.0, 2.0]];
    let mut vertices = Vec::new();
    for local in 0..4usize {
        let upper = local_vertex_upper::<2>(local);
        let mut reference = [0.0; 2];
        for (d, coord) in reference.iter_mut().enumerate() {
            *coord = if upper[d] { 1.0 } else { 0.0 };
        }
        let mut physical = [0.0; 2];
        for r in 0..2 {
            for c in 0..2 {
                physical[r] += j[r][c] * reference[c];
            }
        }
        vertices.push(Point(physical));
    }
    CellGeometry {
        cell_index: 0,
        vertex_ids: (0..4).collect(),
        vertices,
    }
}

/// Affine hexahedron with `J = [[2, 0.5, 0], [0, 1.5, 0.5], [0, 0, 1]]`.
fn affine_hex_3d() -> CellGeometry<3, 3> {
    let j = [[2.0, 0.5, 0.0], [0.0, 1.5, 0.5], [0.0, 0.0, 1.0]];
    let mut vertices = Vec::new();
    for local in 0..8usize {
        let upper = local_vertex_upper::<3>(local);
        let mut coords = [0.0; 3];
        for (d, coord) in coords.iter_mut().enumerate() {
            *coord = if upper[d] { 1.0 } else { 0.0 };
        }
        let mut physical = [0.0; 3];
        for r in 0..3 {
            for c in 0..3 {
                physical[r] += j[r][c] * coords[c];
            }
        }
        vertices.push(Point(physical));
    }
    CellGeometry {
        cell_index: 0,
        vertex_ids: (0..8).collect(),
        vertices,
    }
}

/// Compare `FEValues` against the direct Piola push-forward of the reference
/// shape functions on an affine cell.
fn check_mapped_evaluation<const DIM: usize>(
    fe: &dyn FiniteElement<DIM>,
    cell: CellGeometry<DIM, DIM>,
) {
    let map = MappingQ1::<DIM>::new();
    let quad = Quadrature::<DIM>::gauss_legendre(2).unwrap();
    let mut fv = FEValues::new(&map, fe, &quad, UpdateFlags::ALL).unwrap();
    fv.reinit(&cell).unwrap();
    let covariant = fe.mapping_kind() == MappingKind::PiolaCovariant;

    for (q, xi) in quad.points().iter().enumerate() {
        let (det, inv) = map.jacobian_det_and_inv(&cell, *xi).unwrap();
        let jac = map
            .jacobian(&cell, *xi)
            .unwrap()
            .to_square_as::<DIM>()
            .unwrap();
        for i in 0..fe.n_dofs_per_cell() {
            let d = fe.component_of_dof(i);
            let hat = fe.shape_value(i, d, *xi);
            let hat_grad = fe.shape_grad(i, d, *xi);
            for c in 0..DIM {
                let expected_value = if covariant {
                    inv.0[d][c] * hat
                } else {
                    jac.0[c][d] * hat / det
                };
                assert_close(fv.shape_value_component(i, c, q), expected_value, 1e-12);
                for k in 0..DIM {
                    let mut expected_grad = 0.0;
                    for s in 0..DIM {
                        let g = hat_grad.0[s];
                        expected_grad += if covariant {
                            inv.0[d][c] * g * inv.0[s][k]
                        } else {
                            jac.0[c][d] * g * inv.0[s][k] / det
                        };
                    }
                    assert_close(fv.shape_grad_component(i, c, q).0[k], expected_grad, 1e-11);
                }
            }
        }
    }
}

#[test]
fn fe_values_matches_direct_piola_evaluation() {
    check_mapped_evaluation(&FeNedelec::<2>::with_order(1).unwrap(), affine_quad_2d());
    check_mapped_evaluation(
        &FeRaviartThomas::<2>::with_order(1).unwrap(),
        affine_quad_2d(),
    );
    check_mapped_evaluation(&FeNedelec::<3>::with_order(1).unwrap(), affine_hex_3d());
    check_mapped_evaluation(
        &FeRaviartThomas::<3>::with_order(1).unwrap(),
        affine_hex_3d(),
    );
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

#[test]
fn higher_order_gradients_match_finite_differences() {
    let xi2 = Point([0.31, 0.77]);
    assert_grad_matches_fd(&FeNedelec::<2>::with_order(1).unwrap(), xi2);
    assert_grad_matches_fd(&FeRaviartThomas::<2>::with_order(1).unwrap(), xi2);
    let xi3 = Point([0.31, 0.77, 0.12]);
    assert_grad_matches_fd(&FeNedelec::<3>::with_order(1).unwrap(), xi3);
    assert_grad_matches_fd(&FeRaviartThomas::<3>::with_order(1).unwrap(), xi3);
}

// ---------------------------------------------------------------------------
// Error paths
// ---------------------------------------------------------------------------

#[test]
fn higher_order_error_paths() {
    // Unsupported order: the hierarchical family stops at ND2 / RT2.
    assert!(FeNedelec::<2>::with_order(3).is_err());
    assert!(FeRaviartThomas::<2>::with_order(3).is_err());
    // Higher order is only implemented in 2D and 3D.
    assert!(FeNedelec::<4>::with_order(1).is_err());
    assert!(FeRaviartThomas::<4>::with_order(1).is_err());
    // The elements require DIM >= 2.
    assert!(FeNedelec::<1>::with_order(0).is_err());
    assert!(FeRaviartThomas::<1>::with_order(0).is_err());

    // Wrong family: the markers and the runtime classification agree.
    let nd = FeNedelec::<3>::with_order(1).unwrap();
    let rt = FeRaviartThomas::<3>::with_order(1).unwrap();
    assert!(nd.is_hcurl_conforming());
    assert!(rt.is_hdiv_conforming());
    assert_eq!(element_family(&nd), ElementFamily::Hcurl);
    assert_eq!(element_family(&rt), ElementFamily::Hdiv);
}

#[test]
#[should_panic(expected = "vector component range")]
fn wrong_extractor_out_of_bounds_panics() {
    let map = MappingQ1::<2>::new();
    let fe = FeNedelec::<2>::with_order(1).unwrap();
    let quad = Quadrature::<2>::gauss_legendre(2).unwrap();
    let fv = FEValues::new(&map, &fe, &quad, UpdateFlags::VALUES).unwrap();
    // The element has two components, so a vector view at component 1 would
    // need components 1..3.
    let _ = fv.vector(1);
}

#[test]
fn degenerate_cell_reinit_is_rejected() {
    let cell = CellGeometry {
        cell_index: 0,
        vertex_ids: vec![0, 1, 2, 3],
        vertices: vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([2.0, 0.0]),
            Point([1.0, 0.0]),
        ],
    };
    let map = MappingQ1::<2>::new();
    let fe = FeNedelec::<2>::with_order(1).unwrap();
    let quad = Quadrature::<2>::gauss_legendre(2).unwrap();
    let mut fv = FEValues::new(&map, &fe, &quad, UpdateFlags::ALL).unwrap();
    assert!(fv.reinit(&cell).is_err());
}
