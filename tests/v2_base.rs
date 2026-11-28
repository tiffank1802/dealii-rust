use dealii_rust::base::{Point2, Point3};
use dealii_rust::v2::base::{Point, Quadrature, SymmetricTensor2, Tensor1, Tensor2};

fn assert_near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

fn assert_tensor2_near<const DIM: usize>(a: &Tensor2<DIM>, b: &Tensor2<DIM>, tol: f64) {
    for i in 0..DIM {
        for j in 0..DIM {
            assert_near(a.0[i][j], b.0[i][j], tol);
        }
    }
}

fn check_tensor_algebra<const DIM: usize>(a: Tensor2<DIM>, b: Tensor2<DIM>) {
    let eye = Tensor2::<DIM>::identity();
    let a_inv = a.inverse().expect("A should be invertible");
    let a_inv_t = a.inverse_transpose().expect("A should be invertible");

    assert_tensor2_near(&a.matmul(&a_inv), &eye, 1e-13);
    assert_tensor2_near(&a_inv.matmul(&a), &eye, 1e-13);
    assert_tensor2_near(&a_inv.transpose(), &a_inv_t, 1e-14);
    assert_tensor2_near(&a.transpose().matmul(&a_inv_t), &eye, 1e-13);

    let det_ab = a.matmul(&b).determinant();
    let det_a_det_b = a.determinant() * b.determinant();
    assert_near(det_ab, det_a_det_b, 1e-12);
    assert_near(a_inv.determinant(), 1.0 / a.determinant(), 1e-12);

    let sym_a = a.symmetrize();
    let sym_b = b.symmetrize();
    let expected_sym_part = a.add(&a.transpose()).scale(0.5);
    assert_tensor2_near(&sym_a.as_tensor2(), &expected_sym_part, 1e-14);

    for i in 0..DIM {
        for j in 0..DIM {
            assert_near(sym_a.0[i][j], sym_a.0[j][i], 1e-15);
        }
    }

    assert_near(sym_a.trace(), a.trace(), 1e-14);
    assert_near(
        sym_a.double_contract(&sym_b),
        sym_a.as_tensor2().double_contract(&b),
        1e-13,
    );
    assert_near(
        a.double_contract(&b),
        a.transpose().matmul(&b).trace(),
        1e-13,
    );

    let sym_combo = sym_a.add(&sym_b.scale(2.5));
    let expected_combo = sym_a.as_tensor2().add(&sym_b.as_tensor2().scale(2.5));
    assert_tensor2_near(&sym_combo.as_tensor2(), &expected_combo, 1e-14);
    assert_near(
        SymmetricTensor2::<DIM>::identity().trace(),
        DIM as f64,
        1e-15,
    );
}

fn check_singular_rejected<const DIM: usize>(singular: Tensor2<DIM>) {
    assert!(singular.inverse().is_err());
    assert!(singular.inverse_transpose().is_err());
}

#[test]
fn tensor_algebra_and_inverses_match_identities_in_1d_2d_3d() {
    // 1D
    let a1 = Tensor2([[2.5]]);
    let b1 = Tensor2([[-1.25]]);
    check_tensor_algebra(a1, b1);
    check_singular_rejected(Tensor2::<1>::zero());
    check_singular_rejected(Tensor2([[1e-16]]));
    check_singular_rejected(Tensor2([[f64::NAN]]));

    let u1 = Tensor1::new([3.0]);
    let v1 = Tensor1::new([-4.0]);
    assert_near(u1.dot(v1), -12.0, 1e-14);
    assert_near(u1.norm(), 3.0, 1e-14);
    assert_tensor2_near(&u1.outer_product(v1), &Tensor2([[-12.0]]), 1e-14);

    // 2D
    let a2 = Tensor2([[2.0, 1.0], [0.5, 3.0]]);
    let b2 = Tensor2([[1.5, -0.5], [2.0, 4.0]]);
    check_tensor_algebra(a2, b2);
    check_singular_rejected(Tensor2::<2>::zero());
    check_singular_rejected(Tensor2::from_columns([
        Tensor1::new([1.0, 2.0]),
        Tensor1::new([2.0, 4.0]),
    ]));
    check_singular_rejected(Tensor2([[1.0, f64::INFINITY], [0.0, 1.0]]));

    let c0_2 = Tensor1::new([1.0, 2.0]);
    let c1_2 = Tensor1::new([-3.0, 4.0]);
    let m2 = Tensor2::from_columns([c0_2, c1_2]);
    let e0_2 = Tensor1::new([1.0, 0.0]);
    let e1_2 = Tensor1::new([0.0, 1.0]);
    assert_near(m2.matvec(e0_2).0[0], c0_2.0[0], 1e-15);
    assert_near(m2.matvec(e0_2).0[1], c0_2.0[1], 1e-15);
    assert_near(m2.matvec(e1_2).0[0], c1_2.0[0], 1e-15);
    assert_near(m2.matvec(e1_2).0[1], c1_2.0[1], 1e-15);
    assert_near(
        m2.matvec(c0_2).dot(c1_2),
        c0_2.dot(m2.matvec_transpose(c1_2)),
        1e-13,
    );

    // 3D
    let a3 = Tensor2([[3.0, 1.0, -0.5], [0.25, 2.5, 1.0], [-1.0, 0.5, 4.0]]);
    let b3 = Tensor2([[1.0, -2.0, 0.5], [0.5, 3.0, -1.0], [2.0, 0.25, 1.5]]);
    check_tensor_algebra(a3, b3);
    check_singular_rejected(Tensor2::<3>::zero());
    check_singular_rejected(Tensor2::from_columns([
        Tensor1::new([1.0, 0.0, 1.0]),
        Tensor1::new([0.0, 1.0, 0.0]),
        Tensor1::new([2.0, 3.0, 2.0]),
    ]));
    check_singular_rejected(Tensor2([
        [1.0, 0.0, 0.0],
        [0.0, f64::NAN, 0.0],
        [0.0, 0.0, 1.0],
    ]));

    // Tensor1 operators
    let t1 = Tensor1::new([1.0, -2.0, 3.0]);
    let t2 = Tensor1::new([4.0, 5.0, -6.0]);
    assert_eq!(t1 + t2, Tensor1::new([5.0, 3.0, -3.0]));
    assert_eq!(t1 - t2, Tensor1::new([-3.0, -7.0, 9.0]));
    assert_eq!(t1 * 2.0, Tensor1::new([2.0, -4.0, 6.0]));
    assert_eq!(2.0 * t1, Tensor1::new([2.0, -4.0, 6.0]));
    assert_eq!(-t1, Tensor1::new([-1.0, 2.0, -3.0]));
    assert_near(t1.outer_product(t2).trace(), t1.dot(t2), 1e-14);
}

fn check_quadrature_monomials<const DIM: usize>(quad: &Quadrature<DIM>, max_deg_per_axis: usize) {
    assert!(!quad.is_empty());
    assert_eq!(quad.len(), quad.points().len());
    assert_eq!(quad.len(), quad.weights().len());

    let base = max_deg_per_axis + 1;
    let total_monomials = base.pow(DIM as u32);
    for linear in 0..total_monomials {
        let mut exps = [0usize; DIM];
        let mut rem = linear;
        let mut exact = 1.0;
        for exp in &mut exps {
            let k = rem % base;
            rem /= base;
            *exp = k;
            exact /= (k + 1) as f64;
        }
        let mut approx = 0.0;
        for q in 0..quad.len() {
            let p = quad.point(q);
            let mut val = 1.0;
            for d in 0..DIM {
                val *= p.coords()[d].powi(exps[d] as i32);
            }
            approx += quad.weight(q) * val;
        }
        assert_near(approx, exact, 1e-13);
    }
}

fn check_quadrature_suite<const DIM: usize>() {
    assert!(Quadrature::<DIM>::gauss_legendre(0).is_err());
    assert!(Quadrature::<DIM>::gauss_lobatto(0).is_err());
    assert!(Quadrature::<DIM>::gauss_lobatto(1).is_err());

    for n in 1..=4 {
        let gl = Quadrature::<DIM>::gauss_legendre(n).expect("valid Gauss-Legendre rule");
        assert_eq!(gl.len(), n.pow(DIM as u32));
        check_quadrature_monomials(&gl, 2 * n - 1);
    }

    for n in 2..=5 {
        let gll = Quadrature::<DIM>::gauss_lobatto(n).expect("valid Gauss-Lobatto rule");
        assert_eq!(gll.len(), n.pow(DIM as u32));
        check_quadrature_monomials(&gll, 2 * n - 3);
    }
}

#[test]
fn tensor_product_quadrature_integrates_monomials_exactly_in_1d_2d_3d() {
    check_quadrature_suite::<1>();
    check_quadrature_suite::<2>();
    check_quadrature_suite::<3>();

    assert!(Quadrature::<2>::new(vec![], vec![]).is_err());
    assert!(Quadrature::<2>::new(vec![Point::origin()], vec![0.5, 0.5]).is_err());
    assert!(Quadrature::<2>::new(vec![Point::origin()], vec![f64::NAN]).is_err());
    assert!(Quadrature::<2>::new(vec![Point([f64::INFINITY, 0.0])], vec![1.0]).is_err());
}

#[test]
fn point_conversions_and_validation() {
    // Round-trip 2D
    let p2 = Point2::new(1.25, -3.5).unwrap();
    let v2 = Point::<2>::from(p2);
    assert_eq!(v2.coords(), &[1.25, -3.5]);
    let p2_back = Point2::try_from(v2).unwrap();
    assert_eq!(p2_back, p2);

    // Round-trip 3D
    let p3 = Point3::new(0.5, -1.5, 2.75).unwrap();
    let v3 = Point::<3>::from(p3);
    assert_eq!(v3.coords(), &[0.5, -1.5, 2.75]);
    let p3_back = Point3::try_from(v3).unwrap();
    assert_eq!(p3_back, p3);

    // Non-finite rejection in Point::new and TryFrom
    assert!(Point::new([f64::NAN]).is_err());
    assert!(Point::new([f64::INFINITY]).is_err());
    assert!(Point::new([1.0, f64::NEG_INFINITY]).is_err());
    assert!(Point::new([1.0, 2.0, f64::NAN]).is_err());
    assert!(Point2::try_from(Point([f64::NAN, 0.0])).is_err());
    assert!(Point2::try_from(Point([0.0, f64::INFINITY])).is_err());
    assert!(Point3::try_from(Point([0.0, f64::NEG_INFINITY, 1.0])).is_err());

    // Geometry operations across 1D, 2D, 3D
    let o1 = Point::<1>::origin();
    let a1 = Point::new([3.0]).unwrap();
    assert_near(o1.distance_to(a1), 3.0, 1e-15);
    assert_eq!(o1.add_tensor(a1.sub_point(o1)), a1);

    let a2 = Point::new([1.0, 2.0]).unwrap();
    let b2 = Point::new([4.0, 6.0]).unwrap();
    assert_near(a2.distance_to(b2), 5.0, 1e-14);
    assert_eq!(a2.add_tensor(b2.sub_point(a2)), b2);

    let a3 = Point::new([1.0, -1.0, 2.0]).unwrap();
    let b3 = Point::new([3.0, 1.0, 3.0]).unwrap();
    assert_near(a3.distance_to(b3), 3.0, 1e-14);
    assert_eq!(a3.add_tensor(b3.sub_point(a3)), b3);
}
