//! Simplex finite elements (`P_1`, `P_2` Lagrange) on the reference triangle
//! and tetrahedron: topology counts, nodal property, partition of unity,
//! gradient sums, exact reproduction of linear and quadratic polynomials,
//! support-point placement, and error paths.
//!
//! No simplex triangulation exists in the grid layer yet, so every test
//! evaluates the element directly on reference coordinates of the unit
//! simplex `{xi in [0, 1]^DIM : sum xi <= 1}`. The reference simplex vertex
//! numbering is `v_0 = 0` and `v_i = e_i` (`i = 1..=DIM`), and edges are
//! numbered lexicographically by their vertex pair, as documented on
//! [`FeSimplex`].

use dealii_rust_v2::base::{Point, Tensor1};
use dealii_rust_v2::fe::{
    DofEntity, DofTopology, ElementFamily, FESystem, FeDgq, FeNedelec, FeQ, FeRaviartThomas,
    FeSimplex, FiniteElement, MappingKind, ReferenceCell, element_family,
};

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} != {b} (tol {tol})");
}

/// Count local DoFs by owning entity kind: `(vertex, edge, face, cell)`.
fn entity_counts<const DIM: usize>(fe: &FeSimplex<DIM>) -> (usize, usize, usize, usize) {
    let mut counts = (0, 0, 0, 0);
    for i in 0..fe.n_dofs_per_cell() {
        match fe.dof_entity(i) {
            DofEntity::Vertex(_) => counts.0 += 1,
            DofEntity::Edge(..) => counts.1 += 1,
            DofEntity::Face(..) => counts.2 += 1,
            DofEntity::Cell(_) => counts.3 += 1,
        }
    }
    counts
}

/// `N_i(node_j) == delta_ij` for every pair of support points.
fn check_nodal<const DIM: usize>(fe: &FeSimplex<DIM>) {
    let nodes = fe.support_points().to_vec();
    for i in 0..nodes.len() {
        for (j, &other) in nodes.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            let got = fe.shape_value(i, 0, other);
            assert_close(got, expected, 1e-13, "nodal property");
        }
    }
}

/// `sum_i N_i = 1` and `sum_i grad N_i = 0` at every sample point.
fn check_partition_of_unity<const DIM: usize>(fe: &FeSimplex<DIM>, samples: &[Point<DIM>]) {
    for &xi in samples {
        let mut value = 0.0;
        let mut grad = Tensor1::<DIM>::zero();
        for i in 0..fe.n_dofs_per_cell() {
            value += fe.shape_value(i, 0, xi);
            grad = grad.add(fe.shape_grad(i, 0, xi));
        }
        assert_close(value, 1.0, 1e-12, "partition of unity");
        for d in 0..DIM {
            assert_close(grad.0[d], 0.0, 1e-12, "gradient sum");
        }
    }
}

/// Interpolate `poly` at the support points and verify that the interpolant
/// reproduces `poly` (and its gradient) at every sample point.
fn check_polynomial_reproduction<const DIM: usize>(
    fe: &FeSimplex<DIM>,
    poly: impl Fn(Point<DIM>) -> f64,
    poly_grad: impl Fn(Point<DIM>) -> Tensor1<DIM>,
    samples: &[Point<DIM>],
) {
    let coeffs: Vec<f64> = fe.support_points().iter().map(|&p| poly(p)).collect();
    for &xi in samples {
        let mut value = 0.0;
        let mut grad = Tensor1::<DIM>::zero();
        for (i, &c) in coeffs.iter().enumerate() {
            value += c * fe.shape_value(i, 0, xi);
            grad = grad.add(fe.shape_grad(i, 0, xi).scale(c));
        }
        assert_close(value, poly(xi), 1e-11, "polynomial reproduction");
        let exact = poly_grad(xi);
        for d in 0..DIM {
            assert_close(grad.0[d], exact.0[d], 1e-11, "gradient reproduction");
        }
    }
}

fn check_grad_matches_fd<const DIM: usize>(fe: &FeSimplex<DIM>, xi: Point<DIM>) {
    let h = 1e-7;
    for i in 0..fe.n_dofs_per_cell() {
        let g = fe.shape_grad(i, 0, xi);
        for d in 0..DIM {
            let mut plus = xi.0;
            let mut minus = xi.0;
            plus[d] += h;
            minus[d] -= h;
            let fd = (fe.shape_value(i, 0, Point(plus)) - fe.shape_value(i, 0, Point(minus)))
                / (2.0 * h);
            assert!(
                (g.0[d] - fd).abs() < 1e-6,
                "gradient mismatch dof {i} axis {d}: analytic {} vs finite difference {fd}",
                g.0[d]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Reference-cell distinction
// ---------------------------------------------------------------------------

#[test]
fn reference_cell_counts_distinguish_hypercube_and_simplex() {
    let hyper = ReferenceCell::Hypercube;
    let simplex = ReferenceCell::Simplex;
    assert!(!hyper.is_simplex());
    assert!(simplex.is_simplex());

    assert_eq!(hyper.n_vertices(1), 2);
    assert_eq!(hyper.n_vertices(2), 4);
    assert_eq!(hyper.n_vertices(3), 8);
    assert_eq!(hyper.n_edges(1), 1);
    assert_eq!(hyper.n_edges(2), 4);
    assert_eq!(hyper.n_edges(3), 12);
    assert_eq!(hyper.n_faces(1), 0);
    assert_eq!(hyper.n_faces(2), 1);
    assert_eq!(hyper.n_faces(3), 6);

    assert_eq!(simplex.n_vertices(1), 2);
    assert_eq!(simplex.n_vertices(2), 3);
    assert_eq!(simplex.n_vertices(3), 4);
    assert_eq!(simplex.n_edges(1), 1);
    assert_eq!(simplex.n_edges(2), 3);
    assert_eq!(simplex.n_edges(3), 6);
    assert_eq!(simplex.n_faces(1), 0);
    assert_eq!(simplex.n_faces(2), 1);
    assert_eq!(simplex.n_faces(3), 4);
}

#[test]
fn elements_report_their_reference_cell() {
    assert_eq!(
        FeQ::<2>::new(1).unwrap().reference_cell(),
        ReferenceCell::Hypercube
    );
    assert_eq!(
        FeDgq::<2>::new(1).unwrap().reference_cell(),
        ReferenceCell::Hypercube
    );
    assert_eq!(
        FeNedelec::<2>::new().unwrap().reference_cell(),
        ReferenceCell::Hypercube
    );
    assert_eq!(
        FeRaviartThomas::<2>::new().unwrap().reference_cell(),
        ReferenceCell::Hypercube
    );
    assert_eq!(
        FESystem::<2>::vector_q(1).unwrap().reference_cell(),
        ReferenceCell::Hypercube
    );
    assert_eq!(
        FeSimplex::<2>::new(1).unwrap().reference_cell(),
        ReferenceCell::Simplex
    );
    assert_eq!(
        FeSimplex::<3>::new(2).unwrap().reference_cell(),
        ReferenceCell::Simplex
    );
}

// ---------------------------------------------------------------------------
// Topology and entities
// ---------------------------------------------------------------------------

#[test]
fn p1_triangle_topology_and_entities() {
    let fe = FeSimplex::<2>::new(1).unwrap();
    assert_eq!(fe.degree(), 1);
    assert_eq!(fe.n_dofs_per_cell(), 3);
    assert_eq!(fe.n_components(), 1);
    assert_eq!(fe.mapping_kind(), MappingKind::Lagrange);
    assert!(fe.is_continuous());
    assert_eq!(
        fe.topology(),
        DofTopology {
            per_vertex: 1,
            per_edge: 0,
            per_face: 0,
            per_cell: 0,
        }
    );
    assert_eq!(entity_counts(&fe), (3, 0, 0, 0));
    for i in 0..3 {
        assert_eq!(fe.dof_entity(i), DofEntity::Vertex(i));
    }
    assert_eq!(
        fe.support_points(),
        &[Point([0.0, 0.0]), Point([1.0, 0.0]), Point([0.0, 1.0])]
    );
}

#[test]
fn p2_triangle_topology_and_entities() {
    let fe = FeSimplex::<2>::new(2).unwrap();
    assert_eq!(fe.degree(), 2);
    assert_eq!(fe.n_dofs_per_cell(), 6);
    assert_eq!(
        fe.topology(),
        DofTopology {
            per_vertex: 1,
            per_edge: 1,
            per_face: 0,
            per_cell: 0,
        }
    );
    assert_eq!(entity_counts(&fe), (3, 3, 0, 0));
    // Edge numbering is lexicographic over vertex pairs (i < j).
    assert_eq!(fe.dof_entity(3), DofEntity::Edge(0, 0));
    assert_eq!(fe.dof_entity(4), DofEntity::Edge(1, 0));
    assert_eq!(fe.dof_entity(5), DofEntity::Edge(2, 0));
    assert_eq!(
        fe.support_points(),
        &[
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([0.5, 0.0]),
            Point([0.0, 0.5]),
            Point([0.5, 0.5]),
        ]
    );
}

#[test]
fn p1_tetrahedron_topology_and_entities() {
    let fe = FeSimplex::<3>::new(1).unwrap();
    assert_eq!(fe.n_dofs_per_cell(), 4);
    assert_eq!(entity_counts(&fe), (4, 0, 0, 0));
    assert_eq!(
        fe.support_points(),
        &[
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 0.0]),
            Point([0.0, 0.0, 1.0]),
        ]
    );
}

#[test]
fn p2_tetrahedron_topology_and_entities() {
    let fe = FeSimplex::<3>::new(2).unwrap();
    assert_eq!(fe.n_dofs_per_cell(), 10);
    assert_eq!(
        fe.topology(),
        DofTopology {
            per_vertex: 1,
            per_edge: 1,
            per_face: 0,
            per_cell: 0,
        }
    );
    assert_eq!(entity_counts(&fe), (4, 6, 0, 0));
    // Lexicographic edge order: (0,1) (0,2) (0,3) (1,2) (1,3) (2,3).
    for (k, &(a, b)) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        .iter()
        .enumerate()
    {
        assert_eq!(fe.dof_entity(4 + k), DofEntity::Edge(k, 0));
        let support = fe.support_points()[4 + k];
        // Vertex 0 is the origin and vertex j >= 1 is e_{j-1}, so the edge
        // midpoint is half the sum of the two vertex coordinates.
        let mut expected = [0.0; 3];
        if a > 0 {
            expected[a - 1] += 0.5;
        }
        if b > 0 {
            expected[b - 1] += 0.5;
        }
        for d in 0..3 {
            assert_close(support.0[d], expected[d], 0.0, "edge midpoint");
        }
    }
}

#[test]
fn simplex_topology_is_consistent_with_entity_counts() {
    let rc = ReferenceCell::Simplex;
    let p1_tri = FeSimplex::<2>::new(1).unwrap();
    let t = p1_tri.topology();
    assert_eq!(
        rc.n_vertices(2) * t.per_vertex + rc.n_edges(2) * t.per_edge + t.per_cell,
        p1_tri.n_dofs_per_cell()
    );

    let p2_tri = FeSimplex::<2>::new(2).unwrap();
    let t = p2_tri.topology();
    assert_eq!(
        rc.n_vertices(2) * t.per_vertex + rc.n_edges(2) * t.per_edge + t.per_cell,
        p2_tri.n_dofs_per_cell()
    );

    let p2_tet = FeSimplex::<3>::new(2).unwrap();
    let t = p2_tet.topology();
    assert_eq!(
        rc.n_vertices(3) * t.per_vertex
            + rc.n_edges(3) * t.per_edge
            + rc.n_faces(3) * t.per_face
            + t.per_cell,
        p2_tet.n_dofs_per_cell()
    );

    // Dimension-independent: a 4D simplex P2 has C(6,4) = 15 nodes.
    let p2_4d = FeSimplex::<4>::new(2).unwrap();
    assert_eq!(p2_4d.n_dofs_per_cell(), 15);
    assert_eq!(entity_counts(&p2_4d), (5, 10, 0, 0));
}

// ---------------------------------------------------------------------------
// Nodal property, partition of unity, gradient sums
// ---------------------------------------------------------------------------

#[test]
fn simplex_elements_are_nodal_and_partition_unity() {
    let tri_samples = [
        Point([0.1, 0.2]),
        Point([0.3, 0.3]),
        Point([0.05, 0.6]),
        Point([1.0 / 3.0, 1.0 / 3.0]),
        Point([0.45, 0.1]),
    ];
    let tet_samples = [
        Point([0.1, 0.2, 0.1]),
        Point([0.2, 0.1, 0.3]),
        Point([0.05, 0.05, 0.05]),
        Point([0.25, 0.25, 0.25]),
        Point([0.4, 0.1, 0.2]),
    ];

    for degree in 1..=2 {
        let tri = FeSimplex::<2>::new(degree).unwrap();
        check_nodal(&tri);
        check_partition_of_unity(&tri, &tri_samples);

        let tet = FeSimplex::<3>::new(degree).unwrap();
        check_nodal(&tet);
        check_partition_of_unity(&tet, &tet_samples);
    }
}

#[test]
fn simplex_support_points_lie_on_the_reference_cell() {
    for degree in 1..=2 {
        let tri = FeSimplex::<2>::new(degree).unwrap();
        for p in tri.support_points() {
            assert!(p.0.iter().all(|&c| (-1e-15..=1.0 + 1e-15).contains(&c)));
            assert!(p.0.iter().sum::<f64>() <= 1.0 + 1e-15);
        }
        let tet = FeSimplex::<3>::new(degree).unwrap();
        for p in tet.support_points() {
            assert!(p.0.iter().all(|&c| (-1e-15..=1.0 + 1e-15).contains(&c)));
            assert!(p.0.iter().sum::<f64>() <= 1.0 + 1e-15);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact polynomial reproduction
// ---------------------------------------------------------------------------

#[test]
fn p1_reproduces_linear_polynomials() {
    let tri_samples = [Point([0.1, 0.2]), Point([0.6, 0.1]), Point([0.2, 0.7])];
    let tetra_samples = [
        Point([0.1, 0.2, 0.1]),
        Point([0.5, 0.1, 0.2]),
        Point([0.1, 0.1, 0.6]),
    ];

    let tri = FeSimplex::<2>::new(1).unwrap();
    check_polynomial_reproduction(
        &tri,
        |p: Point<2>| 2.0 + 3.0 * p.0[0] - p.0[1],
        |_: Point<2>| Tensor1([3.0, -1.0]),
        &tri_samples,
    );

    let tet = FeSimplex::<3>::new(1).unwrap();
    check_polynomial_reproduction(
        &tet,
        |p: Point<3>| 1.0 - p.0[0] + 2.0 * p.0[1] + 0.5 * p.0[2],
        |_: Point<3>| Tensor1([-1.0, 2.0, 0.5]),
        &tetra_samples,
    );
}

#[test]
fn p2_reproduces_quadratic_polynomials() {
    let tri_samples = [
        Point([0.1, 0.2]),
        Point([0.6, 0.1]),
        Point([0.2, 0.7]),
        Point([1.0 / 3.0, 1.0 / 3.0]),
    ];
    let tetra_samples = [
        Point([0.1, 0.2, 0.1]),
        Point([0.5, 0.1, 0.2]),
        Point([0.1, 0.1, 0.6]),
        Point([0.2, 0.2, 0.2]),
    ];

    let tri = FeSimplex::<2>::new(2).unwrap();
    check_polynomial_reproduction(
        &tri,
        |p: Point<2>| {
            1.0 + 2.0 * p.0[0] - 3.0 * p.0[1] + 0.5 * p.0[0] * p.0[0] + p.0[0] * p.0[1]
                - 2.0 * p.0[1] * p.0[1]
        },
        |p: Point<2>| Tensor1([2.0 + p.0[0] + p.0[1], -3.0 + p.0[0] - 4.0 * p.0[1]]),
        &tri_samples,
    );

    let tet = FeSimplex::<3>::new(2).unwrap();
    check_polynomial_reproduction(
        &tet,
        |p: Point<3>| {
            2.0 + p.0[0] - 2.0 * p.0[1] + p.0[2] + p.0[0] * p.0[0] - p.0[0] * p.0[1]
                + 0.5 * p.0[1] * p.0[2]
                + 3.0 * p.0[2] * p.0[2]
                - 0.7 * p.0[0] * p.0[2]
        },
        |p: Point<3>| {
            Tensor1([
                1.0 + 2.0 * p.0[0] - p.0[1] - 0.7 * p.0[2],
                -2.0 - p.0[0] + 0.5 * p.0[2],
                1.0 + 0.5 * p.0[1] + 6.0 * p.0[2] - 0.7 * p.0[0],
            ])
        },
        &tetra_samples,
    );
}

#[test]
fn simplex_gradients_match_finite_differences() {
    check_grad_matches_fd(&FeSimplex::<2>::new(1).unwrap(), Point([0.23, 0.41]));
    check_grad_matches_fd(&FeSimplex::<2>::new(2).unwrap(), Point([0.23, 0.41]));
    check_grad_matches_fd(&FeSimplex::<3>::new(1).unwrap(), Point([0.13, 0.31, 0.21]));
    check_grad_matches_fd(&FeSimplex::<3>::new(2).unwrap(), Point([0.13, 0.31, 0.21]));
}

// ---------------------------------------------------------------------------
// Metadata and error paths
// ---------------------------------------------------------------------------

#[test]
fn simplex_dof_metadata_and_wrong_components() {
    let xi = Point([0.2, 0.3]);
    let fe = FeSimplex::<2>::new(2).unwrap();
    for i in 0..fe.n_dofs_per_cell() {
        assert_eq!(fe.component_of_dof(i), 0);
        assert_eq!(fe.dof_mapping_kind(i), MappingKind::Lagrange);
        assert_eq!(fe.dof_component_count(i), 1);
        assert_eq!(fe.dof_component_offset(i), 0);
        assert!(fe.is_dof_continuous(i));
        assert_eq!(fe.shape_value(i, 1, xi), 0.0);
        assert_eq!(fe.shape_grad(i, 1, xi), Tensor1::zero());
    }
    // A scalar Lagrange element is neither an H(curl) nor an H(div) family.
    assert_eq!(element_family(&fe), ElementFamily::Other);
}

#[test]
fn simplex_error_paths() {
    // The simplex must have positive dimension.
    assert!(FeSimplex::<0>::new(1).is_err());
    // P0 and P3 are outside the implemented family.
    assert!(FeSimplex::<2>::new(0).is_err());
    assert!(FeSimplex::<2>::new(3).is_err());
    assert!(FeSimplex::<3>::new(usize::MAX).is_err());
    // Every other dimension is supported by the closed-form construction.
    assert!(FeSimplex::<1>::new(2).is_ok());
    assert!(FeSimplex::<4>::new(1).is_ok());
}

#[test]
#[should_panic(expected = "out of range")]
fn simplex_dof_index_out_of_range_panics() {
    let fe = FeSimplex::<2>::new(1).unwrap();
    let _ = fe.shape_value(3, 0, Point([0.5, 0.5]));
}

#[test]
fn simplex_works_with_f32_scalars() {
    use dealii_rust_v2::base::Scalar;
    let fe = FeSimplex::<2, f32>::new(2).unwrap();
    let xi = Point::<2, f32>([f32::from_f64(0.2), f32::from_f64(0.3)]);
    let mut sum = 0.0f32;
    for i in 0..fe.n_dofs_per_cell() {
        sum += fe.shape_value(i, 0, xi);
    }
    assert!((sum - 1.0).abs() < 1e-5, "f32 partition of unity: {sum}");
}
