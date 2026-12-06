//! `DoFHandler` distribution on simplex meshes: P1 vertex DoFs, P2 edge DoFs,
//! shared-entity continuity, boundary DoF detection, and error paths for
//! hypercube/simplex mismatches.

use std::collections::BTreeMap;

use dealii_rust_v2::base::Point;
use dealii_rust_v2::dofs::DoFHandler;
use dealii_rust_v2::fe::{FeQ, FeSimplex};
use dealii_rust_v2::grid::{SimplexTriangulation, TetrahedronMesh, TriangleMesh};
use dealii_rust_v2::mapping::{MappingQ1, MappingSimplex};

fn unit_square() -> TriangleMesh {
    SimplexTriangulation::<2, 2, f64>::new(
        vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
        ],
        vec![vec![0, 1, 2], vec![1, 3, 2]],
    )
    .unwrap()
}

/// Square with a center vertex and four triangles around it.
fn square_with_center() -> TriangleMesh {
    SimplexTriangulation::<2, 2, f64>::new(
        vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([1.0, 1.0]),
            Point([0.0, 1.0]),
            Point([0.5, 0.5]),
        ],
        vec![vec![0, 1, 4], vec![1, 2, 4], vec![2, 3, 4], vec![3, 0, 4]],
    )
    .unwrap()
}

fn two_tetrahedra() -> TetrahedronMesh {
    SimplexTriangulation::<3, 3, f64>::new(
        vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 0.0]),
            Point([0.0, 0.0, 1.0]),
            Point([0.5, 0.5, -1.0]),
        ],
        vec![vec![0, 1, 2, 3], vec![0, 1, 2, 4]],
    )
    .unwrap()
}

/// Number of cells each global DoF appears in.
fn dof_occurrences<const DIM: usize, const SPACEDIM: usize>(
    handler: &DoFHandler<DIM, SPACEDIM>,
) -> BTreeMap<usize, usize> {
    let mut counts = BTreeMap::new();
    for cell in 0..handler.n_cells() {
        for &dof in handler.cell_dofs(cell).unwrap() {
            *counts.entry(dof).or_insert(0) += 1;
        }
    }
    counts
}

#[test]
fn p1_triangle_dofs_are_shared_vertices() {
    let mesh = unit_square();
    let fe = FeSimplex::<2>::new(1).unwrap();
    let mapping = MappingSimplex::<2>::new();
    let handler = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    assert_eq!(handler.n_cells(), 2);
    assert_eq!(handler.dofs_per_cell(), 3);
    assert_eq!(handler.n_dofs(), 4);
    assert_eq!(handler.boundary_dofs().len(), 4);

    let first: std::collections::BTreeSet<usize> =
        handler.cell_dofs(0).unwrap().iter().copied().collect();
    let second: std::collections::BTreeSet<usize> =
        handler.cell_dofs(1).unwrap().iter().copied().collect();
    assert_eq!(first.intersection(&second).count(), 2);
    assert!(handler.cell_dofs(2).is_err());
    assert!(handler.cell_dof(0, 3).is_err());
    for dof in 0..handler.n_dofs() {
        assert_eq!(handler.dof_component(dof).unwrap(), 0);
        assert_eq!(handler.cell_dof_signs(0).unwrap().len(), 3);
    }
    assert!(handler.dof_component(handler.n_dofs()).is_err());
}

#[test]
fn p2_triangle_dofs_include_edge_midpoints() {
    let mesh = unit_square();
    let fe = FeSimplex::<2>::new(2).unwrap();
    let mapping = MappingSimplex::<2>::new();
    let handler = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    // 4 vertices plus 5 edges (4 boundary + 1 diagonal).
    assert_eq!(handler.dofs_per_cell(), 6);
    assert_eq!(handler.n_dofs(), 9);
    // 4 vertices plus the 4 boundary edge midpoints; the diagonal midpoint is
    // interior.
    assert_eq!(handler.boundary_dofs().len(), 8);

    for &dof in handler.boundary_dofs() {
        let point = handler.dof_support_points()[dof];
        let on_boundary = point.0[0].abs() < 1e-12
            || (point.0[0] - 1.0).abs() < 1e-12
            || point.0[1].abs() < 1e-12
            || (point.0[1] - 1.0).abs() < 1e-12;
        assert!(on_boundary, "boundary DoF {dof} at {point:?}");
    }

    // The diagonal midpoint is shared by both cells, boundary edge midpoints
    // occur once, vertices once or twice: 2 shared vertices + 1 diagonal
    // midpoint are counted twice.
    let occurrences = dof_occurrences(&handler);
    assert_eq!(occurrences.len(), 9);
    assert_eq!(occurrences.values().filter(|&&count| count == 2).count(), 3);
}

#[test]
fn p2_interior_vertex_and_edges_are_not_boundary_dofs() {
    let mesh = square_with_center();
    let fe = FeSimplex::<2>::new(2).unwrap();
    let mapping = MappingSimplex::<2>::new();
    let handler = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    // 5 vertices and 8 edges (4 boundary + 4 radial).
    assert_eq!(handler.n_dofs(), 13);
    // 4 boundary vertices and 4 boundary edge midpoints.
    assert_eq!(handler.boundary_dofs().len(), 8);

    for &dof in handler.boundary_dofs() {
        let point = handler.dof_support_points()[dof];
        let on_boundary = point.0[0].abs() < 1e-12
            || (point.0[0] - 1.0).abs() < 1e-12
            || point.0[1].abs() < 1e-12
            || (point.0[1] - 1.0).abs() < 1e-12;
        assert!(on_boundary, "boundary DoF {dof} at {point:?}");
    }

    let center = handler
        .dof_support_points()
        .iter()
        .position(|point| point.0 == [0.5, 0.5])
        .unwrap();
    assert!(!handler.boundary_dofs().contains(&center));
}

#[test]
fn p1_interior_vertex_is_not_a_boundary_dof() {
    let mesh = square_with_center();
    let fe = FeSimplex::<2>::new(1).unwrap();
    let mapping = MappingSimplex::<2>::new();
    let handler = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();
    assert_eq!(handler.n_dofs(), 5);
    assert_eq!(handler.boundary_dofs().len(), 4);

    let center = handler
        .dof_support_points()
        .iter()
        .position(|point| point.0 == [0.5, 0.5])
        .unwrap();
    assert!(!handler.boundary_dofs().contains(&center));
}

#[test]
fn p1_tetrahedron_dofs() {
    let mesh = TetrahedronMesh::<3, f64>::unit_simplex().unwrap();
    let fe = FeSimplex::<3>::new(1).unwrap();
    let mapping = MappingSimplex::<3>::new();
    let handler = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();
    assert_eq!(handler.dofs_per_cell(), 4);
    assert_eq!(handler.n_dofs(), 4);
    assert_eq!(handler.boundary_dofs().len(), 4);
}

#[test]
fn p2_tetrahedron_dofs_share_face_edges() {
    let mesh = two_tetrahedra();
    let fe = FeSimplex::<3>::new(2).unwrap();
    let mapping = MappingSimplex::<3>::new();
    let handler = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    // 5 vertices plus 6 + 6 - 3 shared face edges = 14.
    assert_eq!(handler.dofs_per_cell(), 10);
    assert_eq!(handler.n_dofs(), 14);
    // The union of two tetrahedra glued at a face is a closed solid: every P2
    // node of this mesh lies on its boundary surface.
    assert_eq!(handler.boundary_dofs().len(), 14);

    let occurrences = dof_occurrences(&handler);
    assert_eq!(occurrences.values().filter(|&&count| count == 2).count(), 6);
}

#[test]
fn dof_support_points_of_p2_triangle_are_vertices_and_midpoints() {
    let mesh = unit_square();
    let fe = FeSimplex::<2>::new(2).unwrap();
    let mapping = MappingSimplex::<2>::new();
    let handler = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    let mut expected = vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [0.5, 0.0],
        [0.0, 0.5],
        [0.5, 0.5],
        [1.0, 0.5],
        [0.5, 1.0],
    ];
    let mut actual: Vec<[f64; 2]> = handler
        .dof_support_points()
        .iter()
        .map(|point| point.0)
        .collect();
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    actual.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(actual, expected);
}

#[test]
fn p2_line_dofs_use_the_simplex_edge() {
    let mesh = SimplexTriangulation::<1, 1, f64>::new(
        vec![Point([0.0]), Point([0.5]), Point([1.0])],
        vec![vec![0, 1], vec![1, 2]],
    )
    .unwrap();
    let fe = FeSimplex::<1>::new(2).unwrap();
    let mapping = MappingSimplex::<1>::new();
    let handler = DoFHandler::distribute_dofs(&mesh, &fe, &mapping).unwrap();

    // 3 vertices plus one midpoint per segment.
    assert_eq!(handler.dofs_per_cell(), 3);
    assert_eq!(handler.n_dofs(), 5);
    // Only the two end vertices are on the boundary; both midpoints are
    // interior.
    assert_eq!(handler.boundary_dofs().len(), 2);
    for &dof in handler.boundary_dofs() {
        let x = handler.dof_support_points()[dof].0[0];
        assert!(x == 0.0 || x == 1.0, "boundary DoF at {x}");
    }
}

#[test]
fn dof_handler_rejects_reference_cell_mismatches() {
    let mesh = unit_square();
    let simplex_fe = FeSimplex::<2>::new(1).unwrap();
    let hypercube_mapping = MappingQ1::<2>::new();
    let message = DoFHandler::distribute_dofs(&mesh, &simplex_fe, &hypercube_mapping)
        .unwrap_err()
        .to_string();
    assert_eq!(
        message,
        "mapping and finite element disagree on the reference cell"
    );

    let hypercube_fe = FeQ::<2>::new(1).unwrap();
    let simplex_mapping = MappingSimplex::<2>::new();
    assert!(DoFHandler::distribute_dofs(&mesh, &hypercube_fe, &simplex_mapping).is_err());

    // A hypercube element with a hypercube mapping is consistent, but the
    // simplex cell geometry does not have 2^DIM vertices.
    assert!(DoFHandler::distribute_dofs(&mesh, &hypercube_fe, &hypercube_mapping).is_err());
}
