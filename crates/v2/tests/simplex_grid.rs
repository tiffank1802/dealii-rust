//! Simplex triangulations: topology, geometry, typed ids, orientation
//! normalization, reference-entity tables, and validation errors.
//!
//! Conventions under test (see `grid::SimplexTriangulation`):
//! - vertices are numbered like the reference simplex: vertex `0` is the base
//!   and vertex `i` (`i >= 1`) is the `i`-th coordinate direction;
//! - edges are the lexicographic vertex pairs `(0,1), (0,2), ..., (DIM-1,DIM)`,
//!   exactly the edge order of `FeSimplex`;
//! - faces are the `DIM`-vertex subsets in lexicographic order, so in 2D face
//!   `k` and edge `k` describe the same line.

use dealii_rust_v2::base::Point;
use dealii_rust_v2::grid::{
    CellId, FaceGeometry, FaceId, SimplexTriangulation, TetrahedronMesh, TriangleMesh,
    Triangulation, VertexId, simplex_edge_vertices, simplex_face_vertices,
};

fn expect_error<T: std::fmt::Debug>(result: dealii_rust_v2::Result<T>, expected: &str) {
    match result {
        Ok(value) => panic!("expected error {expected:?}, got {value:?}"),
        Err(error) => assert_eq!(error.to_string(), expected),
    }
}

/// Unit square `[0, 1]^2` split into the two positively oriented triangles
/// `[0, 1, 2]` and `[1, 3, 2]`.
fn unit_square() -> TriangleMesh {
    SimplexTriangulation::new(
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

/// Signed area `(v1 - v0) x (v2 - v0)` of a 2D triangle, positive when the
/// vertices are counter-clockwise.
fn signed_area(vertices: &[Point<2>]) -> f64 {
    let u = vertices[1].sub_point(vertices[0]);
    let v = vertices[2].sub_point(vertices[0]);
    u.0[0] * v.0[1] - u.0[1] * v.0[0]
}

/// Signed volume of a tetrahedron, positive for the reference orientation.
fn signed_volume(vertices: &[Point<3>]) -> f64 {
    let a = vertices[1].sub_point(vertices[0]);
    let b = vertices[2].sub_point(vertices[0]);
    let c = vertices[3].sub_point(vertices[0]);
    a.0[0] * (b.0[1] * c.0[2] - b.0[2] * c.0[1]) - a.0[1] * (b.0[0] * c.0[2] - b.0[2] * c.0[0])
        + a.0[2] * (b.0[0] * c.0[1] - b.0[1] * c.0[0])
}

#[test]
fn unit_triangle_topology_and_geometry() {
    let mesh = TriangleMesh::<2, f64>::unit_simplex().unwrap();
    assert_eq!(mesh.n_active_cells(), 1);
    assert_eq!(mesh.n_cells(), 1);
    assert_eq!(mesh.n_vertices(), 3);
    assert_eq!(mesh.n_faces(), 3);
    assert_eq!(mesh.n_levels(), 1);

    assert_eq!(mesh.vertex(0).unwrap(), Point([0.0, 0.0]));
    assert_eq!(mesh.vertex(2).unwrap(), Point([0.0, 1.0]));
    assert!(mesh.vertex(3).is_err());

    let geometry = mesh.cell_geometry(0).unwrap();
    assert_eq!(geometry.cell_index, 0);
    assert_eq!(geometry.vertex_ids, vec![0, 1, 2]);
    assert_eq!(
        geometry.vertices,
        vec![Point([0.0, 0.0]), Point([1.0, 0.0]), Point([0.0, 1.0])]
    );

    assert_eq!(mesh.cell_edges(0).unwrap(), vec![[0, 1], [0, 2], [1, 2]]);

    let faces = mesh.cell_faces(0).unwrap();
    assert_eq!(faces.len(), 3);
    for (local, face) in faces.iter().enumerate() {
        assert_eq!(face.local_face, local);
        assert!(face.is_boundary);
    }
    assert_eq!(faces[0].vertex_ids, vec![0, 1]);
    assert_eq!(faces[1].vertex_ids, vec![0, 2]);
    assert_eq!(faces[2].vertex_ids, vec![1, 2]);

    let boundary = mesh.boundary_faces();
    assert_eq!(boundary.len(), 3);
    assert!(
        boundary
            .iter()
            .all(|(cell, face)| *cell == 0 && face.is_boundary)
    );
}

#[test]
fn unit_tetrahedron_topology_and_geometry() {
    let mesh = TetrahedronMesh::<3, f64>::unit_simplex().unwrap();
    assert_eq!(mesh.n_active_cells(), 1);
    assert_eq!(mesh.n_vertices(), 4);
    assert_eq!(mesh.n_faces(), 4);

    let geometry = mesh.cell_geometry(0).unwrap();
    assert_eq!(geometry.vertex_ids, vec![0, 1, 2, 3]);
    assert_eq!(
        mesh.cell_edges(0).unwrap(),
        vec![[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    );

    let faces = mesh.cell_faces(0).unwrap();
    let expected = [vec![0, 1, 2], vec![0, 1, 3], vec![0, 2, 3], vec![1, 2, 3]];
    assert_eq!(faces.len(), 4);
    for (face, vertices) in faces.iter().zip(expected) {
        assert_eq!(face.vertex_ids, vertices);
        assert!(face.is_boundary);
    }
    assert_eq!(mesh.boundary_faces().len(), 4);
}

#[test]
fn two_triangles_share_one_interior_face() {
    let mesh = unit_square();
    assert_eq!(mesh.n_active_cells(), 2);
    assert_eq!(mesh.n_vertices(), 4);
    assert_eq!(mesh.n_faces(), 5);
    assert_eq!(mesh.boundary_faces().len(), 4);

    // The diagonal {1, 2} is local face 2 of cell 0 and local face 2 of cell 1.
    assert_eq!(mesh.cell_faces(0).unwrap()[2].vertex_ids, vec![1, 2]);
    assert!(!mesh.cell_faces(0).unwrap()[2].is_boundary);
    assert_eq!(
        mesh.cell_neighbor(CellId::from_index(0), 2).unwrap(),
        Some(CellId::from_index(1))
    );
    assert_eq!(
        mesh.cell_neighbor(CellId::from_index(1), 1).unwrap(),
        Some(CellId::from_index(0))
    );
    assert_eq!(mesh.cell_neighbor(CellId::from_index(0), 0).unwrap(), None);
    assert_eq!(
        mesh.cell_neighbor_ids(CellId::from_index(1), 1).unwrap(),
        vec![CellId::from_index(0)]
    );

    let interior = mesh
        .face_ids()
        .find(|&face| !mesh.face_is_boundary(face).unwrap())
        .unwrap();
    assert_eq!(mesh.face_vertex_ids(interior).unwrap(), &[1, 2]);
    assert_eq!(mesh.face_cell_ids(interior).unwrap().len(), 2);
    assert_eq!(mesh.boundary_face_ids().count(), 4);
}

#[test]
fn two_tetrahedra_share_one_interior_face() {
    let mesh = TetrahedronMesh::<3, f64>::new(
        vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 0.0]),
            Point([0.0, 0.0, 1.0]),
            Point([0.5, 0.5, -1.0]),
        ],
        vec![vec![0, 1, 2, 3], vec![0, 1, 2, 4]],
    )
    .unwrap();
    assert_eq!(mesh.n_active_cells(), 2);
    assert_eq!(mesh.n_faces(), 7);
    assert_eq!(mesh.boundary_faces().len(), 6);

    let boundary: Vec<FaceId> = mesh.boundary_face_ids().collect::<Vec<_>>();
    assert_eq!(boundary.len(), 6);

    // Every cell is positively oriented after construction.
    for cell in 0..2 {
        let geometry = mesh.cell_geometry(cell).unwrap();
        assert!(signed_volume(&geometry.vertices) > 0.0);
    }
}

#[test]
fn cell_orientation_is_normalized_to_positive() {
    // Clockwise triangle.
    let mesh = TriangleMesh::<2, f64>::new(
        vec![Point([0.0, 0.0]), Point([0.0, 1.0]), Point([1.0, 0.0])],
        vec![vec![0, 2, 1]],
    )
    .unwrap();
    let geometry = mesh.cell_geometry(0).unwrap();
    assert!(signed_area(&geometry.vertices) > 0.0);
    let mut vertices = geometry.vertex_ids.clone();
    vertices.sort_unstable();
    assert_eq!(vertices, vec![0, 1, 2]);

    // Inverted tetrahedron is reordered as well.
    let mesh = TetrahedronMesh::<3, f64>::new(
        vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 0.0]),
            Point([0.0, 0.0, 1.0]),
        ],
        vec![vec![0, 2, 1, 3]],
    )
    .unwrap();
    assert!(signed_volume(&mesh.cell_geometry(0).unwrap().vertices) > 0.0);
}

#[test]
fn embedded_triangle_in_three_dimensions() {
    let mesh = TriangleMesh::<3, f64>::new(
        vec![
            Point([0.0, 0.0, 0.0]),
            Point([1.0, 0.0, 0.0]),
            Point([0.0, 1.0, 1.0]),
        ],
        vec![vec![0, 1, 2]],
    )
    .unwrap();
    assert_eq!(mesh.n_active_cells(), 1);
    assert_eq!(mesh.n_faces(), 3);
    let geometry = mesh.cell_geometry(0).unwrap();
    assert_eq!(geometry.vertices[2], Point([0.0, 1.0, 1.0]));
}

#[test]
fn typed_ids_round_trip_and_reject_out_of_range() {
    let mesh = unit_square();
    assert_eq!(
        mesh.vertex_point(VertexId::from_index(3)).unwrap(),
        &Point([1.0, 1.0])
    );
    assert!(mesh.vertex_point(VertexId::from_index(4)).is_err());
    assert_eq!(
        mesh.vertex_coordinates(VertexId::from_index(0)).unwrap(),
        Point([0.0, 0.0])
    );

    assert_eq!(
        mesh.cell_vertex_ids(CellId::from_index(0)).unwrap(),
        &[0, 1, 2]
    );
    assert!(mesh.cell_vertex_ids(CellId::from_index(2)).is_err());
    assert!(mesh.cell_is_active(CellId::from_index(1)).unwrap());
    assert!(mesh.cell_face_id(CellId::from_index(0), 3).is_err());

    let face = mesh.cell_face_id(CellId::from_index(0), 0).unwrap();
    assert_eq!(mesh.face_vertex_ids(face).unwrap(), &[0, 1]);
    assert!(mesh.face_is_boundary(face).unwrap());
    assert!(mesh.face_vertex_ids(FaceId::from_index(5)).is_err());
    assert!(mesh.cell_face_ids(CellId::from_index(2)).is_err());

    assert_eq!(
        mesh.active_cell_ids().collect::<Vec<_>>(),
        vec![CellId::from_index(0), CellId::from_index(1)]
    );
    assert_eq!(mesh.cell_ids().count(), 2);
    assert_eq!(mesh.face_ids().count(), 5);
}

#[test]
fn boundary_material_and_subdomain_ids() {
    let mut mesh = unit_square();
    let boundary = mesh.boundary_face_ids().next().unwrap();
    assert_eq!(mesh.boundary_id(boundary).unwrap(), 0);
    mesh.set_boundary_id(boundary, 7).unwrap();
    assert_eq!(mesh.boundary_id(boundary).unwrap(), 7);
    assert!(mesh.boundary_id(FaceId::from_index(5)).is_err());

    let cell = CellId::from_index(0);
    assert_eq!(mesh.material_id(cell).unwrap(), 0);
    mesh.set_material_id(cell, 2).unwrap();
    assert_eq!(mesh.material_id(cell).unwrap(), 2);
    assert_eq!(mesh.subdomain_id(cell).unwrap(), 0);
    mesh.set_subdomain_id(cell, 3).unwrap();
    assert_eq!(mesh.subdomain_id(cell).unwrap(), 3);
    assert!(mesh.material_id(CellId::from_index(2)).is_err());
}

#[test]
fn reference_simplex_entity_tables_are_lexicographic() {
    assert_eq!(simplex_edge_vertices(1), vec![[0, 1]]);
    assert_eq!(simplex_edge_vertices(2), vec![[0, 1], [0, 2], [1, 2]]);
    assert_eq!(
        simplex_edge_vertices(3),
        vec![[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    );

    assert_eq!(simplex_face_vertices(2, 0), vec![0, 1]);
    assert_eq!(simplex_face_vertices(2, 1), vec![0, 2]);
    assert_eq!(simplex_face_vertices(2, 2), vec![1, 2]);
    assert_eq!(simplex_face_vertices(3, 0), vec![0, 1, 2]);
    assert_eq!(simplex_face_vertices(3, 1), vec![0, 1, 3]);
    assert_eq!(simplex_face_vertices(3, 2), vec![0, 2, 3]);
    assert_eq!(simplex_face_vertices(3, 3), vec![1, 2, 3]);
    assert!(simplex_face_vertices(2, 3).is_empty());
}

#[test]
fn construction_rejects_malformed_meshes() {
    expect_error(
        SimplexTriangulation::<0>::new(vec![Point([])], vec![vec![]]),
        "simplex triangulation requires 1 <= DIM < usize::BITS",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(vec![], vec![]),
        "simplex triangulation requires vertices and cells",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(
            vec![Point([0.0, 0.0]), Point([f64::NAN, 0.0])],
            vec![vec![0, 1, 0]],
        ),
        "vertex coordinates must be finite",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(vec![Point([0.0, 0.0]), Point([1.0, 0.0])], vec![vec![0, 1]]),
        "simplex cell must have exactly DIM + 1 vertices",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(
            vec![Point([0.0, 0.0]), Point([1.0, 0.0]), Point([0.0, 1.0])],
            vec![vec![0, 1, 1]],
        ),
        "simplex cell has a repeated vertex",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(
            vec![Point([0.0, 0.0]), Point([1.0, 0.0]), Point([0.0, 1.0])],
            vec![vec![0, 1, 3]],
        ),
        "cell vertex index out of bounds",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(
            vec![
                Point([0.0, 0.0]),
                Point([1.0, 0.0]),
                Point([0.0, 1.0]),
                Point([5.0, 5.0]),
            ],
            vec![vec![0, 1, 2]],
        ),
        "simplex triangulation has unused vertices",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(
            vec![Point([0.0, 0.0]), Point([1.0, 0.0]), Point([0.0, 1.0])],
            vec![vec![0, 1, 2], vec![2, 1, 0]],
        ),
        "duplicate simplex cell",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(
            vec![Point([0.0, 0.0]), Point([1.0, 0.0]), Point([2.0, 0.0])],
            vec![vec![0, 1, 2]],
        ),
        "simplex cell is degenerate",
    );
    expect_error(
        TriangleMesh::<2, f64>::new(
            vec![
                Point([0.0, 0.0]),
                Point([1.0, 0.0]),
                Point([0.0, 1.0]),
                Point([0.0, -1.0]),
                Point([0.0, 2.0]),
            ],
            vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 1, 4]],
        ),
        "non-manifold face shared by more than two cells",
    );
}

#[test]
fn spac_dim_must_be_at_least_dim() {
    expect_error(
        SimplexTriangulation::<2, 1>::new(
            vec![Point([0.0]), Point([1.0]), Point([0.0])],
            vec![vec![0, 1, 2]],
        ),
        "SPACEDIM must be at least DIM",
    );
}

#[test]
fn simplex_mesh_is_usable_through_the_triangulation_trait() {
    fn check<const DIM: usize, const SPACEDIM: usize, M: Triangulation<DIM, SPACEDIM>>(
        mesh: &M,
    ) -> (usize, usize, usize, usize) {
        let cell = mesh.cell_geometry(0).unwrap();
        assert_eq!(cell.cell_index, 0);
        let faces: Vec<FaceGeometry<DIM, SPACEDIM>> = mesh.cell_faces(0).unwrap();
        (
            mesh.n_active_cells(),
            mesh.n_vertices(),
            mesh.cell_edges(0).unwrap().len(),
            faces.len() + mesh.boundary_faces().len(),
        )
    }

    let triangle = TriangleMesh::<2, f64>::unit_simplex().unwrap();
    assert_eq!(check::<2, 2, _>(&triangle), (1, 3, 3, 3 + 3));
    let tetra = TetrahedronMesh::<3, f64>::unit_simplex().unwrap();
    assert_eq!(check::<3, 3, _>(&tetra), (1, 4, 6, 4 + 4));
    let embedded = TriangleMesh::<3, f64>::unit_simplex().unwrap();
    assert_eq!(check::<2, 3, _>(&embedded), (1, 3, 3, 3 + 3));
}
