//! Canonical local ordering of [`FlatTriangulation`] cells: vertices, faces,
//! edges, and orientations must agree with the authentic deal.II 9.9
//! `GeometryInfo` convention consumed by [`MappingQ1`] and [`DoFHandler`], and
//! stay consistent under refinement.
//!
//! The canonical order is documented in [`dealii_rust_v2::grid`]:
//!
//! - vertices are lexicographic with `x` fastest: 2D
//!   `0 = (0, 0)`, `1 = (1, 0)`, `2 = (0, 1)`, `3 = (1, 1)`;
//! - 2D lines are `-x, +x, -y, +y`, each `[lower, upper]` along its free axis
//!   (`GeometryInfo<2>::line_to_cell_vertices = {{0, 2}, {1, 3}, {0, 1}, {2, 3}}`);
//! - 3D faces are `2 * axis + side`;
//! - 3D lines are face-major: `z = 0` in 2D order, then `z = 1`, then vertical.

use std::collections::BTreeSet;

use dealii_rust_v2::base::Point;
use dealii_rust_v2::dofs::DoFHandler;
use dealii_rust_v2::fe::FeQ;
use dealii_rust_v2::grid::{
    CellId, FlatTriangulation, Triangulation, local_edge_vertices, local_face_axis_side,
    local_face_storage_index, local_face_vertex_cycle, local_face_vertices,
    local_vertex_to_storage, local_vertex_upper, storage_vertex_to_local,
};
use dealii_rust_v2::mapping::{Mapping, MappingQ1};

fn assert_close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} != {expected}");
}

/// Structured `2 x 2` quad mesh of the unit square.
///
/// Vertices are row-major (`id = j * 3 + i`) and each cell is listed in
/// hypercube storage order.
fn quad_grid_2x2() -> FlatTriangulation<2, 2> {
    let mut vertices = Vec::new();
    for j in 0..3 {
        for i in 0..3 {
            vertices.push(Point([i as f64 * 0.5, j as f64 * 0.5]));
        }
    }
    let mut cells = Vec::new();
    for j in 0..2 {
        for i in 0..2 {
            let v = j * 3 + i;
            cells.push(vec![v, v + 1, v + 3, v + 4]);
        }
    }
    FlatTriangulation::new(vertices, cells).expect("2x2 quad grid")
}

/// Structured `2 x 2 x 2` hex mesh of the unit cube.
fn hex_grid_2x2x2() -> FlatTriangulation<3, 3> {
    let n = 3;
    let id = |i: usize, j: usize, k: usize| k * n * n + j * n + i;
    let mut vertices = Vec::new();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                vertices.push(Point([i as f64 * 0.5, j as f64 * 0.5, k as f64 * 0.5]));
            }
        }
    }
    let mut cells = Vec::new();
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..2 {
                cells.push(vec![
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i, j + 1, k),
                    id(i + 1, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i, j + 1, k + 1),
                    id(i + 1, j + 1, k + 1),
                ]);
            }
        }
    }
    FlatTriangulation::new(vertices, cells).expect("2x2x2 hex grid")
}

#[test]
fn two_dimensional_vertex_order_is_lexicographic() {
    let tria = FlatTriangulation::<2, 2>::unit_hypercube().unwrap();
    let cell = tria.cell_geometry_at(CellId::from_index(0)).unwrap();
    assert_eq!(
        cell.vertices,
        vec![
            Point([0.0, 0.0]),
            Point([1.0, 0.0]),
            Point([0.0, 1.0]),
            Point([1.0, 1.0]),
        ]
    );
    assert_eq!(cell.vertex_ids, vec![0, 1, 2, 3]);
    // Storage is already the canonical order, so the conversions are the
    // identity and round trip trivially.
    for local in 0..4 {
        assert_eq!(local_vertex_to_storage::<2>(local), local);
        assert_eq!(storage_vertex_to_local::<2>(local), local);
        assert_eq!(
            storage_vertex_to_local::<2>(local_vertex_to_storage::<2>(local)),
            local
        );
    }
}

#[test]
fn two_dimensional_line_order_matches_geometry_info() {
    let tria = FlatTriangulation::<2, 2>::unit_hypercube().unwrap();
    let cell = tria.cell_geometry_at(CellId::from_index(0)).unwrap();
    let faces = <FlatTriangulation<2> as Triangulation<2>>::cell_faces(&tria, 0).unwrap();
    let edges = <FlatTriangulation<2> as Triangulation<2>>::cell_edges(&tria, 0).unwrap();
    assert_eq!(faces.len(), 4);

    // GeometryInfo<2>::line_to_cell_vertices = {{0, 2}, {1, 3}, {0, 1}, {2, 3}}:
    // normals -x, +x, -y, +y, each directed lower->upper along its free axis.
    let expected = [
        ((0, 0), [0.0, 0.0], [0.0, 1.0], [0, 2]),
        ((0, 1), [1.0, 0.0], [1.0, 1.0], [1, 3]),
        ((1, 0), [0.0, 0.0], [1.0, 0.0], [0, 1]),
        ((1, 1), [0.0, 1.0], [1.0, 1.0], [2, 3]),
    ];
    for (local_face, &((axis, side), start, end, vertex_pair)) in expected.iter().enumerate() {
        let face = &faces[local_face];
        assert_eq!(face.local_face, local_face);
        assert_eq!(local_face_axis_side::<2>(local_face), (axis, side));
        assert_eq!(local_face_storage_index::<2>(local_face), 2 * axis + side);
        assert_eq!(local_edge_vertices::<2>(local_face), vertex_pair);
        // The face cycle is the GeometryInfo line direction.
        let cycle = local_face_vertex_cycle::<2>(local_face);
        assert_eq!(cycle, vertex_pair);
        assert_eq!(cell.vertices[cycle[0]], Point(start));
        assert_eq!(cell.vertices[cycle[1]], Point(end));

        let face_vertices: BTreeSet<usize> = face.vertex_ids.iter().copied().collect();
        let expected_vertices: BTreeSet<usize> = local_face_vertices::<2>(local_face)
            .into_iter()
            .map(|local| cell.vertex_ids[local])
            .collect();
        assert_eq!(face_vertices, expected_vertices, "face {local_face}");
        for &vertex in &face.vertex_ids {
            let p = tria
                .vertex_coordinates(dealii_rust_v2::grid::VertexId::from_index(vertex))
                .unwrap();
            assert_eq!(p.0[axis], side as f64, "face {local_face} vertex {vertex}");
        }
    }

    assert_eq!(edges, vec![[0, 2], [1, 3], [0, 1], [2, 3]]);

    // Boundary detection is unchanged: on a single cell every canonical face
    // is a boundary face, reported with its canonical local index.
    let boundary: Vec<(usize, usize)> = tria
        .boundary_faces()
        .into_iter()
        .map(|(cell, face)| {
            assert_eq!(cell, 0);
            assert!(face.is_boundary);
            (cell, face.local_face)
        })
        .collect();
    assert_eq!(boundary, vec![(0, 0), (0, 1), (0, 2), (0, 3)]);
}

#[test]
fn boundary_dofs_on_a_two_by_two_mesh_match_the_boundary_edge_set() {
    let tria = quad_grid_2x2();
    let fe = FeQ::<2>::new(2).unwrap();
    let mapping = MappingQ1::<2>::new();
    let dh = DoFHandler::distribute_dofs(&tria, &fe, &mapping).unwrap();

    // Independent oracle: a support point is a boundary DoF exactly when it
    // lies on one of the four sides of the unit square.
    let on_boundary = |p: Point<2>| {
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12;
        close(p.0[0], 0.0) || close(p.0[0], 1.0) || close(p.0[1], 0.0) || close(p.0[1], 1.0)
    };
    let expected: Vec<usize> = (0..dh.n_dofs())
        .filter(|&dof| on_boundary(dh.dof_support_points()[dof]))
        .collect();
    assert!(!expected.is_empty());
    assert_eq!(dh.boundary_dofs(), expected.as_slice());

    // Every boundary edge is detected on both of its cells, so no boundary
    // DoF is missing from the handler.
    let boundary_faces: BTreeSet<[usize; 2]> = tria
        .boundary_faces()
        .into_iter()
        .map(|(_, face)| {
            let mut vertices = [face.vertex_ids[0], face.vertex_ids[1]];
            vertices.sort_unstable();
            vertices
        })
        .collect();
    assert_eq!(boundary_faces.len(), 8);
}

#[test]
fn mapping_q1_jacobian_is_positive_and_matches_an_analytic_affine_map() {
    // 2D parallelogram: x = 2 xi + 0.5 eta, y = eta.
    let tria = FlatTriangulation::<2, 2>::new(
        vec![
            Point([0.0, 0.0]),
            Point([2.0, 0.0]),
            Point([0.5, 1.0]),
            Point([2.5, 1.0]),
        ],
        vec![vec![0, 1, 2, 3]],
    )
    .unwrap();
    let cell = <FlatTriangulation<2> as Triangulation<2>>::cell_geometry(&tria, 0).unwrap();
    let mapping = MappingQ1::<2>::new();
    for xi in [Point([0.0, 0.0]), Point([0.5, 0.5]), Point([1.0, 1.0])] {
        let jacobian = mapping.jacobian(&cell, xi).unwrap().to_square().unwrap();
        assert_close(jacobian.0[0][0], 2.0);
        assert_close(jacobian.0[0][1], 0.5);
        assert_close(jacobian.0[1][0], 0.0);
        assert_close(jacobian.0[1][1], 1.0);
        let (det, _) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        assert_close(det, 2.0);
    }

    // 3D box: x = 2 xi, y = 3 eta, z = 4 zeta.
    let mut vertices = Vec::new();
    for storage in 0..8 {
        vertices.push(Point([
            2.0 * (storage & 1) as f64,
            3.0 * ((storage >> 1) & 1) as f64,
            4.0 * ((storage >> 2) & 1) as f64,
        ]));
    }
    let tria = FlatTriangulation::<3, 3>::new(vertices, vec![(0..8).collect()]).unwrap();
    let cell = <FlatTriangulation<3> as Triangulation<3>>::cell_geometry(&tria, 0).unwrap();
    let mapping = MappingQ1::<3>::new();
    for xi in [
        Point([0.0, 0.0, 0.0]),
        Point([0.5, 0.25, 0.75]),
        Point([1.0, 1.0, 1.0]),
    ] {
        let jacobian = mapping.jacobian(&cell, xi).unwrap().to_square().unwrap();
        assert_close(jacobian.0[0][0], 2.0);
        assert_close(jacobian.0[1][1], 3.0);
        assert_close(jacobian.0[2][2], 4.0);
        let (det, _) = mapping.jacobian_det_and_inv(&cell, xi).unwrap();
        assert_close(det, 24.0);
    }
}

/// Check that cell geometry, face geometry, and the mapping agree on the
/// local vertex order of one cell.
fn assert_vertex_order_consistency<const DIM: usize>(
    tria: &FlatTriangulation<DIM, DIM>,
    cell_index: usize,
) {
    let cell =
        <FlatTriangulation<DIM> as Triangulation<DIM>>::cell_geometry(tria, cell_index).unwrap();
    let faces =
        <FlatTriangulation<DIM> as Triangulation<DIM>>::cell_faces(tria, cell_index).unwrap();
    let edges =
        <FlatTriangulation<DIM> as Triangulation<DIM>>::cell_edges(tria, cell_index).unwrap();
    let mapping = MappingQ1::<DIM>::new();

    // The mapping sends every reference corner to the matching cell vertex.
    for local in 0..(1usize << DIM) {
        let upper = local_vertex_upper::<DIM>(local);
        let mut xi = [0.0; DIM];
        for (slot, &is_upper) in xi.iter_mut().zip(upper.iter()) {
            *slot = if is_upper { 1.0 } else { 0.0 };
        }
        let mapped = mapping.transform_unit_to_real(&cell, Point(xi)).unwrap();
        assert_eq!(
            mapped, cell.vertices[local],
            "cell {cell_index} vertex {local}"
        );
    }

    // Every face lists exactly the global vertices the canonical face order
    // selects from the cell.
    for face in &faces {
        let expected: BTreeSet<usize> = local_face_vertices::<DIM>(face.local_face)
            .into_iter()
            .map(|local| cell.vertex_ids[local])
            .collect();
        let actual: BTreeSet<usize> = face.vertex_ids.iter().copied().collect();
        assert_eq!(
            actual, expected,
            "cell {cell_index} face {}",
            face.local_face
        );
        let cycle: BTreeSet<usize> = local_face_vertex_cycle::<DIM>(face.local_face)
            .into_iter()
            .map(|local| cell.vertex_ids[local])
            .collect();
        assert_eq!(
            cycle, expected,
            "cell {cell_index} face cycle {}",
            face.local_face
        );
    }

    // Every edge connects the canonical endpoints.
    if DIM >= 2 {
        assert_eq!(edges.len(), DIM * (1 << (DIM - 1)));
        for (edge, pair) in edges.iter().enumerate() {
            let [lower, upper] = local_edge_vertices::<DIM>(edge);
            assert_eq!(
                *pair,
                [cell.vertex_ids[lower], cell.vertex_ids[upper]],
                "cell {cell_index} edge {edge}"
            );
        }
    }
}

#[test]
fn vertex_order_is_consistent_between_cell_face_and_mapping() {
    let quad = quad_grid_2x2();
    for cell in 0..quad.n_active_cells() {
        assert_vertex_order_consistency(&quad, cell);
    }

    let mut hex = hex_grid_2x2x2();
    hex.refine_uniformly().unwrap();
    for cell in 0..hex.n_active_cells() {
        assert_vertex_order_consistency(&hex, cell);
    }
}

#[test]
fn three_dimensional_face_and_line_order_match_geometry_info() {
    let tria = FlatTriangulation::<3, 3>::unit_hypercube().unwrap();
    // GeometryInfo<3>::face_to_cell_vertices in standard orientation, which
    // for the lexicographic vertex order is ascending local vertex order.
    let expected_faces = [
        [0, 2, 4, 6],
        [1, 3, 5, 7],
        [0, 1, 4, 5],
        [2, 3, 6, 7],
        [0, 1, 2, 3],
        [4, 5, 6, 7],
    ];
    let faces = <FlatTriangulation<3> as Triangulation<3>>::cell_faces(&tria, 0).unwrap();
    assert_eq!(faces.len(), 6);
    for (local_face, &expected) in expected_faces.iter().enumerate() {
        let face = &faces[local_face];
        assert_eq!(face.local_face, local_face);
        assert_eq!(
            local_face_axis_side::<3>(local_face),
            (local_face / 2, local_face % 2)
        );
        assert_eq!(face.vertex_ids, expected.to_vec());
        assert_eq!(local_face_vertices::<3>(local_face), expected.to_vec());
    }

    // GeometryInfo<3>::line_to_cell_vertices.
    let expected_edges = [
        [0, 2],
        [1, 3],
        [0, 1],
        [2, 3],
        [4, 6],
        [5, 7],
        [4, 5],
        [6, 7],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ];
    let edges = <FlatTriangulation<3> as Triangulation<3>>::cell_edges(&tria, 0).unwrap();
    assert_eq!(edges, expected_edges.to_vec());
}

#[test]
fn three_dimensional_hex_invariants_and_boundary_faces() {
    let tria = FlatTriangulation::<3, 3>::unit_hypercube().unwrap();
    let cell = tria.cell_geometry_at(CellId::from_index(0)).unwrap();
    assert_eq!(cell.vertices.len(), 8);
    // Lexicographic corners with x fastest.
    assert_eq!(cell.vertices[2], Point([0.0, 1.0, 0.0]));
    assert_eq!(cell.vertices[3], Point([1.0, 1.0, 0.0]));
    assert_eq!(cell.vertices[6], Point([0.0, 1.0, 1.0]));
    assert_eq!(cell.vertices[7], Point([1.0, 1.0, 1.0]));

    let faces = <FlatTriangulation<3> as Triangulation<3>>::cell_faces(&tria, 0).unwrap();
    assert_eq!(faces.len(), 6);
    let mut incidence = [0usize; 8];
    for face in &faces {
        assert_eq!(face.vertex_ids.len(), 4);
        let (axis, side) = local_face_axis_side::<3>(face.local_face);
        assert_eq!(face.local_face, 2 * axis + side);
        for &vertex in &face.vertex_ids {
            incidence[vertex] += 1;
            let local = cell.vertex_ids.iter().position(|&v| v == vertex).unwrap();
            assert_eq!(
                local_vertex_upper::<3>(local)[axis],
                side == 1,
                "face {} vertex {vertex}",
                face.local_face
            );
        }
    }
    // Every hex vertex touches exactly three faces.
    assert_eq!(incidence, [3; 8]);

    // Opposite faces are disjoint and together cover all vertices.
    for axis in 0..3 {
        let lower: BTreeSet<usize> = faces[2 * axis].vertex_ids.iter().copied().collect();
        let upper: BTreeSet<usize> = faces[2 * axis + 1].vertex_ids.iter().copied().collect();
        assert!(lower.is_disjoint(&upper));
        assert_eq!(lower.union(&upper).count(), 8);
    }

    let boundary: Vec<usize> = tria
        .boundary_faces()
        .into_iter()
        .map(|(cell, face)| {
            assert_eq!(cell, 0);
            face.local_face
        })
        .collect();
    assert_eq!(boundary.len(), 6);
    assert_eq!(
        boundary.iter().copied().collect::<BTreeSet<_>>(),
        (0..6).collect()
    );

    // Refinement keeps the invariants on every active cell.
    let mut refined = tria;
    refined.refine_uniformly().unwrap();
    assert_eq!(refined.n_active_cells(), 8);
    assert_eq!(refined.boundary_faces().len(), 24);
    for cell in 0..refined.n_active_cells() {
        assert_vertex_order_consistency(&refined, cell);
        let geometry =
            <FlatTriangulation<3> as Triangulation<3>>::cell_geometry(&refined, cell).unwrap();
        let mapping = MappingQ1::<3>::new();
        let (det, _) = mapping
            .jacobian_det_and_inv(&geometry, Point([0.5, 0.5, 0.5]))
            .unwrap();
        assert!(det > 0.0, "cell {cell} det {det}");
    }

    // DoFHandler still consumes the canonical order: Q1 on the refined cube
    // has one DoF per vertex, with only the cube center interior.
    let fe = FeQ::<3>::new(1).unwrap();
    let dh = DoFHandler::distribute_dofs(&refined, &fe, &MappingQ1::<3>::new()).unwrap();
    assert_eq!(dh.n_dofs(), refined.n_vertices());
    assert_eq!(dh.boundary_dofs().len(), refined.n_vertices() - 1);
}

#[test]
fn refinement_preserves_the_canonical_ordering() {
    let mut tria = quad_grid_2x2();
    tria.refine_uniformly().unwrap();
    assert_eq!(tria.n_active_cells(), 16);
    assert_eq!(tria.n_vertices(), 25);
    for cell in 0..tria.n_active_cells() {
        assert_vertex_order_consistency(&tria, cell);
        let geometry =
            <FlatTriangulation<2> as Triangulation<2>>::cell_geometry(&tria, cell).unwrap();
        let mapping = MappingQ1::<2>::new();
        let (det, _) = mapping
            .jacobian_det_and_inv(&geometry, Point([0.5, 0.5]))
            .unwrap();
        assert_close(det, 0.25 * 0.25);
    }
    // Neighbor relations stay symmetric in canonical face order.
    for cell in tria.active_cell_ids() {
        for local in 0..4 {
            let neighbor = tria.cell_neighbor(cell, local).unwrap();
            if let Some(neighbor) = neighbor {
                assert!(
                    (0..4).any(|other| tria.cell_neighbor(neighbor, other).unwrap() == Some(cell)),
                    "neighbor relation must be symmetric"
                );
            }
        }
    }
}
