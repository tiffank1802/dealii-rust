//! Lifecycle tests for [`dealii_rust_v2::grid::FlatTriangulation`]: typed IDs,
//! construction validation, active-cell and face iteration, uniform refinement
//! in 1D/2D/3D, parent/child invariants, neighbor symmetry, boundary and
//! material/subdomain ids, and embedding (`SPACEDIM > DIM`).

use std::collections::BTreeSet;

use dealii_rust_v2::base::Point;
use dealii_rust_v2::grid::{CellId, FaceId, FlatTriangulation, Triangulation, VertexId};

/// Single-cell unit hypercube in `DIM` dimensions embedded in itself.
fn unit<const DIM: usize>() -> FlatTriangulation<DIM, DIM> {
    FlatTriangulation::<DIM, DIM>::unit_hypercube().expect("unit hypercube")
}

/// Two conforming line cells `[0, 0.5]` and `[0.5, 1]`.
fn two_cell_line() -> FlatTriangulation<1, 1> {
    FlatTriangulation::<1, 1>::new(
        vec![Point([0.0]), Point([0.5]), Point([1.0])],
        vec![vec![0, 1], vec![1, 2]],
    )
    .expect("two-cell line mesh")
}

fn active_cells<const DIM: usize>(tria: &FlatTriangulation<DIM, DIM>) -> Vec<CellId> {
    tria.active_cell_ids().collect()
}

/// Asserts that every interior face is shared symmetrically by exactly two
/// active cells and that every boundary face has a single adjacent cell.
fn assert_neighbor_symmetry<const DIM: usize>(tria: &FlatTriangulation<DIM, DIM>) {
    for cell in tria.active_cell_ids() {
        for local in 0..2 * DIM {
            let face = tria.cell_face_id(cell, local).unwrap();
            match tria.cell_neighbor(cell, local).unwrap() {
                Some(neighbor) => {
                    assert_ne!(neighbor, cell);
                    assert_eq!(tria.face_cell_ids(face).unwrap().len(), 2);
                    let shared = tria.face_vertex_ids(face).unwrap();
                    let mut matching = 0;
                    for other_local in 0..2 * DIM {
                        let other = tria.cell_face_id(neighbor, other_local).unwrap();
                        if tria.face_vertex_ids(other).unwrap() == shared {
                            matching += 1;
                            assert_eq!(
                                tria.cell_neighbor(neighbor, other_local).unwrap(),
                                Some(cell)
                            );
                        }
                    }
                    assert_eq!(matching, 1, "neighbor must share exactly one face");
                }
                None => {
                    assert!(tria.face_is_boundary(face).unwrap());
                    assert_eq!(tria.face_cell_ids(face).unwrap(), &[cell]);
                }
            }
        }
    }
}

#[test]
fn typed_ids_are_ordinal_handles() {
    assert_eq!(CellId::from_index(3).index(), 3);
    assert_eq!(FaceId::from_index(7).index(), 7);
    assert_eq!(VertexId::from_index(11).index(), 11);
    assert_eq!(CellId::from_index(3), CellId::from_index(3));
    assert_ne!(CellId::from_index(3), CellId::from_index(4));
    assert!(CellId::from_index(3) < CellId::from_index(4));

    let mut cells = BTreeSet::new();
    cells.insert(CellId::from_index(2));
    cells.insert(CellId::from_index(1));
    cells.insert(CellId::from_index(2));
    assert_eq!(
        cells.into_iter().collect::<Vec<_>>(),
        vec![CellId::from_index(1), CellId::from_index(2)]
    );
}

#[test]
fn unit_hypercube_topology_matches_dimension() {
    let line = unit::<1>();
    assert_eq!(line.n_active_cells(), 1);
    assert_eq!(line.n_cells(), 1);
    assert_eq!(line.n_vertices(), 2);
    assert_eq!(line.n_faces(), 2);
    assert_eq!(line.n_levels(), 1);
    assert!(
        line.face_ids()
            .all(|face| line.face_is_boundary(face).unwrap())
    );

    let quad = unit::<2>();
    assert_eq!(quad.n_vertices(), 4);
    assert_eq!(quad.n_faces(), 4);
    assert!(
        quad.face_ids()
            .all(|face| quad.face_is_boundary(face).unwrap())
    );

    let hex = unit::<3>();
    assert_eq!(hex.n_vertices(), 8);
    assert_eq!(hex.n_faces(), 6);
    assert!(
        hex.face_ids()
            .all(|face| hex.face_is_boundary(face).unwrap())
    );
}

#[test]
fn uniform_refinement_counts_follow_two_to_the_dim() {
    let mut line = unit::<1>();
    line.refine_uniformly().unwrap();
    assert_eq!(
        (line.n_active_cells(), line.n_vertices(), line.n_levels()),
        (2, 3, 2)
    );
    line.refine_uniformly().unwrap();
    assert_eq!(
        (line.n_active_cells(), line.n_vertices(), line.n_levels()),
        (4, 5, 3)
    );
    line.refine_global(0).unwrap();
    assert_eq!(line.n_active_cells(), 4);

    let mut quad = unit::<2>();
    quad.refine_uniformly().unwrap();
    assert_eq!(
        (quad.n_active_cells(), quad.n_vertices(), quad.n_levels()),
        (4, 9, 2)
    );
    quad.refine_uniformly().unwrap();
    assert_eq!(
        (quad.n_active_cells(), quad.n_vertices(), quad.n_levels()),
        (16, 25, 3)
    );
    assert_eq!(quad.n_cells(), 1 + 4 + 16);

    let mut hex = unit::<3>();
    hex.refine_uniformly().unwrap();
    assert_eq!(
        (hex.n_active_cells(), hex.n_vertices(), hex.n_levels()),
        (8, 27, 2)
    );
    hex.refine_uniformly().unwrap();
    assert_eq!(
        (hex.n_active_cells(), hex.n_vertices(), hex.n_levels()),
        (64, 125, 3)
    );
    assert_eq!(hex.n_cells(), 1 + 8 + 64);
}

#[test]
fn parent_child_relations_are_consistent_after_refinement() {
    let mut tria = unit::<2>();
    let root = active_cells(&tria)[0];
    assert_eq!(tria.cell_parent(root).unwrap(), None);
    assert!(tria.cell_children(root).unwrap().is_empty());

    tria.refine_global(2).unwrap();

    // Cell ids survive refinement: the coarse cell is now an inactive parent.
    assert_eq!(tria.cell_level(root).unwrap(), 0);
    assert!(!tria.cell_is_active(root).unwrap());
    let children = tria.cell_children(root).unwrap().to_vec();
    assert_eq!(children.len(), 4);
    for child in children {
        assert_eq!(tria.cell_parent(child).unwrap(), Some(root));
        assert_eq!(tria.cell_level(child).unwrap(), 1);
        assert!(!tria.cell_is_active(child).unwrap());
        assert_eq!(tria.cell_children(child).unwrap().len(), 4);
    }

    let mut roots = 0;
    for id in tria.cell_ids() {
        if tria.cell_is_active(id).unwrap() {
            assert!(tria.cell_children(id).unwrap().is_empty());
            assert_eq!(tria.cell_level(id).unwrap(), 2);
        } else {
            assert_eq!(tria.cell_children(id).unwrap().len(), 4);
            if tria.cell_parent(id).unwrap().is_none() {
                roots += 1;
            }
        }
    }
    assert_eq!(roots, 1);

    assert_eq!(tria.cells_on_level(0).count(), 1);
    assert_eq!(tria.cells_on_level(1).count(), 4);
    assert_eq!(tria.cells_on_level(2).count(), 16);
    assert_eq!(tria.cells_on_level(3).count(), 0);
}

#[test]
fn neighbor_relations_are_symmetric() {
    assert_neighbor_symmetry(&two_cell_line());

    let mut quad = unit::<2>();
    quad.refine_global(2).unwrap();
    assert_neighbor_symmetry(&quad);

    let mut hex = unit::<3>();
    hex.refine_uniformly().unwrap();
    assert_neighbor_symmetry(&hex);
}

#[test]
fn boundary_detection_tracks_refinement() {
    let mut line = unit::<1>();
    assert_eq!(line.boundary_face_ids().count(), 2);
    line.refine_uniformly().unwrap();
    assert_eq!(line.n_faces(), 3);
    assert_eq!(line.boundary_face_ids().count(), 2);

    let mut quad = unit::<2>();
    quad.refine_uniformly().unwrap();
    assert_eq!(quad.n_faces(), 12);
    assert_eq!(quad.boundary_face_ids().count(), 8);
    for face in quad.boundary_face_ids() {
        assert!(quad.face_is_boundary(face).unwrap());
        assert_eq!(quad.face_cell_ids(face).unwrap().len(), 1);
    }
    assert_eq!(
        quad.face_ids()
            .filter(|&f| !quad.face_is_boundary(f).unwrap())
            .count(),
        4
    );

    let mut hex = unit::<3>();
    hex.refine_uniformly().unwrap();
    assert_eq!(hex.n_faces(), 36);
    assert_eq!(hex.boundary_face_ids().count(), 24);
}

#[test]
fn shared_vertices_are_not_duplicated_across_neighbor_cells() {
    let vertices = vec![
        Point([0.0, 0.0]),
        Point([1.0, 0.0]),
        Point([2.0, 0.0]),
        Point([0.0, 1.0]),
        Point([1.0, 1.0]),
        Point([2.0, 1.0]),
    ];
    let mut tria =
        FlatTriangulation::<2>::new(vertices, vec![vec![0, 1, 3, 4], vec![1, 2, 4, 5]]).unwrap();
    tria.refine_uniformly().unwrap();

    assert_eq!(tria.n_active_cells(), 8);
    assert_eq!(tria.n_vertices(), 15);
    let shared_midpoint = (0..tria.n_vertices())
        .filter(|&index| {
            *tria.vertex_point(VertexId::from_index(index)).unwrap() == Point([1.0, 0.5])
        })
        .count();
    assert_eq!(shared_midpoint, 1);
    assert_eq!(tria.n_faces(), 22);
    assert_eq!(tria.boundary_face_ids().count(), 12);
}

#[test]
fn boundary_ids_are_settable_and_propagate_through_refinement() {
    let mut tria = unit::<2>();
    // Face ids follow the `2 * axis + side` face table, which is also the
    // canonical deal.II local face order: 0 = x-low, 1 = x-high, 2 = y-low,
    // 3 = y-high.
    tria.set_boundary_id(FaceId::from_index(0), 7).unwrap();
    tria.set_boundary_id(FaceId::from_index(2), 3).unwrap();
    assert_eq!(tria.boundary_id(FaceId::from_index(0)).unwrap(), 7);

    tria.refine_uniformly().unwrap();

    fn on_plane(tria: &FlatTriangulation<2>, face: FaceId, axis: usize, value: f64) -> bool {
        tria.face_vertex_ids(face).unwrap().iter().all(|&vertex| {
            tria.vertex_point(VertexId::from_index(vertex)).unwrap().0[axis] == value
        })
    }
    for face in tria.boundary_face_ids() {
        let expected = if on_plane(&tria, face, 0, 0.0) {
            7
        } else if on_plane(&tria, face, 1, 0.0) {
            3
        } else {
            0
        };
        assert_eq!(tria.boundary_id(face).unwrap(), expected, "face {face:?}");
    }

    // Refine again: ids keep propagating to the grandchildren.
    tria.refine_uniformly().unwrap();
    for face in tria.boundary_face_ids() {
        let expected = if on_plane(&tria, face, 0, 0.0) {
            7
        } else if on_plane(&tria, face, 1, 0.0) {
            3
        } else {
            0
        };
        assert_eq!(tria.boundary_id(face).unwrap(), expected);
    }
}

#[test]
fn material_and_subdomain_ids_inherit_on_refinement() {
    let mut tria = unit::<2>();
    let root = active_cells(&tria)[0];
    assert_eq!(tria.material_id(root).unwrap(), 0);
    assert_eq!(tria.subdomain_id(root).unwrap(), 0);

    tria.set_material_id(root, 5).unwrap();
    tria.set_subdomain_id(root, 3).unwrap();
    tria.refine_uniformly().unwrap();

    for &child in tria.cell_children(root).unwrap() {
        assert_eq!(tria.material_id(child).unwrap(), 5);
        assert_eq!(tria.subdomain_id(child).unwrap(), 3);
    }

    let grandchild_parent = tria.cell_children(root).unwrap()[0];
    tria.set_material_id(grandchild_parent, 9).unwrap();
    tria.refine_uniformly().unwrap();
    for &grandchild in tria.cell_children(grandchild_parent).unwrap() {
        assert_eq!(tria.material_id(grandchild).unwrap(), 9);
    }
}

#[test]
fn invalid_ids_and_local_indices_are_reported_as_errors() {
    let mut tria = unit::<2>();
    let bad_cell = CellId::from_index(99);
    let bad_face = FaceId::from_index(99);
    let bad_vertex = VertexId::from_index(99);

    assert!(tria.cell_level(bad_cell).is_err());
    assert!(tria.cell_parent(bad_cell).is_err());
    assert!(tria.cell_children(bad_cell).is_err());
    assert!(tria.cell_is_active(bad_cell).is_err());
    assert!(tria.cell_vertex_ids(bad_cell).is_err());
    assert!(tria.cell_face_ids(bad_cell).is_err());
    assert!(tria.cell_face_id(bad_cell, 0).is_err());
    assert!(tria.material_id(bad_cell).is_err());
    assert!(tria.set_material_id(bad_cell, 1).is_err());
    assert!(tria.subdomain_id(bad_cell).is_err());
    assert!(tria.set_subdomain_id(bad_cell, 1).is_err());

    let good_cell = active_cells(&tria)[0];
    assert!(tria.cell_face_id(good_cell, 4).is_err());

    assert!(tria.face_vertex_ids(bad_face).is_err());
    assert!(tria.face_cell_ids(bad_face).is_err());
    assert!(tria.face_is_boundary(bad_face).is_err());
    assert!(tria.boundary_id(bad_face).is_err());
    assert!(tria.set_boundary_id(bad_face, 1).is_err());
    assert!(tria.cell_neighbor(good_cell, 0).is_ok());
    assert!(tria.cell_neighbor(good_cell, 4).is_err());

    assert!(tria.vertex_point(bad_vertex).is_err());

    // The legacy trait path validates the same indices.
    assert!(<FlatTriangulation<2> as Triangulation<2>>::vertex(&tria, 99).is_err());
    assert!(<FlatTriangulation<2> as Triangulation<2>>::cell_geometry(&tria, 99).is_err());
    assert!(<FlatTriangulation<2> as Triangulation<2>>::cell_edges(&tria, 99).is_err());
    assert!(<FlatTriangulation<2> as Triangulation<2>>::cell_faces(&tria, 99).is_err());
}

#[test]
fn construction_rejects_invalid_meshes() {
    let p = |x: f64| Point([x]);

    assert!(FlatTriangulation::<1, 1>::new(vec![], vec![]).is_err());
    assert!(FlatTriangulation::<1, 1>::new(vec![p(0.0), p(1.0)], vec![]).is_err());
    assert!(FlatTriangulation::<1, 1>::new(vec![], vec![vec![0, 1]]).is_err());
    // Unused vertex.
    assert!(
        FlatTriangulation::<1, 1>::new(vec![p(0.0), p(1.0), p(2.0)], vec![vec![0, 1]]).is_err()
    );
    // Out-of-bounds, repeated vertex, duplicate cell, non-finite coordinate.
    assert!(FlatTriangulation::<1, 1>::new(vec![p(0.0), p(1.0)], vec![vec![0, 5]]).is_err());
    assert!(FlatTriangulation::<1, 1>::new(vec![p(0.0), p(1.0)], vec![vec![0, 0]]).is_err());
    assert!(
        FlatTriangulation::<1, 1>::new(vec![p(0.0), p(1.0)], vec![vec![0, 1], vec![1, 0]]).is_err()
    );
    assert!(FlatTriangulation::<1, 1>::new(vec![p(f64::NAN), p(1.0)], vec![vec![0, 1]]).is_err());
    // Wrong number of cell vertices for DIM.
    assert!(
        FlatTriangulation::<2, 2>::new(
            vec![Point([0.0, 0.0]), Point([1.0, 0.0])],
            vec![vec![0, 1]]
        )
        .is_err()
    );
    // Non-manifold vertex in 1D (three cells meet at vertex 1).
    assert!(
        FlatTriangulation::<1, 1>::new(
            vec![p(0.0), p(1.0), p(2.0), p(3.0)],
            vec![vec![0, 1], vec![1, 2], vec![1, 3]]
        )
        .is_err()
    );
    // Non-manifold edge in 2D (three quads share edge {0, 1}).
    assert!(
        FlatTriangulation::<2, 2>::new(
            vec![
                Point([0.0, 0.0]),
                Point([1.0, 0.0]),
                Point([0.0, 1.0]),
                Point([1.0, 1.0]),
                Point([0.0, -1.0]),
                Point([1.0, -1.0]),
                Point([0.0, 2.0]),
                Point([1.0, 2.0]),
            ],
            vec![vec![0, 1, 2, 3], vec![0, 1, 4, 5], vec![0, 1, 6, 7]]
        )
        .is_err()
    );
    // DIM = 0 is outside the supported hypercube range.
    assert!(FlatTriangulation::<0, 0>::new(vec![Point([])], vec![vec![0]]).is_err());
    // SPACEDIM must be at least DIM.
    assert!(FlatTriangulation::<2, 1>::new(vec![Point([0.0])], vec![vec![0, 0, 0, 0]]).is_err());
}

#[test]
fn embedded_triangulation_keeps_topology_in_dim_and_geometry_in_spacedim() {
    // Unit square embedded in the plane z = 2 of 3D space.
    let mut tria = FlatTriangulation::<2, 3>::new(
        vec![
            Point([0.0, 0.0, 2.0]),
            Point([1.0, 0.0, 2.0]),
            Point([0.0, 1.0, 2.0]),
            Point([1.0, 1.0, 2.0]),
        ],
        vec![vec![0, 1, 2, 3]],
    )
    .unwrap();
    tria.refine_uniformly().unwrap();

    assert_eq!(tria.n_active_cells(), 4);
    assert_eq!(tria.n_vertices(), 9);
    assert_eq!(tria.n_faces(), 12);

    let center = Point([0.5, 0.5, 2.0]);
    assert_eq!(
        (0..tria.n_vertices())
            .filter(|&index| *tria.vertex_point(VertexId::from_index(index)).unwrap() == center)
            .count(),
        1
    );
    for index in 0..tria.n_vertices() {
        let point = tria.vertex_point(VertexId::from_index(index)).unwrap();
        assert_eq!(point.0[2], 2.0, "embedded vertices stay on the plane");
    }

    let geometry = tria.cell_geometry_at(CellId::from_index(1)).unwrap();
    assert_eq!(geometry.cell_index, 1);
    assert_eq!(geometry.vertices.len(), 4);
    assert_eq!(geometry.vertices[0].0.len(), 3);

    // 1D line embedded in 3D: the midpoint is the average of the endpoints.
    let mut line = FlatTriangulation::<1, 3>::new(
        vec![Point([0.0, 0.0, 0.0]), Point([2.0, 2.0, 2.0])],
        vec![vec![0, 1]],
    )
    .unwrap();
    line.refine_uniformly().unwrap();
    assert_eq!(line.n_vertices(), 3);
    assert_eq!(
        *line.vertex_point(VertexId::from_index(2)).unwrap(),
        Point([1.0, 1.0, 1.0])
    );
}

fn trait_summary<M: Triangulation<2>>(mesh: &M) -> (usize, usize, usize, usize) {
    (
        mesh.n_active_cells(),
        mesh.n_vertices(),
        mesh.cell_edges(0).unwrap().len(),
        mesh.cell_faces(0).unwrap().len(),
    )
}

#[test]
fn flat_triangulation_satisfies_the_triangulation_trait() {
    let mut tria = unit::<2>();
    tria.refine_uniformly().unwrap();

    assert_eq!(trait_summary(&tria), (4, 9, 4, 4));
    assert_eq!(Triangulation::boundary_faces(&tria).len(), 8);

    let geometry = Triangulation::cell_geometry(&tria, 0).unwrap();
    assert_eq!(geometry.cell_index, 0);
    assert_eq!(geometry.vertex_ids.len(), 4);
    assert_eq!(geometry.vertices.len(), 4);

    let line = unit::<1>();
    assert!(Triangulation::cell_edges(&line, 0).unwrap().is_empty());
    let hex = unit::<3>();
    assert_eq!(Triangulation::cell_edges(&hex, 0).unwrap().len(), 12);
    assert_eq!(Triangulation::cell_faces(&hex, 0).unwrap().len(), 6);
}

#[test]
fn iterators_visit_each_entity_once() {
    let mut tria = unit::<3>();
    tria.refine_uniformly().unwrap();

    let active = active_cells(&tria);
    assert_eq!(active.len(), tria.n_active_cells());
    assert_eq!(
        active.iter().copied().collect::<BTreeSet<_>>().len(),
        active.len()
    );

    let all: Vec<CellId> = tria.cell_ids().collect();
    assert_eq!(all.len(), tria.n_cells());

    let faces: Vec<FaceId> = tria.face_ids().collect();
    assert_eq!(faces.len(), tria.n_faces());
    assert_eq!(
        faces.iter().copied().collect::<BTreeSet<_>>().len(),
        faces.len()
    );

    let boundary: Vec<FaceId> = tria.boundary_face_ids().collect();
    assert_eq!(boundary.len(), 24);
    assert!(
        boundary
            .iter()
            .all(|&face| tria.face_is_boundary(face).unwrap())
    );

    for level in 0..tria.n_levels() {
        assert_eq!(tria.cells_on_level(level).count(), 8usize.pow(level as u32));
    }

    for cell in tria.active_cell_ids() {
        let cell_faces = tria.cell_face_ids(cell).unwrap();
        assert_eq!(cell_faces.len(), 6);
        assert_eq!(cell_faces.iter().copied().collect::<BTreeSet<_>>().len(), 6);
        for face in cell_faces {
            assert!(tria.face_cell_ids(*face).unwrap().contains(&cell));
        }
    }
}
