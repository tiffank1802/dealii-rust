//! Adaptive local refinement tests for
//! [`dealii_rust_v2::grid::FlatTriangulation`]: selective cell refinement,
//! deal.II-style 1-irregularity propagation, coarse/fine face relations,
//! hanging vertices, boundary/material/subdomain id preservation in 2D/3D,
//! and transactional rejection of invalid or inactive cell ids.

use std::collections::BTreeSet;

use dealii_rust_v2::base::Point;
use dealii_rust_v2::grid::{CellId, FaceId, FlatTriangulation, VertexId};

/// Structured conforming quad grid of `nx` by `ny` cells on the unit square.
///
/// Cell `(x, y)` has id `y * nx + x`; vertices use canonical local order
/// (bit 0 is the upper x end, bit 1 the upper y end).
fn quad_grid(nx: usize, ny: usize) -> FlatTriangulation<2, 2> {
    let stride = nx + 1;
    let mut vertices = Vec::with_capacity(stride * (ny + 1));
    for y in 0..=ny {
        for x in 0..=nx {
            vertices.push(Point([x as f64 / nx as f64, y as f64 / ny as f64]));
        }
    }
    let mut cells = Vec::with_capacity(nx * ny);
    for y in 0..ny {
        for x in 0..nx {
            let base = y * stride + x;
            cells.push(vec![base, base + 1, base + stride, base + stride + 1]);
        }
    }
    FlatTriangulation::new(vertices, cells).expect("structured quad grid")
}

/// Structured conforming hex grid of `n^3` cells on the unit cube.
///
/// Cell `(x, y, z)` has id `z * n * n + y * n + x`; local vertex `v` has bit
/// `k` set when it is the upper end of axis `k`.
fn hex_grid(n: usize) -> FlatTriangulation<3, 3> {
    let stride = n + 1;
    let plane = stride * stride;
    let mut vertices = Vec::with_capacity(plane * (n + 1));
    for z in 0..=n {
        for y in 0..=n {
            for x in 0..=n {
                vertices.push(Point([
                    x as f64 / n as f64,
                    y as f64 / n as f64,
                    z as f64 / n as f64,
                ]));
            }
        }
    }
    let mut cells = Vec::with_capacity(n * n * n);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let base = z * plane + y * stride + x;
                let mut cell = Vec::with_capacity(8);
                for local in 0..8 {
                    let dx = local & 1;
                    let dy = (local >> 1) & 1;
                    let dz = (local >> 2) & 1;
                    cell.push(base + dx + dy * stride + dz * plane);
                }
                cells.push(cell);
            }
        }
    }
    FlatTriangulation::new(vertices, cells).expect("structured hex grid")
}

/// Asserts the deal.II 1-irregularity invariant: any two active cells that
/// share part of a face differ by at most one refinement level.
fn assert_one_irregular<const DIM: usize>(tria: &FlatTriangulation<DIM, DIM>) {
    for face in tria.face_ids() {
        for &cell in tria.face_cell_ids(face).unwrap() {
            for neighbor in tria.face_neighbor_cell_ids(face).unwrap() {
                let difference = tria
                    .cell_level(cell)
                    .unwrap()
                    .abs_diff(tria.cell_level(neighbor).unwrap());
                assert!(
                    difference <= 1,
                    "face {face:?} joins {cell:?} and {neighbor:?} across {difference} levels"
                );
            }
        }
    }
}

/// Snapshot of the externally visible mesh state, used to prove that a failed
/// refinement left the triangulation untouched.
fn snapshot<const DIM: usize>(
    tria: &FlatTriangulation<DIM, DIM>,
) -> (usize, usize, usize, usize, usize, Vec<CellId>) {
    (
        tria.n_cells(),
        tria.n_active_cells(),
        tria.n_vertices(),
        tria.n_faces(),
        tria.n_levels(),
        tria.active_cell_ids().collect(),
    )
}

#[test]
fn refining_one_interior_quad_creates_four_children() {
    let mut tria = quad_grid(3, 3);
    let center = CellId::from_index(4);

    let refined = tria.refine_cells(&[center]).unwrap();
    assert_eq!(refined, vec![center]);
    assert_eq!(tria.n_active_cells(), 12);
    assert_eq!(tria.n_cells(), 13);
    assert_eq!(tria.n_levels(), 2);

    assert!(!tria.cell_is_active(center).unwrap());
    assert_eq!(tria.cell_level(center).unwrap(), 0);
    let children = tria.cell_children(center).unwrap().to_vec();
    assert_eq!(children.len(), 4);
    for &child in &children {
        assert_eq!(tria.cell_parent(child).unwrap(), Some(center));
        assert_eq!(tria.cell_level(child).unwrap(), 1);
        assert!(tria.cell_is_active(child).unwrap());
        assert!(tria.cell_children(child).unwrap().is_empty());
    }

    // Each of the four faces of the refined cell is split into two hanging
    // subfaces; both subfaces point back at the coarse face and at the
    // unrefined neighbor cell.
    let mut split_faces = 0;
    let mut hanging_points = Vec::new();
    for face in tria.face_ids() {
        if !tria.face_has_children(face).unwrap() {
            continue;
        }
        split_faces += 1;
        let subfaces = tria.face_subface_ids(face).unwrap().to_vec();
        assert_eq!(subfaces.len(), 2);
        let hanging = tria.face_hanging_vertex_ids(face).unwrap();
        assert_eq!(hanging.len(), 1);
        for vertex in hanging {
            hanging_points.push(tria.vertex_point(vertex).unwrap().0);
        }
        for subface in subfaces {
            assert_eq!(tria.face_superface_id(subface).unwrap(), Some(face));
            assert_eq!(tria.face_cell_ids(subface).unwrap().len(), 1);
            assert!(!tria.face_is_boundary(subface).unwrap());
            let direct = tria.face_cell_ids(subface).unwrap()[0];
            let neighbors = tria.face_neighbor_cell_ids(subface).unwrap();
            assert_eq!(neighbors.len(), 2);
            assert!(neighbors.contains(&direct));
            assert!(neighbors.iter().any(|&cell| cell != direct));
        }
    }
    assert_eq!(split_faces, 4);

    let third = 1.0 / 3.0;
    let half = 0.5;
    let mut expected = vec![
        [third, half],
        [2.0 * third, half],
        [half, third],
        [half, 2.0 * third],
    ];
    assert_eq!(hanging_points.len(), expected.len());
    for actual in hanging_points {
        let position = expected
            .iter()
            .position(|candidate| {
                (candidate[0] - actual[0]).abs() < 1e-12 && (candidate[1] - actual[1]).abs() < 1e-12
            })
            .expect("hanging vertex is a face midpoint");
        expected.swap_remove(position);
    }
}

#[test]
fn one_irregularity_propagates_refinement_to_a_coarser_neighbor() {
    // Three quads in a row: 0 | 1 | 2. Refining both outer cells leaves the
    // middle cell with one hanging vertex per side, which is still legal.
    let mut tria = quad_grid(3, 1);
    let left = CellId::from_index(0);
    let middle = CellId::from_index(1);
    let right = CellId::from_index(2);
    tria.refine_cells(&[left, right]).unwrap();
    assert_eq!(tria.n_active_cells(), 9);
    assert!(tria.cell_is_active(middle).unwrap());
    assert_eq!(tria.cell_level(middle).unwrap(), 0);
    assert_one_irregular(&tria);

    // Refining the children that touch the middle cell would put a second
    // hanging vertex on the same line unless the middle cell is refined too.
    let mut marked = Vec::new();
    for &child in tria.cell_children(left).unwrap() {
        if tria.cell_neighbor_ids(child, 1).unwrap().contains(&middle) {
            marked.push(child);
        }
    }
    for &child in tria.cell_children(right).unwrap() {
        // Canonical 2D face order (`2 * axis + side`): local face 0 is
        // `x = 0`, the side touching the middle cell.
        if tria.cell_neighbor_ids(child, 0).unwrap().contains(&middle) {
            marked.push(child);
        }
    }
    assert_eq!(marked.len(), 4);

    let refined = tria.refine_cells(&marked).unwrap();
    assert!(refined.contains(&middle), "1-irregularity must propagate");
    assert_eq!(
        refined.iter().copied().collect::<BTreeSet<_>>(),
        marked
            .iter()
            .copied()
            .chain([middle])
            .collect::<BTreeSet<_>>()
    );
    assert!(!tria.cell_is_active(middle).unwrap());
    for &child in tria.cell_children(middle).unwrap() {
        assert_eq!(tria.cell_level(child).unwrap(), 1);
    }
    assert_one_irregular(&tria);
}

#[test]
fn coarse_and_fine_faces_report_each_other() {
    let mut tria = quad_grid(2, 1);
    let left = CellId::from_index(0);
    let right = CellId::from_index(1);
    tria.refine_cells(&[left]).unwrap();
    assert_eq!(tria.n_active_cells(), 5);

    let coarse: Vec<FaceId> = tria
        .face_ids()
        .filter(|&face| tria.face_has_children(face).unwrap())
        .collect();
    assert_eq!(coarse.len(), 1);
    let coarse = coarse[0];
    assert_eq!(tria.face_cell_ids(coarse).unwrap(), &[right]);
    assert!(!tria.face_is_boundary(coarse).unwrap());

    let subfaces = tria.face_subface_ids(coarse).unwrap().to_vec();
    assert_eq!(subfaces.len(), 2);
    let hanging = tria.face_hanging_vertex_ids(coarse).unwrap();
    assert_eq!(hanging.len(), 1);
    assert_eq!(*tria.vertex_point(hanging[0]).unwrap(), Point([0.5, 0.5]));

    for subface in subfaces {
        assert_eq!(tria.face_superface_id(subface).unwrap(), Some(coarse));
        assert_eq!(tria.face_cell_ids(subface).unwrap().len(), 1);
        let fine = tria.face_cell_ids(subface).unwrap()[0];
        let neighbors = tria.face_neighbor_cell_ids(subface).unwrap();
        assert_eq!(neighbors, {
            let mut sorted = vec![right, fine];
            sorted.sort_unstable();
            sorted
        });
        assert_eq!(
            tria.cell_neighbor_ids(fine, {
                let mut local = None;
                for candidate in 0..4 {
                    if tria.cell_face_id(fine, candidate).unwrap() == subface {
                        local = Some(candidate);
                    }
                }
                local.expect("subface belongs to the fine cell")
            })
            .unwrap(),
            vec![right]
        );
    }

    // Refining the coarse side reuses the subfaces and their midpoint instead
    // of duplicating them, so the interface becomes conforming.
    tria.refine_cells(&[right]).unwrap();
    let midpoint = Point([0.5, 0.5]);
    let duplicates = (0..tria.n_vertices())
        .filter(|&index| *tria.vertex_point(VertexId::from_index(index)).unwrap() == midpoint)
        .count();
    assert_eq!(duplicates, 1);
    assert_one_irregular(&tria);
}

#[test]
fn boundary_material_and_subdomain_ids_survive_local_refinement() {
    let mut tria = quad_grid(3, 3);

    // Boundary ids by plane: x-low 11, x-high 21, y-low 12, y-high 22.
    for face in tria.boundary_face_ids().collect::<Vec<_>>() {
        let vertices = tria.face_vertex_ids(face).unwrap().to_vec();
        let points: Vec<[f64; 2]> = vertices
            .iter()
            .map(|&vertex| tria.vertex_point(VertexId::from_index(vertex)).unwrap().0)
            .collect();
        let id = if points.iter().all(|p| p[0] == 0.0) {
            11
        } else if points.iter().all(|p| p[0] == 1.0) {
            21
        } else if points.iter().all(|p| p[1] == 0.0) {
            12
        } else {
            22
        };
        tria.set_boundary_id(face, id).unwrap();
    }

    let center = CellId::from_index(4);
    let corner = CellId::from_index(0);
    let far_corner = CellId::from_index(8);
    tria.set_material_id(center, 5).unwrap();
    tria.set_subdomain_id(center, 3).unwrap();
    tria.set_material_id(corner, 7).unwrap();

    tria.refine_cells(&[center, far_corner]).unwrap();
    assert_eq!(tria.n_active_cells(), 15);

    for &child in tria.cell_children(center).unwrap() {
        assert_eq!(tria.material_id(child).unwrap(), 5);
        assert_eq!(tria.subdomain_id(child).unwrap(), 3);
    }
    assert!(tria.cell_is_active(corner).unwrap());
    assert_eq!(tria.material_id(corner).unwrap(), 7);
    assert_eq!(tria.subdomain_id(corner).unwrap(), 0);

    for face in tria.boundary_face_ids().collect::<Vec<_>>() {
        let vertices = tria.face_vertex_ids(face).unwrap().to_vec();
        let points: Vec<[f64; 2]> = vertices
            .iter()
            .map(|&vertex| tria.vertex_point(VertexId::from_index(vertex)).unwrap().0)
            .collect();
        let expected = if points.iter().all(|p| p[0] == 0.0) {
            11
        } else if points.iter().all(|p| p[0] == 1.0) {
            21
        } else if points.iter().all(|p| p[1] == 0.0) {
            12
        } else if points.iter().all(|p| p[1] == 1.0) {
            22
        } else {
            panic!("boundary face off the boundary: {points:?}");
        };
        assert_eq!(tria.boundary_id(face).unwrap(), expected, "face {face:?}");
    }
}

#[test]
fn refining_one_interior_hex_creates_eight_children() {
    let mut tria = hex_grid(3);
    let center = CellId::from_index(13); // (x, y, z) = (1, 1, 1)

    let refined = tria.refine_cells(&[center]).unwrap();
    assert_eq!(refined, vec![center]);
    assert_eq!(tria.n_active_cells(), 34);
    assert_eq!(tria.n_levels(), 2);
    assert_eq!(tria.cell_children(center).unwrap().len(), 8);
    for &child in tria.cell_children(center).unwrap() {
        assert_eq!(tria.cell_parent(child).unwrap(), Some(center));
        assert_eq!(tria.cell_level(child).unwrap(), 1);
    }

    let mut split_faces = 0;
    for face in tria.face_ids() {
        if !tria.face_has_children(face).unwrap() {
            continue;
        }
        split_faces += 1;
        let subfaces = tria.face_subface_ids(face).unwrap();
        assert_eq!(subfaces.len(), 4);
        assert_eq!(tria.face_hanging_vertex_ids(face).unwrap().len(), 5);
        for &subface in subfaces {
            assert_eq!(tria.face_superface_id(subface).unwrap(), Some(face));
            assert_eq!(tria.face_cell_ids(subface).unwrap().len(), 1);
        }
    }
    assert_eq!(split_faces, 6);
    assert_one_irregular(&tria);
}

#[test]
fn invalid_or_inactive_cell_ids_are_rejected_transactionally() {
    let mut tria = quad_grid(2, 2);
    let before = snapshot(&tria);

    assert!(tria.refine_cells(&[CellId::from_index(999)]).is_err());
    assert_eq!(snapshot(&tria), before);

    tria.refine_cells(&[CellId::from_index(0)]).unwrap();
    let refined = snapshot(&tria);

    // The refined parent is no longer active.
    assert!(tria.refine_cells(&[CellId::from_index(0)]).is_err());
    assert_eq!(snapshot(&tria), refined);

    // A batch with one invalid id refines nothing at all.
    assert!(
        tria.refine_cells(&[CellId::from_index(1), CellId::from_index(999)])
            .is_err()
    );
    assert_eq!(snapshot(&tria), refined);

    // An empty mark list is a no-op, not an error.
    assert_eq!(tria.refine_cells(&[]).unwrap(), Vec::new());
    assert_eq!(snapshot(&tria), refined);
}

#[test]
fn repeated_local_refinement_stays_one_irregular() {
    let mut tria = quad_grid(3, 3);
    let center = CellId::from_index(4);
    tria.refine_cells(&[center]).unwrap();

    // Refining one child forces its level-0 neighbors to level 1 so that no
    // line ever holds two hanging vertices.
    let child = tria.cell_children(center).unwrap()[0];
    let refined = tria.refine_cells(&[child]).unwrap();
    assert!(refined.len() > 1, "coarser neighbors must be propagated");
    assert_one_irregular(&tria);

    // A global refinement afterwards still works and stays consistent.
    tria.refine_uniformly().unwrap();
    assert_one_irregular(&tria);
    for cell in tria.cell_ids() {
        if tria.cell_is_active(cell).unwrap() {
            assert!(tria.cell_children(cell).unwrap().is_empty());
        } else {
            assert_eq!(tria.cell_children(cell).unwrap().len(), 4);
        }
    }
}

#[test]
fn local_refinement_works_on_line_meshes_too() {
    let mut tria = FlatTriangulation::<1, 1>::new(
        vec![Point([0.0]), Point([0.5]), Point([1.0])],
        vec![vec![0, 1], vec![1, 2]],
    )
    .unwrap();
    let first = CellId::from_index(0);
    let refined = tria.refine_cells(&[first]).unwrap();
    assert_eq!(refined, vec![first]);
    assert_eq!(tria.n_active_cells(), 3);
    assert_eq!(tria.cell_children(first).unwrap().len(), 2);
    // No 1-irregularity propagation in 1D: deal.II allows arbitrary level
    // differences across a shared vertex.
    let child = tria.cell_children(first).unwrap()[0];
    tria.refine_cells(&[child]).unwrap();
    assert_eq!(tria.n_active_cells(), 4);
}
