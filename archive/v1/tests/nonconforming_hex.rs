//! RFC-0007 §7 contract tests: hexahedral Q1 nonconforming topology and
//! constrained solve (ADR-0010 D3–D6).
//!
//! Every assertion goes through the public API. The fourth test includes the
//! step-8 solve example as a module so it exercises the real ADR-0007 D3 guard,
//! not a copy of it. Any L2 error check uses direct `hex_degree_5()` cell
//! quadrature through `TrilinearHex` and `hex::shape_values`.

use dealii_rust::{
    base::{Point2, Point3},
    grid::{
        CellId, HexHangingNode, HexMasters, NonconformingHexMesh, NonconformingHexRefinement,
        NonconformingHexRefinementHistory, VertexId,
    },
    hex::{self, HexMesh, TrilinearHex, HEX_EDGE_VERTICES, HEX_FACE_VERTICES},
    lac::{conjugate_gradient, CgOptions},
    quadrature::{hex_degree_5, square_degree_5},
};
use std::collections::BTreeSet;

#[path = "../examples/poisson_hex_nonconforming_adaptive.rs"]
mod hex_example;

fn p(x: f64, y: f64, z: f64) -> Point3 {
    Point3::new(x, y, z).unwrap()
}

fn close_to(actual: f64, expected: f64, tolerance: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{}: {} != {} (tol {})",
        context,
        actual,
        expected,
        tolerance
    );
}

fn close_point(actual: Point3, expected: Point3, tolerance: f64, context: &str) {
    close_to(actual.x, expected.x, tolerance, context);
    close_to(actual.y, expected.y, tolerance, context);
    close_to(actual.z, expected.z, tolerance, context);
}

fn edge_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn face_key(mut face: [VertexId; 4]) -> [VertexId; 4] {
    face.sort();
    face
}

fn warp(x: f64, y: f64, z: f64) -> Point3 {
    p(x + 0.05 * y * z, y + 0.1 * x * z, z + 0.15 * x * y)
}

/// Two warped hexahedra along x (`[0,1]x[0,1]x[0,1]` and `[1,2]x[0,1]x[0,1]`)
/// sharing the warped face at `i = 1`.
fn two_cell_warped() -> HexMesh {
    let mut vertices = Vec::with_capacity(12);
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..3 {
                vertices.push(warp(i as f64, j as f64, k as f64));
            }
        }
    }
    let idx = |i: usize, j: usize, k: usize| VertexId((k * 2 + j) * 3 + i);
    let mut cells = Vec::with_capacity(2);
    for i in 0..2 {
        cells.push([
            idx(i, 0, 0),
            idx(i + 1, 0, 0),
            idx(i + 1, 1, 0),
            idx(i, 1, 0),
            idx(i, 0, 1),
            idx(i + 1, 0, 1),
            idx(i + 1, 1, 1),
            idx(i, 1, 1),
        ]);
    }
    HexMesh::new(vertices, cells).unwrap()
}

fn cell_map(mesh: &NonconformingHexMesh, cell: [VertexId; 8]) -> TrilinearHex {
    TrilinearHex::new([
        mesh.vertices[cell[0].0],
        mesh.vertices[cell[1].0],
        mesh.vertices[cell[2].0],
        mesh.vertices[cell[3].0],
        mesh.vertices[cell[4].0],
        mesh.vertices[cell[5].0],
        mesh.vertices[cell[6].0],
        mesh.vertices[cell[7].0],
    ])
    .unwrap()
}

fn exact_example(point: Point3) -> f64 {
    point.x * (1.0 - point.x) * point.y * (1.0 - point.y) * point.z * (1.0 - point.z)
}

fn source_example(point: Point3) -> f64 {
    let gx = point.x * (1.0 - point.x);
    let gy = point.y * (1.0 - point.y);
    let gz = point.z * (1.0 - point.z);
    2.0 * (gy * gz + gx * gz + gx * gy)
}

fn direct_l2_example(mesh: &NonconformingHexMesh, u: &[f64]) -> f64 {
    let quadrature = hex_degree_5();
    let mut sum = 0.0;
    for &cell in &mesh.cells {
        let map = cell_map(mesh, cell);
        for sample in quadrature.iter() {
            let physical = map.map(sample.point).unwrap();
            let det = map.determinant(sample.point).unwrap();
            let shapes = hex::shape_values(sample.point);
            let u_h: f64 = (0..8).map(|j| shapes[j] * u[cell[j].0]).sum();
            let err = u_h - exact_example(physical);
            sum += sample.weight * det * err * err;
        }
    }
    sum.sqrt()
}

fn interior_cell_from_hex_mesh(parent: &HexMesh) -> CellId {
    let boundary: BTreeSet<VertexId> = parent.boundary_vertices().iter().copied().collect();
    parent
        .cells()
        .iter()
        .position(|cell| cell.iter().all(|v| !boundary.contains(v)))
        .map(CellId)
        .expect("no strictly interior parent cell")
}

/// 1. A one-sided split warped face yields exactly one four-master face-centre
/// rule (`HexMasters::Face([a, b, c, d])`), rejects two-diagonal-corner,
/// two-master and missing-split-face mutations, and enforces C0 trace
/// continuity across the warped interface on a crafted reduced vector.
#[test]
fn hex_face_centre_is_four_master_slave_on_one_sided_split() {
    let parent = two_cell_warped();
    let level = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();

    // Exactly one four-master face-centre rule exists on the shared warped face.
    let face_rules: Vec<HexHangingNode> = mesh
        .hanging
        .iter()
        .copied()
        .filter(|h| matches!(h.masters, HexMasters::Face(_)))
        .collect();
    assert_eq!(
        face_rules.len(),
        1,
        "expected exactly one four-master face rule, got {:?}",
        face_rules
    );
    let face_rule = face_rules[0];
    let sorted_corners = match face_rule.masters {
        HexMasters::Face(corners) => corners,
        HexMasters::Edge(_) => unreachable!(),
    };
    let mut distinct = sorted_corners;
    distinct.sort();
    assert!(
        distinct.windows(2).all(|pair| pair[0] != pair[1]),
        "face corners must be four distinct vertices: {:?}",
        sorted_corners
    );

    // On the warped face, opposite diagonal sums a+c and b+d differ geometrically.
    let cyclic = mesh.face_centre_parents[&face_rule.vertex];
    let pa = mesh.vertices[cyclic[0].0];
    let pb = mesh.vertices[cyclic[1].0];
    let pc = mesh.vertices[cyclic[2].0];
    let pd = mesh.vertices[cyclic[3].0];
    let diag_ac = p(pa.x + pc.x, pa.y + pc.y, pa.z + pc.z);
    let diag_bd = p(pb.x + pd.x, pb.y + pd.y, pb.z + pd.z);
    let diag_diff = ((diag_ac.x - diag_bd.x).powi(2)
        + (diag_ac.y - diag_bd.y).powi(2)
        + (diag_ac.z - diag_bd.z).powi(2))
    .sqrt();
    assert!(
        diag_diff > 1e-2,
        "shared face is not warped enough: a+c={:?}, b+d={:?}",
        diag_ac,
        diag_bd
    );

    // Guard checks on mutated clones:
    // (a) replacing face rule with a two-diagonal-corner Edge rule yields Err.
    let mut two_diag_edge = mesh.clone();
    let face_pos = two_diag_edge
        .hanging
        .iter()
        .position(|h| h.vertex == face_rule.vertex)
        .unwrap();
    let (da, dc) = edge_key(cyclic[0], cyclic[2]);
    two_diag_edge.hanging[face_pos].masters = HexMasters::Edge([da, dc]);
    assert!(
        two_diag_edge.validate().is_err(),
        "two-diagonal-corner Edge rule on face centre was accepted"
    );

    // (b) replacing face rule with repeated corners in Face yields Err.
    let mut repeated_face = mesh.clone();
    let mut bad_face = [cyclic[0], cyclic[0], cyclic[1], cyclic[2]];
    bad_face.sort();
    repeated_face.hanging[face_pos].masters = HexMasters::Face(bad_face);
    assert!(
        repeated_face.validate().is_err(),
        "repeated-corner Face rule was accepted"
    );

    // (c) replacing face rule with a two-master adjacent-edge rule yields Err.
    let mut two_adj_edge = mesh.clone();
    let (ea, eb) = edge_key(cyclic[0], cyclic[1]);
    two_adj_edge.hanging[face_pos].masters = HexMasters::Edge([ea, eb]);
    assert!(
        two_adj_edge.validate().is_err(),
        "two-master edge-style rule on face centre was accepted"
    );

    // (d) dropping the split face rule from `hanging` yields Err.
    let mut dropped_rule = mesh.clone();
    dropped_rule.hanging.remove(face_pos);
    assert!(
        dropped_rule.validate().is_err(),
        "dropping split face rule from hanging was accepted"
    );

    // (e) removing the `face_splits` entry while keeping the rule yields Err.
    let mut missing_face_split = mesh.clone();
    assert!(missing_face_split.face_splits.remove(&face_key(cyclic)));
    assert!(
        missing_face_split.validate().is_err(),
        "removing face_splits entry while keeping hanging rule was accepted"
    );

    // Valid hanging_constraints() + close() + crafted reduced vector where
    // the 4-corner mean differs sharply from both 2-diagonal-corner means.
    let closed = level.hanging_constraints().unwrap().close().unwrap();
    let corner_values = [1.0_f64, 3.0, 2.0, 10.0];
    let four_mean = corner_values.iter().sum::<f64>() / 4.0;
    let diag1_mean = 0.5 * (corner_values[0] + corner_values[2]);
    let diag2_mean = 0.5 * (corner_values[1] + corner_values[3]);
    assert!((four_mean - diag1_mean).abs() > 2.0);
    assert!((four_mean - diag2_mean).abs() > 2.0);

    let mut reduced = vec![0.0_f64; closed.free_dofs().len()];
    for (i, slot) in reduced.iter_mut().enumerate() {
        *slot = 0.25 + 0.07 * (i as f64);
    }
    for (slot, &corner) in cyclic.iter().enumerate() {
        let pos = closed
            .free_dofs()
            .iter()
            .position(|&d| d == corner.0)
            .expect("face corner must be a free DoF");
        reduced[pos] = corner_values[slot];
    }
    let u = closed.reconstruct(&reduced).unwrap();
    close_to(
        u[face_rule.vertex.0],
        four_mean,
        1e-12,
        "face centre must equal four-corner mean",
    );

    // Direct trace continuity across the one-sided split warped face via
    // `square_degree_5()`, `TrilinearHex`, and `hex::shape_values`.
    // Parent CellId(0) had face xi=1; unrefined CellId(1) became the sole
    // unrefined cell with parent_cell == CellId(1) sharing that face at xi=0.
    let coarse_cell_id = (0..mesh.cells.len())
        .find(|&idx| level.parent_cell(CellId(idx)).unwrap() == CellId(1))
        .expect("unrefined neighbour cell missing");
    let coarse_cell = mesh.cells[coarse_cell_id];
    let coarse_map = cell_map(mesh, coarse_cell);

    // Identify the four fine children of CellId(0) touching the shared face
    // (those are octants 1, 2, 5, 6 in `NonconformingHexRefinement::children`,
    // covering `(eta, zeta)` quadrants `(0..0.5, 0..0.5)`, `(0.5..1, 0..0.5)`,
    // `(0..0.5, 0.5..1)`, `(0.5..1, 0.5..1)` on `xi = 1`).
    let children = level.children(CellId(0)).unwrap();
    let fine_quadrants: [(usize, f64, f64); 4] =
        [(1, 0.0, 0.0), (2, 0.5, 0.0), (5, 0.0, 0.5), (6, 0.5, 0.5)];
    let face_quadrature = square_degree_5();
    let mut face_l2_jump_sq = 0.0;
    for &(octant, eta0, zeta0) in &fine_quadrants {
        let fine_cell = mesh.cells[children[octant].0];
        let fine_map = cell_map(mesh, fine_cell);
        for Point2 { x: s, y: t } in face_quadrature.iter().map(|qp| qp.point) {
            let fine_ref = p(1.0, s, t);
            let coarse_ref = p(0.0, eta0 + 0.5 * s, zeta0 + 0.5 * t);
            let fine_phys = fine_map.map(fine_ref).unwrap();
            let coarse_phys = coarse_map.map(coarse_ref).unwrap();
            close_point(
                fine_phys,
                coarse_phys,
                1e-12,
                "fine/coarse physical point on warped split face",
            );
            let fine_shapes = hex::shape_values(fine_ref);
            let coarse_shapes = hex::shape_values(coarse_ref);
            let u_fine: f64 = (0..8).map(|j| fine_shapes[j] * u[fine_cell[j].0]).sum();
            let u_coarse: f64 = (0..8).map(|j| coarse_shapes[j] * u[coarse_cell[j].0]).sum();
            close_to(
                u_fine,
                u_coarse,
                1e-12,
                "C0 trace continuity across one-sided warped split face",
            );
            let diff = u_fine - u_coarse;
            face_l2_jump_sq += diff * diff;
        }
    }
    close_to(
        face_l2_jump_sq.sqrt(),
        0.0,
        1e-12,
        "total L2 jump across split warped face",
    );

    // Also evaluate `hex_degree_5()` on the coarse neighbour and fine children
    // to confirm finite positive Jacobians and valid Q1 trace values.
    let vol_quadrature = hex_degree_5();
    for cell_id in [
        CellId(coarse_cell_id),
        children[1],
        children[2],
        children[5],
        children[6],
    ] {
        let cell = mesh.cells[cell_id.0];
        let map = cell_map(mesh, cell);
        for qp in vol_quadrature.iter() {
            let det = map.determinant(qp.point).unwrap();
            assert!(det.is_finite() && det > 0.0);
            let shapes = hex::shape_values(qp.point);
            let val: f64 = (0..8).map(|j| shapes[j] * u[cell[j].0]).sum();
            assert!(val.is_finite());
        }
    }
}

/// 2. After refining one hex into eight, the cell centre is a free interior
/// DoF (never a slave), a crafted centre value differing from the
/// eight-corner mean survives `reconstruct`, and injecting any rule targeting
/// the cell centre yields `Err`.
#[test]
fn hex_cell_centre_never_a_slave() {
    let vertices: Vec<Point3> = hex::REFERENCE_CORNERS
        .iter()
        .map(|&c| warp(c.x, c.y, c.z))
        .collect();
    let parent = HexMesh::new(
        vertices,
        vec![[
            VertexId(0),
            VertexId(1),
            VertexId(2),
            VertexId(3),
            VertexId(4),
            VertexId(5),
            VertexId(6),
            VertexId(7),
        ]],
    )
    .unwrap();
    let level = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();

    assert_eq!(mesh.center_vertices().len(), 1);
    let centre = *mesh.center_vertices().iter().next().unwrap();
    assert!(
        !mesh.hanging.iter().any(|h| h.vertex == centre),
        "cell centre appeared in mesh.hanging"
    );

    let closed = level.hanging_constraints().unwrap().close().unwrap();
    assert!(
        closed.free_dofs().contains(&centre.0),
        "cell centre {:?} is missing from closed.free_dofs()",
        centre
    );

    let mut free = vec![0.0_f64; closed.free_dofs().len()];
    let mut corner_sum = 0.0;
    for (slot, &corner) in parent.cells()[0].iter().enumerate() {
        let val = 1.0 + 0.5 * (slot as f64);
        let pos = closed
            .free_dofs()
            .iter()
            .position(|&d| d == corner.0)
            .expect("parent corner must be a free DoF");
        free[pos] = val;
        corner_sum += val;
    }
    let eight_corner_mean = corner_sum / 8.0;
    let crafted_centre = eight_corner_mean + 5.0;
    let centre_pos = closed
        .free_dofs()
        .iter()
        .position(|&d| d == centre.0)
        .unwrap();
    free[centre_pos] = crafted_centre;

    let u = closed.reconstruct(&free).unwrap();
    close_to(
        u[centre.0],
        crafted_centre,
        1e-12,
        "crafted cell centre value must survive reconstruction unchanged",
    );
    assert!(
        (u[centre.0] - eight_corner_mean).abs() > 4.9,
        "cell centre collapsed toward eight-corner mean"
    );

    // Injecting an Edge rule targeting the cell centre yields Err.
    let mut edge_centre = mesh.clone();
    edge_centre.hanging.push(HexHangingNode {
        vertex: centre,
        masters: HexMasters::Edge([VertexId(0), VertexId(1)]),
    });
    let err_edge = edge_centre.validate().unwrap_err();
    assert!(
        format!("{}", err_edge).contains("cell centre"),
        "unexpected error for Edge rule targeting cell centre: {}",
        err_edge
    );
    assert!(NonconformingHexRefinementHistory::try_new(edge_centre).is_err());

    // Injecting a Face rule targeting the cell centre yields Err.
    let mut face_centre = mesh.clone();
    let face_corners = face_key([VertexId(0), VertexId(1), VertexId(2), VertexId(3)]);
    face_centre.hanging.push(HexHangingNode {
        vertex: centre,
        masters: HexMasters::Face(face_corners),
    });
    let err_face = face_centre.validate().unwrap_err();
    assert!(
        format!("{}", err_face).contains("cell centre"),
        "unexpected error for Face rule targeting cell centre: {}",
        err_face
    );
    assert!(NonconformingHexRefinementHistory::try_new(face_centre).is_err());
}

/// 3. Four split edges without `face_splits` are accepted with no face slave;
/// mutating each public split map, boundary list, `parent_cells`, and
/// `hanging` entry independently yields `Err` in both directions with distinct
/// missing/extra messages.
#[test]
fn hex_split_face_walk_and_bidirectional_validate_mutations() {
    // Non-converse: on a 3x3x2 grid, refine the four cells (1,0,0), (2,1,0),
    // (1,2,0), (0,1,0) surrounding cell (1,1,0). All four edges of the top
    // face z=1 of cell (1,1,0) are split by those neighbours while that face
    // itself is NOT in `face_splits`.
    let grid3 = HexMesh::unit_cube(3).unwrap();
    let cell_idx = |i: usize, j: usize, k: usize| CellId((k * 3 + j) * 3 + i);
    let ring_marks = [
        cell_idx(1, 0, 0),
        cell_idx(2, 1, 0),
        cell_idx(1, 2, 0),
        cell_idx(0, 1, 0),
    ];
    let ring = NonconformingHexRefinement::new(&grid3, &ring_marks).unwrap();
    let ring_mesh = ring.mesh();
    ring_mesh.validate().unwrap();
    let _ring_constraints = ring.hanging_constraints().unwrap().close().unwrap();

    let center_bottom = grid3.cells()[cell_idx(1, 1, 0).0];
    let top_local = HEX_FACE_VERTICES[5]; // zeta = 1
    let top_face = [
        center_bottom[top_local[0]],
        center_bottom[top_local[1]],
        center_bottom[top_local[2]],
        center_bottom[top_local[3]],
    ];
    let top_key = face_key(top_face);
    for i in 0..4 {
        let ek = edge_key(top_face[i], top_face[(i + 1) % 4]);
        assert!(
            ring_mesh.edge_splits.contains_key(&ek),
            "expected edge {:?} of unsplit face to be split by neighbour",
            ek
        );
    }
    assert!(
        !ring_mesh.face_splits.contains(&top_key),
        "four split edges must not imply a face_splits entry"
    );
    assert!(
        !ring_mesh
            .hanging
            .iter()
            .any(|h| matches!(h.masters, HexMasters::Face(c) if c == top_key)),
        "four split edges without face_splits must not create a face slave"
    );

    // Base mesh with edge splits, face splits, hanging slaves (edge + face),
    // and interior + boundary vertices for bidirectional mutation checks.
    let parent = HexMesh::unit_cube(2).unwrap();
    let level = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();

    // (1a) `edge_splits` missing vs `edge_midpoint_parents`
    let mut missing_edge_split = mesh.clone();
    let (&ek, _) = missing_edge_split.edge_splits.iter().next().unwrap();
    missing_edge_split.edge_splits.remove(&ek);
    assert!(missing_edge_split.validate().is_err());

    // (1b) `edge_splits` extra vs `edge_midpoint_parents` (missing inverse)
    let mut extra_edge_split = mesh.clone();
    let (&ek, &mid) = extra_edge_split.edge_splits.iter().next().unwrap();
    let _ = ek;
    extra_edge_split.edge_midpoint_parents.remove(&mid);
    assert!(extra_edge_split.validate().is_err());

    // (2a) `face_splits` missing vs `face_centre_parents`
    let mut missing_face_split = mesh.clone();
    let (&fc, &fc_corners) = missing_face_split
        .face_centre_parents
        .iter()
        .next()
        .unwrap();
    let _ = fc;
    assert!(missing_face_split.face_splits.remove(&face_key(fc_corners)));
    assert!(missing_face_split.validate().is_err());

    // (2b) `face_splits` extra vs `face_centre_parents` (missing inverse)
    let mut extra_face_split = mesh.clone();
    let (&fc, _) = extra_face_split.face_centre_parents.iter().next().unwrap();
    extra_face_split.face_centre_parents.remove(&fc);
    assert!(extra_face_split.validate().is_err());

    // (3) `face_splits` entry missing one of its four canonical `edge_splits`
    let mut face_missing_edge = mesh.clone();
    let unsplit_cell = face_missing_edge
        .cells
        .iter()
        .copied()
        .find(|c| {
            HEX_EDGE_VERTICES.iter().all(|e| {
                !face_missing_edge
                    .edge_splits
                    .contains_key(&edge_key(c[e[0]], c[e[1]]))
            })
        })
        .expect("expected an unrefined cell with unsplit edges");
    let fl = HEX_FACE_VERTICES[5];
    let bad_cyclic = [
        unsplit_cell[fl[0]],
        unsplit_cell[fl[1]],
        unsplit_cell[fl[2]],
        unsplit_cell[fl[3]],
    ];
    let new_centre_id = VertexId(face_missing_edge.vertices.len());
    let mut mean = [0.0; 3];
    for &v in &bad_cyclic {
        let pt = face_missing_edge.vertices[v.0];
        mean[0] += 0.25 * pt.x;
        mean[1] += 0.25 * pt.y;
        mean[2] += 0.25 * pt.z;
    }
    face_missing_edge
        .vertices
        .push(p(mean[0], mean[1], mean[2]));
    face_missing_edge.face_splits.insert(face_key(bad_cyclic));
    face_missing_edge
        .face_centre_parents
        .insert(new_centre_id, bad_cyclic);
    let err_missing_edge = face_missing_edge.validate().unwrap_err();
    assert!(
        format!("{}", err_missing_edge).contains("missing a canonical edge split"),
        "unexpected error for face_splits missing canonical edge split: {}",
        err_missing_edge
    );

    // (4) `hanging` missing a derived slave AND `hanging` with an extra slave —
    // error messages MUST be distinct.
    let mut hanging_missing = mesh.clone();
    hanging_missing.hanging.pop().unwrap();
    let err_hanging_missing = hanging_missing.validate().unwrap_err();

    // Construct an extra hanging slave on a pair of vertices (a cell diagonal)
    // that passes all split-map and geometric midpoint guards so it reaches the
    // reverse derived-set check.
    let mut hanging_extra = mesh.clone();
    let diag_a = unsplit_cell[0];
    let diag_b = unsplit_cell[6];
    let diag_key = edge_key(diag_a, diag_b);
    let pa = hanging_extra.vertices[diag_a.0];
    let pb = hanging_extra.vertices[diag_b.0];
    let extra_mid = VertexId(hanging_extra.vertices.len());
    hanging_extra.vertices.push(p(
        0.5 * (pa.x + pb.x),
        0.5 * (pa.y + pb.y),
        0.5 * (pa.z + pb.z),
    ));
    hanging_extra.edge_splits.insert(diag_key, extra_mid);
    hanging_extra
        .edge_midpoint_parents
        .insert(extra_mid, diag_key);
    hanging_extra.hanging.push(HexHangingNode {
        vertex: extra_mid,
        masters: HexMasters::Edge([diag_key.0, diag_key.1]),
    });
    let err_hanging_extra = hanging_extra.validate().unwrap_err();
    assert_ne!(
        format!("{}", err_hanging_missing),
        format!("{}", err_hanging_extra),
        "missing vs extra hanging errors must be distinct"
    );

    // (5a) edge slave at t = 0.4 (not affine midpoint)
    let mut shifted_edge = mesh.clone();
    let edge_slave = shifted_edge
        .hanging
        .iter()
        .copied()
        .find(|h| matches!(h.masters, HexMasters::Edge(_)))
        .unwrap();
    let (ea, eb) = match edge_slave.masters {
        HexMasters::Edge([a, b]) => (a, b),
        HexMasters::Face(_) => unreachable!(),
    };
    let pa = shifted_edge.vertices[ea.0];
    let pb = shifted_edge.vertices[eb.0];
    shifted_edge.vertices[edge_slave.vertex.0] = p(
        pa.x + 0.4 * (pb.x - pa.x),
        pa.y + 0.4 * (pb.y - pa.y),
        pa.z + 0.4 * (pb.z - pa.z),
    );
    assert!(shifted_edge.validate().is_err());

    // (5b) face slave shifted off (1/2, 1/2)
    let mut shifted_face = mesh.clone();
    let face_slave = shifted_face
        .hanging
        .iter()
        .copied()
        .find(|h| matches!(h.masters, HexMasters::Face(_)))
        .unwrap();
    let fc0 = match face_slave.masters {
        HexMasters::Face(corners) => corners[0],
        HexMasters::Edge(_) => unreachable!(),
    };
    let p_centre = shifted_face.vertices[face_slave.vertex.0];
    let p_corner = shifted_face.vertices[fc0.0];
    shifted_face.vertices[face_slave.vertex.0] = p(
        0.9 * p_centre.x + 0.1 * p_corner.x,
        0.9 * p_centre.y + 0.1 * p_corner.y,
        0.9 * p_centre.z + 0.1 * p_corner.z,
    );
    assert!(shifted_face.validate().is_err());

    // (6a) `boundary_vertices` with a dropped boundary vertex
    let mut dropped_bv = mesh.clone();
    dropped_bv.boundary_vertices.pop().unwrap();
    assert!(dropped_bv.validate().is_err());

    // (6b) `boundary_vertices` with an extra non-boundary vertex
    let mut extra_bv = mesh.clone();
    let bv_set: BTreeSet<VertexId> = extra_bv.boundary_vertices.iter().copied().collect();
    let interior_vertex = (0..extra_bv.vertices.len())
        .map(VertexId)
        .find(|v| !bv_set.contains(v))
        .expect("expected an interior vertex");
    extra_bv.boundary_vertices.push(interior_vertex);
    assert!(extra_bv.validate().is_err());

    // (7a) `boundary_faces` missing
    let mut missing_bf = mesh.clone();
    missing_bf.boundary_faces.pop().unwrap();
    assert!(missing_bf.validate().is_err());

    // (7b) `boundary_faces` extra (duplicate and interior quad)
    let mut dup_bf = mesh.clone();
    let existing_bf = dup_bf.boundary_faces[0];
    dup_bf.boundary_faces.push(existing_bf);
    assert!(dup_bf.validate().is_err());

    let mut interior_bf = mesh.clone();
    interior_bf.boundary_faces.push([
        interior_vertex,
        interior_bf.boundary_faces[0][0],
        interior_bf.boundary_faces[0][1],
        interior_bf.boundary_faces[0][2],
    ]);
    assert!(interior_bf.validate().is_err());

    // (8) `parent_cells` mismatch
    let mut short_parents = mesh.clone();
    short_parents.parent_cells.pop().unwrap();
    assert!(short_parents.validate().is_err());

    let mut long_parents = mesh.clone();
    long_parents.parent_cells.push(CellId(0));
    assert!(long_parents.validate().is_err());
}

/// 4. Non-vacuous boundary-slave guard via the real step-8 example module:
/// first solves a valid interior-only refinement successfully (checking direct
/// `hex_degree_5()` L2 error and exact Dirichlet values with one rule per
/// boundary vertex), then rejects both a boundary-touching refinement and an
/// injected boundary vertex in `hanging`.
#[test]
fn hex_boundary_slave_guard_nonvacuous() {
    let fine_parent = HexMesh::unit_cube(4).unwrap();
    let interior_cell = interior_cell_from_hex_mesh(&fine_parent);
    let interior = NonconformingHexRefinement::new(&fine_parent, &[interior_cell]).unwrap();
    let mesh = interior.mesh();
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
    assert!(
        boundary.iter().all(|v| !slaves.contains(v)),
        "interior refinement unexpectedly produced a boundary slave"
    );

    let result = hex_example::solve_and_guard(&interior, &[])
        .expect("interior-only refinement must pass the boundary-slave guard");
    assert!(
        result.l2.is_finite() && result.l2 > 0.0 && result.l2 < 1e-2,
        "unexpected interior-only L2 error: {:?}",
        result
    );
    let expected_free = mesh.vertices.len() - mesh.hanging.len() - mesh.boundary_vertices.len();
    assert_eq!(
        result.free_dofs, expected_free,
        "expected one Dirichlet rule per boundary vertex and one rule per hanging slave"
    );

    // Direct solve + `hex_degree_5()` / `hex::shape_values` L2 verification and
    // exact Dirichlet boundary check.
    let (matrix, rhs) = interior.assemble_poisson(source_example).unwrap();
    let mut builder = interior.hanging_constraints().unwrap();
    for &vertex in &mesh.boundary_vertices {
        builder
            .add(vertex.0, exact_example(mesh.vertices[vertex.0]), &[])
            .unwrap();
    }
    let closed = builder.close().unwrap();
    assert_eq!(closed.free_dofs().len(), expected_free);
    let (reduced_matrix, reduced_rhs) = closed.condense(&matrix, &rhs).unwrap();
    let options = CgOptions {
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-13,
        ..CgOptions::default()
    };
    let (reduced, _) = conjugate_gradient(&reduced_matrix, &reduced_rhs, options).unwrap();
    let u = closed.reconstruct(&reduced).unwrap();
    for &vertex in &mesh.boundary_vertices {
        close_to(
            u[vertex.0],
            exact_example(mesh.vertices[vertex.0]),
            1e-12,
            "Dirichlet boundary vertex value",
        );
    }
    let direct_l2 = direct_l2_example(mesh, &u);
    close_to(
        direct_l2,
        result.l2,
        1e-10,
        "direct hex_degree_5 L2 vs example CycleResult",
    );

    // Second: boundary-touching refinement creates real boundary hanging slaves.
    let coarse_parent = HexMesh::unit_cube(2).unwrap();
    let boundary_refined = NonconformingHexRefinement::new(&coarse_parent, &[CellId(0)]).unwrap();
    let implicit_err = match hex_example::solve_and_guard(&boundary_refined, &[]) {
        Err(err) => err,
        Ok(res) => panic!("example accepted a boundary hanging slave: {:?}", res),
    };
    assert!(
        format!("{}", implicit_err).contains("boundary vertex"),
        "unexpected boundary-touching error: {}",
        implicit_err
    );

    // Third: inject a boundary vertex into `hanging` on the valid interior mesh.
    let victim = *boundary.iter().next().unwrap();
    let injected = [HexHangingNode {
        vertex: victim,
        masters: HexMasters::Edge([mesh.cells[0][0], mesh.cells[0][1]]),
    }];
    let injected_err = match hex_example::solve_and_guard(&interior, &injected) {
        Err(err) => err,
        Ok(res) => panic!("example ignored injected boundary slave: {:?}", res),
    };
    assert!(
        format!("{}", injected_err).contains("boundary vertex"),
        "unexpected injected-slave error: {}",
        injected_err
    );
}
