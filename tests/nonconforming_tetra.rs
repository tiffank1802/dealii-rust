//! RFC-0005 §7 validation suite: tetrahedral P1 nonconforming topology and
//! constrained solve (ADR-0008).
//!
//! Every assertion goes through the public API. The eighth test includes the
//! step-8 solve example as a module so it exercises the real ADR-0007 D3 guard,
//! not a copy of it. The manufactured-solution test measures L2 by direct
//! `tetra_degree_5()` cell quadrature through `AffineTet::map` and
//! `tetra::shape_values`; it never calls `tetra_field::evaluate`.

use dealii_rust::{
    base::Point3,
    constraints::AffineConstraints,
    grid::{
        CellId, NonconformingTetraMesh, NonconformingTetraRefinement, TetraHangingNode, VertexId,
    },
    lac::{conjugate_gradient, CgOptions},
    quadrature::tetra_degree_5,
    tetra::{self, AffineTet, TetMesh},
};
use std::collections::BTreeSet;

#[path = "../examples/poisson_tetra_nonconforming_adaptive.rs"]
mod tetra_example;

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

fn face_key(mut face: [VertexId; 3]) -> [VertexId; 3] {
    face.sort();
    face
}

/// Cyclic rotation that puts the smallest id first; a reversal would flip the
/// outward normal. Coarsening may rotate boundary-face triples, so comparisons
/// use this canonical form.
fn rotate_face_min(face: [VertexId; 3]) -> [VertexId; 3] {
    if face[0] <= face[1] && face[0] <= face[2] {
        face
    } else if face[1] <= face[0] && face[1] <= face[2] {
        [face[1], face[2], face[0]]
    } else {
        [face[2], face[0], face[1]]
    }
}

fn canonical_faces(faces: &[[VertexId; 3]]) -> BTreeSet<[VertexId; 3]> {
    faces.iter().map(|&face| rotate_face_min(face)).collect()
}

fn all_edges(cell: [VertexId; 4]) -> [(VertexId, VertexId); 6] {
    let [a, b, c, d] = cell;
    [
        edge_key(a, b),
        edge_key(a, c),
        edge_key(a, d),
        edge_key(b, c),
        edge_key(b, d),
        edge_key(c, d),
    ]
}

/// The affine distortion used by `tests/tetra_refinement.rs::skew`.
fn skew_point(point: Point3) -> Point3 {
    p(
        1.0 + 2.0 * point.x + 0.3 * point.y + 0.2 * point.z,
        -2.0 + 0.2 * point.x + 1.5 * point.y + 0.1 * point.z,
        0.5 + 0.1 * point.x + 0.2 * point.y + 1.2 * point.z,
    )
}

fn skew_mesh(n: usize) -> TetMesh {
    let cube = TetMesh::unit_cube(n).unwrap();
    let vertices = cube.vertices().iter().map(|&v| skew_point(v)).collect();
    TetMesh::new(vertices, cube.cells().to_vec()).unwrap()
}

/// Two skewed tetrahedra sharing one face, oriented as in `TetMesh::unit_cube`.
fn two_cell_skew() -> TetMesh {
    let cube = TetMesh::unit_cube(1).unwrap();
    let first = cube.cells()[0];
    let second = cube
        .cells()
        .iter()
        .find(|cell| **cell != first && cell.iter().filter(|v| first.contains(v)).count() == 3)
        .copied()
        .unwrap();
    let mut ids = Vec::new();
    for &vertex in first.iter().chain(second.iter()) {
        if !ids.contains(&vertex) {
            ids.push(vertex);
        }
    }
    let vertices = ids
        .iter()
        .map(|&v| skew_point(cube.vertices()[v.0]))
        .collect();
    let remap = |v: VertexId| VertexId(ids.iter().position(|&id| id == v).unwrap());
    TetMesh::new(vertices, vec![first.map(remap), second.map(remap)]).unwrap()
}

fn cell_map(mesh: &NonconformingTetraMesh, cell: [VertexId; 4]) -> AffineTet {
    AffineTet::new([
        mesh.vertices[cell[0].0],
        mesh.vertices[cell[1].0],
        mesh.vertices[cell[2].0],
        mesh.vertices[cell[3].0],
    ])
    .unwrap()
}

fn parent_cell_map(mesh: &TetMesh, cell: [VertexId; 4]) -> AffineTet {
    AffineTet::new([
        mesh.vertices()[cell[0].0],
        mesh.vertices()[cell[1].0],
        mesh.vertices()[cell[2].0],
        mesh.vertices()[cell[3].0],
    ])
    .unwrap()
}

fn barycenter(mesh: &NonconformingTetraMesh, cell: [VertexId; 4]) -> Point3 {
    let mut sum = p(0.0, 0.0, 0.0);
    for &v in &cell {
        let point = mesh.vertices[v.0];
        sum.x += 0.25 * point.x;
        sum.y += 0.25 * point.y;
        sum.z += 0.25 * point.z;
    }
    sum
}

/// Interior cell closest to the distorted cube centre; used as the deliberately
/// over-refined patch in the convergence test.
fn center_cell(mesh: &NonconformingTetraMesh) -> CellId {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let center = skew_point(p(0.5, 0.5, 0.5));
    mesh.cells
        .iter()
        .enumerate()
        .filter(|(_, cell)| cell.iter().all(|v| !boundary.contains(v)))
        .min_by(|(_, left), (_, right)| {
            let dl = barycenter(mesh, **left);
            let dr = barycenter(mesh, **right);
            let distance = |point: Point3| {
                (point.x - center.x).powi(2)
                    + (point.y - center.y).powi(2)
                    + (point.z - center.z).powi(2)
            };
            distance(dl)
                .partial_cmp(&distance(dr))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, _)| CellId(index))
        .expect("no interior cell near the cube centre")
}

/// Reference point whose P1 shape values put half the weight on local corners
/// `a` and `b` — the reference image of their physical edge midpoint.
fn reference_edge_midpoint(a: usize, b: usize) -> Point3 {
    let mut weights = [0.0; 4];
    weights[a] = 0.5;
    weights[b] = 0.5;
    p(weights[1], weights[2], weights[3])
}

fn exact_manufactured(point: Point3) -> f64 {
    point.x * point.x + 2.0 * point.y * point.y + 3.0 * point.z * point.z
}

/// `-Δu` for `u = x² + 2y² + 3z²`.
fn source_manufactured(_point: Point3) -> f64 {
    -12.0
}

/// Direct per-cell L2 by the frozen degree-five tetrahedral rule. No field
/// interpolation helper and no estimator participates.
fn direct_l2(mesh: &NonconformingTetraMesh, u: &[f64]) -> f64 {
    let quadrature = tetra_degree_5();
    let mut sum = 0.0;
    for &cell in &mesh.cells {
        let map = cell_map(mesh, cell);
        for sample in &quadrature {
            let physical = map.map(sample.point).unwrap();
            let shapes = tetra::shape_values(sample.point);
            let u_h: f64 = (0..4).map(|j| shapes[j] * u[cell[j].0]).sum();
            let error = u_h - exact_manufactured(physical);
            sum += sample.weight * map.determinant() * error * error;
        }
    }
    sum.sqrt()
}

/// A boundary edge split by refinement must contribute boundary midpoints to
/// `boundary_vertices`; otherwise Dirichlet data would be under-constrained.
fn assert_boundary_midpoints_are_boundary_vertices(mesh: &NonconformingTetraMesh) {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let boundary_faces: BTreeSet<[VertexId; 3]> = mesh
        .boundary_faces
        .iter()
        .map(|&face| face_key(face))
        .collect();
    for (&mid, &(a, b)) in &mesh.edge_midpoint_parents {
        let on_boundary_face = boundary_faces
            .iter()
            .any(|face| face.contains(&a) && face.contains(&b));
        if boundary.contains(&a) && boundary.contains(&b) && on_boundary_face {
            assert!(
                boundary.contains(&mid),
                "boundary edge midpoint {:?} of ({:?},{:?}) is not a boundary vertex",
                mid,
                a,
                b
            );
        }
    }
}

/// One ADR-0007 D3 solve: hanging rules first, then Dirichlet on boundary
/// vertices that are not slaves, then one `close` -> `condense` -> CG ->
/// `reconstruct`. The caller asserts that the intersection is empty.
fn solve_manufactured(level: &NonconformingTetraRefinement) -> (Vec<f64>, f64) {
    let mesh = level.mesh();
    let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
    for &vertex in &mesh.boundary_vertices {
        assert!(
            !slaves.contains(&vertex),
            "boundary vertex {:?} is a hanging slave",
            vertex
        );
    }
    let (matrix, rhs) = level.assemble_poisson(source_manufactured).unwrap();
    let mut builder = level.hanging_constraints().unwrap();
    for &vertex in &mesh.boundary_vertices {
        if !slaves.contains(&vertex) {
            builder
                .add(vertex.0, exact_manufactured(mesh.vertices[vertex.0]), &[])
                .unwrap();
        }
    }
    let closed = builder.close().unwrap();
    let (reduced_matrix, reduced_rhs) = closed.condense(&matrix, &rhs).unwrap();
    let options = CgOptions {
        relative_tolerance: 1e-12,
        absolute_tolerance: 1e-13,
        ..CgOptions::default()
    };
    let (reduced, _report) = conjugate_gradient(&reduced_matrix, &reduced_rhs, options).unwrap();
    let u = closed.reconstruct(&reduced).unwrap();
    let l2 = direct_l2(mesh, &u);
    (u, l2)
}

/// All six midpoints of one refined tetra have the exact two-master affine
/// trace, and a slave moved to `t = 0.4` or off its master line is rejected.
#[test]
fn tetra_hanging_midpoint_is_exact_affine_trace_and_geometry_checked() {
    let parent = two_cell_skew();
    let level = NonconformingTetraRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();

    let values: Vec<f64> = parent
        .vertices()
        .iter()
        .map(|&point| 1.0 + 2.0 * point.x - 0.5 * point.y + 0.75 * point.z)
        .collect();
    let mut full = values.clone();
    full.resize(mesh.vertices.len(), 0.0);
    let u = level.prolongate_p1(&full).unwrap();

    let cell = parent.cells()[0];
    let map = parent_cell_map(&parent, cell);
    assert_eq!(mesh.edge_splits.len(), 6);
    for (a, b) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        let key = edge_key(cell[a], cell[b]);
        let &mid = mesh.edge_splits.get(&key).unwrap();
        let expected = 0.5 * (values[cell[a].0] + values[cell[b].0]);
        close_to(u[mid.0], expected, 1e-12, "midpoint two-master average");
        close_point(
            mesh.vertices[mid.0],
            p(
                0.5 * (parent.vertices()[cell[a].0].x + parent.vertices()[cell[b].0].x),
                0.5 * (parent.vertices()[cell[a].0].y + parent.vertices()[cell[b].0].y),
                0.5 * (parent.vertices()[cell[a].0].z + parent.vertices()[cell[b].0].z),
            ),
            1e-12,
            "physical midpoint",
        );

        let reference = reference_edge_midpoint(a, b);
        close_point(
            map.map(reference).unwrap(),
            mesh.vertices[mid.0],
            1e-12,
            "affine map of reference edge midpoint",
        );
        let shapes = tetra::shape_values(reference);
        let trace: f64 = (0..4).map(|j| shapes[j] * values[cell[j].0]).sum();
        close_to(trace, u[mid.0], 1e-12, "coarse affine trace");
    }

    let slave = mesh.hanging[0];
    let a = mesh.vertices[slave.masters[0].0];
    let b = mesh.vertices[slave.masters[1].0];
    let direction = [b.x - a.x, b.y - a.y, b.z - a.z];

    let mut shifted = mesh.clone();
    shifted.vertices[slave.vertex.0] = p(
        a.x + 0.4 * direction[0],
        a.y + 0.4 * direction[1],
        a.z + 0.4 * direction[2],
    );
    assert!(shifted.validate().is_err(), "a slave at t=0.4 was accepted");

    let midpoint = mesh.vertices[slave.vertex.0];
    let axis = (0..3)
        .min_by(|&i, &j| direction[i].abs().partial_cmp(&direction[j].abs()).unwrap())
        .unwrap();
    let mut offset = [0.0; 3];
    offset[axis] = 0.01;
    let mut off_line = mesh.clone();
    off_line.vertices[slave.vertex.0] = p(
        midpoint.x + offset[0],
        midpoint.y + offset[1],
        midpoint.z + offset[2],
    );
    assert!(
        off_line.validate().is_err(),
        "an off-line slave was accepted"
    );
}

/// Eight-child refinement introduces exactly six edge midpoints and no interior
/// DoF; malformed hand-injected slaves and split maps are rejected.
#[test]
fn tetra_no_extra_interior_slave_after_eight_child_refinement() {
    let parent = skew_mesh(3);
    let cell_id = interior_cell_from_mesh(&parent);
    let level = NonconformingTetraRefinement::new(&parent, &[cell_id]).unwrap();
    let mesh = level.mesh();
    let cell = parent.cells()[cell_id.0];

    assert_eq!(mesh.cells.len(), parent.cells().len() + 7);
    assert_eq!(mesh.edge_splits.len(), 6, "expected six split parent edges");
    assert_eq!(
        mesh.hanging.len(),
        mesh.edge_splits.len(),
        "every split parent edge must be a coarse/fine interface"
    );
    let parent_edges: BTreeSet<_> = all_edges(cell).iter().copied().collect();
    assert_eq!(
        mesh.edge_splits.keys().copied().collect::<BTreeSet<_>>(),
        parent_edges
    );
    let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
    for (key, &mid) in &mesh.edge_splits {
        assert!(
            slaves.contains(&mid),
            "split midpoint {:?} is not a slave",
            mid
        );
        assert_eq!(mesh.edge_midpoint_parents[&mid], *key);
        let a = parent.vertices()[key.0 .0];
        let b = parent.vertices()[key.1 .0];
        close_point(
            mesh.vertices[mid.0],
            p(0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z)),
            1e-12,
            "parent-edge midpoint",
        );
        // Being an affine average of two parent corners, the slave lies on a
        // parent edge, never in the interior of the eight-child patch.
        assert!(parent_edges.contains(key));
    }
    let closed = level.hanging_constraints().unwrap().close().unwrap();
    for &corner in &cell {
        assert!(
            closed.free_dofs().contains(&corner.0),
            "parent corner {:?} became constrained",
            corner
        );
    }

    // A literal 3-master node is not constructible; test the reachable
    // malformed cases: a duplicated slave with conflicting masters, and a
    // slave that is not a recorded edge midpoint.
    let mut duplicate = mesh.clone();
    let original = duplicate.hanging[0];
    let cell_edges = all_edges(cell);
    let other_masters = cell_edges
        .iter()
        .copied()
        .find(|edge| *edge != edge_key(original.masters[0], original.masters[1]))
        .unwrap();
    duplicate.hanging.push(TetraHangingNode {
        vertex: original.vertex,
        masters: [other_masters.0, other_masters.1],
    });
    assert!(
        duplicate.validate().is_err(),
        "duplicate slave was accepted"
    );

    let mut absent = mesh.clone();
    absent.hanging.push(TetraHangingNode {
        vertex: cell[0],
        masters: [cell[1], cell[2]],
    });
    assert!(
        absent.validate().is_err(),
        "slave absent from edge_splits was accepted"
    );
}

/// Helper mirroring `interior_cell` for a conforming parent mesh.
fn interior_cell_from_mesh(parent: &TetMesh) -> CellId {
    let boundary: BTreeSet<VertexId> = parent.boundary_vertices().iter().copied().collect();
    parent
        .cells()
        .iter()
        .position(|cell| cell.iter().all(|v| !boundary.contains(v)))
        .map(CellId)
        .expect("no strictly interior parent cell")
}

/// Public mesh fields are mutable: every reciprocal split-map direction and
/// the hanging-to-split link must be re-guarded, while three split edges with
/// no refined face neighbour must stay valid. Splitting those active edges does
/// require their interface slaves; it still must not create a split face.
#[test]
fn tetra_split_maps_are_reciprocal_and_face_split_needs_three_edges() {
    let parent = skew_mesh(3);
    let refined = interior_cell_from_mesh(&parent);
    let level = NonconformingTetraRefinement::new(&parent, &[refined]).unwrap();
    let mesh = level.mesh().clone();

    // A face split whose three canonical edge keys are not all present.
    let mut missing_edge = mesh.clone();
    let face = parent
        .boundary_faces()
        .iter()
        .copied()
        .find(|face| {
            !missing_edge.face_splits.contains(&face_key(*face))
                && all_edges_of_face(*face)
                    .iter()
                    .any(|key| !missing_edge.edge_splits.contains_key(key))
        })
        .unwrap();
    missing_edge.face_splits.insert(face_key(face));
    assert!(
        missing_edge.validate().is_err(),
        "face split without three edge splits was accepted"
    );

    // Forward split with no inverse entry.
    let mut no_inverse = mesh.clone();
    let (&forward_key, &mid) = no_inverse.edge_splits.iter().next().unwrap();
    no_inverse.edge_midpoint_parents.remove(&mid);
    assert!(
        no_inverse.validate().is_err(),
        "edge split without inverse was accepted"
    );
    assert!(forward_key.0 < forward_key.1);

    // Inverse entry with no forward split.
    let mut no_forward = mesh.clone();
    let (&inverse_mid, &inverse_key) = no_forward.edge_midpoint_parents.iter().next().unwrap();
    no_forward
        .edge_splits
        .remove(&edge_key(inverse_key.0, inverse_key.1));
    assert!(
        no_forward.validate().is_err(),
        "inverse midpoint parents without edge split were accepted"
    );
    let _ = inverse_mid;

    // Keep both split maps reciprocal but leave a hanging slave behind.
    let mut orphan_slave = mesh.clone();
    let slave = orphan_slave.hanging[0];
    let slave_key = edge_key(slave.masters[0], slave.masters[1]);
    orphan_slave.edge_splits.remove(&slave_key);
    orphan_slave.edge_midpoint_parents.remove(&slave.vertex);
    assert!(
        orphan_slave.validate().is_err(),
        "hanging slave absent from edge_splits was accepted"
    );

    // Non-converse: three split edges with no refined face neighbour are
    // accepted, and the face stays out of `face_splits`.
    let mut three_edges = mesh.clone();
    let plain_face = parent
        .boundary_faces()
        .iter()
        .copied()
        .find(|face| {
            !three_edges.face_splits.contains(&face_key(*face))
                && all_edges_of_face(*face)
                    .iter()
                    .all(|key| !three_edges.edge_splits.contains_key(key))
        })
        .unwrap();
    let mut mids = Vec::new();
    for (a, b) in all_edges_of_face(plain_face) {
        let key = edge_key(a, b);
        let point = three_edges.vertices[key.0 .0];
        let other = three_edges.vertices[key.1 .0];
        let id = VertexId(three_edges.vertices.len());
        three_edges.vertices.push(p(
            0.5 * (point.x + other.x),
            0.5 * (point.y + other.y),
            0.5 * (point.z + other.z),
        ));
        three_edges.edge_splits.insert(key, id);
        three_edges.edge_midpoint_parents.insert(id, key);
        // These edges belong to an active cell, so the new split keys really
        // are coarse/fine interfaces: record their slaves too. The face itself
        // stays out of `face_splits` — split edges do not imply a split face.
        three_edges.hanging.push(TetraHangingNode {
            vertex: id,
            masters: [key.0, key.1],
        });
        mids.push(id);
    }
    assert_eq!(mids.len(), 3);
    three_edges.validate().unwrap();
    assert!(
        !three_edges.face_splits.contains(&face_key(plain_face)),
        "three split edges were silently turned into a split face"
    );
}

fn all_edges_of_face(face: [VertexId; 3]) -> [(VertexId, VertexId); 3] {
    [
        edge_key(face[0], face[1]),
        edge_key(face[1], face[2]),
        edge_key(face[0], face[2]),
    ]
}

/// An unbalanced second refinement makes a quarter point whose closed rule is
/// `0.75 u_a + 0.25 u_b`; all original rules survive, and `close` terminates
/// on a long synthetic chain.
#[test]
fn tetra_constraints_close_resolves_edge_chains() {
    let parent = skew_mesh(3);
    let cell_id = interior_cell_from_mesh(&parent);
    let first = NonconformingTetraRefinement::new(&parent, &[cell_id]).unwrap();
    let root = first.mesh().hanging[0];
    let a = root.masters[0];
    let b = root.masters[1];
    let sub_edge = edge_key(a, root.vertex);
    let child = first
        .children(cell_id)
        .unwrap()
        .iter()
        .copied()
        .find(|&id| {
            let cell = first.mesh().cells[id.0];
            cell.contains(&a) && cell.contains(&root.vertex)
        })
        .expect("no child owns the interface sub-edge");
    let second = first.refine(&[child]).unwrap();
    let quarter = *second.mesh().edge_splits.get(&sub_edge).unwrap();
    let quarter_node = second
        .mesh()
        .hanging
        .iter()
        .find(|h| h.vertex == quarter)
        .copied()
        .expect("quarter point is not a hanging slave");
    assert_eq!(
        edge_key(quarter_node.masters[0], quarter_node.masters[1]),
        sub_edge
    );

    let closed = second.hanging_constraints().unwrap().close().unwrap();
    let reduced: Vec<f64> = closed
        .free_dofs()
        .iter()
        .enumerate()
        .map(|(j, &index)| ((j + 1) as f64 * 0.31).sin() + 0.05 * j as f64 + index as f64 * 1e-6)
        .collect();
    let u = closed.reconstruct(&reduced).unwrap();
    close_to(
        u[quarter.0],
        0.75 * u[a.0] + 0.25 * u[b.0],
        1e-12,
        "chained quarter-point reconstruction",
    );
    for h in &second.mesh().hanging {
        close_to(
            u[h.vertex.0],
            0.5 * (u[h.masters[0].0] + u[h.masters[1].0]),
            1e-12,
            "original two-master rule after close",
        );
    }

    // Long chains terminate iteratively, as in the 2D reference test.
    let n = 4000;
    let mut long = AffineConstraints::new(n + 1);
    long.add(n, 5.0, &[]).unwrap();
    for i in 1..n {
        long.add(i, 0.0, &[(i - 1, 0.5), (n, 0.5)]).unwrap();
    }
    let long_closed = long.close().unwrap();
    assert_eq!(long_closed.free_dofs(), &[0]);
    let values = long_closed.reconstruct(&[2.0]).unwrap();
    close_to(values[1], 3.5, 1e-12, "deep chain first link");
    close_to(values[n - 1], 5.0, 1e-12, "deep chain last link");
}

/// Eight children of a distorted parent cover its volume and preserve an
/// affine field's values and gradients exactly.
#[test]
fn tetra_children_cover_parent_and_preserve_affine_data() {
    let vertices = vec![
        p(0.1, 0.2, 0.3),
        p(2.3, 0.4, 0.1),
        p(0.3, 1.7, 0.2),
        p(0.5, 0.6, 2.9),
    ];
    let cells = vec![[VertexId(0), VertexId(1), VertexId(2), VertexId(3)]];
    let parent = TetMesh::new(vertices, cells).unwrap();
    let level = NonconformingTetraRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    assert_eq!(mesh.cells.len(), 8);

    let cell = parent.cells()[0];
    let map = parent_cell_map(&parent, cell);
    let parent_volume = map.determinant() / 6.0;
    let child_volume: f64 = (0..8)
        .map(|index| cell_map(mesh, mesh.cells[index]).determinant() / 6.0)
        .sum();
    close_to(
        child_volume,
        parent_volume,
        1e-13,
        "child volumes cover parent",
    );
    for index in 0..8 {
        cell_map(mesh, mesh.cells[index]);
    }

    let gradient = [0.7, -1.3, 2.1];
    let offset = 3.25;
    let affine = |point: Point3| {
        offset + gradient[0] * point.x + gradient[1] * point.y + gradient[2] * point.z
    };
    let original: Vec<f64> = parent
        .vertices()
        .iter()
        .map(|&point| affine(point))
        .collect();
    let mut full = original.clone();
    full.resize(mesh.vertices.len(), 0.0);
    let u = level.prolongate_p1(&full).unwrap();

    let parent_gradients = map.gradients();
    let mut expected_gradient = [0.0; 3];
    for j in 0..4 {
        for k in 0..3 {
            expected_gradient[k] += original[cell[j].0] * parent_gradients[j][k];
        }
    }
    let origin = parent.vertices()[cell[0].0];
    for index in 0..8 {
        let child = mesh.cells[index];
        let child_map = cell_map(mesh, child);
        let child_gradients = child_map.gradients();
        let mut actual_gradient = [0.0; 3];
        for j in 0..4 {
            for k in 0..3 {
                actual_gradient[k] += u[child[j].0] * child_gradients[j][k];
            }
        }
        for k in 0..3 {
            close_to(
                actual_gradient[k],
                expected_gradient[k],
                1e-12,
                "child affine gradient",
            );
        }
        for reference in [p(0.1, 0.2, 0.3), p(0.25, 0.25, 0.25), p(0.4, 0.1, 0.2)] {
            let physical = child_map.map(reference).unwrap();
            let shapes = tetra::shape_values(reference);
            let value: f64 = (0..4).map(|j| shapes[j] * u[child[j].0]).sum();
            close_to(value, affine(physical), 1e-12, "child affine value");
            let parent_trace = original[cell[0].0]
                + expected_gradient[0] * (physical.x - origin.x)
                + expected_gradient[1] * (physical.y - origin.y)
                + expected_gradient[2] * (physical.z - origin.z);
            close_to(value, parent_trace, 1e-12, "parent affine trace");
        }
    }
}

/// Coarsening is all-or-nothing over the eight siblings; a shared interface
/// midpoint survives when the neighbouring group stays refined.
#[test]
fn tetra_coarsen_guard_and_midpoint_cleanup() {
    let parent = skew_mesh(3);
    let boundary: BTreeSet<VertexId> = parent.boundary_vertices().iter().copied().collect();
    let pair = parent
        .cells()
        .iter()
        .enumerate()
        .find_map(|(i, first)| {
            parent.cells().iter().enumerate().find_map(|(j, second)| {
                if j <= i
                    || first.iter().any(|v| boundary.contains(v))
                    || second.iter().any(|v| boundary.contains(v))
                    || second.iter().filter(|v| first.contains(v)).count() != 3
                {
                    return None;
                }
                Some((CellId(i), CellId(j)))
            })
        })
        .expect("no adjacent interior cell pair");

    // Both groups must come from the same transition: `refine` rebuilds the
    // sibling-group provenance for the marked cells only, so a group refined in
    // an earlier call is no longer coarsenable after a later call.
    let both = NonconformingTetraRefinement::new(&parent, &[pair.0, pair.1]).unwrap();
    let siblings = both.children(pair.0).unwrap();
    let partial = both.coarsen(&siblings[..7]).unwrap_err();
    assert!(
        format!("{}", partial).contains("partial sibling group"),
        "unexpected partial-group error: {}",
        partial
    );

    let first_edges: BTreeSet<_> = all_edges(parent.cells()[pair.0 .0])
        .iter()
        .copied()
        .collect();
    let second_edges: BTreeSet<_> = all_edges(parent.cells()[pair.1 .0])
        .iter()
        .copied()
        .collect();
    let shared_edges: BTreeSet<_> = first_edges.intersection(&second_edges).copied().collect();
    let shared_midpoints: BTreeSet<VertexId> = shared_edges
        .iter()
        .map(|key| both.mesh().edge_splits[key])
        .collect();
    let first_midpoints: BTreeSet<VertexId> = first_edges
        .iter()
        .map(|key| both.mesh().edge_splits[key])
        .collect();
    assert_eq!(
        shared_midpoints.len(),
        3,
        "shared face must split three edges"
    );
    let shared_points: Vec<Point3> = shared_midpoints
        .iter()
        .map(|&id| both.mesh().vertices[id.0])
        .collect();
    let removed_points: Vec<Point3> = first_midpoints
        .difference(&shared_midpoints)
        .map(|id| both.mesh().vertices[id.0])
        .collect();
    assert!(
        !removed_points.is_empty(),
        "test pair has no removable midpoint"
    );

    let restored = both.coarsen(&siblings).unwrap();
    let mesh = restored.mesh();
    mesh.validate().unwrap();
    let parent_cell = parent.cells()[pair.0 .0];
    assert!(
        mesh.cells.iter().any(|cell| {
            cell.iter().copied().collect::<BTreeSet<_>>()
                == parent_cell.iter().copied().collect::<BTreeSet<_>>()
        }),
        "parent tetra was not restored"
    );
    let has_point = |expected: Point3| {
        mesh.vertices.iter().any(|point| {
            (point.x - expected.x).abs() <= 1e-12
                && (point.y - expected.y).abs() <= 1e-12
                && (point.z - expected.z).abs() <= 1e-12
        })
    };
    for point in &removed_points {
        assert!(
            !has_point(*point),
            "newly introduced midpoint {:?} survived coarsening",
            point
        );
    }
    for point in &shared_points {
        assert!(
            has_point(*point),
            "reused interface midpoint {:?} was removed",
            point
        );
    }
    let valid_ids: BTreeSet<VertexId> = (0..mesh.vertices.len()).map(VertexId).collect();
    for cell in &mesh.cells {
        for &vertex in cell {
            assert!(valid_ids.contains(&vertex), "dangling cell vertex");
        }
    }
    for h in &mesh.hanging {
        assert!(valid_ids.contains(&h.vertex));
        assert!(valid_ids.contains(&h.masters[0]));
        assert!(valid_ids.contains(&h.masters[1]));
    }
    // Coarsening may rotate the triples, so compare canonical cyclic forms.
    assert_eq!(
        canonical_faces(&mesh.boundary_faces),
        canonical_faces(parent.boundary_faces()),
        "boundary geometry changed after coarsening"
    );
}

/// Vertex ids survive `refine`, so the eight children of a locally refined cell
/// can be recognised by their vertex sets after later cell renumbering.
fn patch_vertex_sets(
    level: &NonconformingTetraRefinement,
    parent: CellId,
) -> BTreeSet<BTreeSet<VertexId>> {
    level
        .children(parent)
        .unwrap()
        .iter()
        .map(|&child| level.mesh().cells[child.0].iter().copied().collect())
        .collect()
}

/// P1 L2 must fall by a factor near 0.25 per h-halving. For linear finite
/// elements the asymptotic rate is O(h²); the conservative band (0.20, 0.32)
/// allows the higher-order correction on the skewed patch while still detecting
/// a lost order (≈0.5) or a stalled solve (≈1.0). Ratios must also decrease.
#[test]
fn tetra_manufactured_solution_converges_by_direct_quadrature() {
    let parent = skew_mesh(3);
    let first_cell = center_cell_from_tet(&parent);
    let mut level = NonconformingTetraRefinement::new(&parent, &[first_cell]).unwrap();
    let mut patch_cells: BTreeSet<BTreeSet<VertexId>> = patch_vertex_sets(&level, first_cell);
    let mut errors = Vec::new();

    // Three solved levels give two h-halving ratios, enough to check the
    // documented band and a decreasing trend without relying on higher-order
    // terms that are not monotone on very coarse skewed patches.
    for cycle in 0..3 {
        if cycle > 0 {
            // Catch up every cell except the previous over-refined patch. This
            // restores a conforming mesh at the new level, so the local patch
            // below creates exactly one level of hanging nodes, not a growing
            // unbalanced chain.
            let catch_up: Vec<CellId> = level
                .mesh()
                .cells
                .iter()
                .enumerate()
                .filter(|(_, cell)| !patch_cells.contains(&cell.iter().copied().collect()))
                .map(|(index, _)| CellId(index))
                .collect();
            level = level.refine(&catch_up).unwrap();
            assert_boundary_midpoints_are_boundary_vertices(level.mesh());
            assert!(
                level.mesh().hanging.is_empty(),
                "catch-up left a hanging interface at cycle {}",
                cycle
            );

            let inner = center_cell(level.mesh());
            let locally_refined = level.refine(&[inner]).unwrap();
            patch_cells = patch_vertex_sets(&locally_refined, inner);
            level = locally_refined;
        }
        assert!(
            !level.mesh().hanging.is_empty(),
            "hanging rules vanished at cycle {}",
            cycle
        );
        assert_boundary_midpoints_are_boundary_vertices(level.mesh());

        let (u, l2) = solve_manufactured(&level);
        assert!(
            l2.is_finite() && l2 > 0.0,
            "nonpositive L2 at cycle {}",
            cycle
        );
        let largest = u.iter().fold(0.0_f64, |acc, &value| acc.max(value.abs()));
        let tolerance = 1e-12 * (1.0 + largest);
        for h in &level.mesh().hanging {
            close_to(
                u[h.vertex.0],
                0.5 * (u[h.masters[0].0] + u[h.masters[1].0]),
                tolerance,
                "reconstructed hanging rule",
            );
        }
        errors.push(l2);
    }

    let ratios: Vec<f64> = errors.windows(2).map(|pair| pair[1] / pair[0]).collect();
    assert!(ratios.len() >= 2, "not enough levels to compare ratios");
    for (index, &ratio) in ratios.iter().enumerate() {
        assert!(
            ratio > 0.20 && ratio < 0.32,
            "P1 L2 ratio at level {} is {} (documented band 0.20..0.32); errors={:?}",
            index,
            ratio,
            errors
        );
    }
    for pair in ratios.windows(2) {
        assert!(
            pair[1] < pair[0],
            "error ratios are not decreasing: {:?}",
            ratios
        );
    }
}

fn center_cell_from_tet(mesh: &TetMesh) -> CellId {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices().iter().copied().collect();
    let center = skew_point(p(0.5, 0.5, 0.5));
    mesh.cells()
        .iter()
        .enumerate()
        .filter(|(_, cell)| cell.iter().all(|v| !boundary.contains(v)))
        .min_by(|(_, left), (_, right)| {
            let distance = |cell: &[VertexId; 4]| -> f64 {
                let point = p(
                    cell.iter().map(|v| 0.25 * mesh.vertices()[v.0].x).sum(),
                    cell.iter().map(|v| 0.25 * mesh.vertices()[v.0].y).sum(),
                    cell.iter().map(|v| 0.25 * mesh.vertices()[v.0].z).sum(),
                );
                (point.x - center.x).powi(2)
                    + (point.y - center.y).powi(2)
                    + (point.z - center.z).powi(2)
            };
            distance(left)
                .partial_cmp(&distance(right))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, _)| CellId(index))
        .expect("no interior cell near the cube centre")
}

/// The step-8 example owns the boundary-slave guard. Include its source and
/// call `solve_and_guard` both for a real boundary slave in the mesh and for a
/// boundary vertex injected through the `hanging` parameter; both must be
/// rejected before any Dirichlet rule is added.
#[test]
fn tetra_solve_example_rejects_boundary_hanging_slave() {
    let parent = TetMesh::unit_cube(2).unwrap();
    let refinement = NonconformingTetraRefinement::new(&parent, &[CellId(0)]).unwrap();
    let implicit = tetra_example::solve_and_guard(&refinement, &[]);
    let implicit_error = match implicit {
        Err(error) => error,
        Ok(result) => panic!("example accepted a boundary hanging slave: {:?}", result),
    };
    assert!(
        format!("{}", implicit_error).contains("boundary vertex"),
        "unexpected example error: {}",
        implicit_error
    );

    // Inject a boundary vertex that is NOT in the mesh's own hanging list, on a
    // mesh with no boundary slaves at all. Without the parameter path the guard
    // would not fire and the baseline call below succeeds.
    let fine_parent = TetMesh::unit_cube(4).unwrap();
    let interior_cell = interior_cell_from_mesh(&fine_parent);
    let interior = NonconformingTetraRefinement::new(&fine_parent, &[interior_cell]).unwrap();
    let mesh = interior.mesh();
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
    assert!(
        boundary.iter().all(|v| !slaves.contains(v)),
        "interior refinement unexpectedly produced a boundary slave"
    );
    tetra_example::solve_and_guard(&interior, &[])
        .expect("interior-only refinement should pass the boundary guard");

    let victim = *boundary.iter().next().unwrap();
    let injected = [TetraHangingNode {
        vertex: victim,
        masters: [mesh.cells[0][0], mesh.cells[0][1]],
    }];
    let injected_error = match tetra_example::solve_and_guard(&interior, &injected) {
        Err(error) => error,
        Ok(result) => panic!("example ignored the injected hanging list: {:?}", result),
    };
    assert!(
        format!("{}", injected_error).contains("boundary vertex"),
        "unexpected injected-slave error: {}",
        injected_error
    );
}
