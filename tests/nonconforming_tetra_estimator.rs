//! RFC-0006 §7 validation suite, part 1: interface-aware tetrahedral indicator
//! versus an interface-blind clone, and every mandated incidence / input guard.
//!
//! The contrast test uses the same constrained solve and reconstruction order as
//! `tests/nonconforming_tetra.rs`: hanging rules first, Dirichlet rules on
//! non-slave boundary vertices second, then one `close` -> `condense` -> CG ->
//! `reconstruct` (ADR-0007 D3). The source given to the estimator is scaled down
//! so the volume term stays positive but the split-face jump dominates; a
//! conforming two-owner predicate would then under-estimate visibly.

use dealii_rust::{
    base::Point3,
    estimator::{mark_bulk, poisson_dirichlet_nonconforming_tetra, ResidualEstimate},
    grid::{
        CellId, NonconformingTetraMesh, NonconformingTetraRefinement, TetraHangingNode, VertexId,
    },
    lac::{conjugate_gradient, CgOptions},
    quadrature::tetra_degree_5,
    tetra::{self, AffineTet, TetMesh},
};
use std::collections::{BTreeMap, BTreeSet};

#[path = "../examples/poisson_tetra_nonconforming_adaptive_estimator.rs"]
mod estimator_example;

fn p(x: f64, y: f64, z: f64) -> Point3 {
    Point3::new(x, y, z).unwrap()
}

fn skew_point(q: Point3) -> Point3 {
    p(
        1.0 + 2.0 * q.x + 0.3 * q.y + 0.2 * q.z,
        -2.0 + 0.2 * q.x + 1.5 * q.y + 0.1 * q.z,
        0.5 + 0.1 * q.x + 0.2 * q.y + 1.2 * q.z,
    )
}

fn skew_mesh(n: usize) -> TetMesh {
    let cube = TetMesh::unit_cube(n).unwrap();
    let vertices = cube.vertices().iter().map(|&v| skew_point(v)).collect();
    TetMesh::new(vertices, cube.cells().to_vec()).unwrap()
}

fn face_key(mut face: [VertexId; 3]) -> [VertexId; 3] {
    face.sort();
    face
}

fn edge_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn barycenter(points: &[Point3]) -> Point3 {
    let scale = 1.0 / points.len() as f64;
    let mut center = p(0.0, 0.0, 0.0);
    for &point in points {
        center.x += scale * point.x;
        center.y += scale * point.y;
        center.z += scale * point.z;
    }
    center
}

/// First strictly interior parent cell, used by the mutation fixture.
fn interior_cell(mesh: &TetMesh) -> CellId {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices().iter().copied().collect();
    mesh.cells()
        .iter()
        .position(|cell| cell.iter().all(|v| !boundary.contains(v)))
        .map(CellId)
        .expect("no strictly interior parent cell")
}

/// Interior cell closest to the distorted cube centre.
fn center_cell(mesh: &TetMesh) -> CellId {
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices().iter().copied().collect();
    let center = skew_point(p(0.5, 0.5, 0.5));
    mesh.cells()
        .iter()
        .enumerate()
        .filter(|(_, cell)| cell.iter().all(|v| !boundary.contains(v)))
        .min_by(|(_, left), (_, right)| {
            let distance = |cell: &[VertexId; 4]| {
                let points: Vec<Point3> = cell.iter().map(|&v| mesh.vertices()[v.0]).collect();
                let q = barycenter(&points);
                (q.x - center.x).powi(2) + (q.y - center.y).powi(2) + (q.z - center.z).powi(2)
            };
            distance(left)
                .partial_cmp(&distance(right))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, _)| CellId(index))
        .expect("no interior cell near the cube centre")
}

/// A localized load: the refined patch then has a much larger normal-flux jump
/// than the distant conforming interfaces, so hiding the split faces matters.
fn solve_zero_dirichlet<F>(level: &NonconformingTetraRefinement, source: F) -> Vec<f64>
where
    F: Fn(Point3) -> f64,
{
    let mesh = level.mesh();
    let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
    for &vertex in &mesh.boundary_vertices {
        assert!(
            !slaves.contains(&vertex),
            "boundary vertex {:?} is a hanging slave",
            vertex
        );
    }
    let (matrix, rhs) = level.assemble_poisson(source).unwrap();
    let mut builder = level.hanging_constraints().unwrap();
    for &vertex in &mesh.boundary_vertices {
        if !slaves.contains(&vertex) {
            builder.add(vertex.0, 0.0, &[]).unwrap();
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
    assert_eq!(u.len(), mesh.vertices.len());
    assert!(u.iter().all(|value| value.is_finite()));
    u
}

fn centered_source(center: Point3) -> impl Fn(Point3) -> f64 {
    move |q: Point3| {
        let distance =
            (q.x - center.x).powi(2) + (q.y - center.y).powi(2) + (q.z - center.z).powi(2);
        (-distance / (2.0 * 0.03 * 0.03)).exp()
    }
}

/// Affine trace of an original coarse vertex, expanded through every midpoint
/// parent: the values an interface-blind clone would use on the fine patch.
fn coarse_trace(
    vertex: VertexId,
    parents: &BTreeMap<VertexId, (VertexId, VertexId)>,
    cache: &mut BTreeMap<VertexId, BTreeMap<VertexId, f64>>,
) -> BTreeMap<VertexId, f64> {
    if let Some(cached) = cache.get(&vertex) {
        return cached.clone();
    }
    let weights = match parents.get(&vertex) {
        Some(&(a, b)) => {
            let mut combined = BTreeMap::new();
            for (root, weight) in coarse_trace(a, parents, cache) {
                *combined.entry(root).or_insert(0.0) += 0.5 * weight;
            }
            for (root, weight) in coarse_trace(b, parents, cache) {
                *combined.entry(root).or_insert(0.0) += 0.5 * weight;
            }
            combined
        }
        None => {
            let mut single = BTreeMap::new();
            single.insert(vertex, 1.0);
            single
        }
    };
    cache.insert(vertex, weights.clone());
    weights
}

fn blind_clone(mesh: &NonconformingTetraMesh, u: &[f64]) -> (NonconformingTetraMesh, Vec<f64>) {
    let mut blind_mesh = mesh.clone();
    let mut cache = BTreeMap::new();
    let mut blind_u = Vec::with_capacity(u.len());
    for vertex in 0..u.len() {
        let id = VertexId(vertex);
        let weights = coarse_trace(id, &mesh.edge_midpoint_parents, &mut cache);
        let value: f64 = weights
            .into_iter()
            .map(|(root, weight)| {
                assert!(
                    root.0 < mesh.original_vertices,
                    "coarse trace did not terminate at an original vertex"
                );
                weight * u[root.0]
            })
            .sum();
        blind_u.push(value);
    }
    // All four interface fields must go together: leaving provenance behind
    // would let the estimator still see the split face.
    blind_mesh.face_splits.clear();
    blind_mesh.edge_splits.clear();
    blind_mesh.hanging.clear();
    blind_mesh.edge_midpoint_parents.clear();
    blind_mesh.validate().unwrap();
    (blind_mesh, blind_u)
}

fn assert_positive_estimate(estimate: &ResidualEstimate, cells: usize, context: &str) {
    assert_eq!(
        estimate.cell_indicators.len(),
        cells,
        "{}: cell alignment",
        context
    );
    assert!(
        estimate
            .cell_indicators
            .iter()
            .all(|x| x.is_finite() && *x >= 0.0),
        "{}: nonfinite or negative cell indicator",
        context
    );
    assert!(
        estimate.global_indicator.is_finite() && estimate.global_indicator > 0.0,
        "{}: nonpositive global indicator",
        context
    );
}

fn assert_error_containing<F>(
    mesh: &NonconformingTetraMesh,
    u: &[f64],
    source: F,
    fragment: &str,
    context: &str,
) where
    F: Fn(Point3) -> f64,
{
    let error = match poisson_dirichlet_nonconforming_tetra(mesh, u, source) {
        Ok(_) => panic!("{}: malformed mesh was accepted", context),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains(fragment),
        "{}: unexpected error: {} (wanted '{}')",
        context,
        error,
        fragment
    );
}

/// Two affine tetrahedra sharing face `[1, 2, 3]`, used for hand-built root
/// incidence cases that the refinement driver never produces naturally.
fn two_cell_mesh() -> (NonconformingTetraMesh, Vec<f64>) {
    let affine = |q: Point3| q.x + 2.0 * q.y - q.z;
    let vertices = vec![
        p(0.0, 0.0, 0.0),
        p(1.0, 0.0, 0.3),
        p(0.2, 1.0, 0.0),
        p(0.1, 0.3, 1.0),
        p(0.5, 0.4, 0.4),
    ];
    let u = vertices.iter().map(|&q| affine(q)).collect();
    let mesh = NonconformingTetraMesh {
        vertices,
        cells: vec![
            [VertexId(0), VertexId(1), VertexId(2), VertexId(3)],
            [VertexId(1), VertexId(2), VertexId(3), VertexId(4)],
        ],
        parent_cells: vec![CellId(0), CellId(1)],
        edge_splits: BTreeMap::new(),
        edge_midpoint_parents: BTreeMap::new(),
        face_splits: BTreeSet::new(),
        hanging: Vec::new(),
        boundary_faces: Vec::new(),
        boundary_vertices: Vec::new(),
        original_vertices: 5,
    };
    mesh.validate().unwrap();
    (mesh, u)
}

/// Split the three edges of the shared face without recording a face split:
/// the legal non-converse from RFC-0006 §3.
fn add_three_edge_splits(mesh: &mut NonconformingTetraMesh, u: &mut Vec<f64>, face: [VertexId; 3]) {
    let mut added = Vec::new();
    for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[0], face[2])] {
        let key = edge_key(a, b);
        let midpoint = VertexId(mesh.vertices.len());
        let first = mesh.vertices[key.0 .0];
        let second = mesh.vertices[key.1 .0];
        mesh.vertices.push(p(
            0.5 * (first.x + second.x),
            0.5 * (first.y + second.y),
            0.5 * (first.z + second.z),
        ));
        u.push(0.5 * (u[key.0 .0] + u[key.1 .0]));
        mesh.edge_splits.insert(key, midpoint);
        mesh.edge_midpoint_parents.insert(midpoint, key);
        mesh.hanging.push(TetraHangingNode {
            vertex: midpoint,
            masters: [key.0, key.1],
        });
        added.push(midpoint);
    }
    assert_eq!(added.len(), 3);
}

fn face_incidence(mesh: &NonconformingTetraMesh) -> BTreeMap<[VertexId; 3], Vec<usize>> {
    let mut faces: BTreeMap<[VertexId; 3], Vec<usize>> = BTreeMap::new();
    for (index, cell) in mesh.cells.iter().enumerate() {
        for omit in 0..4 {
            faces
                .entry(face_key([
                    cell[(omit + 1) % 4],
                    cell[(omit + 2) % 4],
                    cell[(omit + 3) % 4],
                ]))
                .or_default()
                .push(index);
        }
    }
    faces
}

/// An interface-blind conforming predicate under-estimates exactly on a
/// hanging face; three split edges without a face key stay legal and jump-free.
#[test]
fn tetra_estimator_counts_hanging_face_jump() {
    let parent = skew_mesh(3);
    let center = center_cell(&parent);
    let corner_points: Vec<Point3> = parent.cells()[center.0]
        .iter()
        .map(|&v| parent.vertices()[v.0])
        .collect();
    let source = centered_source(barycenter(&corner_points));
    let level = NonconformingTetraRefinement::new(&parent, &[center]).unwrap();
    let mesh = level.mesh();
    let u = solve_zero_dirichlet(&level, &source);
    assert!(
        !mesh.face_splits.is_empty(),
        "the patch produced no split root"
    );

    let scaled = |q: Point3| 1e-3 * source(q);
    let aware = poisson_dirichlet_nonconforming_tetra(mesh, &u, scaled).unwrap();
    assert_positive_estimate(&aware, mesh.cells.len(), "aware estimate");

    let (blind_mesh, blind_u) = blind_clone(mesh, &u);
    assert!(blind_mesh.face_splits.is_empty());
    assert!(blind_mesh.edge_splits.is_empty());
    assert!(blind_mesh.hanging.is_empty());
    assert!(blind_mesh.edge_midpoint_parents.is_empty());
    let blind = poisson_dirichlet_nonconforming_tetra(&blind_mesh, &blind_u, scaled).unwrap();
    assert_positive_estimate(&blind, blind_mesh.cells.len(), "blind estimate");
    assert!(
        aware.global_indicator > 1.01 * blind.global_indicator,
        "interface skip was not detected: aware={} blind={}",
        aware.global_indicator,
        blind.global_indicator
    );

    // Legal non-converse: the same two-cell patch with three split edges on the
    // shared face but no `face_splits` entry must stay Ok and jump-free. The
    // base mesh has an affine solution, so its sole two-owner face has zero
    // jump; adding the edge splits may not create one.
    let (base, base_u) = two_cell_mesh();
    let flat = |_q: Point3| 1e-3;
    let base_estimate = poisson_dirichlet_nonconforming_tetra(&base, &base_u, flat).unwrap();
    let mut three_edges = base.clone();
    let mut three_u = base_u.clone();
    let shared_face = [VertexId(1), VertexId(2), VertexId(3)];
    add_three_edge_splits(&mut three_edges, &mut three_u, shared_face);
    three_edges.validate().unwrap();
    assert!(!three_edges.face_splits.contains(&face_key(shared_face)));
    let three_estimate =
        poisson_dirichlet_nonconforming_tetra(&three_edges, &three_u, flat).unwrap();
    assert_positive_estimate(
        &three_estimate,
        three_edges.cells.len(),
        "three split edges",
    );
    assert!(
        (three_estimate.global_indicator - base_estimate.global_indicator).abs() <= 1e-12,
        "three split edges invented a jump: {} vs {}",
        three_estimate.global_indicator,
        base_estimate.global_indicator
    );
}

/// Every malformed-interface and malformed-input path is an `Err`; a valid
/// baseline and three library-built nested levels are asserted first.
#[test]
fn tetra_estimator_rejects_inconsistent_interface_incidence() {
    let parent = skew_mesh(3);
    let first_cell = interior_cell(&parent);
    let corner_points: Vec<Point3> = parent.cells()[first_cell.0]
        .iter()
        .map(|&v| parent.vertices()[v.0])
        .collect();
    let source = centered_source(barycenter(&corner_points));
    let scaled = |q: Point3| 1e-3 * source(q);
    let first = NonconformingTetraRefinement::new(&parent, &[first_cell]).unwrap();
    let mesh = first.mesh().clone();
    let u = solve_zero_dirichlet(&first, &source);
    let baseline = poisson_dirichlet_nonconforming_tetra(&mesh, &u, scaled).unwrap();
    assert_positive_estimate(&baseline, mesh.cells.len(), "valid baseline");
    let baseline_faces = face_incidence(&mesh);
    assert!(
        mesh.face_splits
            .iter()
            .all(|face| baseline_faces[face].len() <= 1),
        "library refinement produced a split root with two active owners"
    );

    // Nested chains must stay Ok: refine a fine child owning a first-level
    // hanging midpoint, then one fine child of that second level.
    let slave = mesh.hanging[0];
    let fine_child = first
        .children(first_cell)
        .unwrap()
        .iter()
        .copied()
        .find(|&id| {
            let cell = mesh.cells[id.0];
            cell.contains(&slave.masters[0]) && cell.contains(&slave.vertex)
        })
        .expect("no child owns the first-level interface edge");
    let second = first.refine(&[fine_child]).unwrap();
    let second_u = solve_zero_dirichlet(&second, &source);
    poisson_dirichlet_nonconforming_tetra(second.mesh(), &second_u, scaled)
        .expect("second-level chain was rejected");
    let second_slave = second.mesh().hanging[0];
    let third_cell = second
        .mesh()
        .cells
        .iter()
        .enumerate()
        .find(|(_, cell)| cell.contains(&second_slave.vertex))
        .map(|(index, _)| CellId(index))
        .expect("no active cell owns a second-level slave");
    let third = second.refine(&[third_cell]).unwrap();
    let third_u = solve_zero_dirichlet(&third, &source);
    poisson_dirichlet_nonconforming_tetra(third.mesh(), &third_u, scaled)
        .expect("third-level chain was rejected");

    // 1. Face incidence > 2: add a unique tetra on an existing interior face.
    // `validate()` does not count face owners, so the estimator guard fires.
    let mut incidence = mesh.clone();
    let shared: Vec<VertexId> = baseline_faces
        .iter()
        .find(|(_, owners)| owners.len() == 2)
        .map(|(face, _)| face.to_vec())
        .unwrap();
    let extra = (0..mesh.vertices.len())
        .map(VertexId)
        .find(|&vertex| {
            !shared.contains(&vertex)
                && AffineTet::new(
                    [shared[0], shared[1], shared[2], vertex].map(|v| mesh.vertices[v.0]),
                )
                .is_ok()
        })
        .expect("no vertex can form a positively oriented extra cell");
    incidence
        .cells
        .push([shared[0], shared[1], shared[2], extra]);
    incidence.parent_cells.push(mesh.parent_cells[0]);
    assert_error_containing(
        &incidence,
        &u,
        scaled,
        "tetrahedral face has more than two incident cells",
        "three-owner face",
    );

    // 2. A split root with two active owners is unreachable through library
    // refinement (asserted above), so it is constructed by hand: two affine
    // tetrahedra sharing the root face, with its three edge splits and slaves
    // recorded but no fine children. The nonconverse baseline is accepted.
    let (base, base_u) = two_cell_mesh();
    let flat = |_q: Point3| 1e-3;
    poisson_dirichlet_nonconforming_tetra(&base, &base_u, flat).expect("two-cell baseline");
    let mut two_owners = base.clone();
    let mut two_u = base_u.clone();
    let root = [VertexId(1), VertexId(2), VertexId(3)];
    add_three_edge_splits(&mut two_owners, &mut two_u, root);
    two_owners.face_splits.insert(face_key(root));
    two_owners.validate().unwrap();
    assert_error_containing(
        &two_owners,
        &two_u,
        flat,
        "split tetrahedral face has two incident active cells",
        "two-owner split root",
    );

    // 3. A root missing a forward edge split, its inverse, or a hanging rule is
    // malformed. `mesh.validate()` rejects the reciprocal-map mutations first
    // (commented per case); the hanging removal is likewise caught by the
    // active-interface-slave converse. All are still Err before any jump.
    let mut missing_edge = mesh.clone();
    let edge = *missing_edge.edge_splits.keys().next().unwrap();
    let midpoint = missing_edge.edge_splits.remove(&edge).unwrap();
    missing_edge.edge_midpoint_parents.remove(&midpoint);
    assert!(
        missing_edge.validate().is_err(),
        "validate: face split is missing a canonical edge split"
    );
    assert!(poisson_dirichlet_nonconforming_tetra(&missing_edge, &u, scaled).is_err());

    let mut missing_inverse = mesh.clone();
    let (&midpoint, _) = missing_inverse.edge_midpoint_parents.iter().next().unwrap();
    missing_inverse.edge_midpoint_parents.remove(&midpoint);
    assert!(
        missing_inverse.validate().is_err(),
        "validate: edge split midpoint has no matching parents"
    );
    assert!(poisson_dirichlet_nonconforming_tetra(&missing_inverse, &u, scaled).is_err());

    let mut missing_hanging = mesh.clone();
    missing_hanging.hanging.remove(0);
    assert!(
        missing_hanging.validate().is_err(),
        "validate: active interface midpoint is missing from hanging"
    );
    assert!(poisson_dirichlet_nonconforming_tetra(&missing_hanging, &u, scaled).is_err());

    // 4a. Leaf with zero incident active cells: remove the fine owner of one
    // canonical leaf. Reciprocal split maps survive, so the walk guard fires.
    let mut no_leaf = mesh.clone();
    no_leaf.cells.remove(78);
    no_leaf.parent_cells.remove(78);
    no_leaf.validate().unwrap();
    assert_error_containing(
        &no_leaf,
        &u,
        scaled,
        "has no incident active cell",
        "leaf without an owner",
    );

    // 4b. Leaf with two incident active cells: add a distinct tetra on that
    // same canonical leaf; no reciprocal map changes, so the guard fires.
    let mut two_leaf = mesh.clone();
    two_leaf
        .cells
        .push([VertexId(21), VertexId(64), VertexId(65), VertexId(42)]);
    two_leaf.parent_cells.push(mesh.parent_cells[0]);
    two_leaf.validate().unwrap();
    assert_error_containing(
        &two_leaf,
        &u,
        scaled,
        "must have exactly one incident active cell",
        "leaf with two owners",
    );

    // 4c/4d. Double charging and a face reached by two root walks are
    // defensive walk guards. A canonical child face has exactly one parent
    // triangle once edge splits are reciprocal, and a `BTreeSet` cannot hold a
    // duplicate root, so no validated mesh can make two root walks collide.
    // The hand mutation below aliases a second edge to an existing midpoint to
    // *try* to make two roots produce the same leaf; reciprocal validation
    // rejects the alias first (a midpoint may back only one edge). Either way
    // the estimator returns Err before any contribution can be double-counted.
    let root = *mesh.face_splits.iter().next().unwrap();
    let mut aliased = mesh.clone();
    let aliased_key = edge_key(root[0], root[1]);
    let source_key = edge_key(root[0], root[2]);
    let aliased_midpoint = mesh.edge_splits[&source_key];
    aliased.edge_splits.insert(aliased_key, aliased_midpoint);
    aliased
        .edge_midpoint_parents
        .insert(aliased_midpoint, aliased_key);
    assert!(
        aliased.validate().is_err()
            || poisson_dirichlet_nonconforming_tetra(&aliased, &u, scaled).is_err(),
        "a midpoint backed two edge splits and was accepted"
    );

    // 5. Orphan leaf: remove the master face from `face_splits` while leaving
    // its leaf faces active.
    let mut orphan = mesh.clone();
    let removed = orphan.face_splits.iter().next().copied().unwrap();
    orphan.face_splits.remove(&removed);
    orphan.validate().unwrap();
    assert_error_containing(
        &orphan,
        &u,
        scaled,
        "orphan tetrahedral split-face leaf",
        "orphan split-face leaf",
    );

    // Reconstruction contract: a slave must equal the affine average of its
    // two masters within 1e-12 * (1 + max|u|), with no internal repair.
    let mut perturbed = u.clone();
    perturbed[slave.vertex.0] += 0.1;
    assert_error_containing(
        &mesh,
        &perturbed,
        scaled,
        "solution does not satisfy hanging node constraints",
        "perturbed hanging slave",
    );

    // Input gates: solution/source finiteness, degenerate geometry and an
    // invalid reciprocal split map. Geometry and split-map failures are caught
    // by `mesh.validate()` / `AffineTet::new` at the estimator entry.
    let mut nonfinite_u = u.clone();
    nonfinite_u[0] = f64::NAN;
    assert_error_containing(
        &mesh,
        &nonfinite_u,
        scaled,
        "invalid solution vector",
        "nonfinite solution",
    );
    assert_error_containing(
        &mesh,
        &u,
        |_q: Point3| f64::NAN,
        "source function returned a nonfinite value",
        "nonfinite source",
    );

    let mut degenerate = mesh.clone();
    let cell = degenerate.cells[0];
    degenerate.vertices[cell[1].0] = degenerate.vertices[cell[0].0];
    assert!(
        degenerate.validate().is_err(),
        "validate: degenerate tetrahedral cell was accepted"
    );
    assert!(poisson_dirichlet_nonconforming_tetra(&degenerate, &u, scaled).is_err());

    let mut invalid_map = mesh.clone();
    let (&inverse_midpoint, _) = invalid_map.edge_midpoint_parents.iter().next().unwrap();
    invalid_map.edge_midpoint_parents.remove(&inverse_midpoint);
    assert!(
        invalid_map.validate().is_err(),
        "validate: inverse split entry without forward split was accepted"
    );
    assert!(poisson_dirichlet_nonconforming_tetra(&invalid_map, &u, scaled).is_err());

    // A one-incidence unsplit face is exterior: no owner pair means no jump,
    // so with zero source the global indicator must be exactly zero and Ok.
    let mut exterior = base.clone();
    exterior.cells.remove(1);
    exterior.parent_cells.remove(1);
    exterior.validate().unwrap();
    let exterior_estimate =
        poisson_dirichlet_nonconforming_tetra(&exterior, &base_u, |_q: Point3| 0.0).unwrap();
    assert_eq!(exterior_estimate.global_indicator, 0.0);
}

/// RFC-0006 §7 varying-source reference: an independent closed-form evaluation
/// of the residual that must agree cell by cell with the library estimator.
///
/// Every geometric quantity below (face normal, area, diameter, P1 gradient) is
/// recomputed from first principles; no private `src/estimator.rs` helper is
/// reused. The source is affine in space, so `f²` is quadratic and the degree-5
/// rule integrates it exactly, but `∫_K f²` is emphatically not a constant times
/// `|K|`: sampling at the mapped point matters.
#[test]
fn tetra_estimator_reference_exercises_varying_source() {
    fn sub(a: Point3, b: Point3) -> [f64; 3] {
        [a.x - b.x, a.y - b.y, a.z - b.z]
    }

    fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn difference(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    /// Unit normal and area of a flat triangular face, by hand.
    fn face_geometry(face: [Point3; 3]) -> ([f64; 3], f64) {
        let normal = cross(sub(face[1], face[0]), sub(face[2], face[0]));
        let length = normal[0].hypot(normal[1]).hypot(normal[2]);
        assert!(length > 0.0 && length.is_finite(), "degenerate hand face");
        (
            [normal[0] / length, normal[1] / length, normal[2] / length],
            0.5 * length,
        )
    }

    /// Longest physical edge of a tetrahedral cell or triangular face.
    fn longest_edge(points: &[Point3]) -> f64 {
        let mut longest: f64 = 0.0;
        for i in 0..points.len() {
            for j in i + 1..points.len() {
                let edge = sub(points[j], points[i]);
                longest = longest.max(edge[0].hypot(edge[1]).hypot(edge[2]));
            }
        }
        assert!(longest > 0.0 && longest.is_finite(), "degenerate hand edge");
        longest
    }

    fn cell_points(mesh: &NonconformingTetraMesh, cell: [VertexId; 4]) -> [Point3; 4] {
        [
            mesh.vertices[cell[0].0],
            mesh.vertices[cell[1].0],
            mesh.vertices[cell[2].0],
            mesh.vertices[cell[3].0],
        ]
    }

    /// Physical P1 gradient from the three edge vectors and Cramer's rule,
    /// independent of `AffineTet::gradients()`.
    fn cell_gradient(points: [Point3; 4], u: &[f64], cell: [VertexId; 4]) -> [f64; 3] {
        let e1 = sub(points[1], points[0]);
        let e2 = sub(points[2], points[0]);
        let e3 = sub(points[3], points[0]);
        let determinant = dot(e1, cross(e2, e3));
        assert!(determinant > 0.0, "nonpositive hand determinant");
        let mut basis = [[0.0; 3]; 4];
        for (slot, vector) in [cross(e2, e3), cross(e3, e1), cross(e1, e2)]
            .iter()
            .enumerate()
        {
            for d in 0..3 {
                basis[slot + 1][d] = vector[d] / determinant;
            }
        }
        for d in 0..3 {
            basis[0][d] = -basis[1][d] - basis[2][d] - basis[3][d];
        }
        let mut grad = [0.0; 3];
        for j in 0..4 {
            for d in 0..3 {
                grad[d] += u[cell[j].0] * basis[j][d];
            }
        }
        grad
    }

    /// `h_K² ∫_K f²` by direct degree-5 quadrature at mapped points.
    fn cell_volume_squared<F>(mesh: &NonconformingTetraMesh, cell: [VertexId; 4], source: F) -> f64
    where
        F: Fn(Point3) -> f64,
    {
        let points = cell_points(mesh, cell);
        let mapping = AffineTet::new(points).unwrap();
        let determinant = mapping.determinant();
        let mut integral = 0.0;
        for sample in dealii_rust::quadrature::tetra_degree_5() {
            let physical = mapping.map(sample.point).unwrap();
            let value = source(physical);
            integral += value * value * determinant * sample.weight;
        }
        let diameter = longest_edge(&points);
        diameter * diameter * integral
    }

    let parent = skew_mesh(3);
    let center = center_cell(&parent);
    let level = NonconformingTetraRefinement::new(&parent, &[center]).unwrap();
    let mesh = level.mesh();
    assert!(
        !mesh.face_splits.is_empty(),
        "the refined patch produced no split face"
    );

    let varying = |q: Point3| 1.0 + q.x + 2.0 * q.y - q.z;
    let u = solve_zero_dirichlet(&level, varying);
    let estimate = poisson_dirichlet_nonconforming_tetra(mesh, &u, varying).unwrap();

    // Non-vacuity of the input: a constant field would collapse the degree-5
    // volume rule to its weight sum and could hide a wrong mapped sample. The
    // affine source varies by more than 0.1 across one real cell.
    let rule = dealii_rust::quadrature::tetra_degree_5();
    let probe = AffineTet::new(cell_points(mesh, mesh.cells[0])).unwrap();
    let values: Vec<f64> = rule
        .iter()
        .map(|sample| varying(probe.map(sample.point).unwrap()))
        .collect();
    let spread = values
        .iter()
        .copied()
        .fold((f64::MAX, f64::MIN), |(low, high), value| {
            (low.min(value), high.max(value))
        });
    assert!(
        spread.1 - spread.0 > 0.1,
        "source collapsed to a constant across the quadrature points: {:?}",
        spread
    );

    // Hand reference. `hand_source` is deliberately a separate binding: the
    // temporary non-vacuity mutation changed it to `|_q: Point3| 1.0`, and the
    // cell-0 equality assertion then failed with estimator 0.2604491665732162
    // versus reference 0.1795408970807872. A second temporary mutation removed
    // the volume contribution (`reference[i] += cell_volume_squared(...)`),
    // which failed the same assertion with reference 0.06559045613366409.
    // Both mutations were reverted and the revert was confirmed by diff. The
    // equality below is therefore not a weight-sum check: it detects wrong
    // source sampling and a missing volume term.
    let hand_source = |q: Point3| varying(q);
    let mut reference = vec![0.0; mesh.cells.len()];
    for (i, &cell) in mesh.cells.iter().enumerate() {
        reference[i] += cell_volume_squared(mesh, cell, &hand_source);
    }

    let gradients: Vec<[f64; 3]> = mesh
        .cells
        .iter()
        .map(|&cell| cell_gradient(cell_points(mesh, cell), &u, cell))
        .collect();
    let faces = face_incidence(mesh);

    // Split roots from explicit provenance only. This is a single-level patch:
    // each root has exactly one coarse owner and each canonical leaf one fine
    // owner; those structural facts are asserted rather than assumed.
    for &root in &mesh.face_splits {
        let owners = &faces[&root];
        assert_eq!(
            owners.len(),
            1,
            "split root must have one coarse owner on this patch"
        );
        let coarse = owners[0];
        let root_points = [
            mesh.vertices[root[0].0],
            mesh.vertices[root[1].0],
            mesh.vertices[root[2].0],
        ];
        let master_length = longest_edge(&root_points);
        let m01 = mesh.edge_splits[&edge_key(root[0], root[1])];
        let m12 = mesh.edge_splits[&edge_key(root[1], root[2])];
        let m20 = mesh.edge_splits[&edge_key(root[2], root[0])];
        let leaves = [
            [root[0], m01, m20],
            [m01, root[1], m12],
            [m20, m12, root[2]],
            [m01, m12, m20],
        ];
        for leaf in leaves {
            let key = face_key(leaf);
            let leaf_owners = &faces[&key];
            assert_eq!(
                leaf_owners.len(),
                1,
                "split leaf must have one fine owner on this patch"
            );
            let fine = leaf_owners[0];
            assert_ne!(fine, coarse, "leaf charged to its own coarse owner");
            let leaf_points = [
                mesh.vertices[key[0].0],
                mesh.vertices[key[1].0],
                mesh.vertices[key[2].0],
            ];
            let (normal, area) = face_geometry(leaf_points);
            let leaf_length = longest_edge(&leaf_points);
            let jump = dot(difference(gradients[coarse], gradients[fine]), normal);
            let square = jump * jump;
            reference[coarse] += 0.5 * master_length * area * square;
            reference[fine] += 0.5 * leaf_length * area * square;
        }
    }

    // Ordinary unsplit interior faces keep the closed-form two-owner charge.
    for (key, owners) in &faces {
        if mesh.face_splits.contains(key) || owners.len() != 2 {
            continue;
        }
        let points = [
            mesh.vertices[key[0].0],
            mesh.vertices[key[1].0],
            mesh.vertices[key[2].0],
        ];
        let (normal, area) = face_geometry(points);
        let length = longest_edge(&points);
        let jump = dot(
            difference(gradients[owners[0]], gradients[owners[1]]),
            normal,
        );
        let charge = 0.5 * length * area * jump * jump;
        reference[owners[0]] += charge;
        reference[owners[1]] += charge;
    }

    assert_eq!(estimate.cell_indicators.len(), mesh.cells.len());
    assert!(estimate
        .cell_indicators
        .iter()
        .all(|value| value.is_finite()));
    for (index, (&got, &squared)) in estimate.cell_indicators.iter().zip(&reference).enumerate() {
        assert!(
            squared.is_finite() && squared >= 0.0,
            "cell {} reference",
            index
        );
        let want = squared.sqrt();
        assert!(
            (got - want).abs() <= 1e-10,
            "cell {} indicator mismatch: estimator {} vs hand reference {} (squared {} vs {})",
            index,
            got,
            want,
            got * got,
            squared
        );
    }
    let expected_global = reference.iter().sum::<f64>().sqrt();
    assert!(
        (estimate.global_indicator - expected_global).abs() <= 1e-10,
        "global indicator mismatch: estimator {} vs hand reference {}",
        estimate.global_indicator,
        expected_global
    );
}

/// Direct cell-wise L² by degree-five tetrahedral quadrature, independent of
/// `tetra_field::evaluate` and of the example's own diagnostic helper. Returns
/// (total, boundary-cell, interior-cell) L²; a cell is a boundary cell when any
/// of its active vertices is an exterior vertex.
fn direct_l2_partition(mesh: &NonconformingTetraMesh, u: &[f64]) -> (f64, f64, f64) {
    let rule = tetra_degree_5();
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let mut total_squared = 0.0;
    let mut boundary_squared = 0.0;
    for &cell in &mesh.cells {
        let map = AffineTet::new(cell.map(|v| mesh.vertices[v.0])).unwrap();
        let determinant = map.determinant();
        let mut cell_squared = 0.0;
        for sample in &rule {
            let physical = map.map(sample.point).unwrap();
            let shapes = tetra::shape_values(sample.point);
            let u_h: f64 = (0..4).map(|j| shapes[j] * u[cell[j].0]).sum();
            let difference = u_h - estimator_example::exact(physical);
            cell_squared += sample.weight * determinant * difference * difference;
        }
        total_squared += cell_squared;
        if cell.iter().any(|vertex| boundary.contains(vertex)) {
            boundary_squared += cell_squared;
        }
    }
    (
        total_squared.sqrt(),
        boundary_squared.sqrt(),
        (total_squared - boundary_squared).sqrt(),
    )
}

/// RFC-0006 §7 manufactured-solution estimator loop over ≥3 refinement cycles.
///
/// u = x² + 2y² + 3z², f = -12, `unit_cube(4)`, θ = 1.0, no mark cap. The whole
/// interior patch is seeded in one call, later marks are edge-closed, and the
/// strict ADR-0007 D3 Dirichlet guard is never relaxed: every cycle solves with
/// one builder and exactly one Dirichlet rule per boundary vertex. L² is
/// direct degree-five quadrature, never `tetra_field::evaluate`.
///
/// Non-vacuity is asserted by growing free DoFs and real cell growth each cycle.
/// Measured on `unit_cube(4)` (total / boundary-cell / interior-cell L², free
/// DoFs): `6.372898741731e-2 / 6.063827663131e-2 / 1.960569418356e-2, 53`,
/// `1.585133797763e-2 / 1.233267240371e-2 / 9.958418903819e-3, 659`,
/// `3.947345112745e-3 / 2.325321697936e-3 / 3.189735481231e-3, 6407`,
/// `9.851952837569e-4 / 4.243531593354e-4 / 8.891198700394e-4, 56207`.
/// Ratios are `0.248730, 0.249023, 0.249584`; the boundary term drops `4.92×`
/// on the first edge-closed cycle and the final total L² is `0.01546 ×` initial.
#[test]
fn tetra_manufactured_solution_estimator_loop_converges() {
    const MAX_CYCLES: usize = 3;

    let parent = TetMesh::unit_cube(4).unwrap();
    let initial = estimator_example::interior_cells(parent.vertices(), parent.cells());
    assert!(
        !initial.is_empty(),
        "unit_cube(4) has no interior parent cell"
    );
    // One call seeds every interior cell, so the first internal interfaces have
    // two refined owners and their midpoints are legitimately free.
    let refinement = NonconformingTetraRefinement::new(&parent, &initial).unwrap();
    let mesh = refinement.mesh();

    // Exercise edge closure explicitly before the loop: a real boundary-adjacent
    // mark from `mark_bulk` must bring its edge neighbours into the refined set,
    // and the strict guard must then accept the solve with a full Dirichlet set.
    let baseline = estimator_example::solve(&refinement, &[]).unwrap();
    let eta = poisson_dirichlet_nonconforming_tetra(mesh, &baseline.u, estimator_example::source)
        .unwrap();
    estimator_example::check_estimate(mesh, &eta.cell_indicators, eta.global_indicator).unwrap();
    let bulk = mark_bulk(&eta.cell_indicators, 1.0).unwrap();
    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let candidate = bulk
        .iter()
        .copied()
        .find(|id| {
            mesh.cells[id.0]
                .iter()
                .any(|vertex| boundary.contains(vertex))
        })
        .expect("bulk marking produced no boundary-adjacent candidate");
    let closed = estimator_example::edge_closed_marks(mesh, &[candidate]);
    assert!(closed.contains(&candidate));
    assert!(
        closed.len() > 1,
        "edge closure refined only the candidate cell"
    );
    let closed_refinement = refinement.refine(&closed).unwrap();
    estimator_example::assert_no_boundary_slaves(closed_refinement.mesh());
    let closed_solve = estimator_example::solve(&closed_refinement, &[]).unwrap();
    assert_eq!(
        closed_solve.dirichlet_rules,
        closed_refinement.mesh().boundary_vertices.len(),
        "closure exercise: exactly one Dirichlet rule per boundary vertex"
    );

    let mut refinement = refinement;
    let mut previous_l2: Option<f64> = None;
    let mut previous_dofs = 0usize;
    let mut initial_l2 = 0.0;
    let mut ratios = Vec::new();
    let mut history = Vec::new();
    for cycle in 0..=MAX_CYCLES {
        let solved = estimator_example::solve(&refinement, &[]).unwrap_or_else(|error| {
            panic!("cycle {} solve failed: {}", cycle, error);
        });
        assert!(
            solved.residual.is_finite() && solved.iterations > 0,
            "cycle {} solve diagnostics",
            cycle
        );
        assert_eq!(
            solved.dirichlet_rules,
            refinement.mesh().boundary_vertices.len(),
            "cycle {}: one Dirichlet rule per retained boundary vertex",
            cycle
        );
        estimator_example::assert_no_boundary_slaves(refinement.mesh());
        assert!(
            solved.free_dofs > previous_dofs,
            "cycle {}: free DoFs did not grow ({} -> {})",
            cycle,
            previous_dofs,
            solved.free_dofs
        );
        previous_dofs = solved.free_dofs;

        let (l2, boundary_l2, interior_l2) = direct_l2_partition(refinement.mesh(), &solved.u);
        assert!(
            l2.is_finite() && l2 >= 0.0 && boundary_l2.is_finite() && interior_l2.is_finite(),
            "cycle {}: nonfinite L2 partition",
            cycle
        );
        history.push((cycle, l2, boundary_l2, interior_l2, solved.free_dofs));
        if let Some(previous) = previous_l2 {
            assert!(
                l2 < previous,
                "cycle {}: total L2 was not strictly decreasing: {} -> {}",
                cycle,
                previous,
                l2
            );
            ratios.push(l2 / previous);
        } else {
            initial_l2 = l2;
        }
        previous_l2 = Some(l2);
        if cycle == MAX_CYCLES {
            break;
        }

        let eta = poisson_dirichlet_nonconforming_tetra(
            refinement.mesh(),
            &solved.u,
            estimator_example::source,
        )
        .unwrap_or_else(|error| panic!("cycle {} estimate failed: {}", cycle, error));
        estimator_example::check_estimate(
            refinement.mesh(),
            &eta.cell_indicators,
            eta.global_indicator,
        )
        .unwrap();
        let bulk = mark_bulk(&eta.cell_indicators, 1.0).unwrap();
        assert!(
            !bulk.is_empty(),
            "cycle {}: mark_bulk returned no cell",
            cycle
        );
        let marked = estimator_example::edge_closed_marks(refinement.mesh(), &bulk);
        assert!(
            !marked.is_empty(),
            "cycle {}: edge closure removed every mark",
            cycle
        );

        let cells_before = refinement.mesh().cells.clone();
        let stale = marked[0];
        let stale_cell = cells_before[stale.0];
        let before_len = cells_before.len();
        refinement = refinement.refine(&marked).unwrap_or_else(|error| {
            panic!("cycle {} refine failed: {}", cycle, error);
        });
        estimator_example::assert_no_boundary_slaves(refinement.mesh());
        assert!(
            refinement.mesh().cells.len() > before_len,
            "cycle {} did not refine any cell",
            cycle
        );
        assert_ne!(
            refinement.mesh().cells[stale.0],
            stale_cell,
            "cycle {}: a stale CellId still addresses the same cell",
            cycle
        );
    }
    assert_eq!(ratios.len(), MAX_CYCLES, "expected three refinement cycles");
    assert!(
        history[1].2 <= history[0].2 / 4.0,
        "first edge-closed cycle did not cut boundary L2 by at least 4x: {} -> {}",
        history[0].2,
        history[1].2
    );
    let final_l2 = previous_l2.unwrap();
    assert!(
        final_l2 < 0.6 * initial_l2,
        "final L2 {} is not below 0.6 * initial {}",
        final_l2,
        initial_l2
    );
    for (cycle, total, boundary, interior, dofs) in &history {
        println!(
            "manufactured tetra cycle {}: total={:.12e} boundary={:.12e} interior={:.12e} free_dofs={}",
            cycle, total, boundary, interior, dofs
        );
    }
    println!(
        "manufactured tetra loop: ratios={:?} final={:.12e}",
        ratios, final_l2
    );
}

/// RFC-0006 §7 boundary-slave decision: the baseline solve passes, an injected
/// boundary slave is rejected, boundary marks are removed by the interior
/// filter, and the next solve passes with exactly one rule per boundary vertex.
#[test]
fn tetra_boundary_slave_decision_test() {
    let parent = TetMesh::unit_cube(4).unwrap();
    let initial = estimator_example::interior_cells(parent.vertices(), parent.cells());
    let baseline_refinement = NonconformingTetraRefinement::new(&parent, &initial[..1]).unwrap();
    let baseline = estimator_example::solve(&baseline_refinement, &[])
        .expect("interior-refined baseline must pass the boundary-slave guard");
    let mesh = baseline_refinement.mesh();

    let boundary: BTreeSet<VertexId> = mesh.boundary_vertices.iter().copied().collect();
    let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
    assert!(
        boundary.iter().all(|vertex| !slaves.contains(vertex)),
        "baseline unexpectedly has a boundary hanging slave"
    );
    assert_eq!(
        baseline.dirichlet_rules,
        boundary.len(),
        "baseline must add exactly one Dirichlet rule per boundary vertex"
    );

    // The injected vertex is a real boundary vertex that the mesh itself does
    // not list as a slave, so the guard can only fire via the parameter path.
    let victim = *boundary.iter().next().unwrap();
    assert!(!slaves.contains(&victim));
    let injected = [TetraHangingNode {
        vertex: victim,
        masters: [mesh.cells[0][0], mesh.cells[0][1]],
    }];
    let error = match estimator_example::solve(&baseline_refinement, &injected) {
        Err(error) => error,
        Ok(_) => panic!("injected boundary slave was accepted"),
    };
    assert!(
        error.to_string().contains("boundary vertex"),
        "unexpected injected-slave error: {}",
        error
    );

    // A boundary-adjacent mark from the real estimator is dropped by the
    // interior filter rather than relaxing Dirichlet on a boundary slave.
    let eta = poisson_dirichlet_nonconforming_tetra(mesh, &baseline.u, estimator_example::source)
        .expect("baseline estimate");
    estimator_example::check_estimate(mesh, &eta.cell_indicators, eta.global_indicator).unwrap();
    let bulk = mark_bulk(&eta.cell_indicators, 0.3).unwrap();
    let interior: BTreeSet<CellId> = estimator_example::interior_cells(&mesh.vertices, &mesh.cells)
        .into_iter()
        .collect();
    let boundary_candidate = bulk
        .iter()
        .copied()
        .find(|id| !interior.contains(id))
        .expect("mark_bulk produced no boundary-adjacent candidate");
    let retained = estimator_example::filter_interior(mesh, bulk, usize::MAX);
    assert!(!retained.is_empty());
    assert!(
        retained.iter().all(|id| interior.contains(id)),
        "interior filter kept a boundary-adjacent cell"
    );
    assert!(
        !retained.contains(&boundary_candidate),
        "interior filter kept the boundary-adjacent candidate {:?}",
        boundary_candidate
    );

    let advanced = baseline_refinement.refine(&retained[..2]).unwrap();
    let solved = estimator_example::solve(&advanced, &[])
        .expect("solve after interior-only refinement must pass the guard");
    let advanced_mesh = advanced.mesh();
    let new_slaves: BTreeSet<VertexId> = advanced_mesh.hanging.iter().map(|h| h.vertex).collect();
    assert!(
        advanced_mesh
            .boundary_vertices
            .iter()
            .all(|vertex| !new_slaves.contains(vertex)),
        "refinement introduced a boundary hanging slave"
    );
    assert_eq!(
        solved.dirichlet_rules,
        advanced_mesh.boundary_vertices.len(),
        "one Dirichlet rule per retained boundary vertex after refinement"
    );
}

/// ADR-0009 rev 1 / RFC-0006 rev 1 positive regression: refining BOTH neighbours
/// of a shared face leaves the persistent split key with no active coarse owner
/// and each terminal leaf with two fine owners. That is legal conforming
/// refinement; the estimator must accept it and charge the jump symmetrically to
/// both owners, not reject it. A fully-free midpoint (all cells around an
/// interior edge refined) is likewise legal and must not be rejected.
///
/// Per-cell indicators are checked against a first-principles hand reference
/// with a zero source, so only jump terms contribute and the symmetric
/// `0.5 * h_leaf * A_leaf * jump²` charge is isolated exactly.
#[test]
fn tetra_estimator_accepts_two_owner_split_leaf() {
    fn sub(a: Point3, b: Point3) -> [f64; 3] {
        [a.x - b.x, a.y - b.y, a.z - b.z]
    }
    fn vec_diff(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn face_geometry(f: [Point3; 3]) -> ([f64; 3], f64) {
        let normal = cross(sub(f[1], f[0]), sub(f[2], f[0]));
        let length = normal[0].hypot(normal[1]).hypot(normal[2]);
        assert!(length > 0.0 && length.is_finite(), "degenerate hand face");
        (
            [normal[0] / length, normal[1] / length, normal[2] / length],
            0.5 * length,
        )
    }
    fn longest_edge(points: &[Point3]) -> f64 {
        let mut longest: f64 = 0.0;
        for i in 0..points.len() {
            for j in i + 1..points.len() {
                let d = sub(points[j], points[i]);
                longest = longest.max(d[0].hypot(d[1]).hypot(d[2]));
            }
        }
        longest
    }
    fn gradient(points: [Point3; 4], cell: [VertexId; 4], u: &[f64]) -> [f64; 3] {
        let e1 = sub(points[1], points[0]);
        let e2 = sub(points[2], points[0]);
        let e3 = sub(points[3], points[0]);
        let determinant = dot(e1, cross(e2, e3));
        assert!(determinant > 0.0, "nonpositive hand determinant");
        let mut basis = [[0.0; 3]; 4];
        for (slot, v) in [cross(e2, e3), cross(e3, e1), cross(e1, e2)]
            .iter()
            .enumerate()
        {
            for d in 0..3 {
                basis[slot + 1][d] = v[d] / determinant;
            }
        }
        for d in 0..3 {
            basis[0][d] = -basis[1][d] - basis[2][d] - basis[3][d];
        }
        let mut g = [0.0; 3];
        for j in 0..4 {
            for d in 0..3 {
                g[d] += u[cell[j].0] * basis[j][d];
            }
        }
        g
    }
    fn face_points(mesh: &NonconformingTetraMesh, face: [VertexId; 3]) -> [Point3; 3] {
        face.map(|v| mesh.vertices[v.0])
    }
    fn canonical_leaves(mesh: &NonconformingTetraMesh, root: [VertexId; 3]) -> [[VertexId; 3]; 4] {
        let m01 = mesh.edge_splits[&edge_key(root[0], root[1])];
        let m12 = mesh.edge_splits[&edge_key(root[1], root[2])];
        let m20 = mesh.edge_splits[&edge_key(root[2], root[0])];
        [
            [root[0], m01, m20],
            [m01, root[1], m12],
            [m20, m12, root[2]],
            [m01, m12, m20],
        ]
    }
    fn tet_face_incidence(mesh: &TetMesh) -> BTreeMap<[VertexId; 3], Vec<usize>> {
        let mut faces: BTreeMap<[VertexId; 3], Vec<usize>> = BTreeMap::new();
        for (i, cell) in mesh.cells().iter().enumerate() {
            for omit in 0..4 {
                faces
                    .entry(face_key([
                        cell[(omit + 1) % 4],
                        cell[(omit + 2) % 4],
                        cell[(omit + 3) % 4],
                    ]))
                    .or_default()
                    .push(i);
            }
        }
        faces
    }

    // ---- Part 1: both neighbours of an interior face refined ----
    let parent = TetMesh::unit_cube(4).unwrap();
    let boundary: BTreeSet<VertexId> = parent.boundary_vertices().iter().copied().collect();
    let parent_faces = tet_face_incidence(&parent);
    let (shared, owners) = parent_faces
        .iter()
        .find(|(face, owners)| owners.len() == 2 && face.iter().all(|v| !boundary.contains(v)))
        .map(|(face, owners)| (*face, owners.clone()))
        .expect("no interior face shared by two parent cells");
    let refinement =
        NonconformingTetraRefinement::new(&parent, &[CellId(owners[0]), CellId(owners[1])])
            .unwrap();
    let mesh = refinement.mesh();
    let solved = estimator_example::solve(&refinement, &[]).unwrap();
    let estimate = poisson_dirichlet_nonconforming_tetra(mesh, &solved.u, |_q: Point3| 0.0)
        .expect("two-owner split leaf was rejected");
    assert_positive_estimate(&estimate, mesh.cells.len(), "two-owner split leaf");

    // Topology: the shared face is a zero-owner split root whose terminal leaves
    // have two fine owners. This is the case the old guard wrongly rejected.
    let faces = face_incidence(mesh);
    let shared_key = face_key(shared);
    assert!(
        mesh.face_splits.contains(&shared_key),
        "refining both neighbours left no split root"
    );
    assert!(
        faces.get(&shared_key).map_or(true, |o| o.is_empty()),
        "shared split root unexpectedly still has a coarse owner"
    );
    let two_owner_leaves: Vec<[VertexId; 3]> = canonical_leaves(mesh, shared_key)
        .iter()
        .copied()
        .filter(|leaf| faces.get(&face_key(*leaf)).map_or(false, |o| o.len() == 2))
        .collect();
    assert!(
        !two_owner_leaves.is_empty(),
        "shared root produced no two-owner terminal leaf"
    );

    // This patch has no nested split faces, so every canonical leaf is terminal
    // and charged exactly once by the root walk. Reproduce that walk by hand.
    for &root in &mesh.face_splits {
        for leaf in canonical_leaves(mesh, root) {
            assert!(
                !mesh.face_splits.contains(&face_key(leaf)),
                "fixture unexpectedly has a nested split face"
            );
        }
    }
    let charged: BTreeSet<[VertexId; 3]> = mesh
        .face_splits
        .iter()
        .flat_map(|&root| canonical_leaves(mesh, root))
        .map(face_key)
        .collect();
    let grads: Vec<[f64; 3]> = mesh
        .cells
        .iter()
        .map(|&cell| gradient(cell.map(|v| mesh.vertices[v.0]), cell, &solved.u))
        .collect();
    let mut reference = vec![0.0; mesh.cells.len()];
    for (key, incident) in &faces {
        if mesh.face_splits.contains(key) || charged.contains(key) || incident.len() != 2 {
            continue;
        }
        let pts = face_points(mesh, *key);
        let (normal, area) = face_geometry(pts);
        let length = longest_edge(&pts);
        let jump = dot(vec_diff(grads[incident[0]], grads[incident[1]]), normal);
        let charge = 0.5 * length * area * jump * jump;
        reference[incident[0]] += charge;
        reference[incident[1]] += charge;
    }
    for &root in &mesh.face_splits {
        let coarse = faces.get(&root).and_then(|o| o.first().copied());
        let master_length = coarse.map(|_| longest_edge(&face_points(mesh, root)));
        for leaf in canonical_leaves(mesh, root) {
            let key = face_key(leaf);
            let incident = &faces[&key];
            let pts = face_points(mesh, key);
            let (normal, area) = face_geometry(pts);
            let leaf_length = longest_edge(&pts);
            match (incident.len(), coarse, master_length) {
                (1, Some(coarse_cell), Some(master)) => {
                    let fine = incident[0];
                    let jump = dot(vec_diff(grads[coarse_cell], grads[fine]), normal);
                    reference[coarse_cell] += 0.5 * master * area * jump * jump;
                    reference[fine] += 0.5 * leaf_length * area * jump * jump;
                }
                (2, None, None) => {
                    let jump = dot(vec_diff(grads[incident[0]], grads[incident[1]]), normal);
                    let charge = 0.5 * leaf_length * area * jump * jump;
                    reference[incident[0]] += charge;
                    reference[incident[1]] += charge;
                }
                (1, None, None) => {}
                other => panic!("unexpected split-leaf taxonomy: {:?}", other),
            }
        }
    }
    for (index, (&got, &squared)) in estimate.cell_indicators.iter().zip(&reference).enumerate() {
        assert!(
            (got - squared.sqrt()).abs() <= 1e-10,
            "cell {} indicator {} vs symmetric hand reference {}",
            index,
            got,
            squared.sqrt()
        );
    }
    // Non-vacuity: at least one two-owner leaf has a nonzero jump, so the
    // symmetric branch was actually exercised rather than silently zero.
    assert!(
        two_owner_leaves.iter().any(|leaf| {
            let key = face_key(*leaf);
            let incident = &faces[&key];
            let (normal, _) = face_geometry(face_points(mesh, key));
            dot(vec_diff(grads[incident[0]], grads[incident[1]]), normal).abs() > 1e-12
        }),
        "no two-owner leaf carried a nonzero jump"
    );

    // ---- Part 2: fully-free midpoint (all cells around an interior edge refined) ----
    let mut edge_cells: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
    for (i, cell) in parent.cells().iter().enumerate() {
        if cell.iter().any(|v| boundary.contains(v)) {
            continue;
        }
        for a in 0..4 {
            for b in a + 1..4 {
                let (x, y) = (cell[a], cell[b]);
                let key = if x < y { (x, y) } else { (y, x) };
                edge_cells.entry(key).or_default().push(i);
            }
        }
    }
    let (_, star) = edge_cells
        .into_iter()
        .max_by_key(|(_, cells)| cells.len())
        .expect("no strictly interior edge star");
    let marks: Vec<CellId> = star.iter().map(|&i| CellId(i)).collect();
    let free_refinement = NonconformingTetraRefinement::new(&parent, &marks).unwrap();
    let free_mesh = free_refinement.mesh();
    assert!(
        free_mesh
            .edge_splits
            .values()
            .any(|m| !free_mesh.hanging.iter().any(|h| h.vertex == *m)),
        "edge star produced no fully-free midpoint"
    );
    let free_solved = estimator_example::solve(&free_refinement, &[]).unwrap();
    let free_estimate =
        poisson_dirichlet_nonconforming_tetra(free_mesh, &free_solved.u, estimator_example::source)
            .expect("fully-free midpoint was rejected");
    assert_positive_estimate(&free_estimate, free_mesh.cells.len(), "fully-free midpoint");
}
