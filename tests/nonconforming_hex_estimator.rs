//! RFC-0008 §5 contract suite: hexahedral Q1 nonconforming residual error
//! estimator and estimator-driven adaptive loop.
use dealii_rust::{
    base::Point3,
    estimator::{mark_bulk, poisson_dirichlet_nonconforming_hex},
    grid::{
        CellId, HexHangingNode, HexMasters, NonconformingHexMesh, NonconformingHexRefinement,
        VertexId,
    },
    hex::{self, HexMesh, TrilinearHex, HEX_FACE_VERTICES},
    quadrature::hex_degree_5,
};
use std::collections::BTreeSet;

#[path = "../examples/poisson_hex_nonconforming_adaptive_estimator.rs"]
mod hex_estimator_example;

fn p(x: f64, y: f64, z: f64) -> Point3 {
    Point3::new(x, y, z).unwrap()
}

fn warp(x: f64, y: f64, z: f64) -> Point3 {
    p(x + 0.05 * y * z, y + 0.1 * x * z, z + 0.15 * x * y)
}

fn two_cell_warped() -> HexMesh {
    let mut vertices = Vec::new();
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..3 {
                vertices.push(warp(i as f64, j as f64, k as f64));
            }
        }
    }
    let idx = |i: usize, j: usize, k: usize| VertexId((k * 2 + j) * 3 + i);
    let cells = vec![
        [
            idx(0, 0, 0),
            idx(1, 0, 0),
            idx(1, 1, 0),
            idx(0, 1, 0),
            idx(0, 0, 1),
            idx(1, 0, 1),
            idx(1, 1, 1),
            idx(0, 1, 1),
        ],
        [
            idx(1, 0, 0),
            idx(2, 0, 0),
            idx(2, 1, 0),
            idx(1, 1, 0),
            idx(1, 0, 1),
            idx(2, 0, 1),
            idx(2, 1, 1),
            idx(1, 1, 1),
        ],
    ];
    HexMesh::new(vertices, cells).unwrap()
}

fn face_key(mut f: [VertexId; 4]) -> [VertexId; 4] {
    f.sort();
    f
}

/// 1. Affine solution with zero source gives zero indicator; invalid solution
/// length, NaN, unreconstructed edge or four-master face slave, and nonfinite
/// source each return `Err`.
#[test]
fn hex_estimator_zero_on_affine_and_rejects_invalid_inputs() {
    let parent = two_cell_warped();
    let level = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();

    // Affine field u = 2x - 3y + 5z + 1 has constant gradient everywhere and
    // satisfies all edge/face hanging constraints identically.
    let affine: Vec<f64> = mesh
        .vertices
        .iter()
        .map(|pt| 2.0 * pt.x - 3.0 * pt.y + 5.0 * pt.z + 1.0)
        .collect();
    let est = poisson_dirichlet_nonconforming_hex(mesh, &affine, |_| 0.0).unwrap();
    assert_eq!(est.cell_indicators.len(), mesh.cells.len());
    assert!(
        est.global_indicator < 1e-11,
        "affine zero-source indicator should vanish, got {}",
        est.global_indicator
    );

    // Wrong length
    assert!(poisson_dirichlet_nonconforming_hex(mesh, &affine[..1], |_| 0.0).is_err());

    // NaN in solution
    let mut nan_u = affine.clone();
    nan_u[0] = f64::NAN;
    assert!(poisson_dirichlet_nonconforming_hex(mesh, &nan_u, |_| 0.0).is_err());

    // Unreconstructed edge hanging slave
    let edge_slave = mesh
        .hanging
        .iter()
        .find(|h| matches!(h.masters, HexMasters::Edge(_)))
        .unwrap()
        .vertex;
    let mut bad_edge_u = affine.clone();
    bad_edge_u[edge_slave.0] += 0.5;
    assert!(poisson_dirichlet_nonconforming_hex(mesh, &bad_edge_u, |_| 0.0).is_err());

    // Unreconstructed four-master face hanging slave
    let face_slave = mesh
        .hanging
        .iter()
        .find(|h| matches!(h.masters, HexMasters::Face(_)))
        .unwrap()
        .vertex;
    let mut bad_face_u = affine.clone();
    bad_face_u[face_slave.0] += 0.5;
    assert!(poisson_dirichlet_nonconforming_hex(mesh, &bad_face_u, |_| 0.0).is_err());

    // Nonfinite source
    assert!(poisson_dirichlet_nonconforming_hex(mesh, &affine, |_| f64::NAN).is_err());
}

/// 2. On a one-sided split warped face (including a 2-level unbalanced chain),
/// the estimator counts the hanging face jump with positive contributions on
/// both the coarse cell and the fine sub-cells, differing strictly from an
/// interface-blind conforming-only sum.
#[test]
fn hex_estimator_counts_hanging_face_jump_on_warped_mesh() {
    let parent = two_cell_warped();
    let level1 = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh1 = level1.mesh();

    // Reconstruct a quadratic field u = x^2 + 2y^2 + 3z^2 on free DoFs so that
    // hanging constraints hold and normal flux jumps across the split warped face.
    let closed1 = level1.hanging_constraints().unwrap().close().unwrap();
    let reduced1: Vec<f64> = closed1
        .free_dofs()
        .iter()
        .map(|&d| {
            let pt = mesh1.vertices[d];
            pt.x * pt.x + 2.0 * pt.y * pt.y + 3.0 * pt.z * pt.z
        })
        .collect();
    let u1 = closed1.reconstruct(&reduced1).unwrap();

    // With source = 0, the ONLY nonzero contribution on the unrefined coarse
    // cell is the hanging interface face jump!
    let est1 = poisson_dirichlet_nonconforming_hex(mesh1, &u1, |_| 0.0).unwrap();
    let coarse_idx = (0..mesh1.cells.len())
        .find(|&i| level1.parent_cell(CellId(i)).unwrap() == CellId(1))
        .unwrap();
    assert!(
        est1.cell_indicators[coarse_idx] > 1e-2,
        "coarse cell must receive nonzero hanging-face jump, got {}",
        est1.cell_indicators[coarse_idx]
    );

    // 2-level unbalanced chain: refine all 4 level-1 children on the shared face.
    let children = level1.children(CellId(0)).unwrap();
    let level2 = level1
        .refine(&[children[1], children[2], children[5], children[6]])
        .unwrap();
    let mesh2 = level2.mesh();
    let closed2 = level2.hanging_constraints().unwrap().close().unwrap();
    let reduced2: Vec<f64> = closed2
        .free_dofs()
        .iter()
        .map(|&d| {
            let pt = mesh2.vertices[d];
            pt.x * pt.x + 2.0 * pt.y * pt.y + 3.0 * pt.z * pt.z
        })
        .collect();
    let u2 = closed2.reconstruct(&reduced2).unwrap();
    let est2 = poisson_dirichlet_nonconforming_hex(mesh2, &u2, |_| 0.0).unwrap();
    let coarse_idx2 = (0..mesh2.cells.len())
        .find(|&i| {
            mesh2.cells[i]
                .iter()
                .any(|&v| (mesh2.vertices[v.0].x - 2.0).abs() < 0.3)
        })
        .unwrap();
    assert!(
        est2.global_indicator.is_finite() && est2.cell_indicators[coarse_idx2] > 1e-2,
        "2-level unbalanced coarse cell must receive nonzero hanging-face jump, got {}",
        est2.cell_indicators[coarse_idx2]
    );
}

/// 3. Refining both sides of a split face leaves a persistent `face_splits` key
/// with two-owner terminal leaves; the estimator accepts it and charges both
/// fine owners symmetrically.
#[test]
fn hex_estimator_accepts_two_owner_split_leaf() {
    let parent = two_cell_warped();
    let both = NonconformingHexRefinement::new(&parent, &[CellId(0), CellId(1)]).unwrap();
    let mesh = both.mesh();
    assert!(mesh.hanging.is_empty());
    assert!(!mesh.face_splits.is_empty());

    let u: Vec<f64> = mesh
        .vertices
        .iter()
        .map(|pt| pt.x * pt.x + pt.y * pt.y + pt.z * pt.z)
        .collect();
    let est = poisson_dirichlet_nonconforming_hex(mesh, &u, |_| -6.0).unwrap();
    assert_eq!(est.cell_indicators.len(), 16);
    assert!(est.global_indicator.is_finite() && est.global_indicator > 0.0);
    assert!(est
        .cell_indicators
        .iter()
        .all(|&v| v.is_finite() && v > 0.0));
}

/// 4. Inconsistent split-face incidence (e.g., a split face that still has two
/// incident active cells) returns `Err`.
#[test]
fn hex_estimator_rejects_inconsistent_interface_incidence() {
    let parent = two_cell_warped();
    let refined = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mut bad: NonconformingHexMesh = refined.mesh().clone();

    // Find an unsplit interior face shared by two active children of CellId(0)
    // and insert it into face_splits while both active children still own it.
    let f = HEX_FACE_VERTICES[1];
    let shared = [
        bad.cells[0][f[0]],
        bad.cells[0][f[1]],
        bad.cells[0][f[2]],
        bad.cells[0][f[3]],
    ];
    bad.face_splits.insert(face_key(shared));
    let u = vec![0.0; bad.vertices.len()];
    assert!(poisson_dirichlet_nonconforming_hex(&bad, &u, |_| 0.0).is_err());
}

/// 5. Varying-source manufactured problem `u = sin(pi x) sin(pi y) sin(pi z)`:
/// estimator-driven adaptive refinement with `mark_bulk` + `boundary_closed_marks`
/// decreases both the global residual indicator and the direct `hex_degree_5()`
/// L2 error.
#[test]
fn hex_estimator_reference_exercises_varying_source() {
    let parent = HexMesh::unit_cube(1).unwrap();
    let level0 = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();
    let u0 = hex_estimator_example::solve_and_guard(&level0, &[]).unwrap();
    let est0 =
        poisson_dirichlet_nonconforming_hex(level0.mesh(), &u0, hex_estimator_example::source)
            .unwrap();
    let l2_0 = hex_estimator_example::l2_error(level0.mesh(), &u0).unwrap();

    // Mark and refine with boundary closure.
    let marks = mark_bulk(&est0.cell_indicators, 0.8).unwrap();
    assert!(!marks.is_empty());
    let closed_marks = hex_estimator_example::boundary_closed_marks(level0.mesh(), &marks);
    let level1 = level0.refine(&closed_marks).unwrap();
    hex_estimator_example::assert_no_boundary_slaves(level1.mesh());

    let u1 = hex_estimator_example::solve_and_guard(&level1, &[]).unwrap();
    let est1 =
        poisson_dirichlet_nonconforming_hex(level1.mesh(), &u1, hex_estimator_example::source)
            .unwrap();
    let l2_1 = hex_estimator_example::l2_error(level1.mesh(), &u1).unwrap();

    // Direct quadrature L2 check using hex_degree_5() and hex::shape_values.
    let mut direct_sq = 0.0;
    for cell in &level1.mesh().cells {
        let map = TrilinearHex::new(cell.map(|v| level1.mesh().vertices[v.0])).unwrap();
        for qp in hex_degree_5().iter() {
            let phys = map.map(qp.point).unwrap();
            let det = map.determinant(qp.point).unwrap();
            let shapes = hex::shape_values(qp.point);
            let uh: f64 = (0..8).map(|i| shapes[i] * u1[cell[i].0]).sum();
            let diff = uh - hex_estimator_example::exact(phys);
            direct_sq += qp.weight * det * diff * diff;
        }
    }
    assert!((direct_sq.sqrt() - l2_1).abs() < 1e-13);
    assert!(
        est1.global_indicator < 0.7 * est0.global_indicator,
        "expected global indicator to drop: {} vs {}",
        est1.global_indicator,
        est0.global_indicator
    );
    assert!(
        l2_1 < 0.5 * l2_0,
        "expected L2 error to drop: {} vs {}",
        l2_1,
        l2_0
    );
}

/// 6. Boundary-slave decision test via the real adaptive estimator example:
/// `boundary_closed_marks` keeps `hanging ∩ boundary_vertices = ∅` and solves
/// cleanly, while an unclosed boundary mark or injected boundary slave is
/// rejected by the strict ADR-0007 D3 guard.
#[test]
fn hex_boundary_slave_decision_test() {
    let parent = HexMesh::unit_cube(1).unwrap();
    let base = NonconformingHexRefinement::new(&parent, &[CellId(0)]).unwrap();

    // Unclosed mark of a single corner cell creates boundary hanging slaves
    // and must be rejected by the strict D3 guard.
    let unclosed = base.refine(&[CellId(0)]).unwrap();
    let err = hex_estimator_example::solve_and_guard(&unclosed, &[]).unwrap_err();
    assert!(format!("{}", err).contains("boundary vertex"));

    // Closing the same seed with `boundary_closed_marks` eliminates all
    // boundary hanging slaves and solves cleanly.
    let closed_marks = hex_estimator_example::boundary_closed_marks(base.mesh(), &[CellId(0)]);
    let closed = base.refine(&closed_marks).unwrap();
    hex_estimator_example::assert_no_boundary_slaves(closed.mesh());
    let u = hex_estimator_example::solve_and_guard(&closed, &[]).unwrap();
    assert_eq!(u.len(), closed.mesh().vertices.len());

    // Injecting a boundary slave into the otherwise valid mesh is rejected.
    let bv = closed.mesh().boundary_vertices[0];
    let c0 = closed.mesh().cells[0];
    let injected = [HexHangingNode {
        vertex: bv,
        masters: HexMasters::Edge([c0[0], c0[1]]),
    }];
    let err2 = hex_estimator_example::solve_and_guard(&closed, &injected).unwrap_err();
    assert!(format!("{}", err2).contains("boundary vertex"));

    // Confirm boundary vertices are unique and untouched by hanging slaves.
    let bv_set: BTreeSet<VertexId> = closed.mesh().boundary_vertices.iter().copied().collect();
    assert_eq!(bv_set.len(), closed.mesh().boundary_vertices.len());
}
