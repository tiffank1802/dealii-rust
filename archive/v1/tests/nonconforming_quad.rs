//! RFC-0003 §7 validation suite A: center guard and affine Q1 trace.
//!
//! All assertions go through the public API. A nonconforming cell list is never
//! wrapped in a `QuadMesh` (RFC-0003 §6): wherever a conforming quad is needed,
//! the test builds a temporary one-cell mesh around a single child.

use dealii_rust::{
    base::Point2,
    constraints::ClosedConstraints,
    grid::{
        CellId, NonconformingQuadRefinement, NonconformingQuadRefinementHistory, QuadHangingNode,
        VertexId,
    },
    quad::{self, BilinearMap, QuadMesh},
    quad_field,
    quadrature::square_degree_5,
};
use std::collections::BTreeSet;

fn p(x: f64, y: f64) -> Point2 {
    Point2::new(x, y).unwrap()
}

fn close(x: f64, y: f64, tolerance: f64) {
    assert!(
        (x - y).abs() <= tolerance,
        "{} != {} (tol {})",
        x,
        y,
        tolerance
    );
}

/// A conforming, one-cell `QuadMesh` around four points already in Q1 order.
fn single_cell(points: &[Point2]) -> QuadMesh {
    assert_eq!(points.len(), 4);
    QuadMesh::new(
        points.to_vec(),
        vec![[VertexId(0), VertexId(1), VertexId(2), VertexId(3)]],
    )
    .unwrap()
}

/// Expand a chosen reduced vector through closed constraints.
fn reconstruct_with<F: Fn(usize) -> f64>(closed: &ClosedConstraints, reduced: F) -> Vec<f64> {
    let reduced: Vec<f64> = closed.free_dofs().iter().map(|&i| reduced(i)).collect();
    closed.reconstruct(&reduced).unwrap()
}

/// The four original corners, recovered from the canonical child layout
/// `[a, ab, center, da]`, `[ab, b, bc, center]`, `[center, bc, c, cd]`,
/// `[da, center, cd, d]`.
fn refined_corners(level: &NonconformingQuadRefinement, parent: CellId) -> [VertexId; 4] {
    let kids = level.children(parent).unwrap();
    let cells = &level.mesh().cells;
    [
        cells[kids[0].0][0],
        cells[kids[1].0][1],
        cells[kids[2].0][2],
        cells[kids[3].0][3],
    ]
}

/// Split a trapezoid into two convex quads along the interior edge between
/// the bottom and top edge midpoints. Both new nodes carry the affine edge
/// average, so the two-cell field is the restriction of the parent bilinear
/// field sampled with `corner_values` at its four corners.
fn split_trapezoid(
    corners: [Point2; 4],
    corner_values: [f64; 4],
    bottom_mid_x: f64,
    top_mid_x: f64,
) -> (Vec<Point2>, Vec<f64>) {
    let points = vec![
        corners[0],
        p(bottom_mid_x, 0.0),
        corners[1],
        corners[2],
        p(top_mid_x, 1.0),
        corners[3],
    ];
    let values = vec![
        corner_values[0],
        0.5 * (corner_values[0] + corner_values[1]),
        corner_values[1],
        corner_values[2],
        0.5 * (corner_values[2] + corner_values[3]),
        corner_values[3],
    ];
    (points, values)
}

/// Check the interface-edge trace for one convex trapezoid. The left cell is
/// refined, the right cell stays coarse, so the shared edge has one midpoint
/// slave. The coarse trace is evaluated on that single coarse quad, never on
/// the nonconforming cell list.
fn assert_midpoint_trace_on(
    corners: [Point2; 4],
    corner_values: [f64; 4],
    bottom_mid_x: f64,
    top_mid_x: f64,
) {
    let (points, values) = split_trapezoid(corners, corner_values, bottom_mid_x, top_mid_x);
    let parent = QuadMesh::new(
        points,
        vec![
            [VertexId(0), VertexId(1), VertexId(4), VertexId(5)],
            [VertexId(1), VertexId(2), VertexId(3), VertexId(4)],
        ],
    )
    .unwrap();
    let level = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    let fine = level.prolongate_q1(&values).unwrap();
    assert_eq!(mesh.hanging.len(), 1, "expected one coarse/fine interface");

    let h = &mesh.hanging[0];
    let mut masters = h.masters;
    masters.sort_unstable();
    assert_eq!(masters, [VertexId(1), VertexId(4)]);
    let a = parent.vertices()[h.masters[0].0];
    let b = parent.vertices()[h.masters[1].0];
    let expected = 0.5 * (values[h.masters[0].0] + values[h.masters[1].0]);
    close(fine[h.vertex.0], expected, 1e-12);

    let midpoint = p(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
    let coarse_cell = parent.cells()[1];
    let coarse_points: Vec<Point2> = coarse_cell
        .iter()
        .map(|&v| parent.vertices()[v.0])
        .collect();
    let coarse_values: Vec<f64> = coarse_cell.iter().map(|&v| values[v.0]).collect();
    let coarse = single_cell(&coarse_points);
    let trace = quad_field::evaluate(&coarse, &coarse_values, midpoint, 0.0)
        .unwrap()
        .unwrap();
    close(trace, expected, 1e-12);
    close(trace, fine[h.vertex.0], 1e-12);

    // The same value is the coarse parent bilinear trace at that physical
    // point, confirming the ξ·η term vanishes on the straight interface.
    let original = single_cell(&corners);
    let parent_trace = quad_field::evaluate(&original, &corner_values, midpoint, 0.0)
        .unwrap()
        .unwrap();
    close(parent_trace, expected, 1e-12);
}

/// Refining one cell into four leaves the center an ordinary interior DoF.
/// A hand-injected center-slave rule is rejected by `validate()`. The public
/// `QuadHangingNode` shape has exactly two masters, so a literal four-master
/// center rule cannot be built from outside the module; injecting the center
/// as a slave exercises the same private-`center_vertices` guard.
#[test]
fn q1_center_node_never_becomes_constraint_slave() {
    let parent = QuadMesh::unit_square(2).unwrap();
    let level = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();
    assert!(!mesh.hanging.is_empty(), "expected a coarse/fine interface");

    let centers = mesh.center_vertices();
    assert_eq!(centers.len(), 1);
    let center = *centers.iter().next().unwrap();
    for h in &mesh.hanging {
        assert_ne!(h.vertex, center, "center leaked into the hanging list");
    }

    let closed = level.hanging_constraints().unwrap().close().unwrap();
    assert!(
        closed.free_dofs().contains(&center.0),
        "refinement center is not a free DoF"
    );
    let reconstructed = reconstruct_with(&closed, |i| if i == center.0 { 42.0 } else { 0.0 });
    close(reconstructed[center.0], 42.0, 1e-12);

    // The refinement owns its mesh privately and exposes only a shared
    // reference, so `hanging_constraints()` cannot be fed a hand-mutated mesh
    // from an external test. The same guard is reachable through the public
    // mesh and history entry points; both must reject the injected rule.
    let corners = refined_corners(&level, CellId(0));
    let mut bad = mesh.clone();
    bad.hanging.push(QuadHangingNode {
        vertex: center,
        masters: [corners[0], corners[1]],
    });
    assert!(bad.validate().is_err());
    assert!(NonconformingQuadRefinementHistory::try_new(bad).is_err());
}

/// The center is an enriched interior DoF, not a bilinear interpolation of the
/// parent corners. Evaluation uses a single child (a conforming quad), never a
/// `QuadMesh` view of the nonconforming active cell list.
#[test]
fn q1_center_value_may_differ_from_corner_mean() {
    let parent = single_cell(&[p(0.0, 0.0), p(2.0, 0.0), p(1.5, 1.0), p(0.0, 1.0)]);
    let level = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    let center = *mesh.center_vertices().iter().next().unwrap();

    let coarse = [1.0, 4.0, 9.0, 16.0];
    let fine = level.prolongate_q1(&coarse).unwrap();
    let corners = refined_corners(&level, CellId(0));
    let corner_mean =
        0.25 * (fine[corners[0].0] + fine[corners[1].0] + fine[corners[2].0] + fine[corners[3].0]);

    let mut crafted = fine.clone();
    crafted[center.0] = corner_mean + 0.3;
    mesh.validate().unwrap();

    // The center is a vertex of every child; evaluate on one child only.
    let child = level.children(CellId(0)).unwrap()[0];
    let child_cell = mesh.cells[child.0];
    let child_points: Vec<Point2> = child_cell.iter().map(|&v| mesh.vertices[v.0]).collect();
    let child_values: Vec<f64> = child_cell.iter().map(|&v| crafted[v.0]).collect();
    let one_child = single_cell(&child_points);
    let evaluated = quad_field::evaluate(&one_child, &child_values, mesh.vertices[center.0], 0.0)
        .unwrap()
        .unwrap();
    close(evaluated, crafted[center.0], 1e-12);
    close(crafted[center.0] - corner_mean, 0.3, 1e-12);

    // The constrained solve keeps this DoF free and preserves its value.
    let closed = level.hanging_constraints().unwrap().close().unwrap();
    assert!(closed.free_dofs().contains(&center.0));
    let reconstructed = reconstruct_with(&closed, |i| crafted[i]);
    close(reconstructed[center.0], crafted[center.0], 1e-12);
}

/// On a straight Q1 edge the bilinear cross term vanishes, so the midpoint
/// value is the affine average of the corner values for any convex trapezoid.
#[test]
fn q1_hanging_midpoint_is_exact_affine_trace_on_trapezoid() {
    assert_midpoint_trace_on(
        [p(0.0, 0.0), p(2.0, 0.0), p(1.5, 1.0), p(0.0, 1.0)],
        [1.0, 4.0, 9.0, 16.0],
        1.0,
        0.75,
    );
    // Distorted quad from tests/quad_refinement.rs:145-160.
    assert_midpoint_trace_on(
        [p(0.0, 0.0), p(2.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)],
        [1.0, 4.0, 9.0, 16.0],
        1.0,
        0.5,
    );
}

/// A two-level unbalanced interface closes a chained quarter-point rule into
/// `0.75 u_a + 0.25 u_b` without a new weighted constraint type.
#[test]
fn q1_hanging_chain_exact_at_quarter_points() {
    let parent = QuadMesh::unit_square(2).unwrap();
    let coarse: Vec<f64> = parent
        .vertices()
        .iter()
        .map(|&q| 1.0 + 2.0 * q.x - 3.0 * q.y)
        .collect();
    let first = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let level1 = first.prolongate_q1(&coarse).unwrap();
    // The right-hand child touches the still-coarse neighbour (cell 1).
    let second = first
        .refine(&[first.children(CellId(0)).unwrap()[1]])
        .unwrap();
    let level2 = second.prolongate_q1(&level1).unwrap();

    let mesh = second.mesh();
    mesh.validate().unwrap();
    let slaves: BTreeSet<VertexId> = mesh.hanging.iter().map(|h| h.vertex).collect();
    let quarter = mesh
        .hanging
        .iter()
        .find(|h| h.masters.iter().any(|m| slaves.contains(m)))
        .expect("no cross-level hanging chain");
    let nested = *quarter.masters.iter().find(|m| slaves.contains(m)).unwrap();
    let near = *quarter
        .masters
        .iter()
        .find(|m| !slaves.contains(m))
        .unwrap();
    let nested_rule = mesh.hanging.iter().find(|h| h.vertex == nested).unwrap();
    let far = *nested_rule.masters.iter().find(|m| **m != near).unwrap();

    // A prolonged affine field already satisfies the composed rule.
    close(
        level2[quarter.vertex.0],
        0.75 * level2[near.0] + 0.25 * level2[far.0],
        1e-12,
    );

    // Closing expands the chain; every original rule still holds afterwards.
    let closed = second.hanging_constraints().unwrap().close().unwrap();
    let reconstructed = reconstruct_with(&closed, |i| {
        if i == near.0 {
            2.0
        } else if i == far.0 {
            10.0
        } else {
            0.0
        }
    });
    close(reconstructed[quarter.vertex.0], 4.0, 1e-12);
    for h in &mesh.hanging {
        let expected = 0.5 * (reconstructed[h.masters[0].0] + reconstructed[h.masters[1].0]);
        close(reconstructed[h.vertex.0], expected, 1e-12);
    }
}

/// A caller-mutated midpoint coordinate may not place a slave away from the
/// affine midpoint: both an along-edge shift and an off-line shift are errors.
#[test]
fn q1_rejects_non_midpoint_hanging_geometry() {
    // Two cells leave a coarse neighbour edge active after refining cell 0,
    // which is what produces the hanging midpoint to mutate.
    let parent = QuadMesh::unit_square(2).unwrap();
    let level = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();

    let h = mesh.hanging[0];
    let a = mesh.vertices[h.masters[0].0];
    let b = mesh.vertices[h.masters[1].0];
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let length = dx.hypot(dy);

    let mut shifted = mesh.clone();
    shifted.vertices[h.vertex.0] = p(a.x + 0.4 * dx, a.y + 0.4 * dy);
    assert!(shifted.validate().is_err());
    assert!(NonconformingQuadRefinementHistory::try_new(shifted).is_err());

    let mut off_line = mesh.clone();
    off_line.vertices[h.vertex.0] = p(
        a.x + 0.5 * dx - 0.05 * dy / length,
        a.y + 0.5 * dy + 0.05 * dx / length,
    );
    assert!(off_line.validate().is_err());
    assert!(NonconformingQuadRefinementHistory::try_new(off_line).is_err());
}

// RFC-0003 §7 validation suite B: topology, coarsening and convergence.
// All geometry and error integrals use direct reference-square quadrature; no
// point-location or tolerance projection is involved.

/// Integrate a Q1 nodal field on one four-vertex cell with `square_degree_5()`.
fn cell_integral(points: &[Point2], cell: [VertexId; 4], values: &[f64]) -> f64 {
    let map = BilinearMap::new(cell.map(|v| points[v.0])).unwrap();
    square_degree_5()
        .iter()
        .map(|q| {
            let shape = quad::shape_values(q.point);
            let u: f64 = (0..4).map(|i| shape[i] * values[cell[i].0]).sum();
            q.weight * map.evaluate(q.point).unwrap().determinant * u
        })
        .sum()
}

/// Red refinement preserves geometry and the Q1 field inside every child,
/// including on a distorted (non-affine) parent; the four child integrals add
/// up to the parent integral (mirror `tests/quad_refinement.rs:92-143`).
#[test]
fn q1_children_cover_parent_and_stay_convex() {
    let corners = [p(0.0, 0.0), p(2.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)];
    let parent = single_cell(&corners);
    // A genuinely bilinear field, not an affine one, so the integral check
    // exercises the non-affine geometry term as well.
    let coarse = [1.0, 4.0, 9.0, 16.0];
    let level = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();
    let fine = level.prolongate_q1(&coarse).unwrap();

    let parent_map = BilinearMap::new(corners).unwrap();
    let offsets = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)];
    for (k, &child) in level.children(CellId(0)).unwrap().iter().enumerate() {
        let cell = mesh.cells[child.0];
        // Every child must pass the convexity/nondegeneracy guard directly.
        let child_map = BilinearMap::new(cell.map(|v| mesh.vertices[v.0])).unwrap();
        for local in [p(0.17, 0.22), p(0.5, 0.5), p(0.8, 0.7)] {
            let in_parent = p(offsets[k].0 + 0.5 * local.x, offsets[k].1 + 0.5 * local.y);
            let mapped_parent = parent_map.evaluate(in_parent).unwrap();
            let mapped_child = child_map.evaluate(local).unwrap();
            close(
                mapped_child.determinant,
                0.25 * mapped_parent.determinant,
                1e-13,
            );

            let parent_shape = quad::shape_values(in_parent);
            let u_parent: f64 = (0..4).map(|i| parent_shape[i] * coarse[i]).sum();
            let child_shape = quad::shape_values(local);
            let u_child: f64 = (0..4).map(|i| child_shape[i] * fine[cell[i].0]).sum();
            close(u_child, u_parent, 1e-12);
        }
    }

    let total: f64 = level
        .children(CellId(0))
        .unwrap()
        .iter()
        .map(|&c| cell_integral(&mesh.vertices, mesh.cells[c.0], &fine))
        .sum();
    let expected = cell_integral(parent.vertices(), parent.cells()[0], &coarse);
    close(total, expected, 1e-13);
}

/// A partial sibling group cannot be coarsened; restoring all four children
/// removes the center and every orphaned midpoint, so the result is a plain
/// conforming `QuadMesh` with no unused vertices (`src/quad.rs:189-191`).
#[test]
fn q1_coarsen_guard_and_center_cleanup() {
    let parent = QuadMesh::unit_square(2).unwrap();
    let level = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();
    assert!(!mesh.hanging.is_empty(), "expected a coarse/fine interface");

    let center = *mesh.center_vertices().iter().next().unwrap();
    let center_point = mesh.vertices[center.0];
    let kids = level.children(CellId(0)).unwrap();
    assert!(
        level.coarsen(&kids[..3]).is_err(),
        "partial sibling group must be rejected"
    );

    let restored = level.coarsen(&kids).unwrap();
    let coarse = restored.mesh();
    coarse.validate().unwrap();
    assert_eq!(coarse.vertices.len(), parent.vertices().len());
    assert_eq!(coarse.cells.as_slice(), parent.cells());
    assert!(coarse.center_vertices().is_empty());
    assert!(
        coarse.hanging.is_empty(),
        "interface should be conforming again"
    );
    assert!(
        center.0 >= coarse.vertices.len()
            || !coarse.vertices.iter().any(|q| {
                (q.x - center_point.x).abs() < 1e-14 && (q.y - center_point.y).abs() < 1e-14
            }),
        "refinement center survived coarsening"
    );

    // `QuadMesh::new` applies the unused-vertex guard of src/quad.rs:189-191;
    // any midpoint left behind after cleanup would make this fail.
    let conforming = QuadMesh::new(coarse.vertices.clone(), coarse.cells.clone()).unwrap();
    assert_eq!(conforming.cells().len(), parent.cells().len());
}

/// Manufactured check: `u = x^2+y^2` solves `-Δu = f` with `f = -4` on a
/// trapezoid. Three uniform levels of that patch, each with one extra local
/// refinement so the hanging rules are nonvacuous, are compared against direct
/// cell quadrature of the error. The vector is crafted from exact nodal values
/// on the free DoFs and reconstructed through the closed constraints: no
/// solver output, and every midpoint rule holds to roundoff.
#[test]
fn q1_manufactured_solution_converges_on_distorted_mesh() {
    let exact = |q: Point2| q.x * q.x + q.y * q.y;
    let exact_grad = |q: Point2| [2.0 * q.x, 2.0 * q.y];
    let trapezoid = single_cell(&[p(0.0, 0.0), p(2.0, 0.0), p(1.5, 1.0), p(0.0, 1.0)]);

    let mut errors = Vec::new();
    for level_number in 1..=3 {
        let mut uniform = NonconformingQuadRefinement::new(&trapezoid, &[CellId(0)]).unwrap();
        for _ in 1..level_number {
            let all: Vec<CellId> = (0..uniform.mesh().cells.len()).map(CellId).collect();
            uniform = uniform.refine(&all).unwrap();
        }
        // One active cell gets an extra level, leaving a genuine fine/coarse
        // interface; its shrinking area keeps it from dominating the rate.
        let last = CellId(uniform.mesh().cells.len() - 1);
        let refined = uniform.refine(&[last]).unwrap();
        let mesh = refined.mesh();
        mesh.validate().unwrap();
        assert!(
            !mesh.hanging.is_empty(),
            "level {} has no hanging rule",
            level_number
        );

        let closed = refined.hanging_constraints().unwrap().close().unwrap();
        let reduced: Vec<f64> = closed
            .free_dofs()
            .iter()
            .map(|&i| exact(mesh.vertices[i]))
            .collect();
        let values = closed.reconstruct(&reduced).unwrap();
        let max_value = values.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let tolerance = 1e-12 * (1.0 + max_value);
        for h in &mesh.hanging {
            close(
                values[h.vertex.0],
                0.5 * (values[h.masters[0].0] + values[h.masters[1].0]),
                tolerance,
            );
        }

        let mut l2 = 0.0;
        let mut h1 = 0.0;
        for &cell in &mesh.cells {
            let map = BilinearMap::new(cell.map(|v| mesh.vertices[v.0])).unwrap();
            for q in square_degree_5().iter() {
                let mapped = map.evaluate(q.point).unwrap();
                let shape = quad::shape_values(q.point);
                let mut u = 0.0;
                let mut grad = [0.0; 2];
                for i in 0..4 {
                    let value = values[cell[i].0];
                    u += shape[i] * value;
                    for d in 0..2 {
                        grad[d] += mapped.gradients[i][d] * value;
                    }
                }
                let point = mapped.point;
                let weight = q.weight * mapped.determinant;
                let du = u - exact(point);
                let expected = exact_grad(point);
                l2 += du * du * weight;
                h1 += ((grad[0] - expected[0]).powi(2) + (grad[1] - expected[1]).powi(2)) * weight;
            }
        }
        errors.push((l2.sqrt(), h1.sqrt()));
    }

    for pair in errors.windows(2) {
        let l2_ratio = pair[1].0 / pair[0].0;
        let h1_ratio = pair[1].1 / pair[0].1;
        assert!(
            (0.20..0.35).contains(&l2_ratio),
            "L2 ratio {} outside (0.20, 0.35); errors {:?}",
            l2_ratio,
            errors
        );
        assert!(
            (0.45..0.60).contains(&h1_ratio),
            "gradient ratio {} outside (0.45, 0.60); errors {:?}",
            h1_ratio,
            errors
        );
    }
}

/// The Poisson seam assembles one finite DoF per vertex and rejects non-finite
/// input. Public mesh fields must not be mutable into a state that passes
/// `validate()` while silently corrupting the solve.
#[test]
fn q1_assemble_poisson_is_square_and_finite() {
    let parent = QuadMesh::unit_square(2).unwrap();
    let level = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();
    let n = mesh.vertices.len();

    let (matrix, rhs) = level.assemble_poisson(|_| -4.0).unwrap();
    assert_eq!(matrix.rows(), n);
    assert_eq!(matrix.cols(), n);
    assert_eq!(rhs.len(), n);
    assert!(rhs.iter().all(|v| v.is_finite()));
    for i in 0..n {
        for j in 0..n {
            assert!(
                matrix.get(i, j).unwrap().is_finite(),
                "nonfinite matrix entry ({}, {})",
                i,
                j
            );
        }
    }
    assert!(level.assemble_poisson(|_| f64::NAN).is_err());
    assert!(level.prolongate_q1(&[f64::MAX]).is_err());
    let mut nan_values = vec![1.0; parent.vertices().len()];
    nan_values[0] = f64::NAN;
    assert!(level.prolongate_q1(&nan_values).is_err());

    // Unbalanced chains, split boundary edges and every retained history
    // level exercise the same guards; none may trip a false positive.
    let mut history = NonconformingQuadRefinementHistory::try_new(mesh.clone()).unwrap();
    history
        .refine(&[level.children(CellId(0)).unwrap()[1]])
        .unwrap();
    for level_index in 0..=history.level() {
        history.mesh_at(level_index).unwrap().validate().unwrap();
    }
    history.coarsen_last().unwrap();

    // Orphan split, center used as a split midpoint, hanging slave that is not
    // a split midpoint, and an empty cell list: all public-field mutations.
    let center = *mesh.center_vertices().iter().next().unwrap();
    let spare = (VertexId(0), VertexId(2));
    assert!(!mesh.edge_splits.contains_key(&spare));

    let mut orphan = mesh.clone();
    orphan.edge_splits.insert(spare, VertexId(1));
    assert!(orphan.validate().is_err());

    let mut center_split = mesh.clone();
    center_split.edge_splits.insert(spare, center);
    center_split.midpoint_parents.insert(center, spare);
    assert!(center_split.validate().is_err());

    let slave = mesh.hanging[0];
    let mut bogus_slave = mesh.clone();
    let fake = VertexId(bogus_slave.vertices.len());
    bogus_slave.vertices.push(mesh.vertices[slave.vertex.0]);
    bogus_slave.hanging[0].vertex = fake;
    assert!(bogus_slave.validate().is_err());

    let mut empty = mesh.clone();
    empty.cells.clear();
    empty.parent_cells.clear();
    assert!(empty.validate().is_err());
}
