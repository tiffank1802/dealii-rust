//! RFC-0004 §7 validation suite for the additive Q1 residual indicator.
//!
//! Every vector is crafted, never solver output. The hanging mesh is one red
//! refinement of `QuadMesh::unit_square(2)`; the reconstructed fields are the
//! prolongations of `u(x, y) = x²` (constant normal derivative per edge) and
//! `u(x, y) = x·y` (normal derivative varying along the edge), sampled at the
//! original vertices. The independent references use the public degree-five
//! quadrature weights and hand-computed physical geometry.

use dealii_rust::{
    base::Point2,
    estimator::poisson_dirichlet_nonconforming_q1,
    grid::{CellId, NonconformingQuadMesh, NonconformingQuadRefinement, QuadHangingNode, VertexId},
    quad::QuadMesh,
    quadrature::{line_degree_5, square_degree_5},
};
use std::collections::BTreeMap;

fn close(x: f64, y: f64, tolerance: f64) {
    assert!(
        (x - y).abs() <= tolerance,
        "{} != {} (tol {})",
        x,
        y,
        tolerance
    );
}

fn constant_source(_point: Point2) -> f64 {
    2.0
}

fn squared_x(point: Point2) -> f64 {
    point.x * point.x
}

fn product_xy(point: Point2) -> f64 {
    point.x * point.y
}

fn canonical(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// One-level hanging mesh plus a reconstructed Q1 vector satisfying every rule.
/// The chosen field gives a coarse/fine x-derivative jump of 1.0 on the vertical
/// interface and zero y-derivative jumps, so the assertions are deterministic.
fn hanging_level() -> (NonconformingQuadRefinement, Vec<f64>) {
    let parent = QuadMesh::unit_square(2).unwrap();
    let level = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let mesh = level.mesh();
    mesh.validate().unwrap();
    assert_eq!(mesh.hanging.len(), 2, "expected two coarse/fine interfaces");

    let coarse: Vec<f64> = mesh.vertices[..mesh.original_vertices]
        .iter()
        .copied()
        .map(squared_x)
        .collect();
    let values = level.prolongate_q1(&coarse).unwrap();
    assert!(values.iter().all(|value| value.is_finite()));
    for rule in &mesh.hanging {
        let average = 0.5 * (values[rule.masters[0].0] + values[rule.masters[1].0]);
        close(values[rule.vertex.0], average, 1e-12);
    }
    (level, values)
}

/// Hand-computed geometry of one axis-aligned affine Q1 cell. This field has
/// equal x-differences on the top and bottom traces (and equal y-differences on
/// the left and right traces), so the normal derivative is constant along every
/// edge. `BilinearMap` is deliberately not used: the reference below must not
/// depend on the estimator's geometry code.
#[derive(Clone, Copy)]
struct HandCell {
    grad: [f64; 2],
    area: f64,
    h: f64,
}

fn hand_cell(points: &[Point2], cell: [VertexId; 4], values: &[f64]) -> HandCell {
    let p0 = points[cell[0].0];
    let p1 = points[cell[1].0];
    let p2 = points[cell[2].0];
    let p3 = points[cell[3].0];
    let width = p1.x - p0.x;
    let height = p3.y - p0.y;
    assert!(width > 0.0 && height > 0.0, "expected a rectangle");
    close(p1.y, p0.y, 1e-14);
    close(p2.x, p1.x, 1e-14);
    close(p2.y, p3.y, 1e-14);
    close(p3.x, p0.x, 1e-14);

    let grad_x_bottom = (values[cell[1].0] - values[cell[0].0]) / width;
    let grad_x_top = (values[cell[2].0] - values[cell[3].0]) / width;
    close(grad_x_bottom, grad_x_top, 1e-12);
    let grad_y_left = (values[cell[3].0] - values[cell[0].0]) / height;
    let grad_y_right = (values[cell[2].0] - values[cell[1].0]) / height;
    close(grad_y_left, grad_y_right, 1e-12);

    let mut h: f64 = 0.0;
    for i in 0..4 {
        let a = points[cell[i].0];
        let b = points[cell[(i + 1) % 4].0];
        h = h.max((b.x - a.x).hypot(b.y - a.y));
    }
    assert!(h.is_finite() && h > 0.0);
    HandCell {
        grad: [grad_x_bottom, grad_y_left],
        area: width * height,
        h,
    }
}

/// Constant normal derivative jump on the straight edge `a -> b`, using the
/// clockwise normal `(dy, -dx) / length` of the hand-computed physical tangent.
fn hand_jump(a: Point2, b: Point2, left: [f64; 2], right: [f64; 2]) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let length = dx.hypot(dy);
    assert!(length.is_finite() && length > 0.0);
    let normal = [dy / length, -dx / length];
    (left[0] - right[0]) * normal[0] + (left[1] - right[1]) * normal[1]
}

fn hand_incidence(mesh: &NonconformingQuadMesh) -> BTreeMap<(VertexId, VertexId), Vec<usize>> {
    let mut incidence: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
    for (index, cell) in mesh.cells.iter().enumerate() {
        for j in 0..4 {
            incidence
                .entry(canonical(cell[j], cell[(j + 1) % 4]))
                .or_default()
                .push(index);
        }
    }
    incidence
}

/// Independent per-cell squared indicators for the one-level hanging mesh.
/// Constant source and constant edge jumps make the public quadrature weights
/// collapse to their sums, so every length and area below is hand-derived.
fn hand_reference(mesh: &NonconformingQuadMesh, values: &[f64], source_value: f64) -> Vec<f64> {
    let cells: Vec<HandCell> = mesh
        .cells
        .iter()
        .map(|&cell| hand_cell(&mesh.vertices, cell, values))
        .collect();
    let volume_weights: f64 = square_degree_5().iter().map(|q| q.weight).sum();
    let edge_weights: f64 = line_degree_5().iter().map(|q| q.weight).sum();
    assert!(volume_weights.is_finite() && edge_weights.is_finite());

    let incidence = hand_incidence(mesh);
    let mut squared = vec![0.0; mesh.cells.len()];
    for (index, cell) in cells.iter().enumerate() {
        squared[index] = cell.h * cell.h * source_value * source_value * cell.area * volume_weights;
    }

    for (&key, owners) in &incidence {
        assert!(owners.len() <= 2);
        if owners.len() == 2 {
            assert!(
                !mesh.edge_splits.contains_key(&key),
                "a split master must not have two active cells"
            );
            let a = mesh.vertices[key.0 .0];
            let b = mesh.vertices[key.1 .0];
            let length = (b.x - a.x).hypot(b.y - a.y);
            let jump = hand_jump(a, b, cells[owners[0]].grad, cells[owners[1]].grad);
            let charge = 0.5 * length * length * jump * jump * edge_weights;
            squared[owners[0]] += charge;
            squared[owners[1]] += charge;
        } else if let Some(&mid) = mesh.edge_splits.get(&key) {
            let coarse = owners[0];
            let a = mesh.vertices[key.0 .0];
            let b = mesh.vertices[key.1 .0];
            let master_length = (b.x - a.x).hypot(b.y - a.y);
            // The reference mesh has one split level: both sub-edges are leaves.
            for leaf in [canonical(key.0, mid), canonical(mid, key.1)] {
                assert!(
                    !mesh.edge_splits.contains_key(&leaf),
                    "reference expects unsplit leaves"
                );
                let fine: Vec<usize> = match incidence.get(&leaf) {
                    Some(owners) => owners.iter().copied().filter(|&i| i != coarse).collect(),
                    None => Vec::new(),
                };
                assert_eq!(fine.len(), 1, "each leaf needs one fine owner");
                let fa = mesh.vertices[leaf.0 .0];
                let fb = mesh.vertices[leaf.1 .0];
                let leaf_length = (fb.x - fa.x).hypot(fb.y - fa.y);
                let jump = hand_jump(fa, fb, cells[coarse].grad, cells[fine[0]].grad);
                let jump_square = jump * jump * edge_weights;
                squared[coarse] += 0.5 * master_length * leaf_length * jump_square;
                squared[fine[0]] += 0.5 * leaf_length * leaf_length * jump_square;
            }
        }
    }
    assert!(squared
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    squared
}

/// Exact gradient of `u(x, y) = x·y`: the field is bilinear, so its Q1
/// prolongation is exact on every cell, while `∂u/∂y = x` varies along a
/// horizontal edge and `∂u/∂x = y` varies along a vertical edge.
fn xy_gradient(point: Point2) -> [f64; 2] {
    [point.y, point.x]
}

/// Three-point `line_degree_5()` jump sum for one master/leaf pair, computed
/// from physical coordinates only. The leaf Gauss point is projected onto the
/// master edge and both analytic gradients are taken at that same physical
/// point; this does not call any estimator helper.
fn hand_xy_jump_integral(master: (Point2, Point2), leaf: (Point2, Point2)) -> f64 {
    let (a, b) = master;
    let (lo, hi) = leaf;
    let master_dx = b.x - a.x;
    let master_dy = b.y - a.y;
    let leaf_dx = hi.x - lo.x;
    let leaf_dy = hi.y - lo.y;
    let master_sq = master_dx * master_dx + master_dy * master_dy;
    let leaf_length = leaf_dx.hypot(leaf_dy);
    assert!(master_sq > 0.0 && leaf_length > 0.0);
    let normal = [leaf_dy / leaf_length, -leaf_dx / leaf_length];
    let mut integral = 0.0;
    for sample in line_degree_5() {
        let point = Point2 {
            x: lo.x + sample.point * leaf_dx,
            y: lo.y + sample.point * leaf_dy,
        };
        let t_master = ((point.x - a.x) * master_dx + (point.y - a.y) * master_dy) / master_sq;
        let coarse_point = Point2 {
            x: a.x + t_master * master_dx,
            y: a.y + t_master * master_dy,
        };
        let coarse = xy_gradient(coarse_point);
        let fine = xy_gradient(point);
        let jump = (coarse[0] - fine[0]) * normal[0] + (coarse[1] - fine[1]) * normal[1];
        integral += sample.weight * jump * jump;
    }
    integral
}

/// Independent squared indicators for the exact bilinear field with a zero
/// source: the volume term vanishes, and each interface charge uses the
/// master/leaf lengths and the hand-computed jump sum above.
fn hand_xy_reference(mesh: &NonconformingQuadMesh) -> Vec<f64> {
    let incidence = hand_incidence(mesh);
    let mut squared = vec![0.0; mesh.cells.len()];
    for (&key, owners) in &incidence {
        assert!(owners.len() <= 2);
        if owners.len() == 2 {
            assert!(!mesh.edge_splits.contains_key(&key));
            let a = mesh.vertices[key.0 .0];
            let b = mesh.vertices[key.1 .0];
            let length = (b.x - a.x).hypot(b.y - a.y);
            let charge = 0.5 * length * length * hand_xy_jump_integral((a, b), (a, b));
            squared[owners[0]] += charge;
            squared[owners[1]] += charge;
        } else if let Some(&mid) = mesh.edge_splits.get(&key) {
            let coarse = owners[0];
            let a = mesh.vertices[key.0 .0];
            let b = mesh.vertices[key.1 .0];
            let master_length = (b.x - a.x).hypot(b.y - a.y);
            for leaf in [canonical(key.0, mid), canonical(mid, key.1)] {
                let fine: Vec<usize> = match incidence.get(&leaf) {
                    Some(owners) => owners.iter().copied().filter(|&i| i != coarse).collect(),
                    None => Vec::new(),
                };
                assert_eq!(fine.len(), 1, "each leaf needs one fine owner");
                let lo = mesh.vertices[leaf.0 .0];
                let hi = mesh.vertices[leaf.1 .0];
                let leaf_length = (hi.x - lo.x).hypot(hi.y - lo.y);
                let integral = hand_xy_jump_integral((a, b), (lo, hi));
                squared[coarse] += 0.5 * master_length * leaf_length * integral;
                squared[fine[0]] += 0.5 * leaf_length * leaf_length * integral;
            }
        }
    }
    assert!(squared
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    squared
}

/// Keep the varying-flux case non-vacuous: both split-root directions must see
/// a genuinely changing normal derivative between the first and last samples.
fn assert_xy_flux_varies(mesh: &NonconformingQuadMesh) {
    let rule = line_degree_5();
    let (first, last) = (rule[0].point, rule[2].point);
    let (mut horizontal, mut vertical) = (false, false);
    for (&key, &mid) in &mesh.edge_splits {
        let a = mesh.vertices[key.0 .0];
        let b = mesh.vertices[key.1 .0];
        let leaf = canonical(key.0, mid);
        let lo = mesh.vertices[leaf.0 .0];
        let hi = mesh.vertices[leaf.1 .0];
        let sample_gradient = |t: f64| {
            xy_gradient(Point2 {
                x: lo.x + t * (hi.x - lo.x),
                y: lo.y + t * (hi.y - lo.y),
            })
        };
        let g0 = sample_gradient(first);
        let g1 = sample_gradient(last);
        if (a.y - b.y).abs() < 1e-14 {
            horizontal |= (g0[1] - g1[1]).abs() > 0.1;
        } else if (a.x - b.x).abs() < 1e-14 {
            vertical |= (g0[0] - g1[0]).abs() > 0.1;
        }
    }
    assert!(
        horizontal && vertical,
        "expected varying flux on both interfaces"
    );
}

/// The primary RFC-0004 failure mode: a coarse/fine interface contributes a
/// real jump. Clearing all three public split fields keeps the clone valid and
/// makes the same cells and values interface-blind; its estimate must be smaller.
#[test]
fn q1_estimator_counts_hanging_jump() {
    let (level, values) = hanging_level();
    let mesh = level.mesh();
    let aware = poisson_dirichlet_nonconforming_q1(mesh, &values, constant_source).unwrap();

    let mut blind_mesh = mesh.clone();
    blind_mesh.edge_splits.clear();
    blind_mesh.hanging.clear();
    blind_mesh.midpoint_parents.clear();
    // Plan 003's validate() enforces reciprocal edge_splits/midpoint_parents,
    // so clearing only two of the three fields would make the clone invalid.
    blind_mesh.validate().unwrap();
    let blind = poisson_dirichlet_nonconforming_q1(&blind_mesh, &values, constant_source).unwrap();

    assert!(aware.global_indicator.is_finite() && aware.global_indicator > 0.0);
    assert!(blind.global_indicator.is_finite() && blind.global_indicator > 0.0);
    assert!(aware
        .cell_indicators
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    assert!(blind
        .cell_indicators
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    assert!(
        aware.global_indicator > 1.01 * blind.global_indicator,
        "aware = {}, blind = {}",
        aware.global_indicator,
        blind.global_indicator
    );
}

/// The reconstructed-vector contract and the center-slave guard are both
/// enforced at the public estimator seam: perturbing a fine midpoint by 0.1
/// fails the hanging rule, and injecting the refinement center as a slave
/// fails `mesh.validate()` before any quadrature is done.
#[test]
fn q1_estimator_rejects_center_slave_and_unreconstructed_values() {
    let (level, values) = hanging_level();
    let mesh = level.mesh();
    poisson_dirichlet_nonconforming_q1(mesh, &values, constant_source).unwrap();

    let slave = mesh.hanging[0].vertex;
    let mut perturbed = values.clone();
    perturbed[slave.0] += 0.1;
    let error = poisson_dirichlet_nonconforming_q1(mesh, &perturbed, constant_source).unwrap_err();
    assert!(
        error.0.contains("hanging node constraints"),
        "unexpected error: {}",
        error
    );

    let center = *mesh
        .center_vertices()
        .iter()
        .next()
        .expect("expected a refinement center");
    assert!(mesh.hanging.iter().all(|rule| rule.vertex != center));
    let mut center_slave = mesh.clone();
    center_slave.hanging.push(QuadHangingNode {
        vertex: center,
        masters: mesh.hanging[0].masters,
    });
    let error =
        poisson_dirichlet_nonconforming_q1(&center_slave, &values, constant_source).unwrap_err();
    assert!(
        error
            .0
            .contains("center vertex cannot be a hanging node slave"),
        "unexpected error: {}",
        error
    );
}

/// There is no conforming Q1 estimator to differential-test against, so the
/// reference is built in-test on affine cells. It agrees per cell and globally.
/// A restored, fully conforming mesh then isolates the unsplit
/// `0.5 · h_e² · jump²` charge with a zero source.
#[test]
fn q1_estimator_matches_fine_quadrature_reference_on_affine_mesh() {
    let (level, values) = hanging_level();
    let mesh = level.mesh();
    let actual = poisson_dirichlet_nonconforming_q1(mesh, &values, constant_source).unwrap();
    let expected = hand_reference(mesh, &values, 2.0);

    assert_eq!(actual.cell_indicators.len(), expected.len());
    for (got, squared) in actual.cell_indicators.iter().zip(&expected) {
        let want = squared.sqrt();
        assert!(want.is_finite() && want >= 0.0);
        close(*got, want, 1e-10);
    }
    let total: f64 = expected.iter().sum();
    close(actual.global_indicator, total.sqrt(), 1e-10);
    assert!(actual.global_indicator.is_finite() && actual.global_indicator > 0.0);

    // Refine and immediately coarsen one cell to obtain a conforming mesh with
    // the original affine cells and no public split metadata.
    let parent = QuadMesh::unit_square(2).unwrap();
    let first = NonconformingQuadRefinement::new(&parent, &[CellId(0)]).unwrap();
    let kids = first.children(CellId(0)).unwrap();
    let restored = first.coarsen(&kids).unwrap();
    let conforming = restored.mesh();
    conforming.validate().unwrap();
    assert!(conforming.hanging.is_empty());
    assert!(conforming.edge_splits.is_empty());

    let conforming_values: Vec<f64> = conforming.vertices.iter().copied().map(squared_x).collect();
    let eta = poisson_dirichlet_nonconforming_q1(conforming, &conforming_values, |_| 0.0).unwrap();
    assert!(eta.global_indicator.is_finite() && eta.global_indicator > 0.0);
    assert!(eta
        .cell_indicators
        .iter()
        .all(|value| value.is_finite() && *value > 0.0));

    let cells: Vec<HandCell> = conforming
        .cells
        .iter()
        .map(|&cell| hand_cell(&conforming.vertices, cell, &conforming_values))
        .collect();
    let incidence = hand_incidence(conforming);
    let mut conforming_edges = 0;
    let mut expected_total_squared = 0.0;
    for (&key, owners) in &incidence {
        if owners.len() != 2 {
            continue;
        }
        let a = conforming.vertices[key.0 .0];
        let b = conforming.vertices[key.1 .0];
        let h_e = (b.x - a.x).hypot(b.y - a.y);
        let jump = hand_jump(a, b, cells[owners[0]].grad, cells[owners[1]].grad);
        if jump == 0.0 {
            continue;
        }
        let edge_squared = 0.5 * h_e * h_e * jump * jump;
        for &owner in owners {
            close(eta.cell_indicators[owner], edge_squared.sqrt(), 1e-10);
        }
        // Each interior jump is charged once to each of its two cells.
        expected_total_squared += 2.0 * edge_squared;
        conforming_edges += 1;
    }
    assert_eq!(conforming_edges, 2, "expected two vertical interior edges");
    close(eta.global_indicator, expected_total_squared.sqrt(), 1e-10);

    // Second reference case: u = x·y is reproduced exactly on every cell, so
    // its normal derivative genuinely varies along each edge but the coarse
    // and fine sides agree at the same physical points. With a zero source the
    // edge term is isolated: a broken reverse traversal (`s = 1 - t`) or a
    // wrong master-parameter projection would create a spurious nonzero jump.
    let coarse_xy: Vec<f64> = mesh.vertices[..mesh.original_vertices]
        .iter()
        .copied()
        .map(product_xy)
        .collect();
    let xy_values = level.prolongate_q1(&coarse_xy).unwrap();
    for rule in &mesh.hanging {
        let average = 0.5 * (xy_values[rule.masters[0].0] + xy_values[rule.masters[1].0]);
        close(xy_values[rule.vertex.0], average, 1e-12);
    }
    assert_xy_flux_varies(mesh);

    let xy_actual = poisson_dirichlet_nonconforming_q1(mesh, &xy_values, |_| 0.0).unwrap();
    let xy_expected = hand_xy_reference(mesh);
    assert_eq!(xy_actual.cell_indicators.len(), xy_expected.len());
    for (got, squared) in xy_actual.cell_indicators.iter().zip(&xy_expected) {
        let want = squared.sqrt();
        assert!(want.is_finite() && want >= 0.0);
        close(*got, want, 1e-10);
    }
    let xy_total: f64 = xy_expected.iter().sum();
    close(xy_actual.global_indicator, xy_total.sqrt(), 1e-10);
    assert!(xy_actual.global_indicator.is_finite());
}
