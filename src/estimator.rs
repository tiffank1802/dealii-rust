//! Residual indicators for homogeneous-Dirichlet scalar Poisson with P1 triangles and a Q1 nonconforming estimator.
use std::collections::{BTreeMap, BTreeSet};

use crate::base::Point2;
use crate::fe::AffineTriangle;
use crate::grid::{CellId, Mesh2, NonconformingMesh, NonconformingQuadMesh, VertexId};
use crate::quad::BilinearMap;
use crate::quadrature::{line_degree_5, square_degree_5, triangle_degree_5, QuadraturePoint};
use crate::{error, Result};

// Additive imports for the tetrahedral estimator (RFC-0006 §6); the four
// existing functions in this file stay byte-identical.
use crate::base::Point3;
use crate::grid::NonconformingTetraMesh;
use crate::quadrature::tetra_degree_5;
use crate::tetra::AffineTet;

// Additive imports for the hexahedral Q1 estimator (RFC-0008 / ADR-0011).
use crate::grid::{HexMasters, NonconformingHexMesh};
use crate::hex::{
    reference_gradients as hex_reference_gradients, TrilinearHex, HEX_EDGE_VERTICES,
    HEX_FACE_VERTICES, REFERENCE_CORNERS as HEX_REFERENCE_CORNERS,
};
use crate::quadrature::hex_degree_5;

/// Cellwise indicators and their root-sum-square global value.
#[derive(Debug, Clone)]
pub struct ResidualEstimate {
    /// Square root of each nonnegative cell contribution, indexed by `CellId`.
    pub cell_indicators: Vec<f64>,
    /// Square root of the sum of squared cell indicators.
    pub global_indicator: f64,
}

/// Compute a residual indicator for `-Δu=f`, with homogeneous Dirichlet on
/// the entire boundary and constant unit diffusion. The caller must enforce
/// the boundary condition; it is not verified here.
///
/// For each cell K, `η_K² = h_K² ∫_K f² + 1/2 Σ_e h_e ∫_e [∂u_h/∂n]²`,
/// with the sum over *interior* edges, `h_K` the longest edge, and `h_e` the
/// edge length. For P1, Δu_h=0 inside each triangle and the jump is constant.
/// Degree-five triangle quadrature approximates the source integral. This is
/// an indicator, not a guaranteed bound or a deal.II-equivalent estimator.
/// Neumann boundary residuals, variable diffusion and nonconforming grids are
/// unsupported. As with `Mesh2`, conformity and non-intersection are assumed.
pub fn poisson_dirichlet<F>(mesh: &Mesh2, solution: &[f64], source: F) -> Result<ResidualEstimate>
where
    F: Fn(Point2) -> f64,
{
    if solution.len() != mesh.vertices().len() || solution.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid solution vector"));
    }
    let mut squared = vec![0.0; mesh.cells().len()];
    let mut gradients = Vec::new();
    let mut edges: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
    let quadrature = triangle_degree_5();
    for (i, cell) in mesh.cells().iter().enumerate() {
        let points = mesh.cell_points(CellId(i))?;
        let mapping = AffineTriangle::new(points)?;
        let basis_gradients = mapping.gradients();
        let mut grad = [0.0; 2];
        for j in 0..3 {
            for (d, g) in grad.iter_mut().enumerate() {
                *g += solution[cell[j].0] * basis_gradients[j][d];
            }
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err(error("nonfinite solution gradient"));
        }
        gradients.push(grad);
        let mut diameter: f64 = 0.0;
        for &(a, b) in &[(cell[0], cell[1]), (cell[1], cell[2]), (cell[2], cell[0])] {
            let p = mesh.vertices()[a.0];
            let q = mesh.vertices()[b.0];
            let length = (q.x - p.x).hypot(q.y - p.y);
            if !length.is_finite() || length <= 0.0 {
                return Err(error("invalid edge length"));
            }
            diameter = diameter.max(length);
            let key = if a < b { (a, b) } else { (b, a) };
            edges.entry(key).or_default().push(i);
        }
        let mut integral = 0.0;
        for q in &quadrature {
            let value = source(mapping.map(q.point));
            if !value.is_finite() {
                return Err(error("source function returned a nonfinite value"));
            }
            integral += value * value * mapping.determinant() * q.weight;
        }
        squared[i] = diameter * diameter * integral;
    }
    for ((a, b), adjacent) in edges {
        if adjacent.len() == 2 {
            let p = mesh.vertices()[a.0];
            let q = mesh.vertices()[b.0];
            let dx = q.x - p.x;
            let dy = q.y - p.y;
            let length = dx.hypot(dy);
            let [g0, g1] = [gradients[adjacent[0]], gradients[adjacent[1]]];
            let jump = (g0[0] - g1[0]) * (dy / length) - (g0[1] - g1[1]) * (dx / length);
            let contribution = 0.5 * length * length * jump * jump;
            squared[adjacent[0]] += contribution;
            squared[adjacent[1]] += contribution;
        }
    }
    if squared.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(error("nonfinite residual indicator"));
    }
    let sum: f64 = squared.iter().sum();
    if !sum.is_finite() {
        return Err(error("nonfinite global residual indicator"));
    }
    Ok(ResidualEstimate {
        cell_indicators: squared.into_iter().map(f64::sqrt).collect(),
        global_indicator: sum.sqrt(),
    })
}

/// Canonical key for an undirected edge, matching `discover_hanging`.
fn edge_key(a: VertexId, b: VertexId) -> (VertexId, VertexId) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Collect the leaf sub-segments of a split master edge (RFC-0002 §3).
///
/// Mirrors `collect_subedges` (`nonconforming_refinement.rs`): the walk is
/// iterative and keeps a visited set, so malformed split maps cannot loop and
/// deep interfaces cannot exhaust the stack. A sub-segment is a leaf when its
/// key is absent from `edge_splits` or its midpoint coincides with an endpoint.
fn interface_leaves(
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
    a: VertexId,
    b: VertexId,
) -> Vec<(VertexId, VertexId)> {
    let mut pending = vec![(a, b)];
    let mut seen = BTreeSet::new();
    let mut leaves = Vec::new();
    while let Some((x, y)) = pending.pop() {
        let key = edge_key(x, y);
        if !seen.insert(key) {
            continue;
        }
        match edge_splits.get(&key) {
            Some(&mid) if mid != key.0 && mid != key.1 => {
                pending.push((key.0, mid));
                pending.push((mid, key.1));
            }
            _ => leaves.push(key),
        }
    }
    leaves
}

/// Charge one interface leaf segment to its coarse and fine owners (RFC-0002 §3).
///
/// Sign convention: for a canonical leaf `(lo, hi)` with `lo < hi` and edge
/// vector `(dx, dy) = p_hi - p_lo`, the normal is `n = (dy, -dx)/l_leaf` (a
/// clockwise quarter turn, as in [`poisson_dirichlet`]). The jump is
/// `(∇u_coarse - ∇u_fine)·n`. Only `jump²` is charged, so reversing the normal
/// changes neither contribution. The coarse side uses the master length
/// `L_master`, the fine side the leaf length `l_leaf`; when `L_master == l_leaf`
/// both reduce to the conforming `0.5 · h_e² · jump²` term.
fn interface_leaf_contributions(
    leaf: (VertexId, VertexId),
    vertices: &[Point2],
    master_length: f64,
    grad_coarse: [f64; 2],
    grad_fine: [f64; 2],
) -> Result<(f64, f64)> {
    let (lo, hi) = leaf;
    let p = vertices[lo.0];
    let q = vertices[hi.0];
    let dx = q.x - p.x;
    let dy = q.y - p.y;
    let length = dx.hypot(dy);
    if !length.is_finite() || length <= 0.0 {
        return Err(error("invalid interface leaf length"));
    }
    let jump = (grad_coarse[0] - grad_fine[0]) * (dy / length)
        - (grad_coarse[1] - grad_fine[1]) * (dx / length);
    if !jump.is_finite() {
        return Err(error("nonfinite interface jump"));
    }
    let square = jump * jump;
    let coarse = 0.5 * master_length * length * square;
    let fine = 0.5 * length * length * square;
    if !coarse.is_finite() || !fine.is_finite() {
        return Err(error("nonfinite interface indicator"));
    }
    Ok((coarse, fine))
}

/// Residual indicator for the active cells of a nonconforming P1 mesh.
///
/// The cellwise formula, source quadrature and gradient evaluation match
/// [`poisson_dirichlet`] exactly. Edge incidence is built from the active cells
/// with canonical vertex keys, as `discover_hanging` does. An ordinary interior
/// edge (two incident active cells) keeps the frozen conforming jump term. A
/// split edge with one incident active cell is a coarse/fine interface root:
/// its sub-segments are walked through `edge_splits` to leaves, each leaf must
/// have exactly one incident fine cell, and the two-sided jump is charged with
/// the RFC-0002 §3 per-side `h_e` convention. Inconsistent incidence is an
/// error, never a skipped contribution.
///
/// The caller must pass the **reconstructed** solution vector: every
/// `mesh.hanging` rule is checked to a `1e-12 · (1 + max|u|)` tolerance over
/// the slave and both masters. The solution is never reconstructed here, so a
/// bad solve cannot be masked.
pub fn poisson_dirichlet_nonconforming<F>(
    mesh: &NonconformingMesh,
    solution: &[f64],
    source: F,
) -> Result<ResidualEstimate>
where
    F: Fn(Point2) -> f64,
{
    mesh.validate()?;
    if solution.len() != mesh.vertices.len() || solution.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid solution vector"));
    }
    // The contract is the reconstructed vector: do not silently reconstruct,
    // which would hide a bad solve and interfere with Dirichlet rules. The
    // tolerance is `1e-12 · (1 + max|u|)` over the slave and both masters,
    // never an unscaled equality test.
    for h in &mesh.hanging {
        let slave = solution[h.vertex.0];
        let first = solution[h.masters[0].0];
        let second = solution[h.masters[1].0];
        let average = 0.5 * (first + second);
        if !average.is_finite() {
            return Err(error("nonfinite hanging node constraint value"));
        }
        let scale = 1.0 + slave.abs().max(first.abs()).max(second.abs());
        if (slave - average).abs() > 1e-12 * scale {
            return Err(error("solution does not satisfy hanging node constraints"));
        }
    }

    let mut squared = vec![0.0; mesh.cells.len()];
    let mut gradients = Vec::with_capacity(mesh.cells.len());
    let mut edges: BTreeMap<(VertexId, VertexId), Vec<usize>> = BTreeMap::new();
    let quadrature = triangle_degree_5();
    for (i, cell) in mesh.cells.iter().enumerate() {
        let points = [
            mesh.vertices[cell[0].0],
            mesh.vertices[cell[1].0],
            mesh.vertices[cell[2].0],
        ];
        let mapping = AffineTriangle::new(points)?;
        let basis_gradients = mapping.gradients();
        let mut grad = [0.0; 2];
        for j in 0..3 {
            for (d, g) in grad.iter_mut().enumerate() {
                *g += solution[cell[j].0] * basis_gradients[j][d];
            }
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err(error("nonfinite solution gradient"));
        }
        gradients.push(grad);
        let mut diameter: f64 = 0.0;
        for &(a, b) in &[(cell[0], cell[1]), (cell[1], cell[2]), (cell[2], cell[0])] {
            let p = mesh.vertices[a.0];
            let q = mesh.vertices[b.0];
            let length = (q.x - p.x).hypot(q.y - p.y);
            if !length.is_finite() || length <= 0.0 {
                return Err(error("invalid edge length"));
            }
            diameter = diameter.max(length);
            edges.entry(edge_key(a, b)).or_default().push(i);
        }
        if !diameter.is_finite() || diameter <= 0.0 {
            return Err(error("invalid cell diameter"));
        }
        let mut integral = 0.0;
        for q in &quadrature {
            let value = source(mapping.map(q.point));
            if !value.is_finite() {
                return Err(error("source function returned a nonfinite value"));
            }
            integral += value * value * mapping.determinant() * q.weight;
            if !integral.is_finite() {
                return Err(error("nonfinite source integral"));
            }
        }
        let volume = diameter * diameter * integral;
        if !volume.is_finite() || volume < 0.0 {
            return Err(error("nonfinite volume indicator"));
        }
        squared[i] = volume;
    }
    // Borrow `edges` so leaf lookups can consult the same active-cell
    // incidence map used to find the roots.
    for (&(a, b), adjacent) in &edges {
        if adjacent.len() > 2 {
            return Err(error("edge has more than two incident active cells"));
        }
        if adjacent.len() == 2 {
            if mesh.edge_splits.contains_key(&(a, b)) {
                // A split master edge shared by two active cells has hanging
                // nodes on both sides with no fine cell to close the gap.
                return Err(error(&format!(
                    "split edge ({}, {}) has two incident active cells",
                    a.0, b.0
                )));
            }
            let p = mesh.vertices[a.0];
            let q = mesh.vertices[b.0];
            let dx = q.x - p.x;
            let dy = q.y - p.y;
            let length = dx.hypot(dy);
            if !length.is_finite() || length <= 0.0 {
                return Err(error("invalid edge length"));
            }
            let [g0, g1] = [gradients[adjacent[0]], gradients[adjacent[1]]];
            let jump = (g0[0] - g1[0]) * (dy / length) - (g0[1] - g1[1]) * (dx / length);
            if !jump.is_finite() {
                return Err(error("nonfinite edge jump"));
            }
            let contribution = 0.5 * length * length * jump * jump;
            if !contribution.is_finite() {
                return Err(error("nonfinite edge indicator"));
            }
            squared[adjacent[0]] += contribution;
            squared[adjacent[1]] += contribution;
            if !squared[adjacent[0]].is_finite() || !squared[adjacent[1]].is_finite() {
                return Err(error("nonfinite residual indicator"));
            }
            continue;
        }

        // One incident cell: either an exterior edge (no jump term, as in the
        // conforming estimator) or an interface root when the key is split.
        let &mid = match mesh.edge_splits.get(&(a, b)) {
            Some(mid) => mid,
            None => continue,
        };
        // `mesh.validate()` does not relate `edge_splits` to `hanging`, so a
        // hand-built mesh could charge interface jumps while the slave values
        // are unconstrained. Check the constraint behind this root only:
        // boundary split midpoints are Dirichlet DoFs and never appear as
        // roots, so they are intentionally outside this guard.
        if !mesh
            .hanging
            .iter()
            .any(|h| h.vertex == mid && edge_key(h.masters[0], h.masters[1]) == (a, b))
        {
            return Err(error(&format!(
                "interface edge ({}, {}) split at {} has no matching hanging node",
                a.0, b.0, mid.0
            )));
        }
        let coarse = adjacent[0];
        let p = mesh.vertices[a.0];
        let q = mesh.vertices[b.0];
        let dx = q.x - p.x;
        let dy = q.y - p.y;
        let master_length = dx.hypot(dy);
        if !master_length.is_finite() || master_length <= 0.0 {
            return Err(error("invalid interface master length"));
        }
        for leaf in interface_leaves(&mesh.edge_splits, a, b) {
            let (lo, hi) = leaf;
            let fine_cells = edges.get(&leaf).ok_or_else(|| {
                error(&format!(
                    "interface leaf ({}, {}) has no incident active cell",
                    lo.0, hi.0
                ))
            })?;
            if fine_cells.len() != 1 {
                return Err(error(&format!(
                    "interface leaf ({}, {}) must have exactly one incident active cell",
                    lo.0, hi.0
                )));
            }
            let fine = fine_cells[0];
            if fine == coarse {
                return Err(error("interface leaf is incident to the coarse owner"));
            }
            let (coarse_charge, fine_charge) = interface_leaf_contributions(
                leaf,
                &mesh.vertices,
                master_length,
                gradients[coarse],
                gradients[fine],
            )?;
            squared[coarse] += coarse_charge;
            squared[fine] += fine_charge;
            if !squared[coarse].is_finite() || !squared[fine].is_finite() {
                return Err(error("nonfinite residual indicator"));
            }
        }
    }
    if squared.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(error("nonfinite residual indicator"));
    }
    let sum: f64 = squared.iter().sum();
    if !sum.is_finite() {
        return Err(error("nonfinite global residual indicator"));
    }
    Ok(ResidualEstimate {
        cell_indicators: squared.into_iter().map(f64::sqrt).collect(),
        global_indicator: sum.sqrt(),
    })
}

/// Volume contribution `h_K² ∫_K f²` for one active Q1 cell (RFC-0004 §3).
///
/// The integral uses the locally derived 3×3 tensor Gauss rule on the reference
/// square; `BilinearMap::evaluate` supplies the physical sample point and the
/// Jacobian determinant. `h_K` is the longest physical edge, as in
/// [`poisson_dirichlet`]. On non-affine cells the mapped integrand is not a
/// polynomial, so the rule is an approximation and the result is an indicator,
/// not a certified bound. Every mapped value, source sample and accumulator is
/// finite-checked before it is used.
fn q1_volume_contribution<F>(
    vertices: &[Point2],
    cell: &[VertexId; 4],
    source: &F,
    quadrature: &[QuadraturePoint],
) -> Result<f64>
where
    F: Fn(Point2) -> f64,
{
    let points = [
        vertices[cell[0].0],
        vertices[cell[1].0],
        vertices[cell[2].0],
        vertices[cell[3].0],
    ];
    let mapping = BilinearMap::new(points)?;

    let mut diameter: f64 = 0.0;
    for i in 0..4 {
        let p = points[i];
        let q = points[(i + 1) % 4];
        let length = (q.x - p.x).hypot(q.y - p.y);
        if !length.is_finite() || length <= 0.0 {
            return Err(error("invalid Q1 edge length"));
        }
        diameter = diameter.max(length);
    }
    if !diameter.is_finite() || diameter <= 0.0 {
        return Err(error("invalid Q1 cell diameter"));
    }

    let mut integral = 0.0;
    for q in quadrature {
        let mapped = mapping.evaluate(q.point)?;
        if !mapped.point.x.is_finite()
            || !mapped.point.y.is_finite()
            || !mapped.determinant.is_finite()
            || mapped.determinant <= 0.0
        {
            return Err(error("nonfinite Q1 Jacobian or mapped point"));
        }
        let value = source(mapped.point);
        if !value.is_finite() {
            return Err(error("source function returned a nonfinite value"));
        }
        let term = value * value * mapped.determinant * q.weight;
        if !term.is_finite() {
            return Err(error("nonfinite Q1 source integrand"));
        }
        integral += term;
        if !integral.is_finite() || integral < 0.0 {
            return Err(error("nonfinite Q1 source integral"));
        }
    }

    let volume = diameter * diameter * integral;
    if !volume.is_finite() || volume < 0.0 {
        return Err(error("nonfinite volume indicator"));
    }
    Ok(volume)
}

/// Reference point at parameter `s` along local edge `j` of a Q1 cell.
///
/// Cell edges follow the counterclockwise reference boundary
/// `(0,0)-(1,0)-(1,1)-(0,1)`, and `s` runs in the cell's traversal direction.
fn q1_edge_reference(local_edge: usize, s: f64) -> Result<Point2> {
    if !s.is_finite() || !(0.0..=1.0).contains(&s) {
        return Err(error("invalid Q1 edge parameter"));
    }
    match local_edge {
        0 => Point2::new(s, 0.0),
        1 => Point2::new(1.0, s),
        2 => Point2::new(1.0 - s, 1.0),
        3 => Point2::new(0.0, 1.0 - s),
        _ => Err(error("invalid Q1 local edge index")),
    }
}

/// Physical Q1 gradient at parameter `t` along `lo -> hi` on one cell edge.
///
/// The canonical key fixes the sampling direction. A cell that traverses the
/// edge the other way is sampled at `1 - t`, so both cells are evaluated at the
/// same physical points. Q1 edges are straight, hence `t` is affine arclength.
fn q1_edge_gradient(
    mapping: &BilinearMap,
    cell: &[VertexId; 4],
    local_edge: usize,
    lo: VertexId,
    t: f64,
    solution: &[f64],
) -> Result<[f64; 2]> {
    if local_edge >= 4 {
        return Err(error("invalid Q1 local edge index"));
    }
    let start = cell[local_edge];
    let end = cell[(local_edge + 1) % 4];
    let s = if start == lo && end != lo {
        t
    } else if end == lo && start != lo {
        1.0 - t
    } else {
        return Err(error("Q1 edge incidence does not match cell topology"));
    };
    let mapped = mapping.evaluate(q1_edge_reference(local_edge, s)?)?;
    let mut gradient = [0.0; 2];
    for j in 0..4 {
        for (d, value) in gradient.iter_mut().enumerate() {
            *value += solution[cell[j].0] * mapped.gradients[j][d];
        }
    }
    if gradient.iter().any(|value| !value.is_finite()) {
        return Err(error("nonfinite Q1 edge gradient"));
    }
    Ok(gradient)
}

/// Per-cell squared charge for one unsplit Q1 edge with two incident cells.
///
/// `jump = (∇u_left − ∇u_right)·n` is integrated with the three-point
/// `line_degree_5()` rule. Only `jump²` is charged, so reversing the incident
/// cell order or the normal sign cannot change the result. The caller supplies
/// the constant unit normal of the straight edge and its length; both are
/// checked here along with every sampled gradient and accumulator.
fn q1_ordinary_edge_charge(
    cells: &[[VertexId; 4]],
    mappings: &[BilinearMap],
    solution: &[f64],
    lo: VertexId,
    incident: [(usize, usize); 2],
    length: f64,
    normal: [f64; 2],
) -> Result<f64> {
    if !length.is_finite() || length <= 0.0 || normal.iter().any(|value| !value.is_finite()) {
        return Err(error("invalid Q1 edge length or normal"));
    }
    let [(left, left_edge), (right, right_edge)] = incident;
    let mut integral = 0.0;
    for sample in line_degree_5() {
        let gradient_left = q1_edge_gradient(
            &mappings[left],
            &cells[left],
            left_edge,
            lo,
            sample.point,
            solution,
        )?;
        let gradient_right = q1_edge_gradient(
            &mappings[right],
            &cells[right],
            right_edge,
            lo,
            sample.point,
            solution,
        )?;
        let jump = (gradient_left[0] - gradient_right[0]) * normal[0]
            + (gradient_left[1] - gradient_right[1]) * normal[1];
        if !jump.is_finite() {
            return Err(error("nonfinite Q1 edge jump"));
        }
        let term = sample.weight * jump * jump;
        if !term.is_finite() {
            return Err(error("nonfinite Q1 edge integrand"));
        }
        integral += term;
        if !integral.is_finite() || integral < 0.0 {
            return Err(error("nonfinite Q1 edge integral"));
        }
    }
    // RFC-0004 §3: 0.5 · h_e · ∫_e jump² with h_e = l_e on an unsplit edge.
    let charge = 0.5 * length * length * integral;
    if !charge.is_finite() {
        return Err(error("nonfinite Q1 edge indicator"));
    }
    Ok(charge)
}

/// Per-side squared charges for one hanging-interface leaf (RFC-0004 §3).
///
/// The coarse cell owns the full master edge `(a, b)`; the fine cell owns the
/// leaf sub-segment `(lo, hi)`. Both maps are evaluated at the *same physical
/// points*: a leaf Gauss parameter is mapped onto the master through the affine
/// projection of the leaf endpoints, so the varying Q1 flux is integrated with
/// `line_degree_5()` on both sides rather than sampled at a midpoint. The normal
/// is the constant clockwise normal of the straight leaf; only `jump²` is
/// charged, so a reversed leaf orientation cannot change either contribution.
/// The coarse side uses the full master length `L_master`, the fine side the
/// leaf length `l_leaf` — never one shared length.
fn q1_interface_leaf_charges(
    vertices: &[Point2],
    cells: &[[VertexId; 4]],
    mappings: &[BilinearMap],
    solution: &[f64],
    master: (VertexId, VertexId),
    master_length: f64,
    leaf: (VertexId, VertexId),
    coarse: (usize, usize),
    fine: (usize, usize),
) -> Result<(f64, f64)> {
    let (a, b) = master;
    let (lo, hi) = leaf;
    let p_a = vertices[a.0];
    let p_b = vertices[b.0];
    let p_lo = vertices[lo.0];
    let p_hi = vertices[hi.0];

    let leaf_dx = p_hi.x - p_lo.x;
    let leaf_dy = p_hi.y - p_lo.y;
    let leaf_length = leaf_dx.hypot(leaf_dy);
    if !leaf_length.is_finite() || leaf_length <= 0.0 {
        return Err(error("invalid Q1 interface leaf length"));
    }
    let normal = [leaf_dy / leaf_length, -leaf_dx / leaf_length];
    if normal.iter().any(|value| !value.is_finite()) {
        return Err(error("invalid Q1 interface leaf normal"));
    }

    // Affine parameter of a leaf endpoint along the full master edge. Q1 edges
    // are straight and `validate` enforces midpoint geometry, so this maps the
    // leaf parameter onto the coarse edge exactly up to rounding. Clamp before
    // sampling the coarse map, whose reference domain is [0,1].
    let master_dx = p_b.x - p_a.x;
    let master_dy = p_b.y - p_a.y;
    let master_length_sq = master_length * master_length;
    if !master_length_sq.is_finite() || master_length_sq <= 0.0 {
        return Err(error("invalid Q1 interface master length"));
    }
    let master_parameter = |p: Point2| -> Result<f64> {
        let t = ((p.x - p_a.x) * master_dx + (p.y - p_a.y) * master_dy) / master_length_sq;
        if !t.is_finite() {
            return Err(error("nonfinite Q1 interface edge parameter"));
        }
        Ok(t.clamp(0.0, 1.0))
    };
    let t_lo = master_parameter(p_lo)?;
    let t_hi = master_parameter(p_hi)?;

    let mut integral = 0.0;
    for sample in line_degree_5() {
        let t = sample.point;
        let t_master = t_lo + t * (t_hi - t_lo);
        if !t_master.is_finite() || !(0.0..=1.0).contains(&t_master) {
            return Err(error("invalid Q1 interface master parameter"));
        }
        let grad_coarse = q1_edge_gradient(
            &mappings[coarse.0],
            &cells[coarse.0],
            coarse.1,
            a,
            t_master,
            solution,
        )?;
        let grad_fine =
            q1_edge_gradient(&mappings[fine.0], &cells[fine.0], fine.1, lo, t, solution)?;
        let jump = (grad_coarse[0] - grad_fine[0]) * normal[0]
            + (grad_coarse[1] - grad_fine[1]) * normal[1];
        if !jump.is_finite() {
            return Err(error("nonfinite Q1 interface jump"));
        }
        let term = sample.weight * jump * jump;
        if !term.is_finite() {
            return Err(error("nonfinite Q1 interface integrand"));
        }
        integral += term;
        if !integral.is_finite() || integral < 0.0 {
            return Err(error("nonfinite Q1 interface integral"));
        }
    }
    // The Gauss weights sum to one: a constant jump gives exactly
    // 0.5·L_master·l_leaf·jump² (coarse) and 0.5·l_leaf²·jump² (fine). When
    // L_master == l_leaf both reduce to the step-3 conforming term.
    let coarse_charge = 0.5 * master_length * leaf_length * integral;
    let fine_charge = 0.5 * leaf_length * leaf_length * integral;
    if !coarse_charge.is_finite() || !fine_charge.is_finite() {
        return Err(error("nonfinite Q1 interface indicator"));
    }
    Ok((coarse_charge, fine_charge))
}

/// Residual indicator for the active cells of a nonconforming Q1 mesh
/// (RFC-0004 / ADR-0007).
///
/// The cellwise indicators stay aligned with `mesh.cells` in active order and
/// are shared with [`mark_bulk`] through [`ResidualEstimate`]. The caller must
/// pass the **reconstructed** solution: every `mesh.hanging` rule is checked to
/// a `1e-12 · (1 + max|u|)` tolerance over the slave and both masters, and no
/// reconstruction is done here so a bad solve cannot be masked. Mesh topology,
/// midpoint geometry and the center-slave guard come from `mesh.validate()`.
/// The `source` closure is preflighted at every mesh vertex, an input-hygiene
/// gate stronger than the quadrature samples: a source with a point singularity
/// at a vertex is rejected. The hanging-rule guard covers only each split root
/// midpoint; deeper split midpoints are covered by `validate()`'s reciprocal
/// split-midpoint and affine geometry checks.
///
/// The `source` closure must be supplied again: the assembled load stores
/// `∫ f φᵢ`, not `∫ f²`, so the volume term resamples `f` at Gauss points. The
/// quadrature rule and the bilinear map are derived locally in this crate under
/// ADR-0002; no upstream deal.II table or constant is imported. On non-affine
/// cells the mapped integrand `f(F(ξ,η))² det J` is generally not polynomial
/// (it is rational when `f` is rational), so the 3×3 rule approximates `∫ f²`.
///
/// This is an indicator, not a guaranteed bound: geometry is limited to straight
/// Q1 edges, diffusion is scalar and constant, boundary values are the caller's
/// responsibility, and no coarsening or 2:1 balancing is implied.
pub fn poisson_dirichlet_nonconforming_q1<F>(
    mesh: &NonconformingQuadMesh,
    solution: &[f64],
    source: F,
) -> Result<ResidualEstimate>
where
    F: Fn(Point2) -> f64,
{
    // Validate the whole mesh before reading any field: this covers the center
    // slave guard and the affine-midpoint geometry of every hanging node.
    mesh.validate()?;

    if solution.len() != mesh.vertices.len() || solution.iter().any(|value| !value.is_finite()) {
        return Err(error("invalid solution vector"));
    }

    // Reconstructed-vector contract (RFC-0004 §4): never project or repair the
    // values internally, as that would hide a bad solve and interfere with
    // Dirichlet rules. Scale the tolerance by the largest nodal magnitude.
    for rule in &mesh.hanging {
        let slave = solution[rule.vertex.0];
        let first = solution[rule.masters[0].0];
        let second = solution[rule.masters[1].0];
        let average = 0.5 * (first + second);
        if !average.is_finite() {
            return Err(error("nonfinite hanging node constraint value"));
        }
        let scale = 1.0 + slave.abs().max(first.abs()).max(second.abs());
        if (slave - average).abs() > 1e-12 * scale {
            return Err(error("solution does not satisfy hanging node constraints"));
        }
    }

    // Probe the source before any accumulation so a globally nonfinite source
    // is rejected as bad input rather than yielding a plausible zero indicator.
    // The volume and edge quadrature samples are checked independently.
    for &point in &mesh.vertices {
        if !source(point).is_finite() {
            return Err(error("source function returned a nonfinite value"));
        }
    }

    let quadrature = square_degree_5();
    let mut squared = vec![0.0; mesh.cells.len()];
    for (i, cell) in mesh.cells.iter().enumerate() {
        squared[i] = q1_volume_contribution(&mesh.vertices, cell, &source, &quadrature)?;
    }

    // One mapping per active cell for the edge samples below; the volume term
    // builds its own mapping inside `q1_volume_contribution`. Cell edges are
    // traversed counterclockwise, so each local edge index `j` maps to a fixed
    // side of the reference square.
    let mappings = mesh
        .cells
        .iter()
        .map(|cell| {
            BilinearMap::new([
                mesh.vertices[cell[0].0],
                mesh.vertices[cell[1].0],
                mesh.vertices[cell[2].0],
                mesh.vertices[cell[3].0],
            ])
        })
        .collect::<Result<Vec<_>>>()?;

    // Canonical active-cell edge incidence, mirroring `discover_hanging`.
    // The local edge index records which reference side owns each occurrence,
    // so a gradient can be sampled on either cell at the same physical point.
    let mut edges: BTreeMap<(VertexId, VertexId), Vec<(usize, usize)>> = BTreeMap::new();
    for (i, cell) in mesh.cells.iter().enumerate() {
        for j in 0..4 {
            edges
                .entry(edge_key(cell[j], cell[(j + 1) % 4]))
                .or_default()
                .push((i, j));
        }
    }

    // A caller-mutated mesh can pass `validate()` while two split roots claim
    // the same leaf. Track leaves across all roots so a fine cell is never
    // charged twice; library-produced meshes give each leaf exactly one root.
    let mut charged_leaves: BTreeSet<(VertexId, VertexId)> = BTreeSet::new();
    for (&key, incident) in &edges {
        if incident.len() > 2 {
            return Err(error("Q1 edge has more than two incident active cells"));
        }
        if incident.len() == 1 {
            // Exterior edge or coarse interface root. An unsplit single-owner
            // key carries no jump, as in the frozen estimator. A split key with
            // one incident active cell is the coarse side of a hanging
            // interface: walk it to its leaves below. A split exterior
            // half-edge never appears here, because the master key of a split
            // is not an active-cell edge once that side is refined.
            let mid = match mesh.edge_splits.get(&key) {
                Some(&mid) => mid,
                None => continue,
            };
            // `validate` does not tie edge_splits to hanging, so a hand-built
            // mesh could otherwise charge interface jumps using an
            // unconstrained midpoint value. The P1 estimator applies the same
            // root guard (src/estimator.rs:328-342).
            if !mesh
                .hanging
                .iter()
                .any(|h| h.vertex == mid && edge_key(h.masters[0], h.masters[1]) == key)
            {
                return Err(error(&format!(
                    "Q1 interface edge ({}, {}) split at {} has no matching hanging node",
                    key.0 .0, key.1 .0, mid.0
                )));
            }
            let (a, b) = key;
            let p = mesh.vertices[a.0];
            let q = mesh.vertices[b.0];
            let dx = q.x - p.x;
            let dy = q.y - p.y;
            let master_length = dx.hypot(dy);
            if !master_length.is_finite() || master_length <= 0.0 {
                return Err(error("invalid Q1 interface master length"));
            }
            let coarse = incident[0];
            // `interface_leaves` is iterative with a visited set: it reaches
            // deep unbalanced chains and cannot loop. Each leaf is emitted
            // once, and the one-fine-owner rule below charges it exactly once
            // on each side.
            for leaf in interface_leaves(&mesh.edge_splits, a, b) {
                let (lo, hi) = leaf;
                if !charged_leaves.insert(leaf) {
                    return Err(error(&format!(
                        "Q1 interface leaf ({}, {}) is charged by more than one split root",
                        lo.0, hi.0
                    )));
                }
                let fine_cells = edges.get(&leaf).ok_or_else(|| {
                    error(&format!(
                        "Q1 interface leaf ({}, {}) has no incident active cell",
                        lo.0, hi.0
                    ))
                })?;
                if fine_cells.len() != 1 {
                    return Err(error(&format!(
                        "Q1 interface leaf ({}, {}) must have exactly one incident active cell",
                        lo.0, hi.0
                    )));
                }
                let fine = fine_cells[0];
                if fine.0 == coarse.0 {
                    return Err(error("Q1 interface leaf is incident to the coarse owner"));
                }
                let (coarse_charge, fine_charge) = q1_interface_leaf_charges(
                    &mesh.vertices,
                    &mesh.cells,
                    &mappings,
                    solution,
                    key,
                    master_length,
                    leaf,
                    coarse,
                    fine,
                )?;
                squared[coarse.0] += coarse_charge;
                squared[fine.0] += fine_charge;
                if !squared[coarse.0].is_finite() || !squared[fine.0].is_finite() {
                    return Err(error("nonfinite residual indicator"));
                }
            }
            continue;
        }
        if mesh.edge_splits.contains_key(&key) {
            // A split master edge shared by two active cells has hanging nodes
            // on both sides with no fine cell to close the gap; the refinement
            // API never produces this. Guard rather than silently skip the
            // interface jump (RFC-0002 §3, RFC-0004 §3).
            return Err(error(&format!(
                "Q1 split edge ({}, {}) has two incident active cells",
                key.0 .0, key.1 .0
            )));
        }
        let (a, b) = key;
        let p = mesh.vertices[a.0];
        let q = mesh.vertices[b.0];
        let dx = q.x - p.x;
        let dy = q.y - p.y;
        let length = dx.hypot(dy);
        if !length.is_finite() || length <= 0.0 {
            return Err(error("invalid Q1 edge length"));
        }
        // Clockwise normal from the canonical endpoint tangent, as in the
        // frozen conforming estimator (src/estimator.rs:84-89).
        let normal = [dy / length, -dx / length];
        let charge = q1_ordinary_edge_charge(
            &mesh.cells,
            &mappings,
            solution,
            a,
            [incident[0], incident[1]],
            length,
            normal,
        )?;
        let (left, right) = (incident[0].0, incident[1].0);
        squared[left] += charge;
        squared[right] += charge;
        if !squared[left].is_finite() || !squared[right].is_finite() {
            return Err(error("nonfinite residual indicator"));
        }
    }

    if squared.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(error("nonfinite residual indicator"));
    }
    let sum: f64 = squared.iter().sum();
    if !sum.is_finite() {
        return Err(error("nonfinite global residual indicator"));
    }
    Ok(ResidualEstimate {
        cell_indicators: squared.into_iter().map(f64::sqrt).collect(),
        global_indicator: sum.sqrt(),
    })
}

/// Select a minimal prefix of cells whose squared indicators reach a fraction
/// `theta` of their sum (Dörfler/bulk marking). `theta` must be finite in
/// `[0,1]`; indicators must be finite and nonnegative, in cell order. Cells
/// are returned in decreasing indicator order, with ties broken by CellId.
/// Zero `theta` or all-zero indicators produce an empty selection. Scaling by
/// the largest indicator avoids overflow in squaring; very small contributions
/// can underflow and comparisons near the threshold depend on rounding. This
/// only selects cells: refinement, mesh conformity and error reduction are not
/// guaranteed by the marking rule.
pub fn mark_bulk(indicators: &[f64], theta: f64) -> Result<Vec<CellId>> {
    if !theta.is_finite()
        || !(0.0..=1.0).contains(&theta)
        || indicators.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(error("invalid indicators or bulk marking fraction"));
    }
    if theta == 0.0 || indicators.is_empty() {
        return Ok(Vec::new());
    }
    let mut indices: Vec<_> = (0..indicators.len()).collect();
    indices.sort_by(|&a, &b| indicators[b].total_cmp(&indicators[a]).then(a.cmp(&b)));
    let scale = indicators[indices[0]];
    if scale == 0.0 {
        return Ok(Vec::new());
    }
    let weights: Vec<f64> = indices
        .iter()
        .map(|&i| {
            let r = indicators[i] / scale;
            r * r
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let target = theta * total;
    let mut sum = 0.0;
    let mut marked = Vec::new();
    for (&i, &weight) in indices.iter().zip(&weights) {
        if sum >= target {
            break;
        }
        sum += weight;
        marked.push(CellId(i));
    }
    Ok(marked)
}

// ---------------------------------------------------------------------------
// Additive tetrahedral estimator (RFC-0006 §4, §6; ADR-0009 D1-D5). Everything
// in this block is private except the public function below; no new re-export,
// no public tetra geometry helper and no change to `src/tetra.rs`.
// ---------------------------------------------------------------------------

/// Canonical key of a triangular face, matching `NonconformingTetraMesh`.
fn tetra_face_key(mut face: [VertexId; 3]) -> [VertexId; 3] {
    face.sort();
    face
}

fn tetra_point_finite(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

/// Private `(unit_normal, area)` of a flat triangular face.
///
/// Split sub-faces have no `BoundaryFaceId`, so the conforming
/// `tetra::BoundaryFaceGeometry` cannot be reused here (RFC-0006 §5(b)).
fn tetra_face_geometry(face: [Point3; 3]) -> Result<([f64; 3], f64)> {
    if face.iter().any(|p| !tetra_point_finite(*p)) {
        return Err(error("nonfinite tetrahedral face vertex"));
    }
    let [a, b, c] = face;
    let ab = [b.x - a.x, b.y - a.y, b.z - a.z];
    let ac = [c.x - a.x, c.y - a.y, c.z - a.z];
    let normal = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let length = normal[0].hypot(normal[1]).hypot(normal[2]);
    if !length.is_finite() || length <= 0.0 {
        return Err(error("degenerate tetrahedral face"));
    }
    Ok((
        [normal[0] / length, normal[1] / length, normal[2] / length],
        0.5 * length,
    ))
}

/// Longest physical edge of a tetrahedral cell (four points) or face (three).
fn tetra_longest_edge(points: &[Point3]) -> Result<f64> {
    let mut longest: f64 = 0.0;
    for i in 0..points.len() {
        for j in i + 1..points.len() {
            if !tetra_point_finite(points[i]) || !tetra_point_finite(points[j]) {
                return Err(error("nonfinite tetrahedral vertex"));
            }
            let p = points[i];
            let q = points[j];
            let length = (q.x - p.x).hypot(q.y - p.y).hypot(q.z - p.z);
            if !length.is_finite() || length <= 0.0 {
                return Err(error("invalid tetrahedral edge length"));
            }
            longest = longest.max(length);
        }
    }
    if !longest.is_finite() || longest <= 0.0 {
        return Err(error("invalid tetrahedral diameter"));
    }
    Ok(longest)
}

/// Immediate master face key of an active face that contains edge midpoints.
///
/// A face made only of original vertices returns `None`, so the legal
/// non-converse (three split edges, no `face_splits` entry) stays unsplit and
/// error-free. A face whose midpoints do not expand to exactly three vertices
/// belongs to a deeper chain; the iterative walk in step 2 handles it, so this
/// one-level check deliberately declines to guess rather than rejecting it.
fn tetra_face_master(
    face: [VertexId; 3],
    parents: &BTreeMap<VertexId, (VertexId, VertexId)>,
) -> Result<Option<[VertexId; 3]>> {
    let mut candidates = BTreeSet::new();
    let mut has_midpoint = false;
    for &vertex in &face {
        match parents.get(&vertex) {
            Some(&(first, second)) => {
                has_midpoint = true;
                candidates.insert(first);
                candidates.insert(second);
            }
            None => {
                candidates.insert(vertex);
            }
        }
    }
    if !has_midpoint || candidates.len() != 3 {
        return Ok(None);
    }
    let master: Vec<VertexId> = candidates.into_iter().collect();
    Ok(Some([master[0], master[1], master[2]]))
}

/// One pending split-face expansion in the iterative tetrahedral leaf walk.
///
/// `coarse` and `master_length` come from the closest processed ancestor when a
/// split face has no incident active cell: deeper leaves of the same interface
/// are still coarse/fine against that ancestor's coarse cell (RFC-0006 §4).
struct TetraSplitTask {
    face: [VertexId; 3],
    coarse: Option<usize>,
    master_length: Option<f64>,
}

/// Midpoints of a split face's three canonical edges from the reciprocal maps.
fn tetra_split_midpoints(
    face: [VertexId; 3],
    mesh: &NonconformingTetraMesh,
) -> Result<[VertexId; 3]> {
    let edges = [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])];
    let mut midpoints = [VertexId(0); 3];
    for (slot, &(a, b)) in edges.iter().enumerate() {
        let key = edge_key(a, b);
        let midpoint = mesh
            .edge_splits
            .get(&key)
            .ok_or_else(|| error("split tetrahedral face is missing an edge split"))?;
        if mesh.edge_midpoint_parents.get(midpoint) != Some(&key) {
            return Err(error(
                "split tetrahedral face midpoint has no matching parents",
            ));
        }
        midpoints[slot] = *midpoint;
    }
    if midpoints[0] == midpoints[1] || midpoints[0] == midpoints[2] || midpoints[1] == midpoints[2]
    {
        return Err(error("degenerate tetrahedral split-face midpoints"));
    }
    Ok(midpoints)
}

/// The four sub-faces of a split face in canonical refinement order
/// (`src/tetra_refinement.rs:134`, RFC-0005 §4). No centroid is ever created.
fn tetra_split_children(face: [VertexId; 3], midpoints: [VertexId; 3]) -> [[VertexId; 3]; 4] {
    [
        [face[0], midpoints[0], midpoints[2]],
        [midpoints[0], face[1], midpoints[1]],
        [midpoints[2], midpoints[1], face[2]],
        [midpoints[0], midpoints[1], midpoints[2]],
    ]
}

/// The four canonical sub-faces of a split face (RFC-0005 §4, D5).
///
/// Only reciprocal split maps are required: `tetra_split_midpoints` checks that
/// each root edge has a midpoint whose inverse points back to that edge, and
/// `mesh.validate()` re-checks the public maps at the estimator entry. No
/// matching `hanging` rule is demanded. `discover_hanging`
/// (`src/nonconforming_tetra.rs:1032-1035`) roots constraints only from edges of
/// active cells, so a midpoint shared exclusively by fine cells is legitimately
/// free once both face neighbours are refined; requiring a rule there would
/// reject exactly the conforming whole-patch refinement the estimator must
/// charge. A midpoint that is still a slave of a third edge-neighbour is also
/// accepted without changing the charge.
fn tetra_split_leaves(
    face: [VertexId; 3],
    mesh: &NonconformingTetraMesh,
) -> Result<[[VertexId; 3]; 4]> {
    Ok(tetra_split_children(
        face,
        tetra_split_midpoints(face, mesh)?,
    ))
}

/// Residual indicator for the active cells of a nonconforming affine P1 tetrahedral mesh.
///
/// `cell_indicators[i]` belongs to `CellId(i)` in `mesh.cells` order and
/// `global_indicator` is their root sum square, exactly as in the frozen
/// estimators. The volume term resamples the source with `tetra_degree_5()`;
/// the flat-face jump is closed form because P1 gradients and face normals are
/// constant. An unsplit two-owner face charges `0.5*h_F*A_F*jump²` per side.
/// Split faces are rooted only in `mesh.face_splits`; three split edges without
/// such an entry are accepted as an unsplit face. A split root with no incident
/// coarse cell and terminal leaves with two fine owners is legal conforming
/// refinement: both owners are charged symmetrically with `0.5*h_leaf*A_leaf*jump²`.
/// A one-owner hanging leaf keeps the asymmetric `½H_master`/`½h_leaf` charge,
/// and an exterior leaf has no jump. Every truly inconsistent incidence is an
/// `Err`, never a skipped contribution.
///
/// The caller must pass the **reconstructed** solution: every `mesh.hanging`
/// rule is checked against `0.5*(u_m0 + u_m1)` with a scaled tolerance. The
/// solution is never repaired here, so a bad solve cannot be masked.
///
/// Split faces are expanded iteratively from `face_splits` through nested
/// leaves with visited sets, so unbalanced chains terminate and no leaf is
/// charged twice. The outermost coarse owner and its master diameter are
/// inherited by deeper leaves of the same interface.
pub fn poisson_dirichlet_nonconforming_tetra<F>(
    mesh: &NonconformingTetraMesh,
    solution: &[f64],
    source: F,
) -> Result<ResidualEstimate>
where
    F: Fn(Point3) -> f64,
{
    // Public fields are caller-mutable: re-validate at every entry point.
    mesh.validate()?;
    if solution.len() != mesh.vertices.len() || solution.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid solution vector"));
    }

    // Reconstructed-vector contract: check, never rebuild, the affine average.
    for rule in &mesh.hanging {
        let slave = solution[rule.vertex.0];
        let first = solution[rule.masters[0].0];
        let second = solution[rule.masters[1].0];
        let average = 0.5 * (first + second);
        if !average.is_finite() {
            return Err(error("nonfinite hanging node constraint value"));
        }
        let scale = 1.0 + slave.abs().max(first.abs()).max(second.abs());
        if (slave - average).abs() > 1e-12 * scale {
            return Err(error("solution does not satisfy hanging node constraints"));
        }
    }

    // Preflight the source as in the frozen Q1 estimator: a globally bad input
    // is rejected before any plausible-looking accumulation can happen.
    for &point in &mesh.vertices {
        if !source(point).is_finite() {
            return Err(error("source function returned a nonfinite value"));
        }
    }

    let quadrature = tetra_degree_5();
    let mut squared = vec![0.0; mesh.cells.len()];
    let mut gradients = Vec::with_capacity(mesh.cells.len());
    for (i, cell) in mesh.cells.iter().enumerate() {
        let points = [
            mesh.vertices[cell[0].0],
            mesh.vertices[cell[1].0],
            mesh.vertices[cell[2].0],
            mesh.vertices[cell[3].0],
        ];
        let mapping = AffineTet::new(points)?;
        let determinant = mapping.determinant();
        if !determinant.is_finite() || determinant <= 0.0 {
            return Err(error("invalid tetrahedral determinant"));
        }
        let basis_gradients = mapping.gradients();
        let mut grad = [0.0; 3];
        for j in 0..4 {
            for (d, value) in grad.iter_mut().enumerate() {
                *value += solution[cell[j].0] * basis_gradients[j][d];
            }
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err(error("nonfinite solution gradient"));
        }
        let diameter = tetra_longest_edge(&points)?;

        let mut integral = 0.0;
        for sample in &quadrature {
            let physical = mapping.map(sample.point)?;
            if !tetra_point_finite(physical) {
                return Err(error("nonfinite mapped quadrature point"));
            }
            let value = source(physical);
            if !value.is_finite() {
                return Err(error("source function returned a nonfinite value"));
            }
            let term = value * value * determinant * sample.weight;
            if !term.is_finite() {
                return Err(error("nonfinite tetrahedral volume sample"));
            }
            integral += term;
            if !integral.is_finite() {
                return Err(error("nonfinite tetrahedral volume integral"));
            }
        }
        if integral < 0.0 {
            return Err(error("negative tetrahedral volume integral"));
        }
        let contribution = diameter * diameter * integral;
        if !contribution.is_finite() || contribution < 0.0 {
            return Err(error("nonfinite tetrahedral volume contribution"));
        }
        squared[i] = contribution;
        gradients.push(grad);
    }

    // Canonical face incidence over active cells, including split roots (key
    // may have one coarse owner) and split leaves (one fine owner each).
    let mut faces: BTreeMap<[VertexId; 3], Vec<usize>> = BTreeMap::new();
    for (i, cell) in mesh.cells.iter().enumerate() {
        for omit in 0..4 {
            let key = tetra_face_key([
                cell[(omit + 1) % 4],
                cell[(omit + 2) % 4],
                cell[(omit + 3) % 4],
            ]);
            let incident = faces.entry(key).or_default();
            if incident.contains(&i) {
                return Err(error("cell repeats a tetrahedral face"));
            }
            incident.push(i);
            if incident.len() > 2 {
                return Err(error("tetrahedral face has more than two incident cells"));
            }
        }
    }

    // An active face built from edge midpoints must descend from an explicit
    // face_splits root. Removing that root is a malformed mesh, not an exterior
    // face; an unsplit face with three split edges has no midpoint vertices and
    // is deliberately not inspected here.
    for &key in faces.keys() {
        if let Some(master) = tetra_face_master(key, &mesh.edge_midpoint_parents)? {
            if !mesh.face_splits.contains(&master) {
                return Err(error(&format!(
                    "orphan tetrahedral split-face leaf: master face {:?} is absent from face_splits",
                    master
                )));
            }
        }
    }

    // Keep the two-incidence split-root guard on every key, including a stale
    // key that the walk below never reaches because its children are also
    // recorded as split faces.
    for &face in &mesh.face_splits {
        if faces
            .get(&face)
            .map_or(false, |incident| incident.len() > 1)
        {
            return Err(error(
                "split tetrahedral face has two incident active cells",
            ));
        }
    }

    // A face that is a child of another recorded split face is not an
    // independent root: expanding it twice would double-charge its leaves and
    // would lose the coarse owner inherited from the outermost interface.
    let mut nested_faces = BTreeSet::new();
    for &face in &mesh.face_splits {
        let midpoints = tetra_split_midpoints(face, mesh)?;
        for child in tetra_split_children(face, midpoints) {
            let key = tetra_face_key(child);
            if mesh.face_splits.contains(&key) {
                nested_faces.insert(key);
            }
        }
    }
    let mut pending: Vec<TetraSplitTask> = mesh
        .face_splits
        .iter()
        .filter(|face| !nested_faces.contains(*face))
        .map(|&face| TetraSplitTask {
            face,
            coarse: None,
            master_length: None,
        })
        .collect();
    let mut expanded: BTreeSet<[VertexId; 3]> = BTreeSet::new();
    let mut charged_leaves: BTreeSet<[VertexId; 3]> = BTreeSet::new();

    while let Some(task) = pending.pop() {
        if !expanded.insert(task.face) {
            return Err(error("split tetrahedral face reached by two root walks"));
        }
        let incident = faces.get(&task.face).map(Vec::as_slice).unwrap_or(&[]);
        if incident.len() > 1 {
            return Err(error(
                "split tetrahedral face has two incident active cells",
            ));
        }
        let face_points = [
            mesh.vertices[task.face[0].0],
            mesh.vertices[task.face[1].0],
            mesh.vertices[task.face[2].0],
        ];
        tetra_face_geometry(face_points)?;
        let face_length = tetra_longest_edge(&face_points)?;
        let (coarse, master_length) = match incident.first() {
            Some(&cell) => (Some(cell), Some(face_length)),
            None => (task.coarse, task.master_length),
        };

        // `coarse` is inherited from the nearest active ancestor, or stays None
        // when both face neighbours were refined. It is the discriminator in
        // the terminal-leaf taxonomy below: two owners with None are legal
        // conforming fine/fine leaves, two owners with Some are an Err.
        for raw in tetra_split_leaves(task.face, mesh)? {
            let leaf = tetra_face_key(raw);
            if mesh.face_splits.contains(&leaf) {
                pending.push(TetraSplitTask {
                    face: leaf,
                    coarse,
                    master_length,
                });
                continue;
            }
            if !charged_leaves.insert(leaf) {
                return Err(error("split-face leaf is charged by more than one root"));
            }
            let leaf_cells = faces.get(&leaf).ok_or_else(|| {
                error(&format!(
                    "split-face leaf {:?} has no incident active cell",
                    leaf
                ))
            })?;
            let leaf_points = [
                mesh.vertices[leaf[0].0],
                mesh.vertices[leaf[1].0],
                mesh.vertices[leaf[2].0],
            ];
            let (normal, area) = tetra_face_geometry(leaf_points)?;
            let leaf_length = tetra_longest_edge(&leaf_points)?;
            match leaf_cells.len() {
                1 => {
                    let fine = leaf_cells[0];
                    // An exterior split face has no coarse owner: its leaf is
                    // a boundary face with one incident cell and no jump term,
                    // just like a one-incidence unsplit face. A coarse/fine
                    // interface keeps the asymmetric per-side charging.
                    if let (Some(coarse), Some(master_length)) = (coarse, master_length) {
                        if fine == coarse {
                            return Err(error("split-face leaf is incident to its coarse owner"));
                        }
                        let jump = (gradients[coarse][0] - gradients[fine][0]) * normal[0]
                            + (gradients[coarse][1] - gradients[fine][1]) * normal[1]
                            + (gradients[coarse][2] - gradients[fine][2]) * normal[2];
                        if !jump.is_finite() {
                            return Err(error("nonfinite tetrahedral interface jump"));
                        }
                        let square = jump * jump;
                        let coarse_charge = 0.5 * master_length * area * square;
                        let fine_charge = 0.5 * leaf_length * area * square;
                        if !coarse_charge.is_finite() || !fine_charge.is_finite() {
                            return Err(error("nonfinite tetrahedral interface indicator"));
                        }
                        squared[coarse] += coarse_charge;
                        squared[fine] += fine_charge;
                        if !squared[coarse].is_finite() || !squared[fine].is_finite() {
                            return Err(error("nonfinite tetrahedral residual indicator"));
                        }
                    }
                }
                2 if coarse.is_none() => {
                    // Both face neighbours were refined: the persistent split
                    // key has no active coarse owner and this terminal leaf has
                    // two fine owners. It is a legal conforming interface, not
                    // an Err. The jump between the two fine gradients is real
                    // and must not be zeroed (RFC-0002 §1). Charge both owners
                    // symmetrically with the leaf's own longest edge.
                    let left = leaf_cells[0];
                    let right = leaf_cells[1];
                    let jump = (gradients[left][0] - gradients[right][0]) * normal[0]
                        + (gradients[left][1] - gradients[right][1]) * normal[1]
                        + (gradients[left][2] - gradients[right][2]) * normal[2];
                    if !jump.is_finite() {
                        return Err(error("nonfinite tetrahedral interface jump"));
                    }
                    let charge = 0.5 * leaf_length * area * jump * jump;
                    if !charge.is_finite() {
                        return Err(error("nonfinite tetrahedral interface indicator"));
                    }
                    squared[left] += charge;
                    squared[right] += charge;
                    if !squared[left].is_finite() || !squared[right].is_finite() {
                        return Err(error("nonfinite tetrahedral residual indicator"));
                    }
                }
                2 => {
                    return Err(error(&format!(
                        "split-face leaf {:?} must have exactly one incident active cell while its coarse owner is active",
                        leaf
                    )));
                }
                _ => {
                    return Err(error(&format!(
                        "split-face leaf {:?} must have one or two incident active cells",
                        leaf
                    )));
                }
            }
        }
    }

    // Ordinary unsplit interior faces keep the conforming closed-form term.
    // A one-incidence unsplit face is exterior: no jump and no error. Terminal
    // split leaves were already charged by the root walk above (asymmetric for
    // a hanging leaf, symmetric for a two-owner conforming leaf); skipping them
    // here avoids charging that jump twice now that a leaf may have two owners.
    for (key, incident) in &faces {
        if mesh.face_splits.contains(key) || charged_leaves.contains(key) || incident.len() != 2 {
            continue;
        }
        let points = [
            mesh.vertices[key[0].0],
            mesh.vertices[key[1].0],
            mesh.vertices[key[2].0],
        ];
        let (normal, area) = tetra_face_geometry(points)?;
        let length = tetra_longest_edge(&points)?;
        let left = incident[0];
        let right = incident[1];
        let jump = (gradients[left][0] - gradients[right][0]) * normal[0]
            + (gradients[left][1] - gradients[right][1]) * normal[1]
            + (gradients[left][2] - gradients[right][2]) * normal[2];
        if !jump.is_finite() {
            return Err(error("nonfinite tetrahedral face jump"));
        }
        let charge = 0.5 * length * area * jump * jump;
        if !charge.is_finite() {
            return Err(error("nonfinite tetrahedral face indicator"));
        }
        squared[left] += charge;
        squared[right] += charge;
        if !squared[left].is_finite() || !squared[right].is_finite() {
            return Err(error("nonfinite tetrahedral residual indicator"));
        }
    }

    if squared.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(error("nonfinite residual indicator"));
    }
    let sum: f64 = squared.iter().sum();
    if !sum.is_finite() {
        return Err(error("nonfinite global residual indicator"));
    }
    Ok(ResidualEstimate {
        cell_indicators: squared.into_iter().map(f64::sqrt).collect(),
        global_indicator: sum.sqrt(),
    })
}

/// Canonical (sorted) four-vertex key of a hexahedral face.
fn hex_face_key(mut face: [VertexId; 4]) -> [VertexId; 4] {
    face.sort();
    face
}

fn hex_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn hex_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn hex_edge_length(a: Point3, b: Point3) -> Result<f64> {
    if !tetra_point_finite(a) || !tetra_point_finite(b) {
        return Err(error("nonfinite hexahedral vertex"));
    }
    let length = (b.x - a.x).hypot(b.y - a.y).hypot(b.z - a.z);
    if !length.is_finite() || length <= 0.0 {
        return Err(error("invalid hexahedral edge length"));
    }
    Ok(length)
}

fn hex_cell_longest_edge(points: &[Point3; 8]) -> Result<f64> {
    let mut longest: f64 = 0.0;
    for &[i, j] in HEX_EDGE_VERTICES.iter() {
        longest = longest.max(hex_edge_length(points[i], points[j])?);
    }
    if !longest.is_finite() || longest <= 0.0 {
        return Err(error("invalid hexahedral cell diameter"));
    }
    Ok(longest)
}

fn hex_face_longest_edge(points: &[Point3; 4]) -> Result<f64> {
    let mut longest: f64 = 0.0;
    for i in 0..4 {
        longest = longest.max(hex_edge_length(points[i], points[(i + 1) % 4])?);
    }
    if !longest.is_finite() || longest <= 0.0 {
        return Err(error("invalid hexahedral face diameter"));
    }
    Ok(longest)
}

/// Evaluate the physical Q1 gradient `J^{-T} \hat{\nabla} u` at `reference`.
fn hex_physical_gradient(
    mapping: &TrilinearHex,
    cell: &[VertexId; 8],
    reference: Point3,
    solution: &[f64],
) -> Result<[f64; 3]> {
    let j = mapping.jacobian(reference)?;
    let c0 = [j[0][0], j[1][0], j[2][0]];
    let c1 = [j[0][1], j[1][1], j[2][1]];
    let c2 = [j[0][2], j[1][2], j[2][2]];
    let cof0 = hex_cross(c1, c2);
    let cof1 = hex_cross(c2, c0);
    let cof2 = hex_cross(c0, c1);
    let det = hex_dot(c0, cof0);
    if !det.is_finite() || det <= 0.0 {
        return Err(error("invalid hexahedral Jacobian determinant"));
    }
    let ref_grads = hex_reference_gradients(reference);
    let mut rg = [0.0; 3];
    for i in 0..8 {
        let u = solution[cell[i].0];
        rg[0] += u * ref_grads[i][0];
        rg[1] += u * ref_grads[i][1];
        rg[2] += u * ref_grads[i][2];
    }
    let grad = [
        (rg[0] * cof0[0] + rg[1] * cof1[0] + rg[2] * cof2[0]) / det,
        (rg[0] * cof0[1] + rg[1] * cof1[1] + rg[2] * cof2[1]) / det,
        (rg[0] * cof0[2] + rg[1] * cof1[2] + rg[2] * cof2[2]) / det,
    ];
    if grad.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite hexahedral solution gradient"));
    }
    Ok(grad)
}

/// Reference cube corners of `local_face` on `cell`, reordered to match the
/// cyclic ordering of `target_cyclic`.
fn hex_face_reference_corners(
    cell: &[VertexId; 8],
    local_face: usize,
    target_cyclic: [VertexId; 4],
) -> Result<[Point3; 4]> {
    if local_face >= 6 {
        return Err(error("invalid hexahedral local face index"));
    }
    let face_local = HEX_FACE_VERTICES[local_face];
    let cell_face = [
        cell[face_local[0]],
        cell[face_local[1]],
        cell[face_local[2]],
        cell[face_local[3]],
    ];
    let mut perm = [0usize; 4];
    for (slot, &target) in target_cyclic.iter().enumerate() {
        perm[slot] = cell_face
            .iter()
            .position(|&v| v == target)
            .ok_or_else(|| error("hexahedral face incidence does not match cell topology"))?;
    }
    if (perm[0] + 2) % 4 != perm[2] || (perm[1] + 2) % 4 != perm[3] {
        return Err(error("inconsistent hexahedral face cyclic ordering"));
    }
    Ok([
        HEX_REFERENCE_CORNERS[face_local[perm[0]]],
        HEX_REFERENCE_CORNERS[face_local[perm[1]]],
        HEX_REFERENCE_CORNERS[face_local[perm[2]]],
        HEX_REFERENCE_CORNERS[face_local[perm[3]]],
    ])
}

/// Embed a 2D face parameter `(s, t)` in `[0,1]^2` into the 3D reference cube
/// using the four aligned face reference corners.
fn hex_face_embed(ref_corners: &[Point3; 4], s: f64, t: f64) -> Point3 {
    let w0 = (1.0 - s) * (1.0 - t);
    let w1 = s * (1.0 - t);
    let w2 = s * t;
    let w3 = (1.0 - s) * t;
    Point3 {
        x: w0 * ref_corners[0].x
            + w1 * ref_corners[1].x
            + w2 * ref_corners[2].x
            + w3 * ref_corners[3].x,
        y: w0 * ref_corners[0].y
            + w1 * ref_corners[1].y
            + w2 * ref_corners[2].y
            + w3 * ref_corners[3].y,
        z: w0 * ref_corners[0].z
            + w1 * ref_corners[1].z
            + w2 * ref_corners[2].z
            + w3 * ref_corners[3].z,
    }
}

/// Unit normal and surface area density `||dS/ds x dS/dt||` on a bilinear Q1
/// face (possibly non-planar) at `(s, t) in [0,1]^2`.
fn hex_face_normal_and_jacobian(points: &[Point3; 4], s: f64, t: f64) -> Result<([f64; 3], f64)> {
    let ds = [
        (1.0 - t) * (points[1].x - points[0].x) + t * (points[2].x - points[3].x),
        (1.0 - t) * (points[1].y - points[0].y) + t * (points[2].y - points[3].y),
        (1.0 - t) * (points[1].z - points[0].z) + t * (points[2].z - points[3].z),
    ];
    let dt = [
        (1.0 - s) * (points[3].x - points[0].x) + s * (points[2].x - points[1].x),
        (1.0 - s) * (points[3].y - points[0].y) + s * (points[2].y - points[1].y),
        (1.0 - s) * (points[3].z - points[0].z) + s * (points[2].z - points[1].z),
    ];
    let n = hex_cross(ds, dt);
    let area_density = n[0].hypot(n[1]).hypot(n[2]);
    if !area_density.is_finite() || area_density <= 0.0 {
        return Err(error("degenerate hexahedral face surface element"));
    }
    let unit = [
        n[0] / area_density,
        n[1] / area_density,
        n[2] / area_density,
    ];
    if unit.iter().any(|v| !v.is_finite()) {
        return Err(error("nonfinite hexahedral face unit normal"));
    }
    Ok((unit, area_density))
}

/// Integrate `[(\nabla u_a - \nabla u_b) \cdot n]^2 dA` over a Q1 face (or
/// sub-face leaf) using `square_degree_5()`. Side `a` is sampled over the
/// dyadic parameter box `box_a = [u0, u1, v0, v1]` of its face; side `b` is
/// sampled over `[0,1]^2` of the leaf face.
#[allow(clippy::too_many_arguments)]
fn hex_face_jump_integral(
    leaf_points: &[Point3; 4],
    mapping_a: &TrilinearHex,
    cell_a: &[VertexId; 8],
    ref_corners_a: &[Point3; 4],
    box_a: [f64; 4],
    mapping_b: &TrilinearHex,
    cell_b: &[VertexId; 8],
    ref_corners_b: &[Point3; 4],
    solution: &[f64],
) -> Result<f64> {
    let mut integral = 0.0;
    for sample in square_degree_5().iter() {
        let s = sample.point.x;
        let t = sample.point.y;
        let ua = box_a[0] + s * (box_a[1] - box_a[0]);
        let va = box_a[2] + t * (box_a[3] - box_a[2]);
        let ref_a = hex_face_embed(ref_corners_a, ua, va);
        let ref_b = hex_face_embed(ref_corners_b, s, t);
        let grad_a = hex_physical_gradient(mapping_a, cell_a, ref_a, solution)?;
        let grad_b = hex_physical_gradient(mapping_b, cell_b, ref_b, solution)?;
        let (normal, area_density) = hex_face_normal_and_jacobian(leaf_points, s, t)?;
        let jump = (grad_a[0] - grad_b[0]) * normal[0]
            + (grad_a[1] - grad_b[1]) * normal[1]
            + (grad_a[2] - grad_b[2]) * normal[2];
        if !jump.is_finite() {
            return Err(error("nonfinite hexahedral face jump"));
        }
        let term = sample.weight * area_density * jump * jump;
        if !term.is_finite() || term < 0.0 {
            return Err(error("nonfinite hexahedral face integrand"));
        }
        integral += term;
        if !integral.is_finite() || integral < 0.0 {
            return Err(error("nonfinite hexahedral face integral"));
        }
    }
    Ok(integral)
}

/// One pending split-face expansion in the iterative hexahedral leaf walk.
struct HexSplitTask {
    cyclic: [VertexId; 4],
    coarse: Option<(usize, usize)>,
    root_ref_corners: Option<[Point3; 4]>,
    master_length: Option<f64>,
    param_box: [f64; 4],
}

/// The four Q1 sub-faces and their dyadic parameter sub-boxes for a split face.
fn hex_split_face_children(
    cyclic: [VertexId; 4],
    centre: VertexId,
    param_box: [f64; 4],
    edge_splits: &BTreeMap<(VertexId, VertexId), VertexId>,
) -> Result<[([VertexId; 4], [f64; 4]); 4]> {
    let mut mid = [VertexId(0); 4];
    for i in 0..4 {
        mid[i] = *edge_splits
            .get(&edge_key(cyclic[i], cyclic[(i + 1) % 4]))
            .ok_or_else(|| error("split hexahedral face is missing a canonical edge split"))?;
    }
    let [c0, c1, c2, c3] = cyclic;
    let [m0, m1, m2, m3] = mid;
    let [u0, u1, v0, v1] = param_box;
    let um = 0.5 * (u0 + u1);
    let vm = 0.5 * (v0 + v1);
    Ok([
        ([c0, m0, centre, m3], [u0, um, v0, vm]),
        ([m0, c1, m1, centre], [um, u1, v0, vm]),
        ([centre, m1, c2, m2], [um, u1, vm, v1]),
        ([m3, centre, m2, c3], [u0, um, vm, v1]),
    ])
}

/// Residual indicator for the active cells of a nonconforming Q1 hexahedral
/// mesh (RFC-0008 / ADR-0011).
///
/// `cell_indicators[i]` belongs to `CellId(i)` in `mesh.cells` order and
/// `global_indicator` is their root sum square. The volume term integrates
/// `h_K^2 \int_K f^2` with `hex_degree_5()`; the normal-flux jump across
/// interior faces and split sub-face leaves is integrated with
/// `square_degree_5()` over the bilinear face map, using exact surface area
/// density `||dS/ds x dS/dt||` and unit normals so non-planar warped faces are
/// handled accurately.
///
/// The caller must pass the **reconstructed** solution: every `mesh.hanging`
/// rule (both two-master edges and four-master faces) is verified to a scaled
/// tolerance without repairing `solution`. Every inconsistent split-face
/// incidence returns `Err`.
pub fn poisson_dirichlet_nonconforming_hex<F>(
    mesh: &NonconformingHexMesh,
    solution: &[f64],
    source: F,
) -> Result<ResidualEstimate>
where
    F: Fn(Point3) -> f64,
{
    mesh.validate()?;
    if solution.len() != mesh.vertices.len() || solution.iter().any(|v| !v.is_finite()) {
        return Err(error("invalid solution vector"));
    }

    // Reconstructed-vector contract: verify every edge and four-master face
    // hanging constraint without modifying `solution`.
    for rule in &mesh.hanging {
        let slave = solution[rule.vertex.0];
        let (average, scale) = match rule.masters {
            HexMasters::Edge([a, b]) => {
                let va = solution[a.0];
                let vb = solution[b.0];
                (
                    0.5 * (va + vb),
                    1.0 + slave.abs().max(va.abs()).max(vb.abs()),
                )
            }
            HexMasters::Face([a, b, c, d]) => {
                let va = solution[a.0];
                let vb = solution[b.0];
                let vc = solution[c.0];
                let vd = solution[d.0];
                (
                    0.25 * (va + vb + vc + vd),
                    1.0 + slave
                        .abs()
                        .max(va.abs())
                        .max(vb.abs())
                        .max(vc.abs())
                        .max(vd.abs()),
                )
            }
        };
        if !average.is_finite() {
            return Err(error("nonfinite hanging node constraint value"));
        }
        if (slave - average).abs() > 1e-12 * scale {
            return Err(error("solution does not satisfy hanging node constraints"));
        }
    }

    // Preflight the source at mesh vertices before any accumulation.
    for &point in &mesh.vertices {
        if !source(point).is_finite() {
            return Err(error("source function returned a nonfinite value"));
        }
    }

    let vol_quad = hex_degree_5();
    let mut squared = vec![0.0; mesh.cells.len()];
    let mut mappings = Vec::with_capacity(mesh.cells.len());
    for (i, cell) in mesh.cells.iter().enumerate() {
        let points = cell.map(|v| mesh.vertices[v.0]);
        let mapping = TrilinearHex::new(points)?;
        let diameter = hex_cell_longest_edge(&points)?;

        let mut integral = 0.0;
        for sample in vol_quad.iter() {
            let physical = mapping.map(sample.point)?;
            if !tetra_point_finite(physical) {
                return Err(error("nonfinite mapped quadrature point"));
            }
            let det = mapping.determinant(sample.point)?;
            if !det.is_finite() || det <= 0.0 {
                return Err(error("invalid hexahedral determinant"));
            }
            let value = source(physical);
            if !value.is_finite() {
                return Err(error("source function returned a nonfinite value"));
            }
            let term = value * value * det * sample.weight;
            if !term.is_finite() {
                return Err(error("nonfinite hexahedral volume sample"));
            }
            integral += term;
            if !integral.is_finite() {
                return Err(error("nonfinite hexahedral volume integral"));
            }
        }
        if integral < 0.0 {
            return Err(error("negative hexahedral volume integral"));
        }
        let contribution = diameter * diameter * integral;
        if !contribution.is_finite() || contribution < 0.0 {
            return Err(error("nonfinite hexahedral volume contribution"));
        }
        squared[i] = contribution;
        mappings.push(mapping);
    }

    // Canonical face incidence over active cells: key -> Vec<(cell_idx, local_face)>.
    let mut faces: BTreeMap<[VertexId; 4], Vec<(usize, usize)>> = BTreeMap::new();
    for (i, cell) in mesh.cells.iter().enumerate() {
        for local_face in 0..6 {
            let f = HEX_FACE_VERTICES[local_face];
            let key = hex_face_key([cell[f[0]], cell[f[1]], cell[f[2]], cell[f[3]]]);
            let incident = faces.entry(key).or_default();
            if incident.iter().any(|&(c, _)| c == i) {
                return Err(error("cell repeats a hexahedral face"));
            }
            incident.push((i, local_face));
            if incident.len() > 2 {
                return Err(error("hexahedral face has more than two incident cells"));
            }
        }
    }

    let boundary_keys: BTreeSet<[VertexId; 4]> = mesh
        .boundary_faces
        .iter()
        .copied()
        .map(hex_face_key)
        .collect();

    // Build key -> (centre, cyclic_corners) from reciprocal face_centre_parents.
    let mut face_info: BTreeMap<[VertexId; 4], (VertexId, [VertexId; 4])> = BTreeMap::new();
    for (&centre, &cyclic) in &mesh.face_centre_parents {
        let key = hex_face_key(cyclic);
        if face_info.insert(key, (centre, cyclic)).is_some() {
            return Err(error("two face centres share one hexahedral face key"));
        }
    }

    // Guard: no split face may have two incident active cells.
    for &split_key in &mesh.face_splits {
        if faces
            .get(&split_key)
            .map_or(false, |incident| incident.len() > 1)
        {
            return Err(error("split hexahedral face has two incident active cells"));
        }
    }

    // Identify child split faces so only outermost split roots initiate walks.
    let mut child_splits = BTreeSet::new();
    for &split_key in &mesh.face_splits {
        let &(centre, cyclic) = face_info
            .get(&split_key)
            .ok_or_else(|| error("split hexahedral face is missing its centre"))?;
        let subs =
            hex_split_face_children(cyclic, centre, [0.0, 1.0, 0.0, 1.0], &mesh.edge_splits)?;
        for (sub_cyclic, _) in subs.iter() {
            let sub_key = hex_face_key(*sub_cyclic);
            if mesh.face_splits.contains(&sub_key) {
                child_splits.insert(sub_key);
            }
        }
    }

    // Iterative walk over all split roots.
    let mut charged_leaves: BTreeSet<[VertexId; 4]> = BTreeSet::new();
    let mut visited_splits: BTreeSet<[VertexId; 4]> = BTreeSet::new();
    for &root_key in &mesh.face_splits {
        if child_splits.contains(&root_key) {
            continue;
        }
        let &(_, root_cyclic) = face_info
            .get(&root_key)
            .ok_or_else(|| error("split hexahedral face is missing its centre"))?;
        let root_incident = faces.get(&root_key).map(Vec::as_slice).unwrap_or(&[]);
        let (coarse, root_ref_corners, master_length) = match root_incident.len() {
            0 => (None, None, None),
            1 => {
                let (c_idx, c_face) = root_incident[0];
                let ref_corners =
                    hex_face_reference_corners(&mesh.cells[c_idx], c_face, root_cyclic)?;
                let phys = root_cyclic.map(|v| mesh.vertices[v.0]);
                let h_master = hex_face_longest_edge(&phys)?;
                (Some((c_idx, c_face)), Some(ref_corners), Some(h_master))
            }
            _ => {
                return Err(error("split hexahedral face has two incident active cells"));
            }
        };

        let mut stack = vec![HexSplitTask {
            cyclic: root_cyclic,
            coarse,
            root_ref_corners,
            master_length,
            param_box: [0.0, 1.0, 0.0, 1.0],
        }];

        while let Some(task) = stack.pop() {
            let task_key = hex_face_key(task.cyclic);
            if !visited_splits.insert(task_key) {
                continue;
            }
            let &(centre, _) = face_info
                .get(&task_key)
                .ok_or_else(|| error("split hexahedral face is missing its centre"))?;
            let children =
                hex_split_face_children(task.cyclic, centre, task.param_box, &mesh.edge_splits)?;

            for &(sub_cyclic, sub_box) in children.iter() {
                let sub_key = hex_face_key(sub_cyclic);
                if mesh.face_splits.contains(&sub_key) {
                    // Inherit outermost coarse owner if present; otherwise a
                    // deeper split face may itself carry a coarse owner.
                    let (next_coarse, next_ref, next_len, next_box) = if task.coarse.is_some() {
                        (
                            task.coarse,
                            task.root_ref_corners,
                            task.master_length,
                            sub_box,
                        )
                    } else {
                        let sub_inc = faces.get(&sub_key).map(Vec::as_slice).unwrap_or(&[]);
                        match sub_inc.len() {
                            0 => (None, None, None, [0.0, 1.0, 0.0, 1.0]),
                            1 => {
                                let (c_idx, c_face) = sub_inc[0];
                                let ref_c = hex_face_reference_corners(
                                    &mesh.cells[c_idx],
                                    c_face,
                                    sub_cyclic,
                                )?;
                                let phys = sub_cyclic.map(|v| mesh.vertices[v.0]);
                                let h_m = hex_face_longest_edge(&phys)?;
                                (
                                    Some((c_idx, c_face)),
                                    Some(ref_c),
                                    Some(h_m),
                                    [0.0, 1.0, 0.0, 1.0],
                                )
                            }
                            _ => {
                                return Err(error(
                                    "split hexahedral face has two incident active cells",
                                ));
                            }
                        }
                    };
                    stack.push(HexSplitTask {
                        cyclic: sub_cyclic,
                        coarse: next_coarse,
                        root_ref_corners: next_ref,
                        master_length: next_len,
                        param_box: next_box,
                    });
                    continue;
                }

                if !charged_leaves.insert(sub_key) {
                    return Err(error(
                        "hexahedral split-face leaf is charged by more than one split root",
                    ));
                }
                let leaf_incident = faces.get(&sub_key).map(Vec::as_slice).unwrap_or(&[]);
                match (task.coarse, leaf_incident.len()) {
                    (Some((coarse_cell, _)), 1) => {
                        let (fine_cell, fine_face) = leaf_incident[0];
                        if fine_cell == coarse_cell {
                            return Err(error(
                                "hexahedral split-face leaf is incident to its own coarse owner",
                            ));
                        }
                        let root_ref = task.root_ref_corners.ok_or_else(|| {
                            error("missing coarse reference corners on hanging hex leaf")
                        })?;
                        let h_master = task.master_length.ok_or_else(|| {
                            error("missing coarse master length on hanging hex leaf")
                        })?;
                        let fine_ref = hex_face_reference_corners(
                            &mesh.cells[fine_cell],
                            fine_face,
                            sub_cyclic,
                        )?;
                        let leaf_points = sub_cyclic.map(|v| mesh.vertices[v.0]);
                        let h_leaf = hex_face_longest_edge(&leaf_points)?;
                        let jump_int = hex_face_jump_integral(
                            &leaf_points,
                            &mappings[coarse_cell],
                            &mesh.cells[coarse_cell],
                            &root_ref,
                            sub_box,
                            &mappings[fine_cell],
                            &mesh.cells[fine_cell],
                            &fine_ref,
                            solution,
                        )?;
                        let coarse_charge = 0.5 * h_master * jump_int;
                        let fine_charge = 0.5 * h_leaf * jump_int;
                        if !coarse_charge.is_finite() || !fine_charge.is_finite() {
                            return Err(error("nonfinite hexahedral hanging face indicator"));
                        }
                        squared[coarse_cell] += coarse_charge;
                        squared[fine_cell] += fine_charge;
                        if !squared[coarse_cell].is_finite() || !squared[fine_cell].is_finite() {
                            return Err(error("nonfinite hexahedral residual indicator"));
                        }
                    }
                    (None, 2) => {
                        let (left_cell, left_face) = leaf_incident[0];
                        let (right_cell, right_face) = leaf_incident[1];
                        let left_ref = hex_face_reference_corners(
                            &mesh.cells[left_cell],
                            left_face,
                            sub_cyclic,
                        )?;
                        let right_ref = hex_face_reference_corners(
                            &mesh.cells[right_cell],
                            right_face,
                            sub_cyclic,
                        )?;
                        let leaf_points = sub_cyclic.map(|v| mesh.vertices[v.0]);
                        let h_leaf = hex_face_longest_edge(&leaf_points)?;
                        let jump_int = hex_face_jump_integral(
                            &leaf_points,
                            &mappings[left_cell],
                            &mesh.cells[left_cell],
                            &left_ref,
                            [0.0, 1.0, 0.0, 1.0],
                            &mappings[right_cell],
                            &mesh.cells[right_cell],
                            &right_ref,
                            solution,
                        )?;
                        let charge = 0.5 * h_leaf * jump_int;
                        if !charge.is_finite() {
                            return Err(error("nonfinite hexahedral split-leaf indicator"));
                        }
                        squared[left_cell] += charge;
                        squared[right_cell] += charge;
                        if !squared[left_cell].is_finite() || !squared[right_cell].is_finite() {
                            return Err(error("nonfinite hexahedral residual indicator"));
                        }
                    }
                    (None, 1) if boundary_keys.contains(&sub_key) => {
                        // Exterior boundary leaf: no interior jump.
                    }
                    (Some(_), 2) => {
                        return Err(error(
                            "hexahedral split-face leaf has two active owners while its coarse owner is active",
                        ));
                    }
                    _ => {
                        return Err(error("inconsistent hexahedral split-face leaf incidence"));
                    }
                }
            }
        }
    }

    // Ordinary unsplit two-owner interior faces.
    for (key, incident) in &faces {
        if mesh.face_splits.contains(key) || charged_leaves.contains(key) || incident.len() != 2 {
            continue;
        }
        let (left_cell, left_face) = incident[0];
        let (right_cell, right_face) = incident[1];
        let f = HEX_FACE_VERTICES[left_face];
        let cyclic = [
            mesh.cells[left_cell][f[0]],
            mesh.cells[left_cell][f[1]],
            mesh.cells[left_cell][f[2]],
            mesh.cells[left_cell][f[3]],
        ];
        let left_ref = hex_face_reference_corners(&mesh.cells[left_cell], left_face, cyclic)?;
        let right_ref = hex_face_reference_corners(&mesh.cells[right_cell], right_face, cyclic)?;
        let face_points = cyclic.map(|v| mesh.vertices[v.0]);
        let h_face = hex_face_longest_edge(&face_points)?;
        let jump_int = hex_face_jump_integral(
            &face_points,
            &mappings[left_cell],
            &mesh.cells[left_cell],
            &left_ref,
            [0.0, 1.0, 0.0, 1.0],
            &mappings[right_cell],
            &mesh.cells[right_cell],
            &right_ref,
            solution,
        )?;
        let charge = 0.5 * h_face * jump_int;
        if !charge.is_finite() {
            return Err(error("nonfinite hexahedral face indicator"));
        }
        squared[left_cell] += charge;
        squared[right_cell] += charge;
        if !squared[left_cell].is_finite() || !squared[right_cell].is_finite() {
            return Err(error("nonfinite hexahedral residual indicator"));
        }
    }

    if squared.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(error("nonfinite residual indicator"));
    }
    let sum: f64 = squared.iter().sum();
    if !sum.is_finite() {
        return Err(error("nonfinite global residual indicator"));
    }
    Ok(ResidualEstimate {
        cell_indicators: squared.into_iter().map(f64::sqrt).collect(),
        global_indicator: sum.sqrt(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{CellId, Mesh2, NonconformingRefinement};

    fn close(x: f64, y: f64) {
        assert!((x - y).abs() < 1e-10, "{} != {}", x, y);
    }

    #[test]
    fn step1_matches_conforming_without_interfaces() {
        let parent = Mesh2::unit_square(1).unwrap();
        let marks: Vec<CellId> = (0..parent.cells().len()).map(CellId).collect();
        let transition = NonconformingRefinement::new(&parent, &marks).unwrap();
        let mesh = transition.mesh();
        let conforming = Mesh2::new(mesh.vertices.clone(), mesh.cells.clone()).unwrap();
        let solution: Vec<f64> = mesh
            .vertices
            .iter()
            .map(|p| p.x * p.x + p.y * p.y)
            .collect();
        let source = |_p: Point2| -4.0;

        let expected = poisson_dirichlet(&conforming, &solution, source).unwrap();
        let actual = poisson_dirichlet_nonconforming(mesh, &solution, source).unwrap();

        assert_eq!(actual.cell_indicators.len(), mesh.cells.len());
        for (got, want) in actual.cell_indicators.iter().zip(&expected.cell_indicators) {
            close(*got, *want);
        }
        close(actual.global_indicator, expected.global_indicator);
    }

    #[test]
    fn step1_rejects_invalid_input() {
        let parent = Mesh2::unit_square(1).unwrap();
        let transition = NonconformingRefinement::new(&parent, &[]).unwrap();
        let mesh = transition.mesh();

        assert!(poisson_dirichlet_nonconforming(mesh, &[0.0], |_| 0.0).is_err());
        assert!(poisson_dirichlet_nonconforming(mesh, &[f64::NAN; 4], |_| 0.0).is_err());
        assert!(poisson_dirichlet_nonconforming(mesh, &[0.0; 4], |_| f64::NAN).is_err());
        assert!(poisson_dirichlet_nonconforming(mesh, &[0.0; 4], |_| f64::MAX).is_err());

        let mut invalid = mesh.clone();
        invalid.parent_cells.clear();
        assert!(poisson_dirichlet_nonconforming(&invalid, &[0.0; 4], |_| 0.0).is_err());
    }
}
