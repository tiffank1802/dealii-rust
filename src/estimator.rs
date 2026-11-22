//! Residual indicators for homogeneous-Dirichlet scalar Poisson with P1 triangles and a Q1 nonconforming estimator.
use std::collections::{BTreeMap, BTreeSet};

use crate::base::Point2;
use crate::fe::AffineTriangle;
use crate::grid::{CellId, Mesh2, NonconformingMesh, NonconformingQuadMesh, VertexId};
use crate::quad::BilinearMap;
use crate::quadrature::{line_degree_5, square_degree_5, triangle_degree_5, QuadraturePoint};
use crate::{error, Result};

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
