---
id: RFC-0004
status: accepted
revision: 1
created: 2026-11-22
decided: 2026-11-22
author: carter-architect-local
adr: ADR-0007
plan: null
supersedes: []
related: [RFC-0001, RFC-0002, RFC-0003, ADR-0004, ADR-0005, ADR-0006]
ai-usage: ai-assisted
tags: [adaptivity, error-estimator, nonconforming, hanging-nodes, quadrilateral, q1, poisson]
---

# RFC-0004: Residual error indicator for nonconforming Q1 quadrilaterals

**Status:** Accepted
**Revision:** 1
**Author:** carter-architect-local

> This RFC records the design accepted on 2026-11-22 for the second slice of the
> Q1 adaptivity workstream, resolving the open question left by
> [RFC-0003](../0003-q1-nonconforming-topology/README.md) /
> [ADR-0006](../../adr/0006-q1-nonconforming-topology.md) (§5 below). It is a
> design decision only: no `src/`, `tests/`, `examples/` or plan file is changed
> here. The durable decision is
> [ADR-0007](../../adr/0007-nonconforming-error-estimator-q1.md).

## Summary

Add one additive function to the `estimator` seam computing a cellwise residual
indicator for the active cells of a `NonconformingQuadMesh`, with two-sided
jump terms paired through `edge_splits`. Reuse `ResidualEstimate` and `mark_bulk`
unchanged. The indicator is an *indicator*, not a guaranteed bound. This RFC
also fixes the boundary-condition ordering for the Q1 adaptive loop and the
policy for a boundary vertex that is a hanging slave.

## 1. Context and motivation

RFC-0003 / ADR-0006 delivered Q1 nonconforming topology and a constrained solve
(`src/nonconforming_quad.rs`; 9 contract tests, committed as `e791b73`), but
explicitly deferred the error indicator to this RFC and plan 004.

- No conforming Q1 estimator exists to reuse: `src/estimator.rs:1,30` documents
  a P1-triangle-only function, `poisson_dirichlet(&Mesh2, …)`. There is no
  quad counterpart whose formula could be specialised.
- Copying the triangle estimator blindly would repeat its known failure.
  `estimator::poisson_dirichlet_nonconforming` works because the P1 jump is
  constant per edge (`src/estimator.rs:23-29,77-89`); RFC-0002 §1 documents that
  an interface edge has one incident active cell on each side and that every
  jump term is silently skipped by two-sided-only incidence
  (`docs/rfcs/0002-nonconforming-error-estimator/README.md:43-58`). The same
  silence on a Q1 interface would under-mark exactly the adapted patch.
- A Q1-specific complication is absent from the triangle case: the bilinear
  Jacobian varies (`src/quad.rs:31-34,103-115`), so the flux must be integrated
  along edges rather than sampled once, while the edge *normal* is constant
  because bilinear Q1 edges are straight (RFC-0003 §5,
  `docs/rfcs/0003-q1-nonconforming-topology/README.md` §5). The center node is
  an ordinary interior DoF and is never a constraint slave
  (`src/nonconforming_quad.rs:401-405,1031-1038`).

## 2. Goals and non-goals

**IN:**

- One additive public function `poisson_dirichlet_nonconforming_q1` in
  `src/estimator.rs` (assembly seam) for active cells of `NonconformingQuadMesh`.
- Two-sided interface jumps paired through `edge_splits`, with Q1 volume and
  edge quadrature using existing tables.
- Reconstructed-solution validation, `Err` on inconsistent incidence, reuse of
  `ResidualEstimate` and `mark_bulk`.
- One adaptive Q1 example and one new test file with three contract tests.
- **Resolution of the ADR-0006 open question:** BC ordering and the policy for a
  boundary vertex that is a hanging slave (§5).

**OUT:** curved/higher-order geometry, mixed triangle/quad meshes, tetrahedra and
3D, 2:1 neighbour balancing, variable diffusion or reaction, Neumann boundary
residuals, guaranteed bounds, hierarchical/recovery/goal-oriented estimators,
coarsening-error estimators, new quadrature rules, persistent IDs, MPI, and any
change to RFC-0001, RFC-0002, RFC-0003, ADR-0004, ADR-0005 or ADR-0006.

## 3. Estimator definition

For each active Q1 cell `K`:

```
η_K² = h_K² ∫_K f² + ½ Σ_{e ⊂ ∂K} h_e ∫_e [∂ₙ u_h]²
```

matching the frozen P1 formula (`src/estimator.rs:23-29`) with these Q1-specific
definitions:

- **Volume term.** `∫_K f²` is integrated with the existing 3×3 tensor Gauss
  rule `square_degree_5()` (`src/quadrature.rs:80-93`) through
  `BilinearMap::evaluate` for the physical point and Jacobian determinant
  (`src/quad.rs:91-124`). `h_K` is the longest physical edge of `K`, as in the
  frozen estimator (`src/estimator.rs:55,75`). On non-affine cells the integrand
  is rational, so this is an approximation; ADR-0002 provenance is preserved by
  deriving it locally rather than importing constants.
- **Edge term.** Each straight Q1 edge has a constant unit normal
  `n = (dy, −dx)/l_e` from its endpoint tangent (the clockwise convention of
  `src/estimator.rs:84-89`). Physical Q1 gradients are obtained from
  `BilinearMap::evaluate` at the three `line_degree_5()` points on the edge
  (`src/quadrature.rs:54-78`), so the varying magnitude of the Q1 flux is
  integrated; on affine cells the gradient is constant and the rule reduces to
  the closed form. All sampled values must be finite.
- **Two-sided leaf walk.** Build active-cell edge incidence with canonical
  vertex keys. An un-split key with two incident cells keeps the conforming
  term. A key in `edge_splits` with two incident cells is an `Err` defensive
  guard (the refinement API never produces it). A key in `edge_splits` with one
  incident active cell is the coarse interface root; walk its sub-edges
  iteratively with a visited set, as in `interface_leaves`
  (`src/estimator.rs:113-141`) and `collect_subedges`
  (`src/nonconforming_quad.rs:181-215`). Each leaf must have exactly one
  incident fine cell; zero or two is `Err`, never a silent skip. Split exterior
  half-edges never become roots because their unsplit master key is not an
  active-cell edge (`src/nonconforming_quad.rs:227-241`).
- **Per-side charging.** For `jump = (∇u_coarse − ∇u_fine)·n` on a leaf of length
  `l_leaf` under master length `L_master`:

  - coarse cell: `0.5 · L_master · l_leaf · jump²`;
  - fine cell: `0.5 · l_leaf² · jump²`.

  When both sides are unrefined, `L_master = l_leaf = h_e` and both reduce to
  the frozen conforming `0.5 · h_e² · jump²` term. The convention is copied
  from RFC-0002 §3 (`docs/rfcs/0002-nonconforming-error-estimator/README.md:94-128`)
  and must not be "simplified" to one length, which would reintroduce bias.
- Only `jump²` is charged, so reversing the normal changes nothing. Interior
  `Δu_h` is not a separate volume term for this indicator.

## 4. API and validation

```rust
// src/estimator.rs (assembly seam) — one new public function
pub fn poisson_dirichlet_nonconforming_q1<F>(
    mesh: &NonconformingQuadMesh,
    solution: &[f64],
    source: F,
) -> Result<ResidualEstimate>
where
    F: Fn(Point2) -> f64;
```

Private helpers in the same file: leaf-segment walker, edge-parameter lookup
and jump accumulator. Reuse `ResidualEstimate` (`src/estimator.rs:10-17`) with
`cell_indicators` aligned to `mesh.cells` (active order) and
`global_indicator = sqrt(Σ η_K²)`; `mark_bulk` (`src/estimator.rs:405`)
stays unchanged and needs no alias.

Input contract:

- `mesh.validate()?` (`src/nonconforming_quad.rs:316-440`), which already
  rejects center slaves and non-midpoint hanging geometry (`:401-426`).
- `solution.len() == mesh.vertices.len()` and all values finite.
- The solution must be **reconstructed**. For every `mesh.hanging` entry,
  `|u[slave] − ½(u[m0]+u[m1])| ≤ 1e-12 · (1 + max(|u[slave]|, |u[m0]|, |u[m1]|))`.
  Do not silently reconstruct: that would hide a bad solve and interact with
  Dirichlet rules (ADR-0005 §D1).
- Finite checks on source values, gradients, normals, lengths and all
  accumulators; inconsistent interface incidence is `Err`.

No method is added to a grid type; no new module, seam dependency, ID, typed
ID, quadrature table or dependency crate. MSRV 1.70, no `unsafe`, serial.

## 5. Boundary-condition ordering (resolves ADR-0006 open question)

**Decision: one `AffineConstraints` builder, hanging rules first, then Dirichlet
rules on boundary vertices that are not hanging slaves, then a single `close()`
— never `condense()` followed by `with_dirichlet()` on the reduced matrix.**

Rationale: `AffineConstraints` owns the transformation `x = Cy + g`, resolves
hanging chains iteratively and detects cycles (`src/constraints.rs:78-150`).
Applying Dirichlet in the same original index space before `close()` lets
`close()` expand a constrained master chain consistently; `CsrMatrix::with_dirichlet`
operates on an already symmetric assembled matrix (`src/lac.rs:147-198`) and
would eliminate reduced DoFs after the transformation, requiring an original→
reduced index map and offering no chain handling. The frozen P1 adaptive
example already uses the chosen order (`examples/poisson_nonconforming_adaptive.rs:70-94`).
No change to `constraints.rs` or `lac.rs` is needed.

Exact call sequence for the Q1 example:

```text
mesh = transition.mesh()                                  // src/nonconforming_quad.rs:979
(a, b) = transition.assemble_poisson(source)?             // :1187
builder = transition.hanging_constraints()?               // :1024, calls mesh.validate()
for v in mesh.boundary_vertices:                           // mesh field :289
    if mesh.hanging contains v as a slave: return Err(...)  // §5 policy
    builder.add(v.0, exact(mesh.vertices[v.0]), &[])?      // src/constraints.rs:48-68
closed = builder.close()?                                 // src/constraints.rs:78-150
(a_r, b_r) = closed.condense(&a, &b)?                      // src/constraints.rs:195
reduced = conjugate_gradient(&a_r, &b_r, …)?.0
u = closed.reconstruct(&reduced)?                          // src/constraints.rs:171-187
est = poisson_dirichlet_nonconforming_q1(mesh, &u, source)?
```

`NonconformingQuadRefinement` has no `interpolate_boundary` helper; the example
iterates `mesh.boundary_vertices` and samples the exact solution at
`mesh.vertices[v.0]` directly.

**Boundary vertex that is a hanging slave:** library-produced meshes cannot
create this state. `discover_hanging` builds its roots only from edges of active
cells (`src/nonconforming_quad.rs:227-241`); a split exterior master edge is not
an active-cell edge, so exterior midpoints are ordinary boundary vertices and
never slaves. If a caller mutates the public fields so that
`boundary_vertices ∩ {h.vertex} ≠ ∅`, the loop must return `Err` before adding
any Dirichlet rule. Do **not** silently drop the Dirichlet rule: that changes
the boundary-value problem while leaving a plausible solution; do not add a
second rule for the same slave either, because `AffineConstraints::add` rejects
duplicate slaves (`src/constraints.rs:52-54`). This intersection is not
currently a `validate()` invariant, so it is an explicit caller/example guard.

## 6. Adaptive loop

```text
transition = NonconformingQuadRefinement::new(&parent, &[])?   // or a seeded patch
loop ≤ max_cycles:
    solve as in §5 (assembly → constraints → close → condense → CG → reconstruct)
    est = poisson_dirichlet_nonconforming_q1(transition.mesh(), &u, source)?
    marked = mark_bulk(&est.cell_indicators, theta)?
    if marked.is_empty() || est.global_indicator <= tol: break
    transition = transition.refine(&marked)?                  // stale ids discarded
```

Refine-only: `coarsen` requires all four children of a sibling group, no
descendants and no surviving references to removed midpoints/centers
(RFC-0001 §8, `docs/rfcs/0001-multi-level-nonconforming/README.md:197-247`),
which an indicator alone cannot supply. Marked `CellId`s belong to the current
active index space and must be discarded after every structural change
(ADR-0003 §4, `docs/adr/0003-seam-contracts.md:172-180`). The example reports a
coarsen-guard rejection rather than exiting with a failure, as in
`examples/poisson_nonconforming_adaptive.rs:101-151`.

## 7. Validation plan

New file `tests/nonconforming_q1_estimator.rs`; names are illustrative,
assertions are the contract.

| Test | Assertion |
|---|---|
| `q1_estimator_counts_hanging_jump` | Build a one-level hanging Q1 mesh and a reconstructed constraint-satisfying solution. Clone the mesh and clear `edge_splits` and `hanging` to make it interface-blind; `validate()` still succeeds on the clone. Assert `η_aware > 1.01 · η_blind`, both finite and positive. Directly detects the primary silent-under-estimation failure. |
| `q1_estimator_rejects_center_slave_and_unreconstructed_values` | Perturb one fine hanging slave by `0.1` → `Err("solution does not satisfy hanging node constraints")` equivalent; inject a rule with a center vertex as slave (or add it to `hanging`) → `Err` from the estimator's `mesh.validate()` guard. This proves the reconstructed-vector contract and the center guard. |
| `q1_estimator_matches_fine_quadrature_reference_on_affine_mesh` | No conforming Q1 estimator exists to differential-test against, so construct the reference in-test on an affine hanging mesh with `line_degree_5()` and a constant per-edge jump. Assert per-cell and global indicators agree with the new function within `1e-10`; also assert the per-side scaling reduces to `0.5 h_e² jump²` on a fully conforming mesh. |

Prefer crafted, constraint-satisfying vectors over solver output so the
hanging-specific assertions are deterministic. The quality gate also verifies
that `tests/nonconforming_*`, the conforming estimator, `ResidualEstimate`,
`mark_bulk`, all Q1 conforming files and all P0-P2 examples are untouched.

## 8. Risks, alternatives and decision

| Risk / alternative | Assessment |
|---|---|
| No conforming Q1 reference for a differential test | Mitigated by the in-test fine-quadrature reference on an affine mesh (§7); a true independent comparison is out of scope. |
| Constraint row fill on deep unbalanced chains | Inherited from RFC-0001 §13 (`docs/rfcs/0001-multi-level-nonconforming/README.md:294-319`); the estimator only reads `mesh.hanging` and never calls `close()`, so it adds no row-fill risk. |
| Normal-flux sampling on non-affine cells | The normal is constant on straight edges, but the gradient magnitude varies; `line_degree_5()` integrates it, and the result remains an indicator, not a bound. |
| Interface double-count | A key in `edge_splits` with two incident active cells is `Err`; each leaf requires exactly one fine owner; only `jump²` is charged, so normal orientation cannot double-count. |
| Skip interface jumps (as the conforming estimator does) | Rejected: silent under-estimation on the refined patch corrupts Dörfler marking — the exact RFC-0002 §1 failure. |
| Reuse `poisson_dirichlet_nonconforming` on quad data | Rejected: it uses `AffineTriangle` and triangle edge topology; adapting it would change a frozen P1 signature. |
| Method on `NonconformingQuadMesh` | Rejected: grid→assembly dependency violates one-owner-per-seam (`docs/contracts/seams.md:35-43`). |
| In-test algebraic projection instead of a reconstructed vector | Rejected: would hide a bad solve and interfere with Dirichlet rules (ADR-0005 §D1). |

**Trade-offs / impact.** Touches `src/estimator.rs` (one public function plus
private helpers), one adaptive example and one new test file, plus the
decision/index docs. No seam, ID, dependency or quadrature-table change.

**Open questions.** None blocking. The in-test reference tolerance and the
`1e-12` hanging-rule scale are documented conventions; revisit only with
evidence from the planned tests.

## Decision

**Accepted** on 2026-11-22 as the basis for
[ADR-0007](../../adr/0007-nonconforming-error-estimator-q1.md). RFC-0001 through
RFC-0003 and ADR-0004 through ADR-0006 are not reopened; ADR-0003 seams remain
frozen. Implementation is sequenced by a separate plan (plan 004).
