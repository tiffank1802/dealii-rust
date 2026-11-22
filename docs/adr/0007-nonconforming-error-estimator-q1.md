---
id: ADR-0007
status: accepted
created: 2026-11-22
decided: 2026-11-22
supersedes: []
superseded_by: null
rfc: RFC-0004
ai-usage: ai-assisted
tags: [adaptivity, error-estimator, nonconforming, hanging-nodes, quadrilateral, q1, poisson]
---

# ADR-0007: Residual error indicator for nonconforming Q1 quadrilaterals

**Status:** Accepted
**Date:** 2026-11-22
**Deciders:** project maintainers

## Context

RFC-0003 / ADR-0006 (commit `e791b73`) delivered Q1 nonconforming topology,
edge-midpoint constraints and a constrained solve, but deliberately deferred the
error indicator. RFC-0001 / ADR-0004 and RFC-0002 / ADR-0005 cover only P1
triangles; RFC-0002 §2 lists quads as OUT
(`docs/rfcs/0002-nonconforming-error-estimator/README.md:66-78`).

No conforming Q1 estimator exists in `src/estimator.rs`: `poisson_dirichlet`
takes `&Mesh2` and is explicitly P1-only (`src/estimator.rs:1,30`). Its
two-sided edge incidence would silently skip every hanging interface jump
(`src/estimator.rs:39,77-89`; RFC-0002 §1), under-marking the adapted patch.
Q1 adds a real difference: the bilinear Jacobian varies
(`src/quad.rs:31-34,103-115`), so edge flux must be integrated, while the edge
normal is constant because bilinear Q1 edges are straight (RFC-0003 §5).
ADR-0006 §Risks left two questions open — BC ordering and the policy for a
boundary vertex that is a hanging slave (`docs/adr/0006-q1-nonconforming-topology.md:162-165`);
this decision closes both.

Constraints: ADR-0001 P0-P2 parity is frozen; ADR-0003 §3–§4 require additive
changes and index-based IDs; `docs/contracts/seams.md:32,35-43` assigns error
estimation to `assembly` with one owner per seam. MSRV 1.70, no `unsafe`, no new
dependencies.

## Decision

Accept [RFC-0004](../rfcs/0004-nonconforming-error-estimator-q1/README.md) with
three sub-decisions.

### D1 — One additive function in the assembly seam

```rust
pub fn poisson_dirichlet_nonconforming_q1<F>(
    mesh: &NonconformingQuadMesh,
    solution: &[f64],
    source: F,
) -> Result<ResidualEstimate>
where
    F: Fn(Point2) -> f64;
```

Reuse `ResidualEstimate` (`src/estimator.rs:10-17`) and `mark_bulk` unchanged;
per-cell indicators align with `mesh.cells` (active order). Call
`mesh.validate()?` (`src/nonconforming_quad.rs:316-440`, which already rejects
center slaves and non-midpoint geometry at `:401-426`), require
`solution.len() == mesh.vertices.len()` with finite values, and require the
**reconstructed** vector: each hanging rule satisfied within
`1e-12 · (1 + max(|u_slave|, |u_m0|, |u_m1|))`. Never reconstruct internally —
that would hide a bad solve and interfere with Dirichlet rules (ADR-0005 §D1).
All sampled values, gradients, lengths and accumulators must be finite. No new
module, seam dependency, ID, typed ID, quadrature table or method on a grid type.

### D2 — Two-sided leaf walk with Q1 quadrature and per-side charging

```
η_K² = h_K² ∫_K f² + ½ Σ_e h_e ∫_e [∂ₙu]²
```

Volume: `square_degree_5()` (`src/quadrature.rs:80-93`) with the `BilinearMap`
Jacobian (`src/quad.rs:91-124`) and `h_K` = longest physical edge
(`src/estimator.rs:55,75`). Edge: constant unit normal from the straight edge
tangent (`src/estimator.rs:84-89`), flux integrated with `line_degree_5()`
(`src/quadrature.rs:54-78`) because the Q1 gradient magnitude varies on
non-affine cells; on affine cells the jump is constant and the rule collapses
to closed form.

Incidence policy follows RFC-0002 §3 (`docs/rfcs/0002-nonconforming-error-estimator/README.md:94-128`):
a key in `edge_splits` with two incident active cells is `Err`; with one, it is
a coarse root whose sub-edges are walked iteratively with a visited set (as in
`interface_leaves`, `src/estimator.rs:113-141`, and `collect_subedges`,
`src/nonconforming_quad.rs:181-215`). Each leaf needs exactly one fine owner —
zero or two is `Err`, never a silent skip. Split exterior half-edges cannot be
roots because their master key is not an active-cell edge
(`src/nonconforming_quad.rs:227-241`). Per leaf with
`jump = (∇u_coarse − ∇u_fine)·n`, coarse receives
`0.5 · L_master · l_leaf · jump²`, fine receives
`0.5 · l_leaf² · jump²`; when both sides are unrefined these reduce to
`0.5 · h_e² · jump²`. Only `jump²` is charged, so orientation cannot
double-count.

### D3 — BC ordering: one builder, hanging then Dirichlet, one `close()`

The Q1 adaptive loop builds **one** `AffineConstraints` from
`NonconformingQuadRefinement::hanging_constraints()`
(`src/nonconforming_quad.rs:1024`), then adds Dirichlet fixed-value rules for
boundary vertices to that same builder
(`builder.add(v.0, exact(p), &[])?`, `src/constraints.rs:48-68`), then calls a
single `close()` (`src/constraints.rs:78-150`), `condense()`
(`src/constraints.rs:195`), CG, and `reconstruct()` (`src/constraints.rs:171-187`).
This resolves the ADR-0006 open question: **`condense()` followed by
`CsrMatrix::with_dirichlet()` on the reduced matrix is rejected.** `with_dirichlet`
eliminates symmetric rows/columns of an assembled matrix (`src/lac.rs:147-198`)
and offers no hanging-chain expansion; it would need an original→reduced index
map after condensation. The chosen order matches the frozen P1 adaptive example
(`examples/poisson_nonconforming_adaptive.rs:70-94`). No change to
`constraints.rs` or `lac.rs`.

A library-produced mesh cannot have a boundary vertex as a hanging slave:
`discover_hanging` roots only over active-cell edges
(`src/nonconforming_quad.rs:227-241`), so split exterior master edges never
produce rules. If caller mutation creates
`boundary_vertices ∩ {h.vertex} ≠ ∅`, the example returns `Err` before adding
Dirichlet rules. Do not drop the Dirichlet rule silently (that changes the
problem) and do not add a second rule for the same slave (`AffineConstraints::add`
rejects duplicate slaves, `src/constraints.rs:52-54`). This intersection is not
currently a `validate()` invariant, so it is an explicit caller/example guard.

## Options considered

- **A. Two-sided leaf walk with Q1 quadrature (chosen).** Counts the real
  interface jump, handles unbalanced chains, stays inside existing seams.
- **B. Skip interface jumps.** Rejected: silent under-estimation on the refined
  patch corrupts Dörfler marking — the RFC-0002 §1 failure repeated.
- **C. Reuse the triangle estimator on quad data.** Rejected: `AffineTriangle`
  and triangle topology; would change a frozen P1 signature.
- **D. Method on `NonconformingQuadMesh`.** Rejected: grid→assembly dependency
  violates one-owner-per-seam.
- **E. In-test or in-function algebraic projection of the solution.** Rejected:
  hides bad solves and interferes with Dirichlet rules.
- **F. `condense()` then `with_dirichlet()` on the reduced matrix.** Rejected by
  D3: no chain handling, needs a reduced-index map, diverges from the frozen
  example.

## Rationale

Option A is the only choice that preserves the meaning of the Dörfler marker:
marking depends on *relative* cell indicators, so dropping interface terms
systematically biases refinement away from the adapted region. Pairing through
`edge_splits` reuses the single source of truth already used by
`discover_hanging` and needs no new ID or geometric search. The per-side `h_e`
scaling is the direct generalisation of `½ h_e ∫_e jump²` when the two sides
have different resolution. D3 keeps boundary conditions in the algebraic space
that already understands hanging chains, so one `close()` validates the whole
system. Cost: one function, private helpers, one example and three tests —
proportionate to the correctness risk.

## Consequences

### Positive

- Interface jumps are counted for Q1; marking acts on the refined patch.
- No P0-P2 numerical behaviour changes; `ResidualEstimate` and `mark_bulk` stay
  frozen and shared.
- The ADR-0006 open questions are closed with an explicit, testable policy.
- No seam, ID, dependency or quadrature-table change; ADR-0002 provenance is
  preserved by deriving the formula locally.

### Negative

- The source closure must be supplied again; the assembled load holds
  `∫f φᵢ`, not `∫f²` (`src/nonconforming_refinement.rs:1018-1044`).
- Callers must pass a reconstructed solution; the tolerance check converts a
  bad solve into `Err`.
- There is no conforming Q1 estimator for an independent differential test, so
  the reference is built in-test on an affine mesh.
- Scope stays narrow: homogeneous Dirichlet, scalar unit diffusion, straight Q1
  geometry, indicator only.

### Risks

- Silent under-estimation: mandatory one-fine-owner incidence, `Err` on
  mismatch, and `q1_estimator_counts_hanging_jump`.
- Unreconstructed or center-slave vectors: explicit guards and
  `q1_estimator_rejects_center_slave_and_unreconstructed_values`.
- Normal-flux sampling on non-affine cells: integrated with `line_degree_5()`;
  documented as an indicator approximation, not a bound.
- Constraint row fill: unchanged by this decision; the estimator only reads
  `mesh.hanging`.

## Scope

**IN:** additive `estimator::poisson_dirichlet_nonconforming_q1`; two-sided leaf
walk; Q1 volume and edge quadrature; per-side `h_e` charging; reconstructed
vector and mesh validation; BC-ordering and boundary-slave policy; one adaptive
example; `tests/nonconforming_q1_estimator.rs` with three contract tests.

**OUT:** curved/higher-order geometry, mixed triangle/quad meshes, 3D/tetra,
2:1 balancing, variable coefficients, Neumann residuals, certified bounds,
recovery/goal-oriented estimators, new quadrature, persistent IDs, MPI, seam
rework, and changes to RFC-0001 through RFC-0003 or ADR-0004 through ADR-0006.

## References

- [RFC-0004: Residual error indicator for nonconforming Q1 quadrilaterals](../rfcs/0004-nonconforming-error-estimator-q1/README.md)
- [RFC-0003: Q1 nonconforming topology and constrained solve](../rfcs/0003-q1-nonconforming-topology/README.md) /
  [ADR-0006](0006-q1-nonconforming-topology.md) — open question resolved in D3
- [RFC-0002: Residual estimator for nonconforming P1 triangles](../rfcs/0002-nonconforming-error-estimator/README.md) /
  [ADR-0005](0005-nonconforming-error-estimator.md)
- [RFC-0001: Multi-level non-conforming refinement](../rfcs/0001-multi-level-nonconforming/README.md) /
  [ADR-0004](0004-multi-level-nonconforming.md)
- [ADR-0003: Seam contracts](0003-seam-contracts.md) — §3 additive, §4 index-based IDs
- [ADR-0001: Parity scope](0001-parity-scope.md), [ADR-0002: Licensing and provenance](0002-licensing-provenance.md)
- [Seam contracts](../contracts/seams.md) — assembly owns error estimation
