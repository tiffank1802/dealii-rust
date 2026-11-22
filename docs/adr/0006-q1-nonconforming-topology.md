---
id: ADR-0006
status: accepted
created: 2026-11-22
decided: 2026-11-22
supersedes: []
superseded_by: null
rfc: RFC-0003
ai-usage: ai-assisted
tags: [adaptivity, refinement, nonconforming, hanging-nodes, quadrilateral, q1]
---

# ADR-0006: Q1 nonconforming topology and hanging-node constraints

**Status:** Accepted
**Date:** 2026-11-22
**Deciders:** project maintainers

## Context

The roadmap's third priority generalises nonconforming topology and constraints
to further cell types (`docs/RAPPORT_AVANCEMENT.md:55-60`). RFC-0001 /
ADR-0004 delivered multi-level nonconforming P1 triangles with `NonconformingMesh`
as the single source of truth, and RFC-0002 / ADR-0005 added a residual
indicator on that mesh. Both explicitly exclude quads: RFC-0001 §12 sets
"Triangles only; quads/tetra adaptivity deferred"
(`docs/rfcs/0001-multi-level-nonconforming/README.md:281-292`) and RFC-0002 §2
lists quads as OUT (`docs/rfcs/0002-nonconforming-error-estimator/README.md:66-78`).

The conforming Q1 stack already exists and is well tested: the validated
bilinear map (`src/quad.rs:18-22,49-77`), uniform red refinement with exact Q1
prolongation (`src/quad_refinement.rs:1-30,142-166`,
`tests/quad_refinement.rs:92-143,145-161`), diffusion-reaction assembly
(`src/elliptic_quad.rs:24-80,92-126`) and degree-five square quadrature
(`src/quadrature.rs:82`). What is missing is local refinement, hanging nodes,
multi-level reuse and selective coarsening for Q1 cells.

Constraints: ADR-0001 P0-P2 parity is frozen; ADR-0003 §3–§4 require additive
changes and index-based, level-scoped IDs; `docs/contracts/seams.md:8-21,35-43`
assigns meshes to `grid`, constraints to `dofs` and assembly to `assembly`.
MSRV 1.70, no `unsafe`, no new dependencies.

## Decision

Accept [RFC-0003](../rfcs/0003-q1-nonconforming-topology/README.md) with three
sub-decisions.

### D1 — Parallel quad mesh, not a generic or adapted triangle mesh

Add `NonconformingQuadMesh`, `QuadHangingNode`,
`NonconformingQuadRefinement` and `NonconformingQuadRefinementHistory` in a new
private module `src/nonconforming_quad.rs`, re-exported from `grid`. Cells are
`[VertexId; 4]`; the active-only model, canonical `edge_splits` key map,
`midpoint_parents`, level-scoped `parent_cells` provenance, boundary handling,
iterative interface walk, empty-marking rejection and history shape mirror
RFC-0001 §1–§11 (`src/nonconforming_refinement.rs:104-133,1105-1175`).

Four edge midpoints per refined quad live in `edge_splits`; one interior center
vertex per refined quad is private transition provenance (`introduced_centers`)
for coarsening plus a private mesh-level `center_vertices` set for validation.
A sibling group is exactly four children, all-or-nothing; partial groups and
surviving references to removed midpoints or centers are `Err`.

**No 2:1 neighbour balancing.** RFC-0001 §5 allows unbalanced refinement
(`docs/rfcs/0001-multi-level-nonconforming/README.md:165-171`); straight Q1
edges keep chained midpoint rules exact, so neighbour expansion would add state
without correctness benefit. `DofHandler::from_vertex_count` remains the DoF
seam (`src/dofs.rs:51-60`); `dofs.rs` is unchanged.

### D2 — Center node is never a constraint slave

The center of a red-refined quad is an ordinary interior DoF shared by all four
children (`src/quad_refinement.rs:81-86`). Since `N_i(½,½) = ¼`
(`src/quad.rs:18-22`), a 4-master average rule is exact interpolation of the
parent bilinear polynomial; imposing it collapses the refined patch back to
the parent space. The solve returns finite, plausible numbers while refinement
becomes useless — the primary silent-wrong outcome.

`NonconformingQuadMesh::validate()` and
`NonconformingQuadRefinement::hanging_constraints()` both return `Err` for any
rule whose slave is in `center_vertices`. There is no `QuadHangingNode::Center`
variant and no 4-master rule, even though `AffineConstraints::add` permits
arbitrary master counts (`src/constraints.rs:44-68`). Secondary guards: a
hanging node that is not the affine midpoint of its masters is `Err`; an
interface leaf without exactly one fine owner is `Err` when the estimator
arrives (mirroring `src/estimator.rs:188-192`).

### D3 — Two-master midpoint constraint, exact for all in-scope geometry

With `F(ξ,η) = a + ξ(b−a) + η[(d−a) + ξ((c−d)−(b−a))]` (`src/quad.rs:98-102`),
the `ξη` term vanishes on every edge, so each edge is a straight, affinely
parameterised segment. The Q1 trace along it is affine in arclength, hence
`u_m = ½(u_a + u_b)` is exact on axis-aligned rectangles, parallelograms and
general bilinear/trapezoid quads; quarter points are exact as chained averages
(`0.75u_a + 0.25u_b`). No restriction beyond the existing convex/nondegenerate
check (`src/quad.rs:49-77`). Curved geometry would require a reference
parameter `ξ* ≠ ½`, but it is unrepresentable with four stored vertices
(`src/quad.rs:127-136`, `src/gmsh22.rs:1,21`): reject non-affine-midpoint input
rather than generalise the constraint.

## Options considered

- **A. Parallel `NonconformingQuadMesh` (chosen).** Native four-vertex cells,
  frozen P1 paths untouched; cost is duplicated topology scaffolding.
- **B. Reuse `NonconformingMesh` behind a wrapper.** Rejected: cells are
  hardcoded `[VertexId; 3]` (`src/nonconforming_refinement.rs:109`), so the
  wrapper must fake triangle cells or keep two sources of truth.
- **C. Genericise meshes over cell arity.** Rejected: changes frozen P1 types
  and violates additive-only ADR-0003 §3.
- **D. 4-master center constraint.** Rejected as the primary failure mode:
  silently removes the benefit of refinement.
- **E. Enforce 2:1 neighbour balancing.** Rejected: contradicts RFC-0001 §5,
  needs neighbour-expansion state and buys no correctness for straight edges.
- **F. Curved/parametric geometry support.** Rejected as premature: requires
  geometry beyond four vertices and inverse-parameter constraints.

## Rationale

Option A is the smallest change that keeps `NonconformingMesh` and all P0-P2
paths untouched while giving Q1 cells a single source of truth. D2 preserves
the meaning of local refinement: the center is the only new DoF that actually
enriches the space once edge midpoints are constrained, so protecting it is a
correctness requirement, not a stylistic preference. D3 follows from the
bilinear map rather than from an assumption: because the cross term vanishes on
edges, the triangle-style two-master rule transfers unchanged, and no new
constraint type, shape restriction or geometric search is needed. The cost —
one new module, two additive re-export lines, one test file — is proportionate
to the risk.

## Consequences

### Positive

- Local Q1 refinement, multi-level reuse, selective coarsening and a
  constrained solve become available without touching P0-P2 numerical paths.
- The silent center-node collapse is converted into `Err` plus two dedicated
  tests; the non-midpoint geometry failure is likewise rejected.
- No new typed IDs, persistent IDs, seam dependency, dependency crate or
  quadrature table; ADR-0002 provenance is preserved.

### Negative

- Topology scaffolding is duplicated from the P1 seam; the two meshes must be
  kept behaviourally aligned by review, not by a shared abstraction.
- Callers must pass reconstructed solutions and remain responsible for input
  mesh conformity and nonoverlap (the validator checks structural invariants
  and affine-midpoint geometry, not global geometry).
- Unbalanced chains can widen constraint rows; documented risk inherited from
  RFC-0001 §13 (`docs/rfcs/0001-multi-level-nonconforming/README.md:294-319`).

### Risks

- Center-slave rule: mitigated by the private `center_vertices` set, checks in
  both `validate()` and `hanging_constraints()`, and
  `q1_center_node_never_becomes_constraint_slave` plus
  `q1_center_value_may_differ_from_corner_mean`.
- Non-midpoint hanging geometry: mitigated by affine-midpoint validation and
  `q1_rejects_non_midpoint_hanging_geometry`.
- There is no conforming Q1 estimator to differential-test against
  (`src/estimator.rs:1,30`); this decision therefore defers the estimator to
  RFC-0004 / ADR-0007 with an in-test fine-quadrature reference.
- Open question for RFC-0004: specify the boundary-condition ordering
  (close → Dirichlet on free DoFs versus condense → `with_dirichlet`) and the
  policy for a boundary vertex that is a hanging slave when the Q1
  estimator/adaptive loop is designed. This ADR deliberately leaves both open.

## Scope

**IN:** additive `src/nonconforming_quad.rs` with `NonconformingQuadMesh`,
`QuadHangingNode`, `NonconformingQuadRefinement`,
`NonconformingQuadRefinementHistory`; two-master edge constraints, Q1
prolongation, direct volume assembly, count-only DoF seam; one additive test
file with eight contract tests including manufactured-solution convergence on a
distorted mesh.

**OUT:** Q1 residual estimator (RFC-0004 / ADR-0007, plan 004), mixed
triangle/quad meshes, tetrahedra and 3D, curved/higher-order geometry, Neumann
terms, 2:1 balancing, Gmsh quad import, MPI/distributed execution, `hp`, new
quadrature, persistent IDs, ADR-0003 seam rework, and changes to RFC-0001,
RFC-0002, ADR-0004 or ADR-0005.

## References

- [RFC-0003: Q1 nonconforming topology and constrained solve](../rfcs/0003-q1-nonconforming-topology/README.md)
- [RFC-0001: Multi-level non-conforming refinement](../rfcs/0001-multi-level-nonconforming/README.md) /
  [ADR-0004](0004-multi-level-nonconforming.md)
- [RFC-0002: Residual estimator for nonconforming P1 triangles](../rfcs/0002-nonconforming-error-estimator/README.md) /
  [ADR-0005](0005-nonconforming-error-estimator.md)
- [ADR-0003: Seam contracts](0003-seam-contracts.md) — §3 additive, §4 index-based IDs
- [ADR-0001: Parity scope](0001-parity-scope.md), [ADR-0002: Licensing and provenance](0002-licensing-provenance.md)
- [Seam contracts](../contracts/seams.md) — grid owns meshes, `dofs` owns constraints, `assembly` owns integration
