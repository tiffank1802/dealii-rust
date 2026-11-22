---
id: ADR-0008
status: accepted
created: 2026-11-22
decided: 2026-11-22
supersedes: []
superseded_by: null
rfc: RFC-0005
ai-usage: ai-assisted
tags: [adaptivity, refinement, nonconforming, hanging-nodes, tetrahedron, tetra, 3d, p1]
---

# ADR-0008: Tetrahedral P1 nonconforming topology and hanging-node constraints

**Status:** Accepted
**Date:** 2026-11-22
**Deciders:** project maintainers

## Context

The roadmap's third priority generalises nonconforming topology and constraints
to further cell types (`docs/RAPPORT_AVANCEMENT.md:55-60`). RFC-0001 / ADR-0004
delivered multi-level nonconforming P1 triangles with `NonconformingMesh` as the
single source of truth; RFC-0002 / ADR-0005 added a residual indicator on that
mesh; RFC-0003 / ADR-0006 and RFC-0004 / ADR-0007 delivered the Q1 quadrilateral
topology and indicator. 3D tetrahedra are the remaining part of that priority.
The earlier RFCs list tetrahedra and 3D as OUT of *their own* scope
(`docs/rfcs/0001-multi-level-nonconforming/README.md:281-292`,
`docs/rfcs/0002-nonconforming-error-estimator/README.md:66-78`,
`docs/rfcs/0003-q1-nonconforming-topology/README.md:82-91`,
`docs/rfcs/0004-nonconforming-error-estimator-q1/README.md:77-81`); a new
decision is the established way to extend coverage, not an amendment.

The conforming 3D stack is mature: `TetMesh` and `AffineTet`
(`src/tetra.rs:29-43,324-334,355-547`), one conforming eight-child red
refinement with a canonical sorted face key and exact P1 prolongation
(`src/tetra_refinement.rs:16-19,21-38,45-154,191-210`), diffusion-reaction
assembly (`src/elliptic_tetra.rs:79-146,148-194`) and degree-five tetrahedral
quadrature (`src/quadrature.rs:102-140`). What is missing is local refinement,
hanging nodes, multi-level midpoint reuse, explicit face-split provenance and
selective coarsening for tetrahedral cells.

Constraints: ADR-0001 P0-P2 parity is frozen; ADR-0003 §3–§4 require additive
changes and index-based, level-scoped IDs; `docs/contracts/seams.md:8-21,35-43`
assigns meshes to `grid`, constraints to `dofs` and assembly to `assembly`.
MSRV 1.70, no `unsafe`, no new dependencies, serial, English repository text.

## Decision

Accept [RFC-0005](../rfcs/0005-tetra-nonconforming-topology/README.md) with four
sub-decisions. The tetrahedral residual estimator is explicitly **not** decided
here; it is reserved for RFC-0006 / ADR-0009.

### D1 — Parallel tetra mesh, not a generic or adapted 2D mesh

Add `NonconformingTetraMesh`, `TetraHangingNode`,
`NonconformingTetraRefinement` and `NonconformingTetraRefinementHistory` in a
new private module `src/nonconforming_tetra.rs`, re-exported from `grid`. Cells
are `[VertexId; 4]` and boundary faces are `[VertexId; 3]`; the active-only
model, canonical `edge_splits` key map, `edge_midpoint_parents`, level-scoped
`parent_cells` provenance, boundary provenance, iterative interface walk,
empty-marking rejection and history shape mirror RFC-0001 §1–§11
(`src/nonconforming_refinement.rs:104-133,1100-1178`). A sibling group is
exactly eight children, all-or-nothing; partial groups and surviving references
to removed midpoints are `Err`.

No `TetMesh` view over a nonconforming cell list is provided. `TetMesh::new`
infers boundary faces as faces with a single incidence (`src/tetra.rs:410-414`),
so a hanging coarse face would be misreported as an exterior face. Reuse
`tetra::BoundaryFaceGeometry` (`src/tetra.rs:329-334,524-546`) directly instead.
`DofHandler::from_vertex_count` remains the sole DoF seam (`src/dofs.rs:51-60`);
`dofs.rs` is unchanged.

### D2 — No interior or face-interior node: two-master rules only

Eight-child red refinement creates six new vertices per tetra, all edge
midpoints (`src/tetra_refinement.rs:74-79`). The octahedron's diagonal joins two
opposite *existing* edge midpoints (`:80-102`) and the four central children
use only those midpoint vertices (`:103-112`). Sub-faces are built from the
three edge midpoints (`:134`); there is no face-centroid vertex and no vertex in
the interior of the refined patch. Therefore every new vertex is a boundary
trace of the parent P1 polynomial and `TetraHangingNode` has exactly one shape,
`masters: [VertexId; 2]`. There is no `Face` variant and no 3-master rule, even
though `AffineConstraints::add` permits arbitrary master counts
(`src/constraints.rs:44-68`). The Q1 center-slave failure
(`docs/adr/0006-q1-nonconforming-topology.md:70-86`) cannot occur because there
is no free interior DoF to protect; the guard is structural, not a validation
set.

For an affine tetra the P1 shape functions are barycentric and a tetra face is
always a flat triangle, so `u_m = ½(u_a+u_b)` is exact with no shape restriction
beyond `AffineTet::new` (`src/tetra.rs:43`) — there is no bilinear `ξη` cross
term as in Q1 (`src/quad.rs:98-102`). Chained quarter points are exact composed
averages (`0.75u_a + 0.25u_b`), resolved iteratively by `AffineConstraints::close`
(`src/constraints.rs:78-150`). The octahedron diagonal choice does not affect
face splitting (`src/tetra_refinement.rs:25-26`), so constraints stay consistent
between neighbours that pick different diagonals.

### D3 — Explicit `face_splits` with bidirectional public-field validation

`face_splits: BTreeSet<[VertexId; 3]>` stores canonical sorted face keys of
faces adjacent to a refined tetra. It is **not** derivable from `edge_splits`:
three edge-neighbours may refine without any face-neighbour refining, leaving
the face unsplit. Deducing the split face from three split edges would
misclassify that interface. The valid direction is one-way — every face in
`face_splits` must have all three canonical edge keys in `edge_splits`, because
refining a tetra splits all three edges of each of its faces.

Because the mesh fields are public, `validate()` checks every cross-field
invariant in both directions (split maps ↔ inverse parent map ↔ hanging
slaves), requires each slave to be a true affine midpoint present in
`edge_splits`, and requires every active cell to pass `AffineTet::new`.
`hanging_constraints()` re-runs `validate()` so a mutated mesh cannot bypass the
guard. This closes the hole found in the Q1 plan review, where a hand-built mesh
with populated split maps and an empty `hanging` list could pass validation
while producing a finite wrong answer. Interface incidence is deliberately not
decided here: it belongs to the estimator (RFC-0006).

### D4 — No 2:1 neighbour balancing

RFC-0001 §5 allows unbalanced refinement
(`docs/rfcs/0001-multi-level-nonconforming/README.md:165-171`; ADR-0004
`:60-61`). Flat tetra faces keep chained midpoint rules exact and
`AffineConstraints::close` expands chains iteratively without recursion, so
neighbour-splitting expansion would add state without correctness benefit.
Document the constraint-row-fill risk (RFC-0001 §13, `:294-319`) instead.

## Options considered

- **A. Parallel `NonconformingTetraMesh` (chosen).** Native four-vertex cells
  and triangular boundary faces, frozen P1/Q1 paths untouched; cost is
  duplicated topology scaffolding across three meshes.
- **B. Reuse `NonconformingMesh` behind a wrapper.** Rejected: cells are
  hardcoded `[VertexId; 3]` (`src/nonconforming_refinement.rs:109`), forcing
  fake triangle cells or two sources of truth.
- **C. Reuse `NonconformingQuadMesh` behind a wrapper.** Rejected: cells are
  hardcoded `[VertexId; 4]` (`src/nonconforming_quad.rs:275`) and there is no
  face representation at all.
- **D. Genericise meshes over cell arity.** Rejected: changes frozen P1/Q1
  types and violates additive-only ADR-0003 §3.
- **E. Face-centroid node with a 3-master constraint.** Rejected: eight-child
  red refinement creates no such node; adding one increases topology and
  validation state for no representational benefit. `u_m = ⅓(u_a+u_b+u_c)`
  would be exact for P1, but there is nothing to apply it to.
- **F. Derive `face_splits` from edge splits.** Rejected: three split edges do
  not imply a split face; silently misclassifies interfaces.
- **G. Enforce 2:1 neighbour balancing.** Rejected: contradicts RFC-0001 §5,
  needs neighbour-expansion state and buys no correctness for flat faces.
- **H. Expose a `TetMesh` view of the active cells.** Rejected:
  `TetMesh::new` would infer false exterior faces
  (`src/tetra.rs:410-414`).

## Rationale

Option A is the smallest change that keeps the frozen triangle and quad paths
untouched while giving tetra cells a single source of truth. D2 follows from the
geometry of the adopted refinement rather than from an assumption: the
octahedron diagonal reuses existing edge midpoints, so the entire new vertex
set lies on parent edges and the two-master average is exact with no extra
constraint type, shape restriction or geometric search. D3 is forced by a real
3D distinction absent from 2D — split edges do not determine split faces — and
by the public-field validation hole already observed once in this codebase. D4
inherits the project's established unbalanced-refinement policy. Cost: one new
module, two additive re-export lines, one test file and one solve example.

## Consequences

### Positive

- Local tetrahedral refinement, multi-level reuse, selective coarsening and a
  constrained P1 solve become available without touching P0-P2 or conforming Q1
  numerical paths.
- The absence of an interior node is structural: no center-slave guard set is
  needed and the two-master rule shape is fixed by the type.
- Bidirectional validation converts the hand-built-mesh silent-wrong case into
  `Err`; non-midpoint hanging geometry is rejected.
- No new typed IDs, persistent IDs, seam dependency, dependency crate or
  quadrature table; ADR-0002 provenance is preserved.

### Negative

- Topology scaffolding is duplicated a third time; the three meshes must be
  kept behaviourally aligned by review, not by a shared abstraction.
- Callers remain responsible for input mesh conformity and nonoverlap; the
  validator checks structural invariants and affine-midpoint geometry, not
  global geometry.
- Unbalanced chains can widen constraint rows; documented risk inherited from
  RFC-0001 §13.

### Risks

- Eight-child bookkeeping: mitigated by reusing the proven
  `src/tetra_refinement.rs:80-112` child construction and by all-or-nothing
  sibling groups with explicit diagonal provenance.
- Explicit `face_splits` omitted or derived: mitigated by the one-directional
  invariant and `tetra_split_maps_are_reciprocal_and_face_split_needs_three_edges`.
- No convergent nonconforming tetra reference and no conforming tetra estimator
  exist to differential-test the solve or a future indicator
  (`src/estimator.rs` covers P1 triangles and Q1 quads only); the residual
  indicator is deferred to RFC-0006 with an in-test reference.
- Boundary vertex used as a hanging slave: reachable in a **library-built 3D
  mesh**, not only through caller mutation. A tetra edge on the physical domain
  boundary can stay active in an unrefined neighbour; refining one side makes
  its midpoint both a boundary vertex and a hanging slave. The step-8 example
  therefore marks interior cells only
  (`examples/poisson_tetra_nonconforming_adaptive.rs:14-19`), and
  `tests/nonconforming_tetra.rs` test 8
  (`tetra_solve_example_rejects_boundary_hanging_slave`, `:981-1025`) refines a
  corner of `TetMesh::unit_cube(2)` and asserts `Err` before any Dirichlet rule
  in both the implicit and explicitly injected cases. The ADR-0007 D3 guard
  (`docs/adr/0007-nonconforming-error-estimator-q1.md:99-124`) is mandatory; the
  case must not be treated as impossible.
- Plan 006's face-level estimator needs area and outward normal for split root
  faces and their four leaf sub-faces. `tetra::BoundaryFaceGeometry`
  (`src/tetra.rs:329-334`) has no public constructor method; the derivation
  lives only in `TetMesh::boundary_face_geometry` (`src/tetra.rs:524-546`),
  which requires a conforming `TetMesh` and a `BoundaryFaceId` that split
  sub-faces do not have (D1). Plan 006 may therefore need a small public helper
  or accepted duplication of the cross-product/area computation. Open
  consideration for RFC-0006, not a decision of this ADR.

## Open question for RFC-0006 — resolved by RFC-0006 / ADR-0009

RFC-0006 / ADR-0009 must decide the tetrahedral residual indicator without
changing this decision:

- Whether the normal-flux jump is constant on a flat P1 face and therefore
  admits a closed-form term, or still requires face quadrature. Unlike the Q1
  case (`docs/adr/0007-nonconforming-error-estimator-q1.md:31-33,82-83`), the P1
  gradient per cell and the face normal are both constant; the volume term
  still resamples the source with `tetra_degree_5()`. Resolved by RFC-0006 / ADR-0009.
- The per-side scaling of a two-sided face jump, expressed with face areas
  rather than edge lengths (the 3D analog of
  `docs/adr/0007-nonconforming-error-estimator-q1.md:92-96`). Resolved by RFC-0006 / ADR-0009.
- The exact incidence guards that pair a split root face with its four leaf
  sub-faces: a conforming "exactly two incident cells" predicate would skip
  every hanging interface, repeating the RFC-0002 §1 failure
  (`docs/rfcs/0002-nonconforming-error-estimator/README.md:43-54`) with four
  sub-faces instead of two sub-edges. Inconsistent incidence must be `Err`,
  never a plausible number. Resolved by RFC-0006 / ADR-0009.
- Which quadrature reference exercises a varying source, so that a constant
  field cannot reduce the test to a weight sum and pass vacuously. Resolved by RFC-0006 / ADR-0009.
- How an indicator-driven loop handles boundary-adjacent marks. An estimator
  will flag cells near the domain boundary, but the current step-8 solve marks
  interior cells only and rejects the boundary-slave intersection described in
  the Risks section before adding any Dirichlet rule. RFC-0006 must choose
  between (a) relaxing the guard to skip Dirichlet on boundary slaves whose
  chains terminate in Dirichlet masters, and (b) requiring interior-only
  marking in the adaptive loop. This ADR does not decide between them. Resolved by RFC-0006 / ADR-0009.

This ADR deliberately leaves all five open; all five are resolved by RFC-0006 / ADR-0009.

## Scope

**IN:** additive `src/nonconforming_tetra.rs` with `NonconformingTetraMesh`,
`TetraHangingNode`, `NonconformingTetraRefinement` and
`NonconformingTetraRefinementHistory`; two-master edge constraints, explicit
`face_splits`, P1 prolongation, direct volume assembly, count-only DoF seam;
one additive test file including manufactured-solution convergence with L² by
direct tetra quadrature, and one solve example.

**OUT:** the tetrahedral residual estimator (RFC-0006 / ADR-0009, plan 006),
curved or higher-order geometry, face-centroid / 3-master nodes, mixed cell
types, 2:1 balancing, hexahedra/wedges/prisms, `hp`, MPI, coarsening-error
estimators, variable coefficients, Neumann residuals, Gmsh 3D import,
persistent IDs, ADR-0003 seam rework, and changes to RFC-0001 through RFC-0004
or ADR-0004 through ADR-0007.

## References

- [RFC-0005: Tetrahedral P1 nonconforming topology and constrained solve](../rfcs/0005-tetra-nonconforming-topology/README.md)
- [RFC-0001: Multi-level non-conforming refinement](../rfcs/0001-multi-level-nonconforming/README.md) /
  [ADR-0004](0004-multi-level-nonconforming.md)
- [RFC-0002: Residual estimator for nonconforming P1 triangles](../rfcs/0002-nonconforming-error-estimator/README.md) /
  [ADR-0005](0005-nonconforming-error-estimator.md)
- [RFC-0003: Q1 nonconforming topology and constrained solve](../rfcs/0003-q1-nonconforming-topology/README.md) /
  [ADR-0006](0006-q1-nonconforming-topology.md)
- [RFC-0004: Residual error indicator for nonconforming Q1 quadrilaterals](../rfcs/0004-nonconforming-error-estimator-q1/README.md) /
  [ADR-0007](0007-nonconforming-error-estimator-q1.md)
- [ADR-0003: Seam contracts](0003-seam-contracts.md) — §3 additive, §4 index-based IDs
- [ADR-0001: Parity scope](0001-parity-scope.md), [ADR-0002: Licensing and provenance](0002-licensing-provenance.md)
- [Seam contracts](../contracts/seams.md) — grid owns meshes, `dofs` owns constraints, `assembly` owns integration
