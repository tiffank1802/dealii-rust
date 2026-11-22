---
id: ADR-0010
status: accepted
created: 2026-11-22
decided: 2026-11-22
supersedes: []
superseded_by: null
rfc: RFC-0007
ai-usage: ai-assisted
tags: [adaptivity, refinement, nonconforming, hanging-nodes, hexahedron, hex, q1, 3d, conforming-foundation]
---

# ADR-0010: Hexahedral Q1 conforming foundation and nonconforming topology

**Status:** Accepted
**Date:** 2026-11-22
**Deciders:** project maintainers

## Context

The roadmap's third priority generalises nonconforming topology and constraints
to further cell types and adds a matching estimator
(`docs/RAPPORT_AVANCEMENT.md:55-60`, `PLAN_IMPLEMENTATION.md:124-128,168-173`).
RFC-0001 / ADR-0004 delivered multi-level nonconforming P1 triangles, RFC-0002 /
ADR-0005 their residual indicator, RFC-0003 / ADR-0006 and RFC-0004 / ADR-0007
the Q1 quadrilateral topology and indicator, and RFC-0005 / ADR-0008 and
RFC-0006 / ADR-0009 the tetrahedral topology and estimator. Hexahedra are the
remaining cell family.

The decisive difference from the tetrahedral precedent is that **no hexahedral
code exists**: `grep -i hex src/ tests/ examples/` returns zero matches,
`src/lib.rs:25-36` has no hex module, and `src/quadrature.rs:80-140` has no hex
rule. RFC-0005 could add only a nonconforming layer because `src/tetra.rs`,
`src/tetra_refinement.rs:21-154,191-210`, `src/quadrature.rs:113-140` and
`src/elliptic_tetra.rs:79-146` were already there
(`docs/rfcs/0005-tetra-nonconforming-topology/README.md:68-91`). A comparable
hex layer cannot exist until the conforming cell family is built. Earlier RFC
scope clauses listing hexahedra as OUT
(`docs/rfcs/0003-q1-nonconforming-topology/README.md:82-91`,
`docs/rfcs/0005-tetra-nonconforming-topology/README.md:113-127,253-267`,
`docs/rfcs/0006-tetra-nonconforming-error-estimator/README.md:125-137`)
describe their own scope, not a standing prohibition.

Relevant precedents: the validated convex bilinear map and free Q1 centre node
from `src/quad.rs:18-22,49-77` and
`docs/adr/0006-q1-nonconforming-topology.md:70-99`; the explicit face-split
provenance, iterative walks and reciprocal validation from
`src/nonconforming_tetra.rs:100-121,136-276,437-498` and
`docs/adr/0008-tetra-nonconforming-topology.md:99-126`; and the library-reachable
boundary-slave case in 3D
(`docs/adr/0008-tetra-nonconforming-topology.md:201-212`).

Constraints: ADR-0001 P0-P2 parity is frozen; ADR-0003 §3–§4 require additive
changes and index-based, level-scoped IDs; `docs/contracts/seams.md:8-21,28-48`
assigns meshes to `grid`, quadrature/mappings to `fe`, constraints to `dofs` and
assembly to `assembly`, with assembly split by cell family. MSRV 1.70, no
`unsafe`, no new dependencies, serial, English repository text.

## Decision

Accept [RFC-0007](../rfcs/0007-hex-q1-nonconforming-topology/README.md) with
seven sub-decisions. The hex residual estimator is explicitly **not** decided
here; it is reserved for the planned RFC-0008 / ADR-0011 (plan 009), which is
not yet commissioned. **No open questions remain in this ADR**: every design
question it raises is answered below, and the estimator is a separately
commissioned scope item rather than an unresolved decision.

### D1 — New `src/hex.rs` with general trilinear geometry

Add `pub mod hex` with `TrilinearHex`, `shape_values(Point3) -> [f64; 8]`,
`HexMesh`, `HexMesh::unit_cube(n)` and canonical boundary faces. Support general
trilinearly mapped convex hexes, not affine-only cells: this matches the Q1 2D
policy for convex bilinear quads (`src/quad.rs:49-77`), keeps dyadic prolongation
exact by multilinearity, and makes the four-corner face-centre constraint
testable on non-parallelogram faces. Faces may be non-planar. `HexMesh::new`
rejects nonfinite coordinates, repeated or out-of-range vertices, inverted
orientation, nondegenerate-face failures and non-positive sampled Jacobian at
the eight corners, six face centres and 27 Gauss points. The positivity check is
sampled and documented as such, following `src/elliptic_tetra.rs:31-68`; global
injectivity is not certified. Curved geometry is unrepresentable with eight
vertices and is rejected.

### D2 — One additive 27-point tensor quadrature rule

Add `quadrature::hex_degree_5() -> [QuadraturePoint3; 27]` as the 3×3×3 tensor
product of `line_degree_5()` (`src/quadrature.rs:62-78`), reusing
`QuadraturePoint3` (`:102-107`) and mirroring `square_degree_5()` (`:82-100`).
It is exact through degree five per reference coordinate, sufficient for the
stiffness integrand of a trilinear map and polynomial loads. No new quadrature
derivation, so ADR-0002 provenance is preserved.

### D3 — Eight-child refinement with a free cell centre

Private `src/hex_refinement.rs` provides conforming `UniformRefinement` with
one global eight-child split at ξ=η=ζ=½, shared dyadic vertices, volume
conservation, exact Q1 prolongation and cell/face provenance. The split creates
19 new vertices: 12 edge midpoints, 6 face centres and 1 cell centre. The cell
centre is an ordinary interior DoF shared by eight children, exactly like the
Q1 2D centre (`docs/adr/0006-q1-nonconforming-topology.md:70-86`): an
eight-corner average is its exact Q1 interpolation but imposing it collapses
the refined patch back to the parent space. A private `center_vertices` set in
the nonconforming mesh forbids any rule targeting it, in both `validate()` and
`hanging_constraints()` (pattern at `src/nonconforming_quad.rs:402-406`). No
`HexMesh` view is built over a nonconforming cell list, as in ADR-0008 D1.

### D4 — Two-master edges and four-master face centres with explicit `face_splits`

Plan 008 adds private `src/nonconforming_hex.rs` with `HexHangingNode` carrying
`HexMasters::{Edge([VertexId; 2]), Face([VertexId; 4])}` and **no `Center`
variant**. An edge midpoint is constrained to the two canonical edge endpoints
and emitted once per split edge with an active coarse owner, even when more
than two hexes share that edge. A face centre is constrained to the **four
canonical face corners** at reference `(½,½)` and emitted only for a split face
with one active coarse owner; corner masters are exact on a bilinear face and
chain-free. A face centre carries at most one rule. `AffineConstraints::add`
already accepts arbitrary master counts (`src/constraints.rs:48`), so no
constraint API change is needed.

`face_splits: BTreeSet<[VertexId; 4]>` is explicit, paralleling the tetra
three-vertex key (`docs/adr/0008-tetra-nonconforming-topology.md:99-117`): four
split edges do not imply a split face. The valid direction only is that a face
in `face_splits` has all four canonical edge splits; the non-converse is legal
and accepted with no constraint. Sub-faces are derived by an iterative
visited-set walk, unbalanced chains are allowed, and 2:1 balancing is rejected
per RFC-0001 §5 and ADR-0008 D4.

### D5 — Bidirectional validation and explicit `Err` guards

Because mesh fields are public, `validate()` checks both directions of every
cross-field relation: split maps ↔ inverse parent maps ↔ the slave set
re-derived from active cells and split keys, boundary faces ↔ boundary
vertices, and structural references ↔ active cells. Missing and extra slaves
have distinct errors, closing the hand-built-mesh hole found in the Q1 and tetra
reviews (`docs/adr/0008-tetra-nonconforming-topology.md:109-117`;
`src/nonconforming_tetra.rs:260-276`). Every public entry point re-runs
`validate()`.

`Err` is mandatory for: a cell-centre slave; a face slave whose masters are not
four distinct recorded corners; a duplicate slave; `hanging` differing from the
re-derived set in either direction; a split face missing one of four edge
splits; an edge slave that is not the true affine midpoint; a face slave not at
reference `(½,½)`; a boundary vertex used as a slave in the solve; a partial
sibling group or dangling reference during coarsening; and nonfinite geometry,
quadrature, assembly or constraint data. Four split edges with no
`face_splits` entry is accepted, not an error. The ADR-0007 D3 boundary rule
stays strict; no Dirichlet rule is dropped or duplicated, and marks in the
example must be edge- and face-closed where boundary cells are involved.

### D6 — Two-plan sequence with the estimator deferred

The cell family cannot be a single thin plan. Plan 007 delivers the conforming
foundation (`src/hex.rs`, `hex_degree_5()`, `src/hex_refinement.rs`,
`src/elliptic_hex.rs`, ten named validation tests). Plan 008 delivers local
refinement, split provenance, constraints, prolongation, coarsening, constrained
solve, one example and four named contract tests. The estimator is deferred to
the planned RFC-0008 / ADR-0011 (plan 009), not silently dropped; plan 007
includes only a private warped-face area/normal helper so no public seam is
needed later. Failures are attributable to one slice at a time.

### D7 — Frozen seams and reuse

Reuse existing `CellId`/`VertexId` (`src/grid.rs:27,37`),
`DofHandler::from_vertex_count` (`src/dofs.rs:58`), `AffineConstraints`
(`src/constraints.rs:48,78`) and `ResidualEstimate`/`mark_bulk` unchanged. No new
typed IDs, persistent IDs, traits, dependency crates, seam inversion or generic
mesh arity. Grid owns topology, `dofs` owns constraints, assembly owns local
integration (`docs/contracts/seams.md:8-21,28-48`). One additive `pub use` block
in `src/grid.rs` follows the existing pattern at `:5-15`.

## Options considered

- **A. General trilinear hex in two plans (chosen).** Preserves Q1 semantics
  and exposes the four-master face-centre bug on warped faces; cost is a larger
  foundation plan and sampled Jacobian validation.
- **B. Affine / parallelepiped hexes only.** Rejected: constant Jacobian is
  simpler, but on a parallelogram the wrong two-corner face-centre average
  equals the correct four-corner average, so the primary silent-wrong outcome
  is invisible; trilinear geometry would be a second plan anyway.
- **C. Two-master face-centre slave.** Rejected: wrong on a general bilinear
  face; produces a finite solution with a C0 crack and a passing affine-patch
  test.
- **D. 2:1 neighbour balancing.** Rejected: contradicts RFC-0001 §5 and
  ADR-0008 D4 and adds neighbour-expansion state with no correctness benefit
  for straight dyadic edges.
- **E. Generic mesh trait over all cell families.** Rejected: changes frozen
  types, violates ADR-0003 §3 and `docs/contracts/seams.md:47` (no premature
  traits), and buys no benefit for four concrete meshes.
- **F. New typed or persistent IDs.** Rejected: breaks the index-based,
  level-scoped ID policy of ADR-0003 §4.
- **G. Estimator in this decision.** Rejected: mixes split-face incidence,
  non-planar face scaling and quadrature non-vacuity into the foundation;
  deferred to the planned RFC-0008 / ADR-0011.

## Rationale

A is the smallest change that gives hexahedra the same standing as the other
three cell families while keeping every frozen path untouched. D1 and D2 follow
from the Q1 2D precedent: multilinearity makes dyadic averages exact without
new constraint maths, and an additive tensor rule preserves quadrature
provenance. D3 and D4 transfer the two distinct 2D/3D lessons — interior DoFs
stay free, but unlike tetra a hex *does* have a face-interior node, and it is a
four-master boundary-trace slave on a one-sided split. D5 is forced by public
fields and by the reciprocal-validation gaps already found twice; a
plausible finite result is worse than a crash. D6 keeps the foundation and the
hanging-node risk in separately attributable plans. D7 preserves the seam and
ID contracts. Cost: one new conforming cell family with four new modules, one
nonconforming module, two additive re-export/comment lines, two test files and
one solve example.

## Consequences

### Positive

- Conforming hex geometry, quadrature, refinement and Poisson assembly become
  available for the first time, with the same validation discipline as the
  other cell families.
- One-sided split faces keep a conforming Q1 trace in the face interior; the
  four-master rule and the non-parallelepiped tests make the primary silent
  failure detectable.
- The cell centre remains a free interior DoF, so local refinement actually
  enriches the space.
- Bidirectional validation converts hand-built-mesh cracks into `Err`;
  no new IDs, traits, dependencies or seam dependencies are introduced.

### Negative

- Four conforming modules plus one nonconforming module are added; the cell
  families remain behaviourally aligned by review, not by a shared abstraction.
- Sampled Jacobian positivity is not a certified injectivity proof; callers
  remain responsible for mesh conformity and nonoverlap.
- Unbalanced chains can widen constraint rows; the risk is documented from
  RFC-0001 §13.
- Warped split faces will need face-area scaling in the future estimator; the
  private plan-007 helper anticipates the data, not the indicator.

### Risks and mitigations

- Foundation correctness (geometry, quadrature, prolongation): the ten named
  plan-007 tests, including monomial exactness and exact Q1 prolongation on a
  trilinear cell, gate plan 008.
- Four-master face-centre shape: a non-parallelepiped patch, a non-planar
  face-trace test and a mutation-proved crafted-vector test; no affine-only
  shortcut.
- Boundary slave in a library-built 3D mesh: strict ADR-0007 D3 guard with a
  non-vacuous test; boundary marks only under edge- and face-closure.
- Estimator mis-attribution: explicitly deferred, with no estimator function or
  public geometry helper added here.

## Frozen scope

**IN:** RFC-0007; new `src/hex.rs`, `src/hex_refinement.rs`,
`src/elliptic_hex.rs`, `src/nonconforming_hex.rs`; one additive
`hex_degree_5()` in `src/quadrature.rs`; one additive scope comment in
`src/lib.rs`; one additive `pub use` block in `src/grid.rs`; two additive notes
in `docs/contracts/seams.md`; index and progress-document pointers.

**OUT:** the hex residual estimator (planned RFC-0008 / ADR-0011, plan 009);
curved or higher-order geometry; wedges, prisms, pyramids, mixed and general
polyhedral meshes; `hp`; MPI; 2:1 balancing; Gmsh hex import; permanent IDs;
variable coefficients; Neumann residuals; new typed IDs, traits or dependencies;
seam rework; and changes to RFC-0001 through RFC-0006 or ADR-0004 through
ADR-0009 and any frozen cell-family path.

## References

- [RFC-0007: Hexahedral Q1 3D conforming foundation and nonconforming topology](../rfcs/0007-hex-q1-nonconforming-topology/README.md)
- [RFC-0001: Multi-level non-conforming refinement](../rfcs/0001-multi-level-nonconforming/README.md) /
  [ADR-0004](0004-multi-level-nonconforming.md)
- [RFC-0002: Residual estimator for nonconforming P1 triangles](../rfcs/0002-nonconforming-error-estimator/README.md) /
  [ADR-0005](0005-nonconforming-error-estimator.md)
- [RFC-0003: Q1 nonconforming topology and constrained solve](../rfcs/0003-q1-nonconforming-topology/README.md) /
  [ADR-0006](0006-q1-nonconforming-topology.md)
- [RFC-0004: Residual error indicator for nonconforming Q1 quadrilaterals](../rfcs/0004-nonconforming-error-estimator-q1/README.md) /
  [ADR-0007](0007-nonconforming-error-estimator-q1.md)
- [RFC-0005: Tetrahedral P1 nonconforming topology and constrained solve](../rfcs/0005-tetra-nonconforming-topology/README.md) /
  [ADR-0008](0008-tetra-nonconforming-topology.md)
- [RFC-0006: Tetrahedral P1 residual estimator and estimator-driven adaptive loop](../rfcs/0006-tetra-nonconforming-error-estimator/README.md) /
  [ADR-0009](0009-tetra-nonconforming-error-estimator.md)
- [ADR-0003: Seam contracts](0003-seam-contracts.md) — §3 additive, §4 index-based IDs
- [Seam contracts](../contracts/seams.md) — grid owns meshes, `dofs` owns constraints, assembly owns integration
- [RFC index](../rfcs/README.md)
