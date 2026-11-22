---
id: ADR-0009
status: accepted
created: 2026-11-22
decided: 2026-11-22
supersedes: []
superseded_by: null
rfc: RFC-0006
ai-usage: ai-assisted
tags: [adaptivity, error-estimator, residual, nonconforming, hanging-nodes, tetrahedron, tetra, 3d, p1, doerfler]
---

# ADR-0009: Tetrahedral P1 residual estimator and estimator-driven adaptive loop

**Status:** Accepted
**Date:** 2026-11-22
**Deciders:** project maintainers

> **Rev 1 amendment, 2026-11-22:** D2, D5 and Risks refine the split-leaf
> incidence taxonomy so a two-incidence leaf of a persistent `face_splits` key
> with inherited coarse owner `None` is legal and charged symmetrically. All
> other decisions, the strict convergence contract in RFC-0006 §7 and the
> absence of open questions are unchanged.
>
> **Rev 1 body amendment, 2026-11-22 (second amendment):** D3 and the Negative
> and Risks sections amend the mark policy only: marks may include boundary
> cells provided the refined set is edge-closed and
> `hanging ∩ boundary_vertices = ∅`. The strict ADR-0007 D3 guard, the
> RFC-0006 §7 thresholds and the absence of open questions are unchanged.

## Context

The roadmap's third priority generalises nonconforming topology and constraints
to further cell types and adds a matching estimator
(`docs/RAPPORT_AVANCEMENT.md:55-60`). RFC-0001 / ADR-0004 delivered multi-level
nonconforming P1 triangles, RFC-0002 / ADR-0005 their residual indicator,
RFC-0003 / ADR-0006 and RFC-0004 / ADR-0007 the Q1 topology and indicator, and
RFC-0005 / ADR-0008 the tetrahedral topology and constrained solve. Plan 005
shipped that topology slice in commit `597976f` (401 tests in the green suite)
and explicitly deferred the estimator to RFC-0006 / ADR-0009 and plan 006
(`docs/rfcs/0005-tetra-nonconforming-topology/README.md:115-120,403-409`).

ADR-0008 left five questions open
(`docs/adr/0008-tetra-nonconforming-topology.md:222-251`): closed-form jump vs
face quadrature; per-side face-area scaling; incidence guards that stop a
conforming two-incidence predicate from skipping hanging faces; a varying-source
test reference that cannot pass vacuously; and how an indicator-driven loop
handles boundary-adjacent marks without violating the ADR-0007 D3 guard
(`docs/adr/0007-nonconforming-error-estimator-q1.md:99-124`). A sixth, practical
risk was also recorded: `tetra::BoundaryFaceGeometry`
(`src/tetra.rs:329-334`) has no public constructor for split sub-faces
(`:213-220`).

The existing estimator family lives in `src/estimator.rs`: `ResidualEstimate`
(`:13-18`), the conforming and two nonconforming functions (`:31,199,710`) and
`mark_bulk` (`:939`). The conforming 3D geometry needed by the indicator is
available locally: `AffineTet` gradients, determinant and `map`
(`src/tetra.rs:35-110`), `tetra_degree_5()` (`src/quadrature.rs:113-140`), and
the four canonical sub-face triples (`src/tetra_refinement.rs:134`). The
nonconforming tetra mesh exposes explicit `face_splits`, reciprocal edge splits
and `validate()` (`src/nonconforming_tetra.rs:100-136`).

Constraints: ADR-0001 P0-P2 parity is frozen; ADR-0003 §3–§4 require additive
changes and index-based IDs; `docs/contracts/seams.md:28,32` assigns meshes to
`grid` and error estimation to `assembly`. MSRV 1.70, no `unsafe`, no new
dependencies, serial, English repository text.

## Decision

Accept [RFC-0006](../rfcs/0006-tetra-nonconforming-error-estimator/README.md)
with five sub-decisions. **All five questions left open by ADR-0008 are
resolved below; none remain open.**

### D1 — One additive function in the assembly seam

Add `poisson_dirichlet_nonconforming_tetra` to `src/estimator.rs`, with additive
imports only and no new `pub use`, `mod` line or seam dependency:

```rust
pub fn poisson_dirichlet_nonconforming_tetra<F>(
    mesh: &NonconformingTetraMesh,
    solution: &[f64],
    source: F,
) -> Result<ResidualEstimate>
where
    F: Fn(Point3) -> f64,
```

`ResidualEstimate` is reused unchanged: `cell_indicators` has one entry per
active cell in `mesh.cells` order so `CellId(i)` indexes it directly, and
`global_indicator` is the root sum square. `mark_bulk` is reused unchanged for
Dörfler selection. A new module was rejected because it would split one
estimator family across two owners and require an extra seam decision.

### D2 — Closed-form jump and `tetra_degree_5()` volume term

For each affine cell `K`, the volume contribution is `h_K² ∫_K f²`, with `h_K`
the longest physical edge, source points from `tetra_degree_5()`
(`src/quadrature.rs:113-140`), `AffineTet::map` and
`AffineTet::determinant()` (`src/tetra.rs:83-110`). The assembled load stores
`∫ f φᵢ`, so `f` is supplied again. The source is preflighted at mesh vertices
before accumulation, as in the Q1 estimator (`src/estimator.rs:743-750`).

On a flat P1 face both cell gradients and the unit normal are constant, so
`jump = (∇u_c − ∇u_f)·n` is constant and `∫_F jump² = A_F · jump²` needs no
face quadrature. An unsplit two-owner face charges `½ h_F A_F jump²` to each
side. On a one-owner split leaf (the coarse face is still active) the coarse
owner gets `½ H_master A_leaf jump²` and the unique fine owner
`½ h_leaf A_leaf jump²`, where `h_leaf` and `H_master` are the longest edges of
the leaf and master faces. On a two-owner split leaf with inherited coarse
owner `None` both fine owners are charged symmetrically `½ h_leaf A_leaf jump²`
each. Here `jump` is the derivative discontinuity between two conforming fine
cells; it is not zero merely because both are fine, and zeroing it would
recreate the RFC-0002 §1 silent under-estimate
(`docs/rfcs/0002-nonconforming-error-estimator/README.md:43-54`). Only
consistency of the convention matters; when master and leaf coincide the
one-owner term reduces to the conforming one. This closes ADR-0008's
closed-form and per-side-scaling questions.

### D3 — Strict boundary-slave guard with edge-closed marking

The ADR-0007 D3 guard is kept exactly, unchanged in meaning: one
`AffineConstraints` builder receives hanging rules first, Dirichlet rules on
boundary vertices that are not slaves second, then one `close()` before
condensation, CG and reconstruction. The estimator-driven loop still applies
`mark_bulk`, but marks may include boundary cells provided the refined set is
**edge-closed**: its critical edges are the canonical edges of
`mesh.boundary_faces` plus the `edge_midpoint_parents` ancestry of
`boundary_vertices`, and every active cell sharing a critical edge is refined
too. No boundary vertex is then a hanging slave and
`hanging ∩ boundary_vertices = ∅` after refinement. Full edge-closure over
interior edges is unnecessary because an interior edge midpoint is never a
boundary vertex; `assert_no_boundary_slaves` checks the invariant after each
refinement. The convergence loop uses `edge_closed_marks`;
`filter_interior` remains the D3-safe policy exercised by
`tetra_boundary_slave_decision_test`.

Relaxing the guard to "skip Dirichlet on boundary slaves whose chains terminate
in Dirichlet masters", dropping a Dirichlet rule on a boundary slave, or
removing the guard is still rejected: for a pointwise-sampled quadratic Dirichlet
trace `u(m) ≠ ½(u(a) + u(b))` in general, so the two-master average is not the
prescribed boundary value. Dropping the Dirichlet rule would replace a true
boundary DoF with an average and lose pointwise accuracy. This closes ADR-0008's
boundary-mark question in favour of the strict guard, with boundary marks
admitted only under the edge-closure invariant.

### D4 — Private face-geometry helper, no public seam

A private `(unit_normal, area)` helper over `[Point3; 3]` lives inside
`src/estimator.rs`. `tetra::BoundaryFaceGeometry` has no public constructor,
and `TetMesh::boundary_face_geometry` (`src/tetra.rs:524-546`) needs a
conforming `TetMesh` plus a `BoundaryFaceId` that split sub-faces do not have.
No public `tetra::` constructor is added and `src/tetra.rs` is frozen. This
closes the geometry-helper risk recorded in ADR-0008.

### D5 — Explicit `Err` guards with a four-case leaf taxonomy; legal non-converse accepted

Split roots come from `face_splits`; the four leaf triples
`[a, m_ab, m_ca]`, `[m_ab, b, m_bc]`, `[m_ca, m_bc, c]`, `[m_ab, m_bc, m_ca]`
match `src/tetra_refinement.rs:134`. The walk is iterative with a visited set,
and each task face inherits the coarse owner from the nearest active ancestor,
or `None` when both face neighbours were refined. The earlier "leaf with 0 or
> 1 incidence ⇒ `Err`" rule is replaced by four cases:

1. Two incidences with inherited coarse owner `None` → **legal conforming
   leaf**: both owners are fine cells and each is charged
   `½ h_leaf A_leaf jump²` (D2). A midpoint that is still a slave of a third
   edge-neighbour does not change the charge.
2. One incidence with inherited coarse owner `Some(c)` and fine owner `≠ c` →
   **legal one-owner coarse/fine leaf**, charged asymmetrically as before.
3. Two incidences with inherited coarse owner `Some(_)`, or one incidence equal
   to the inherited coarse owner → `Err`: the coarse face is still active, so
   the first case is not a fine/fine conforming leaf and the second has no
   valid fine owner.
4. Zero or more than two incidences, or a leaf charged twice by different roots
   → `Err`: a contribution would be dropped or double-counted.

For the root/task face itself, 0 incidences are legal (both sides refined), 1 is
legal (coarse/fine or exterior) and 2 or more are `Err`; keep the two-incidence
guard on every recorded split key, including stale keys the walk never reaches,
as a hand-mutation defence (reachability to be probed empirically). An orphan
leaf whose master key is absent from `face_splits` is also `Err`, never a
skipped contribution. The leaf walk no longer demands a per-edge matching
hanging rule: reciprocal `edge_splits` / `edge_midpoint_parents` plus
`mesh.validate()` already guard missing slaves, and a fully free midpoint is
legal because `discover_hanging` roots only from active-cell edges
(`src/nonconforming_tetra.rs:1032-1035`). Nonfinite or degenerate geometry,
source samples, gradients, jumps or accumulators, a reconstruction-contract
violation at `1e-12·(1 + max|u|)`, and any `mesh.validate()` or source-preflight
failure remain `Err`. A one-incidence unsplit face is exterior: no jump and no
`Err`.

Three split edges are **not** a split face. The legal non-converse — three edge
splits with the face absent from `face_splits` — is **accepted** with no jump
and no `Err`. This closes ADR-0008's incidence-guard question.

The varying-source question is closed by the test contract in RFC-0006 §7: an
in-test closed-form reference with spatially varying source and solution,
mutation-proved so a constant field cannot reduce it to a weight sum.

## Options considered

- **A. Additive function in `src/estimator.rs` (chosen).** One estimator family;
  `ResidualEstimate` and `mark_bulk` reused; no seam or ID change. Cost: a fifth
  function in an already large file, mitigated by private helpers.
- **B. New `src/tetra_estimator.rs` module.** Rejected: splits estimator
  ownership, adds `mod`/`pub use` lines and a seam decision for no benefit.
- **C. Per-side face quadrature.** Rejected: flat faces and constant P1
  gradients make the term closed-form; quadrature adds cost and a non-vacuity
  trap without accuracy gain.
- **D. Public geometry helper in `tetra.rs`.** Rejected: split sub-faces have no
  `BoundaryFaceId`; a public constructor would freeze the wrong seam.
- **E. Relax the ADR-0007 D3 guard for boundary slaves.** Rejected: sampled
  quadratic Dirichlet values are not two-master averages; the true BC would be
  silently lost.
- **F. Infer split faces from three split edges.** Rejected: three split edges
  do not imply a split face; legal interfaces would be misclassified.
- **G. Reuse the conforming "two incident cells" predicate.** Rejected: it skips
  every hanging interface, under-estimates exactly on the refined patch and
  makes Dörfler marking under-mark that patch.
- **H. A separate estimator plan and a separate adaptive-loop plan.** Rejected:
  the loop is the consumer of the indicator and its guard interaction is the
  main risk; one 6-step plan keeps the failure attributable.

## Rationale

D1 is the smallest change consistent with ADR-0003 §3 and the seam table:
`assembly` already owns error estimation. D2 follows from the geometry of the
adopted refinement rather than from an assumption — affine maps give constant
P1 gradients and flat triangular faces give constant normals. D3 preserves the
guard that plan 005 proved necessary for library-built 3D meshes; pointwise
quadratic Dirichlet data makes the relaxation unsound. D4 avoids inventing a
public seam for a computation that belongs to the estimator. D5 converts the
RFC-0002 §1 silent skip and every malformed-split-map case into `Err`, while
explicitly accepting the legal non-converse so the guard cannot reject valid
meshes. Cost: one additive function, one test file and one adaptive example.

## Consequences

### Positive

- A stable local indicator exists for active-cell tetrahedral meshes, aligned
  with `CellId` and directly consumable by the frozen `mark_bulk` selector.
- Hanging interfaces are charged on both sides with explicit guard coverage;
  malformed public meshes return `Err` instead of a plausible under-estimate.
- All five ADR-0008 open questions have a recorded answer; no follow-up
  architecture decision is required before implementation.
- No new typed IDs, persistent IDs, seam dependency, dependency crate or
  quadrature table; ADR-0002 provenance is preserved.

### Negative

- The file `src/estimator.rs` grows again; the walk and guard logic add
  implementation surface despite closed-form face terms.
- The edge-closure mark filter refines boundary-adjacent cells and their edge
  neighbours even when some indicators are small; the interior-only policy that
  froze boundary error is no longer used.
- Incidence guards are reasoned but not all empirically probed; the
  two-incidence *split-root* case (not the now-legal two-owner leaf) needs a
  dedicated probe.

### Risks

- Guards reasoned but not probed: the one-owner hanging interface stays
  protected by its single-fine-owner leaf guard, while the two-owner conforming
  leaf with inherited coarse owner `None` is charged symmetrically instead of
  rejected. Mitigated by an explicit in-test probe for the two-incidence
  split-root guard and by keeping that guard for hand-mutated meshes even if
  the library never produces it.
- A test reference collapsing to a weight sum: mitigated by varying source and
  solution plus a mutation-proving assertion in
  `tetra_estimator_reference_exercises_varying_source`.
- 3D boundary marks and the ADR-0007 D3 guard: mitigated by edge-closed marks,
  the `hanging ∩ boundary_vertices = ∅` invariant and an assertion that the
  guard never triggers in the adaptive loop test, while
  `tetra_boundary_slave_decision_test` still rejects an injected boundary slave.
  The measured interior-only floor was `boundary_L2 ≈ 6.06e-2` on `unit_cube(4)`
  (336 boundary cells), above the `< 3.82e-2` target; edge closure removes it
  without weakening the guard.
- Deep unbalanced chains widen constraint rows; documented risk inherited from
  RFC-0001 §13 (`docs/rfcs/0001-multi-level-nonconforming/README.md:294-319`).

## Frozen scope

**Frozen:** every existing function in `src/estimator.rs`, `src/tetra.rs`,
`src/tetra_refinement.rs`, `src/nonconforming_tetra.rs`, `tetra_field`,
`elliptic_tetra`, `DofHandler`, `AffineConstraints`, all conforming Q1 and P0-P2
paths, all existing tests and examples, ADR-0003 seams, RFC-0001 through
RFC-0005 and ADR-0004 through ADR-0008. No `src/lib.rs` or `src/grid.rs` edit,
no new typed ID, no public `tetra::` helper, no new dependency, no new
quadrature table, no MPI and no coarsening-error estimator. MSRV 1.70, no
`unsafe`, serial execution, English repository text.

## References

- [RFC-0006: Tetrahedral P1 residual estimator and estimator-driven adaptive loop](../rfcs/0006-tetra-nonconforming-error-estimator/README.md)
- [RFC-0005: Tetrahedral P1 nonconforming topology and constrained solve](../rfcs/0005-tetra-nonconforming-topology/README.md) /
  [ADR-0008](0008-tetra-nonconforming-topology.md) — five open questions resolved here
- [RFC-0002: Residual estimator for nonconforming P1 triangles](../rfcs/0002-nonconforming-error-estimator/README.md) /
  [ADR-0005](0005-nonconforming-error-estimator.md) — §1 interface-skip failure amplified in 3D
- [RFC-0004: Residual error indicator for nonconforming Q1 quadrilaterals](../rfcs/0004-nonconforming-error-estimator-q1/README.md) /
  [ADR-0007](0007-nonconforming-error-estimator-q1.md) — D3 BC ordering and per-side scaling precedent
- [RFC-0001: Multi-level non-conforming refinement](../rfcs/0001-multi-level-nonconforming/README.md) /
  [ADR-0004](0004-multi-level-nonconforming.md) — unbalanced refinement and §13 row-fill risk
- [ADR-0003: Seam contracts](0003-seam-contracts.md), [ADR-0002: Licensing and provenance](0002-licensing-provenance.md), [ADR-0001: Parity scope](0001-parity-scope.md)
- [Seam contracts](../contracts/seams.md) — `grid` owns meshes, `dofs` owns constraints, `assembly` owns integration and error estimation
