---
id: RFC-0006
status: accepted
revision: 1
created: 2026-11-22
decided: 2026-11-22
author: carter-architect-local
adr: ADR-0009
plan: null
supersedes: []
related: [RFC-0001, RFC-0002, RFC-0003, RFC-0004, RFC-0005, ADR-0004, ADR-0005, ADR-0006, ADR-0007, ADR-0008]
ai-usage: ai-assisted
tags: [adaptivity, error-estimator, residual, nonconforming, hanging-nodes, tetrahedron, tetra, 3d, p1, doerfler]
---

# RFC-0006: Tetrahedral P1 residual estimator and estimator-driven adaptive loop

**Status:** Accepted
**Revision:** 1
**Author:** carter-architect-local

> This RFC records the design accepted on 2026-11-22 for the estimator half of
> the 3D adaptivity workstream, following
> [RFC-0001](../0001-multi-level-nonconforming/README.md) / [ADR-0004](../../adr/0004-multi-level-nonconforming.md),
> [RFC-0002](../0002-nonconforming-error-estimator/README.md) / [ADR-0005](../../adr/0005-nonconforming-error-estimator.md),
> [RFC-0003](../0003-q1-nonconforming-topology/README.md) / [ADR-0006](../../adr/0006-q1-nonconforming-topology.md),
> [RFC-0004](../0004-nonconforming-error-estimator-q1/README.md) / [ADR-0007](../../adr/0007-nonconforming-error-estimator-q1.md)
> and [RFC-0005](../0005-tetra-nonconforming-topology/README.md) / [ADR-0008](../../adr/0008-tetra-nonconforming-topology.md).
> It is a design decision only: no `src/`, `tests/`, `examples/` or plan file is
> changed here. The durable decision is
> [ADR-0009](../../adr/0009-tetra-nonconforming-error-estimator.md). It closes
> all five questions left open by ADR-0008.

> **Rev 1 amendment, 2026-11-22:** §3, §4, §7 and §8 refine the split-leaf
> incidence taxonomy so a two-incidence leaf of a persistent `face_splits` key
> is legal and charged symmetrically when the inherited coarse owner is `None`.
> The acceptance thresholds in §7 are unchanged; no test name, seam or
> dependency changes.
>
> **Rev 1 body amendment, 2026-11-22 (second amendment):** §5(a), §7 and §8
> amend the mark policy only: marks may include boundary cells provided the
> refined set is edge-closed and `hanging ∩ boundary_vertices = ∅`. The strict
> ADR-0007 D3 guard, all five test names and the strict-decrease / `< 0.6 ×`
> convergence thresholds are unchanged. No frontmatter, seam or dependency
> change.

## Summary

Add one additive function to the existing assembly-side estimator module: a
residual indicator for the active cells of `NonconformingTetraMesh`. The volume
term resamples the source with the already-derived `tetra_degree_5()` rule; the
jump term is closed-form because a P1 gradient and a flat tetrahedral face
normal are both constant per cell and per face. Split faces are recovered from
explicit `face_splits` provenance and walked iteratively to leaves, with
per-side face-area charging and `Err` on every inconsistent incidence. The
result reuses `ResidualEstimate`, is indexable by `CellId`, and feeds the
existing `mark_bulk` Dörfler selector; the adaptive loop keeps the strict
ADR-0007 D3 boundary-slave guard and may mark boundary cells provided the
refined set is edge-closed and `hanging ∩ boundary_vertices = ∅`. This is a
design decision only; implementation is one 6-step plan.

## 1. Context and motivation

The roadmap's third priority is to generalise nonconforming topology and
constraints to other cell types and add a matching estimator
(`docs/RAPPORT_AVANCEMENT.md:55-60`). Plan 005 delivered the topology and
constrained-solve half: commit `597976f` added
`src/nonconforming_tetra.rs`, `tests/nonconforming_tetra.rs` (401 tests in the
green suite) and `examples/poisson_tetra_nonconforming_adaptive.rs`, with eight
library-built, non-vacuous contract tests. RFC-0005 §8 explicitly reserves the
estimator rather than dropping it:

- "the tetrahedral residual estimator is OUT of this RFC… reserved for
  RFC-0006 / ADR-0009 and plan 006"
  (`docs/rfcs/0005-tetra-nonconforming-topology/README.md:115-120,403-409,443-452`).
- ADR-0008 records five unresolved questions for this RFC and states that it
  deliberately leaves all five open
  (`docs/adr/0008-tetra-nonconforming-topology.md:222-251`).

The estimator family already lives in `src/estimator.rs`: `ResidualEstimate`
(`:13-18`), `poisson_dirichlet` (`:31`), `poisson_dirichlet_nonconforming`
(`:199`), `poisson_dirichlet_nonconforming_q1` (`:710`) and `mark_bulk`
(`:939`). Adding the tetrahedral estimator there keeps one owner for residual
indicators, as `docs/contracts/seams.md:32` requires. RFC-0002's 3D OUT clause
(`docs/rfcs/0002-nonconforming-error-estimator/README.md:77`) describes the
scope of *that* RFC, not a standing prohibition — the same pattern already
applied to the Q1 estimator and to the tetra topology RFC.

The conforming 3D stack supplies everything the indicator needs without new
infrastructure: `AffineTet` geometry, gradients and `map`
(`src/tetra.rs:35-110`), degree-five tetrahedral quadrature
(`src/quadrature.rs:113-140`), and the four canonical sub-face triples used by
uniform refinement (`src/tetra_refinement.rs:134`). The nonconforming mesh
supplies explicit `face_splits: BTreeSet<[VertexId; 3]>`, canonical
`edge_splits` and reciprocal `edge_midpoint_parents`
(`src/nonconforming_tetra.rs:100-114`); `validate()` (`:136`) is re-run at every
public entry point. What is missing is the face-incidence logic that turns
those split faces into a stable local indicator, and a loop that consumes it
without violating the boundary-slave guard.

## 2. Goals and non-goals

**IN (plan 006):**

- One additive estimator function in `src/estimator.rs` for the active cells of
  `NonconformingTetraMesh`, with a closed-form normal-flux jump on flat P1
  faces and a `tetra_degree_5()` volume term.
- Per-cell and global values returned through the existing `ResidualEstimate`;
  `cell_indicators` aligned with `mesh.cells` in active order so `CellId(i)`
  indexes it directly.
- A split-face walk driven by `face_splits` with iterative visited sets,
  per-side face-area charging and explicit `Err` guards for inconsistent
  incidence and nonfinite/degenerate data.
- Reuse of `mark_bulk` for Dörfler selection and an estimator-driven adaptive
  example that edge-closes its marks (`mark_bulk` → `edge_closed_marks` →
  `refine`), so boundary marks are allowed only when the refined set is
  edge-closed and no boundary vertex is a hanging slave. The strict ADR-0007 D3
  guard is unchanged; `filter_interior` is retained only for
  `tetra_boundary_slave_decision_test`.
- Five named tests in a new test file, including an interface-blind clone, a
  varying-source reference and an L² diagnostic by direct tetra quadrature.
- No seam, ID, trait, dependency or quadrature-table change; `src/tetra.rs`
  stays frozen.

**OUT (explicitly deferred):**

- Hexahedra, wedges and prisms; curved or higher-order geometry; mixed cell
  types; `hp` adaptation; 2:1 neighbour balancing; MPI/distributed execution.
- Coarsening-error estimators, Neumann residual terms, variable diffusion or
  reaction coefficients, Gmsh 3D import, persistent cell IDs.
- A conforming `TetMesh` estimator and any public `tetra::` geometry helper.
- New typed IDs, new traits, new dependency crates, changes to
  `docs/contracts/seams.md` beyond the additive note, or changes to the frozen
  cell-family paths.
- Substantive amendments to RFC-0001 through RFC-0005 or ADR-0004 through
  ADR-0008. This RFC resolves their open questions; it does not reopen their
  decisions.

## 3. Hardest failure mode and guards

**The conforming "face has exactly two incident tetrahedra" predicate must not
be reused wholesale.** On a one-owner hanging interface the coarse triangle has
one incident active cell and its four sub-faces have one fine owner each. A
two-incidence predicate skips every such interface as if it were a boundary,
yielding a plausible *under-estimate exactly on the refined patch*. Dörfler
marking then under-marks that patch, the refinement stalls there, and the global
indicator still decreases — a silently wrong adaptive loop, not a crash. This
is the RFC-0002 §1 failure
(`docs/rfcs/0002-nonconforming-error-estimator/README.md:43-54`) amplified from
two sub-edges to four sub-faces. On a fully refined internal face the coarse
owner is gone: the persistent `face_splits` key has no incident active cell and
each leaf has two fine owners. The estimator must derive roots from
`face_splits`, walk to leaves, distinguish the one-owner hanging interface from
the two-owner conforming leaf, and return `Err` on any inconsistent incidence.

Adjacent traps:

- **Three split edges are not a split face.** Three edge-neighbours may refine
  without any face-neighbour refining, leaving the face unsplit
  (RFC-0005 §3, `docs/rfcs/0005-tetra-nonconforming-topology/README.md:157-162`).
  This legal non-converse must be **accepted**: no `Err`, no jump, and the face
  stays out of `face_splits`. Conversely, a face in `face_splits` must have all
  three canonical edge keys in `edge_splits`.
- **Orphan leaf faces.** A leaf whose ancestor face key is absent from
  `face_splits` is a malformed-mesh signal, not an exterior face; it must be
  `Err`, never skipped.
- **Fully refined interface (two-owner leaf).** Both face neighbours may be
  refined: the split key persists with no incident coarse cell and a terminal
  leaf has two incident fine cells. With inherited coarse owner `None` this is
  a legal conforming leaf, charged symmetrically per §4, not an `Err`. Its
  midpoint may still be a slave of a third edge-neighbour; that constraint
  does not change the charge, and a fully free midpoint is legal too.
- **Boundary-slave Dirichlet handling.** A boundary midpoint can be both a
  hanging slave and a boundary vertex in a library-built 3D mesh
  (`docs/adr/0008-tetra-nonconforming-topology.md:201-212`). The estimator must
  not "help" by relaxing the guard; see §5(a).

Exact `Err` guards (reasoned from the invariants; reachability noted where it
is not yet empirically probed):

1. **Face incidence greater than two active cells** → `Err`: a cell list that
   overlaps on a face is outside the single-valued trace assumption.
2. **A root/task face with two or more incident active cells** → `Err`. For a
   root/task face, 0 incidences are legal (both face neighbours refined, no
   coarse owner inherited) and 1 is legal (a coarse/fine interface or an
   exterior face); 2 or more would make the inherited coarse owner ambiguous.
   Keep this guard on every recorded split key, including stale keys the walk
   never reaches, as a hand-mutation defence; whether library refinement
   produces it remains an empirical question for the implementation probe.
3. **A root missing a canonical edge split** → `Err`: the four leaves cannot be
   derived. The leaf walk no longer demands a per-edge matching hanging rule:
   reciprocal `edge_splits` / `edge_midpoint_parents` plus `mesh.validate()`
   already guard missing slaves, and a fully free midpoint is legal.
4. **Leaf incidence taxonomy for a terminal leaf of a persistent `face_splits`
   key**, with coarse owner `c` inherited from the nearest active ancestor (or
   `None` when both face neighbours were refined):
   - `c == None` with 2 incident active cells → **legal conforming leaf**:
     both owners are fine cells, charged `½ h_leaf A_leaf jump²` per side (§4).
     A midpoint that is still a slave of a third edge-neighbour is allowed and
     does not affect the charge.
   - `c == Some(_)` with 1 incident active cell that is not `c` → **legal
     one-owner coarse/fine leaf**, charged `½ H_master A_leaf jump²` on the
     coarse side and `½ h_leaf A_leaf jump²` on the fine side (§4).
   - `c == Some(_)` with 2 incident active cells, or 1 incident active cell
     equal to `c` → `Err`: the coarse face is still active, so the first case
     is not a conforming fine/fine leaf and the second has no valid fine owner.
   - 0 incident active cells, more than 2, or a leaf charged twice by
     different roots → `Err`: an interface contribution would be dropped or
     double-counted, or the single-valued trace assumption broken.
5. **Orphan leaves whose master face key is missing from `face_splits`** →
   `Err` (above).
6. **Nonfinite or degenerate geometry, nonfinite source samples, gradients,
   jumps or accumulators** → `Err`; `AffineTet::new` (`src/tetra.rs:43`) and
   `mesh.validate()` (`src/nonconforming_tetra.rs:136`) gate the inputs, and
   the source is preflighted before accumulation as in the Q1 estimator
   (`src/estimator.rs:743-750`).
7. **Reconstruction contract violation** → `Err`: every `mesh.hanging` rule is
   checked at `1e-12·(1 + max|u|)` over slave and both masters; the estimator
   never reconstructs internally, so a bad solve cannot be masked.
8. **`mesh.validate()` plus source preflight at entry** → `Err` on any invalid
   public split map, out-of-range id, nonfinite vector or nonfinite source.

A **one-incidence unsplit face is exterior**: no jump contribution and no
`Err`, exactly as in the frozen conforming estimator. Unsplit two-incidence
faces and split leaves carry flux terms; a split leaf uses the symmetric charge
only when its inherited coarse owner is `None`.

## 4. Estimator definition

For each active tetrahedral cell `K`:

- **Volume:** `h_K² ∫_K f²`, where `h_K` is the longest physical edge of `K`.
  The source is sampled with `tetra_degree_5()` (`src/quadrature.rs:113-140`),
  each point mapped by `AffineTet::map` (`src/tetra.rs:100`) and weighted by
  `AffineTet::determinant()` (`:93-95`). The assembled load stores `∫ f φᵢ`, not
  `∫ f²`, so `f` must be supplied again; this is an indicator, not a bound.
- **Jump:** for a flat face `F` shared by cells `c` and `f`, both
  `∇u_c` and `∇u_f` are constant per affine cell and the unit normal `n` is
  constant per flat triangular face. Hence `jump = (∇u_c − ∇u_f)·n` is constant
  on `F` and `∫_F jump² = A_F · jump²` in closed form. No per-side face
  quadrature is needed; only the volume term resamples `f`.

Charges use one length convention throughout: `h_K` is the longest edge of a
cell, `h_F` the longest edge of a face, `H_master` the longest edge of a split
root face and `h_leaf` the longest edge of one of its four leaf faces. Only
consistency matters — both sides multiply the same constant `jump²`, and when
`H_master == h_leaf` the split formula reduces to the conforming term.

- **Conforming face (two incident active cells, key unsplit):** charge
  `½ h_F A_F jump²` to each of the two cells, with `A_F` the face area. Only
  `jump²` is used, so the choice of normal sign is immaterial.
- **Split face (key in `face_splits`):** walk the root face `[a,b,c]` with the
  three midpoints `m_ab`, `m_bc`, `m_ca` from `edge_splits`. The four leaf
  triples are `[a, m_ab, m_ca]`, `[m_ab, b, m_bc]`, `[m_ca, m_bc, c]` and
  `[m_ab, m_bc, m_ca]`, matching `src/tetra_refinement.rs:134` and
  RFC-0005 §4 (`docs/rfcs/0005-tetra-nonconforming-topology/README.md:237-241`).
  The walk is iterative with a visited set so unbalanced chains terminate and
  malformed maps cannot loop. Each task face carries the coarse owner inherited
  from the nearest active ancestor, or `None` when both face neighbours were
  refined.
  - **One-owner coarse/fine leaf (unchanged):** the coarse face is still active
    and the leaf has one fine owner. The coarse side is charged
    `½ H_master A_leaf jump²`, the fine side `½ h_leaf A_leaf jump²`, with
    `A_leaf` the leaf's own area and the normal taken from that leaf. This is
    the 3D analogue of the per-side `h_e` convention in
    `docs/adr/0007-nonconforming-error-estimator-q1.md:92-96`.
  - **Two-owner conforming leaf (legal when the inherited coarse owner is
    `None`):** both incident cells are fine and the leaf is charged
    `½ h_leaf A_leaf jump²` symmetrically per side. Here
    `jump = (∇u_1 − ∇u_2)·n` is the derivative discontinuity between two
    conforming fine cells; it is **not** zero merely because both owners are
    fine. Zeroing it would recreate the RFC-0002 §1 silent under-estimate
    (`docs/rfcs/0002-nonconforming-error-estimator/README.md:43-54`). All other
    leaf incidences are `Err` under §3 guard 4.
- **Loop diagnostic only:** the adaptive example computes L² by direct
  `tetra_degree_5()` cell quadrature through `AffineTet::map` and
  `tetra::shape_values` (`src/tetra.rs:29`), not `tetra_field::evaluate`. That
  reconstructed-field diagnostic is separate from the volume term above; it is
  not fed back into the estimator.

The global value is `sqrt(Σ_K η_K²)`, with the squared per-cell accumulators
kept in `ResidualEstimate::cell_indicators` (stored as roots) and aligned with
`mesh.cells`. Finite checks cover every mapped point, weight product, gradient,
jump, charge and accumulator before a result is returned.

## 5. Inherited decisions (all ADR-0008 open questions closed)

**(a) Keep the strict ADR-0007 D3 boundary-slave guard; allow boundary marks
only through an edge-closed refined set.** Do not relax the guard to "skip
Dirichlet on boundary slaves whose chains terminate in Dirichlet masters", do
not drop a Dirichlet rule on a boundary slave, and do not remove the guard. For
a quadratic Dirichlet trace sampled pointwise at the midpoint,
`u(m) ≠ ½(u(a) + u(b))` in general, so the two-master average is not the
prescribed boundary value; dropping the Dirichlet rule to keep the slave would
silently replace a true boundary DoF with an average and lose pointwise
accuracy. The loop still applies `mark_bulk` to the indicator list, but marks
may include boundary cells provided the refined set is **edge-closed**: its
critical edges are the canonical edges of `mesh.boundary_faces` plus the
`edge_midpoint_parents` ancestry of `boundary_vertices`, and every active cell
sharing a critical edge is refined too. No boundary vertex is then a hanging
slave and `hanging ∩ boundary_vertices = ∅` after refinement. Full edge-closure
over interior edges is unnecessary because an interior edge midpoint is never a
boundary vertex; `assert_no_boundary_slaves` checks the invariant after each
refinement. The convergence loop therefore uses `edge_closed_marks`;
`filter_interior` remains the D3-safe policy exercised by
`tetra_boundary_slave_decision_test`. This resolves the fifth ADR-0008 question
(`docs/adr/0008-tetra-nonconforming-topology.md:243-249`): option (b)'s strict
guard, not (a)'s relaxation, with boundary marks admitted only under the
edge-closure invariant.

**(b) Keep face geometry private inside the estimator.** `tetra::BoundaryFaceGeometry`
(`src/tetra.rs:329-334`) has no public constructor and the derivation lives in
`TetMesh::boundary_face_geometry` (`:524-546`), which needs a conforming
`TetMesh` and a `BoundaryFaceId` that split sub-faces do not have. Add a private
`(unit_normal, area)` helper over `[Point3; 3]` inside `src/estimator.rs`; do
not add a public `tetra::` constructor and do not modify `src/tetra.rs`. This
resolves the geometry-helper risk recorded at
`docs/adr/0008-tetra-nonconforming-topology.md:213-220`.

**(c) Closed-form jump, quadrature only for the source volume term.** The P1
gradient and flat-face normal are constant, so no face quadrature is needed;
`tetra_degree_5()` resamples `f` for `∫ f²`. Resolves the first ADR-0008
question (`:227-231`).

**(d) Explicit face-incidence guards, never a skipped contribution.** Roots
come from `face_splits`, leaves are walked with a visited set, and the `Err`
guards in §3 cover incidence, orphan leaves and double charging. Resolves the
third ADR-0008 question (`:235-240`).

**(e) Per-side area scaling as in §4.** Coarse leaves use `H_master`, fine
leaves `h_leaf`, both multiplied by the leaf area and the same constant
`jump²`. Resolves the second ADR-0008 question (`:232-234`).

The fourth ADR-0008 question — a non-vacuous varying-source reference — is
resolved by the test design in §7. No questions remain open.

## 6. API and seam discipline

One additive function in `src/estimator.rs`, with additive imports only and no
new `pub use`:

```rust
// src/estimator.rs (additive)
pub fn poisson_dirichlet_nonconforming_tetra<F>(
    mesh: &NonconformingTetraMesh,
    solution: &[f64],
    source: F,
) -> Result<ResidualEstimate>
where
    F: Fn(Point3) -> f64,
```

`ResidualEstimate` is reused unchanged: `cell_indicators.len() ==
mesh.cells.len()`, entry `i` belongs to `CellId(i)` in active order, and
`global_indicator` is the root sum square. The caller passes those indicators
to the existing `mark_bulk(&estimate.cell_indicators, theta)`, passes the
returned `CellId`s through `edge_closed_marks`, and calls
`NonconformingTetraRefinement::refine` — no new marking trait or function.
Boundary marks are admitted only when the refined set is edge-closed, so no
boundary vertex is a hanging slave; the strict ADR-0007 D3 guard is unchanged and
`filter_interior` is retained only for `tetra_boundary_slave_decision_test`.

**Frozen scope.** `Mesh2`, `NonconformingMesh`, `NonconformingQuadMesh`,
`NonconformingTetraMesh` and all other types in `src/nonconforming_tetra.rs`,
`TetMesh` and every other item in `src/tetra.rs`, `UniformRefinement` in
`src/tetra_refinement.rs`, `tetra_field`, `elliptic_tetra`, `DofHandler`,
`AffineConstraints`, all four existing functions in `src/estimator.rs`
(`poisson_dirichlet`, `poisson_dirichlet_nonconforming`,
`poisson_dirichlet_nonconforming_q1`, `mark_bulk`), all conforming Q1 paths,
`RefinementHistory`, and all existing tests and examples remain byte-identical.
`lib.rs` and `grid.rs` are unchanged: `assembly` already owns `estimator.rs`
and `grid` already lists `nonconforming_tetra.rs`
(`docs/contracts/seams.md:28,32`). MSRV 1.70 (no let-chains), `#![forbid(unsafe_code)]`
(`src/lib.rs:5`), zero dependencies, serial execution, checked arithmetic and
finite checks throughout. No new typed IDs, persistent IDs, quadrature tables
or seam dependency. Repository text in English.

## 7. Validation plan

New test file `tests/nonconforming_tetra_estimator.rs` (to be created by plan
006); the five names and their assertions are the contract:

| Test | Assertion |
|---|---|
| `tetra_estimator_counts_hanging_face_jump` | One refined tetra patch, reconstructed solution. An interface-aware estimate is compared with an interface-blind clone of the same mesh, built by clearing `face_splits`, `edge_splits`, `hanging` **and** `edge_midpoint_parents` together and replacing reconstructed values with their coarse traces; both estimates are finite and positive and `eta_aware > 1.01 · eta_blind`. The legal non-converse (three split edges, no `face_splits` entry) is accepted with no jump and no `Err`. |
| `tetra_estimator_rejects_inconsistent_interface_incidence` | Hand-mutate the public mesh: face incidence > 2, split root/task face with two or more incidences, missing root edge splits, leaf with 0 or > 2 incident cells, leaf with one incidence equal to its inherited coarse owner, leaf with two incidences while the coarse face is still active (`coarse = Some`), leaf charged by two roots, and orphan leaf with the master face key removed from `face_splits` — each returns `Err`. A one-incidence unsplit face stays a no-jump non-error. Probe the two-incidence split-root case empirically and keep that guard as a hand-mutation defence; do **not** apply it to a two-owner leaf. **Positive regression:** a two-owner leaf of a persistent split key with inherited coarse owner `None` (both face neighbours refined; any midpoint slave of a third edge-neighbour retained) is **accepted**, finite and positive, and its independent hand reference charges `½ h_leaf A_leaf jump²` symmetrically to both fine cells — assert the jump is not zeroed. Also cover the reconstruction contract and input validation in this same test: perturb one hanging slave past `1e-12·(1 + max|u|)` → `Err`; nonfinite solution, nonfinite source sample, degenerate cell and invalid split map → `Err`. No internal reconstruction or repair is performed. |
| `tetra_estimator_reference_exercises_varying_source` | In-test hand reference evaluates the closed-form jump and the volume term on the split patch, agreeing per cell and globally within `1e-10`. The source and solution vary in space; the reference is mutation-proved by changing one coefficient and asserting the reference changes, so a constant field cannot collapse the test into a quadrature weight sum. |
| `tetra_manufactured_solution_estimator_loop_converges` | Manufactured solution `u = x²+2y²+3z²`, `f = -12`: refine the **whole interior patch in one call** to seed the loop (not one cell or a two-cell mark), so internal faces have two refined owners and internal edges have all incident cells refined; then run estimator → `mark_bulk` → edge-closure filter → `refine` over ≥3 cycles, so marks may include boundary cells provided the refined set is edge-closed and `hanging ∩ boundary_vertices = ∅`. Indicators are finite, nonnegative and `CellId`-aligned, each cycle drives real refinement, and the boundary-slave guard is never triggered. L² is computed by direct `tetra_degree_5()` cell quadrature through `AffineTet::map` and `tetra::shape_values`, **not** `tetra_field::evaluate`; assert strictly decreasing L² across cycles and final L² `< 0.6 ×` initial, documenting the observed numbers in the test. Do **not** pin the uniform `0.20–0.32` ratio band from the uniform-mesh study on this adaptive sequence. |
| `tetra_boundary_slave_decision_test` | On an interior-refined baseline mesh, the real solve with no injected slave is `is_ok()`. Inject a boundary vertex that is absent from `mesh.hanging` → `Err("boundary vertex … is a hanging slave")`, proving the injected `hanging` parameter is honoured rather than ignored. Show a `mark_bulk` boundary-adjacent candidate removed by the interior-only filter; the subsequent solve is again `is_ok()` with no new slave. Assert exactly one `builder.add` per retained boundary vertex. |

The table names the five exact contract tests. The implementation also carries
one additional positive regression test,
`tetra_estimator_accepts_two_owner_split_leaf`, which proves the legal conforming
two-owner leaf of a persistent split key is charged exactly once with the
symmetric `½ h_leaf A_leaf jump²` term (the positive regression described in the
second row above). It adds no sixth contract name; the five names above are
unchanged.

Non-vacuity is mandatory across exactly these five tests:
`tetra_estimator_counts_hanging_face_jump` clears all four split/hanging fields
for its blind clone and accepts the legal non-converse;
`tetra_estimator_rejects_inconsistent_interface_incidence` mutates every guard
plus the reconstruction contract and input validation;
`tetra_estimator_reference_exercises_varying_source` mutation-proves its hand
reference; `tetra_manufactured_solution_estimator_loop_converges` proves real
refinement and a strictly decreasing direct-quadrature L²; and
`tetra_boundary_slave_decision_test` proves the injected guard by first asserting
a passing interior-refined baseline and choosing a vertex absent from
`mesh.hanging`. A reference that only reproduces weights, a loop test that never
refines, or a boundary-slave test that injects an already-slave vertex fails its
purpose. The quality gate also verifies absence of change in every frozen file
listed in §6 and the absence of a public `tetra::` geometry helper.

## 8. Risks, alternatives and decision

**Risks.** (1) The one-owner hanging interface is the primary failure mode: its
coarse face is still active and its leaves have one fine owner each, so any
two-incidence shortcut would skip that side and under-mark the refined patch;
its single-fine-owner leaf guard and the root/task two-incidence hand-mutation
defence stay in force. The two-owner leaf is a different, now legal case — both
face neighbours refined, inherited coarse owner `None` — and is charged
symmetrically rather than rejected. The split-root incidence case still needs
an empirical probe, with the guard kept as a hand-mutation defence even if
unreachable. (2) A test reference can collapse to a
weight sum if the source or flux is constant; the varying-source and mutation
requirements in §7 mitigate this. (3) 3D boundary marks are reachable, so the
loop uses an edge-closure filter rather than relaxing the Dirichlet guard; the
strict D3 guard and the `hanging ∩ boundary_vertices = ∅` invariant are asserted,
not assumed, and `filter_interior` remains the D3-safe policy exercised by
`tetra_boundary_slave_decision_test`. The measured interior-only floor is
`boundary_L2 ≈ 6.06e-2` on `unit_cube(4)` (336 boundary cells), already above the
`< 3.82e-2` target and immovable while boundary cells are never refined; edge
closure removes that floor without touching the strict guard. (4) Deep
unbalanced chains widen constraint rows; this remains the documented risk from
RFC-0001 §13
(`docs/rfcs/0001-multi-level-nonconforming/README.md:294-319`).

| Option | Pros | Cons |
|---|---|---|
| Additive function in `src/estimator.rs` (chosen) | One estimator family, reuse of `ResidualEstimate` and `mark_bulk`, no seam change | Adds a fifth function to an already large file; mitigated by private helpers |
| New separate tetra estimator module | Smaller file | Splits one estimator family across two owners, needs new `mod`/`pub use` lines and a seam decision — rejected |
| Per-side face quadrature | Robust if faces were curved | Faces are flat and P1 gradients constant; quadrature adds cost and a non-vacuity trap for no accuracy gain — rejected |
| Public geometry helper in `tetra.rs` | Reuses one normal/area derivation | Needs a constructor for split sub-faces that have no `BoundaryFaceId`; freezes the wrong seam — rejected |
| Relax ADR-0007 D3 for boundary slaves | Allows boundary marks | Pointwise quadratic Dirichlet values are not two-master averages; silently drops the true BC — rejected |
| Infer split faces from three split edges | Less state | Three split edges do not imply a split face; misclassifies legal interfaces — rejected |
| Reuse the conforming two-incidence predicate | Simplest | Skips every one-owner hanging interface and under-marks exactly where refinement is needed — rejected |

**Trade-offs / impact.** Touches one existing assembly file additively, one new
test file and one new adaptive example, plus this decision and index/pointer
docs. No seam, ID, dependency or quadrature change. Scope is a stable local
indicator for affine nonconforming tetrahedra, not a certified 3D adaptive
solver.

## Decision

**Accepted** on 2026-11-22 as the basis for
[ADR-0009](../../adr/0009-tetra-nonconforming-error-estimator.md). All five
ADR-0008 open questions are resolved in §5. RFC-0001 through RFC-0005 and
ADR-0004 through ADR-0008 are not reopened; ADR-0003 seams remain frozen.
Implementation proceeds as **one 6-step plan** (plan 006) covering the
estimator, the guards, the adaptive loop, the five tests and the final
absence-of-change gate; no separate estimator or loop plan is needed.
