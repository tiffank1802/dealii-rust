---
id: RFC-0003
status: accepted
revision: 1
created: 2026-11-22
decided: 2026-11-22
author: carter-architect-local
adr: ADR-0006
plan: null
supersedes: []
related: [RFC-0001, RFC-0002, ADR-0004, ADR-0005]
ai-usage: ai-assisted
tags: [adaptivity, refinement, nonconforming, hanging-nodes, quadrilateral, q1]
---

# RFC-0003: Q1 nonconforming topology and constrained solve

**Status:** Accepted
**Revision:** 1
**Author:** carter-architect-local

> This RFC records the design accepted on 2026-11-22 for the next slice of the
> adaptivity workstream, following
> [RFC-0001](../0001-multi-level-nonconforming/README.md) / [ADR-0004](../../adr/0004-multi-level-nonconforming.md)
> and [RFC-0002](../0002-nonconforming-error-estimator/README.md) / [ADR-0005](../../adr/0005-nonconforming-error-estimator.md).
> It is a design decision only: no `src/`, `tests/`, `examples/` or plan file is
> changed here. The durable decision is [ADR-0006](../../adr/0006-q1-nonconforming-topology.md).

## Summary

Add an additive, quad-specific nonconforming mesh and refinement seam:
`NonconformingQuadMesh`, `NonconformingQuadRefinement` and
`NonconformingQuadRefinementHistory` in a new `src/nonconforming_quad.rs`,
paired with edge-midpoint hanging constraints and a constrained Q1 solve path.
The center vertex of a red-refined quad is an **ordinary interior DoF** and is
never a constraint slave. This RFC deliberately excludes the Q1 residual
estimator; that is reserved for RFC-0004 / ADR-0007 (plan 004).

## 1. Context and motivation

The roadmap's third priority is to generalise nonconforming topology and
constraints to other cell types and add a matching estimator
(`docs/RAPPORT_AVANCEMENT.md:55-60`). Q1 quadrilaterals are the natural next
target: the conforming quad stack is mature and already proves the key
interpolation fact on distorted cells.

- RFC-0001 §12 sets the guardrail "Triangles only; quads/tetra adaptivity
  deferred" (`docs/rfcs/0001-multi-level-nonconforming/README.md:281-292`,
  specifically `:283`).
- RFC-0002 §2 explicitly lists quads as OUT
  (`docs/rfcs/0002-nonconforming-error-estimator/README.md:66-78`), so neither
  the triangle mesh nor the triangle estimator covers this case.
- The reusable Q1 stack: `src/quad.rs` (bilinear map, validated convex cells,
  `:18-22,49-77,127-141`), `src/quad_refinement.rs` (uniform red refinement and
  exact Q1 prolongation, `:1-30,142-166`), `src/elliptic_quad.rs` (local and
  global diffusion-reaction assembly, `:24-80,92-126`), and
  `src/quadrature.rs::square_degree_5` (`:82`).
- `tests/quad_refinement.rs:92-143,145-161` already demonstrates that Q1 values,
  gradients and integrals survive four-child subdivision of a non-affine quad
  exactly. This is strong evidence that the midpoint constraint, unlike the
  center node, needs no special treatment.

The missing capability is *local* Q1 refinement with hanging nodes, multi-level
reuse and selective coarsening. The triangle seam type cannot represent four
vertices per cell, so a parallel type is required (§4).

## 2. Goals and non-goals

**IN (slice 1):**

- Convex, straight-edge Q1 quadrilaterals only.
- Local red refinement (four children per marked cell), multi-level edge-key
  reuse, unbalanced refinement allowed.
- Selective coarsening with all-or-nothing sibling groups and center cleanup.
- Edge-midpoint hanging constraints built on `AffineConstraints`, plus Q1
  prolongation and volume assembly for a constrained solve.
- `NonconformingQuadRefinementHistory` for multi-cycle level storage.
- Count-only `DofHandler::from_vertex_count` as the DoF seam.
- New test file with eight contract tests including a manufactured-solution
  convergence check on a distorted mesh.

**OUT (explicitly reserved or deferred):**

- **The Q1 residual estimator is OUT of this RFC.** It is reserved for
  RFC-0004 / ADR-0007 and plan 004; this RFC does not silently drop it. The two
  math risks (topology vs. non-affine flux quadrature) are kept in separate
  plans so failures are attributable.
- Mixed triangle/quad meshes; tetrahedra and 3D; curved or higher-order
  geometry; Neumann boundary terms; 2:1 neighbour balancing; Gmsh quad import;
  MPI/distributed execution; `hp`; new quadrature rules; persistent cell IDs;
  changes to RFC-0001, RFC-0002, ADR-0004 or ADR-0005.

## 3. Hardest failure mode and guards

**Primary silent-wrong outcome: constraining the center vertex.** The Q1 shape
values satisfy `N_i(½,½) = ¼` for all four corners (`src/quad.rs:18-22`), so
`u_center = ¼Σ corners` is the exact interpolation of one bilinear polynomial.
But after red refinement the center is an ordinary interior DoF shared by all
four children (`src/quad_refinement.rs:81-86`). If an implementer adds a
4-master hanging rule for it, the four children are locked to reproducing the
parent's single bilinear polynomial: refinement yields zero additional
approximation power while the solve returns finite, plausible numbers and all
existing tests still pass.

Guards:

- `NonconformingQuadMesh::validate()` returns `Err` if any hanging slave is in
  `center_vertices`.
- `NonconformingQuadRefinement::hanging_constraints()` re-checks before
  constructing rules, so the guard is not bypassable by a mutated mesh.
- There is **no** `QuadHangingNode::Center` variant. `QuadHangingNode.masters`
  is always `[VertexId; 2]`, matching the two-master rule shape in
  `src/nonconforming_refinement.rs:961-971`. `AffineConstraints::add` supports
  more masters (`src/constraints.rs:44-68`), which is exactly why the guard,
  not the API shape, must enforce this.

Secondary guards:

- **Non-midpoint hanging geometry → `Err`.** The public split maps are caller
  mutable (as in `src/nonconforming_refinement.rs:116-132`), and `validate()`
  in the P1 design checks only ranges and finiteness (`:143-195`). A vertex
  placed at `t = 0.4` along a master edge would receive the exact-looking
  `(u_a + u_b)/2` and be silently wrong. Validate affine-midpoint geometry
  (collinear and `|t − 0.5|` within tolerance) and require every active cell to
  pass `BilinearMap::new` (`src/quad.rs:49-77`).
- **Interface incidence mismatch → `Err` when the estimator arrives.** Every
  coarse interface leaf must have exactly one fine owner; zero or two owners
  must never be skipped. This mirrors the guard in
  `src/estimator.rs:188-192` and RFC-0002 §2-3
  (`docs/rfcs/0002-nonconforming-error-estimator/README.md:43-58,94-128`).

Explicitly **not** an `Err`: the normal-flux jump on a non-affine Q1 cell varies
along an edge because the Jacobian varies (`src/quad.rs:31-34,103-115`). A
midpoint-sampled jump is an approximation, to be documented as an indicator
approximation in RFC-0004, not a validation failure here.

## 4. Topology and data model

**Parallel `NonconformingQuadMesh`.** Reusing `NonconformingMesh` behind a quad
wrapper is not viable: its cells are hardcoded as `[VertexId; 3]`
(`src/nonconforming_refinement.rs:104-133`), so a wrapper would either fake
triangle cells or keep two competing sources of truth. Genericising over cell
arity would change frozen P1 types. The new type shares only the typed IDs from
`grid`, the existing `AffineConstraints` from `dofs`, and the local Q1
integrator from `assembly`.

Representation:

- `edge_splits: BTreeMap<(VertexId, VertexId), VertexId>` holds the four edge
  midpoints of each refined quad under canonical (sorted) keys, shared with a
  refined neighbour and reused across levels exactly as in RFC-0001 §2
  (`docs/rfcs/0001-multi-level-nonconforming/README.md:114-126`,
  `src/nonconforming_refinement.rs:228-265`). Unbalanced chains reuse keys
  recursively through the iterative visited-set walk
  (`src/nonconforming_refinement.rs:18-55`).
- One **interior center vertex** per refined quad, recorded privately on the
  transition as `introduced_centers: BTreeMap<CellId, VertexId>` (analogous to
  `introduced_midpoints`, `src/nonconforming_refinement.rs:221-224`) for
  coarsening, and on the mesh as a private `center_vertices: BTreeSet<VertexId>`
  (read-only accessor) for the §3 guard. On coarsening both maps are remapped
  with the vertex compaction, alongside `edge_splits` and `midpoint_parents`.
- `hanging: Vec<QuadHangingNode>` contains **edge midpoints only**. Center
  nodes are never slaves; they disappear with their parent, never constrained.
- Sibling group = exactly four children, all-or-nothing. Coarsening rejects a
  partial group, a child with descendants, or any surviving cell/constraint
  reference to a removed midpoint or center (RFC-0001 §8,
  `docs/rfcs/0001-multi-level-nonconforming/README.md:197-247`). Empty
  `refine`/`coarsen` markings are `Err` (RFC-0001 §11, `:273-279`).
- **No 2:1 balancing.** RFC-0001 §5 explicitly allows unbalanced refinement
  (`:165-171`; ADR-0004 `:60-61`). Q1 edges of bilinear cells are straight, so a
  level difference of *k* produces a chain of two-master midpoint rules whose
  values remain exact and which `AffineConstraints::close` already resolves
  iteratively (`src/constraints.rs:78-150`). Neighbour-splitting expansion adds
  complexity without correctness benefit and would contradict ADR-0004.
  Document the conditioning warning instead.
- **DoF seam.** One DoF per vertex, including hanging and center nodes.
  `DofHandler::from_vertex_count` remains sufficient (`src/dofs.rs:51-60,62-64`);
  no Q1 `DofHandler::new(&Mesh2)` exists, so no change to `dofs.rs` is needed.
  Connectivity accessors remain unavailable through the count-only constructor.

## 5. Bilinear trace correctness

Q1 shape values on `[0,1]²` (`src/quad.rs:18-22`) are
`N = [(1−ξ)(1−η), ξ(1−η), ξη, (1−ξ)η]`, and the bilinear map is
(`src/quad.rs:98-102`):

```
F(ξ,η) = a + ξ(b−a) + η[(d−a) + ξ((c−d)−(b−a))]
```

On every edge the `ξη` cross term vanishes:

```
F(ξ,0) = a + ξ(b−a)      F(1,η) = b + η(c−b)
F(ξ,1) = d + ξ(c−d)      F(0,η) = a + η(d−a)
```

Each edge is therefore a straight segment affinely parameterized, and the Q1
trace along it is affine in physical arclength: `u(F(ξ,0)) = (1−ξ)u_a + ξu_b`.
Consequences:

| Geometry | Midpoint constraint |
|---|---|
| (a) axis-aligned rectangle | `u_m = ½(u_a + u_b)` exact |
| (b) parallelogram | same, exact (affine map) |
| (c) general bilinear / trapezoid | same, exact — cross term vanishes on edges |

Quarter points and deeper chains remain exact through composed averages:
`0.5(u_a + 0.5(u_a+u_b)) = 0.75u_a + 0.25u_b`. Use chained two-master rules,
not a new weighted constraint type.

**No shape restriction beyond convex/nondegenerate** (`src/quad.rs:49-77`).
Curved geometry would break this: physical arclength midpoint would correspond
to a reference parameter `ξ* ≠ ½` and require `u_m = (1−ξ*)u_a + ξ*u_b`. Such
geometry is unrepresentable here — `QuadMesh` stores four vertices only
(`src/quad.rs:127-136`), `BilinearMap::new` enforces the bilinear map, and the
Gmsh 2.2 reader is first-order triangle-only (`src/gmsh22.rs:1,21`). Therefore
reject non-affine-midpoint input (§3) rather than generalise the constraint.

## 6. API and seam discipline

New private module `src/nonconforming_quad.rs`; one additive `mod` line in
`src/lib.rs` (mirroring `:25,29`) and one `pub use` line in `src/grid.rs`
(mirroring `:5-7`). No method is added to `QuadMesh`, `Mesh2` or
`NonconformingMesh`.

```rust
// src/nonconforming_quad.rs
pub struct QuadHangingNode {
    pub vertex: VertexId,
    pub masters: [VertexId; 2],
}

pub struct NonconformingQuadMesh {
    pub vertices: Vec<Point2>,
    pub cells: Vec<[VertexId; 4]>,
    pub parent_cells: Vec<CellId>,
    pub edge_splits: BTreeMap<(VertexId, VertexId), VertexId>,
    pub midpoint_parents: BTreeMap<VertexId, (VertexId, VertexId)>,
    pub hanging: Vec<QuadHangingNode>,
    center_vertices: BTreeSet<VertexId>, // private; read-only accessor
    pub boundary_edges: Vec<[VertexId; 2]>,
    pub boundary_vertices: Vec<VertexId>,
    pub original_vertices: usize,
}
impl NonconformingQuadMesh {
    pub fn validate(&self) -> Result<()>;
    pub fn center_vertices(&self) -> &BTreeSet<VertexId>;
}

pub struct NonconformingQuadRefinement { /* private provenance */ }
impl NonconformingQuadRefinement {
    pub fn new(parent: &QuadMesh, marked: &[CellId]) -> Result<Self>;
    pub fn refine(&self, marked: &[CellId]) -> Result<Self>;
    pub fn coarsen(&self, marked: &[CellId]) -> Result<Self>;
    pub fn mesh(&self) -> &NonconformingQuadMesh;
    pub fn children(&self, parent: CellId) -> Result<[CellId; 4]>;
    pub fn parent_cell(&self, child: CellId) -> Result<CellId>;
    pub fn hanging_constraints(&self) -> Result<AffineConstraints>;
    pub fn prolongate_q1(&self, values: &[f64]) -> Result<Vec<f64>>;
    pub fn assemble_poisson<F: Fn(Point2) -> f64>(
        &self, source: F,
    ) -> Result<(CsrMatrix, Vec<f64>)>;
}

pub struct NonconformingQuadRefinementHistory { /* base + transitions */ }
impl NonconformingQuadRefinementHistory {
    pub fn new(mesh: NonconformingQuadMesh) -> Self;
    pub fn try_new(mesh: NonconformingQuadMesh) -> Result<Self>;
    pub fn refine(&mut self, marked: &[CellId]) -> Result<()>;
    pub fn coarsen_last(&mut self) -> Result<()>;
    pub fn level(&self) -> usize;
    pub fn mesh(&self) -> &NonconformingQuadMesh;
    pub fn mesh_at(&self, level: usize) -> Result<&NonconformingQuadMesh>;
}
```

History signatures mirror the frozen P1 history
(`src/nonconforming_refinement.rs:1105-1175`). Volume assembly iterates active
cells directly through `elliptic_quad::diffusion_reaction_q1`
(`src/elliptic_quad.rs:24-80`) with `CooBuilder`; do **not** expose a
`QuadMesh` view of a nonconforming cell list, because `QuadMesh::new` would
infer false boundary edges from hanging interfaces (`src/quad.rs:138-140,192-200`).

**Seam discipline and frozen scope.** Grid owns the topology, `dofs` owns
constraints, `assembly` owns local integration; no seam inversion
(`docs/contracts/seams.md:8-21,35-43`). Frozen: `Mesh2`, `NonconformingMesh`,
`NonconformingRefinement` and its history, `DofHandler`, `AffineConstraints`,
`estimator::poisson_dirichlet`, `estimator::poisson_dirichlet_nonconforming`,
`mark_bulk`, all conforming Q1 paths (`QuadMesh`, `UniformRefinement`,
`quad_field`, `elliptic_quad`, `neumann_quad`), `RefinementHistory`, and all
P0-P2 tests/examples, including `examples/poisson_hanging.rs` and
`examples/poisson_nonconforming_adaptive.rs`. No new typed IDs, no persistent
IDs, no new quadrature tables (ADR-0002 provenance preserved). MSRV 1.70 (no
let-chains), `#![forbid(unsafe_code)]` (`src/lib.rs:5`), zero dependencies,
serial; overflow via `checked_mul`/`checked_add`, all arithmetic finite-checked.

## 7. Validation plan

New test file `tests/nonconforming_quad.rs`; names are illustrative,
assertions are the contract.

| Test | Assertion |
|---|---|
| `q1_center_node_never_becomes_constraint_slave` | After refining one quad into four, `hanging_constraints()?.close()` lists the center in `free_dofs()` and no rule has it as slave. Hand-injecting a 4-master center rule yields `Err` from `validate()`/`hanging_constraints()`. This kills the primary silent-wrong failure. |
| `q1_center_value_may_differ_from_corner_mean` | Craft a fine vector with center = corner mean + 0.3; `validate()` is `Ok`, `quad_field::evaluate` returns the crafted value at the center, and the constrained solve keeps that DoF free — proving the four children span more than the parent bilinear polynomial. |
| `q1_hanging_midpoint_is_exact_affine_trace_on_trapezoid` | Convex trapezoid `[(0,0),(2,0),(1.5,1),(0,1)]` with values `[1,4,9,16]`, one cell refined: slave `= ½(u_a+u_b)` to `1e-12` and equal to the coarse Q1 trace at the physical midpoint (`src/quad_field.rs:311-331`). Repeat on the distorted mesh of `tests/quad_refinement.rs:145-160`. |
| `q1_hanging_chain_exact_at_quarter_points` | Two-level unbalanced refinement; quarter-point slave reconstructs to `0.75u_a + 0.25u_b`; every original rule still satisfied after `close()`. |
| `q1_rejects_non_midpoint_hanging_geometry` | Move a fine-side node to `t = 0.4` along the master edge, and separately off the line → `Err` from `validate()`. |
| `q1_children_cover_parent_and_stay_convex` | Distorted parent: sum of child integrals equals parent to `1e-13`, every child passes `BilinearMap::new`, and `det J_child ≈ 0.25 · det J_parent` (mirror `tests/quad_refinement.rs:92-143`). |
| `q1_coarsen_guard_and_center_cleanup` | Partial sibling group → `Err`; all four marked → parent restored, center id gone, no unused-vertex failure from `src/quad.rs:189-191`. |
| `q1_manufactured_solution_converges_on_distorted_mesh` | `u = x²+y²`, `f = −4` on a trapezoid patch, three uniform levels; compute L² by **direct cell quadrature** with `square_degree_5()` (`src/quadrature.rs:82`), not `quad_field::evaluate`, whose tolerance projection can mask errors (`src/quad_field.rs:242-305`); per-level ratio in `(0.20, 0.35)` for L² (~0.25) and `(0.45, 0.60)` for the gradient seminorm; reconstructed vector satisfies hanging rules at `1e-12·(1+max|u|)`. |

The quality gate also verifies absence of change: `tests/nonconforming_*`,
`examples/poisson_hanging.rs`, `examples/poisson_nonconforming_adaptive.rs`,
the conforming estimator, `quad_refinement.rs` and `dofs.rs` must be untouched,
and no 4-master rule or `Center` hanging variant may appear.

## 8. Risks, alternatives and decision

**Risks.** (1) Center-node constraint — the primary silent-wrong outcome,
mitigated by the private `center_vertices` set, two `Err` guards and two
dedicated tests. (2) Non-midpoint hanging geometry in caller-mutated public
maps — mitigated by affine-midpoint validation. (3) There is **no conforming Q1
estimator** to differential-test against (`src/estimator.rs:1,30`), which is one
reason the estimator is deferred to RFC-0004 with an in-test fine-quadrature
reference. (4) Constraint row fill on deep unbalanced chains stays a documented
risk from RFC-0001 §13 (`docs/rfcs/0001-multi-level-nonconforming/README.md:294-319`).

| Option | Pros | Cons |
|---|---|---|
| Parallel `NonconformingQuadMesh` (chosen) | Four-vertex cells represented natively; frozen P1 paths untouched | Duplicated topology scaffolding and validation shape |
| Reuse `NonconformingMesh` behind a wrapper | No new mesh type | Hardcoded triangle cells (`src/nonconforming_refinement.rs:109`) force fake cells or two sources of truth |
| Genericise mesh over cell arity | One implementation | Changes frozen P1 types and violates additive-only ADR-0003 §3 |
| 4-master center constraint | Superficially symmetric with edge averages | Collapses the refined patch to the parent bilinear space; silently useless refinement — rejected |
| Enforce 2:1 neighbour balancing | Bounded interface chains | Contradicts RFC-0001 §5, adds neighbour-expansion state, no correctness benefit for straight Q1 edges — rejected |
| Curved/parametric geometry support | More general | Unrepresentable with four stored vertices; would need inverse-parameter constraints — rejected as premature |

**Trade-offs / impact.** Touches one new grid-seam module, two additive
one-line re-exports, one new test file and the decision/index docs. No seam,
ID, dependency or quadrature changes. Scope is deliberately narrow: a
constrained conforming-trace Q1 space on straight-edge quad meshes, not a
certified adaptive solver.

**Open questions.** None blocking. The convergence ratio bands in §7 are
documented conventions for the chosen manufactured problem; revisit only with
evidence from the planned test.

## Decision

**Accepted** on 2026-11-22 as the basis for
[ADR-0006](../../adr/0006-q1-nonconforming-topology.md). RFC-0001 and RFC-0002
are not reopened; ADR-0003 seams remain frozen. The Q1 residual estimator is
explicitly deferred to RFC-0004 / ADR-0007 (plan 004). Implementation is
sequenced by a separate plan.
