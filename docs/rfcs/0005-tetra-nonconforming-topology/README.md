---
id: RFC-0005
status: accepted
revision: 1
created: 2026-11-22
decided: 2026-11-22
author: carter-architect-local
adr: ADR-0008
plan: null
supersedes: []
related: [RFC-0001, RFC-0002, RFC-0003, RFC-0004, ADR-0004, ADR-0005, ADR-0006, ADR-0007]
ai-usage: ai-assisted
tags: [adaptivity, refinement, nonconforming, hanging-nodes, tetrahedron, tetra, 3d, p1]
---

# RFC-0005: Tetrahedral P1 nonconforming topology and constrained solve

**Status:** Accepted
**Revision:** 1
**Author:** carter-architect-local

> This RFC records the design accepted on 2026-11-22 for the 3D slice of the
> adaptivity workstream, following
> [RFC-0001](../0001-multi-level-nonconforming/README.md) / [ADR-0004](../../adr/0004-multi-level-nonconforming.md),
> [RFC-0002](../0002-nonconforming-error-estimator/README.md) / [ADR-0005](../../adr/0005-nonconforming-error-estimator.md),
> [RFC-0003](../0003-q1-nonconforming-topology/README.md) / [ADR-0006](../../adr/0006-q1-nonconforming-topology.md)
> and [RFC-0004](../0004-nonconforming-error-estimator-q1/README.md) / [ADR-0007](../../adr/0007-nonconforming-error-estimator-q1.md).
> It is a design decision only: no `src/`, `tests/`, `examples/` or plan file is
> changed here. The durable decision is
> [ADR-0008](../../adr/0008-tetra-nonconforming-topology.md).

## Summary

Add an additive, tetra-specific nonconforming mesh and refinement seam:
`NonconformingTetraMesh`, `NonconformingTetraRefinement` and
`NonconformingTetraRefinementHistory` in a new `src/nonconforming_tetra.rs`,
with eight-child red refinement, explicit face-split provenance, edge-midpoint
hanging constraints and a constrained P1 solve path. Eight-child red refinement
creates **only edge midpoints** — no face-interior node and no interior DoF — so
every hanging rule is a two-master average and the Q1 center trap does not
arise. This RFC deliberately excludes the tetrahedral residual estimator; that
is reserved for RFC-0006 / ADR-0009 (plan 006).

## 1. Context and motivation

The roadmap's third priority is to generalise nonconforming topology and
constraints to other cell types and add a matching estimator
(`docs/RAPPORT_AVANCEMENT.md:55-60`). Q1 quadrilaterals were delivered first
(RFC-0003 / ADR-0006 for topology, RFC-0004 / ADR-0007 for the indicator).
**3D tetrahedra are the remaining part of that priority**; this RFC covers the
topology and constrained solve half of it.

Earlier scope clauses do not block this work. They describe the scope of their
own RFCs, not a standing prohibition on a new decision:

- RFC-0001 §12 sets "Triangles only; quads/tetra adaptivity deferred"
  (`docs/rfcs/0001-multi-level-nonconforming/README.md:281-292`, specifically
  `:283`), which is why quad and tetra work each received a new RFC.
- RFC-0002 §2 lists tetrahedra and 3D as OUT
  (`docs/rfcs/0002-nonconforming-error-estimator/README.md:66-78`, specifically
  `:77`).
- RFC-0003 lists tetrahedra and 3D as OUT
  (`docs/rfcs/0003-q1-nonconforming-topology/README.md:82-91`, specifically
  `:88`).
- RFC-0004 §2 lists tetrahedra and 3D as OUT
  (`docs/rfcs/0004-nonconforming-error-estimator-q1/README.md:77-81`).

The conforming 3D stack is mature and reusable:

- `src/tetra.rs` — `TetMesh`, `AffineTet`, `BoundaryFaceId` and
  `BoundaryFaceGeometry` (`:29-43,324-334,355-547`); `TetMesh::new` validates
  face incidence and orientation (`:394-405`).
- `src/tetra_refinement.rs` — one global conforming **eight-child red
  refinement** (`:21-38,45-154`): four corner children plus four around the
  shortest octahedron diagonal (`:80-102,103-112`), with a canonical sorted
  face key `face_key` (`:16-19`), shared edge midpoints (`:56-79`) and an exact
  `prolongate_p1` (`:191-210`).
- `src/tetra_field.rs` (interpolation, mass matrix, projection, point location)
  and `src/elliptic_tetra.rs` (`diffusion_reaction_p1`, global `assemble`,
  `:79-146,148-194`).
- `src/quadrature.rs::tetra_degree_5` — a 4×4×4 Gauss-Duffy rule on the
  reference tetrahedron (`:102-140`), already used by the conforming assembly.
- `tests/tetra_refinement.rs:36-432` and `tests/elliptic_tetra.rs:30-393`
  demonstrate that affine data, volume and gradients survive eight-child
  subdivision, and that a 3D Poisson solve converges.

What is missing is *local* tetrahedral refinement with hanging nodes,
multi-level midpoint reuse, selective coarsening and explicit face-split
provenance. Neither the triangle seam type nor the quad seam type can represent
four-vertex cells **and** triangular boundary faces; a parallel type is
required (§4).

## 2. Goals and non-goals

**IN (plan 005):**

- Affine, nondegenerate P1 tetrahedra only; flat faces, no curved geometry.
- Local eight-child red refinement (four corners + four octahedron children per
  marked cell), multi-level edge-key reuse, unbalanced refinement allowed.
- Selective coarsening with all-or-nothing eight-child sibling groups and
  octahedron-diagonal / midpoint provenance cleanup.
- Explicit canonical `face_splits` set alongside `edge_splits`; reciprocal
  public-field validation in both directions.
- Edge-midpoint hanging constraints built on `AffineConstraints`, P1
  prolongation and direct volume assembly for a constrained solve.
- `NonconformingTetraRefinementHistory` for multi-cycle level storage.
- Count-only `DofHandler::from_vertex_count` as the DoF seam.
- New test file covering topology, constraints, reciprocal validation, the
  chains test, a manufactured-solution convergence check with L² by direct
  `tetra_degree_5()` quadrature, and a boundary-slave guard; plus a solve
  example using the established BC ordering.

**OUT (explicitly reserved or deferred):**

- **The tetrahedral residual estimator is OUT of this RFC.** It is reserved for
  RFC-0006 / ADR-0009 and plan 006; this RFC does not silently drop it. The
  estimator brings independent risks — face rather than edge incidence,
  per-side face-area scaling and quadrature non-vacuity — and is kept in a
  separate plan so failures are attributable. The topology slice must never
  reuse a conforming "face has exactly two incident cells" predicate (§3).
- Curved or higher-order geometry; face-centroid / 3-master hanging nodes;
  mixed cell types (tetra with triangle or quad); 2:1 neighbour balancing;
  hexahedra, wedges and prisms; `hp` adaptation; MPI/distributed execution.
- Coarsening-error estimators; variable diffusion or reaction coefficients;
  Neumann boundary residuals; Gmsh 3D import; persistent cell IDs.
- Changes to RFC-0001 through RFC-0004, ADR-0004 through ADR-0007, or any
  frozen P0-P2 / conforming Q1 path.

## 3. Hardest failure mode and guards

**Estimator-side, stated here even though the estimator is out of scope.** The
RFC-0002 §1 failure (`docs/rfcs/0002-nonconforming-error-estimator/README.md:35-64`,
specifically `:43-54`) is *amplified* in 3D. A conforming estimator builds
face→cell incidence and charges a jump only when a face has exactly two
incident cells. On a hanging face the coarse triangle `[a,b,c]` has **one**
incident active cell and its four sub-faces (derived from the three edge
midpoints) have one each. The 2D failure had two sub-edges; 3D has four
sub-faces, hence more ways to mis-pair. Every interface contribution falls
through as if it were a boundary, yielding a plausible under-estimate exactly
on the refined patch. A later estimator must derive roots from `face_splits`,
walk to leaves and return `Err` on any inconsistent incidence — never a
skipped contribution. This is recorded as an open question in ADR-0008 and is
the decision of RFC-0006, not of this RFC.

**Topology-side primary silent-wrong outcome: an inconsistent or
caller-mutated public split map.** The mesh fields are public, as in
`src/nonconforming_refinement.rs:104-133` and `src/nonconforming_quad.rs:271-292`.
Two distinct holes must be closed:

- **Reciprocal validation.** Deriving constraints or interfaces from
  `edge_splits`/`face_splits` while validating only `hanging` leaves a
  hand-built mesh with split maps populated and `hanging` empty producing a
  finite, wrong answer. `validate()` must check every cross-field invariant in
  **both** directions, and `hanging_constraints()` must re-run `validate()`
  (a previously validated mesh can be mutated). This is the lesson of the Q1
  plan review: the direction the API happens to write is not sufficient.
- **Explicit `face_splits` is necessary, not derivable.** A face whose three
  edges are all split is **not** necessarily a split face: three edge-neighbours
  may refine without any face-neighbour refining, leaving the face unsplit.
  Conversely, a face in `face_splits` must have all three edges in
  `edge_splits`, because refining a tetra splits all three edges of each of its
  faces. Validate that one direction only; do not assert the converse.

Secondary guards:

- **True affine midpoint for every hanging slave → `Err` otherwise.** A vertex
  at `t = 0.4` along a master edge would receive the exact-looking
  `½(u_a+u_b)` and be silently wrong. Check collinearity and `|t − 0.5|`
  within tolerance, require the midpoint to be a key of `edge_splits`, and
  require every active cell to pass `AffineTet::new` (`src/tetra.rs:43`).
- **All-or-nothing sibling groups → `Err` on partial groups**, on a child with
  descendants, and on any surviving cell or constraint reference to a removed
  midpoint; empty `refine`/`coarsen` markings are `Err` (RFC-0001 §8 and §11,
  `docs/rfcs/0001-multi-level-nonconforming/README.md:197-247,273-279`).
- **Boundary vertex used as a hanging slave → `Err`** in the solve example
  before adding a Dirichlet rule, exactly as in ADR-0007 D3
  (`docs/adr/0007-nonconforming-error-estimator-q1.md:99-124`). This
  intersection is reachable in a **library-built 3D mesh**, not only through
  caller mutation: a tetra edge on the physical domain boundary can stay active
  in an unrefined neighbour, and refining one side makes its midpoint both a
  boundary vertex and a hanging slave. The step-8 example therefore marks
  interior cells only (`examples/poisson_tetra_nonconforming_adaptive.rs:14-19`);
  `tests/nonconforming_tetra.rs` test 8
  (`tetra_solve_example_rejects_boundary_hanging_slave`, `:981-1025`) builds
  `NonconformingTetraRefinement::new(&TetMesh::unit_cube(2), &[CellId(0)])`,
  finds boundary slaves and asserts `Err` before any Dirichlet rule in both the
  implicit and explicitly injected cases. The ADR-0007 D3 guard stays mandatory;
  this case must not be treated as impossible.

**There is no Q1 center trap here.** Eight-child red refinement creates six new
vertices per tetra, all edge midpoints (`src/tetra_refinement.rs:74-79`). The
octahedron is split by a diagonal joining two *opposite existing edge
midpoints* (`:80-102`), and the four central children use only those midpoint
vertices (`:103-112`). There is no face-centroid node and no vertex in the
interior of the refined patch. `face_key` (`:16-19`) and the four sub-faces
(`:134`) are built from edge midpoints alone. Consequently every new vertex is
a boundary trace of the parent P1 polynomial, every rule is two-master, and no
"interior DoF must stay free" guard is needed. `AffineConstraints::add` accepts
arbitrary master counts (`src/constraints.rs:44-68`); the absence of a
3-master variant is a deliberate scope decision (§4), not an API limitation.

## 4. Topology and data model

**Parallel `NonconformingTetraMesh`.** Reusing `NonconformingMesh` behind a
wrapper is not viable: its cells are hardcoded as `[VertexId; 3]`
(`src/nonconforming_refinement.rs:104-133`, specifically `:109`); reusing
`NonconformingQuadMesh` is equally impossible (`:271-292`, cells at `:275`).
Genericising over cell arity would change frozen P1/Q1 types and violate
additive-only ADR-0003 §3. The new type shares only the typed IDs from `grid`,
`AffineConstraints` from `dofs` and the local tetra integrator from `assembly`.

No `TetMesh` view over a nonconforming cell list is provided: `TetMesh::new`
derives boundary faces as faces with a single incidence
(`src/tetra.rs:410-414`), so a coarse face at a hanging interface would be
reported as an *exterior* face. This is the 3D analogue of the ADR-0003 rule
forbidding a `Mesh2` view over nonconforming lists, and it is a concrete
wrong-answer path, not a style preference.

Representation:

- `vertices: Vec<Point3>`: original vertices followed by edge midpoints,
  compacted on coarsening.
- `cells: Vec<[VertexId; 4]>`: active (leaf) cells only; `parent_cells:
  Vec<CellId>` parallel level-scoped provenance, not a self-parent pointer and
  not a cell level (RFC-0001 §1, `:54-113`).
- `edge_splits: BTreeMap<(VertexId, VertexId), VertexId>`: canonical sorted
  vertex pair → midpoint, the single source of truth for the six edge
  midpoints of a refined tetra, shared with refined neighbours and reused
  across levels (RFC-0001 §2, `:114-126`). `edge_midpoint_parents:
  BTreeMap<VertexId, (VertexId, VertexId)>` is its inverse by master pair;
  both directions are validated (§3).
- `face_splits: BTreeSet<[VertexId; 3]>`: canonical **sorted 3-tuple** keys of
  faces adjacent to a refined tetra. It is explicit because it is not
  derivable from `edge_splits` (§3). Every face in `face_splits` must have its
  three canonical edge keys present in `edge_splits`; the converse is
  deliberately not enforced.
- Sub-faces are **derived**, not stored: for a split face `[a,b,c]` with
  midpoints `ab`, `bc`, `ca`, the four children are `[a,ab,ca]`, `[ab,b,bc]`,
  `[ca,bc,c]` and `[ab,bc,ca]` (`src/tetra_refinement.rs:134`). The walk is
  iterative with a visited set so unbalanced chains cannot exhaust the stack
  or loop on a malformed split map (RFC-0001 §3, `:128-156`).
- `hanging: Vec<TetraHangingNode>` contains **edge midpoints only**; there is
  no `Face` variant and no 3-master rule (§3).
- Boundary: `boundary_faces: Vec<[VertexId; 3]>` and `boundary_vertices`,
  inherited from parent face provenance rather than inferred from active-cell
  incidence. Reuse `tetra::BoundaryFaceGeometry` (`src/tetra.rs:329-334,
  524-546`) for outward normal, points and area; no new geometry type.
- Sibling group = exactly eight children, all-or-nothing, stored privately as
  `BTreeMap<CellId, [CellId; 8]>`; coarsening also tracks the octahedron
  diagonal and the midpoints newly introduced by that group so a midpoint
  reused from an earlier level survives the coarsening of one neighbour.
- **No 2:1 neighbour balancing.** RFC-0001 §5 allows unbalanced refinement
  (`:165-171`; ADR-0004 `:60-61`). Tetra faces are flat, so chained midpoint
  rules stay exact and `AffineConstraints::close` resolves them iteratively
  (`src/constraints.rs:78-150`). Neighbour expansion adds state without a
  correctness benefit; document the constraint-row-fill risk instead
  (RFC-0001 §13, `:294-319`).
- **DoF seam.** One DoF per vertex, including hanging midpoints.
  `DofHandler::from_vertex_count` remains sufficient (`src/dofs.rs:51-60`);
  `dofs.rs` is unchanged and connectivity accessors remain unavailable through
  the count-only constructor.

## 5. P1 trace correctness

For an affine tetrahedron the map is linear, so the P1 shape functions are the
barycentric coordinates and `u(x) = Σ λᵢ(x) uᵢ` with `λᵢ(vⱼ) = δᵢⱼ`. Tetra
faces are always flat triangles — unlike the bilinear quads of RFC-0003 there
is no `ξη` cross term (`src/quad.rs:98-102`) — so all new vertices lie in the
affine span of their masters.

| New vertex | Barycentric coordinate on parent | Constraint | Exact? |
|---|---|---|---|
| Edge midpoint `m = ½(a+b)` | `λ_a = λ_b = ½` | `u_m = ½(u_a+u_b)` | yes |
| Face-interior centroid (out of scope) | `λ_a = λ_b = λ_c = ⅓` | `u_m = ⅓(u_a+u_b+u_c)` | yes, but no such node is created |

Chained quarter points remain exact through composed averages:
`½(u_a + ½(u_a+u_b)) = 0.75u_a + 0.25u_b`. Use chained two-master rules, not a
new weighted constraint type. Do **not** rely on midpoint ids being larger than
their masters' ids: coarsening compaction can give a master a higher id than a
midpoint it masters. Both `AffineConstraints::close` and
`NonconformingTetraRefinement::prolongate_p1` resolve chains in topological
order from the midpoint-parent graph with an iterative ready set, so a master is
applied before its slave, a level-*k* chain transfers by composition, a cycle is
`Err`, and correctness is independent of raw index and rule order
(`NonconformingTetraRefinement::prolongate_p1`,
`src/nonconforming_tetra.rs:1193-1255` — indegree/ready set at `:1205-1225`
and ready-set insertion at `:1241-1248`; `AffineConstraints::close`,
`src/constraints.rs:70-150`; RFC-0001 §7,
`docs/rfcs/0001-multi-level-nonconforming/README.md:188-196`).

The octahedron diagonal choice does **not** affect face splitting: "Shared
parent faces are split into the same four triangles regardless of that choice"
(`src/tetra_refinement.rs:25-26`; the four sub-faces are built at `:134`). Face
topology is therefore canonical and constraints are consistent across
neighbours that select different diagonals for their own octahedra. No
restriction beyond the existing nondegeneracy/orientation check
(`AffineTet::new`, `src/tetra.rs:43`) is needed; there is no curved-geometry
exception to reject because the representation stores four vertices and an
affine map only.

## 6. API and seam discipline

New private module `src/nonconforming_tetra.rs`; one additive `mod` line in
`src/lib.rs` (mirroring `:25,35`) and one `pub use` line in `src/grid.rs`
(mirroring `:5-8`). No method is added to `TetMesh`, `Mesh2`,
`NonconformingMesh` or `NonconformingQuadMesh`.

```rust
// src/nonconforming_tetra.rs
pub struct TetraHangingNode {
    pub vertex: VertexId,
    pub masters: [VertexId; 2], // edge midpoints only; no Face variant
}

pub struct NonconformingTetraMesh {
    pub vertices: Vec<Point3>,
    pub cells: Vec<[VertexId; 4]>,
    pub parent_cells: Vec<CellId>,
    pub edge_splits: BTreeMap<(VertexId, VertexId), VertexId>,
    pub edge_midpoint_parents: BTreeMap<VertexId, (VertexId, VertexId)>,
    pub face_splits: BTreeSet<[VertexId; 3]>,
    pub hanging: Vec<TetraHangingNode>,
    pub boundary_faces: Vec<[VertexId; 3]>,
    pub boundary_vertices: Vec<VertexId>,
    pub original_vertices: usize,
}
impl NonconformingTetraMesh {
    pub fn validate(&self) -> Result<()>;
}

pub struct NonconformingTetraRefinement { /* private provenance */ }
impl NonconformingTetraRefinement {
    pub fn new(parent: &TetMesh, marked: &[CellId]) -> Result<Self>;
    pub fn mesh(&self) -> &NonconformingTetraMesh;
    pub fn refine(&self, marked: &[CellId]) -> Result<Self>;
    pub fn coarsen(&self, marked: &[CellId]) -> Result<Self>;
    pub fn children(&self, parent: CellId) -> Result<[CellId; 8]>;
    pub fn parent_cell(&self, child: CellId) -> Result<CellId>;
    pub fn parent_boundary_face(&self, child: BoundaryFaceId) -> Result<BoundaryFaceId>;
    pub fn hanging_constraints(&self) -> Result<AffineConstraints>;
    pub fn prolongate_p1(&self, values: &[f64]) -> Result<Vec<f64>>;
    pub fn assemble_poisson<F: Fn(Point3) -> f64>(
        &self, source: F,
    ) -> Result<(CsrMatrix, Vec<f64>)>;
}

pub struct NonconformingTetraRefinementHistory { /* base + transitions */ }
impl NonconformingTetraRefinementHistory {
    pub fn new(mesh: NonconformingTetraMesh) -> Self;
    pub fn try_new(mesh: NonconformingTetraMesh) -> Result<Self>;
    pub fn level(&self) -> usize;
    pub fn mesh(&self) -> &NonconformingTetraMesh;
    pub fn mesh_at(&self, level: usize) -> Result<&NonconformingTetraMesh>;
    pub fn refine(&mut self, marked: &[CellId]) -> Result<()>;
    pub fn coarsen_last(&mut self) -> Result<()>;
}
```

History signatures mirror the frozen P1 history
(`src/nonconforming_refinement.rs:1100-1178`). Volume assembly iterates active
cells through `elliptic_tetra::diffusion_reaction_p1`
(`src/elliptic_tetra.rs:79-146`) with identity diffusion, zero reaction and a
`CooBuilder`, as the P1 path does at
`src/nonconforming_refinement.rs:1012-1044`; the source is sampled with
`tetra_degree_5()` (`src/quadrature.rs:113-140`).

**Seam discipline and frozen scope.** Grid owns the topology, `dofs` owns
constraints, `assembly` owns local integration; no grid→assembly inversion
(`docs/contracts/seams.md:8-21,35-43`). Frozen: `Mesh2`, `NonconformingMesh`,
`NonconformingRefinement` and its history, `TetMesh`, `UniformRefinement` in
`src/tetra_refinement.rs`, `tetra_field`, `elliptic_tetra`, `DofHandler`,
`AffineConstraints`, every function in `estimator.rs` (including
`poisson_dirichlet`, `poisson_dirichlet_nonconforming`,
`poisson_dirichlet_nonconforming_q1` and `mark_bulk`), all conforming Q1 paths,
`RefinementHistory`, and all P0-P2 tests and examples. No new typed IDs, no
persistent IDs, no new quadrature tables (ADR-0002 provenance preserved). MSRV
1.70 (no let-chains), `#![forbid(unsafe_code)]` (`src/lib.rs:5`), zero
dependencies, serial; overflow via `checked_mul`/`checked_add`, all arithmetic
finite-checked. Comments and repository text in English.

## 7. Validation plan

New test file `tests/nonconforming_tetra.rs`; names are illustrative,
assertions are the contract. The estimator-side tests are explicitly **not**
in this plan (RFC-0006 scope).

| Test | Assertion |
|---|---|
| `tetra_hanging_midpoint_is_exact_affine_trace_and_geometry_checked` | Split one tetra of a skew two-cell patch; all six midpoints satisfy `u_m = ½(u_a+u_b)` to `1e-12` and match the coarse affine trace at the physical midpoint. Move one slave to `t = 0.4` along its master edge, and separately off the line → `Err` from `validate()`. |
| `tetra_no_extra_interior_slave_after_eight_child_refinement` | After refining one tetra into eight, `hanging.len()` equals the number of split edges, every slave is a real parent-edge midpoint and no slave lies in the interior of the refined patch; `hanging_constraints()?.close().free_dofs()` retains all four original corners. Hand-injecting a 3-master rule (or any rule targeting a vertex not in `edge_splits`) yields `Err`. This kills the Q1-center-class failure adapted to 3D. |
| `tetra_split_maps_are_reciprocal_and_face_split_needs_three_edges` | Mutate each public field independently: `face_splits` entry without all three `edge_splits` keys → `Err`; `edge_splits` entry without a matching `edge_midpoint_parents` entry → `Err` and the reverse → `Err`; a hanging slave absent from `edge_splits` → `Err`. Assert the non-converse: three edges split with no face neighbour refined is **accepted** and the face is not in `face_splits`. |
| `tetra_constraints_close_resolves_edge_chains` | Two-level unbalanced refinement; a quarter-point slave reconstructs to `0.75u_a + 0.25u_b`; every original rule remains satisfied after `close()`, and deep chains terminate (mirror `tests/nonconforming_multilevel.rs:585-663`). |
| `tetra_children_cover_parent_and_preserve_affine_data` | Eight children of a distorted parent: sum of child volumes equals the parent to `1e-13`, every child passes `AffineTet::new`, and an affine field has identical values and gradients on parent and children (mirror `tests/tetra_refinement.rs:36-83,128-182`). |
| `tetra_coarsen_guard_and_midpoint_cleanup` | Partial sibling group → `Err`; all eight marked → parent restored, newly introduced midpoint ids gone, reused interface midpoints survive, and no unused-vertex failure from `TetMesh::new` (`src/tetra.rs:407-409`). |
| `tetra_manufactured_solution_converges_by_direct_quadrature` | `u = x²+2y²+3z²` on a skewed tetra patch, several refinement levels; solve with hanging + Dirichlet rules in one `AffineConstraints` builder, `close` → `condense` → CG → `reconstruct` (ADR-0007 D3, `examples/poisson_q1_nonconforming_adaptive.rs:60-94`). Compute L² per cell by **direct tetra quadrature** with `tetra_degree_5()` (`src/quadrature.rs:113-140`) through `AffineTet::map` and `tetra::shape_values` (`src/tetra.rs:29-33,100-102`), not `tetra_field::evaluate`; assert a decreasing ratio in a documented band near `0.25` for P1 under h-halving. Reconstructed values satisfy every hanging rule at `1e-12·(1+max|u|)`. |
| `tetra_solve_example_rejects_boundary_hanging_slave` | Refine a corner of `TetMesh::unit_cube(2)` with the library API: a midpoint is both a boundary vertex and a hanging slave, so the example returns `Err` before adding Dirichlet rules. Also inject an explicit boundary slave and assert the same `Err` (no dropped rule, no duplicate slave); before that injection the interior-only refinement passes the guard with `&[]` (`tests/nonconforming_tetra.rs:1008-1009`), so the injected failure is non-vacuous. This is a library-reachable 3D case, not a caller-only defect (`examples/poisson_tetra_nonconforming_adaptive.rs:14-19`; `tests/nonconforming_tetra.rs` test 8) — ADR-0007 D3. |

The quality gate also verifies absence of change: `tests/nonconforming_*`,
`tests/tetra*`, `examples/poisson_nonconforming_adaptive.rs`, every function in
`src/estimator.rs`, `src/tetra_refinement.rs` and `src/dofs.rs` must be
untouched, and no 3-master rule or `Face` hanging variant may appear.

**Deferred to RFC-0006 (plan 006), not omitted here:**
`tetra_estimator_counts_hanging_face_jump` (aware vs. interface-blind clone,
clearing `face_splits`, `edge_splits`, `hanging` and `edge_midpoint_parents`
together, asserting `eta_aware > 1.01 · eta_blind`),
`tetra_estimator_rejects_inconsistent_interface_incidence`,
`tetra_estimator_reference_exercises_varying_source` (non-vacuity by temporary
mutation), and the estimator-driven adaptive example.

## 8. Risks, alternatives and decision

**Risks.** (1) Eight-child bookkeeping is the largest implementation surface:
octahedron diagonal selection, four corner children and provenance must all be
recorded so coarsening restores the original tetra; mitigated by reusing
`src/tetra_refinement.rs:80-112` and by all-or-nothing sibling groups.
(2) Explicit `face_splits` is easy to omit or to derive incorrectly from edge
splits; mitigated by §3's one-directional invariant and a dedicated test.
(3) There is no interior node, so the Q1 center trap cannot occur; the guard
test pins this down rather than assuming it. (4) There is **no convergent
nonconforming tetra reference** to differential-test against, and no conforming
tetra estimator yet (`src/estimator.rs` is P1-triangle/Q1-quad only), which is
one reason the indicator is deferred to RFC-0006 with an in-test reference.
(5) Constraint row fill on deep unbalanced chains stays a documented risk from
RFC-0001 §13 (`docs/rfcs/0001-multi-level-nonconforming/README.md:294-319`).

| Option | Pros | Cons |
|---|---|---|
| Parallel `NonconformingTetraMesh` (chosen) | Native four-vertex cells and triangular boundary faces; frozen P1/Q1 paths untouched | Duplicated topology scaffolding; three meshes kept aligned by review |
| Reuse `NonconformingMesh` behind a wrapper | No new mesh type | Hardcoded `[VertexId; 3]` cells (`src/nonconforming_refinement.rs:109`) force fake cells or two sources of truth |
| Reuse `NonconformingQuadMesh` behind a wrapper | No new mesh type | Hardcoded `[VertexId; 4]` cells (`src/nonconforming_quad.rs:275`) and no face representation |
| Genericise meshes over cell arity | One implementation | Changes frozen P1/Q1 types and violates additive-only ADR-0003 §3 |
| Face-centroid node with 3-master constraint | Superficially symmetric with Q1 centers | No such node exists in eight-child red refinement; adds topology and validation for no benefit — rejected (reserved) |
| Derive `face_splits` from edge splits | Less state | Three split edges do not imply a split face; silently misclassifies interfaces — rejected |
| Enforce 2:1 neighbour balancing | Bounded interface chains | Contradicts RFC-0001 §5, needs neighbour-expansion state, no correctness benefit for flat faces — rejected |

**Trade-offs / impact.** Touches one new grid-seam module, two additive one-line
re-exports, one new test file, one solve example and the decision/index docs.
No seam, ID, dependency or quadrature changes. Scope is deliberately narrow: a
constrained conforming-trace P1 space on affine tetra meshes, not a certified
adaptive 3D solver.

**Open question for RFC-0006.** The face-level residual estimator is reserved
and undecided here: whether the constant normal flux on flat P1 faces admits a
closed-form term or still needs face quadrature; how to charge the coarse and
fine sides with face-area scaling; and the exact incidence guards that prevent
a conforming two-incident-face predicate from skipping hanging faces. RFC-0006
must also decide how an indicator-driven loop handles boundary-adjacent marks:
the current solve rejects the boundary-slave intersection (§3), so the loop is
either restricted to interior marks or the guard is relaxed to skip Dirichlet
on boundary slaves whose chains terminate in Dirichlet masters. ADR-0008
records these questions without choosing an answer.

> **Resolved by [RFC-0006](../0006-tetra-nonconforming-error-estimator/README.md)
> / [ADR-0009](../../adr/0009-tetra-nonconforming-error-estimator.md).**

## Decision

**Accepted** on 2026-11-22 as the basis for
[ADR-0008](../../adr/0008-tetra-nonconforming-topology.md). RFC-0001 through
RFC-0004 and ADR-0004 through ADR-0007 are not reopened; ADR-0003 seams remain
frozen. The tetrahedral residual estimator is explicitly deferred to
RFC-0006 / ADR-0009 (plan 006). Implementation is sequenced by a separate plan.
