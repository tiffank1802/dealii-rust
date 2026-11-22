---
id: RFC-0007
status: accepted
revision: 1
created: 2026-11-22
decided: 2026-11-22
author: carter-architect-local
adr: ADR-0010
plan: null
supersedes: []
related: [RFC-0001, RFC-0002, RFC-0003, RFC-0004, RFC-0005, RFC-0006, ADR-0004, ADR-0005, ADR-0006, ADR-0007, ADR-0008, ADR-0009]
ai-usage: ai-assisted
tags: [adaptivity, refinement, nonconforming, hanging-nodes, hexahedron, hex, q1, 3d, conforming-foundation]
---

# RFC-0007: Hexahedral Q1 3D conforming foundation and nonconforming topology

**Status:** Accepted
**Revision:** 1
**Author:** carter-architect-local

> This RFC records the design accepted on 2026-11-22 for the hexahedral Q1 cell
> family, following
> [RFC-0001](../0001-multi-level-nonconforming/README.md) / [ADR-0004](../../adr/0004-multi-level-nonconforming.md),
> [RFC-0002](../0002-nonconforming-error-estimator/README.md) / [ADR-0005](../../adr/0005-nonconforming-error-estimator.md),
> [RFC-0003](../0003-q1-nonconforming-topology/README.md) / [ADR-0006](../../adr/0006-q1-nonconforming-topology.md),
> [RFC-0004](../0004-nonconforming-error-estimator-q1/README.md) / [ADR-0007](../../adr/0007-nonconforming-error-estimator-q1.md),
> [RFC-0005](../0005-tetra-nonconforming-topology/README.md) / [ADR-0008](../../adr/0008-tetra-nonconforming-topology.md)
> and [RFC-0006](../0006-tetra-nonconforming-error-estimator/README.md) / [ADR-0009](../../adr/0009-tetra-nonconforming-error-estimator.md).
> It is a design decision only: no `src/`, `tests/`, `examples/` or plan file is
> changed here. The durable decision is
> [ADR-0010](../../adr/0010-hex-q1-nonconforming-topology.md).
> One RFC/ADR pair covers **two** implementation plans: plan 007 builds the
> missing conforming hexahedral foundation, plan 008 adds the nonconforming
> topology and constrained solve on top of it.

## Summary

Add the hexahedral Q1 cell family from scratch. Unlike tetrahedra before
RFC-0005, there is no conforming hex code to extend: plan 007 must first provide
`src/hex.rs` (eight-vertex trilinear geometry and `HexMesh`), a 27-point tensor
Gauss rule, one conforming eight-child refinement with exact Q1 prolongation,
and conforming Poisson assembly. Plan 008 then adds an additive
`src/nonconforming_hex.rs` with local eight-child refinement, explicit edge and
face split provenance, **two-master edge-midpoint** and **four-master
face-centre** constraints, and an ordinary free cell centre. General
trilinearly mapped convex hexes are in scope from the start; affine-only cells
are rejected because they would hide the primary constraint-shape bug. The
residual estimator is deliberately deferred to the planned RFC-0008 /
ADR-0011 (plan 009), which is not yet commissioned.

## 1. Context and motivation

The roadmap's third priority is to generalise nonconforming topology and
constraints to other cell types and add a matching estimator
(`docs/RAPPORT_AVANCEMENT.md:55-60`, `PLAN_IMPLEMENTATION.md:124-128,168-173`).
Triangles (RFC-0001/0002), Q1 quadrilaterals (RFC-0003/0004) and tetrahedra
(RFC-0005/0006) are covered; hexahedra are the remaining cell family before any
`hp` work.

**The starting fact that shapes this RFC: there is no hexahedral code anywhere
in the repository.** `grep -i hex src/ tests/ examples/` returns zero matches.
`src/lib.rs:25-36` lists no hex module; `src/quadrature.rs:80-140` provides
square and tetrahedral rules only. This is fundamentally different from the
tetrahedral precedent: before plan 005 the conforming stack already existed —
`src/tetra.rs` (`TetMesh`, `AffineTet`), `src/tetra_refinement.rs:21-154` (one
global eight-child red refinement with exact `prolongate_p1` at `:191-210`),
`src/quadrature.rs:113-140` (`tetra_degree_5()`), and
`src/elliptic_tetra.rs:79-146` (diffusion-reaction assembly). RFC-0005 could
therefore be a thin additive nonconforming layer
(`docs/rfcs/0005-tetra-nonconforming-topology/README.md:68-91`). For hexes the
conforming foundation is not free and must be built first.

The two existing precedents still determine the design:

- **Q1 2D** supplies the geometry and centre-node lesson: a validated convex
  bilinear map (`src/quad.rs:18-22,30-121`, convexity/orientation check at
  `:49-77`), uniform red refinement with exact Q1 prolongation
  (`src/quad_refinement.rs:15-30,40-114,148-166`), and
  `NonconformingQuadMesh` with a private `center_vertices` set that forbids any
  rule constraining the interior centre (`src/nonconforming_quad.rs:248-292,
  402-406`; `docs/adr/0006-q1-nonconforming-topology.md:70-99`). The
  centre of a red-refined cell is an ordinary interior DoF, even though the
  four-corner average is its exact Q1 interpolation.
- **Tetra 3D** supplies the topology and validation lesson: explicit canonical
  `face_splits`, iterative interface walks, and reciprocal public-field
  validation in both directions (`src/nonconforming_tetra.rs:100-121,136-276,
  437-498`; `docs/adr/0008-tetra-nonconforming-topology.md:99-126`). A boundary
  vertex can be a hanging slave in a library-built 3D mesh
  (`docs/adr/0008-tetra-nonconforming-topology.md:201-212`), so the solve-side
  boundary-slave guard must stay strict.

Earlier scope clauses do not block this work; they describe the scope of their
own decisions. RFC-0003 lists tetrahedra and 3D as OUT
(`docs/rfcs/0003-q1-nonconforming-topology/README.md:82-91`), RFC-0005 lists
hexahedra, wedges and prisms as OUT
(`docs/rfcs/0005-tetra-nonconforming-topology/README.md:113-127,253-267`), and
RFC-0006 does the same (`docs/rfcs/0006-tetra-nonconforming-error-estimator/README.md:125-137`).
A new decision is the established way to extend coverage.

## 2. Goals and non-goals

**IN (plan 007 — conforming foundation):**

- New `src/hex.rs`: eight-vertex general trilinearly mapped convex hexes,
  `shape_values(Point3) -> [f64; 8]`, map/Jacobian/determinant, `HexMesh` with
  canonical boundary faces and `HexMesh::unit_cube(n)`.
- Additive `quadrature::hex_degree_5()`: a 3×3×3 tensor-product Gauss rule with
  27 `QuadraturePoint3` points, reusing `line_degree_5()`.
- Private `src/hex_refinement.rs`: one global conforming eight-child refinement
  with shared dyadic vertices, exact Q1 prolongation and volume conservation.
- Conforming `src/elliptic_hex.rs`: Q1 volume stiffness and load assembly for
  Poisson-Dirichlet, split by cell family under `docs/contracts/seams.md:40-48`.
- Ten named geometry, quadrature, refinement, trace and convergence tests
  (§7), including a private warped-face area/normal helper for the future
  estimator.

**IN (plan 008 — nonconforming topology and constrained solve):**

- Local eight-child refinement of marked hexes, multi-level dyadic vertex
  reuse, unbalanced chains allowed, selective coarsening with all-or-nothing
  eight-child sibling groups.
- Explicit canonical `edge_splits: BTreeMap<(VertexId, VertexId), VertexId>`
  and `face_splits: BTreeSet<[VertexId; 4]>`; sub-faces derived, not stored.
- **Two-master** edge-midpoint slaves and **four-master** face-centre slaves,
  with the cell centre always free; `HexHangingNode` has an `Edge` and a `Face`
  variant only.
- Bidirectional `validate()` across all public fields and re-derived topology;
  `AffineConstraints` solve path, exact Q1 prolongation, a solve example with
  the strict boundary-slave guard, and four named contract tests (§7).

**OUT (explicitly deferred or rejected):**

- **The hex residual estimator is OUT of this RFC.** It is reserved for the
  *planned* RFC-0008 / ADR-0011 (plan 009), which is not yet commissioned. Its
  independent risks — split-face incidence, per-side face-area scaling on
  non-planar faces, and quadrature non-vacuity — are kept in a separate plan so
  failures are attributable. Split-face area/normal support in plan 007 is a
  private helper only; no estimator function is added here.
- Curved or higher-order geometry, wedges/prisms/pyramids, mixed cell types,
  general polyhedral meshes, `hp` adaptation, MPI/distributed execution.
- 2:1 neighbour balancing; Gmsh hex import; permanent or path-based IDs;
  variable diffusion/reaction coefficients; Neumann residual terms.
- New typed IDs in `grid`, new traits, new dependency crates, seam rework,
  changes to RFC-0001 through RFC-0006 or ADR-0004 through ADR-0009, and
  changes to any frozen P0-P2 / conforming path.

## 3. Hardest failure mode and guards

**Primary silent-wrong outcome: a C0 crack on a one-sided split face.** The
most likely error is treating the face centre as a two-master edge-style slave
(or skipping the split face entirely) while the edge midpoints are correct. On
a general bilinear Q1 face the face centre is the average of the **four face
corners**; a two-diagonal-corner average is different. The fine sub-faces then
disagree with the coarse trace in the face interior while matching on all four
edges — the solve returns finite, plausible numbers with a real discontinuity,
and a convergence test on a structured affine patch still passes because on a
parallelogram face the two averages coincide (`a + c = b + d`). This is why
general trilinear geometry and a non-parallelepiped test are mandatory, not
optional polish.

A second, related trap is the Q1 2D centre-node failure one level up: imposing
an exact eight-corner average on the **cell centre** would collapse the refined
patch back to the parent Q1 space and make refinement silently useless
(`docs/adr/0006-q1-nonconforming-topology.md:70-86`). A third is the strict
ADR-0007 D3 boundary rule: a boundary edge midpoint or face centre can be a
hanging slave in a library-built 3D mesh, so dropping or duplicating a
Dirichlet rule is not an acceptable workaround.

Exact `Err` guards:

1. A hanging rule whose slave is a private cell-centre vertex → `Err`.
2. A face slave whose masters are not exactly four distinct recorded face
   corners (wrong count, wrong ids, or a repeated master) → `Err`. A face
   centre may carry **at most one** rule; a duplicate slave is `Err` (the
   builder already rejects duplicate slaves at `src/constraints.rs:48`).
3. A slave that appears in `hanging` but not in the re-derived set, or is
   missing from `hanging` while the derived set requires it → `Err` with
   distinct messages, in both directions (`src/nonconforming_tetra.rs:260-276`).
4. A face in `face_splits` missing any of its four canonical edge splits →
   `Err`. The converse is **legal**: four split edges with no `face_splits`
   entry means no face neighbour refined, so no face-centre constraint is
   created and no jump is charged; it is accepted with no error.
5. An edge slave that is not the true affine midpoint of its two masters,
   or whose masters are not the recorded canonical edge endpoints → `Err`.
6. A face slave not at reference `(½,½)` of its face (verified geometrically
   through the parent trilinear map, not by coordinate proximity alone) →
   `Err`.
7. A boundary vertex used as a hanging slave in the solve → `Err` before any
   Dirichlet rule is added; no rule is dropped and no second rule is added
   (`docs/adr/0007-nonconforming-error-estimator-q1.md:99-124`).
8. A partial sibling group, a child with descendants, or a surviving
   constraint/split-map reference to a removed midpoint or face centre during
   coarsening → `Err`; empty `refine`/`coarsen` markings are `Err`.
9. Nonfinite vertex coordinates, non-positive sampled Jacobian, nonfinite
   quadrature weights, source samples, assembled entries or constraint
   coefficients → `Err`.

`AffineConstraints::add` accepts arbitrary master counts
(`src/constraints.rs:48`), so the four-master face rule needs no constraint
module change; its absence in earlier cell families was a scope decision, not
an API limit.

## 4. Geometry and quadrature

**Decision: general trilinearly mapped convex hexes, not affine-only.**
`src/hex.rs` stores eight vertices and uses the standard eight Q1 shape
functions `N_i(ξ,η,ζ) = ⅛(1±ξ)(1±η)(1±ζ)`, with a physical map
`F(ξ,η,ζ) = Σ N_i(x) v_i`. This matches Q1 2D, which accepts general convex
bilinear quads (`src/quad.rs:49-77`) rather than rectangles. Three reasons:

1. Dyadic Q1 interpolation of a trilinear map is exact: the midpoint,
   face-centre and cell-centre values are arithmetic averages of the
   appropriate parent vertices, so the simple constraint rules stay valid
   without a geometric search.
2. An affine-only restriction would silently coincide with the wrong
   two-master face-centre rule on parallelograms, hiding the primary bug until
   a later geometry plan.
3. Retrofitting trilinear geometry later would require redoing the refinement
   and prolongation tests.

`HexMesh::new` validates finite coordinates, distinct in-range vertices,
positive orientation and a positive Jacobian sampled at all eight corners, six
face centres and the 27 Gauss points. This is a **sampled** check, documented as
such (the project already uses sampled positivity for diffusion tensors,
`src/elliptic_tetra.rs:31-68`); global injectivity is not certified. Faces may
be non-planar — that is the point of Q1 — so no planarity criterion is applied;
each face instead gets a nondegenerate sampled area and consistent outward
orientation. No curved or higher-order geometry is representable with eight
stored vertices, and input that would require it is rejected.

Quadrature lives additively in `src/quadrature.rs`:
`hex_degree_5() -> [QuadraturePoint3; 27]`, the tensor product of
`line_degree_5()` (`src/quadrature.rs:62-78`) over `[0,1]³`, reusing
`QuadraturePoint3` (`:102-107`) and mirroring `square_degree_5()` (`:82-100`).
It is exact through degree five in each reference coordinate, which covers the
stiffness integrand of a trilinear map (the Jacobian determinant cancels the
inverse-Jacobian denominators) and polynomial load sources. No new quadrature
table derivation is required, so ADR-0002 provenance is preserved.

MSRV 1.70 applies (no let-chains); zero dependencies, `#![forbid(unsafe_code)]`
(`src/lib.rs:5`), serial execution, checked arithmetic at size boundaries, and
English repository text. `array::map`, already used in
`src/tetra_refinement.rs:113`, is 1.70-compatible.

## 5. Refinement and constraints

Splitting the reference cube at ξ=η=ζ=½ produces eight child hexes and **19 new
vertices**: 12 edge midpoints, 6 face centres and 1 cell centre.

| New vertex | Location | Masters | Status |
|---|---|---|---|
| Edge midpoint | parent edge, shared by 4 children | the 2 canonical edge endpoints | constrained slave when a coarse owner remains |
| Face centre | parent face, shared by 2 children | the 4 canonical face corners | constrained slave only for a one-sided `face_splits` entry |
| Cell centre | interior, shared by 8 children | none | ordinary free interior DoF, never a slave |

The face-centre masters are the four corners rather than the four edge
midpoints: both give the same exact Q1 value, but the corner rule is
chain-free and does not inherit a deeper midpoint dependency. A face centre
can have at most one coarse owner, hence at most one rule. In 3D an edge can be
incident to more than two cells, but the rule is still emitted once per split
edge key with an active coarse owner and uses its two endpoints as masters —
never one rule per neighbour.

`face_splits: BTreeSet<[VertexId; 4]>` is explicit and canonical, exactly as
tetra requires a three-vertex key (`docs/adr/0008-tetra-nonconforming-topology.md:99-117`):
refining a hex splits all four edges of each of its faces, but four split edges
do not imply a split face. Each sub-face is derived from the face corners, four
edge midpoints and the face centre using an iterative visited-set walk, so
unbalanced chains terminate and malformed split maps cannot loop. Chained
quarter points stay exact through composed averages and are resolved in
topological order by `AffineConstraints::close()` (`src/constraints.rs:78-150`),
independently of vertex index order. Unbalanced refinement is allowed; 2:1
neighbour balancing is rejected per RFC-0001 §5 / ADR-0004 and ADR-0008 D4
(`docs/adr/0008-tetra-nonconforming-topology.md:119-126`).

Because all mesh fields are public, `validate()` must check **both** directions
of every cross-field relation: split maps ↔ inverse parent maps ↔ re-derived
slave set, boundary faces ↔ boundary vertices, and structural references ↔
active cells. This closes the hand-built-mesh hole found in the tetra and Q1
reviews (`docs/adr/0008-tetra-nonconforming-topology.md:109-117`). Every public
entry point — `hanging_constraints()`, `prolongate_q1()`,
`assemble_poisson()`, `refine()`, `coarsen()` — re-runs `validate()`. Geometric
conformity and nonoverlap of caller-supplied input remain caller obligations.

## 6. API and frozen scope

**Plan 007** adds `pub mod hex`, private `mod hex_refinement` and
`pub mod elliptic_hex` in `src/lib.rs` (additive lines beside `:25-36`), one
additive `hex_degree_5()` in `src/quadrature.rs`, and one additive scope-sentence
comment at `src/lib.rs:3`.

```rust
// src/hex.rs
pub struct TrilinearHex { /* 8 points, map, sampled determinant */ }
pub fn shape_values(p: crate::base::Point3) -> [f64; 8];

pub struct HexMesh { /* vertices, cells, boundary faces */ }
impl HexMesh {
    pub fn new(vertices: Vec<Point3>, cells: Vec<[VertexId; 8]>) -> Result<Self>;
    pub fn unit_cube(n: usize) -> Result<Self>;
}

// src/hex_refinement.rs (private module)
pub struct UniformRefinement { /* provenance */ }
impl UniformRefinement {
    pub fn new(parent: &HexMesh) -> Result<Self>;
    pub fn mesh(&self) -> &HexMesh;
    pub fn children(&self, parent: CellId) -> Result<[CellId; 8]>;
    pub fn parent_cell(&self, child: CellId) -> Result<CellId>;
    pub fn prolongate_q1(&self, values: &[f64]) -> Result<Vec<f64>>;
}
```

**Plan 008** adds one private module and one additive re-export block in
`src/grid.rs` (pattern at `:5-15`):

```rust
// src/nonconforming_hex.rs
pub enum HexMasters {
    Edge([VertexId; 2]),
    Face([VertexId; 4]),
}
pub struct HexHangingNode {
    pub vertex: VertexId,
    pub masters: HexMasters, // no Center variant
}

pub struct NonconformingHexMesh { /* public fields; private center_vertices */ }
impl NonconformingHexMesh {
    pub fn center_vertices(&self) -> &BTreeSet<VertexId>;
    pub fn validate(&self) -> Result<()>;
}

pub struct NonconformingHexRefinement { /* private provenance */ }
impl NonconformingHexRefinement {
    pub fn new(parent: &HexMesh, marked: &[CellId]) -> Result<Self>;
    pub fn mesh(&self) -> &NonconformingHexMesh;
    pub fn refine(&self, marked: &[CellId]) -> Result<Self>;
    pub fn coarsen(&self, marked: &[CellId]) -> Result<Self>;
    pub fn children(&self, parent: CellId) -> Result<[CellId; 8]>;
    pub fn parent_cell(&self, child: CellId) -> Result<CellId>;
    pub fn hanging_constraints(&self) -> Result<AffineConstraints>;
    pub fn prolongate_q1(&self, values: &[f64]) -> Result<Vec<f64>>;
    pub fn assemble_poisson<F: Fn(Point3) -> f64>(
        &self, source: F,
    ) -> Result<(CsrMatrix, Vec<f64>)>;
}

pub struct NonconformingHexRefinementHistory { /* base + transitions */ }
```

**Seam discipline and frozen scope.** Grid owns the topology, `dofs` owns
constraints, assembly owns local integration; no grid→assembly inversion
(`docs/contracts/seams.md:8-21,35-43`). Reuse existing `CellId`/`VertexId`
(`src/grid.rs:27,37`), `DofHandler::from_vertex_count` (`src/dofs.rs:58`) and
`AffineConstraints` (`src/constraints.rs:48,78`). No new typed IDs, persistent
IDs, traits or dependencies; no new quadrature derivation beyond the stated
tensor product. Frozen: `Mesh2`, `NonconformingMesh`, `NonconformingQuadMesh`,
`NonconformingTetraMesh`, all three `UniformRefinement` types, `tetra_field`,
`elliptic_tetra`, `dofs.rs`, `constraints.rs`, every function in
`src/estimator.rs` (including `mark_bulk`), all conforming paths, and all
P0-P2 tests and examples. No `HexMesh` view is built over a nonconforming cell
list, mirroring the tetra decision at
`docs/adr/0008-tetra-nonconforming-topology.md:67-70`.

## 7. Validation plan

**Plan 007 — ten named tests** (assertions are the contract; test file
`tests/hex.rs` or equivalent):

| Test | Assertion |
|---|---|
| `hex_shape_values_nodal_and_partition_of_unity` | Eight Q1 shape functions sum to 1 and are nodal at the cube vertices. |
| `hex_trilinear_map_reproduces_corners_and_has_positive_sampled_jacobian` | Map sends reference corners to their physical vertices; sampled determinant positive on a skewed cell. |
| `hex_geometry_rejects_inverted_degenerate_and_nonfinite_cells` | Inverted orientation, collapsed edge and NaN coordinate each return `Err`. |
| `hex_degree_5_exact_for_monoms_through_degree_five_per_axis` | ∫ξⁱηʲζᵏ (i,j,k ≤ 5) equals 1/((i+1)(j+1)(k+1)) to tolerance; weights sum to 1. |
| `hex_unit_cube_has_six_faces_and_twelve_edges` | `HexMesh::unit_cube(n)` has the expected faces, edges and boundary vertices. |
| `hex_uniform_refinement_eight_children_conserve_volume` | Eight children per parent; child volume sum equals parent to 1e-13 on an affine **and** a non-parallelepiped cell. |
| `hex_uniform_refinement_prolongates_parent_q1_exactly` | Prolonged field evaluated at fine Gauss points equals the parent Q1 field on a trilinear cell. |
| `hex_child_face_trace_matches_parent_on_nonplanar_face` | Parent face trace and each refined child sub-face trace agree at dyadic points on a warped face. |
| `hex_conforming_poisson_manufactured_solution_converges` | `u = xyz` (varying flux, not a constant-field trap); L² by direct 27-point quadrature, decreasing ratio on successive levels. |
| `hex_face_geometry_helper_area_and_normal_sampled_on_warped_face` | Private helper gives finite positive area and outward normal on a non-planar face; ready for the future estimator without a public seam. |

**Plan 008 — four named contract tests:**

| Test | Assertion |
|---|---|
| `hex_face_centre_is_four_master_slave_on_one_sided_split` | A one-sided split face yields exactly one four-master face-centre rule; a two-diagonal-corner rule, a two-master rule and a missing split face each yield `Err`. A temporary mutation of the four-corner rule must make a crafted-vector continuity assertion fail, proving the test is non-vacuous. |
| `hex_cell_centre_never_a_slave` | After refining one hex into eight, the cell centre is in `free_dofs()` and a crafted centre value differing from the eight-corner mean survives; injecting any rule targeting it yields `Err`. |
| `hex_split_face_walk_and_bidirectional_validate_mutations` | Four split edges without `face_splits` are accepted with no face slave; mutating each public split map, boundary list or `hanging` entry independently yields `Err` in both directions. |
| `hex_boundary_slave_guard_nonvacuous` | A valid interior-only refinement solves successfully first; an injected boundary hanging slave then yields `Err` with one Dirichlet rule per boundary vertex, so the failure is not vacuous. |

No estimator test appears here; those belong to the planned RFC-0008 / ADR-0011.

## 8. Risks, alternatives and decision

**Risks.** (1) The conforming foundation is a real cost: eight-vertex geometry,
sampled Jacobian validation and a new assembly path must all be correct before
hanging nodes mean anything; mitigated by the ten plan-007 tests. (2) The
four-master face-centre rule is the primary silent-wrong path; mitigated by the
non-parallelepiped geometry, the explicit mutation test and the face-trace test.
(3) Non-planar faces mean face area and normal vary over a split face, so a
future estimator cannot reuse a flat-face closed form; plan 007 stores a
private sampled helper but adds no estimator. (4) Unbalanced chains widen
constraint rows; inherited documented risk from RFC-0001 §13. (5) Eight-child
sibling bookkeeping with face centres is larger than the tetra equivalent;
mitigated by all-or-nothing groups and derived sub-faces.

| Option | Pros | Cons |
|---|---|---|
| General trilinear hex + two plans (chosen) | Q1 semantics preserved; dyadic averages stay exact; primary bug visible in tests | Larger first plan; sampled Jacobian validation |
| Affine / parallelepiped hexes only | Constant Jacobian, simpler validation | Wrong two-master face-centre rule coincides with the correct one; needs a second geometry plan and hides the main failure — rejected |
| Two-master face-centre slave | Reuses edge code | Wrong on general bilinear faces; finite but discontinuous solution — rejected |
| 2:1 neighbour balancing | Bounded chains | Contradicts RFC-0001 §5 and ADR-0008 D4, adds neighbour state without correctness benefit — rejected |
| One generic mesh trait over all cell families | Less duplication | Changes frozen types, violates ADR-0003 §3 additive rule and `docs/contracts/seams.md:47` — rejected |
| New typed IDs / persistent IDs | Easier tracing | Breaks index-based ID policy (ADR-0003 §4) and changes `grid` — rejected |
| Estimator in this RFC | One delivery | Mixes split-face incidence risks with foundation and topology risks; RFC-0002 §1 under-estimation failure would be harder to attribute — deferred |

**Decision.** Accepted on 2026-11-22 as the basis for
[ADR-0010](../../adr/0010-hex-q1-nonconforming-topology.md). Proceed with plan
007 (conforming hex foundation) first, then plan 008 (nonconforming topology and
constrained solve). The residual estimator is intentionally not decided here;
it is reserved for the planned RFC-0008 / ADR-0011 (plan 009), which is not yet
commissioned. RFC-0001 through RFC-0006 and ADR-0004 through ADR-0009 are not
reopened; ADR-0003 seams remain frozen. Implementation is sequenced by separate
plans.
