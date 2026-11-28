---
id: RFC-0008
status: accepted
revision: 1
created: 2026-11-28
decided: 2026-11-28
author: carter-architect-local
adr: ADR-0011
plan: null
supersedes: []
related: [RFC-0001, RFC-0002, RFC-0003, RFC-0004, RFC-0005, RFC-0006, RFC-0007, ADR-0004, ADR-0005, ADR-0006, ADR-0007, ADR-0008, ADR-0009, ADR-0010]
ai-usage: ai-assisted
tags: [adaptivity, error-estimator, residual, nonconforming, hanging-nodes, hexahedron, hex, 3d, q1, doerfler]
---

# RFC-0008: Hexahedral Q1 residual estimator and estimator-driven adaptive loop

**Status:** Accepted
**Revision:** 1
**Author:** carter-architect-local

> This RFC records the design accepted on 2026-11-28 for the residual error
> estimator half of 3D hexahedral Q1 adaptivity, completing the deferred item
> from [RFC-0007](../0007-hex-q1-nonconforming-topology/README.md) /
> [ADR-0010](../../adr/0010-hex-q1-nonconforming-topology.md). The durable
> architectural decision is
> [ADR-0011](../../adr/0011-hex-q1-nonconforming-error-estimator.md).

## Summary

Add one additive function to `src/estimator.rs`:
`poisson_dirichlet_nonconforming_hex` for the active cells of
`NonconformingHexMesh`. Unlike flat P1 tetrahedra, trilinear Q1 hexahedra have
spatially varying gradients and potentially non-planar bilinear faces; the
estimator therefore integrates both the cell volume term (`hex_degree_5()`) and
the normal-flux face jump (`square_degree_5()`) by direct quadrature, mapping
split sub-face Gauss points onto both the fine child face and the coarse master
face via exact dyadic parameter boxes. Split faces are recovered from explicit
`face_splits` / `face_centre_parents` provenance and walked iteratively with
visited sets, distinguishing one-owner hanging leaves from two-owner conforming
split leaves and returning `Err` on every inconsistent incidence. The result
reuses `ResidualEstimate` and `mark_bulk`; the adaptive example enforces the
strict ADR-0007 D3 boundary-slave guard with boundary-closed marking.

## 1. Context and motivation

Plans 007 and 008 delivered the conforming Q1 hexahedral foundation (`src/hex.rs`,
`src/hex_refinement.rs`, `src/elliptic_hex.rs`, `hex_degree_5()`) and the
nonconforming topology and constrained Poisson solve (`src/nonconforming_hex.rs`,
`examples/poisson_hex_nonconforming_adaptive.rs`, `tests/nonconforming_hex.rs`).
Both RFC-0007 §8 and ADR-0010 D6 explicitly deferred the hexahedral residual
estimator to RFC-0008 / ADR-0011 (plan 009).

Conceptually, this mirrors deal.II's `KellyErrorEstimator` subface jump
integration (`FESubfaceValues` on irregular 3D hex faces in `.cache/dealii`),
re-implemented from first principles under [ADR-0002](../../adr/0002-licensing-provenance.md)
with zero copied code or tables.

## 2. Goals and non-goals

**IN:**
- `pub fn poisson_dirichlet_nonconforming_hex<F>(mesh: &NonconformingHexMesh, solution: &[f64], source: F) -> Result<ResidualEstimate>` in `src/estimator.rs`.
- Reconstructed-vector validation against every `HexMasters::Edge` and `HexMasters::Face` rule in `mesh.hanging`.
- Volume residual via `hex_degree_5()` and non-planar bilinear face-jump quadrature via `square_degree_5()` with dyadic sub-face parameter boxes.
- Iterative split-face leaf walk from `face_splits` / `face_centre_parents` with per-side diameter scaling and explicit `Err` guards on inconsistent incidence.
- Estimator-driven adaptive example `examples/poisson_hex_nonconforming_adaptive_estimator.rs` reusing `mark_bulk` with strict ADR-0007 D3 boundary-slave guard and boundary-closed marking.
- Contract test suite `tests/nonconforming_hex_estimator.rs`.
- No new dependencies, no `unsafe`, MSRV 1.70, frozen paths untouched.

**OUT:**
- Curved/higher-order geometry, `hp`, 2:1 neighbour balancing, MPI/parallelism, coarsening-error estimators, Neumann/variable-coefficient residuals, new typed IDs or traits.

## 3. Formulation and face-jump integration

For each active hex cell $K$:
- Cell diameter $h_K$: longest physical edge among the 12 canonical edges (`HEX_EDGE_VERTICES`).
- Volume contribution:
  $$\eta_{K,\text{vol}}^2 = h_K^2 \int_K f(x)^2 \, dx \approx h_K^2 \sum_{q=1}^{27} w_q \, f(F_K(\hat{x}_q))^2 \, \det J_K(\hat{x}_q)$$
  using `hex_degree_5()` and `TrilinearHex`.

For each interior face or split-face leaf $F$ with cyclic corners $[p_0, p_1, p_2, p_3]$:
- Bilinear surface map $S_F(s, t) = (1-s)(1-t)p_0 + s(1-t)p_1 + stp_2 + (1-s)tp_3$ on $[0,1]^2$.
- Surface normal vector $\mathbf{N}(s,t) = \partial_s S_F \times \partial_t S_F$, area density $j_F(s,t) = \|\mathbf{N}(s,t)\| > 0$, unit normal $\mathbf{n}(s,t) = \mathbf{N}(s,t) / j_F(s,t)$.
- Jump integral via `square_degree_5()`:
  $$I_F = \int_F [(\nabla u_1 - \nabla u_2)\cdot \mathbf{n}]^2 \, dA \approx \sum_{q=1}^{9} w_q \, j_F(s_q, t_q) \, ((\nabla u_1(\hat{x}_1) - \nabla u_2(\hat{x}_2))\cdot \mathbf{n}(s_q, t_q))^2$$
  where physical gradients $\nabla u = J^{-T} \hat{\nabla} u$ are evaluated through `TrilinearHex` at the exact matching reference points on both incident cells.
- On a split face, each dyadic subdivision splits the parameter box $[u_0, u_1] \times [v_0, v_1]$ into four quadrants so arbitrary unbalanced depth maps leaf quadrature points $(s, t)$ onto the coarse master face at $(u_0 + s(u_1 - u_0), v_0 + t(v_1 - v_0))$ with exact physical point agreement even on warped non-planar faces.
- Per-side scaling with $h_F$ = longest of the 4 face edges:
  - Unsplit two-owner face: `0.5 * h_F * I_F` to each owner.
  - One-owner hanging split leaf (inherited coarse owner active): `0.5 * H_master * I_leaf` to the coarse owner, `0.5 * h_leaf * I_leaf` to the fine owner.
  - Two-owner conforming split leaf (inherited coarse owner `None`): `0.5 * h_leaf * I_leaf` symmetrically to both fine owners.
  - Exterior face/leaf (`None` coarse owner, 1 active owner, in `boundary_faces`): zero jump.

## 4. Guards and incidence taxonomy

1. `mesh.validate()?` is re-run at entry.
2. `solution` length, finiteness, and every `mesh.hanging` rule (`Edge` 2-master and `Face` 4-master averages) are verified with scaled tolerance `1e-12 * (1 + max|u|)`; never silently repaired.
3. `source` is preflighted at all mesh vertices for finiteness.
4. Any split face with 2 active owners, any leaf with 0 or >2 owners, any leaf with 2 owners while a coarse owner is active, any non-boundary leaf with 1 owner and no coarse owner, any leaf owned by its own coarse owner, any duplicate leaf charge, or any nonfinite/degenerate surface area density returns `Err`.

## 5. Validation plan

Six named contract tests in `tests/nonconforming_hex_estimator.rs`:
1. `hex_estimator_zero_on_affine_and_rejects_invalid_inputs`
2. `hex_estimator_counts_hanging_face_jump_on_warped_mesh`
3. `hex_estimator_accepts_two_owner_split_leaf`
4. `hex_estimator_rejects_inconsistent_interface_incidence`
5. `hex_estimator_reference_exercises_varying_source`
6. `hex_boundary_slave_decision_test`
