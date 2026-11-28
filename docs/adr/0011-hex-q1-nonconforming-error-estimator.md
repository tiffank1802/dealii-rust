---
id: ADR-0011
status: accepted
created: 2026-11-28
decided: 2026-11-28
supersedes: []
superseded_by: null
rfc: RFC-0008
ai-usage: ai-assisted
tags: [adaptivity, error-estimator, residual, nonconforming, hanging-nodes, hexahedron, hex, 3d, q1, doerfler]
---

# ADR-0011: Hexahedral Q1 residual estimator and estimator-driven adaptive loop

**Status:** Accepted
**Date:** 2026-11-28
**Deciders:** project maintainers

## Context

[RFC-0007](../rfcs/0007-hex-q1-nonconforming-topology/README.md) /
[ADR-0010](0010-hex-q1-nonconforming-topology.md) delivered conforming and
nonconforming 3D hexahedral Q1 meshes, four-master face constraints, free cell
centres, and constrained Poisson solves, while deferring the residual error
estimator to RFC-0008 / ADR-0011.

Unlike P1 tetrahedra, trilinear Q1 hexahedra have spatially varying gradients
and non-planar bilinear faces, so a flat-face closed-form jump is invalid on
warped cells.

## Decision

Accept [RFC-0008](../rfcs/0008-hex-q1-nonconforming-error-estimator/README.md):

1. **D1 — Single additive function in `src/estimator.rs`**: Add
   `poisson_dirichlet_nonconforming_hex<F>(mesh: &NonconformingHexMesh, solution: &[f64], source: F) -> Result<ResidualEstimate>`,
   reusing `ResidualEstimate` and `mark_bulk` unchanged with no new seam or
   dependency.
2. **D2 — Quadrature volume and non-planar face-jump integration**: Volume
   residual uses `hex_degree_5()` (`h_K^2 \int_K f^2`). Face jumps use
   `square_degree_5()` over the bilinear face map with exact surface area
   density `||dS/ds x dS/dt||` and unit normal at each Gauss point, tracking
   dyadic sub-face parameter boxes during the iterative `face_splits` walk so
   coarse and fine gradients are sampled at identical physical points on warped
   faces and arbitrary unbalanced chains.
3. **D3 — Strict boundary-slave guard with boundary-closed marking**: The
   estimator-driven example (`examples/poisson_hex_nonconforming_adaptive_estimator.rs`)
   keeps the strict ADR-0007 D3 guard and uses boundary edge-and-face-closed
   marking after `mark_bulk` so `hanging ∩ boundary_vertices = ∅`.
4. **D4 — Explicit incidence guards and reconstructed-vector contract**:
   Re-validates `mesh.validate()?`, checks every `Edge` and `Face` hanging rule
   in `solution` without repair, and rejects inconsistent split-face incidences.
5. **D5 — Provenance (ADR-0002)**: Conceptually aligned with deal.II's
   `KellyErrorEstimator` subface jump integration; all formulas and code are
   authored from first principles with zero copied upstream code or tables.

## Consequences

- Completes 3D hexahedral Q1 adaptivity (conforming foundation + nonconforming
  topology + residual estimator + estimator-driven adaptive loop) on equal
  footing with P1 triangles, Q1 quads, and P1 tetrahedra.
- All frozen modules (`src/hex.rs`, `src/quadrature.rs`, `src/dofs.rs`,
  `src/constraints.rs`, and existing estimator functions) remain untouched.
