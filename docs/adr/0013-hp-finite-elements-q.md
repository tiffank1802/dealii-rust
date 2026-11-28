---
id: ADR-0013
status: accepted
created: 2026-11-28
decided: 2026-11-28
supersedes: []
superseded_by: null
rfc: RFC-0010
ai-usage: ai-assisted
tags: [hp, high-order, fe_q, affine-constraints, 2d, quad, tetra]
---

# ADR-0013: Variable-order `hp` finite elements (`Q_p`) and 3D tetrahedral `P_p`

**Status:** Accepted
**Date:** 2026-11-28
**Deciders:** project maintainers

## Decision

Accept [RFC-0010](../rfcs/0010-hp-finite-elements-q/README.md):
1. Add `TetDofHandler`, `assemble_poisson_tet_p`, and `tet_p_errors` to
   `src/high_order.rs` using 3D Duffy-mapped Gauss-Legendre quadrature.
2. Add `pub mod hp;` (`HpQuadDofHandler`, `assemble_poisson_hp_quad`,
   `hp_quad_errors`) where the lowest degree on each shared edge owns the master
   edge DoFs and any higher-degree neighbour constrains its interior edge DoFs
   via `AffineConstraints` using 1D Gauss-Lobatto Lagrange interpolation.
