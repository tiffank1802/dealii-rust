---
id: RFC-0010
status: accepted
revision: 1
created: 2026-11-28
decided: 2026-11-28
author: carter-architect-local
adr: ADR-0013
plan: null
supersedes: []
related: [RFC-0009, ADR-0002, ADR-0003, ADR-0012]
ai-usage: ai-assisted
tags: [hp, high-order, fe_q, affine-constraints, 2d, quad, tetra]
---

# RFC-0010: Variable-order `hp` finite elements (`Q_p`) and 3D tetrahedral `P_p`

**Status:** Accepted
**Revision:** 1

## Summary

1. Complete 3D tetrahedral higher-order Lagrange (`TetDofHandler`,
   `assemble_poisson_tet_p`, `tet_p_errors` for $P_1, P_2, P_3$ using 3D
   Duffy-mapped Gauss-Legendre quadrature) in `src/high_order.rs`.
2. Add `pub mod hp;` providing variable polynomial degree per cell (`HpQuadDofHandler`)
   on `QuadMesh`, exact $C^0$ `p`-interface `AffineConstraints` (`hp_constraints()`),
   variable-order Poisson assembly (`assemble_poisson_hp_quad`), and $L^2$/$H^1$
   error evaluation (`hp_quad_errors`).

All code is original under ADR-0002, zero external dependencies,
`#![forbid(unsafe_code)]`, MSRV 1.70, and strictly additive.
