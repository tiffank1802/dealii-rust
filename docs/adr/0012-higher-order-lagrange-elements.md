---
id: ADR-0012
status: accepted
created: 2026-11-28
decided: 2026-11-28
supersedes: []
superseded_by: null
rfc: RFC-0009
ai-usage: ai-assisted
tags: [high-order, fe_q, fe_simplex_p, lagrange, gauss-lobatto, gauss-legendre, 2d, 3d]
---

# ADR-0012: Higher-order scalar Lagrange elements (`FE_Q(p)` and `FE_SimplexP(p)`)

**Status:** Accepted
**Date:** 2026-11-28
**Deciders:** project maintainers

## Decision

Accept [RFC-0009](../rfcs/0009-higher-order-lagrange-elements/README.md):
1. Add `pub mod high_order;` in `src/lib.rs` with zero changes to existing P0–P2
   modules.
2. Compute Gauss-Legendre and Gauss-Lobatto rules from first principles via
   Newton-Raphson on Legendre polynomials (ADR-0002 compliant, arbitrary order).
3. Use Gauss-Lobatto support points for `FeQ2d`/`FeQ3d` (equidistant for
   $p \in \{1, 2\}$, well-conditioned for $p \ge 3$, mirroring deal.II's `FE_Q`).
4. Provide `FeSimplexP2d`/`FeSimplexP3d` for $p \in \{1, 2, 3\}$ and entity-based
   conforming DoF handlers + Poisson assemblers for `QuadMesh`, `HexMesh`, and
   `Mesh2`.
