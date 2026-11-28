---
id: RFC-0009
status: accepted
revision: 1
created: 2026-11-28
decided: 2026-11-28
author: carter-architect-local
adr: ADR-0012
plan: null
supersedes: []
related: [RFC-0007, RFC-0008, ADR-0002, ADR-0003, ADR-0010, ADR-0011]
ai-usage: ai-assisted
tags: [high-order, fe_q, fe_simplex_p, lagrange, gauss-lobatto, gauss-legendre, 2d, 3d]
---

# RFC-0009: Higher-order scalar Lagrange elements (`FE_Q(p)` and `FE_SimplexP(p)`)

**Status:** Accepted
**Revision:** 1

## Summary

Add one additive module `pub mod high_order;` providing:
1. First-principles 1D Gauss-Legendre (`gauss_legendre_1d`) and Gauss-Lobatto
   (`gauss_lobatto_1d`) quadrature rules on `[0, 1]` and barycentric 1D Lagrange
   basis (`Lagrange1d`).
2. Arbitrary-degree tensor-product Lagrange elements `FeQ2d` ($Q_p$ on $[0,1]^2$)
   and `FeQ3d` ($Q_p$ on $[0,1]^3$) with Gauss-Lobatto support points (matching
   deal.II's `FE_Q` conditioning strategy).
3. Simplex Lagrange elements `FeSimplexP2d` and `FeSimplexP3d` ($P_1, P_2, P_3$)
   on reference triangles and tetrahedra.
4. Entity-based global DoF handlers (`QuadDofHandler`, `HexDofHandler`,
   `TriangleDofHandler`) with automatic edge and 2D face orientation alignment,
   Poisson assembly (`assemble_poisson_quad_q`, `assemble_poisson_hex_q`,
   `assemble_poisson_tri_p`), and $L^2$/$H^1$ error computation.

All code and quadrature derivations are original under ADR-0002, zero external
dependencies, `#![forbid(unsafe_code)]`, MSRV 1.70, and leave all P0–P2 modules
untouched.
