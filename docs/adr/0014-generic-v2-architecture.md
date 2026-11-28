---
id: ADR-0014
title: Generic Dimension-Independent v2 Architecture and Rust 2024 Edition Upgrade
status: Accepted
created: 2026-11-28
decided: 2026-11-28
---

# ADR-0014: Generic Dimension-Independent v2 Architecture and Rust 2024 Edition Upgrade

## Context

`dealii-rust` currently implements 65 source modules and 562 verified tests covering P1/Q1/Q_p/P_p, `hp`, DG SIPG, linear elasticity, Taylor-Hood Stokes, `H(curl)` Nedelec, `H(div)` Raviart-Thomas, curved `MappingQ`, geometric multigrid, matrix-free operators, eigensolvers, time stepping, `SolutionTransfer`, and VTU export.

However, these modules were built as dimension- and cell-specific silos (`QuadMesh` vs `HexMesh`, `stokes` vs `stokes_3d`, `multigrid` vs `multigrid_3d`, `nedelec` vs `nedelec_3d`, `raviart_thomas` vs `raviart_thomas_3d`), and `src/lac.rs` is bound to concrete `CsrMatrix` / `&[f64]` without generic `VectorSpace`, `LinearOperator`, or `Preconditioner` traits. This diverges from deal.II's core architectural strength: orthogonal abstractions parameterized by `<const DIM: usize, const SPACEDIM: usize>`.

In addition, `Cargo.toml` was pinned to `edition = "2018"` and `rust-version = "1.70"`, preventing the use of stable Rust features that directly enable ergonomic, zero-allocation generic FEM abstractions:
- Return-position `impl Trait` in traits (RPITIT, stable since 1.75) with precise capturing (`use<...>`, Rust 2024),
- Inline `const { ... }` compile-time dimension assertions (stable since 1.79),
- `std::sync::LazyLock` for zero-dependency quadrature/basis caching (stable since 1.80).

## Decision

1. **Toolchain & Edition**: Upgrade `Cargo.toml` to `edition = "2024"` and `rust-version = "1.85"` on **Rust stable** (avoiding incomplete nightly features such as `generic_const_exprs`). Retain `#![forbid(unsafe_code)]`, ADR-0002 original provenance, and **zero default Cargo dependencies** (optional `parallel` / `rayon` feature deferred to Phase 5).
2. **Orthogonal Generic v2 Core (`src/v2/`)**: Introduce a unified, dimension-independent core under `src/v2/` before splitting into a Cargo workspace in Phase 5:
   - `v2::base`: `Point<DIM>`, `Tensor1<DIM>`, `Tensor2<DIM>`, `SymmetricTensor2<DIM>`, `Quadrature<DIM>`, tensor-product `gauss_legendre::<DIM>` / `gauss_lobatto::<DIM>`.
   - `v2::lac`: `VectorSpace`, `LinearOperator<V>`, `Preconditioner<V>`, `BlockVector`, and unified `SolverCG`, `SolverGMRES`, `SolverBiCGStab`, plus trait implementations for existing `CsrMatrix`, `BlockCsrMatrix`, `SkylineCholesky`, `GeometricMultigrid`, and `MatrixFree` operators.
   - `v2::grid`: `Triangulation<DIM>`, `CellAccessor<DIM>`, `Manifold<DIM>`, with zero-copy adapters over existing `QuadMesh`, `HexMesh`, `Mesh2`, `TetMesh`.
   - `v2::fe`: `FiniteElement<DIM>`, `MappingKind` (`Lagrange`, `PiolaCovariant`, `PiolaContravariant`), `FeQ<DIM>`, `FeDgq<DIM>`, and arbitrary multi-field `FESystem<DIM>`.
   - `v2::mapping`: `Mapping<DIM>` and `MappingQ<DIM>`.
   - `v2::dofs`: unified `DoFHandler<DIM>` distributing vertex/edge/face/cell DoFs generically from `FiniteElement::topology()`.
   - `v2::fe_values`: unified `FEValues<DIM>` and `FEFaceValues<DIM>` with typed `Scalar` and `Vector` extractors (`value`, `gradient`, `symmetric_gradient`, `divergence`, `curl`).
3. **Strangler Pattern Migration**: Keep all v1 modules and all 562 existing tests passing throughout Phases 0-4. Prove parity with single-source dimension-independent tutorials (`solve_poisson<DIM>`, `solve_elasticity<DIM>`, `solve_stokes<DIM>`) running identically for `DIM = 2` and `DIM = 3` and matching both v1 and deal.II C++ `9.9.0-pre` to machine precision.

## Consequences

- **Positive**: Eliminates 2D/3D and solver duplication; unlocks deal.II-faithful generic user code; zero external dependencies by default; safe Rust throughout.
- **Negative**: Raises MSRV from 1.70 to 1.85; temporarily maintains both v1 and v2 APIs during migration.
