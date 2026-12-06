# dealii-rust

A from-scratch Rust finite-element library inspired by [deal.II](https://www.dealii.org/), built around a
dimension-independent core.

## Status

V2 is the active line of development. The original V1 implementation is obsolete and has been archived
under [`archive/v1/`](archive/v1/); it is no longer part of the default workspace or its test runs.
V2 lives in [`crates/v2/`](crates/v2/) and the conformance canaries in
[`crates/v2-conformance/`](crates/v2-conformance/).

## Design principles

- Generic over dimension and space dimension: `DIM`, `SPACEDIM`, scalar `T`.
- Zero external dependencies in the default build.
- `#![forbid(unsafe_code)]` throughout the active crates.
- Rust edition 2024, MSRV 1.85.
- First-principles implementations, with deal.II as a behavioural and numerical reference
  (see `docs/adr/0001-parity-scope.md` and `docs/adr/0002-licensing-provenance.md`).

## Layout

```text
crates/v2/               core library (dealii-rust-v2)
crates/v2-conformance/   cross-cutting conformance tests
docs/                    deal.II module mapping, ADRs, RFCs, contracts
archive/v1/              obsolete V1 crate, preserved for history
```

## Commands

```sh
cargo test --workspace
cargo test -p dealii-rust-v2
cargo test -p dealii-rust-v2 --features parallel
cargo doc --workspace --no-deps
```

## Documentation

- [Overall implementation plan](PLAN_IMPLEMENTATION.md)
- [deal.II module mapping](docs/PLAN_MODULES_DEALII.md)
- [deal.II header inventory](docs/INVENTAIRE_ENTETES_DEALII.md)
- [Per-module plans](docs/modules/README.md)
- [Seam contracts](docs/contracts/seams.md)

## License

MIT OR Apache-2.0.
