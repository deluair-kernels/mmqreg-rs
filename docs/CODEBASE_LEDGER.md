# Codebase Ledger (`mmqreg-rs`)

Authoritative architecture, module inventory, numerical invariants, data provenance, and verification gates for `mmqreg-rs` (SOTA v2).

## Repository Layout

| Path | Role | Key Constraints / Notes |
|---|---|---|
| `crates/mmqreg-core/` | Pure-Rust `std`-only library (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero external deps) | No `.unwrap(`, `.expect(`, `panic!(`, `todo!(`, `unimplemented!(`, or `unsafe` in `src/` |
| `crates/mmqreg-core/src/mmqreg.rs` | Machado & Santos Silva (2019) `mmqreg` / `xtqreg` + fast cache-blocked SoA `fit_mmqreg_bench_fast` | Full VCE suite (`HC0`–`HC3`, `CRV1`, `CRV2way`, `CRV3`, `HAC`, `Bootstrap`), `ScalePolicy` (`Strict`, `DropNonPositive`, `ClipPositive`), Koenker–Machado `pseudo_r1`, quantile-crossing count |
| `crates/mmqreg-core/src/hdfe.rs` | Multi-way HDFE cascading singleton drop, bipartite connected-component `df_a`, cluster nesting `df_a_non_nested`, symmetric Halperin MAP | Compact `u32` FE arrays, zero-hash `remap_dense_fast`, unweighted SIMD-friendly sweep, `std::thread::scope` column parallelism |
| `crates/mmqreg-core/src/ivqreg.rs` | Chernozhukov & Hansen (2005, 2008) `ivqreg2` (parallel IQR + Kaplan–Sun Smoothed GMM) + adaptive weak-IV dual inference | Classical & heteroskedastic/cluster-robust first-stage `F`, `fit_ivqreg2_multi`, Hansen `J` |
| `crates/mmqreg-core/src/qregpd.rs` | Powell (2022) `qregpd` (Smoothed 2-Step GMM + zero-alloc parallel 4-chain adaptive MCMC + panel bootstrap) | Pre-allocated per-chain scratch buffers, Gelman–Rubin `R-hat`, minimum ESS, Hansen `J`, `fit_qregpd_multi` |
| `crates/mmqreg-core/src/linalg.rs` | Row/column-equilibrated Gauss–Jordan, in-place Cholesky, unit-norm column-pivoted Householder QR, Jacobi eigendecomposition / PSD projection / Moore–Penrose pinv, equilibrated `qr_primal_dual` | Scale-invariant across 15+ orders of magnitude (e.g., dollar income alongside binary indicators) |
| `crates/mmqreg-core/src/csv.rs` | Pure-`std` CSV + JSON tabular reader with listwise missing-value handling | Handles blank, `NA`, `N/A`, `NaN`, `null`, Stata `.` and `.a`–`.z`, integer-valued float IDs |
| `crates/mmqreg-core/src/binfmt.rs` | `MMQREG01` binary fixture reader & overflow-checked parser | Hardened against `u64` multiplication/addition overflows and out-of-bounds FE/cluster IDs |
| `crates/mmqreg-cli/src/main.rs` | CLI (`mmqreg`, `xtqreg`, `ivqreg2`, `qregpd`, `bench-bin`) with `--iters` / `--bench-iters` in-process timing | JSON output for estimation subcommands; exact `KEY=VALUE` format for `bench-bin` |
| `silicon/` | Hand-assembled Apple Silicon ARM64+NEON Mach-O emitter (`kernel_mmqreg.py`, `arm64.py`, `macho.py`, `runtime_helpers.py`) | Emits byte-reproducible `build/silicon_mmqreg` (`16,635` bytes, `2,620` insns, `94` NEON `.2d`, zero `libc`/`libm`) |
| `baselines/c/mmqreg.c` | Symmetric C `-O3 -mcpu=native` baseline with optional `--iters N` in-process `CLOCK_MONOTONIC` timing | Compiled with `-Wall -Wextra -Werror` |
| `data/` | Real public datasets (`nlswork.csv`, `sipp1991_401k.csv`, `chilean.csv`), `MMQREG01` parity binaries, `manifest.json`, `MANIFEST.md` | Every file SHA-256 verified by `data/generate_data.py --check` and `tests/test_binary_hygiene.py` |
| `benchmarks/` | `run_benchmarks.py`, `bench_stata.do`, `results.json` | Same-host 6-engine benchmark & parity suite (Rust 1T/MT, Silicon ARM64, C `-O3`, Python 3.12, R 4.6.2, StataNow 19.5 SE) |
| `scripts/verify.sh` | Single local 6-gate verification entry point | Strictly local CI; `.github/workflows` is forbidden |

## Known Quirks & Engineering Invariants

1. **Scale equilibration in real microdata:** Unscaled dollar covariates (e.g., `inc` in `sipp1991_401k.csv`, `sum(inc^2) ~ 1.9e13`) break naive `max_diag * tol` pivot thresholds on binary indicators. `solve_linear`, `pivoted_qr_full_rank`, and `qr_primal_dual` all apply row/column equilibration so rank detection and solves are unit-invariant.
2. **Bootstrap PRNG independence:** Each bootstrap replication in `run_mmqreg_bootstrap` hashes `(boot_seed ^ ((rep + 1) * 0xD6E8_FEB8_6659_FD93))` through SplitMix64 mixing before stepping with the Weyl constant `0x9E37_79B9_7F4A_7C15` so consecutive draws never share overlapping streams.
3. **Short-$T$ panel negative scale:** In real unbalanced panels with unit fixed effects (`nlswork` `idcode + year`), unrestricted OLS scale regression can produce negative fitted scales for `<0.3%` of rows. `ScalePolicy::Strict` (default) rejects this cleanly; `ScalePolicy::DropNonPositive` iteratively trims negative-scale rows and re-runs singleton dropping + MAP until `min_scale > 0`.
4. **Zero-allocation hot loops:** `fit_mmqreg_bench_fast` uses compact `u32` FE/cluster slices, unweighted MAP fast paths, group-level `max_delta` checks, cache-blocked (`BLK = 256`) SoA influence accumulation, and `sort_unstable_by(f64::total_cmp)`. `qregpd` MCMC pre-allocates thread-local scratch buffers once per chain.
5. **Stata batch invocation:** `benchmarks/bench_stata.do` sets `set type double` before `import delimited` and uses `:`-delimited variable/quantile arguments (avoiding Stata space/comma parsing ambiguity).
6. **Zero hosted CI:** Never add `.github/workflows/*.yml`. Run `./scripts/verify.sh` locally before every push.
