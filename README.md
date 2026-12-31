# mmqreg-rs

Pure-Rust (`std`-only, `#![forbid(unsafe_code)]`) implementation of **Machado & Santos Silva (2019)** Method of Moments Quantile Regression (`mmqreg` / `xtqreg`) with multi-way absorbed high-dimensional fixed effects, **Chernozhukov & Hansen (2005, 2008)** Instrumental-Variables Quantile Regression (`ivqreg2`) with weak-IV-robust dual inference, and **Powell (2022)** Nonadditive Fixed-Effects Panel Quantile Treatment Effects (`qregpd`), paired with an Apple Silicon ARM64+NEON Mach-O kernel (`16.25 KiB`, zero `libc`, zero `libm`).

Replaces Stata `mmqreg`, `xtqreg`, `ivqreg2`, and `qregpd` workflows with Class A numerical parity (`max |diff| = 0.000e+00` vs C `-O3`, Silicon ARM64+NEON, and Python; `1.00e-12` vs R `fixest`; `2.00e-12` vs StataNow 19.5 SE on real `nlswork`).

## Estimators & Inference Surface

- **Machado & Santos Silva (2019) `mmqreg` / `xtqreg` (`crates/mmqreg-core/src/mmqreg.rs`, `hdfe.rs`):**
  - Location-scale quantile regression $\beta(\tau) = \beta + q(\tau)\gamma$ across arbitrary quantiles simultaneously.
  - Multi-way absorbed HDFE ($M \ge 0$ dimensions): cascading singleton dropping, exact bipartite connected-component `df_a`, cluster-nesting `df_a_non_nested`, and symmetric Halperin MAP with zero-hash dense remapping and multi-column `std::thread::scope` parallelism.
  - Column-pivoted Householder QR rank detection (equilibrated across regressor scales) and row/column-equilibrated linear solvers.
  - Short-$T$ fitted scale positivity policies (`ScalePolicy::Strict`, `DropNonPositive`, `ClipPositive(floor)`), `Den` kernel sparsity estimation (Gaussian and Epanechnikov kernels; Silverman, Hall–Sheather, Bofinger, or fixed bandwidths), Koenker–Machado pseudo-$R^1(\tau)$, and conditional quantile-crossing checks.
  - Full covariance suite: `HC0`, `HC1`, `HC2`, `HC3`, one-way `CRV1`, two-way CGM `CRV2way` (Jacobi PSD-projected), MacKinnon–Nielsen–Webb (2023) `CRV3` cluster jackknife, Newey–West Bartlett-kernel `HAC`, and parallel cluster/pairs `Bootstrap`, plus simultaneous cross-quantile Wald equality tests (with Jacobi Moore–Penrose pseudoinverse fallback).
- **Chernozhukov & Hansen (2005, 2008) `ivqreg2` (`crates/mmqreg-core/src/ivqreg.rs`):**
  - Parallel Inverse Quantile Regression (IQR) profile-score minimization using scale-equilibrated Cholesky Mehrotra interior-point QR (`qr_primal_dual`) + multi-start Nelder–Mead refinement.
  - Kaplan & Sun (2017) continuation Levenberg–Marquardt smoothed 2-step GMM for arbitrary multi-dimensional endogenous treatments and overidentified instruments (Hansen $J$ test, cluster-robust sandwich VCE).
  - Classical and heteroskedastic/cluster-robust first-stage $F$ (Montiel Olea–Pflueger effective $F$ for single endogenous regressor) plus adaptive-grid weak-IV-robust Anderson–Rubin / Chernozhukov–Hansen dual confidence sets.
- **Powell (2022) Nonadditive FE Panel QTE `qregpd` (`crates/mmqreg-core/src/qregpd.rs`):**
  - Within-unit orthogonalized instrument moments preserving nonseparable rank similarity across panel units.
  - Smoothed 2-step GMM (continuation Levenberg–Marquardt + panel-unit cluster sandwich VCE + Hansen $J$) and zero-allocation adaptive parallel multi-chain MCMC (`std::thread::scope`, Haario covariance adaptation targeting `23.4%` acceptance, Gelman–Rubin $\hat{R}$, and minimum ESS), plus parallel panel-cluster bootstrap.
- **Native CSV & JSON Ingestion (`crates/mmqreg-core/src/csv.rs`):**
  - Auto-detects CSV and JSON (row-array or column-object) with listwise missing-value handling (blank, `NA`, `N/A`, `NaN`, `null`, Stata `.` and `.a`–`.z`).

## Same-Host Multi-Engine Benchmarks (Apple M4, 10 cores, 16 GiB)

All benchmarks measured on the same host (`Apple M4`, macOS `arm64`, `rustc 1.101.0`, `Apple clang 21.0.0 -O3 -mcpu=native`, `Python 3.12.13`, `R 4.6.2` with `fixest`/`quantreg`, `StataNow 19.5 SE` with `reghdfe 6.13.1` + Mata / `qreg`), 7–11 run medians from [`benchmarks/results.json`](benchmarks/results.json).

### 1. Real Empirical Panel `mmqreg`: NLSW (`data/nlswork.csv`)
$N = 27{,}741$ complete ($28{,}534$ raw, $793$ missing dropped), $K = 5$ regressors, $Q = 5$ quantiles ($\tau \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$), 2-way HDFE (`ind_code` + `year`, `df_a = 26`), clustered by `idcode` ($4{,}684$ worker clusters):

| Engine | Compute Median (ms) | Wall Median (ms) | Peak RSS (MiB) | Speedup vs Stata (Compute) | Max `\|diff\|` vs Rust 1T |
|---|---:|---:|---:|---:|---:|
| Pure Rust MT (`mmqreg-rs`, `--threads 0`) | **7.38** | 12.60 | 10.58 | **42.80x** | `1.00e-12` |
| Pure Rust 1T (`mmqreg-rs`, `--threads 1`) | **15.80** | 19.56 | 9.67 | **20.00x** | `0.00e+00` |
| Raw ARM64+NEON (`build/silicon_mmqreg`) | 18.14 | 20.46 | 9.36 | 17.42x | `0.00e+00` |
| C `-O3 -mcpu=native` (`build/c_mmqreg`) | 21.92 | 25.16 | 9.38 | 14.42x | `0.00e+00` |
| Python 3.12 (`numpy`) | 30.59 | 78.39 | 45.08 | 10.33x | `0.00e+00` |
| R 4.6.2 (`fixest::feols`, `nthreads=1`) | 47.00 | 346.36 | 164.81 | 6.72x | `1.00e-12` |
| StataNow 19.5 SE (`reghdfe` + Mata MSS) | 316.00 | 1726.98 | 209.34 | 1.00x | `2.00e-12` |

### 2. Large-Scale Empirical Stress Panel (`nlswork_scale_200k`)
$N = 200{,}000$ observations expanded deterministically from `data/nlswork.csv`, $K = 5$, $Q = 5$ quantiles, 2-way HDFE ($G_1 = 2{,}000 \times G_2 = 150$, `df_a = 2,149`, `df_a_non_nested = 150`), $G_{\text{cl}} = 500$:

| Engine | Compute Median (ms) | Wall Median (ms) | Peak RSS (MiB) | Speedup vs Stata | Speedup vs R | Speedup vs C `-O3` |
|---|---:|---:|---:|---:|---:|---:|
| Pure Rust MT (`--threads 0`) | **25.36** | 52.49 | 68.58 | **102.57x** | **7.81x** | **2.85x** |
| Pure Rust 1T (`--threads 1`) | **40.21** | 54.32 | 67.05 | **64.69x** | **4.92x** | **1.80x** |
| Raw ARM64+NEON (`silicon_mmqreg`) | 58.20 | 67.79 | 58.05 | 44.69x | 3.40x | 1.24x |
| C `-O3 -mcpu=native` (`c_mmqreg`) | 72.32 | 81.41 | 56.91 | 35.96x | 2.74x | 1.00x |
| Python 3.12 (`numpy`) | 182.19 | 247.90 | 131.39 | 14.28x | 1.09x | 0.40x |
| R 4.6.2 (`fixest::feols`, `nthreads=1`) | 198.00 | 1006.17 | 295.19 | 13.14x | 1.00x | 0.37x |
| StataNow 19.5 SE (`reghdfe` + Mata MSS) | 2601.00 | 6592.42 | 410.48 | 1.00x | 0.08x | 0.03x |

- `nlswork_scale_200k` parity: `0.00e+00` across Rust 1T, Rust MT, C `-O3`, Silicon ARM64+NEON, and Python; `7.52e-09` vs StataNow 19.5 SE across all 50 coefficients and standard errors (a 1-DoF nested-FE convention difference `149` vs `150` in `reghdfe`).
- On the legacy `mmqreg_scale_50k.bin` ($N = 50{,}000$, $K = 6$, $Q = 3$, 2-way HDFE $500 \times 200$): Pure Rust MT `7.33 ms` (**130.4x** vs StataNow `956.0 ms`, **9.0x** vs R `66.0 ms`, **6.0x** vs Python `44.17 ms`, **2.85x** vs C `-O3` `20.90 ms`), Pure Rust 1T `11.33 ms` (**1.84x** vs C `-O3`), `max_abs_diff = 0.00e+00`.

### 3. Real Empirical `ivqreg2` & `qregpd` Timings
- **`data/sipp1991_401k.csv` ($N = 9{,}915$, $\tau = 0.50$, 11 regressors + 21-point dual CI):** Rust Smoothed GMM `346.4 ms` ($\hat{\alpha} = \$5{,}455.42$), Rust IQR `10.21 s` ($\hat{\alpha} = \$5{,}524.10$, 81 grid + Nelder–Mead + 21 dual QRs), R `quantreg::rq` 81-point grid only `2.11 s` ($\hat{\alpha} = \$5{,}550.00$), StataNow 19.5 SE `qreg` 21-point grid only `7.87 s` ($\hat{\alpha} = \$5{,}500.00$).
- **`data/chilean.csv` ($N = 2{,}544$, $497$ plants, $\tau = 0.50$):** Rust Smoothed 2-Step GMM `0.98 ms` (**18.6x** faster than Python `scipy.optimize` `18.21 ms`, $\hat{\theta}_0 = 0.0590$ vs `0.0589`); Rust full Smoothed + 4-chain adaptive MCMC (`5,600` draws) `24.74 ms` ($\hat{R}_{\max} = 1.026$, accept rate `24.6%`).

## Real Empirical Findings

### A. NLSW Log-Wage Distribution (`data/nlswork.csv`, `mmqreg`, `ind_code + year` FE, worker-clustered `CRV1`)
Complete cases: $N = 27{,}741$ ($793$ missing dropped from $28{,}534$), `df_a = 26`, $4{,}684$ worker clusters, `min_scale = 0.1636`, `0` quantile crossings, location within-$R^2 = 0.1786$, joint slope-equality test $\chi^2(8) = 95.89$ ($p < 10^{-12}$):

| Regressor | Location $\hat{\beta}$ (SE) | Scale $\hat{\gamma}$ (SE) | $\tau = 0.10$ | $\tau = 0.50$ | $\tau = 0.90$ | Equality $p$ |
|---|---:|---:|---:|---:|---:|---:|
| `ttl_exp` | `0.0372` (`0.0022`) | `+0.0087` (`0.0012`) | `0.0242` (`0.0029`) | `0.0367` (`0.0022`) | `0.0509` (`0.0028`) | `3.5e-11` |
| `tenure` | `0.0129` (`0.0016`) | `-0.0070` (`0.0009`) | `0.0234` (`0.0021`) | `0.0133` (`0.0016`) | `0.0019` (`0.0023`) | `6.0e-12` |
| `msp` | `0.0259` (`0.0081`) | `-0.0023` (`0.0046`) | `0.0293` (`0.0098`) | `0.0260` (`0.0080`) | `0.0222` (`0.0116`) | `0.9925` |
| `south` | `-0.1395` (`0.0092`) | `-0.0143` (`0.0051`) | `-0.1181` (`0.0108`) | `-0.1387` (`0.0092`) | `-0.1619` (`0.0134`) | `0.1008` |
| `not_smsa` | `-0.1881` (`0.0098`) | `-0.0121` (`0.0055`) | `-0.1702` (`0.0118`) | `-0.1875` (`0.0098`) | `-0.2071` (`0.0139`) | `0.3003` |

*Short-$T$ Worker + Year FE (`idcode + year`, `df_a = 4,119`, `ScalePolicy::DropNonPositive` trims `68` negative-scale rows $\to N_{\text{eff}} = 27{,}416$, $4{,}105$ clusters):* `ttl_exp` $\hat{\beta}(0.50) = 0.0325$ across all VCEs: `HC0` `0.001616`, `HC1` `0.001753`, `HC2` `0.001616`, `HC3` `0.001617`, `HAC` `0.002216`, `CRV1` `0.002438`, `CRV3` `0.002440`, `Bootstrap (60 reps)` `0.002538`.

### B. 1991 SIPP 401(k) Net Financial Assets (`data/sipp1991_401k.csv`, `ivqreg2`, $N = 9{,}915$)
Outcome `net_tfa` (USD) on endogenous 401(k) participation `p401`, instrumented by eligibility `e401`, controlling for `inc, age, fsize, educ, marr, twoearn, db, pira, hown` (classical first-stage $F = 12{,}594.96$, heteroskedastic-robust effective $F = 7{,}550.52$):

| Quantile $\tau$ | IQR $\hat{\alpha}$ (USD) | IQR SE | Smoothed GMM $\hat{\alpha}$ | Weak-IV 95% Dual CI (IQR) | Bounded |
|---:|---:|---:|---:|---:|---|
| `0.10` | `3,209.45` | `500.22` | `8,178.07` | `[2,490.13, 3,928.76]` | Yes |
| `0.25` | `3,566.43` | `318.94` | `3,607.17` | `[2,847.11, 3,926.08]` | Yes |
| `0.50` | `5,524.10` | `550.10` | `5,455.42` | `[4,445.13, 6,603.08]` | Yes |
| `0.75` | `9,135.00` | `1,155.26` | `8,989.42` | `[6,977.05, 11,292.94]` | Yes |
| `0.90` | `14,876.46` | `3,004.64` | `9,857.22` | `[9,468.11, 19,683.88]` | Yes |

### C. Chilean Manufacturing Plant Panel (`data/chilean.csv`, `qregpd`, $N = 2{,}544$, $497$ plants)
Outcome `Y` on treatment `sX` and controls `pX, inv`, unit `idvar`, 4-chain adaptive MCMC (`400` burn-in, `1,000` draws/chain):

| Quantile $\tau$ | MCMC $\hat{\theta}_{sX}$ (SD) | Smoothed GMM $\hat{\theta}_{sX}$ (SE) | Accept Rate | $\hat{R}_{\max}$ | $\text{ESS}_{\min}$ | Time (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.25` | `0.0248` (`0.0582`) | `0.0484` (`0.0977`) | `20.2%` | `1.369` | `133.0` | `24.54` |
| `0.50` | `0.0656` (`0.0429`) | `0.0590` (`0.0442`) | `24.6%` | `1.026` | `108.2` | `24.74` |
| `0.75` | `0.1540` (`0.0845`) | `0.1315` (`0.0608`) | `22.8%` | `1.043` | `124.8` | `27.49` |

## Usage

```bash
cargo build --release

# 1. Real NLSW panel mmqreg (2-way HDFE, listwise missing handling, CRV1/CRV3/HC0-HC3/HAC/Bootstrap)
./target/release/mmqreg mmqreg --input data/nlswork.csv --y ln_wage \
  --x ttl_exp,tenure,msp,south,not_smsa --fe ind_code,year --cluster idcode \
  --taus 0.1,0.25,0.5,0.75,0.9 --vce crv1

# Short-T worker + year FE with negative-scale trimming and CRV3 cluster jackknife
./target/release/mmqreg mmqreg --input data/nlswork.csv --y ln_wage \
  --x ttl_exp,tenure,msp,south,not_smsa --fe idcode,year --cluster idcode \
  --taus 0.1,0.5,0.9 --vce crv3 --scale-policy drop

# 2. SIPP 1991 401(k) IV-QR with weak-IV-robust dual inference
./target/release/mmqreg ivqreg2 --input data/sipp1991_401k.csv --y net_tfa \
  --d p401 --x inc,age,fsize,educ,marr,twoearn,db,pira,hown --z e401 \
  --tau 0.5 --method iqr --dual-grid-pts 61

# 3. Powell (2022) nonadditive FE panel QTE on Chilean plants
./target/release/mmqreg qregpd --input data/chilean.csv --y Y --d sX \
  --x pX,inv --id idvar --tau 0.5 --solver both --chains 4 --burn 400 --draws 1000

# 4. In-process benchmark kernel (1T or multi-thread)
./target/release/mmqreg bench-bin data/mmqreg_scale_50k.bin --threads 0 --iters 11

# 5. Full local verification (6 gates, zero hosted CI)
./scripts/verify.sh
```

## Honest Limitations

- **Smoothed GMM at extreme skewed tails:** On heavy-tailed wealth data with a point mass at zero (`sipp1991_401k.csv` at $\tau \in \{0.10, 0.90\}$), global-bandwidth Kaplan–Sun Gaussian smoothing exhibits finite-sample smoothing bias relative to exact non-smoothed IQR; use `--method iqr` for tail quantiles on highly skewed outcomes.
- **IQR speed vs R `quantreg::rq`:** Each IQR call runs 81 grid QRs + 3 multi-start Nelder–Mead refinements + dual-inference grid QRs using a pure-`std` primal-dual solver (`O(n p^2)` dense Cholesky). For $N \approx 10{,}000$, R's Fortran Frisch–Newton `rq(..., method="fn")` with preprocessing is faster for the raw grid scan (`2.11 s` vs `10.21 s` for full Rust IQR + Nelder–Mead + dual CI); for fast multi-dimensional IV-QR at interior quantiles, `--method smoothed` runs in `346 ms`.
- **Short-$T$ panel MCMC mixing:** At $\tau = 0.25$ on `chilean.csv` (`497` plants), `400` burn-in + `1,000` draws yields $\hat{R}_{\max} = 1.37$; increase `--burn 1500 --draws 4000` for tighter tail-quantile chain convergence.
- **Nested-FE DoF convention:** When one FE dimension is strictly nested inside the cluster variable, `mmqreg-rs` sets `df_a_non_nested` to the cardinality of the non-nested FE(s) (`150` on `nlswork_scale_200k`), whereas Stata `reghdfe` absorbs the redundant intercept inside the nested FE (`149`), creating a `~1e-8` SE difference at $N = 200{,}000$.
- **Data provenance:** See [`data/MANIFEST.md`](data/MANIFEST.md) for sources, vintages, missingness, and SHA-256 receipts.
