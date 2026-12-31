# mmqreg-rs

High-speed Method of Moments Quantile Regression (`mmqreg` / `xtqreg`) with multi-way absorbed high-dimensional fixed effects, Instrumental-Variables Quantile Regression (`ivqreg2`) with weak-IV-robust dual inference, and Nonadditive Fixed-Effects Panel Quantile Treatment Effects (`qregpd`) in Pure Rust (`std`-only, `#![forbid(unsafe_code)]`) paired with an Apple Silicon ARM64+NEON Mach-O native kernel (`16.25 KiB`, zero `libc`, zero `libm`).

Replaces Stata `mmqreg`, `xtqreg`, `ivqreg2`, and `qregpd` workflows with Class A numerical parity (`max |diff| = 0.000e+00`).

## Estimators & Inference Surface

- **Machado & Santos Silva (2019) `mmqreg` / `xtqreg` (`mmqreg.rs`):**
  - Location-scale quantile regression $\beta(\tau) = \beta + q(\tau)\gamma$ across arbitrary quantiles simultaneously (`taus`).
  - Multi-way absorbed HDFE ($M \ge 0$ FE dimensions) via cascading singleton dropping, exact bipartite connected-component `df_a`, non-nested cluster `df_a_non_nested`, and symmetric Halperin Method of Alternating Projections (MAP) on both location and scale equations.
  - Strict positivity validation on fitted scale ($\hat{\sigma}_i > 0$), `Den` kernel sparsity estimation (Gaussian and Epanechnikov kernels with Silverman, Hall-Sheather, Bofinger, or fixed bandwidths), and exact Machado-Santos Silva (2019) analytical heteroskedastic-robust (`hc0`, `hc1`) and cluster-robust (`crv1`, 2-way `crv2way` CGM PSD-projected) joint $(QK) \times (QK)$ covariance with simultaneous cross-quantile Wald equality tests.
- **Chernozhukov & Hansen (2005, 2008) `ivqreg2` (`ivqreg.rs`):**
  - **Inverse Quantile Regression (IQR)** profile-score minimization via primal-dual Mehrotra interior-point linear QR (`qr_primal_dual`) and multi-start Nelder-Mead refinement.
  - **Kaplan & Sun (2017) Smoothed GMM** via continuation Levenberg-Marquardt / damped Newton-Raphson for arbitrary multi-dimensional endogenous treatments and overidentified instruments (with Hansen $J$-test and cluster-robust sandwich covariance).
  - **Weak-IV-Robust Dual Inference:** Anderson-Rubin / Chernozhukov-Hansen (2008) score test and grid inversion producing weak-IV-robust confidence sets (`ci_low`, `ci_high`, boundedness check) and `H0: alpha = 0` p-values alongside first-stage F diagnostics.
- **Powell (2022) Nonadditive FE Panel QTE `qregpd` (`qregpd.rs`):**
  - Preserves nonseparable rank similarity across panel units without imposing additive fixed effects, using within-unit orthogonalized instrument moments and global quantile-level identification.
  - **Smoothed 2-Step GMM** (continuation Levenberg-Marquardt + panel-unit cluster sandwich VCE) and **Adaptive Parallel Multi-Chain MCMC** (`std::thread::scope`, Haario adaptive Metropolis-Hastings targeting 23.4% acceptance rate, Gelman-Rubin $\hat{R}$ convergence diagnostic) plus optional parallel panel-cluster bootstrap SEs.
- **Apple Silicon ARM64+NEON Mach-O Kernel (`silicon/kernel_mmqreg.py`):**
  - Emits `build/silicon_mmqreg` (`16,635` bytes, `2,556` instructions, `94` 128-bit NEON `.2d` instructions, `movi.2d #0`, `svc #0x80` direct XNU syscalls, `CNTVCT_EL0` cycle timing, empty `nm -u`, valid ad-hoc `LC_CODE_SIGNATURE`).

## Measured Scale Benchmark (`mmqreg_scale_50k`, Apple M5)

Workload: $N = 50{,}000$ observations, $K = 6$ regressors, $Q = 3$ quantiles ($\tau \in \{0.1, 0.5, 0.9\}$), 2-way HDFE ($G_1 = 500$, $G_2 = 200$, $G_{\text{cl}} = 100$), running location & scale MAP demeaning, scale positivity verification, standardized residual sorting, Silverman bandwidth, Gaussian KDE, and exact MSS (2019) analytical HC1 + CRV1 SEs on `threads = 1` (`benchmarks/results.json`):

| Engine | Median (ms) | Peak RSS (MiB) | Speedup vs R | Speedup vs Python |
|---|---:|---:|---:|---:|
| Raw ARM64+NEON Mach-O (`build/silicon_mmqreg`) | 34.49 | 17.08 | 20.66x | 3.31x |
| C `-O3 -mcpu=native -lm` (`build/c_mmqreg`) | 42.75 | 17.00 | 16.67x | 2.67x |
| Pure Rust `std`-only (`mmqreg bench-bin`) | 54.92 | 31.03 | 12.98x | 2.08x |
| Python NumPy | 114.19 | 47.95 | 6.24x | 1.00x |
| R `fixest::feols` (`nthreads=1`) | 712.70 | 160.53 | 1.00x | 0.16x |

- **Class A Numerical Parity (`mmqreg_scale_50k`):** `max_abs_diff = 0.000e+00`, `max_rel_diff = 0.000e+00` across Silicon, C `-O3`, and Pure Rust.

## Usage

### Rust CLI

```bash
cargo build --release
./target/release/mmqreg bench-bin data/mmqreg_odd_1k.bin
./target/release/mmqreg mmqreg --input data.csv --y wage --x educ,exp --fe firm,year --cluster firm --taus 0.1,0.5,0.9 --vce crv1
./target/release/mmqreg ivqreg2 --input data.csv --y wage --d educ --x exp --z quarter --tau 0.5 --method iqr
./target/release/mmqreg qregpd --input data.csv --y wage --d union --x exp --id worker --tau 0.5 --solver both --chains 4
```

### Local Verification

```bash
./scripts/verify.sh
```
