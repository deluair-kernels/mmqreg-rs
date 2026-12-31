//! Pure-Rust (`std`-only, `#![forbid(unsafe_code)]`) panel & IV quantile regression suite:
//!
//! - Machado & Santos Silva (2019) Method of Moments Quantile Regression (`mmqreg` / `xtqreg`)
//!   with multi-way absorbed HDFE (cascading singleton dropping, exact connected-component `df_a`,
//!   symmetric Halperin MAP), pivoted Householder QR rank detection, short-$T$ scale positivity
//!   policies (`Strict`, `DropNonPositive`, `ClipPositive`), kernel sparsity `Den`, full VCE suite
//!   (`HC0`–`HC3`, `CRV1`, 2-way CGM `CRV2way`, `CRV3` cluster jackknife, Newey-West `HAC`,
//!   parallel cluster/pairs `Bootstrap`), cross-quantile Wald tests, and Koenker-Machado pseudo-$R^1$.
//! - Chernozhukov & Hansen (2005, 2008) Instrumental-Variables Quantile Regression (`ivqreg2`)
//!   via parallel Inverse Quantile Regression profile-score minimization and Kaplan & Sun (2017)
//!   smoothed 2-step GMM, Montiel Olea-Pflueger robust first-stage F, and weak-IV-robust
//!   Anderson-Rubin / Chernozhukov-Hansen dual confidence sets.
//! - Powell (2022) nonadditive fixed-effects panel Quantile Treatment Effects (`qregpd`) via
//!   smoothed 2-step GMM and zero-allocation adaptive parallel multi-chain MCMC
//!   (`std::thread::scope`) with Gelman-Rubin $\hat{R}$, ESS, Hansen $J$, and panel-cluster bootstrap.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod binfmt;
pub mod csv;
pub mod error;
pub mod hdfe;
pub mod ivqreg;
pub mod linalg;
pub mod mmqreg;
pub mod qregpd;

pub use binfmt::{
    parse_mmqreg_binary, read_mmqreg_binary, run_bench_bin, run_bench_bin_threaded, BenchBinResult,
    MmqregBinaryFixture,
};
pub use csv::{is_missing_token, CsvTable};
pub use error::{MmqregError, Result};
pub use hdfe::HdfePlan;
pub use ivqreg::{fit_ivqreg2, fit_ivqreg2_multi, DualInferenceResult, IvqregMethod, IvqregResult};
pub use mmqreg::{
    fit_mmqreg, fit_mmqreg_bench_fast, fit_mmqreg_with_options, BandwidthRule, CrossQuantileTest,
    KernelKind, MmqregOptions, MmqregResult, ScalePolicy, VceKind,
};
pub use qregpd::{fit_qregpd, fit_qregpd_multi, QregpdConfig, QregpdResult, QregpdSolver};
