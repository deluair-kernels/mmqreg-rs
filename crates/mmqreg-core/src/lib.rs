//! Pure-Rust (`std`-only, `#![forbid(unsafe_code)]`) panel & IV quantile regression suite:
//!
//! - Machado & Santos Silva (2019) Method of Moments Quantile Regression (`mmqreg` / `xtqreg`)
//!   with multi-way absorbed HDFE (cascading singleton dropping, exact connected-component `df_a`,
//!   symmetric Halperin MAP), scale positivity validation, kernel sparsity `Den`, and analytical
//!   heteroskedastic-robust & cluster-robust joint cross-quantile covariance + Wald equality tests.
//! - Chernozhukov & Hansen (2005, 2008) Instrumental-Variables Quantile Regression (`ivqreg2`)
//!   via Inverse Quantile Regression profile-score minimization (1–2 endogenous treatments) and
//!   Kaplan & Sun (2017) smoothed 2-step GMM (multi-dimensional treatments), plus weak-IV-robust
//!   Anderson-Rubin / Chernozhukov-Hansen dual confidence sets.
//! - Powell (2022) nonadditive fixed-effects panel Quantile Treatment Effects (`qregpd`) via
//!   smoothed GMM and adaptive parallel multi-chain MCMC (`std::thread::scope`) with panel-cluster
//!   sandwich & bootstrap covariance.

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
    parse_mmqreg_binary, read_mmqreg_binary, run_bench_bin, BenchBinResult, MmqregBinaryFixture,
};
pub use csv::CsvTable;
pub use error::{MmqregError, Result};
pub use hdfe::HdfePlan;
pub use ivqreg::{fit_ivqreg2, DualInferenceResult, IvqregMethod, IvqregResult};
pub use mmqreg::{fit_mmqreg, BandwidthRule, CrossQuantileTest, KernelKind, MmqregResult, VceKind};
pub use qregpd::{fit_qregpd, QregpdConfig, QregpdResult, QregpdSolver};
