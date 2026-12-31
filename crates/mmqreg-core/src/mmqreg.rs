//! Machado & Santos Silva (2019) Method of Moments Quantile Regression (`mmqreg` / `xtqreg`)
//! with multi-way absorbed HDFE, scale positivity handling, kernel sparsity estimation (`Den`),
//! and full analytical/clustered/jackknife/HAC/bootstrap joint cross-quantile covariance.

use std::collections::HashMap;

use crate::binfmt::BenchBinResult;
use crate::error::{MmqregError, Result};
use crate::hdfe::HdfePlan;
use crate::linalg::{
    chi2_sf, identify_full_rank_cols, invert_matrix, mat_vec_mul, norm_pdf, norm_ppf,
    pinv_symmetric, pivoted_qr_full_rank, project_psd, silverman_bandwidth, solve_linear,
    two_sided_normal_p, type7_quantile_sorted,
};

/// Kernel function for `Den` sparsity / density estimation at `q(tau)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelKind {
    /// Gaussian kernel `phi(u)`.
    Gaussian,
    /// Epanechnikov kernel `0.75 * (1 - u^2)` on `|u| <= 1`.
    Epanechnikov,
}

impl KernelKind {
    /// Parse kernel string (`gaussian`, `epanechnikov`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gaussian" | "normal" | "gauss" => Ok(Self::Gaussian),
            "epanechnikov" | "epan" => Ok(Self::Epanechnikov),
            other => Err(MmqregError::InvalidParameter(format!(
                "unknown kernel '{other}'"
            ))),
        }
    }
}

/// Bandwidth selection rule for `Den` density estimation of standardized residuals `U`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandwidthRule {
    /// Silverman rule of thumb: `0.9 * min(sd, iqr/1.3489795) * n^(-0.2)`.
    Silverman,
    /// Hall-Sheather (1988) quantile bandwidth rule.
    HallSheather,
    /// Bofinger (1975) quantile bandwidth rule.
    Bofinger,
    /// Explicit positive bandwidth.
    Fixed(f64),
}

impl BandwidthRule {
    /// Parse bandwidth rule (`silverman`, `hs`, `bofinger`, or positive float).
    pub fn parse(s: &str) -> Result<Self> {
        let low = s.trim().to_ascii_lowercase();
        match low.as_str() {
            "silverman" | "silv" => Ok(Self::Silverman),
            "hs" | "hall-sheather" | "hallsheather" => Ok(Self::HallSheather),
            "bofinger" | "bof" => Ok(Self::Bofinger),
            _ => {
                let val: f64 = s.trim().parse().map_err(|_| {
                    MmqregError::InvalidParameter(format!("invalid bandwidth spec '{s}'"))
                })?;
                if !val.is_finite() || val <= 0.0 {
                    return Err(MmqregError::InvalidParameter(
                        "fixed bandwidth must be finite and > 0".into(),
                    ));
                }
                Ok(Self::Fixed(val))
            }
        }
    }
}

/// Policy for handling non-positive unrestricted fitted scale (`sigma_hat <= 0`) in short-T panels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalePolicy {
    /// Strict theoretical positivity: return an error if any observation has `sigma_hat <= 1e-12`.
    Strict,
    /// Iteratively drop observations with `sigma_hat <= 1e-12` and re-run HDFE singleton drop + MAP
    /// until `min_i sigma_hat_i > 1e-12` (Machado & Santos Silva 2019 short-T trimming).
    DropNonPositive,
    /// Floor fitted scale at `max(sigma_hat_i, floor)` while reporting `n_nonpos_scale` count.
    ClipPositive(f64),
}

impl ScalePolicy {
    /// Parse scale positivity policy (`strict`, `drop`/`trim`, or `clip:<floor>`).
    pub fn parse(s: &str) -> Result<Self> {
        let low = s.trim().to_ascii_lowercase();
        match low.as_str() {
            "strict" => Ok(Self::Strict),
            "drop" | "trim" | "drop-nonpos" => Ok(Self::DropNonPositive),
            "clip" => Ok(Self::ClipPositive(1e-4)),
            _ if low.starts_with("clip:") => {
                let val: f64 = low[5..].parse().map_err(|_| {
                    MmqregError::InvalidParameter(format!("invalid clip floor in '{s}'"))
                })?;
                if !val.is_finite() || val <= 0.0 {
                    return Err(MmqregError::InvalidParameter(
                        "clip floor must be finite and > 0".into(),
                    ));
                }
                Ok(Self::ClipPositive(val))
            }
            other => Err(MmqregError::InvalidParameter(format!(
                "unknown scale policy '{other}' (expected strict, drop, or clip[:floor])"
            ))),
        }
    }
}

/// Variance-covariance estimator for `mmqreg` / `xtqreg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VceKind {
    /// Asymptotic heteroskedastic-robust (HC0, Machado-Santos Silva 2019).
    Hc0,
    /// Small-sample degrees-of-freedom adjusted heteroskedastic-robust (HC1).
    Hc1,
    /// Leverage-adjusted heteroskedastic-robust (HC2, `(1 - h_ii)^{-1/2}`).
    Hc2,
    /// Jackknife-approximate leverage-adjusted heteroskedastic-robust (HC3, `(1 - h_ii)^{-1}`).
    Hc3,
    /// One-way cluster-robust VCE (CRV1).
    Cluster1,
    /// Two-way cluster-robust VCE (Cameron-Gelbach-Miller 2011 with PSD projection).
    Cluster2,
    /// MacKinnon-Nielsen-Webb (2023) cluster jackknife VCE (CRV3).
    Crv3,
    /// Newey-West Bartlett-kernel Heteroskedasticity and Autocorrelation Consistent VCE (HAC).
    Hac,
    /// Parallel pairs / cluster bootstrap VCE (`std::thread::scope`).
    Bootstrap,
}

impl VceKind {
    /// Parse VCE option (`hc0`, `hc1`, `hc2`, `hc3`, `crv1`, `crv2way`, `crv3`, `hac`, `bootstrap`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hc" | "hc0" | "robust" | "mss" => Ok(Self::Hc0),
            "hc1" => Ok(Self::Hc1),
            "hc2" => Ok(Self::Hc2),
            "hc3" => Ok(Self::Hc3),
            "crv1" | "cluster" | "cluster1" | "cl1" => Ok(Self::Cluster1),
            "crv2way" | "cluster2" | "twoway" | "cgm" => Ok(Self::Cluster2),
            "crv3" | "jackknife" | "jk" => Ok(Self::Crv3),
            "hac" | "nw" | "newey-west" => Ok(Self::Hac),
            "boot" | "bootstrap" => Ok(Self::Bootstrap),
            other => Err(MmqregError::InvalidParameter(format!(
                "unknown VCE kind '{other}'"
            ))),
        }
    }
}

/// Configuration options for [`fit_mmqreg_with_options`].
#[derive(Debug, Clone)]
pub struct MmqregOptions {
    /// Kernel for `Den` sparsity estimation.
    pub kernel: KernelKind,
    /// Bandwidth selection rule.
    pub bw_rule: BandwidthRule,
    /// Variance-covariance estimator.
    pub vce: VceKind,
    /// Whether to include an intercept when no fixed effects are absorbed.
    pub add_intercept: bool,
    /// Policy for handling non-positive unrestricted fitted scale (`sigma_hat <= 0`).
    pub scale_policy: ScalePolicy,
    /// Optional explicit lag truncation for `VceKind::Hac` (`None` uses Newey-West `floor(4*(n/100)^(2/9))`).
    pub hac_lags: Option<usize>,
    /// Number of replications for `VceKind::Bootstrap` (default `200`).
    pub boot_reps: usize,
    /// Deterministic seed for `VceKind::Bootstrap`.
    pub boot_seed: u64,
    /// Number of worker threads (`1` for deterministic single-thread, `0` for auto).
    pub threads: usize,
}

impl Default for MmqregOptions {
    fn default() -> Self {
        Self {
            kernel: KernelKind::Gaussian,
            bw_rule: BandwidthRule::Silverman,
            vce: VceKind::Hc1,
            add_intercept: true,
            scale_policy: ScalePolicy::Strict,
            hac_lags: None,
            boot_reps: 200,
            boot_seed: 42,
            threads: 1,
        }
    }
}

/// Cross-quantile slope equality test for regressor `j`: `H0: beta_j(tau_1) = ... = beta_j(tau_Q)`.
#[derive(Debug, Clone)]
pub struct CrossQuantileTest {
    /// Index of regressor in kept columns `0..k_kept`.
    pub regressor_idx: usize,
    /// Wald chi-square statistic.
    pub chi2: f64,
    /// Degrees of freedom (`Q - 1`).
    pub df: usize,
    /// Asymptotic p-value.
    pub p_value: f64,
}

/// Full output of Machado & Santos Silva (2019) `mmqreg` / `xtqreg`.
#[derive(Debug, Clone)]
pub struct MmqregResult {
    /// Target quantiles `taus` (length `Q`).
    pub taus: Vec<f64>,
    /// Original observations.
    pub n_orig: usize,
    /// Active observations after singleton dropping (and optional scale trimming).
    pub n_eff: usize,
    /// Dropped singleton observations (plus scale-trimmed rows under `ScalePolicy::DropNonPositive`).
    pub n_dropped: usize,
    /// Count of observations with non-positive unrestricted fitted scale encountered (dropped or clipped).
    pub n_nonpos_scale: usize,
    /// Number of kept regressors (including intercept if added).
    pub k_kept: usize,
    /// Indices of original `X` columns kept (non-collinear).
    pub kept_x_indices: Vec<usize>,
    /// Whether an intercept was included in the design matrix.
    pub has_intercept: bool,
    /// Estimated condition number of the demeaned design matrix `X` from pivoted Householder QR.
    pub condition_number: f64,
    /// Total absorbed FE degrees of freedom `df_a`.
    pub df_a: usize,
    /// Non-nested absorbed FE degrees of freedom `df_a_non_nested`.
    pub df_a_non_nested: usize,
    /// Number of MAP iterations for location/X absorption.
    pub map_iters_loc: usize,
    /// Number of MAP iterations for scale absorption.
    pub map_iters_scale: usize,
    /// Number of clusters (`0` for HC/HAC, `G` for cluster/CRV3).
    pub n_clusters: usize,
    /// Within-FE `R^2` of the location equation.
    pub r2_loc_within: f64,
    /// Within-FE `R^2` of the scale equation.
    pub r2_scale_within: f64,
    /// Koenker-Machado (1999) quantile pseudo-`R^1(tau)` per quantile (length `Q`).
    pub pseudo_r1: Vec<f64>,
    /// Count of observation-quantile pairs violating conditional quantile monotonicity (`0` under strict positive scale).
    pub n_quantile_crossings: usize,
    /// Location coefficients `beta` (length `k_kept`).
    pub beta_loc: Vec<f64>,
    /// Location standard errors (length `k_kept`).
    pub se_loc: Vec<f64>,
    /// Scale coefficients `gamma` (length `k_kept`).
    pub gamma_scale: Vec<f64>,
    /// Scale standard errors (length `k_kept`).
    pub se_scale: Vec<f64>,
    /// Quantile values `q(tau)` of standardized residuals `U` (length `Q`).
    pub q_tau: Vec<f64>,
    /// Kernel density estimates `Den = f_U(q(tau))` (length `Q`).
    pub density: Vec<f64>,
    /// Bandwidth used per quantile (length `Q`).
    pub bandwidths: Vec<f64>,
    /// Quantile regression coefficients `beta(tau) = beta + q(tau) * gamma` (`Q * k_kept`, row-major by `q`).
    pub beta_q: Vec<f64>,
    /// Standard errors for `beta(tau)` (`Q * k_kept`).
    pub se_q: Vec<f64>,
    /// Z statistics for `beta(tau)` (`Q * k_kept`).
    pub z_q: Vec<f64>,
    /// Two-sided p-values for `beta(tau)` (`Q * k_kept`).
    pub p_q: Vec<f64>,
    /// Full joint `(Q * k_kept) x (Q * k_kept)` asymptotic covariance matrix across all quantiles.
    pub vcov_joint: Vec<f64>,
    /// Simultaneous cross-quantile equality tests for each regressor (`k_kept` entries when `Q >= 2`).
    pub cross_quantile_tests: Vec<CrossQuantileTest>,
    /// Joint Wald test of pure location shift (`H0: beta_j(tau_1)=...=beta_j(tau_Q)` for all non-intercept slopes).
    pub joint_equality_chi2: f64,
    /// Degrees of freedom for `joint_equality_chi2`.
    pub joint_equality_df: usize,
    /// P-value for `joint_equality_chi2`.
    pub joint_equality_p: f64,
    /// Minimum fitted scale `min_i sigma_hat_i` (guaranteed `> 0`).
    pub min_scale: f64,
    /// Maximum fitted scale `max_i sigma_hat_i`.
    pub max_scale: f64,
}

/// Fit Machado & Santos Silva (2019) `mmqreg` / `xtqreg` across multiple quantiles simultaneously.
#[allow(clippy::too_many_arguments)]
pub fn fit_mmqreg(
    y: &[f64],
    x_cols: &[Vec<f64>],
    fe_cols: &[Vec<u32>],
    cluster_cols: &[Vec<u32>],
    weights: Option<&[f64]>,
    taus: &[f64],
    kernel: KernelKind,
    bw_rule: BandwidthRule,
    vce: VceKind,
    add_intercept: bool,
) -> Result<MmqregResult> {
    let opts = MmqregOptions {
        kernel,
        bw_rule,
        vce,
        add_intercept,
        ..MmqregOptions::default()
    };
    fit_mmqreg_with_options(y, x_cols, fe_cols, cluster_cols, weights, taus, &opts)
}

/// Fit Machado & Santos Silva (2019) `mmqreg` / `xtqreg` with full SOTA options
/// (`ScalePolicy`, HC0–HC3, CRV1–CRV3, HAC, parallel bootstrap, threading).
pub fn fit_mmqreg_with_options(
    y: &[f64],
    x_cols: &[Vec<f64>],
    fe_cols: &[Vec<u32>],
    cluster_cols: &[Vec<u32>],
    weights: Option<&[f64]>,
    taus: &[f64],
    opts: &MmqregOptions,
) -> Result<MmqregResult> {
    let (res, _) =
        fit_mmqreg_internal(y, x_cols, fe_cols, cluster_cols, weights, taus, opts, None)?;
    Ok(res)
}

/// Ultra-fast zero-inner-allocation Class-A 2-way HDFE `mmqreg` kernel shared with `bench-bin`.
/// Produces exact parity with `fit_mmqreg`, C `-O3`, and the Apple Silicon ARM64+NEON kernel.
#[allow(clippy::too_many_arguments)]
pub fn fit_mmqreg_bench_fast(
    y: &[f64],
    x_cols: &[Vec<f64>],
    fe1: &[u32],
    fe2: &[u32],
    cl: &[u32],
    taus: &[f64],
    max_iters: usize,
    threads: usize,
) -> Result<BenchBinResult> {
    let n = y.len();
    let k = x_cols.len();
    let q = taus.len();
    if n < 3 || k == 0 || q == 0 {
        return Err(MmqregError::InvalidInput(
            "invalid dimensions for fast mmqreg kernel".into(),
        ));
    }
    let eff_threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
    } else {
        threads
    };

    let fe_refs: [&[u32]; 2] = [fe1, fe2];
    let cl_refs: [&[u32]; 1] = [cl];
    let plan = HdfePlan::build(n, &fe_refs, None, &cl_refs)?;
    let n_eff = plan.n_eff;
    let df_a = plan.df_a;
    let df_a_nn = plan.df_a_non_nested;

    // Dense cluster IDs for active rows (zero HashMap via remap_dense_fast)
    let cl_active: Vec<u32> = if plan.n_dropped == 0 {
        cl.to_vec()
    } else {
        plan.active_indices.iter().map(|&i| cl[i]).collect()
    };
    let (cl_eff, gcl_act) = crate::hdfe::remap_dense_fast(&cl_active);
    if gcl_act < 2 || n_eff <= k + df_a || n_eff <= k + df_a_nn {
        return Err(MmqregError::NumericalFailure(
            "insufficient degrees of freedom or clusters".into(),
        ));
    }

    // Build contiguous active work columns [X_0..X_{k-1}, Y]
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k + 1);
    if plan.n_dropped == 0 {
        for col in x_cols {
            cols.push(col.clone());
        }
        cols.push(y.to_vec());
    } else {
        for col in x_cols {
            cols.push(plan.active_indices.iter().map(|&i| col[i]).collect());
        }
        cols.push(plan.active_indices.iter().map(|&i| y[i]).collect());
    }

    let map_iters_loc = plan.demean_columns_threaded(&mut cols, 1e-11, max_iters, eff_threads)?;
    let y_dm = cols
        .pop()
        .ok_or_else(|| MmqregError::NumericalFailure("missing demeaned y".into()))?;
    let x_dm = cols;

    // Gram matrix X'X and X'y
    let mut xtx = vec![0.0_f64; k * k];
    let mut xty = vec![0.0_f64; k];
    for a in 0..k {
        let xa = &x_dm[a];
        let mut sy = 0.0_f64;
        for (&v, &yv) in xa.iter().zip(y_dm.iter()) {
            sy += v * yv;
        }
        xty[a] = sy;
        for b in a..k {
            let xb = &x_dm[b];
            let mut s = 0.0_f64;
            for (&va, &vb) in xa.iter().zip(xb.iter()) {
                s += va * vb;
            }
            xtx[a * k + b] = s;
            xtx[b * k + a] = s;
        }
    }
    let xtx_inv = invert_matrix(&xtx, k)?;
    let beta_loc = mat_vec_mul(&xtx_inv, &xty, k, k);

    // Location residuals e1 and |e1|
    let mut e1 = vec![0.0_f64; n_eff];
    let mut abs_e1 = vec![0.0_f64; n_eff];
    for i in 0..n_eff {
        let mut fit = 0.0_f64;
        for j in 0..k {
            fit += x_dm[j][i] * beta_loc[j];
        }
        let r = y_dm[i] - fit;
        e1[i] = r;
        abs_e1[i] = r.abs();
    }

    // Scale MAP on |e1|
    let mut abs_cols = vec![abs_e1.clone()];
    let map_iters_scale = plan.demean_columns_threaded(&mut abs_cols, 1e-11, max_iters, 1)?;
    let abs_e1_dm = &abs_cols[0];

    let mut x_abs = vec![0.0_f64; k];
    for a in 0..k {
        let xa = &x_dm[a];
        let mut s = 0.0_f64;
        for (&va, &ae) in xa.iter().zip(abs_e1_dm.iter()) {
            s += va * ae;
        }
        x_abs[a] = s;
    }
    let gamma_scale = mat_vec_mul(&xtx_inv, &x_abs, k, k);

    // Scale residuals e2, sigma, U = e1/sigma, inv_sigma
    let mut e2 = vec![0.0_f64; n_eff];
    let mut u_vec = vec![0.0_f64; n_eff];
    let mut inv_sigma = vec![0.0_f64; n_eff];
    for i in 0..n_eff {
        let mut fit = 0.0_f64;
        for j in 0..k {
            fit += x_dm[j][i] * gamma_scale[j];
        }
        let r2 = abs_e1_dm[i] - fit;
        let sig = abs_e1[i] - r2;
        if !sig.is_finite() || sig <= 1e-12 {
            return Err(MmqregError::NonFiniteData(format!(
                "fitted scale sigma_hat <= 0 ({sig:.3e})"
            )));
        }
        e2[i] = r2;
        u_vec[i] = e1[i] / sig;
        inv_sigma[i] = 1.0 / sig;
    }

    // FE projection of 1/sigma -> p_hat = inv_sigma - demean(inv_sigma)
    let mut inv_sig_cols = vec![inv_sigma.clone()];
    let _ = plan.demean_columns_threaded(&mut inv_sig_cols, 1e-11, max_iters, 1)?;
    let inv_sig_dm = &inv_sig_cols[0];
    let mut p_hat = vec![0.0_f64; n_eff];
    for i in 0..n_eff {
        p_hat[i] = inv_sigma[i] - inv_sig_dm[i];
    }

    // v_bar = (1/n_eff) * X_dm' * inv_sigma
    let inv_n = 1.0 / (n_eff as f64);
    let mut v_bar = vec![0.0_f64; k];
    for a in 0..k {
        let xa = &x_dm[a];
        let mut s = 0.0_f64;
        for (&va, &isig) in xa.iter().zip(inv_sigma.iter()) {
            s += va * isig;
        }
        v_bar[a] = s * inv_n;
    }
    let xtx_inv_vbar = mat_vec_mul(&xtx_inv, &v_bar, k, k);

    // Fast unstable sort on flat Vec<f64> (inlined driftsort/pdqsort)
    let mut u_sorted = u_vec.clone();
    u_sorted.sort_unstable_by(f64::total_cmp);
    let bw = silverman_bandwidth(&u_vec, &u_sorted, None)?;
    let inv_bw = 1.0 / bw;

    // Precompute X_inv = X_dm * XTX_inv in SoA (k columns of length n_eff) - ZERO inner allocs!
    let mut x_inv_cols: Vec<Vec<f64>> = vec![vec![0.0_f64; n_eff]; k];
    for a in 0..k {
        let dst = &mut x_inv_cols[a];
        let row = &xtx_inv[a * k..(a + 1) * k];
        for (b, &coeff) in row.iter().enumerate() {
            let xb = &x_dm[b];
            for (d, &xbi) in dst.iter_mut().zip(xb.iter()) {
                *d += coeff * xbi;
            }
        }
    }

    // Precompute scalar p_e1_v1[i] = inv_n * p_hat[i] * e1[i] + e1[i] * (x_i' xtx_inv_vbar)
    // and p_e2_v2[i] = inv_n * p_hat[i] * e2[i] + e2[i] * (x_i' xtx_inv_vbar)
    let mut xdot_v = vec![0.0_f64; n_eff];
    for (b, &coeff) in xtx_inv_vbar.iter().enumerate() {
        let xb = &x_dm[b];
        for (d, &xbi) in xdot_v.iter_mut().zip(xb.iter()) {
            *d += coeff * xbi;
        }
    }
    let mut term1 = vec![0.0_f64; n_eff];
    let mut term2 = vec![0.0_f64; n_eff];
    for i in 0..n_eff {
        term1[i] = (inv_n * p_hat[i] + xdot_v[i]) * e1[i];
        term2[i] = (inv_n * p_hat[i] + xdot_v[i]) * e2[i];
    }

    let scale_hc1 = (n_eff as f64) / ((n_eff - k - df_a) as f64);
    let scale_cl = ((gcl_act as f64) / ((gcl_act - 1) as f64))
        * (((n_eff - 1) as f64) / ((n_eff - k - df_a_nn) as f64));

    let mut q_tau = Vec::with_capacity(q);
    let mut densities = Vec::with_capacity(q);
    let mut beta_q = Vec::with_capacity(q * k);
    let mut se_hc1 = Vec::with_capacity(q * k);
    let mut se_crv1 = Vec::with_capacity(q * k);

    let use_mt = eff_threads > 1 && n_eff >= 16_384;
    if use_mt && q >= 2 {
        // Parallelize cleanly across quantiles (and chunks when q < threads)
        let u_ref = &u_vec;
        let e1_ref = &e1;
        let e2_ref = &e2;
        let t1_ref = &term1;
        let t2_ref = &term2;
        let x_inv_ref = &x_inv_cols;
        let cl_ref = &cl_eff;
        let gamma_ref = &gamma_scale;
        let beta_ref = &beta_loc;

        let q_results: Vec<Result<SingleQuantileFastOut>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(q);
            for &tau in taus {
                let qt = type7_quantile_sorted(&u_sorted, tau);
                handles.push(scope.spawn(move || {
                    compute_single_quantile_se_fast(
                        tau, qt, inv_bw, inv_n, scale_hc1, scale_cl, gcl_act, u_ref, e1_ref,
                        e2_ref, t1_ref, t2_ref, x_inv_ref, cl_ref, beta_ref, gamma_ref,
                    )
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_| {
                        MmqregError::NumericalFailure("worker thread panicked".into())
                    })?
                })
                .collect()
        });
        for item in q_results {
            let (qt, dens, bq, sh, sc) = item?;
            q_tau.push(qt);
            densities.push(dens);
            beta_q.extend(bq);
            se_hc1.extend(sh);
            se_crv1.extend(sc);
        }
    } else {
        for &tau in taus {
            let qt = type7_quantile_sorted(&u_sorted, tau);
            let (qt, dens, bq, sh, sc) = compute_single_quantile_se_fast(
                tau,
                qt,
                inv_bw,
                inv_n,
                scale_hc1,
                scale_cl,
                gcl_act,
                &u_vec,
                &e1,
                &e2,
                &term1,
                &term2,
                &x_inv_cols,
                &cl_eff,
                &beta_loc,
                &gamma_scale,
            )?;
            q_tau.push(qt);
            densities.push(dens);
            beta_q.extend(bq);
            se_hc1.extend(sh);
            se_crv1.extend(sc);
        }
    }

    Ok(BenchBinResult {
        n_eff,
        n_dropped: plan.n_dropped,
        df_a,
        df_a_non_nested: df_a_nn,
        map_iters_loc,
        map_iters_scale,
        bandwidth: bw,
        beta_loc,
        gamma_scale,
        q_tau,
        densities,
        beta_q,
        se_hc1,
        se_crv1,
    })
}

type SingleQuantileFastOut = (f64, f64, Vec<f64>, Vec<f64>, Vec<f64>);

#[allow(clippy::too_many_arguments)]
fn compute_single_quantile_se_fast(
    tau: f64,
    qt: f64,
    inv_bw: f64,
    inv_n: f64,
    scale_hc1: f64,
    scale_cl: f64,
    gcl_act: usize,
    u_vec: &[f64],
    e1: &[f64],
    e2: &[f64],
    term1: &[f64],
    term2: &[f64],
    x_inv_cols: &[Vec<f64>],
    cl_eff: &[u32],
    beta_loc: &[f64],
    gamma_scale: &[f64],
) -> Result<SingleQuantileFastOut> {
    let n_eff = u_vec.len();
    let k = beta_loc.len();

    let mut sum_k = 0.0_f64;
    for &u in u_vec {
        let z = (u - qt) * inv_bw;
        sum_k += norm_pdf(z);
    }
    let dens = sum_k * inv_bw * inv_n;
    if !dens.is_finite() || dens <= 1e-15 {
        return Err(MmqregError::NumericalFailure(format!(
            "density near zero or non-finite ({dens:.3e})"
        )));
    }
    let inv_f = 1.0 / dens;
    let inv_n_inv_f = inv_n * inv_f;

    // Precompute scalar e_comb[i] = e1[i] + qt * e2[i] and xi_q[i] once per obs
    let mut diag_hc1 = vec![0.0_f64; k];
    let mut cl_sums = vec![0.0_f64; gcl_act * k];

    // Cache-blocked SoA loop (block size 256 stays hot in L1 cache)
    const BLK: usize = 256;
    let mut e_comb = [0.0_f64; BLK];
    let mut xi_q_buf = [0.0_f64; BLK];
    let mut off = 0usize;
    while off < n_eff {
        let len = (n_eff - off).min(BLK);
        for t in 0..len {
            let i = off + t;
            let ind = if u_vec[i] <= qt { 1.0 } else { 0.0 };
            e_comb[t] = e1[i] + qt * e2[i];
            xi_q_buf[t] = inv_n_inv_f * (tau - ind) - term1[i] - qt * term2[i];
        }
        for a in 0..k {
            let xa = &x_inv_cols[a][off..off + len];
            let ga = gamma_scale[a];
            let mut sum_sq = 0.0_f64;
            for t in 0..len {
                let p = xa[t] * e_comb[t] + ga * xi_q_buf[t];
                sum_sq += p * p;
                let c = cl_eff[off + t] as usize;
                cl_sums[c * k + a] += p;
            }
            diag_hc1[a] += sum_sq;
        }
        off += len;
    }

    let mut diag_cl = vec![0.0_f64; k];
    for c in 0..gcl_act {
        let row = &cl_sums[c * k..(c + 1) * k];
        for a in 0..k {
            diag_cl[a] += row[a] * row[a];
        }
    }

    let mut bq = Vec::with_capacity(k);
    let mut se_h = Vec::with_capacity(k);
    let mut se_c = Vec::with_capacity(k);
    for a in 0..k {
        bq.push(beta_loc[a] + qt * gamma_scale[a]);
        se_h.push((scale_hc1 * diag_hc1[a]).max(0.0).sqrt());
        se_c.push((scale_cl * diag_cl[a]).max(0.0).sqrt());
    }
    Ok((qt, dens, bq, se_h, se_c))
}

#[allow(clippy::too_many_arguments)]
fn fit_mmqreg_internal(
    y: &[f64],
    x_cols: &[Vec<f64>],
    fe_cols: &[Vec<u32>],
    cluster_cols: &[Vec<u32>],
    weights: Option<&[f64]>,
    taus: &[f64],
    opts: &MmqregOptions,
    extra_vce: Option<VceKind>,
) -> Result<(MmqregResult, Option<Vec<f64>>)> {
    let n = y.len();
    if n < 3 {
        return Err(MmqregError::InvalidInput(
            "need at least 3 observations for mmqreg".into(),
        ));
    }
    if taus.is_empty() {
        return Err(MmqregError::InvalidParameter(
            "must specify at least one quantile tau".into(),
        ));
    }
    for &t in taus {
        if !t.is_finite() || t <= 0.0 || t >= 1.0 {
            return Err(MmqregError::InvalidParameter(format!(
                "quantile tau={t} must lie in (0, 1)"
            )));
        }
    }
    for (i, &yi) in y.iter().enumerate() {
        if !yi.is_finite() {
            return Err(MmqregError::NonFiniteData(format!(
                "y[{i}] is not finite ({yi})"
            )));
        }
    }
    for (j, col) in x_cols.iter().enumerate() {
        if col.len() != n {
            return Err(MmqregError::InvalidInput(format!(
                "x column {j} length {} != {n}",
                col.len()
            )));
        }
        for (i, &v) in col.iter().enumerate() {
            if !v.is_finite() {
                return Err(MmqregError::NonFiniteData(format!(
                    "x[{j}][{i}] is not finite ({v})"
                )));
            }
        }
    }
    match opts.vce {
        VceKind::Cluster1 | VceKind::Crv3 if cluster_cols.is_empty() => {
            return Err(MmqregError::InvalidParameter(
                "Cluster1/CRV3 VCE requires at least 1 cluster column".into(),
            ));
        }
        VceKind::Cluster2 if cluster_cols.len() < 2 => {
            return Err(MmqregError::InvalidParameter(
                "Cluster2 VCE requires 2 cluster columns".into(),
            ));
        }
        _ => {}
    }

    let eff_threads = if opts.threads == 0 {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
    } else {
        opts.threads
    };

    // Handle ScalePolicy::DropNonPositive iteratively if enabled
    let mut keep_mask = vec![true; n];
    let mut total_nonpos_scale = 0usize;
    let max_trim_passes = if matches!(opts.scale_policy, ScalePolicy::DropNonPositive) {
        10usize
    } else {
        1usize
    };

    let mut pass = 0usize;
    loop {
        pass += 1;
        let sub_idx: Vec<usize> = (0..n).filter(|&i| keep_mask[i]).collect();
        let n_sub = sub_idx.len();
        if n_sub < 3 {
            return Err(MmqregError::InvalidInput(
                "fewer than 3 observations remain after scale trimming".into(),
            ));
        }
        let y_sub: Vec<f64> = sub_idx.iter().map(|&i| y[i]).collect();
        let x_sub: Vec<Vec<f64>> = x_cols
            .iter()
            .map(|c| sub_idx.iter().map(|&i| c[i]).collect())
            .collect();
        let fe_sub: Vec<Vec<u32>> = fe_cols
            .iter()
            .map(|c| sub_idx.iter().map(|&i| c[i]).collect())
            .collect();
        let cl_sub: Vec<Vec<u32>> = cluster_cols
            .iter()
            .map(|c| sub_idx.iter().map(|&i| c[i]).collect())
            .collect();
        let w_sub: Option<Vec<f64>> = weights.map(|w| sub_idx.iter().map(|&i| w[i]).collect());

        let fe_refs: Vec<&[u32]> = fe_sub.iter().map(|c| c.as_slice()).collect();
        let cl_refs: Vec<&[u32]> = cl_sub.iter().map(|c| c.as_slice()).collect();
        let plan = HdfePlan::build(n_sub, &fe_refs, w_sub.as_deref(), &cl_refs)?;
        let n_eff = plan.n_eff;

        let include_intercept = opts.add_intercept && fe_cols.is_empty();
        let mut work_cols: Vec<Vec<f64>> =
            Vec::with_capacity(x_cols.len() + usize::from(include_intercept) + 1);
        for col in &x_sub {
            work_cols.push(plan.active_indices.iter().map(|&i| col[i]).collect());
        }
        if include_intercept {
            work_cols.push(vec![1.0; n_eff]);
        }
        if work_cols.is_empty() {
            return Err(MmqregError::InvalidInput(
                "design matrix has 0 columns (provide regressors or intercept without FE)".into(),
            ));
        }
        let y_eff: Vec<f64> = plan.active_indices.iter().map(|&i| y_sub[i]).collect();
        work_cols.push(y_eff);

        // Step 1: Location HDFE absorption on X and Y
        let map_iters_loc =
            plan.demean_columns_threaded(&mut work_cols, 1e-11, 500, eff_threads)?;
        let y_dm = work_cols
            .pop()
            .ok_or_else(|| MmqregError::NumericalFailure("missing demeaned y".into()))?;
        let x_dm = work_cols;

        let k_total = x_dm.len();
        let w_opt_qr = if plan.is_unweighted {
            None
        } else {
            Some(plan.weights_eff.as_slice())
        };
        let (keep_cols, condition_number) = if k_total <= 64 {
            pivoted_qr_full_rank(&x_dm, w_opt_qr, 1e-11)
        } else {
            let (xtx_full, _) = build_gram(&x_dm, &y_dm, &plan.weights_eff, plan.is_unweighted);
            (identify_full_rank_cols(&xtx_full, k_total, 1e-11), f64::NAN)
        };
        if keep_cols.is_empty() {
            return Err(MmqregError::NumericalFailure(
                "all regressors are collinear with fixed effects".into(),
            ));
        }
        let k_kept = keep_cols.len();
        let x_kept: Vec<Vec<f64>> = keep_cols.iter().map(|&j| x_dm[j].clone()).collect();
        let kept_x_indices: Vec<usize> = keep_cols
            .iter()
            .copied()
            .filter(|&j| j < x_cols.len())
            .collect();
        let has_intercept = include_intercept && keep_cols.contains(&x_cols.len());

        let (xtx, xty) = build_gram(&x_kept, &y_dm, &plan.weights_eff, plan.is_unweighted);
        let xtx_inv = invert_matrix(&xtx, k_kept)?;
        let beta_loc = solve_linear(&xtx, &xty, k_kept, 1)
            .unwrap_or_else(|_| mat_vec_mul(&xtx_inv, &xty, k_kept, k_kept));

        // Location residuals e1_i = y_dm_i - x_kept_i' * beta_loc
        let mut e1 = vec![0.0_f64; n_eff];
        let mut abs_e1 = vec![0.0_f64; n_eff];
        let mut rss_loc = 0.0_f64;
        let mut tss_loc = 0.0_f64;
        let y_dm_mean = y_dm.iter().sum::<f64>() / (n_eff as f64);
        for i in 0..n_eff {
            let mut fit = 0.0;
            for j in 0..k_kept {
                fit += x_kept[j][i] * beta_loc[j];
            }
            let r = y_dm[i] - fit;
            let wi = plan.weights_eff[i];
            rss_loc += wi * r * r;
            let dy = y_dm[i] - y_dm_mean;
            tss_loc += wi * dy * dy;
            e1[i] = r;
            abs_e1[i] = r.abs();
        }
        let r2_loc_within = if tss_loc > 1e-20 {
            (1.0 - rss_loc / tss_loc).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Step 2: Scale regression on |e1| with the same HDFE
        let mut abs_cols = vec![abs_e1.clone()];
        let map_iters_scale = plan.demean_columns_threaded(&mut abs_cols, 1e-11, 500, 1)?;
        let abs_e1_dm = &abs_cols[0];

        let mut x_abs = vec![0.0_f64; k_kept];
        for j in 0..k_kept {
            let mut s = 0.0;
            if plan.is_unweighted {
                for (&xj, &ae) in x_kept[j].iter().zip(abs_e1_dm.iter()) {
                    s += xj * ae;
                }
            } else {
                for i in 0..n_eff {
                    s += plan.weights_eff[i] * x_kept[j][i] * abs_e1_dm[i];
                }
            }
            x_abs[j] = s;
        }
        let gamma_scale = solve_linear(&xtx, &x_abs, k_kept, 1)
            .unwrap_or_else(|_| mat_vec_mul(&xtx_inv, &x_abs, k_kept, k_kept));

        let mut e2 = vec![0.0_f64; n_eff];
        let mut sigma = vec![0.0_f64; n_eff];
        let mut min_scale = f64::INFINITY;
        let mut max_scale = f64::NEG_INFINITY;
        let mut non_pos_local = Vec::new();
        let mut rss_sc = 0.0_f64;
        let mut tss_sc = 0.0_f64;
        let ae_mean = abs_e1_dm.iter().sum::<f64>() / (n_eff as f64);
        for i in 0..n_eff {
            let mut fit = 0.0;
            for j in 0..k_kept {
                fit += x_kept[j][i] * gamma_scale[j];
            }
            let r2 = abs_e1_dm[i] - fit;
            let sig = abs_e1[i] - r2;
            let wi = plan.weights_eff[i];
            rss_sc += wi * r2 * r2;
            let da = abs_e1_dm[i] - ae_mean;
            tss_sc += wi * da * da;
            e2[i] = r2;
            sigma[i] = sig;
            if !sig.is_finite() || sig <= 1e-12 {
                non_pos_local.push(i);
            }
            if sig < min_scale {
                min_scale = sig;
            }
            if sig > max_scale {
                max_scale = sig;
            }
        }
        let r2_scale_within = if tss_sc > 1e-20 {
            (1.0 - rss_sc / tss_sc).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if !non_pos_local.is_empty() {
            match opts.scale_policy {
                ScalePolicy::Strict => {
                    return Err(MmqregError::NonFiniteData(format!(
                        "fitted scale function sigma_hat <= 0 for {} observations (min={min_scale:.3e}); location-scale positivity condition violated (use ScalePolicy::DropNonPositive or ClipPositive for short-T panels)",
                        non_pos_local.len()
                    )));
                }
                ScalePolicy::DropNonPositive => {
                    total_nonpos_scale += non_pos_local.len();
                    if pass >= max_trim_passes {
                        return Err(MmqregError::NonFiniteData(format!(
                            "scale trimming did not eliminate all non-positive scales after {max_trim_passes} passes ({} remaining)",
                            non_pos_local.len()
                        )));
                    }
                    for &eff_i in &non_pos_local {
                        let orig_i = sub_idx[plan.active_indices[eff_i]];
                        keep_mask[orig_i] = false;
                    }
                    continue;
                }
                ScalePolicy::ClipPositive(floor) => {
                    total_nonpos_scale += non_pos_local.len();
                    min_scale = f64::INFINITY;
                    max_scale = f64::NEG_INFINITY;
                    for s in &mut sigma {
                        if !s.is_finite() || *s < floor {
                            *s = floor;
                        }
                        if *s < min_scale {
                            min_scale = *s;
                        }
                        if *s > max_scale {
                            max_scale = *s;
                        }
                    }
                }
            }
        }

        // Step 3: Standardized residuals U_i = e1_i / sigma_i and FE projection of 1/sigma_i
        let mut u_vec = vec![0.0_f64; n_eff];
        let mut inv_sigma = vec![0.0_f64; n_eff];
        for i in 0..n_eff {
            u_vec[i] = e1[i] / sigma[i];
            inv_sigma[i] = 1.0 / sigma[i];
        }

        let sum_w: f64 = if plan.is_unweighted {
            n_eff as f64
        } else {
            plan.weights_eff.iter().sum()
        };
        if sum_w <= 0.0 {
            return Err(MmqregError::InvalidInput("sum of weights <= 0".into()));
        }

        let p_hat = if fe_cols.is_empty() {
            vec![0.0_f64; n_eff]
        } else {
            let mut inv_sig_cols = vec![inv_sigma.clone()];
            let _ = plan.demean_columns_threaded(&mut inv_sig_cols, 1e-11, 500, 1)?;
            let dm = &inv_sig_cols[0];
            let mut p = vec![0.0_f64; n_eff];
            for i in 0..n_eff {
                p[i] = inv_sigma[i] - dm[i];
            }
            p
        };

        let mut v_bar = vec![0.0_f64; k_kept];
        for j in 0..k_kept {
            let mut s = 0.0;
            if plan.is_unweighted {
                for (&xj, &isig) in x_kept[j].iter().zip(inv_sigma.iter()) {
                    s += xj * isig;
                }
            } else {
                for i in 0..n_eff {
                    s += plan.weights_eff[i] * inv_sigma[i] * x_kept[j][i];
                }
            }
            v_bar[j] = s / sum_w;
        }

        // Step 4: Quantiles q(tau) and kernel density Den = f_U(q(tau))
        let n_q = taus.len();
        let mut q_tau = Vec::with_capacity(n_q);
        let mut density = Vec::with_capacity(n_q);
        let mut bandwidths = Vec::with_capacity(n_q);

        let w_opt = if plan.is_unweighted {
            None
        } else {
            Some(plan.weights_eff.as_slice())
        };

        let (u_sorted_vals, u_sorted_weighted) = if plan.is_unweighted {
            let mut v = u_vec.clone();
            v.sort_unstable_by(f64::total_cmp);
            (v, None)
        } else {
            let pairs = weighted_or_unweighted_sort(&u_vec, w_opt);
            let vals: Vec<f64> = pairs.iter().map(|&(v, _)| v).collect();
            (vals, Some(pairs))
        };

        for &tau in taus {
            let qt = match &u_sorted_weighted {
                Some(pairs) => weighted_quantile_sorted(pairs, tau),
                None => type7_quantile_sorted(&u_sorted_vals, tau),
            };
            let bw = match opts.bw_rule {
                BandwidthRule::Silverman => silverman_bandwidth(&u_vec, &u_sorted_vals, w_opt)?,
                BandwidthRule::HallSheather => {
                    hall_sheather_bandwidth(&u_vec, &u_sorted_vals, w_opt, tau)?
                }
                BandwidthRule::Bofinger => bofinger_bandwidth(&u_vec, &u_sorted_vals, w_opt, tau)?,
                BandwidthRule::Fixed(h) => h,
            };
            let dens = estimate_density(&u_vec, w_opt, sum_w, qt, bw, opts.kernel)?;
            q_tau.push(qt);
            density.push(dens);
            bandwidths.push(bw);
        }

        // Step 5: Compute xi1, xi2, leverage h_ii (for HC2/HC3), and v_xi1, v_xi2 WITHOUT inner-loop allocs
        let mut xi1 = vec![0.0_f64; n_eff * k_kept];
        let mut xi2 = vec![0.0_f64; n_eff * k_kept];
        let mut v_xi1 = vec![0.0_f64; n_eff];
        let mut v_xi2 = vec![0.0_f64; n_eff];
        let xtx_inv_vbar = mat_vec_mul(&xtx_inv, &v_bar, k_kept, k_kept);

        let need_lev = matches!(opts.vce, VceKind::Hc2 | VceKind::Hc3);
        let mut lev_mult = if need_lev {
            vec![1.0_f64; n_eff]
        } else {
            Vec::new()
        };

        let mut tmp_x = vec![0.0_f64; k_kept];
        let mut x_inv = vec![0.0_f64; k_kept];
        for i in 0..n_eff {
            let wi = plan.weights_eff[i];
            let mut xdot_v = 0.0;
            for a in 0..k_kept {
                let xa = x_kept[a][i];
                tmp_x[a] = xa;
                xdot_v += xtx_inv_vbar[a] * xa;
            }
            for a in 0..k_kept {
                let row = &xtx_inv[a * k_kept..(a + 1) * k_kept];
                let mut s = 0.0;
                for b in 0..k_kept {
                    s += row[b] * tmp_x[b];
                }
                x_inv[a] = s;
            }
            let mult = if need_lev {
                let mut hii = 0.0;
                for a in 0..k_kept {
                    hii += tmp_x[a] * x_inv[a];
                }
                hii = (wi * hii).clamp(0.0, 1.0 - 1e-8);
                let m = if matches!(opts.vce, VceKind::Hc2) {
                    1.0 / (1.0 - hii).sqrt()
                } else {
                    1.0 / (1.0 - hii)
                };
                lev_mult[i] = m;
                m
            } else {
                1.0
            };

            let we1 = wi * e1[i] * mult;
            let we2 = wi * e2[i] * mult;
            v_xi1[i] = we1 * xdot_v;
            v_xi2[i] = we2 * xdot_v;

            let row1 = &mut xi1[i * k_kept..(i + 1) * k_kept];
            let row2 = &mut xi2[i * k_kept..(i + 1) * k_kept];
            for a in 0..k_kept {
                row1[a] = x_inv[a] * we1;
                row2[a] = x_inv[a] * we2;
            }
        }

        // Step 6: Assemble joint per-observation influence vector Psi_i in R^(Q * k_kept)
        // + Koenker-Machado pseudo-R1(tau) and quantile-crossing check
        let dim_joint = n_q * k_kept;
        let mut psi = vec![0.0_f64; n_eff * dim_joint];
        let mut beta_q = Vec::with_capacity(dim_joint);
        let mut pseudo_r1 = Vec::with_capacity(n_q);
        let mut y_dm_sorted = y_dm.clone();
        y_dm_sorted.sort_unstable_by(f64::total_cmp);

        for (qi, &qt) in q_tau.iter().enumerate() {
            for j in 0..k_kept {
                beta_q.push(beta_loc[j] + qt * gamma_scale[j]);
            }
            let tau = taus[qi];
            let inv_f = 1.0 / density[qi];
            let y_q0 = type7_quantile_sorted(&y_dm_sorted, tau);
            let mut loss_full = 0.0_f64;
            let mut loss_null = 0.0_f64;

            for i in 0..n_eff {
                let wi = plan.weights_eff[i];
                let mult = if need_lev { lev_mult[i] } else { 1.0 };
                let ind = if u_vec[i] <= qt { 1.0 } else { 0.0 };
                let xi_q = (wi / sum_w) * (tau - ind) * inv_f
                    - (wi / sum_w) * p_hat[i] * e1[i] * mult
                    - v_xi1[i]
                    - qt * ((wi / sum_w) * p_hat[i] * e2[i] * mult + v_xi2[i]);

                let r1 = &xi1[i * k_kept..(i + 1) * k_kept];
                let r2 = &xi2[i * k_kept..(i + 1) * k_kept];
                let dst = &mut psi[i * dim_joint + qi * k_kept..i * dim_joint + (qi + 1) * k_kept];
                for j in 0..k_kept {
                    dst[j] = r1[j] + qt * r2[j] + gamma_scale[j] * xi_q;
                }

                // Koenker-Machado check loss on within-FE residual: e_q = e1 - qt * sigma
                let eq = e1[i] - qt * sigma[i];
                let rho_f = if eq >= 0.0 {
                    tau * eq
                } else {
                    (tau - 1.0) * eq
                };
                let en = y_dm[i] - y_q0;
                let rho_n = if en >= 0.0 {
                    tau * en
                } else {
                    (tau - 1.0) * en
                };
                loss_full += wi * rho_f;
                loss_null += wi * rho_n;
            }
            let r1_val = if loss_null > 1e-20 {
                (1.0 - loss_full / loss_null).clamp(0.0, 1.0)
            } else {
                0.0
            };
            pseudo_r1.push(r1_val);
        }

        // Quantile crossing check across sorted taus: Q_Y(tau_a | X_i) = mu_i + q(tau_a) * sigma_i
        let mut tau_order: Vec<usize> = (0..n_q).collect();
        tau_order.sort_by(|&a, &b| taus[a].total_cmp(&taus[b]));
        let mut n_quantile_crossings = 0usize;
        if n_q >= 2 {
            for pair in tau_order.windows(2) {
                let dq = q_tau[pair[1]] - q_tau[pair[0]];
                if dq < -1e-12 {
                    n_quantile_crossings += n_eff;
                } else {
                    for &s in &sigma {
                        if dq * s < -1e-12 {
                            n_quantile_crossings += 1;
                        }
                    }
                }
            }
        }

        // Step 7: Covariance matrices for beta_loc, gamma_scale, and joint beta_q
        let (vcov_loc, vcov_scale, vcov_joint, n_clusters) =
            if matches!(opts.vce, VceKind::Bootstrap) {
                run_mmqreg_bootstrap(
                    &y_sub,
                    &x_sub,
                    &fe_sub,
                    &cl_sub,
                    w_sub.as_deref(),
                    taus,
                    opts,
                    k_kept,
                    &kept_x_indices,
                    has_intercept,
                )?
            } else {
                let (vl, _) = compute_influence_vcov(
                    &xi1,
                    k_kept,
                    n_eff,
                    k_kept,
                    &plan,
                    &cl_sub,
                    &x_kept,
                    &xtx,
                    opts.vce,
                    opts.hac_lags,
                )?;
                let (vs, _) = compute_influence_vcov(
                    &xi2,
                    k_kept,
                    n_eff,
                    k_kept,
                    &plan,
                    &cl_sub,
                    &x_kept,
                    &xtx,
                    opts.vce,
                    opts.hac_lags,
                )?;
                let (vj, nc) = compute_influence_vcov(
                    &psi,
                    dim_joint,
                    n_eff,
                    k_kept,
                    &plan,
                    &cl_sub,
                    &x_kept,
                    &xtx,
                    opts.vce,
                    opts.hac_lags,
                )?;
                (vl, vs, vj, nc)
            };

        let se_loc: Vec<f64> = (0..k_kept)
            .map(|j| vcov_loc[j * k_kept + j].max(0.0).sqrt())
            .collect();
        let se_scale: Vec<f64> = (0..k_kept)
            .map(|j| vcov_scale[j * k_kept + j].max(0.0).sqrt())
            .collect();

        let mut se_q = Vec::with_capacity(dim_joint);
        let mut z_q = Vec::with_capacity(dim_joint);
        let mut p_q = Vec::with_capacity(dim_joint);
        for idx in 0..dim_joint {
            let se = vcov_joint[idx * dim_joint + idx].max(0.0).sqrt();
            let z = if se > 0.0 { beta_q[idx] / se } else { 0.0 };
            se_q.push(se);
            z_q.push(z);
            p_q.push(two_sided_normal_p(z));
        }

        // Step 8: Simultaneous cross-quantile Wald tests
        let (cross_quantile_tests, joint_equality_chi2, joint_equality_df, joint_equality_p) =
            compute_cross_quantile_tests(&beta_q, &vcov_joint, n_q, k_kept, has_intercept)?;

        let extra_se = if let Some(ev) = extra_vce {
            let (ev_vcov, _) = compute_influence_vcov(
                &psi,
                dim_joint,
                n_eff,
                k_kept,
                &plan,
                &cl_sub,
                &x_kept,
                &xtx,
                ev,
                opts.hac_lags,
            )?;
            let ses: Vec<f64> = (0..dim_joint)
                .map(|idx| ev_vcov[idx * dim_joint + idx].max(0.0).sqrt())
                .collect();
            Some(ses)
        } else {
            None
        };

        return Ok((
            MmqregResult {
                taus: taus.to_vec(),
                n_orig: n,
                n_eff,
                n_dropped: n.saturating_sub(n_eff),
                n_nonpos_scale: total_nonpos_scale,
                k_kept,
                kept_x_indices,
                has_intercept,
                condition_number,
                df_a: plan.df_a,
                df_a_non_nested: plan.df_a_non_nested,
                map_iters_loc,
                map_iters_scale,
                n_clusters,
                r2_loc_within,
                r2_scale_within,
                pseudo_r1,
                n_quantile_crossings,
                beta_loc,
                se_loc,
                gamma_scale,
                se_scale,
                q_tau,
                density,
                bandwidths,
                beta_q,
                se_q,
                z_q,
                p_q,
                vcov_joint,
                cross_quantile_tests,
                joint_equality_chi2,
                joint_equality_df,
                joint_equality_p,
                min_scale,
                max_scale,
            },
            extra_se,
        ));
    }
}

type BootVcovOut = (Vec<f64>, Vec<f64>, Vec<f64>, usize);

#[allow(clippy::too_many_arguments)]
fn run_mmqreg_bootstrap(
    y: &[f64],
    x_cols: &[Vec<f64>],
    fe_cols: &[Vec<u32>],
    cluster_cols: &[Vec<u32>],
    weights: Option<&[f64]>,
    taus: &[f64],
    opts: &MmqregOptions,
    k_kept: usize,
    kept_x_indices: &[usize],
    has_intercept: bool,
) -> Result<BootVcovOut> {
    let n = y.len();
    let reps = opts.boot_reps.max(20);
    let n_q = taus.len();
    let dim_joint = n_q * k_kept;
    let n_threads = if opts.threads == 0 {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
    } else {
        opts.threads
    }
    .min(reps)
    .max(1);

    // Group rows by cluster if cluster_cols is provided, else individual pairs bootstrap
    let (groups, n_clusters): (Vec<Vec<usize>>, usize) = if !cluster_cols.is_empty() {
        let (dense, g) = crate::hdfe::remap_dense_fast(&cluster_cols[0]);
        let mut grp = vec![Vec::new(); g];
        for (i, &cid) in dense.iter().enumerate() {
            grp[cid as usize].push(i);
        }
        (grp, g)
    } else {
        ((0..n).map(|i| vec![i]).collect(), 0)
    };
    let n_grp = groups.len();

    let inner_opts = MmqregOptions {
        kernel: opts.kernel,
        bw_rule: opts.bw_rule,
        vce: VceKind::Hc0,
        add_intercept: has_intercept,
        scale_policy: match opts.scale_policy {
            ScalePolicy::Strict => ScalePolicy::ClipPositive(1e-6),
            other => other,
        },
        hac_lags: None,
        boot_reps: 0,
        boot_seed: 0,
        threads: 1,
    };

    let x_kept_orig: Vec<Vec<f64>> = kept_x_indices.iter().map(|&j| x_cols[j].clone()).collect();
    let chunk = reps.div_ceil(n_threads);

    let draws: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * chunk;
            let end = ((t + 1) * chunk).min(reps);
            if start >= end {
                continue;
            }
            let groups_ref = &groups;
            let x_ref = &x_kept_orig;
            let opts_ref = &inner_opts;
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(end - start);
                for rep in start..end {
                    // Scramble seed independently per replication so consecutive reps never share PRNG streams
                    let mut st = opts.boot_seed
                        ^ ((rep as u64)
                            .wrapping_add(1)
                            .wrapping_mul(0xD6E8_FEB8_6659_FD93));
                    st = (st ^ (st >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    st = (st ^ (st >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    st ^= st >> 31;
                    let mut next_u64 = || -> u64 {
                        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        let mut z = st;
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z ^ (z >> 31)
                    };
                    let mut idx = Vec::with_capacity(n);
                    let mut new_cl0 = Vec::with_capacity(n);
                    for g_draw in 0..n_grp {
                        let pick = (next_u64() as usize) % n_grp;
                        for &row in &groups_ref[pick] {
                            idx.push(row);
                            new_cl0.push(g_draw as u32);
                        }
                    }
                    let y_b: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
                    let x_b: Vec<Vec<f64>> = x_ref
                        .iter()
                        .map(|c| idx.iter().map(|&i| c[i]).collect())
                        .collect();
                    let fe_b: Vec<Vec<u32>> = fe_cols
                        .iter()
                        .enumerate()
                        .map(|(m, c)| {
                            if m == 0 && !cluster_cols.is_empty() && n_grp > 1 {
                                // Remap first FE if nested with cluster to avoid identical duplicate FE merges
                                idx.iter()
                                    .enumerate()
                                    .map(|(pos, &orig)| {
                                        (new_cl0[pos].wrapping_mul(131_071)) ^ c[orig]
                                    })
                                    .collect()
                            } else {
                                idx.iter().map(|&i| c[i]).collect()
                            }
                        })
                        .collect();
                    let w_b: Option<Vec<f64>> =
                        weights.map(|w| idx.iter().map(|&i| w[i]).collect());
                    if let Ok((r, _)) = fit_mmqreg_internal(
                        &y_b,
                        &x_b,
                        &fe_b,
                        &[],
                        w_b.as_deref(),
                        taus,
                        opts_ref,
                        None,
                    ) {
                        if r.k_kept == k_kept && r.beta_q.len() == dim_joint {
                            local.push((r.beta_loc, r.gamma_scale, r.beta_q));
                        }
                    }
                }
                local
            }));
        }
        let mut merged = Vec::with_capacity(reps);
        for h in handles {
            if let Ok(part) = h.join() {
                merged.extend(part);
            }
        }
        merged
    });

    if draws.len() < 2 {
        return Err(MmqregError::NumericalFailure(
            "bootstrap produced fewer than 2 valid replications".into(),
        ));
    }
    let sample_cov = |vecs: &[&[f64]], d: usize| -> Vec<f64> {
        let m = vecs.len() as f64;
        let mut mean = vec![0.0_f64; d];
        for v in vecs {
            for j in 0..d {
                mean[j] += v[j];
            }
        }
        for mj in &mut mean {
            *mj /= m;
        }
        let mut cov = vec![0.0_f64; d * d];
        let inv_df = 1.0 / (m - 1.0);
        for v in vecs {
            for a in 0..d {
                let da = (v[a] - mean[a]) * inv_df;
                for b in a..d {
                    cov[a * d + b] += da * (v[b] - mean[b]);
                }
            }
        }
        for a in 0..d {
            for b in a..d {
                cov[b * d + a] = cov[a * d + b];
            }
        }
        cov
    };
    let loc_refs: Vec<&[f64]> = draws.iter().map(|(a, _, _)| a.as_slice()).collect();
    let sc_refs: Vec<&[f64]> = draws.iter().map(|(_, b, _)| b.as_slice()).collect();
    let q_refs: Vec<&[f64]> = draws.iter().map(|(_, _, c)| c.as_slice()).collect();

    Ok((
        sample_cov(&loc_refs, k_kept),
        sample_cov(&sc_refs, k_kept),
        sample_cov(&q_refs, dim_joint),
        n_clusters,
    ))
}

fn compute_cross_quantile_tests(
    beta_q: &[f64],
    vcov_joint: &[f64],
    n_q: usize,
    k_kept: usize,
    has_intercept: bool,
) -> Result<(Vec<CrossQuantileTest>, f64, usize, f64)> {
    if n_q < 2 {
        return Ok((Vec::new(), 0.0, 0, 1.0));
    }
    let dim_joint = n_q * k_kept;
    let df_per = n_q - 1;
    let mut per_tests = Vec::with_capacity(k_kept);

    for j in 0..k_kept {
        let mut diff = Vec::with_capacity(df_per);
        let mut sub_v = vec![0.0_f64; df_per * df_per];
        for a in 0..df_per {
            diff.push(beta_q[(a + 1) * k_kept + j] - beta_q[a * k_kept + j]);
        }
        for a in 0..df_per {
            for b in a..df_per {
                let i1 = (a + 1) * k_kept + j;
                let i0 = a * k_kept + j;
                let j1 = (b + 1) * k_kept + j;
                let j0 = b * k_kept + j;
                let val = vcov_joint[i1 * dim_joint + j1]
                    - vcov_joint[i1 * dim_joint + j0]
                    - vcov_joint[i0 * dim_joint + j1]
                    + vcov_joint[i0 * dim_joint + j0];
                sub_v[a * df_per + b] = val;
                sub_v[b * df_per + a] = val;
            }
        }
        let (chi2, eff_df) = wald_quad_form(&diff, &sub_v, df_per);
        per_tests.push(CrossQuantileTest {
            regressor_idx: j,
            chi2,
            df: eff_df,
            p_value: chi2_sf(chi2, eff_df),
        });
    }

    let slope_indices: Vec<usize> = if has_intercept && k_kept > 1 {
        (0..(k_kept - 1)).collect()
    } else {
        (0..k_kept).collect()
    };
    let n_slopes = slope_indices.len();
    let total_df = n_slopes * df_per;
    if total_df == 0 {
        return Ok((per_tests, 0.0, 0, 1.0));
    }

    let mut diff_all = Vec::with_capacity(total_df);
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(total_df);
    for &j in &slope_indices {
        for a in 0..df_per {
            let i1 = (a + 1) * k_kept + j;
            let i0 = a * k_kept + j;
            diff_all.push(beta_q[i1] - beta_q[i0]);
            pairs.push((i1, i0));
        }
    }
    let mut v_all = vec![0.0_f64; total_df * total_df];
    for r in 0..total_df {
        let (r1, r0) = pairs[r];
        for c in r..total_df {
            let (c1, c0) = pairs[c];
            let val = vcov_joint[r1 * dim_joint + c1]
                - vcov_joint[r1 * dim_joint + c0]
                - vcov_joint[r0 * dim_joint + c1]
                + vcov_joint[r0 * dim_joint + c0];
            v_all[r * total_df + c] = val;
            v_all[c * total_df + r] = val;
        }
    }
    let (joint_chi2, joint_df) = wald_quad_form(&diff_all, &v_all, total_df);
    Ok((
        per_tests,
        joint_chi2,
        joint_df,
        chi2_sf(joint_chi2, joint_df),
    ))
}

fn wald_quad_form(diff: &[f64], v: &[f64], m: usize) -> (f64, usize) {
    if m == 0 {
        return (0.0, 0);
    }
    if let Ok(inv) = invert_matrix(v, m) {
        let tmp = mat_vec_mul(&inv, diff, m, m);
        let q = diff
            .iter()
            .zip(tmp)
            .map(|(&d, t)| d * t)
            .sum::<f64>()
            .max(0.0);
        (q, m)
    } else {
        // Rank-aware Moore-Penrose pseudoinverse via Jacobi eigendecomposition
        let (pinv, rank) = pinv_symmetric(v, m, 1e-10);
        if rank == 0 {
            return (0.0, 0);
        }
        let tmp = mat_vec_mul(&pinv, diff, m, m);
        let q = diff
            .iter()
            .zip(tmp)
            .map(|(&d, t)| d * t)
            .sum::<f64>()
            .max(0.0);
        (q, rank)
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_influence_vcov(
    psi: &[f64],
    dim: usize,
    n_eff: usize,
    k_kept: usize,
    plan: &HdfePlan,
    cluster_cols: &[Vec<u32>],
    x_kept: &[Vec<f64>],
    xtx: &[f64],
    vce: VceKind,
    hac_lags: Option<usize>,
) -> Result<(Vec<f64>, usize)> {
    match vce {
        VceKind::Hc0 | VceKind::Hc1 | VceKind::Hc2 | VceKind::Hc3 => {
            let scale = if matches!(vce, VceKind::Hc1) {
                let df_res = n_eff.saturating_sub(k_kept + plan.df_a);
                if df_res == 0 {
                    return Err(MmqregError::NumericalFailure(
                        "zero residual degrees of freedom".into(),
                    ));
                }
                (n_eff as f64) / (df_res as f64)
            } else {
                1.0
            };
            let mut v = vec![0.0_f64; dim * dim];
            for i in 0..n_eff {
                let row = &psi[i * dim..(i + 1) * dim];
                for a in 0..dim {
                    let pa = row[a] * scale;
                    for b in a..dim {
                        v[a * dim + b] += pa * row[b];
                    }
                }
            }
            for a in 0..dim {
                for b in a..dim {
                    v[b * dim + a] = v[a * dim + b];
                }
            }
            Ok((v, 0))
        }
        VceKind::Hac => {
            let lags = hac_lags.unwrap_or_else(|| {
                let auto = (4.0 * ((n_eff as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
                auto.min(n_eff.saturating_sub(1))
            });
            let mut v = vec![0.0_f64; dim * dim];
            // Lag 0
            for i in 0..n_eff {
                let row = &psi[i * dim..(i + 1) * dim];
                for a in 0..dim {
                    for b in a..dim {
                        v[a * dim + b] += row[a] * row[b];
                    }
                }
            }
            for a in 0..dim {
                for b in a..dim {
                    v[b * dim + a] = v[a * dim + b];
                }
            }
            // Bartlett-weighted autocovariance lags 1..=L
            for lag in 1..=lags {
                let w_l = 1.0 - (lag as f64) / ((lags + 1) as f64);
                for i in lag..n_eff {
                    let r_cur = &psi[i * dim..(i + 1) * dim];
                    let r_prev = &psi[(i - lag) * dim..(i - lag + 1) * dim];
                    for a in 0..dim {
                        for b in 0..dim {
                            let cross = w_l * (r_cur[a] * r_prev[b] + r_prev[a] * r_cur[b]);
                            v[a * dim + b] += cross;
                        }
                    }
                }
            }
            // Ensure symmetry & PSD
            Ok((project_psd(&v, dim), 0))
        }
        VceKind::Cluster1 => {
            let cl_eff: Vec<u32> = plan
                .active_indices
                .iter()
                .map(|&i| cluster_cols[0][i])
                .collect();
            cluster_outer_product_u32(psi, dim, n_eff, k_kept, plan.df_a_non_nested, &cl_eff)
        }
        VceKind::Crv3 => {
            let cl_eff: Vec<u32> = plan
                .active_indices
                .iter()
                .map(|&i| cluster_cols[0][i])
                .collect();
            crv3_cluster_jackknife(
                psi,
                dim,
                n_eff,
                k_kept,
                &plan.weights_eff,
                x_kept,
                xtx,
                &cl_eff,
            )
        }
        VceKind::Cluster2 => {
            let cl1: Vec<u32> = plan
                .active_indices
                .iter()
                .map(|&i| cluster_cols[0][i])
                .collect();
            let cl2: Vec<u32> = plan
                .active_indices
                .iter()
                .map(|&i| cluster_cols[1][i])
                .collect();
            let cl12: Vec<u64> = cl1
                .iter()
                .zip(cl2.iter())
                .map(|(&a, &b)| ((a as u64) << 32) | (b as u64))
                .collect();
            let (v1, g1) =
                cluster_outer_product_u32(psi, dim, n_eff, k_kept, plan.df_a_non_nested, &cl1)?;
            let (v2, g2) =
                cluster_outer_product_u32(psi, dim, n_eff, k_kept, plan.df_a_non_nested, &cl2)?;
            let (v12, _) =
                cluster_outer_product_u64(psi, dim, n_eff, k_kept, plan.df_a_non_nested, &cl12)?;
            let mut raw = vec![0.0_f64; dim * dim];
            for idx in 0..(dim * dim) {
                raw[idx] = v1[idx] + v2[idx] - v12[idx];
            }
            Ok((project_psd(&raw, dim), g1.min(g2)))
        }
        VceKind::Bootstrap => unreachable_bootstrap_err(),
    }
}

fn unreachable_bootstrap_err() -> Result<(Vec<f64>, usize)> {
    Err(MmqregError::NumericalFailure(
        "bootstrap VCE dispatched through analytical path".into(),
    ))
}

/// MacKinnon, Nielsen & Webb (2023) CRV3 cluster jackknife covariance estimator using
/// cluster-level block leverage `(X'X - X_g' X_g)^{-1} (X'X)` on cluster influence vectors.
#[allow(clippy::too_many_arguments)]
fn crv3_cluster_jackknife(
    psi: &[f64],
    dim: usize,
    n_eff: usize,
    k_kept: usize,
    weights: &[f64],
    x_kept: &[Vec<f64>],
    xtx: &[f64],
    cl_ids: &[u32],
) -> Result<(Vec<f64>, usize)> {
    let (dense, g) = crate::hdfe::remap_dense_fast(cl_ids);
    if g < 2 {
        return Err(MmqregError::NumericalFailure(
            "CRV3 cluster jackknife requires at least 2 clusters".into(),
        ));
    }

    // Aggregate cluster scores s_g (g x dim) and cluster Gram blocks X_g' X_g (g x k*k)
    let mut sums = vec![0.0_f64; g * dim];
    let mut xg_gram = vec![0.0_f64; g * k_kept * k_kept];
    for i in 0..n_eff {
        let cid = dense[i] as usize;
        let src = &psi[i * dim..(i + 1) * dim];
        let dst = &mut sums[cid * dim..(cid + 1) * dim];
        for a in 0..dim {
            dst[a] += src[a];
        }
        let wi = weights[i];
        let g_blk = &mut xg_gram[cid * k_kept * k_kept..(cid + 1) * k_kept * k_kept];
        for a in 0..k_kept {
            let wxa = wi * x_kept[a][i];
            for b in a..k_kept {
                g_blk[a * k_kept + b] += wxa * x_kept[b][i];
            }
        }
    }

    // Transform each cluster's k_kept-sized quantile sub-blocks by (X'X - X_g'X_g)^{-1} (X'X)
    let n_blocks = dim / k_kept;
    let mut adj = vec![0.0_f64; g * dim];
    let mut loo_gram = vec![0.0_f64; k_kept * k_kept];
    let mut xtx_s = vec![0.0_f64; k_kept];
    for c in 0..g {
        let g_blk = &xg_gram[c * k_kept * k_kept..(c + 1) * k_kept * k_kept];
        for a in 0..k_kept {
            for b in a..k_kept {
                let val = xtx[a * k_kept + b] - g_blk[a * k_kept + b];
                loo_gram[a * k_kept + b] = val;
                loo_gram[b * k_kept + a] = val;
            }
        }
        let loo_inv = invert_matrix(&loo_gram, k_kept);
        for blk in 0..n_blocks {
            let off = blk * k_kept;
            let s_blk = &sums[c * dim + off..c * dim + off + k_kept];
            let d_blk = &mut adj[c * dim + off..c * dim + off + k_kept];
            if let Ok(ref inv) = loo_inv {
                // d_blk = (X'X - X_g'X_g)^{-1} * (X'X) * s_blk
                for a in 0..k_kept {
                    let mut sv = 0.0;
                    for b in 0..k_kept {
                        sv += xtx[a * k_kept + b] * s_blk[b];
                    }
                    xtx_s[a] = sv;
                }
                for a in 0..k_kept {
                    let mut sv = 0.0;
                    for b in 0..k_kept {
                        sv += inv[a * k_kept + b] * xtx_s[b];
                    }
                    d_blk[a] = sv;
                }
            } else {
                // Singular leave-one-out cluster (all variation in one cluster): keep raw score
                d_blk.copy_from_slice(s_blk);
            }
        }
    }

    // Center across clusters and compute V_CRV3 = ((G - 1) / G) * sum_g (adj_g - mean)(adj_g - mean)'
    let mut mean = vec![0.0_f64; dim];
    let inv_g = 1.0 / (g as f64);
    for c in 0..g {
        let row = &adj[c * dim..(c + 1) * dim];
        for a in 0..dim {
            mean[a] += row[a] * inv_g;
        }
    }
    let scale = ((g - 1) as f64) / (g as f64);
    let mut v = vec![0.0_f64; dim * dim];
    for c in 0..g {
        let row = &adj[c * dim..(c + 1) * dim];
        for a in 0..dim {
            let da = (row[a] - mean[a]) * scale;
            for b in a..dim {
                v[a * dim + b] += da * (row[b] - mean[b]);
            }
        }
    }
    for a in 0..dim {
        for b in a..dim {
            v[b * dim + a] = v[a * dim + b];
        }
    }
    Ok((v, g))
}

fn cluster_outer_product_u32(
    psi: &[f64],
    dim: usize,
    n_eff: usize,
    k_kept: usize,
    df_a_non_nested: usize,
    cl_ids: &[u32],
) -> Result<(Vec<f64>, usize)> {
    let (dense, g) = crate::hdfe::remap_dense_fast(cl_ids);
    if g < 2 {
        return Err(MmqregError::NumericalFailure(
            "cluster-robust VCE requires at least 2 clusters".into(),
        ));
    }
    let df_res = n_eff.saturating_sub(k_kept + df_a_non_nested);
    if df_res == 0 {
        return Err(MmqregError::NumericalFailure(
            "zero residual degrees of freedom".into(),
        ));
    }
    let scale = ((g as f64) / ((g - 1) as f64)) * (((n_eff - 1) as f64) / (df_res as f64));
    let mut sums = vec![0.0_f64; g * dim];
    for i in 0..n_eff {
        let cid = dense[i] as usize;
        let src = &psi[i * dim..(i + 1) * dim];
        let dst = &mut sums[cid * dim..(cid + 1) * dim];
        for a in 0..dim {
            dst[a] += src[a];
        }
    }
    let mut v = vec![0.0_f64; dim * dim];
    for c in 0..g {
        let row = &sums[c * dim..(c + 1) * dim];
        for a in 0..dim {
            let sa = row[a] * scale;
            for b in a..dim {
                v[a * dim + b] += sa * row[b];
            }
        }
    }
    for a in 0..dim {
        for b in a..dim {
            v[b * dim + a] = v[a * dim + b];
        }
    }
    Ok((v, g))
}

fn cluster_outer_product_u64(
    psi: &[f64],
    dim: usize,
    n_eff: usize,
    k_kept: usize,
    df_a_non_nested: usize,
    cl_ids: &[u64],
) -> Result<(Vec<f64>, usize)> {
    let mut map: HashMap<u64, usize> = HashMap::new();
    let mut dense = Vec::with_capacity(n_eff);
    for &c in cl_ids {
        let next = map.len();
        let id = *map.entry(c).or_insert(next);
        dense.push(id);
    }
    let g = map.len();
    if g < 2 {
        return Err(MmqregError::NumericalFailure(
            "cluster-robust VCE requires at least 2 clusters".into(),
        ));
    }
    let df_res = n_eff.saturating_sub(k_kept + df_a_non_nested);
    if df_res == 0 {
        return Err(MmqregError::NumericalFailure(
            "zero residual degrees of freedom".into(),
        ));
    }
    let scale = ((g as f64) / ((g - 1) as f64)) * (((n_eff - 1) as f64) / (df_res as f64));
    let mut sums = vec![0.0_f64; g * dim];
    for i in 0..n_eff {
        let cid = dense[i];
        let src = &psi[i * dim..(i + 1) * dim];
        let dst = &mut sums[cid * dim..(cid + 1) * dim];
        for a in 0..dim {
            dst[a] += src[a];
        }
    }
    let mut v = vec![0.0_f64; dim * dim];
    for c in 0..g {
        let row = &sums[c * dim..(c + 1) * dim];
        for a in 0..dim {
            let sa = row[a] * scale;
            for b in a..dim {
                v[a * dim + b] += sa * row[b];
            }
        }
    }
    for a in 0..dim {
        for b in a..dim {
            v[b * dim + a] = v[a * dim + b];
        }
    }
    Ok((v, g))
}

fn build_gram(
    x_cols: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    is_unweighted: bool,
) -> (Vec<f64>, Vec<f64>) {
    let k = x_cols.len();
    let n = y.len();
    let mut xtx = vec![0.0_f64; k * k];
    let mut xty = vec![0.0_f64; k];
    if is_unweighted {
        for a in 0..k {
            let xa = &x_cols[a];
            let mut s_y = 0.0;
            for (&va, &yv) in xa.iter().zip(y.iter()) {
                s_y += va * yv;
            }
            xty[a] = s_y;
            for b in a..k {
                let xb = &x_cols[b];
                let mut s = 0.0;
                for (&va, &vb) in xa.iter().zip(xb.iter()) {
                    s += va * vb;
                }
                xtx[a * k + b] = s;
                xtx[b * k + a] = s;
            }
        }
    } else {
        for a in 0..k {
            let xa = &x_cols[a];
            let mut s_y = 0.0;
            for i in 0..n {
                s_y += w[i] * xa[i] * y[i];
            }
            xty[a] = s_y;
            for b in a..k {
                let xb = &x_cols[b];
                let mut s = 0.0;
                for i in 0..n {
                    s += w[i] * xa[i] * xb[i];
                }
                xtx[a * k + b] = s;
                xtx[b * k + a] = s;
            }
        }
    }
    (xtx, xty)
}

fn weighted_or_unweighted_sort(vals: &[f64], w: Option<&[f64]>) -> Vec<(f64, f64)> {
    let mut pairs: Vec<(f64, f64)> = match w {
        Some(ws) => vals.iter().zip(ws).map(|(&v, &wi)| (v, wi)).collect(),
        None => vals.iter().map(|&v| (v, 1.0)).collect(),
    };
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    pairs
}

fn weighted_quantile_sorted(sorted: &[(f64, f64)], tau: f64) -> f64 {
    let sw: f64 = sorted.iter().map(|&(_, wi)| wi).sum();
    if sw <= 0.0 || sorted.is_empty() {
        return 0.0;
    }
    let target = tau * sw;
    let mut cum = 0.0;
    for &(v, wi) in sorted {
        cum += wi;
        if cum >= target {
            return v;
        }
    }
    sorted.last().map(|&(v, _)| v).unwrap_or(0.0)
}

fn hall_sheather_bandwidth(
    vals: &[f64],
    sorted: &[f64],
    w: Option<&[f64]>,
    tau: f64,
) -> Result<f64> {
    let sil = silverman_bandwidth(vals, sorted, w)?;
    let n = vals.len() as f64;
    let z_alpha = norm_ppf(0.975);
    let z_tau = norm_ppf(tau);
    let phi = norm_pdf(z_tau).max(1e-6);
    let num = 1.5 * phi * phi;
    let den = (2.0 * z_tau * z_tau + 1.0).max(1e-6);
    let hs = n.powf(-1.0 / 3.0) * (z_alpha * z_alpha).powf(1.0 / 3.0) * (num / den).powf(1.0 / 3.0);
    let q75 = type7_quantile_sorted(sorted, 0.75);
    let q25 = type7_quantile_sorted(sorted, 0.25);
    let iqr_scale = (q75 - q25) / 1.348_979_500_392_163_4;
    let out = if iqr_scale > 0.0 { hs * iqr_scale } else { sil };
    if !out.is_finite() || out <= 0.0 {
        Ok(sil)
    } else {
        Ok(out)
    }
}

fn bofinger_bandwidth(vals: &[f64], sorted: &[f64], w: Option<&[f64]>, tau: f64) -> Result<f64> {
    let sil = silverman_bandwidth(vals, sorted, w)?;
    let n = vals.len() as f64;
    let z_tau = norm_ppf(tau);
    let phi = norm_pdf(z_tau).max(1e-6);
    let num = 4.5 * phi.powi(4);
    let den = (2.0 * z_tau * z_tau + 1.0).powi(2).max(1e-6);
    let bof = n.powf(-0.2) * (num / den).powf(0.2);
    let q75 = type7_quantile_sorted(sorted, 0.75);
    let q25 = type7_quantile_sorted(sorted, 0.25);
    let iqr_scale = (q75 - q25) / 1.348_979_500_392_163_4;
    let out = if iqr_scale > 0.0 {
        bof * iqr_scale
    } else {
        sil
    };
    if !out.is_finite() || out <= 0.0 {
        Ok(sil)
    } else {
        Ok(out)
    }
}

fn estimate_density(
    vals: &[f64],
    w: Option<&[f64]>,
    sum_w: f64,
    qt: f64,
    bw: f64,
    kernel: KernelKind,
) -> Result<f64> {
    let inv_bw = 1.0 / bw;
    let mut sum_k = 0.0_f64;
    match (kernel, w) {
        (KernelKind::Gaussian, None) => {
            for &v in vals {
                let u = (v - qt) * inv_bw;
                sum_k += norm_pdf(u);
            }
        }
        (KernelKind::Gaussian, Some(ws)) => {
            for (&v, &wi) in vals.iter().zip(ws) {
                let u = (v - qt) * inv_bw;
                sum_k += wi * norm_pdf(u);
            }
        }
        (KernelKind::Epanechnikov, None) => {
            for &v in vals {
                let u = (v - qt) * inv_bw;
                if u.abs() <= 1.0 {
                    sum_k += 0.75 * (1.0 - u * u);
                }
            }
        }
        (KernelKind::Epanechnikov, Some(ws)) => {
            for (&v, &wi) in vals.iter().zip(ws) {
                let u = (v - qt) * inv_bw;
                if u.abs() <= 1.0 {
                    sum_k += wi * 0.75 * (1.0 - u * u);
                }
            }
        }
    }
    let dens = sum_k * inv_bw / sum_w;
    if !dens.is_finite() || dens <= 1e-15 {
        return Err(MmqregError::NumericalFailure(format!(
            "density estimate near zero or non-finite ({dens:.3e})"
        )));
    }
    Ok(dens)
}
