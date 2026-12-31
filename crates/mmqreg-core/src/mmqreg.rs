//! Machado & Santos Silva (2019) Method of Moments Quantile Regression (`mmqreg` / `xtqreg`)
//! with multi-way absorbed HDFE, scale positivity check, kernel sparsity estimation (`Den`),
//! and analytical heteroskedastic-robust & cluster-robust joint cross-quantile covariance.

use std::collections::HashMap;

use crate::error::{MmqregError, Result};
use crate::hdfe::HdfePlan;
use crate::linalg::{
    chi2_sf, identify_full_rank_cols, invert_matrix, mat_vec_mul, norm_pdf, norm_ppf, project_psd,
    silverman_bandwidth, solve_linear, two_sided_normal_p, type7_quantile_sorted,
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
    /// Hall-Sheather (1988) quantile bandwidth rule (evaluated at median `tau = 0.5` or per quantile).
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

/// Variance-covariance estimator for `mmqreg` / `ivqreg2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VceKind {
    /// Asymptotic heteroskedastic-robust (HC0, Machado-Santos Silva 2019).
    Hc0,
    /// Small-sample degrees-of-freedom adjusted heteroskedastic-robust (HC1).
    Hc1,
    /// One-way cluster-robust VCE (CRV1).
    Cluster1,
    /// Two-way cluster-robust VCE (Cameron-Gelbach-Miller 2011 with PSD projection).
    Cluster2,
}

impl VceKind {
    /// Parse VCE option (`hc`/`hc0`/`robust`, `hc1`, `crv1`/`cluster1`, `crv2way`/`cluster2`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hc" | "hc0" | "robust" | "mss" => Ok(Self::Hc0),
            "hc1" => Ok(Self::Hc1),
            "crv1" | "cluster" | "cluster1" | "cl1" => Ok(Self::Cluster1),
            "crv2way" | "cluster2" | "twoway" | "cgm" => Ok(Self::Cluster2),
            other => Err(MmqregError::InvalidParameter(format!(
                "unknown VCE kind '{other}'"
            ))),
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
    /// Active observations after singleton dropping.
    pub n_eff: usize,
    /// Dropped singleton observations.
    pub n_dropped: usize,
    /// Number of kept regressors (including intercept if added).
    pub k_kept: usize,
    /// Indices of original `X` columns kept (non-collinear).
    pub kept_x_indices: Vec<usize>,
    /// Whether an intercept was included in the design matrix.
    pub has_intercept: bool,
    /// Total absorbed FE degrees of freedom `df_a`.
    pub df_a: usize,
    /// Non-nested absorbed FE degrees of freedom `df_a_non_nested`.
    pub df_a_non_nested: usize,
    /// Number of MAP iterations for location/X absorption.
    pub map_iters_loc: usize,
    /// Number of MAP iterations for scale absorption.
    pub map_iters_scale: usize,
    /// Number of clusters (`0` for HC0/HC1, `G` for cluster).
    pub n_clusters: usize,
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
    let (res, _) = fit_mmqreg_internal(
        y,
        x_cols,
        fe_cols,
        cluster_cols,
        weights,
        taus,
        kernel,
        bw_rule,
        vce,
        add_intercept,
        None,
    )?;
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_mmqreg_with_crv1(
    y: &[f64],
    x_cols: &[Vec<f64>],
    fe_cols: &[Vec<u32>],
    cluster_cols: &[Vec<u32>],
    taus: &[f64],
) -> Result<(MmqregResult, Vec<f64>)> {
    let (res, crv1_opt) = fit_mmqreg_internal(
        y,
        x_cols,
        fe_cols,
        cluster_cols,
        None,
        taus,
        KernelKind::Gaussian,
        BandwidthRule::Silverman,
        VceKind::Hc1,
        false,
        Some(VceKind::Cluster1),
    )?;
    let se_crv1 = crv1_opt
        .ok_or_else(|| MmqregError::NumericalFailure("missing CRV1 standard errors".into()))?;
    Ok((res, se_crv1))
}

#[allow(clippy::too_many_arguments)]
fn fit_mmqreg_internal(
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
    match vce {
        VceKind::Cluster1 if cluster_cols.is_empty() => {
            return Err(MmqregError::InvalidParameter(
                "Cluster1 VCE requires at least 1 cluster column".into(),
            ));
        }
        VceKind::Cluster2 if cluster_cols.len() < 2 => {
            return Err(MmqregError::InvalidParameter(
                "Cluster2 VCE requires 2 cluster columns".into(),
            ));
        }
        _ => {}
    }

    let fe_refs: Vec<&[u32]> = fe_cols.iter().map(|c| c.as_slice()).collect();
    let cl_refs: Vec<&[u32]> = cluster_cols.iter().map(|c| c.as_slice()).collect();
    let plan = HdfePlan::build(n, &fe_refs, weights, &cl_refs)?;
    let n_eff = plan.n_eff;

    let include_intercept = add_intercept && fe_cols.is_empty();
    let mut work_cols: Vec<Vec<f64>> =
        Vec::with_capacity(x_cols.len() + usize::from(include_intercept) + 1);
    for col in x_cols {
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
    let y_eff: Vec<f64> = plan.active_indices.iter().map(|&i| y[i]).collect();
    work_cols.push(y_eff);

    // Step 1: Location HDFE absorption on X and Y
    let map_iters_loc = plan.demean_columns(&mut work_cols, 1e-11, 500)?;
    let y_dm = work_cols
        .pop()
        .ok_or_else(|| MmqregError::NumericalFailure("missing demeaned y".into()))?;
    let x_dm = work_cols;

    let k_total = x_dm.len();
    let (xtx_full, _) = build_gram(&x_dm, &y_dm, &plan.weights_eff);
    let keep_cols = identify_full_rank_cols(&xtx_full, k_total, 1e-11);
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

    let (xtx, xty) = build_gram(&x_kept, &y_dm, &plan.weights_eff);
    let xtx_inv = invert_matrix(&xtx, k_kept)?;
    let beta_loc = solve_linear(&xtx, &xty, k_kept, 1)
        .unwrap_or_else(|_| mat_vec_mul(&xtx_inv, &xty, k_kept, k_kept));

    // Location residuals e1_i = y_dm_i - x_kept_i' * beta_loc
    let mut e1 = vec![0.0_f64; n_eff];
    let mut abs_e1 = vec![0.0_f64; n_eff];
    for i in 0..n_eff {
        let mut fit = 0.0;
        for j in 0..k_kept {
            fit += x_kept[j][i] * beta_loc[j];
        }
        let r = y_dm[i] - fit;
        e1[i] = r;
        abs_e1[i] = r.abs();
    }

    // Step 2: Scale regression on |e1| with the same HDFE
    let mut abs_cols = vec![abs_e1.clone()];
    let map_iters_scale = plan.demean_columns(&mut abs_cols, 1e-11, 500)?;
    let abs_e1_dm = &abs_cols[0];

    let mut x_abs = vec![0.0_f64; k_kept];
    for j in 0..k_kept {
        let mut s = 0.0;
        for i in 0..n_eff {
            s += plan.weights_eff[i] * x_kept[j][i] * abs_e1_dm[i];
        }
        x_abs[j] = s;
    }
    let gamma_scale = solve_linear(&xtx, &x_abs, k_kept, 1)
        .unwrap_or_else(|_| mat_vec_mul(&xtx_inv, &x_abs, k_kept, k_kept));

    // Scale residuals e2_i = |e1|_dm_i - x_kept_i' * gamma_scale
    // Implied scale sigma_i = |e1_i| - e2_i = delta_i + x_i' * gamma_scale
    let mut e2 = vec![0.0_f64; n_eff];
    let mut sigma = vec![0.0_f64; n_eff];
    let mut min_scale = f64::INFINITY;
    let mut max_scale = f64::NEG_INFINITY;
    let mut non_pos_count = 0usize;
    for i in 0..n_eff {
        let mut fit = 0.0;
        for j in 0..k_kept {
            fit += x_kept[j][i] * gamma_scale[j];
        }
        let r2 = abs_e1_dm[i] - fit;
        let sig = abs_e1[i] - r2;
        e2[i] = r2;
        sigma[i] = sig;
        if !sig.is_finite() || sig <= 1e-12 {
            non_pos_count += 1;
        }
        if sig < min_scale {
            min_scale = sig;
        }
        if sig > max_scale {
            max_scale = sig;
        }
    }
    if non_pos_count > 0 {
        return Err(MmqregError::NonFiniteData(format!(
            "fitted scale function sigma_hat <= 0 for {non_pos_count} observations (min={min_scale:.3e}); location-scale positivity condition violated"
        )));
    }

    // Step 3: Standardized residuals U_i = e1_i / sigma_i and FE projection of 1/sigma_i
    let mut u_vec = vec![0.0_f64; n_eff];
    let mut inv_sigma = vec![0.0_f64; n_eff];
    for i in 0..n_eff {
        u_vec[i] = e1[i] / sigma[i];
        inv_sigma[i] = 1.0 / sigma[i];
    }

    let sum_w: f64 = plan.weights_eff.iter().sum();
    if sum_w <= 0.0 {
        return Err(MmqregError::InvalidInput("sum of weights <= 0".into()));
    }

    // Projection of (1/sigma) onto FEs: p_hat = (1/sigma) - demean(1/sigma); 0 if no FEs
    let p_hat = if fe_cols.is_empty() {
        vec![0.0_f64; n_eff]
    } else {
        let mut inv_sig_cols = vec![inv_sigma.clone()];
        let _ = plan.demean_columns(&mut inv_sig_cols, 1e-11, 500)?;
        let dm = &inv_sig_cols[0];
        let mut p = vec![0.0_f64; n_eff];
        for i in 0..n_eff {
            p[i] = inv_sigma[i] - dm[i];
        }
        p
    };

    // v_bar = (1 / sum_w) * sum_i w_i * (1 / sigma_i) * X_tilde_i
    let mut v_bar = vec![0.0_f64; k_kept];
    for j in 0..k_kept {
        let mut s = 0.0;
        for i in 0..n_eff {
            s += plan.weights_eff[i] * inv_sigma[i] * x_kept[j][i];
        }
        v_bar[j] = s / sum_w;
    }

    // Step 4: Quantiles q(tau) and kernel density Den = f_U(q(tau))
    let u_sorted =
        weighted_or_unweighted_sort(&u_vec, weights.map(|_| plan.weights_eff.as_slice()));
    let n_q = taus.len();
    let mut q_tau = Vec::with_capacity(n_q);
    let mut density = Vec::with_capacity(n_q);
    let mut bandwidths = Vec::with_capacity(n_q);

    let u_sorted_vals: Vec<f64> = u_sorted.iter().map(|&(v, _)| v).collect();
    let w_opt = weights.map(|_| plan.weights_eff.as_slice());

    for &tau in taus {
        let qt = if weights.is_some() {
            weighted_quantile_sorted(&u_sorted, tau)
        } else {
            type7_quantile_sorted(&u_sorted_vals, tau)
        };
        let bw = match bw_rule {
            BandwidthRule::Silverman => silverman_bandwidth(&u_vec, &u_sorted_vals, w_opt)?,
            BandwidthRule::HallSheather => {
                hall_sheather_bandwidth(&u_vec, &u_sorted_vals, w_opt, tau)?
            }
            BandwidthRule::Bofinger => bofinger_bandwidth(&u_vec, &u_sorted_vals, w_opt, tau)?,
            BandwidthRule::Fixed(h) => h,
        };
        let dens = estimate_density(&u_vec, w_opt, sum_w, qt, bw, kernel)?;
        q_tau.push(qt);
        density.push(dens);
        bandwidths.push(bw);
    }

    // Step 5: Compute xi1_i and xi2_i (n_eff x k_kept), and scalar projections v_bar' xi1_i, v_bar' xi2_i
    // xi1_i = XTX_inv * (w_i * x_i * e1_i)
    let mut xi1 = vec![0.0_f64; n_eff * k_kept];
    let mut xi2 = vec![0.0_f64; n_eff * k_kept];
    let mut v_xi1 = vec![0.0_f64; n_eff];
    let mut v_xi2 = vec![0.0_f64; n_eff];
    let xtx_inv_vbar = mat_vec_mul(&xtx_inv, &v_bar, k_kept, k_kept);

    let mut tmp_x = vec![0.0_f64; k_kept];
    for i in 0..n_eff {
        let wi = plan.weights_eff[i];
        let we1 = wi * e1[i];
        let we2 = wi * e2[i];
        let mut xdot_v = 0.0;
        for a in 0..k_kept {
            let xa = x_kept[a][i];
            tmp_x[a] = xa;
            xdot_v += xtx_inv_vbar[a] * xa;
        }
        v_xi1[i] = we1 * xdot_v;
        v_xi2[i] = we2 * xdot_v;

        let x_inv = mat_vec_mul(&xtx_inv, &tmp_x, k_kept, k_kept);
        let row1 = &mut xi1[i * k_kept..(i + 1) * k_kept];
        let row2 = &mut xi2[i * k_kept..(i + 1) * k_kept];
        for a in 0..k_kept {
            row1[a] = x_inv[a] * we1;
            row2[a] = x_inv[a] * we2;
        }
    }

    // Step 6: Assemble joint per-observation influence vector Psi_i in R^(Q * k_kept)
    let dim_joint = n_q * k_kept;
    let mut psi = vec![0.0_f64; n_eff * dim_joint];
    let mut beta_q = Vec::with_capacity(dim_joint);
    for (qi, &qt) in q_tau.iter().enumerate() {
        for j in 0..k_kept {
            beta_q.push(beta_loc[j] + qt * gamma_scale[j]);
        }
        let tau = taus[qi];
        let inv_f = 1.0 / density[qi];
        for i in 0..n_eff {
            let wi = plan.weights_eff[i];
            let ind = if u_vec[i] <= qt { 1.0 } else { 0.0 };
            let xi_q = (wi / sum_w) * (tau - ind) * inv_f
                - (wi / sum_w) * p_hat[i] * e1[i]
                - v_xi1[i]
                - qt * ((wi / sum_w) * p_hat[i] * e2[i] + v_xi2[i]);

            let r1 = &xi1[i * k_kept..(i + 1) * k_kept];
            let r2 = &xi2[i * k_kept..(i + 1) * k_kept];
            let dst = &mut psi[i * dim_joint + qi * k_kept..i * dim_joint + (qi + 1) * k_kept];
            for j in 0..k_kept {
                dst[j] = r1[j] + qt * r2[j] + gamma_scale[j] * xi_q;
            }
        }
    }

    // Step 7: Covariance matrices for beta_loc, gamma_scale, and joint beta_q
    let (vcov_loc, _) =
        compute_influence_vcov(&xi1, k_kept, n_eff, k_kept, &plan, cluster_cols, vce)?;
    let (vcov_scale, _) =
        compute_influence_vcov(&xi2, k_kept, n_eff, k_kept, &plan, cluster_cols, vce)?;
    let (vcov_joint, n_clusters) =
        compute_influence_vcov(&psi, dim_joint, n_eff, k_kept, &plan, cluster_cols, vce)?;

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
        let (ev_vcov, _) =
            compute_influence_vcov(&psi, dim_joint, n_eff, k_kept, &plan, cluster_cols, ev)?;
        let ses: Vec<f64> = (0..dim_joint)
            .map(|idx| ev_vcov[idx * dim_joint + idx].max(0.0).sqrt())
            .collect();
        Some(ses)
    } else {
        None
    };

    Ok((
        MmqregResult {
            taus: taus.to_vec(),
            n_orig: n,
            n_eff,
            n_dropped: plan.n_dropped,
            k_kept,
            kept_x_indices,
            has_intercept,
            df_a: plan.df_a,
            df_a_non_nested: plan.df_a_non_nested,
            map_iters_loc,
            map_iters_scale,
            n_clusters,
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
        let chi2 = wald_quad_form(&diff, &sub_v, df_per);
        per_tests.push(CrossQuantileTest {
            regressor_idx: j,
            chi2,
            df: df_per,
            p_value: chi2_sf(chi2, df_per),
        });
    }

    // Joint equality test across all non-intercept slopes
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
    let joint_chi2 = wald_quad_form(&diff_all, &v_all, total_df);
    Ok((
        per_tests,
        joint_chi2,
        total_df,
        chi2_sf(joint_chi2, total_df),
    ))
}

fn wald_quad_form(diff: &[f64], v: &[f64], m: usize) -> f64 {
    if m == 0 {
        return 0.0;
    }
    if let Ok(inv) = invert_matrix(v, m) {
        let tmp = mat_vec_mul(&inv, diff, m, m);
        diff.iter()
            .zip(tmp)
            .map(|(&d, t)| d * t)
            .sum::<f64>()
            .max(0.0)
    } else {
        // Fallback: diagonal ridge if differences are linearly dependent (e.g. rank-1 gamma)
        let mut diag_max = 0.0_f64;
        for i in 0..m {
            diag_max = diag_max.max(v[i * m + i].abs());
        }
        let mut reg = v.to_vec();
        let ridge = (diag_max * 1e-10).max(1e-12);
        for i in 0..m {
            reg[i * m + i] += ridge;
        }
        if let Ok(inv) = invert_matrix(&reg, m) {
            let tmp = mat_vec_mul(&inv, diff, m, m);
            diff.iter()
                .zip(tmp)
                .map(|(&d, t)| d * t)
                .sum::<f64>()
                .max(0.0)
        } else {
            0.0
        }
    }
}

fn compute_influence_vcov(
    psi: &[f64],
    dim: usize,
    n_eff: usize,
    k_kept: usize,
    plan: &HdfePlan,
    cluster_cols: &[Vec<u32>],
    vce: VceKind,
) -> Result<(Vec<f64>, usize)> {
    match vce {
        VceKind::Hc0 | VceKind::Hc1 => {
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
        VceKind::Cluster1 => {
            let cl_eff: Vec<u64> = plan
                .active_indices
                .iter()
                .map(|&i| cluster_cols[0][i] as u64)
                .collect();
            cluster_outer_product(psi, dim, n_eff, k_kept, plan.df_a_non_nested, &cl_eff)
        }
        VceKind::Cluster2 => {
            let cl1: Vec<u64> = plan
                .active_indices
                .iter()
                .map(|&i| cluster_cols[0][i] as u64)
                .collect();
            let cl2: Vec<u64> = plan
                .active_indices
                .iter()
                .map(|&i| cluster_cols[1][i] as u64)
                .collect();
            let cl12: Vec<u64> = cl1
                .iter()
                .zip(cl2.iter())
                .map(|(&a, &b)| (a << 32) | b)
                .collect();
            let (v1, g1) =
                cluster_outer_product(psi, dim, n_eff, k_kept, plan.df_a_non_nested, &cl1)?;
            let (v2, g2) =
                cluster_outer_product(psi, dim, n_eff, k_kept, plan.df_a_non_nested, &cl2)?;
            let (v12, _) =
                cluster_outer_product(psi, dim, n_eff, k_kept, plan.df_a_non_nested, &cl12)?;
            let mut raw = vec![0.0_f64; dim * dim];
            for idx in 0..(dim * dim) {
                raw[idx] = v1[idx] + v2[idx] - v12[idx];
            }
            Ok((project_psd(&raw, dim), g1.min(g2)))
        }
    }
}

fn cluster_outer_product(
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

fn build_gram(x_cols: &[Vec<f64>], y: &[f64], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let k = x_cols.len();
    let n = y.len();
    let mut xtx = vec![0.0_f64; k * k];
    let mut xty = vec![0.0_f64; k];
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
    (xtx, xty)
}

fn weighted_or_unweighted_sort(vals: &[f64], w: Option<&[f64]>) -> Vec<(f64, f64)> {
    let mut pairs: Vec<(f64, f64)> = match w {
        Some(ws) => vals.iter().zip(ws).map(|(&v, &wi)| (v, wi)).collect(),
        None => vals.iter().map(|&v| (v, 1.0)).collect(),
    };
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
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
    // Scale by robust spread estimate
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
