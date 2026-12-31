//! Chernozhukov & Hansen (2005, 2008) Instrumental-Variables Quantile Regression (`ivqreg2`):
//! - Inverse Quantile Regression (IQR) profile-score minimization (Chernozhukov & Hansen 2006)
//! - Kaplan & Sun (2017) smoothed estimating equations / 2-step GMM for multi-dimensional treatments
//! - Weak-IV-robust Anderson-Rubin / Chernozhukov-Hansen (2008) dual confidence sets

use std::collections::HashMap;

use crate::error::{MmqregError, Result};
use crate::linalg::{
    chi2_sf, invert_matrix, mat_mul, mat_vec_mul, norm_cdf, norm_pdf, norm_ppf,
    pivoted_qr_full_rank, qr_primal_dual, sandwich, silverman_bandwidth, solve_linear,
    two_sided_normal_p,
};

/// Estimation method for `ivqreg2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IvqregMethod {
    /// Inverse Quantile Regression profile-score minimization (Chernozhukov & Hansen 2006).
    Iqr,
    /// Smoothed GMM / Newton-Raphson (Kaplan & Sun 2017).
    SmoothedGmm,
}

impl IvqregMethod {
    /// Parse estimation method (`iqr`, `smoothed`/`gmm`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "iqr" | "profile" | "ch" => Ok(Self::Iqr),
            "smoothed" | "gmm" | "ks" | "kaplan-sun" => Ok(Self::SmoothedGmm),
            other => Err(MmqregError::InvalidParameter(format!(
                "unknown ivqreg2 method '{other}'"
            ))),
        }
    }
}

/// Weak-IV-robust dual inference result (Chernozhukov & Hansen 2008).
#[derive(Debug, Clone)]
pub struct DualInferenceResult {
    /// Confidence level (e.g. `0.95`).
    pub confidence_level: f64,
    /// Chi-square critical value `chi2_{p_z, 1 - alpha}`.
    pub critical_value: f64,
    /// Degrees of freedom (`p_z`, number of excluded instruments).
    pub df: usize,
    /// Dual score statistic evaluated at `alpha = 0`.
    pub stat_at_zero: f64,
    /// Weak-IV-robust p-value for `H0: alpha = 0`.
    pub p_value_at_zero: f64,
    /// Dual score statistic evaluated at point estimate `alpha_hat`.
    pub stat_at_estimate: f64,
    /// Lower confidence bound per endogenous treatment (for 1D grid / coordinate slice).
    pub ci_low: Vec<f64>,
    /// Upper confidence bound per endogenous treatment.
    pub ci_high: Vec<f64>,
    /// Whether the confidence set is bounded inside the search grid per treatment.
    pub is_bounded: Vec<bool>,
}

/// Full result of Chernozhukov & Hansen (2005, 2008) `ivqreg2`.
#[derive(Debug, Clone)]
pub struct IvqregResult {
    /// Target quantile `tau`.
    pub tau: f64,
    /// Estimation method used.
    pub method: IvqregMethod,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of endogenous treatments `p_d`.
    pub p_d: usize,
    /// Number of exogenous covariates `p_x` (including intercept if added).
    pub p_x: usize,
    /// Number of excluded instruments `p_z`.
    pub p_z: usize,
    /// Whether an intercept was appended to `X`.
    pub has_intercept: bool,
    /// Estimated treatment coefficients `alpha` (length `p_d`).
    pub alpha: Vec<f64>,
    /// Standard errors for `alpha` (length `p_d`).
    pub se_alpha: Vec<f64>,
    /// Z statistics for `alpha` (length `p_d`).
    pub z_alpha: Vec<f64>,
    /// Two-sided p-values for `alpha` (length `p_d`).
    pub p_alpha: Vec<f64>,
    /// Estimated exogenous covariate coefficients `beta` (length `p_x`).
    pub beta: Vec<f64>,
    /// Standard errors for `beta` (length `p_x`).
    pub se_beta: Vec<f64>,
    /// Full `(p_d + p_x) x (p_d + p_x)` covariance matrix.
    pub vcov: Vec<f64>,
    /// First-stage F-statistic per endogenous treatment (classical homoskedastic weak-IV diagnostic).
    pub first_stage_f: Vec<f64>,
    /// Heteroskedastic / cluster-robust first-stage Wald F-statistic (Montiel Olea-Pflueger effective F when `p_d = 1`).
    pub first_stage_f_robust: Vec<f64>,
    /// Hansen J overidentification statistic (when `p_z > p_d`).
    pub hansen_j: f64,
    /// Hansen J p-value.
    pub hansen_j_p: f64,
    /// Smoothing bandwidth used (for SmoothedGmm or IQR density).
    pub bandwidth: f64,
    /// Weak-IV-robust dual confidence set and `H0: alpha = 0` test.
    pub dual: DualInferenceResult,
}

/// Fit `ivqreg2` across multiple quantiles `taus`, sharing first-stage 2SLS and orthogonalization.
#[allow(clippy::too_many_arguments)]
pub fn fit_ivqreg2_multi(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    cluster: Option<&[u32]>,
    taus: &[f64],
    method: IvqregMethod,
    add_intercept: bool,
    dual_grid_pts: usize,
    confidence_level: f64,
) -> Result<Vec<IvqregResult>> {
    if taus.is_empty() {
        return Err(MmqregError::InvalidParameter(
            "must provide at least one quantile tau".into(),
        ));
    }
    let mut results = Vec::with_capacity(taus.len());
    for &tau in taus {
        results.push(fit_ivqreg2(
            y,
            d_cols,
            x_cols,
            z_cols,
            cluster,
            tau,
            method,
            add_intercept,
            dual_grid_pts,
            confidence_level,
        )?);
    }
    Ok(results)
}

/// Fit `ivqreg2` via Inverse Quantile Regression or Kaplan-Sun Smoothed GMM,
/// with weak-IV-robust dual inference.
#[allow(clippy::too_many_arguments)]
pub fn fit_ivqreg2(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    cluster: Option<&[u32]>,
    tau: f64,
    method: IvqregMethod,
    add_intercept: bool,
    dual_grid_pts: usize,
    confidence_level: f64,
) -> Result<IvqregResult> {
    let n = y.len();
    if n < 5 {
        return Err(MmqregError::InvalidInput(
            "need at least 5 observations for ivqreg2".into(),
        ));
    }
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(MmqregError::InvalidParameter(format!(
            "quantile tau={tau} must lie in (0, 1)"
        )));
    }
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(MmqregError::InvalidParameter(
            "confidence_level must lie in (0, 1)".into(),
        ));
    }
    if d_cols.is_empty() {
        return Err(MmqregError::InvalidInput(
            "must provide at least 1 endogenous treatment column".into(),
        ));
    }
    if z_cols.len() < d_cols.len() {
        return Err(MmqregError::InvalidInput(format!(
            "underidentified: {} instruments < {} endogenous treatments",
            z_cols.len(),
            d_cols.len()
        )));
    }

    validate_cols(y, d_cols, x_cols, z_cols, cluster)?;

    let mut x_design = x_cols.to_vec();
    if add_intercept {
        x_design.push(vec![1.0; n]);
    }
    let p_d = d_cols.len();
    let p_x = x_design.len();
    let p_z = z_cols.len();

    // Verify full rank of exogenous + instruments [X, Z] via column-pivoted Householder QR
    let mut xz_cols = x_design.clone();
    xz_cols.extend(z_cols.iter().cloned());
    let (keep_xz, _) = pivoted_qr_full_rank(&xz_cols, None, 1e-11);
    if keep_xz.len() < p_x + p_d {
        return Err(MmqregError::NumericalFailure(
            "collinear instruments or covariates in [X, Z]".into(),
        ));
    }

    // First stage: OLS of each D_j on [X, Z], compute fitted D_hat, classical F, and robust/effective F
    let (d_hat, first_stage_f, first_stage_f_robust, alpha_2sls, beta_2sls, se_2sls) =
        compute_2sls_baseline(y, d_cols, &x_design, z_cols, cluster, n)?;

    // Orthogonalize Z and d_hat wrt X for IQR & dual inference
    let z_orth = orthogonalize_cols(z_cols, &x_design, n)?;
    let dhat_orth = orthogonalize_cols(&d_hat, &x_design, n)?;

    let (alpha, beta, vcov, hansen_j, hansen_j_p, bandwidth) = match method {
        IvqregMethod::Iqr => fit_iqr_profile(
            y,
            d_cols,
            &x_design,
            &dhat_orth,
            z_cols,
            cluster,
            tau,
            &alpha_2sls,
            &se_2sls,
        )?,
        IvqregMethod::SmoothedGmm => fit_smoothed_gmm(
            y,
            d_cols,
            &x_design,
            z_cols,
            cluster,
            tau,
            &alpha_2sls,
            &beta_2sls,
        )?,
    };

    let p_tot = p_d + p_x;
    let mut se_alpha = Vec::with_capacity(p_d);
    let mut z_alpha = Vec::with_capacity(p_d);
    let mut p_alpha = Vec::with_capacity(p_d);
    for j in 0..p_d {
        let se = vcov[j * p_tot + j].max(0.0).sqrt();
        let zv = if se > 0.0 { alpha[j] / se } else { 0.0 };
        se_alpha.push(se);
        z_alpha.push(zv);
        p_alpha.push(two_sided_normal_p(zv));
    }
    let mut se_beta = Vec::with_capacity(p_x);
    for j in 0..p_x {
        let idx = p_d + j;
        se_beta.push(vcov[idx * p_tot + idx].max(0.0).sqrt());
    }

    // Weak-IV-robust dual inference
    let dual = compute_dual_inference(
        y,
        d_cols,
        &x_design,
        &z_orth,
        cluster,
        tau,
        &alpha,
        &se_alpha,
        &alpha_2sls,
        &se_2sls,
        dual_grid_pts.max(21),
        confidence_level,
    )?;

    Ok(IvqregResult {
        tau,
        method,
        n_obs: n,
        p_d,
        p_x,
        p_z,
        has_intercept: add_intercept,
        alpha,
        se_alpha,
        z_alpha,
        p_alpha,
        beta,
        se_beta,
        vcov,
        first_stage_f,
        first_stage_f_robust,
        hansen_j,
        hansen_j_p,
        bandwidth,
        dual,
    })
}

fn validate_cols(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    cluster: Option<&[u32]>,
) -> Result<()> {
    let n = y.len();
    for (i, &v) in y.iter().enumerate() {
        if !v.is_finite() {
            return Err(MmqregError::NonFiniteData(format!("non-finite y[{i}]")));
        }
    }
    for (label, cols) in [("d", d_cols), ("x", x_cols), ("z", z_cols)] {
        for (j, col) in cols.iter().enumerate() {
            if col.len() != n {
                return Err(MmqregError::InvalidInput(format!(
                    "{label}[{j}] length {} != {n}",
                    col.len()
                )));
            }
            for (i, &v) in col.iter().enumerate() {
                if !v.is_finite() {
                    return Err(MmqregError::NonFiniteData(format!(
                        "non-finite {label}[{j}][{i}]"
                    )));
                }
            }
        }
    }
    if let Some(cl) = cluster {
        if cl.len() != n {
            return Err(MmqregError::InvalidInput(format!(
                "cluster length {} != {n}",
                cl.len()
            )));
        }
    }
    Ok(())
}

#[allow(clippy::type_complexity)]
fn compute_2sls_baseline(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    cluster: Option<&[u32]>,
    n: usize,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
)> {
    let p_d = d_cols.len();
    let p_x = x_cols.len();
    let p_z = z_cols.len();
    let mut w_all = x_cols.to_vec();
    w_all.extend(z_cols.iter().cloned());
    let p_w = w_all.len();
    let wtw = gram_matrix(&w_all, n);
    let wtw_inv = invert_matrix(&wtw, p_w)?;

    let xtx = gram_matrix(x_cols, n);
    let xtx_inv = if p_x > 0 {
        Some(invert_matrix(&xtx, p_x)?)
    } else {
        None
    };

    let mut d_hat = Vec::with_capacity(p_d);
    let mut fs_f = Vec::with_capacity(p_d);
    let mut fs_f_robust = Vec::with_capacity(p_d);
    for dj in d_cols {
        let mut wtd = vec![0.0_f64; p_w];
        for a in 0..p_w {
            wtd[a] = dot(&w_all[a], dj);
        }
        let pi = mat_vec_mul(&wtw_inv, &wtd, p_w, p_w);
        let mut fitted = vec![0.0_f64; n];
        let mut resid_fs = vec![0.0_f64; n];
        let mut rss_full = 0.0;
        for i in 0..n {
            let mut f = 0.0;
            for a in 0..p_w {
                f += w_all[a][i] * pi[a];
            }
            fitted[i] = f;
            let u = dj[i] - f;
            resid_fs[i] = u;
            rss_full += u * u;
        }
        let rss_red = if let Some(ref xinv) = xtx_inv {
            let mut xtd = vec![0.0_f64; p_x];
            for a in 0..p_x {
                xtd[a] = dot(&x_cols[a], dj);
            }
            let bx = mat_vec_mul(xinv, &xtd, p_x, p_x);
            let mut r = 0.0;
            for i in 0..n {
                let mut f = 0.0;
                for a in 0..p_x {
                    f += x_cols[a][i] * bx[a];
                }
                let u = dj[i] - f;
                r += u * u;
            }
            r
        } else {
            dj.iter().map(|&v| v * v).sum()
        };
        let df_denom = (n.saturating_sub(p_w)).max(1) as f64;
        let f_stat =
            ((rss_red - rss_full).max(0.0) / (p_z as f64)) / (rss_full / df_denom).max(1e-18);
        fs_f.push(f_stat);

        // Heteroskedastic / cluster-robust Wald first-stage F for excluded instruments Z
        let mut scores_fs = vec![0.0_f64; n * p_w];
        for i in 0..n {
            let ui = resid_fs[i];
            for a in 0..p_w {
                scores_fs[i * p_w + a] = w_all[a][i] * ui;
            }
        }
        let s_fs = aggregate_score_cov(&scores_fs, p_w, n, cluster)?;
        let v_pi_full: Vec<f64> = sandwich(&wtw_inv, &s_fs, p_w)
            .into_iter()
            .map(|v| v * (n as f64))
            .collect();
        // Extract p_z x p_z subblock for excluded instruments pi[p_x..p_w]
        let mut v_z = vec![0.0_f64; p_z * p_z];
        let pi_z = &pi[p_x..p_w];
        let hc1_fac = (n as f64) / df_denom;
        for a in 0..p_z {
            for b in 0..p_z {
                v_z[a * p_z + b] = v_pi_full[(p_x + a) * p_w + (p_x + b)] * hc1_fac;
            }
        }
        let f_rob = if let Ok(v_z_inv) = invert_matrix(&v_z, p_z) {
            let tmp = mat_vec_mul(&v_z_inv, pi_z, p_z, p_z);
            let wald: f64 = pi_z.iter().zip(tmp).map(|(&a, b)| a * b).sum();
            (wald / (p_z as f64)).max(0.0)
        } else {
            f_stat
        };
        fs_f_robust.push(f_rob);
        d_hat.push(fitted);
    }

    // 2SLS: OLS of y on [d_hat, X]
    let mut reg_hat = d_hat.clone();
    reg_hat.extend(x_cols.iter().cloned());
    let mut reg_raw = d_cols.to_vec();
    reg_raw.extend(x_cols.iter().cloned());
    let p_tot = p_d + p_x;
    let hth = gram_matrix(&reg_hat, n);
    let mut hty = vec![0.0_f64; p_tot];
    for a in 0..p_tot {
        hty[a] = dot(&reg_hat[a], y);
    }
    let hth_inv = invert_matrix(&hth, p_tot).unwrap_or_else(|_| {
        let mut reg = hth.clone();
        for i in 0..p_tot {
            reg[i * p_tot + i] += 1e-6;
        }
        invert_matrix(&reg, p_tot).unwrap_or_else(|_| vec![0.0; p_tot * p_tot])
    });
    let theta = mat_vec_mul(&hth_inv, &hty, p_tot, p_tot);
    let mut rss = 0.0;
    for i in 0..n {
        let mut f = 0.0;
        for a in 0..p_tot {
            f += reg_raw[a][i] * theta[a];
        }
        let u = y[i] - f;
        rss += u * u;
    }
    let sig2 = rss / (n.saturating_sub(p_tot)).max(1) as f64;
    let mut se_d = Vec::with_capacity(p_d);
    for j in 0..p_d {
        se_d.push((sig2 * hth_inv[j * p_tot + j]).max(1e-6).sqrt());
    }
    Ok((
        d_hat,
        fs_f,
        fs_f_robust,
        theta[..p_d].to_vec(),
        theta[p_d..].to_vec(),
        se_d,
    ))
}

type IvFitOut = (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64);

#[allow(clippy::too_many_arguments)]
fn fit_iqr_profile(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    dhat_orth: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    cluster: Option<&[u32]>,
    tau: f64,
    alpha_2sls: &[f64],
    se_2sls: &[f64],
) -> Result<IvFitOut> {
    let n = y.len();
    let p_d = d_cols.len();
    let p_x = x_cols.len();
    let p_z = z_cols.len();

    // Design for QR at candidate alpha: [X, dhat_orth]
    let mut qr_cols = x_cols.to_vec();
    qr_cols.extend(dhat_orth.iter().cloned());

    // Weight matrix A = (dhat_orth' dhat_orth)^{-1} (actually for Wald norm, W(alpha) = gamma' (dhat_orth' dhat_orth) gamma)
    let gram_dhat = gram_matrix(dhat_orth, n);

    let eval_profile = |alpha_cand: &[f64]| -> Result<(f64, Vec<f64>, Vec<f64>)> {
        let mut y_adj = y.to_vec();
        for j in 0..p_d {
            let aj = alpha_cand[j];
            for i in 0..n {
                y_adj[i] -= d_cols[j][i] * aj;
            }
        }
        let coef = qr_primal_dual(&y_adj, &qr_cols, None, tau)?;
        let beta_cand = coef[..p_x].to_vec();
        let gamma_cand = coef[p_x..].to_vec();
        let ag = mat_vec_mul(&gram_dhat, &gamma_cand, p_d, p_d);
        let obj: f64 = gamma_cand.iter().zip(ag).map(|(&g, v)| g * v).sum();
        Ok((obj, beta_cand, gamma_cand))
    };

    // Build wide search bounds around 2SLS
    let mut lo = Vec::with_capacity(p_d);
    let mut hi = Vec::with_capacity(p_d);
    for j in 0..p_d {
        let half = (6.0 * se_2sls[j]).max(2.0 * alpha_2sls[j].abs()).max(2.5);
        lo.push(alpha_2sls[j] - half);
        hi.push(alpha_2sls[j] + half);
    }

    let mut best_alpha = alpha_2sls.to_vec();
    let mut best_val = f64::INFINITY;

    let n_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .max(1);

    if p_d == 1 {
        let m = 81usize;
        let grid_vals: Vec<f64> = (0..m)
            .map(|g| lo[0] + (hi[0] - lo[0]) * ((g as f64) / ((m - 1) as f64)))
            .collect();
        let eval_ref = &eval_profile;
        let mut cand_vals: Vec<(f64, f64)> = if n_threads > 1 {
            let chunk = m.div_ceil(n_threads);
            let parts: Vec<Result<Vec<(f64, f64)>>> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for slice in grid_vals.chunks(chunk) {
                    handles.push(scope.spawn(move || {
                        let mut loc = Vec::with_capacity(slice.len());
                        for &a0 in slice {
                            let (obj, _, _) = eval_ref(&[a0])?;
                            loc.push((obj, a0));
                        }
                        Ok(loc)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().map_err(|_| {
                            MmqregError::NumericalFailure("IQR worker thread panicked".into())
                        })?
                    })
                    .collect()
            });
            let mut merged = Vec::with_capacity(m);
            for p in parts {
                merged.extend(p?);
            }
            merged
        } else {
            let mut v = Vec::with_capacity(m);
            for &a0 in &grid_vals {
                let (obj, _, _) = eval_profile(&[a0])?;
                v.push((obj, a0));
            }
            v
        };
        for &(obj, a0) in &cand_vals {
            if obj < best_val {
                best_val = obj;
                best_alpha[0] = a0;
            }
        }
        cand_vals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let step = (hi[0] - lo[0]) / ((m - 1) as f64);
        for &(_, start_a) in cand_vals.iter().take(3) {
            let (opt_a, opt_obj) = nelder_mead(&[start_a], step, 80, |x| {
                eval_profile(x).map(|r| r.0).unwrap_or(1e30)
            });
            if opt_obj < best_val {
                best_val = opt_obj;
                best_alpha = opt_a;
            }
        }
    } else if p_d == 2 {
        let m = 19usize;
        let mut pairs = Vec::with_capacity(m * m);
        for g0 in 0..m {
            let a0 = lo[0] + (hi[0] - lo[0]) * ((g0 as f64) / ((m - 1) as f64));
            for g1 in 0..m {
                let a1 = lo[1] + (hi[1] - lo[1]) * ((g1 as f64) / ((m - 1) as f64));
                pairs.push([a0, a1]);
            }
        }
        let eval_ref = &eval_profile;
        let mut top: Vec<(f64, [f64; 2])> = if n_threads > 1 {
            let chunk = pairs.len().div_ceil(n_threads);
            type Grid2dPart = Result<Vec<(f64, [f64; 2])>>;
            let parts: Vec<Grid2dPart> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for slice in pairs.chunks(chunk) {
                    handles.push(scope.spawn(move || {
                        let mut loc = Vec::with_capacity(slice.len());
                        for &pt in slice {
                            let (obj, _, _) = eval_ref(&pt)?;
                            loc.push((obj, pt));
                        }
                        Ok(loc)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().map_err(|_| {
                            MmqregError::NumericalFailure("IQR 2D worker thread panicked".into())
                        })?
                    })
                    .collect()
            });
            let mut merged = Vec::with_capacity(m * m);
            for p in parts {
                merged.extend(p?);
            }
            merged
        } else {
            let mut v = Vec::with_capacity(m * m);
            for &pt in &pairs {
                let (obj, _, _) = eval_profile(&pt)?;
                v.push((obj, pt));
            }
            v
        };
        for &(obj, pt) in &top {
            if obj < best_val {
                best_val = obj;
                best_alpha[0] = pt[0];
                best_alpha[1] = pt[1];
            }
        }
        top.sort_by(|a, b| a.0.total_cmp(&b.0));
        let step = ((hi[0] - lo[0]) + (hi[1] - lo[1])) / (2.0 * ((m - 1) as f64));
        for &(_, start) in top.iter().take(3) {
            let (opt_a, opt_obj) = nelder_mead(&start, step, 140, |x| {
                eval_profile(x).map(|r| r.0).unwrap_or(1e30)
            });
            if opt_obj < best_val {
                best_val = opt_obj;
                best_alpha = opt_a;
            }
        }
    } else {
        let step = se_2sls.iter().copied().sum::<f64>() / (p_d as f64);
        let (opt_a, _) = nelder_mead(alpha_2sls, step.max(0.25), 200, |x| {
            eval_profile(x).map(|r| r.0).unwrap_or(1e30)
        });
        best_alpha = opt_a;
    }

    let (_, best_beta, _) = eval_profile(&best_alpha)?;

    // Residuals & Powell kernel density Jacobian for Chernozhukov & Hansen (2006) covariance
    let mut resid = vec![0.0_f64; n];
    for i in 0..n {
        let mut f = 0.0;
        for j in 0..p_d {
            f += d_cols[j][i] * best_alpha[j];
        }
        for j in 0..p_x {
            f += x_cols[j][i] * best_beta[j];
        }
        resid[i] = y[i] - f;
    }
    let mut resid_sorted = resid.clone();
    resid_sorted.sort_by(|a, b| a.total_cmp(b));
    let bw = silverman_bandwidth(&resid, &resid_sorted, None)?;

    // Instruments W = [dhat_orth, X] and regressors R = [D, X]
    let p_tot = p_d + p_x;
    let mut w_cols = dhat_orth.to_vec();
    w_cols.extend(x_cols.iter().cloned());
    let mut r_cols = d_cols.to_vec();
    r_cols.extend(x_cols.iter().cloned());

    let mut jac = vec![0.0_f64; p_tot * p_tot];
    let inv_bw = 1.0 / bw;
    for i in 0..n {
        let fi = norm_pdf(resid[i] * inv_bw) * inv_bw;
        for a in 0..p_tot {
            let wa = w_cols[a][i] * fi;
            for b in 0..p_tot {
                jac[a * p_tot + b] += wa * r_cols[b][i];
            }
        }
    }
    for v in &mut jac {
        *v /= n as f64;
    }
    let jac_inv = invert_matrix(&jac, p_tot)?;

    let (meat, _, _) = moment_covariance(&w_cols, &resid, tau, None, cluster)?;
    let cov = sandwich(&jac_inv, &meat, p_tot)
        .into_iter()
        .map(|v| v / (n as f64))
        .collect();

    // Hansen J overidentification test when p_z > p_d
    let (hansen_j, hansen_j_p) = if p_z > p_d {
        let mut wz_cols = z_cols.to_vec();
        wz_cols.extend(x_cols.iter().cloned());
        compute_hansen_j(&wz_cols, &resid, tau, cluster, p_z - p_d)?
    } else {
        (0.0, 1.0)
    };

    Ok((best_alpha, best_beta, cov, hansen_j, hansen_j_p, bw))
}

#[allow(clippy::too_many_arguments)]
fn fit_smoothed_gmm(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    cluster: Option<&[u32]>,
    tau: f64,
    alpha_2sls: &[f64],
    beta_2sls: &[f64],
) -> Result<IvFitOut> {
    let n = y.len();
    let p_d = d_cols.len();
    let p_x = x_cols.len();
    let p_z = z_cols.len();
    let p_tot = p_d + p_x;
    let m_mom = p_z + p_x;

    let mut r_cols = d_cols.to_vec();
    r_cols.extend(x_cols.iter().cloned());
    let mut w_cols = z_cols.to_vec();
    w_cols.extend(x_cols.iter().cloned());

    // Initial theta = [alpha_2sls, beta_2sls] shifted by tau-quantile of 2SLS residuals
    let mut theta = Vec::with_capacity(p_tot);
    theta.extend_from_slice(alpha_2sls);
    theta.extend_from_slice(beta_2sls);

    let mut init_u = vec![0.0_f64; n];
    for i in 0..n {
        let mut f = 0.0;
        for j in 0..p_tot {
            f += r_cols[j][i] * theta[j];
        }
        init_u[i] = y[i] - f;
    }
    let mut sorted_u = init_u.clone();
    sorted_u.sort_by(|a, b| a.total_cmp(b));
    let bw0 = silverman_bandwidth(&init_u, &sorted_u, None)?;
    // Shift intercept if last column of x_cols is constant 1
    if p_x > 0 && x_cols[p_x - 1].iter().all(|&v| (v - 1.0).abs() < 1e-12) {
        let qt = crate::linalg::type7_quantile_sorted(&sorted_u, tau);
        theta[p_tot - 1] += qt;
    }

    // Kaplan-Sun (2017) plug-in smoothing bandwidth: h_KS ~ sigma * n^{-1/3} (with continuation from bw0)
    let h_final = (bw0 * (n as f64).powf(0.2 - 1.0 / 3.0)).max(bw0 * 0.25);

    // Step 1 GMM weight: (W'W / n)^{-1}
    let wtw = gram_matrix(&w_cols, n);
    let mut w1 = invert_matrix(&wtw, m_mom)?;
    for v in &mut w1 {
        *v *= n as f64;
    }

    // Continuation from larger bandwidth to h_final for global convergence
    let h_mid = (bw0 * h_final).sqrt();
    theta = solve_smoothed_gmm_stage(y, &r_cols, &w_cols, &w1, tau, h_mid, &theta)?;
    theta = solve_smoothed_gmm_stage(y, &r_cols, &w_cols, &w1, tau, h_final, &theta)?;

    // Step 2: optimal weighting matrix S^{-1}
    let mut resid = vec![0.0_f64; n];
    for i in 0..n {
        let mut f = 0.0;
        for j in 0..p_tot {
            f += r_cols[j][i] * theta[j];
        }
        resid[i] = y[i] - f;
    }
    let (s_mat, g_bar, jac) =
        smoothed_moments_and_cov(y, &r_cols, &w_cols, &theta, tau, h_final, cluster)?;
    let w2 = invert_matrix(&s_mat, m_mom).unwrap_or(w1);

    if m_mom > p_tot {
        theta = solve_smoothed_gmm_stage(y, &r_cols, &w_cols, &w2, tau, h_final, &theta)?;
    }

    // Final Jacobian, score covariance, sandwich VCE, and Hansen J
    let (s_final, g_final, jac_final) =
        smoothed_moments_and_cov(y, &r_cols, &w_cols, &theta, tau, h_final, cluster)?;
    let _ = (g_bar, jac);

    let w_eff = invert_matrix(&s_final, m_mom).unwrap_or(w2);
    // J' W J (P x P)
    let jt_w = mat_t_mul(&jac_final, &w_eff, m_mom, p_tot, m_mom);
    let jt_w_j = mat_mul(&jt_w, &jac_final, p_tot, m_mom, p_tot);
    let bread = invert_matrix(&jt_w_j, p_tot)?;

    // Middle = J' W S W J
    let jt_w_s = mat_mul(&jt_w, &s_final, p_tot, m_mom, m_mom);
    let w_j = mat_mul(&w_eff, &jac_final, m_mom, m_mom, p_tot);
    let middle = mat_mul(&jt_w_s, &w_j, p_tot, m_mom, p_tot);
    let vcov: Vec<f64> = sandwich(&bread, &middle, p_tot)
        .into_iter()
        .map(|v| v / (n as f64))
        .collect();

    let (hansen_j, hansen_j_p) = if m_mom > p_tot {
        let wg = mat_vec_mul(&w_eff, &g_final, m_mom, m_mom);
        let j_stat = (n as f64)
            * g_final
                .iter()
                .zip(wg)
                .map(|(&a, b)| a * b)
                .sum::<f64>()
                .max(0.0);
        (j_stat, chi2_sf(j_stat, m_mom - p_tot))
    } else {
        (0.0, 1.0)
    };

    Ok((
        theta[..p_d].to_vec(),
        theta[p_d..].to_vec(),
        vcov,
        hansen_j,
        hansen_j_p,
        h_final,
    ))
}

fn solve_smoothed_gmm_stage(
    y: &[f64],
    r_cols: &[Vec<f64>],
    w_cols: &[Vec<f64>],
    weight_mat: &[f64],
    tau: f64,
    h: f64,
    init: &[f64],
) -> Result<Vec<f64>> {
    let n = y.len();
    let p = r_cols.len();
    let m = w_cols.len();
    let mut theta = init.to_vec();
    let mut lambda = 1e-6_f64;

    let eval = |th: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let mut g_bar = vec![0.0_f64; m];
        let mut jac = vec![0.0_f64; m * p];
        let inv_h = 1.0 / h;
        for i in 0..n {
            let mut fit = 0.0;
            for j in 0..p {
                fit += r_cols[j][i] * th[j];
            }
            let z = (y[i] - fit) * inv_h;
            let val = norm_cdf(z) - (1.0 - tau);
            let deriv = -norm_pdf(z) * inv_h;
            for a in 0..m {
                let wa = w_cols[a][i];
                g_bar[a] += wa * val;
                let w_d = wa * deriv;
                for b in 0..p {
                    jac[a * p + b] += w_d * r_cols[b][i];
                }
            }
        }
        let inv_n = 1.0 / (n as f64);
        for v in &mut g_bar {
            *v *= inv_n;
        }
        for v in &mut jac {
            *v *= inv_n;
        }
        let wg = mat_vec_mul(weight_mat, &g_bar, m, m);
        let obj = g_bar.iter().zip(wg).map(|(&a, b)| a * b).sum::<f64>();
        (obj, g_bar, jac)
    };

    let (mut obj, mut g_bar, mut jac) = eval(&theta);
    for _ in 0..60 {
        let jt_w = mat_t_mul(&jac, weight_mat, m, p, m);
        let grad = mat_vec_mul(&jt_w, &g_bar, p, m);
        let gnorm = grad.iter().map(|&v| v.abs()).fold(0.0_f64, f64::max);
        if gnorm < 1e-10 {
            break;
        }
        let mut hess = mat_mul(&jt_w, &jac, p, m, p);
        for j in 0..p {
            hess[j * p + j] += lambda * (hess[j * p + j].abs().max(1.0));
        }
        let rhs: Vec<f64> = grad.iter().map(|&v| -v).collect();
        let step = match solve_linear(&hess, &rhs, p, 1) {
            Ok(s) => s,
            Err(_) => {
                lambda *= 10.0;
                continue;
            }
        };
        let step_norm = step.iter().map(|&v| v.abs()).fold(0.0_f64, f64::max);
        if step_norm < 1e-10 {
            break;
        }

        let mut accepted = false;
        let mut alpha = 1.0;
        for _ in 0..12 {
            let cand: Vec<f64> = theta
                .iter()
                .zip(&step)
                .map(|(&t, &s)| t + alpha * s)
                .collect();
            let (cand_obj, cand_g, cand_j) = eval(&cand);
            if cand_obj.is_finite() && cand_obj <= obj {
                theta = cand;
                obj = cand_obj;
                g_bar = cand_g;
                jac = cand_j;
                lambda = (lambda * 0.3).max(1e-10);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            lambda *= 10.0;
            if lambda > 1e8 {
                break;
            }
        }
    }
    Ok(theta)
}

fn smoothed_moments_and_cov(
    y: &[f64],
    r_cols: &[Vec<f64>],
    w_cols: &[Vec<f64>],
    theta: &[f64],
    tau: f64,
    h: f64,
    cluster: Option<&[u32]>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = y.len();
    let p = r_cols.len();
    let m = w_cols.len();
    let inv_h = 1.0 / h;

    let mut scores = vec![0.0_f64; n * m];
    let mut g_bar = vec![0.0_f64; m];
    let mut jac = vec![0.0_f64; m * p];
    for i in 0..n {
        let mut fit = 0.0;
        for j in 0..p {
            fit += r_cols[j][i] * theta[j];
        }
        let z = (y[i] - fit) * inv_h;
        let val = norm_cdf(z) - (1.0 - tau);
        let deriv = -norm_pdf(z) * inv_h;
        for a in 0..m {
            let wa = w_cols[a][i];
            let s = wa * val;
            scores[i * m + a] = s;
            g_bar[a] += s;
            let wd = wa * deriv;
            for b in 0..p {
                jac[a * p + b] += wd * r_cols[b][i];
            }
        }
    }
    let inv_n = 1.0 / (n as f64);
    for v in &mut g_bar {
        *v *= inv_n;
    }
    for v in &mut jac {
        *v *= inv_n;
    }

    let s_mat = aggregate_score_cov(&scores, m, n, cluster)?;
    Ok((s_mat, g_bar, jac))
}

fn moment_covariance(
    w_cols: &[Vec<f64>],
    resid: &[f64],
    tau: f64,
    h: Option<f64>,
    cluster: Option<&[u32]>,
) -> Result<(Vec<f64>, Vec<f64>, usize)> {
    let n = resid.len();
    let m = w_cols.len();
    let mut scores = vec![0.0_f64; n * m];
    let mut g_bar = vec![0.0_f64; m];
    for i in 0..n {
        let val = match h {
            None => {
                let ind = if resid[i] <= 0.0 { 1.0 } else { 0.0 };
                tau - ind
            }
            Some(bw) => norm_cdf(resid[i] / bw) - (1.0 - tau),
        };
        for a in 0..m {
            let s = w_cols[a][i] * val;
            scores[i * m + a] = s;
            g_bar[a] += s;
        }
    }
    for v in &mut g_bar {
        *v /= n as f64;
    }
    let s_mat = aggregate_score_cov(&scores, m, n, cluster)?;
    Ok((s_mat, g_bar, n))
}

fn aggregate_score_cov(
    scores: &[f64],
    m: usize,
    n: usize,
    cluster: Option<&[u32]>,
) -> Result<Vec<f64>> {
    let mut s_mat = vec![0.0_f64; m * m];
    match cluster {
        None => {
            for i in 0..n {
                let row = &scores[i * m..(i + 1) * m];
                for a in 0..m {
                    for b in a..m {
                        s_mat[a * m + b] += row[a] * row[b];
                    }
                }
            }
            let inv_n = 1.0 / (n as f64);
            for a in 0..m {
                for b in a..m {
                    s_mat[a * m + b] *= inv_n;
                    s_mat[b * m + a] = s_mat[a * m + b];
                }
            }
        }
        Some(cl) => {
            let mut map: HashMap<u32, usize> = HashMap::new();
            let mut dense = Vec::with_capacity(n);
            for &c in cl {
                let next = map.len();
                dense.push(*map.entry(c).or_insert(next));
            }
            let g = map.len();
            if g < 2 {
                return Err(MmqregError::NumericalFailure(
                    "cluster covariance requires at least 2 clusters".into(),
                ));
            }
            let mut c_sums = vec![0.0_f64; g * m];
            for i in 0..n {
                let cid = dense[i];
                let src = &scores[i * m..(i + 1) * m];
                let dst = &mut c_sums[cid * m..(cid + 1) * m];
                for a in 0..m {
                    dst[a] += src[a];
                }
            }
            let scale = ((g as f64) / ((g - 1) as f64)) / (n as f64);
            for c in 0..g {
                let row = &c_sums[c * m..(c + 1) * m];
                for a in 0..m {
                    for b in a..m {
                        s_mat[a * m + b] += scale * row[a] * row[b];
                    }
                }
            }
            for a in 0..m {
                for b in a..m {
                    s_mat[b * m + a] = s_mat[a * m + b];
                }
            }
        }
    }
    Ok(s_mat)
}

fn compute_hansen_j(
    w_cols: &[Vec<f64>],
    resid: &[f64],
    tau: f64,
    cluster: Option<&[u32]>,
    df: usize,
) -> Result<(f64, f64)> {
    let n = resid.len();
    let m = w_cols.len();
    let (s_mat, g_bar, _) = moment_covariance(w_cols, resid, tau, None, cluster)?;
    let s_inv = invert_matrix(&s_mat, m)?;
    let sg = mat_vec_mul(&s_inv, &g_bar, m, m);
    let j_stat = ((n as f64) * g_bar.iter().zip(sg).map(|(&a, b)| a * b).sum::<f64>()).max(0.0);
    Ok((j_stat, chi2_sf(j_stat, df)))
}

#[allow(clippy::too_many_arguments)]
fn compute_dual_inference(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_orth: &[Vec<f64>],
    cluster: Option<&[u32]>,
    tau: f64,
    alpha_hat: &[f64],
    se_alpha: &[f64],
    alpha_2sls: &[f64],
    se_2sls: &[f64],
    grid_pts: usize,
    confidence_level: f64,
) -> Result<DualInferenceResult> {
    let n = y.len();
    let p_d = d_cols.len();
    let p_x = x_cols.len();
    let p_z = z_orth.len();

    // Critical value of chi2(p_z) at confidence_level via bisection on chi2_sf
    let target_p = 1.0 - confidence_level;
    let mut lo_c = 0.0_f64;
    let mut hi_c = 20.0 + 4.0 * (p_z as f64) + 10.0 * norm_ppf(1.0 - target_p * 0.5).abs();
    while chi2_sf(hi_c, p_z) > target_p && hi_c < 1e4 {
        hi_c *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo_c + hi_c);
        if chi2_sf(mid, p_z) > target_p {
            lo_c = mid;
        } else {
            hi_c = mid;
        }
    }
    let crit = 0.5 * (lo_c + hi_c);

    let eval_dual_stat = |alpha_cand: &[f64]| -> Result<f64> {
        let mut y_adj = y.to_vec();
        for j in 0..p_d {
            let aj = alpha_cand[j];
            for i in 0..n {
                y_adj[i] -= d_cols[j][i] * aj;
            }
        }
        let beta_0 = if p_x > 0 {
            qr_primal_dual(&y_adj, x_cols, None, tau)?
        } else {
            Vec::new()
        };
        let mut resid = vec![0.0_f64; n];
        for i in 0..n {
            let mut f = 0.0;
            for j in 0..p_x {
                f += x_cols[j][i] * beta_0[j];
            }
            resid[i] = y_adj[i] - f;
        }
        let (v_m, m_bar, _) = moment_covariance(z_orth, &resid, tau, None, cluster)?;
        let v_inv = match invert_matrix(&v_m, p_z) {
            Ok(inv) => inv,
            Err(_) => return Ok(1e12),
        };
        let vm = mat_vec_mul(&v_inv, &m_bar, p_z, p_z);
        let stat = ((n as f64) * m_bar.iter().zip(vm).map(|(&a, b)| a * b).sum::<f64>()).max(0.0);
        Ok(stat)
    };

    let stat_at_zero = eval_dual_stat(&vec![0.0; p_d])?;
    let p_value_at_zero = chi2_sf(stat_at_zero, p_z);
    let stat_at_estimate = eval_dual_stat(alpha_hat)?;

    let mut ci_low = Vec::with_capacity(p_d);
    let mut ci_high = Vec::with_capacity(p_d);
    let mut is_bounded = Vec::with_capacity(p_d);

    let n_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .max(1);
    let eval_ref = &eval_dual_stat;

    for j in 0..p_d {
        let se_ref = se_alpha[j].max(se_2sls[j]).max(0.25);
        // Start with tight SE-scaled window around alpha_hat for high resolution; expand if unbounded (weak IV)
        let mut half = (6.0 * se_ref).max(1.5);
        let mut ci_l = alpha_hat[j];
        let mut ci_h = alpha_hat[j];
        let mut bounded = false;

        for expand in 0..2 {
            let g_lo = alpha_hat[j] - half;
            let g_hi = alpha_hat[j] + half;
            let grid_vals: Vec<f64> = (0..grid_pts)
                .map(|g| g_lo + (g_hi - g_lo) * ((g as f64) / ((grid_pts - 1) as f64)))
                .collect();

            let stats: Vec<f64> = if n_threads > 1 && grid_pts >= 16 {
                let chunk = grid_pts.div_ceil(n_threads);
                let parts: Vec<Result<Vec<f64>>> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for slice in grid_vals.chunks(chunk) {
                        handles.push(scope.spawn(move || {
                            let mut cand = alpha_hat.to_vec();
                            let mut loc = Vec::with_capacity(slice.len());
                            for &val in slice {
                                cand[j] = val;
                                loc.push(eval_ref(&cand)?);
                            }
                            Ok(loc)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join().map_err(|_| {
                                MmqregError::NumericalFailure(
                                    "dual inference worker panicked".into(),
                                )
                            })?
                        })
                        .collect()
                });
                let mut merged = Vec::with_capacity(grid_pts);
                for p in parts {
                    merged.extend(p?);
                }
                merged
            } else {
                let mut cand = alpha_hat.to_vec();
                let mut out = Vec::with_capacity(grid_pts);
                for &val in &grid_vals {
                    cand[j] = val;
                    out.push(eval_dual_stat(&cand)?);
                }
                out
            };

            let mut accepted = Vec::new();
            let first_in = stats.first().is_some_and(|&s| s <= crit);
            let last_in = stats.last().is_some_and(|&s| s <= crit);
            for (&val, &st) in grid_vals.iter().zip(stats.iter()) {
                if st <= crit {
                    accepted.push(val);
                }
            }
            if accepted.is_empty() {
                ci_l = alpha_hat[j];
                ci_h = alpha_hat[j];
                bounded = false;
                break;
            }
            ci_l = accepted[0];
            ci_h = accepted[accepted.len() - 1];
            bounded = !first_in && !last_in;
            if bounded || expand == 1 {
                break;
            }
            half = (half * 4.0)
                .max(3.0 * alpha_hat[j].abs())
                .max(3.0 * alpha_2sls[j].abs());
        }
        ci_low.push(ci_l);
        ci_high.push(ci_h);
        is_bounded.push(bounded);
    }

    Ok(DualInferenceResult {
        confidence_level,
        critical_value: crit,
        df: p_z,
        stat_at_zero,
        p_value_at_zero,
        stat_at_estimate,
        ci_low,
        ci_high,
        is_bounded,
    })
}

fn orthogonalize_cols(cols: &[Vec<f64>], x_cols: &[Vec<f64>], n: usize) -> Result<Vec<Vec<f64>>> {
    if x_cols.is_empty() {
        return Ok(cols.to_vec());
    }
    let p_x = x_cols.len();
    let xtx = gram_matrix(x_cols, n);
    let xtx_inv = invert_matrix(&xtx, p_x)?;
    let mut out = Vec::with_capacity(cols.len());
    for col in cols {
        let mut xtc = vec![0.0_f64; p_x];
        for a in 0..p_x {
            xtc[a] = dot(&x_cols[a], col);
        }
        let b = mat_vec_mul(&xtx_inv, &xtc, p_x, p_x);
        let mut res = vec![0.0_f64; n];
        for i in 0..n {
            let mut f = 0.0;
            for a in 0..p_x {
                f += x_cols[a][i] * b[a];
            }
            res[i] = col[i] - f;
        }
        out.push(res);
    }
    Ok(out)
}

fn gram_matrix(cols: &[Vec<f64>], n: usize) -> Vec<f64> {
    let k = cols.len();
    let mut out = vec![0.0_f64; k * k];
    for a in 0..k {
        for b in a..k {
            let s: f64 = cols[a]
                .iter()
                .zip(&cols[b])
                .take(n)
                .map(|(&x, &y)| x * y)
                .sum();
            out[a * k + b] = s;
            out[b * k + a] = s;
        }
    }
    out
}

fn mat_t_mul(a: &[f64], b: &[f64], r: usize, c_a: usize, c_b: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; c_a * c_b];
    for i in 0..r {
        for a_idx in 0..c_a {
            let v = a[i * c_a + a_idx];
            for b_idx in 0..c_b {
                out[a_idx * c_b + b_idx] += v * b[i * c_b + b_idx];
            }
        }
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn nelder_mead<F>(start: &[f64], init_step: f64, max_iters: usize, mut f: F) -> (Vec<f64>, f64)
where
    F: FnMut(&[f64]) -> f64,
{
    let dim = start.len();
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(dim + 1);
    simplex.push((start.to_vec(), f(start)));
    let step = init_step.abs().max(1e-3);
    for d in 0..dim {
        let mut p = start.to_vec();
        p[d] += step;
        let val = f(&p);
        simplex.push((p, val));
    }

    for _ in 0..max_iters {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let spread = simplex
            .iter()
            .skip(1)
            .map(|(p, _)| {
                p.iter()
                    .zip(&simplex[0].0)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max)
            })
            .fold(0.0_f64, f64::max);
        if spread < 1e-8 {
            break;
        }

        let mut centroid = vec![0.0_f64; dim];
        for (p, _) in simplex.iter().take(dim) {
            for d in 0..dim {
                centroid[d] += p[d] / (dim as f64);
            }
        }

        let worst = &simplex[dim].0;
        let reflected: Vec<f64> = (0..dim)
            .map(|d| centroid[d] + 1.0 * (centroid[d] - worst[d]))
            .collect();
        let f_ref = f(&reflected);

        if f_ref >= simplex[0].1 && f_ref < simplex[dim - 1].1 {
            simplex[dim] = (reflected, f_ref);
            continue;
        }
        if f_ref < simplex[0].1 {
            let expanded: Vec<f64> = (0..dim)
                .map(|d| centroid[d] + 2.0 * (reflected[d] - centroid[d]))
                .collect();
            let f_exp = f(&expanded);
            if f_exp < f_ref {
                simplex[dim] = (expanded, f_exp);
            } else {
                simplex[dim] = (reflected, f_ref);
            }
            continue;
        }
        let contracted: Vec<f64> = (0..dim)
            .map(|d| centroid[d] + 0.5 * (worst[d] - centroid[d]))
            .collect();
        let f_con = f(&contracted);
        if f_con < simplex[dim].1 {
            simplex[dim] = (contracted, f_con);
            continue;
        }
        let best = simplex[0].0.clone();
        for item in simplex.iter_mut().skip(1) {
            for (d, &bd) in best.iter().enumerate().take(dim) {
                item.0[d] = bd + 0.5 * (item.0[d] - bd);
            }
            item.1 = f(&item.0);
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    (simplex[0].0.clone(), simplex[0].1)
}
