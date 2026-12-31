//! Powell (2022) Nonadditive Fixed-Effects Panel Quantile Treatment Effects (`qregpd`)
//! via smoothed GMM and adaptive parallel multi-chain MCMC (`std::thread::scope`).

use std::collections::HashMap;

use crate::error::{MmqregError, Result};
use crate::linalg::{
    chi2_sf, cholesky_lower, invert_matrix, mat_mul, mat_vec_mul, norm_cdf, norm_pdf, sandwich,
    silverman_bandwidth, solve_linear, two_sided_normal_p,
};

/// Optimization / inference solver for `qregpd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QregpdSolver {
    /// Adaptive parallel multi-chain MCMC on exact non-smoothed Powell (2022) GMM objective.
    Mcmc,
    /// Kaplan-Sun / Powell smoothed 2-step GMM via Levenberg-Marquardt.
    SmoothedGmm,
    /// Run smoothed GMM for warm start + covariance, followed by parallel multi-chain MCMC.
    Both,
}

impl QregpdSolver {
    /// Parse solver option (`mcmc`, `smoothed`, `both`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mcmc" | "ch" => Ok(Self::Mcmc),
            "smoothed" | "gmm" => Ok(Self::SmoothedGmm),
            "both" | "hybrid" => Ok(Self::Both),
            other => Err(MmqregError::InvalidParameter(format!(
                "unknown qregpd solver '{other}'"
            ))),
        }
    }
}

/// Configuration for Powell (2022) `qregpd`.
#[derive(Debug, Clone)]
pub struct QregpdConfig {
    /// Quantile `tau` in `(0, 1)`.
    pub tau: f64,
    /// Solver mode.
    pub solver: QregpdSolver,
    /// Whether to include a common intercept (pins down global quantile level).
    pub add_intercept: bool,
    /// Number of parallel MCMC chains.
    pub n_chains: usize,
    /// Burn-in iterations per chain.
    pub burn_in: usize,
    /// Retained posterior draws per chain.
    pub draws_per_chain: usize,
    /// Optional panel-cluster bootstrap replications (`0` disables bootstrap).
    pub boot_reps: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for QregpdConfig {
    fn default() -> Self {
        Self {
            tau: 0.5,
            solver: QregpdSolver::Both,
            add_intercept: true,
            n_chains: 4,
            burn_in: 400,
            draws_per_chain: 1200,
            boot_reps: 0,
            seed: 42,
        }
    }
}

/// Full estimation result from Powell (2022) `qregpd`.
#[derive(Debug, Clone)]
pub struct QregpdResult {
    /// Target quantile `tau`.
    pub tau: f64,
    /// Solver mode used.
    pub solver: QregpdSolver,
    /// Total panel observations.
    pub n_obs: usize,
    /// Number of panel units.
    pub n_units: usize,
    /// Number of treatment variables `p_d`.
    pub p_d: usize,
    /// Number of exogenous controls `p_x`.
    pub p_x: usize,
    /// Total parameters `P = p_d + p_x + (1 if intercept)`.
    pub p_tot: usize,
    /// Primary point estimates `theta` (MCMC posterior mean when MCMC ran, else smoothed GMM).
    pub theta: Vec<f64>,
    /// Primary standard errors (panel-cluster sandwich / posterior SD).
    pub se: Vec<f64>,
    /// Z statistics `theta / se`.
    pub z_stat: Vec<f64>,
    /// Two-sided p-values.
    pub p_value: Vec<f64>,
    /// Smoothed GMM point estimates.
    pub theta_smoothed: Vec<f64>,
    /// Smoothed GMM panel-cluster sandwich SEs.
    pub se_smoothed: Vec<f64>,
    /// MCMC posterior mean (if MCMC ran).
    pub mcmc_mean: Option<Vec<f64>>,
    /// MCMC posterior median (if MCMC ran).
    pub mcmc_median: Option<Vec<f64>>,
    /// MCMC posterior SD (if MCMC ran).
    pub mcmc_sd: Option<Vec<f64>>,
    /// Mean Metropolis-Hastings acceptance rate across chains.
    pub mcmc_accept_rate: Option<f64>,
    /// Max Gelman-Rubin R-hat across parameters (when `n_chains >= 2`).
    pub mcmc_rhat_max: Option<f64>,
    /// Minimum Effective Sample Size (ESS) across parameters (when MCMC ran).
    pub mcmc_ess_min: Option<f64>,
    /// Optional panel-cluster bootstrap SEs.
    pub boot_se: Option<Vec<f64>>,
    /// Hansen J overidentification statistic (when `m_mom > p_tot`).
    pub hansen_j: f64,
    /// Hansen J p-value.
    pub hansen_j_p: f64,
    /// Smoothing bandwidth used for GMM / Jacobian.
    pub bandwidth: f64,
}

/// Fit Powell (2022) `qregpd` across multiple quantiles `taus`.
pub fn fit_qregpd_multi(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    panel_id: &[u32],
    taus: &[f64],
    base_cfg: &QregpdConfig,
) -> Result<Vec<QregpdResult>> {
    if taus.is_empty() {
        return Err(MmqregError::InvalidParameter(
            "must provide at least one quantile tau".into(),
        ));
    }
    let mut out = Vec::with_capacity(taus.len());
    for &tau in taus {
        let mut cfg = base_cfg.clone();
        cfg.tau = tau;
        out.push(fit_qregpd(y, d_cols, x_cols, z_cols, panel_id, &cfg)?);
    }
    Ok(out)
}

/// Fit Powell (2022) nonadditive fixed-effects panel quantile treatment effects (`qregpd`).
pub fn fit_qregpd(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    panel_id: &[u32],
    cfg: &QregpdConfig,
) -> Result<QregpdResult> {
    let n = y.len();
    if n < 4 {
        return Err(MmqregError::InvalidInput(
            "need at least 4 observations for qregpd".into(),
        ));
    }
    if !cfg.tau.is_finite() || cfg.tau <= 0.0 || cfg.tau >= 1.0 {
        return Err(MmqregError::InvalidParameter(format!(
            "tau={} must lie in (0, 1)",
            cfg.tau
        )));
    }
    if d_cols.is_empty() {
        return Err(MmqregError::InvalidInput(
            "must provide at least 1 treatment column".into(),
        ));
    }
    if panel_id.len() != n {
        return Err(MmqregError::InvalidInput(format!(
            "panel_id length {} != {n}",
            panel_id.len()
        )));
    }
    for (i, &v) in y.iter().enumerate() {
        if !v.is_finite() {
            return Err(MmqregError::NonFiniteData(format!("non-finite y[{i}]")));
        }
    }
    for (lbl, cols) in [("d", d_cols), ("x", x_cols), ("z", z_cols)] {
        for (j, c) in cols.iter().enumerate() {
            if c.len() != n {
                return Err(MmqregError::InvalidInput(format!(
                    "{lbl}[{j}] length {} != {n}",
                    c.len()
                )));
            }
            for (i, &v) in c.iter().enumerate() {
                if !v.is_finite() {
                    return Err(MmqregError::NonFiniteData(format!(
                        "non-finite {lbl}[{j}][{i}]"
                    )));
                }
            }
        }
    }

    // If no excluded instruments provided, use treatments themselves as instruments
    let eff_z: Vec<Vec<f64>> = if z_cols.is_empty() {
        d_cols.to_vec()
    } else {
        if z_cols.len() < d_cols.len() {
            return Err(MmqregError::InvalidInput(format!(
                "underidentified: {} instruments < {} treatments",
                z_cols.len(),
                d_cols.len()
            )));
        }
        z_cols.to_vec()
    };

    // Group observations by panel unit
    let mut unit_map: HashMap<u32, usize> = HashMap::new();
    let mut unit_rows: Vec<Vec<usize>> = Vec::new();
    for (i, &pid) in panel_id.iter().enumerate() {
        let uid = match unit_map.get(&pid) {
            Some(&id) => id,
            None => {
                let id = unit_rows.len();
                unit_map.insert(pid, id);
                unit_rows.push(Vec::new());
                id
            }
        };
        unit_rows[uid].push(i);
    }
    let n_units = unit_rows.len();
    if n_units < 2 {
        return Err(MmqregError::InvalidInput(
            "qregpd requires at least 2 panel units".into(),
        ));
    }

    let p_d = d_cols.len();
    let p_x = x_cols.len();
    let mut r_cols = d_cols.to_vec();
    r_cols.extend(x_cols.iter().cloned());
    if cfg.add_intercept {
        r_cols.push(vec![1.0; n]);
    }
    let p_tot = r_cols.len();

    // Within-unit instruments: w_cols = [eff_z, x_cols]
    let mut w_raw = eff_z;
    w_raw.extend(x_cols.iter().cloned());
    let m_within = w_raw.len();
    let m_mom = m_within + usize::from(cfg.add_intercept);

    let mut w_dot: Vec<Vec<f64>> = vec![vec![0.0_f64; n]; m_within];
    for rows in &unit_rows {
        let t_cnt = rows.len() as f64;
        for m in 0..m_within {
            let mean: f64 = rows.iter().map(|&i| w_raw[m][i]).sum::<f64>() / t_cnt;
            for &i in rows {
                w_dot[m][i] = w_raw[m][i] - mean;
            }
        }
    }

    let panel_data = PanelPrepared {
        y,
        r_cols: &r_cols,
        w_dot: &w_dot,
        unit_rows: &unit_rows,
        n_obs: n,
        n_units,
        p_tot,
        m_within,
        m_mom,
        add_intercept: cfg.add_intercept,
        tau: cfg.tau,
    };

    // Initial pooled OLS / 2SLS-like warm start
    let theta_init = initial_panel_guess(&panel_data)?;
    let init_resid = compute_residuals(&panel_data, &theta_init);
    let mut sorted_r = init_resid.clone();
    sorted_r.sort_by(|a, b| a.total_cmp(b));
    let bw0 = silverman_bandwidth(&init_resid, &sorted_r, None)?;
    let h_final = (bw0 * (n as f64).powf(0.2 - 1.0 / 3.0)).max(bw0 * 0.25);

    // Run smoothed 2-step GMM (used either as final estimator or MCMC warm-start + weighting)
    let (theta_smoothed, se_smoothed, omega_inv, hansen_j, hansen_j_p) =
        run_smoothed_gmm(&panel_data, &theta_init, bw0, h_final)?;

    let (theta, se, mcmc_mean, mcmc_median, mcmc_sd, mcmc_accept_rate, mcmc_rhat_max, mcmc_ess_min) =
        match cfg.solver {
            QregpdSolver::SmoothedGmm => (
                theta_smoothed.clone(),
                se_smoothed.clone(),
                None,
                None,
                None,
                None,
                None,
                None,
            ),
            QregpdSolver::Mcmc | QregpdSolver::Both => {
                let mcmc = run_parallel_mcmc(
                    &panel_data,
                    &theta_smoothed,
                    &se_smoothed,
                    &omega_inv,
                    cfg.n_chains.max(1),
                    cfg.burn_in.max(50),
                    cfg.draws_per_chain.max(100),
                    cfg.seed,
                )?;
                let primary_theta = mcmc.mean.clone();
                let primary_se = mcmc.sd.clone();
                (
                    primary_theta,
                    primary_se,
                    Some(mcmc.mean),
                    Some(mcmc.median),
                    Some(mcmc.sd),
                    Some(mcmc.accept_rate),
                    Some(mcmc.rhat_max),
                    Some(mcmc.ess_min),
                )
            }
        };

    let boot_se = if cfg.boot_reps > 0 {
        Some(run_panel_bootstrap(
            &panel_data,
            &theta_smoothed,
            h_final,
            cfg.boot_reps,
            cfg.seed.wrapping_add(9973),
        )?)
    } else {
        None
    };

    let mut z_stat = Vec::with_capacity(p_tot);
    let mut p_value = Vec::with_capacity(p_tot);
    for j in 0..p_tot {
        let s = se[j];
        let z = if s > 0.0 { theta[j] / s } else { 0.0 };
        z_stat.push(z);
        p_value.push(two_sided_normal_p(z));
    }

    Ok(QregpdResult {
        tau: cfg.tau,
        solver: cfg.solver,
        n_obs: n,
        n_units,
        p_d,
        p_x,
        p_tot,
        theta,
        se,
        z_stat,
        p_value,
        theta_smoothed,
        se_smoothed,
        mcmc_mean,
        mcmc_median,
        mcmc_sd,
        mcmc_accept_rate,
        mcmc_rhat_max,
        mcmc_ess_min,
        boot_se,
        hansen_j,
        hansen_j_p,
        bandwidth: h_final,
    })
}

struct PanelPrepared<'a> {
    y: &'a [f64],
    r_cols: &'a [Vec<f64>],
    w_dot: &'a [Vec<f64>],
    unit_rows: &'a [Vec<usize>],
    n_obs: usize,
    n_units: usize,
    p_tot: usize,
    m_within: usize,
    m_mom: usize,
    add_intercept: bool,
    tau: f64,
}

fn compute_residuals(p: &PanelPrepared<'_>, theta: &[f64]) -> Vec<f64> {
    let mut res = vec![0.0_f64; p.n_obs];
    for (i, ri) in res.iter_mut().enumerate().take(p.n_obs) {
        let mut fit = 0.0;
        for (j, &tj) in theta.iter().enumerate().take(p.p_tot) {
            fit += p.r_cols[j][i] * tj;
        }
        *ri = p.y[i] - fit;
    }
    res
}

fn initial_panel_guess(p: &PanelPrepared<'_>) -> Result<Vec<f64>> {
    // Within-demeaned 2SLS/OLS guess for slopes + quantile intercept
    let mut r_dot = vec![vec![0.0_f64; p.n_obs]; p.p_tot];
    let mut y_dot = vec![0.0_f64; p.n_obs];
    let n_slopes = if p.add_intercept {
        p.p_tot - 1
    } else {
        p.p_tot
    };
    for rows in p.unit_rows {
        let t_cnt = rows.len() as f64;
        let ym = rows.iter().map(|&i| p.y[i]).sum::<f64>() / t_cnt;
        for &i in rows {
            y_dot[i] = p.y[i] - ym;
        }
        for (j, rd_j) in r_dot.iter_mut().enumerate().take(n_slopes) {
            let rm = rows.iter().map(|&i| p.r_cols[j][i]).sum::<f64>() / t_cnt;
            for &i in rows {
                rd_j[i] = p.r_cols[j][i] - rm;
            }
        }
    }

    let mut slopes = vec![0.0_f64; n_slopes];
    if n_slopes > 0 {
        // Use W_dot projection if m_within >= n_slopes
        let mut wtw = vec![0.0_f64; p.m_within * p.m_within];
        for a in 0..p.m_within {
            for b in a..p.m_within {
                let mut s = 0.0;
                for i in 0..p.n_obs {
                    s += p.w_dot[a][i] * p.w_dot[b][i];
                }
                wtw[a * p.m_within + b] = s;
                wtw[b * p.m_within + a] = s;
            }
        }
        let mut wtr = vec![0.0_f64; p.m_within * n_slopes];
        for a in 0..p.m_within {
            for (b, rd_b) in r_dot.iter().enumerate().take(n_slopes) {
                let s: f64 = p.w_dot[a]
                    .iter()
                    .zip(rd_b)
                    .take(p.n_obs)
                    .map(|(&w, &r)| w * r)
                    .sum();
                wtr[a * n_slopes + b] = s;
            }
        }
        let mut wty = vec![0.0_f64; p.m_within];
        for (a, wa) in wty.iter_mut().enumerate().take(p.m_within) {
            *wa = p.w_dot[a]
                .iter()
                .zip(y_dot.iter())
                .take(p.n_obs)
                .map(|(&w, &y)| w * y)
                .sum();
        }
        if let Ok(wtw_inv) = invert_matrix(&wtw, p.m_within) {
            let r_w_r_left = mat_mul(&wtw_inv, &wtr, p.m_within, p.m_within, n_slopes);
            let mut a_mat = vec![0.0_f64; n_slopes * n_slopes];
            let mut rhs = vec![0.0_f64; n_slopes];
            for j1 in 0..n_slopes {
                for a in 0..p.m_within {
                    rhs[j1] += r_w_r_left[a * n_slopes + j1] * wty[a];
                }
                for j2 in j1..n_slopes {
                    let mut s = 0.0;
                    for a in 0..p.m_within {
                        s += wtr[a * n_slopes + j1] * r_w_r_left[a * n_slopes + j2];
                    }
                    a_mat[j1 * n_slopes + j2] = s;
                    a_mat[j2 * n_slopes + j1] = s;
                }
            }
            if let Ok(sol) = solve_linear(&a_mat, &rhs, n_slopes, 1) {
                slopes = sol;
            }
        }
    }

    let mut theta = slopes;
    if p.add_intercept {
        let mut u = vec![0.0_f64; p.n_obs];
        for (i, ui) in u.iter_mut().enumerate().take(p.n_obs) {
            let mut f = 0.0;
            for (j, &tj) in theta.iter().enumerate().take(n_slopes) {
                f += p.r_cols[j][i] * tj;
            }
            *ui = p.y[i] - f;
        }
        u.sort_by(|a, b| a.total_cmp(b));
        let qt = crate::linalg::type7_quantile_sorted(&u, p.tau);
        theta.push(qt);
    }
    Ok(theta)
}

/// Zero-allocation exact moment average evaluation for MCMC inner loop.
fn eval_exact_moments_gbar_into(p: &PanelPrepared<'_>, theta: &[f64], g_bar: &mut [f64]) {
    g_bar.fill(0.0);
    let pt = p.p_tot;
    let m_w = p.m_within;
    let add_int = p.add_intercept;
    let tau = p.tau;
    for i in 0..p.n_obs {
        let mut fit = 0.0;
        for (j, &tj) in theta.iter().enumerate().take(pt) {
            fit += p.r_cols[j][i] * tj;
        }
        let ind = if p.y[i] <= fit { 1.0 } else { 0.0 };
        if ind != 0.0 {
            for a in 0..m_w {
                g_bar[a] += p.w_dot[a][i];
            }
        }
        if add_int {
            g_bar[m_w] += ind - tau;
        }
    }
    let inv_u = 1.0 / (p.n_units as f64);
    for v in g_bar.iter_mut() {
        *v *= inv_u;
    }
}

fn eval_smoothed_moments(
    p: &PanelPrepared<'_>,
    theta: &[f64],
    h: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let m = p.m_mom;
    let pt = p.p_tot;
    let inv_h = 1.0 / h;
    let mut g_bar = vec![0.0_f64; m];
    let mut jac = vec![0.0_f64; m * pt];
    let mut unit_g = vec![0.0_f64; p.n_units * m];

    for (cid, rows) in p.unit_rows.iter().enumerate() {
        let ug = &mut unit_g[cid * m..(cid + 1) * m];
        for &i in rows {
            let mut fit = 0.0;
            for (j, &tj) in theta.iter().enumerate().take(pt) {
                fit += p.r_cols[j][i] * tj;
            }
            let z = (fit - p.y[i]) * inv_h;
            let s_ind = norm_cdf(z);
            let d_ind = norm_pdf(z) * inv_h;

            for a in 0..p.m_within {
                let wa = p.w_dot[a][i];
                ug[a] += wa * s_ind;
                let wd = wa * d_ind;
                for b in 0..pt {
                    jac[a * pt + b] += wd * p.r_cols[b][i];
                }
            }
            if p.add_intercept {
                ug[p.m_within] += s_ind - p.tau;
                for b in 0..pt {
                    jac[p.m_within * pt + b] += d_ind * p.r_cols[b][i];
                }
            }
        }
        for a in 0..m {
            g_bar[a] += ug[a];
        }
    }
    let inv_u = 1.0 / (p.n_units as f64);
    for v in &mut g_bar {
        *v *= inv_u;
    }
    for v in &mut jac {
        *v *= inv_u;
    }
    (g_bar, jac, unit_g)
}

fn moment_outer_cov(unit_g: &[f64], n_units: usize, m: usize) -> Vec<f64> {
    let mut s = vec![0.0_f64; m * m];
    let inv_u = 1.0 / (n_units as f64);
    for c in 0..n_units {
        let row = &unit_g[c * m..(c + 1) * m];
        for a in 0..m {
            for b in a..m {
                s[a * m + b] += inv_u * row[a] * row[b];
            }
        }
    }
    for a in 0..m {
        for b in a..m {
            s[b * m + a] = s[a * m + b];
        }
    }
    s
}

type SmoothedGmmOut = (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64);

fn run_smoothed_gmm(
    p: &PanelPrepared<'_>,
    init: &[f64],
    bw0: f64,
    h_final: f64,
) -> Result<SmoothedGmmOut> {
    let m = p.m_mom;
    let pt = p.p_tot;
    let mut eye = vec![0.0_f64; m * m];
    for i in 0..m {
        eye[i * m + i] = 1.0;
    }
    let (_, _, ug0) = eval_smoothed_moments(p, init, bw0);
    let s0 = moment_outer_cov(&ug0, p.n_units, m);
    let w1 = safe_invert_psd(&s0, m, &eye);

    let h_mid = (bw0 * h_final).sqrt();
    let mut theta = solve_panel_gmm_lm(p, init, &w1, h_mid)?;
    theta = solve_panel_gmm_lm(p, &theta, &w1, h_final)?;

    // Step 2 optimal weight matrix
    let (_, _, ug1) = eval_smoothed_moments(p, &theta, h_final);
    let s1 = moment_outer_cov(&ug1, p.n_units, m);
    let w2 = safe_invert_psd(&s1, m, &w1);
    if m > pt {
        theta = solve_panel_gmm_lm(p, &theta, &w2, h_final)?;
    }

    let (g_fin, jac, ug_fin) = eval_smoothed_moments(p, &theta, h_final);
    let s_fin = moment_outer_cov(&ug_fin, p.n_units, m);
    let w_eff = safe_invert_psd(&s_fin, m, &w2);

    // Sandwich VCE: (1 / N_units) * (J' W J)^{-1} (J' W S W J) (J' W J)^{-1}
    let jt_w = mat_t_mul(&jac, &w_eff, m, pt, m);
    let jt_w_j = mat_mul(&jt_w, &jac, pt, m, pt);
    let bread = safe_invert_psd(&jt_w_j, pt, &vec_eye(pt));
    let jt_w_s = mat_mul(&jt_w, &s_fin, pt, m, m);
    let w_j = mat_mul(&w_eff, &jac, m, m, pt);
    let middle = mat_mul(&jt_w_s, &w_j, pt, m, pt);
    let vcov = sandwich(&bread, &middle, pt);
    let se: Vec<f64> = (0..pt)
        .map(|j| (vcov[j * pt + j] / (p.n_units as f64)).max(1e-12).sqrt())
        .collect();

    let (hansen_j, hansen_j_p) = if m > pt {
        let wg = mat_vec_mul(&w_eff, &g_fin, m, m);
        let j_stat =
            ((p.n_units as f64) * g_fin.iter().zip(wg).map(|(&a, b)| a * b).sum::<f64>()).max(0.0);
        (j_stat, chi2_sf(j_stat, m - pt))
    } else {
        (0.0, 1.0)
    };

    Ok((theta, se, w_eff, hansen_j, hansen_j_p))
}

fn solve_panel_gmm_lm(
    p: &PanelPrepared<'_>,
    init: &[f64],
    weight_mat: &[f64],
    h: f64,
) -> Result<Vec<f64>> {
    let m = p.m_mom;
    let pt = p.p_tot;
    let mut theta = init.to_vec();
    let mut lambda = 1e-5_f64;

    let eval = |th: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let (g_bar, jac, _) = eval_smoothed_moments(p, th, h);
        let wg = mat_vec_mul(weight_mat, &g_bar, m, m);
        let obj = g_bar.iter().zip(wg).map(|(&a, b)| a * b).sum::<f64>();
        (obj, g_bar, jac)
    };

    let (mut obj, mut g_bar, mut jac) = eval(&theta);
    for _ in 0..55 {
        let jt_w = mat_t_mul(&jac, weight_mat, m, pt, m);
        let grad = mat_vec_mul(&jt_w, &g_bar, pt, m);
        let gnorm = grad.iter().map(|&v| v.abs()).fold(0.0_f64, f64::max);
        if gnorm < 1e-10 {
            break;
        }
        let mut hess = mat_mul(&jt_w, &jac, pt, m, pt);
        for j in 0..pt {
            hess[j * pt + j] += lambda * (hess[j * pt + j].abs().max(1.0));
        }
        let rhs: Vec<f64> = grad.iter().map(|&v| -v).collect();
        let step = match solve_linear(&hess, &rhs, pt, 1) {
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
        for _ in 0..10 {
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

struct McmcSummary {
    mean: Vec<f64>,
    median: Vec<f64>,
    sd: Vec<f64>,
    accept_rate: f64,
    rhat_max: f64,
    ess_min: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_parallel_mcmc(
    p: &PanelPrepared<'_>,
    center: &[f64],
    se_scale: &[f64],
    omega_inv: &[f64],
    n_chains: usize,
    burn_in: usize,
    draws_per_chain: usize,
    seed: u64,
) -> Result<McmcSummary> {
    let pt = p.p_tot;
    let m = p.m_mom;

    // Initial proposal covariance diagonal from smoothed SEs
    let mut init_cov = vec![0.0_f64; pt * pt];
    let step_scale = 2.38_f64 / (pt as f64).sqrt();
    for j in 0..pt {
        let s = se_scale[j].max(1e-3);
        init_cov[j * pt + j] = (step_scale * s) * (step_scale * s);
    }

    let log_post_buf = |th: &[f64], g_bar: &mut [f64]| -> f64 {
        eval_exact_moments_gbar_into(p, th, g_bar);
        let mut q = 0.0_f64;
        for a in 0..m {
            let ga = g_bar[a];
            let row = &omega_inv[a * m..(a + 1) * m];
            let mut s = 0.0;
            for b in 0..m {
                s += row[b] * g_bar[b];
            }
            q += ga * s;
        }
        -0.5 * (p.n_units as f64) * q
    };

    let init_cov_ref: &[f64] = &init_cov;
    let chain_results: Vec<(Vec<Vec<f64>>, f64)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_chains);
        for c_idx in 0..n_chains {
            let h = scope.spawn(move || {
                let mut rng =
                    Rng64::new(seed ^ ((c_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                let mut cur = center.to_vec();
                if c_idx > 0 {
                    for j in 0..pt {
                        cur[j] += 0.25 * se_scale[j].max(1e-3) * rng.normal();
                    }
                }
                // Pre-allocated thread-local scratch buffers (ZERO per-step heap allocations)
                let mut g_bar_buf = vec![0.0_f64; m];
                let mut z_norm = vec![0.0_f64; pt];
                let mut cand = vec![0.0_f64; pt];
                let mut delta = vec![0.0_f64; pt];

                let mut cur_lp = log_post_buf(&cur, &mut g_bar_buf);
                let mut prop_cov = init_cov_ref.to_vec();
                let mut prop_chol = cholesky_lower(&prop_cov, pt).unwrap_or_else(|_| vec_eye(pt));
                let mut log_scale = 0.0_f64;

                let mut w_mean = cur.clone();
                let mut w_m2 = vec![0.0_f64; pt * pt];
                let mut w_n = 1.0_f64;

                let total_steps = burn_in + draws_per_chain;
                let mut kept_draws: Vec<Vec<f64>> = Vec::with_capacity(draws_per_chain);
                let mut accepted_kept = 0usize;

                for step in 0..total_steps {
                    let s_mult = log_scale.exp();
                    for z in &mut z_norm {
                        *z = rng.normal();
                    }
                    for a in 0..pt {
                        let mut dz = 0.0;
                        let row = &prop_chol[a * pt..=a * pt + a];
                        for b in 0..=a {
                            dz += row[b] * z_norm[b];
                        }
                        cand[a] = cur[a] + s_mult * dz;
                    }
                    let cand_lp = log_post_buf(&cand, &mut g_bar_buf);
                    let log_acc = cand_lp - cur_lp;
                    let accept = log_acc >= 0.0 || rng.uniform() < log_acc.exp();
                    if accept {
                        cur.copy_from_slice(&cand);
                        cur_lp = cand_lp;
                        if step >= burn_in {
                            accepted_kept += 1;
                        }
                    }

                    if step < burn_in {
                        let rate = 1.0 / ((step + 1) as f64).powf(0.6);
                        let acc_ind = if accept { 1.0 } else { 0.0 };
                        log_scale = (log_scale + rate * (acc_ind - 0.234)).clamp(-6.0, 4.0);

                        w_n += 1.0;
                        for j in 0..pt {
                            delta[j] = cur[j] - w_mean[j];
                            w_mean[j] += delta[j] / w_n;
                        }
                        for a in 0..pt {
                            for b in 0..pt {
                                w_m2[a * pt + b] += delta[a] * (cur[b] - w_mean[b]);
                            }
                        }
                        if step > 20 && step % 25 == 0 {
                            let fac = (2.38 * 2.38) / (pt as f64);
                            for a in 0..pt {
                                for b in 0..pt {
                                    prop_cov[a * pt + b] = fac * (w_m2[a * pt + b] / (w_n - 1.0));
                                }
                                prop_cov[a * pt + a] += 1e-8;
                            }
                            if let Ok(ch) = cholesky_lower(&prop_cov, pt) {
                                prop_chol = ch;
                            }
                        }
                    } else {
                        kept_draws.push(cur.clone());
                    }
                }
                let acc_rate = (accepted_kept as f64) / (draws_per_chain as f64);
                (kept_draws, acc_rate)
            });
            handles.push(h);
        }
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    if chain_results.is_empty() {
        return Err(MmqregError::NumericalFailure("MCMC chains failed".into()));
    }

    let total_draws: usize = chain_results.iter().map(|(d, _)| d.len()).sum();
    let mut mean = vec![0.0_f64; pt];
    let mut accept_sum = 0.0_f64;
    for (draws, acc) in &chain_results {
        accept_sum += acc;
        for d in draws {
            for j in 0..pt {
                mean[j] += d[j];
            }
        }
    }
    for mj in &mut mean {
        *mj /= total_draws as f64;
    }

    let mut sd = vec![0.0_f64; pt];
    let mut median = vec![0.0_f64; pt];
    for j in 0..pt {
        let mut col = Vec::with_capacity(total_draws);
        let mut m2 = 0.0_f64;
        for (draws, _) in &chain_results {
            for d in draws {
                col.push(d[j]);
                let diff = d[j] - mean[j];
                m2 += diff * diff;
            }
        }
        col.sort_unstable_by(f64::total_cmp);
        median[j] = crate::linalg::type7_quantile_sorted(&col, 0.5);
        sd[j] = (m2 / ((total_draws.saturating_sub(1)).max(1) as f64)).sqrt();
    }

    // Gelman-Rubin R-hat and Effective Sample Size (initial positive sequence)
    let mut rhat_max = 1.0_f64;
    let mut ess_min = total_draws as f64;
    if draws_per_chain >= 4 {
        let m_c = chain_results.len() as f64;
        let n_d = draws_per_chain as f64;
        for j in 0..pt {
            let mut chain_means = Vec::with_capacity(chain_results.len());
            let mut w_var = 0.0_f64;
            for (draws, _) in &chain_results {
                let cm = draws.iter().map(|d| d[j]).sum::<f64>() / n_d;
                chain_means.push(cm);
                let cv = draws.iter().map(|d| (d[j] - cm) * (d[j] - cm)).sum::<f64>() / (n_d - 1.0);
                w_var += cv;
            }
            w_var /= m_c;
            if chain_results.len() >= 2 {
                let gm = chain_means.iter().sum::<f64>() / m_c;
                let b_var = n_d
                    * chain_means
                        .iter()
                        .map(|&cm| (cm - gm) * (cm - gm))
                        .sum::<f64>()
                    / (m_c - 1.0);
                let var_hat = ((n_d - 1.0) / n_d) * w_var + b_var / n_d;
                let rhat = if w_var > 1e-18 {
                    (var_hat / w_var).sqrt()
                } else {
                    1.0
                };
                if rhat > rhat_max {
                    rhat_max = rhat;
                }
            }
            // Compute average lag-k autocorrelation across chains for ESS
            let max_lag = (draws_per_chain / 4).min(50);
            let mut rho_sum = 0.0_f64;
            if w_var > 1e-18 {
                for lag in 1..=max_lag {
                    let mut ac_sum = 0.0_f64;
                    for (c_i, (draws, _)) in chain_results.iter().enumerate() {
                        let cm = chain_means[c_i];
                        let mut cov_k = 0.0_f64;
                        for t in lag..draws_per_chain {
                            cov_k += (draws[t][j] - cm) * (draws[t - lag][j] - cm);
                        }
                        ac_sum += (cov_k / ((draws_per_chain - lag) as f64)) / w_var;
                    }
                    let rho_k = ac_sum / m_c;
                    if rho_k <= 0.0 {
                        break;
                    }
                    rho_sum += rho_k;
                }
            }
            let ess_j = (total_draws as f64) / (1.0 + 2.0 * rho_sum);
            if ess_j < ess_min {
                ess_min = ess_j;
            }
        }
    }

    Ok(McmcSummary {
        mean,
        median,
        sd,
        accept_rate: accept_sum / (chain_results.len() as f64),
        rhat_max,
        ess_min,
    })
}

fn run_panel_bootstrap(
    p: &PanelPrepared<'_>,
    center: &[f64],
    h_final: f64,
    reps: usize,
    seed: u64,
) -> Result<Vec<f64>> {
    let pt = p.p_tot;
    let m = p.m_mom;
    let n_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(reps);

    let mut eye = vec![0.0_f64; m * m];
    for i in 0..m {
        eye[i * m + i] = 1.0;
    }

    let eye_ref: &[f64] = &eye;
    let chunk = reps.div_ceil(n_threads);
    let all_estimates: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t_idx in 0..n_threads {
            let start = t_idx * chunk;
            let end = ((t_idx + 1) * chunk).min(reps);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || {
                let mut out = Vec::with_capacity(end - start);
                for rep in start..end {
                    let mut rng =
                        Rng64::new(seed ^ ((rep as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
                    let mut weights = vec![0usize; p.n_units];
                    for _ in 0..p.n_units {
                        let pick = (rng.next_u64() as usize) % p.n_units;
                        weights[pick] += 1;
                    }
                    // Solve weighted smoothed GMM
                    let est = solve_boot_weighted(p, center, &weights, eye_ref, h_final);
                    out.push(est);
                }
                out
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

    if all_estimates.len() < 2 {
        return Err(MmqregError::NumericalFailure(
            "bootstrap produced fewer than 2 replications".into(),
        ));
    }
    let mut se = vec![0.0_f64; pt];
    let r_cnt = all_estimates.len() as f64;
    for j in 0..pt {
        let mean = all_estimates.iter().map(|v| v[j]).sum::<f64>() / r_cnt;
        let m2 = all_estimates
            .iter()
            .map(|v| (v[j] - mean) * (v[j] - mean))
            .sum::<f64>();
        se[j] = (m2 / (r_cnt - 1.0)).sqrt();
    }
    Ok(se)
}

fn solve_boot_weighted(
    p: &PanelPrepared<'_>,
    init: &[f64],
    unit_mult: &[usize],
    weight_mat: &[f64],
    h: f64,
) -> Vec<f64> {
    let m = p.m_mom;
    let pt = p.p_tot;
    let inv_h = 1.0 / h;
    let inv_u = 1.0 / (p.n_units as f64);
    let mut theta = init.to_vec();
    let mut lambda = 1e-4_f64;

    let eval = |th: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let mut g_bar = vec![0.0_f64; m];
        let mut jac = vec![0.0_f64; m * pt];
        for (cid, rows) in p.unit_rows.iter().enumerate() {
            let mult = unit_mult[cid] as f64;
            if mult == 0.0 {
                continue;
            }
            for &i in rows {
                let mut fit = 0.0;
                for (j, &tj) in th.iter().enumerate().take(pt) {
                    fit += p.r_cols[j][i] * tj;
                }
                let z = (fit - p.y[i]) * inv_h;
                let s_ind = norm_cdf(z);
                let d_ind = norm_pdf(z) * inv_h;
                for a in 0..p.m_within {
                    let wa = mult * p.w_dot[a][i];
                    g_bar[a] += wa * s_ind;
                    let wd = wa * d_ind;
                    for b in 0..pt {
                        jac[a * pt + b] += wd * p.r_cols[b][i];
                    }
                }
                if p.add_intercept {
                    g_bar[p.m_within] += mult * (s_ind - p.tau);
                    for b in 0..pt {
                        jac[p.m_within * pt + b] += mult * d_ind * p.r_cols[b][i];
                    }
                }
            }
        }
        for v in &mut g_bar {
            *v *= inv_u;
        }
        for v in &mut jac {
            *v *= inv_u;
        }
        let wg = mat_vec_mul(weight_mat, &g_bar, m, m);
        let obj = g_bar.iter().zip(wg).map(|(&a, b)| a * b).sum::<f64>();
        (obj, g_bar, jac)
    };

    let (mut obj, mut g_bar, mut jac) = eval(&theta);
    for _ in 0..25 {
        let jt_w = mat_t_mul(&jac, weight_mat, m, pt, m);
        let grad = mat_vec_mul(&jt_w, &g_bar, pt, m);
        let mut hess = mat_mul(&jt_w, &jac, pt, m, pt);
        for j in 0..pt {
            hess[j * pt + j] += lambda * (hess[j * pt + j].abs().max(1.0));
        }
        let rhs: Vec<f64> = grad.iter().map(|&v| -v).collect();
        let Ok(step) = solve_linear(&hess, &rhs, pt, 1) else {
            break;
        };
        let step_norm = step.iter().map(|&v| v.abs()).fold(0.0_f64, f64::max);
        if step_norm < 1e-8 {
            break;
        }
        let cand: Vec<f64> = theta.iter().zip(&step).map(|(&t, &s)| t + s).collect();
        let (co, cg, cj) = eval(&cand);
        if co.is_finite() && co <= obj {
            theta = cand;
            obj = co;
            g_bar = cg;
            jac = cj;
            lambda = (lambda * 0.5).max(1e-8);
        } else {
            lambda *= 5.0;
        }
    }
    theta
}

fn safe_invert_psd(mat: &[f64], m: usize, fallback: &[f64]) -> Vec<f64> {
    if let Ok(inv) = invert_matrix(mat, m) {
        return inv;
    }
    let mut reg = mat.to_vec();
    let mut max_d = 0.0_f64;
    for i in 0..m {
        max_d = max_d.max(reg[i * m + i].abs());
    }
    let ridge = (max_d * 1e-6).max(1e-6);
    for i in 0..m {
        reg[i * m + i] += ridge;
    }
    invert_matrix(&reg, m).unwrap_or_else(|_| fallback.to_vec())
}

fn vec_eye(n: usize) -> Vec<f64> {
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    v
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

struct Rng64 {
    state: u64,
    spare: Option<f64>,
}

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.clamp(1e-15, 1.0 - 1e-15)
    }

    fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.uniform();
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}
