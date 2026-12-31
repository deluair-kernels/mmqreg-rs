use mmqreg_core::{
    fit_ivqreg2, fit_mmqreg, fit_qregpd, parse_mmqreg_binary, run_bench_bin, BandwidthRule,
    IvqregMethod, KernelKind, QregpdConfig, QregpdSolver, VceKind,
};

struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0 - 1e-12)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

#[test]
fn test_mmqreg_hdfe_location_scale_and_cross_quantile_tests() {
    let mut rng = SplitMix(101);
    let n = 1200;
    let g1 = 40u32;
    let g2 = 20u32;

    let mut fe1 = Vec::with_capacity(n);
    let mut fe2 = Vec::with_capacity(n);
    let mut cl = Vec::with_capacity(n);
    let fe1_eff: Vec<f64> = (0..g1).map(|_| 0.35 * rng.normal()).collect();
    let fe2_eff: Vec<f64> = (0..g2).map(|_| 0.25 * rng.normal()).collect();

    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        let f1 = (i as u32 * 7) % g1;
        let f2 = (i as u32 * 13) % g2;
        fe1.push(f1);
        fe2.push(f2);
        cl.push(f1 % 20);

        let a1 = fe1_eff[f1 as usize];
        let a2 = fe2_eff[f2 as usize];
        let v1 = 0.2 * a1 + 0.8 * rng.normal();
        let v2 = 0.2 * a2 + 0.8 * rng.normal();
        x1.push(v1);
        x2.push(v2);

        // Positive scale varying with x1 (gamma_1 > 0) and constant in x2 (gamma_2 = 0)
        let sig = 0.8 + 0.22 * v1.tanh();
        y.push(2.0 + 1.5 * v1 - 0.8 * v2 + a1 + a2 + sig * rng.normal());
    }

    // Inject singleton in fe1
    fe1[0] = g1;
    let taus = [0.2, 0.5, 0.8];
    let res = fit_mmqreg(
        &y,
        &[x1.clone(), x2.clone()],
        &[fe1, fe2],
        &[cl],
        None,
        &taus,
        KernelKind::Gaussian,
        BandwidthRule::Silverman,
        VceKind::Cluster1,
        true,
    )
    .expect("mmqreg should succeed");

    assert_eq!(res.n_dropped, 1);
    assert_eq!(res.n_eff, n - 1);
    assert!((res.beta_loc[0] - 1.5).abs() < 0.12);
    assert!((res.beta_loc[1] - (-0.8)).abs() < 0.12);
    assert!(res.gamma_scale[0] > 0.08);
    assert!(res.min_scale > 0.2);
    assert_eq!(res.cross_quantile_tests.len(), 2);
    assert!(res.joint_equality_p < 0.05);

    // Also test Epanechnikov + Hall-Sheather + Hc0 on valid regressors, and collinear rejection without intercept
    let res_ep = fit_mmqreg(
        &y,
        &[x1, x2],
        &[],
        &[],
        None,
        &[0.5],
        KernelKind::Epanechnikov,
        BandwidthRule::HallSheather,
        VceKind::Hc0,
        true,
    );
    assert!(res_ep.is_ok());

    let res_col = fit_mmqreg(
        &y,
        &[vec![0.0; n]],
        &[],
        &[],
        None,
        &[0.5],
        KernelKind::Gaussian,
        BandwidthRule::Silverman,
        VceKind::Hc0,
        false,
    );
    assert!(res_col.is_err());
}

#[test]
fn test_mmqreg_rejects_non_positive_scale() {
    let mut rng = SplitMix(77);
    let n = 200;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let xi = if i == 0 {
            5.0
        } else {
            -1.0 + 2.0 * ((i as f64) / (n as f64))
        };
        x.push(xi);
        let sig = (1.0 - 0.8 * xi).max(0.01);
        y.push(1.0 + xi + sig * rng.normal());
    }
    let res = fit_mmqreg(
        &y,
        &[x],
        &[],
        &[],
        None,
        &[0.5],
        KernelKind::Gaussian,
        BandwidthRule::Silverman,
        VceKind::Hc1,
        true,
    );
    assert!(
        res.is_err(),
        "extreme negative fitted scale must error cleanly"
    );
}

#[test]
fn test_ivqreg2_recovers_endogenous_qte_and_dual_inference() {
    let mut rng = SplitMix(303);
    let n = 800;
    let mut y = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut z1 = Vec::with_capacity(n);
    let mut z2 = Vec::with_capacity(n);

    for _ in 0..n {
        let xi = rng.normal();
        let zi1 = rng.normal();
        let zi2 = rng.normal();
        let u = rng.normal();
        let v = 0.75 * u + 0.65 * rng.normal();
        let di = 0.4 + 0.9 * zi1 + 0.5 * zi2 + 0.4 * xi + v;
        // True quantile effect at tau=0.5 is 1.5, naive QR is strongly upward biased due to corr(u,v)=0.75
        let yi = 1.0 + 1.5 * di - 0.6 * xi + u;
        y.push(yi);
        d.push(di);
        x.push(xi);
        z1.push(zi1);
        z2.push(zi2);
    }

    let iqr = fit_ivqreg2(
        &y,
        &[d.clone()],
        &[x.clone()],
        &[z1.clone(), z2.clone()],
        None,
        0.5,
        IvqregMethod::Iqr,
        true,
        101,
        0.95,
    )
    .expect("IQR should succeed");

    let sm = fit_ivqreg2(
        &y,
        &[d],
        &[x],
        &[z1, z2],
        None,
        0.5,
        IvqregMethod::SmoothedGmm,
        true,
        101,
        0.95,
    )
    .expect("SmoothedGMM should succeed");

    assert!(
        (iqr.alpha[0] - 1.5).abs() < 0.18,
        "IQR alpha={}",
        iqr.alpha[0]
    );
    assert!(
        (sm.alpha[0] - 1.5).abs() < 0.18,
        "Smoothed alpha={}",
        sm.alpha[0]
    );
    assert!(iqr.first_stage_f[0] > 100.0);
    assert!(iqr.dual.is_bounded[0]);
    assert!(iqr.dual.ci_low[0] <= 1.5 && 1.5 <= iqr.dual.ci_high[0]);
    assert!(iqr.dual.p_value_at_zero < 1e-4);
}

#[test]
fn test_ivqreg2_multidim_smoothed_gmm_and_weak_iv_dual() {
    let mut rng = SplitMix(505);
    let n = 700;
    let mut y = Vec::with_capacity(n);
    let mut d1 = Vec::with_capacity(n);
    let mut d2 = Vec::with_capacity(n);
    let mut z1 = Vec::with_capacity(n);
    let mut z2 = Vec::with_capacity(n);
    let mut z3 = Vec::with_capacity(n);

    for _ in 0..n {
        let zz1 = rng.normal();
        let zz2 = rng.normal();
        let zz3 = rng.normal();
        let u = rng.normal();
        let dd1 = 0.8 * zz1 + 0.3 * zz3 + 0.6 * u + 0.5 * rng.normal();
        let dd2 = 0.8 * zz2 - 0.3 * zz3 + 0.5 * u + 0.5 * rng.normal();
        let yy = 0.5 + 1.2 * dd1 - 0.9 * dd2 + u;
        y.push(yy);
        d1.push(dd1);
        d2.push(dd2);
        z1.push(zz1);
        z2.push(zz2);
        z3.push(zz3);
    }

    let res = fit_ivqreg2(
        &y,
        &[d1, d2],
        &[],
        &[z1, z2, z3],
        None,
        0.5,
        IvqregMethod::SmoothedGmm,
        true,
        51,
        0.95,
    )
    .expect("2D SmoothedGMM should succeed");

    assert!((res.alpha[0] - 1.2).abs() < 0.22);
    assert!((res.alpha[1] - (-0.9)).abs() < 0.22);
    assert!(res.hansen_j_p > 0.01);

    // Weak/irrelevant IV dual test at true null alpha=0
    let mut y_w = Vec::with_capacity(n);
    let mut d_w = Vec::with_capacity(n);
    let mut z_w = Vec::with_capacity(n);
    for _ in 0..n {
        let u = rng.normal();
        let zi = rng.normal();
        let di = 0.6 * u + 0.8 * rng.normal(); // Z irrelevant!
        let yi = 1.0 + 0.0 * di + u;
        y_w.push(yi);
        d_w.push(di);
        z_w.push(zi);
    }
    let weak = fit_ivqreg2(
        &y_w,
        &[d_w],
        &[],
        &[z_w],
        None,
        0.5,
        IvqregMethod::Iqr,
        true,
        61,
        0.95,
    )
    .expect("weak-IV dual should succeed");
    assert!(weak.first_stage_f[0] < 10.0);
    assert!(weak.dual.p_value_at_zero > 0.05);
}

#[test]
fn test_qregpd_nonadditive_panel_mcmc_and_smoothed_gmm() {
    let mut rng = SplitMix(808);
    let n_units = 180u32;
    let t_per = 6usize;
    let n = (n_units as usize) * t_per;

    let mut y = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut pid = Vec::with_capacity(n);

    for u in 0..n_units {
        let alpha_i = rng.normal();
        for _ in 0..t_per {
            let xit = 0.3 * alpha_i + rng.normal();
            // Treatment strongly correlated with unit unobserved heterogeneity alpha_i
            let dit = 0.7 * alpha_i + rng.normal();
            // Nonadditive location-scale panel outcome with true structural median treatment slope 1.4
            let eps = rng.normal();
            let yit =
                0.5 + 1.4 * dit - 0.6 * xit + (0.6 + 0.4 * alpha_i.abs()) * (0.4 * alpha_i + eps);
            y.push(yit);
            d.push(dit);
            x.push(xit);
            pid.push(u);
        }
    }

    let cfg = QregpdConfig {
        tau: 0.5,
        solver: QregpdSolver::Both,
        add_intercept: true,
        n_chains: 4,
        burn_in: 300,
        draws_per_chain: 800,
        boot_reps: 20,
        seed: 42,
    };
    let res = fit_qregpd(&y, &[d], &[x], &[], &pid, &cfg).expect("qregpd should succeed");
    assert_eq!(res.n_units, n_units as usize);
    assert!((res.theta_smoothed[0] - 1.4).abs() < 0.25);
    assert!((res.theta[0] - 1.4).abs() < 0.25);
    assert!((res.theta[1] - (-0.6)).abs() < 0.25);
    let acc = res.mcmc_accept_rate.expect("mcmc accept rate present");
    assert!(acc > 0.05 && acc < 0.85, "accept={acc}");
    let rhat = res.mcmc_rhat_max.expect("rhat present");
    assert!(rhat < 1.25, "rhat={rhat}");
    let bse = res.boot_se.expect("boot_se present");
    assert!(bse[0] > 0.0 && bse[0].is_finite());
}

#[test]
fn test_binfmt_rejects_bad_magic() {
    let err =
        parse_mmqreg_binary(b"BADMAGIC_0000000000000000000000000000000000000000000000000000000");
    assert!(err.is_err());
    let _ = run_bench_bin;
}
