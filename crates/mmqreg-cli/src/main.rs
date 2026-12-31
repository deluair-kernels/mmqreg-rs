//! CLI entry point for `mmqreg`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use mmqreg_core::{
    fit_ivqreg2, fit_mmqreg_with_options, fit_qregpd, read_mmqreg_binary, run_bench_bin_threaded,
    BandwidthRule, CsvTable, IvqregMethod, KernelKind, MmqregError, MmqregOptions, QregpdConfig,
    QregpdSolver, ScalePolicy, VceKind,
};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> mmqreg_core::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return Ok(());
    }
    match args[0].as_str() {
        "bench-bin" => cmd_bench_bin(&args[1..]),
        "mmqreg" | "xtqreg" => cmd_mmqreg(&args[1..]),
        "ivqreg2" | "ivqreg" => cmd_ivqreg2(&args[1..]),
        "qregpd" => cmd_qregpd(&args[1..]),
        other => Err(MmqregError::InvalidParameter(format!(
            "unknown subcommand '{other}'"
        ))),
    }
}

fn print_usage() {
    println!(
        "mmqreg - Pure Rust Method of Moments QR (mmqreg/xtqreg), IV-QR (ivqreg2), and Nonadditive FE Panel QTE (qregpd)\n\
         Subcommands:\n\
           bench-bin <path.bin> [--threads 1] [--iters 1] [--warmup 2]\n\
           mmqreg --input <csv|json> --y <col> --x <c1,c2,...> [--fe f1,f2] [--cluster c1,c2] [--weights w] [--taus 0.1,0.5,0.9] [--kernel gaussian|epanechnikov] [--bw silverman|hs|bofinger|<val>] [--vce hc0|hc1|hc2|hc3|crv1|crv2way|crv3|hac|bootstrap] [--scale-policy strict|drop|clip[:floor]] [--hac-lags L] [--boot-reps 200] [--threads 1] [--bench-iters 0] [--no-intercept]\n\
           ivqreg2 --input <csv|json> --y <col> --d <d1,...> [--x <x1,...>] --z <z1,...> [--cluster c] [--tau 0.5] [--method iqr|smoothed] [--dual-grid-pts 101] [--conf 0.95] [--bench-iters 0] [--no-intercept]\n\
           qregpd --input <csv|json> --y <col> --d <d1,...> [--x <x1,...>] [--z <z1,...>] --id <panel_id> [--tau 0.5] [--solver both|mcmc|smoothed] [--chains 4] [--burn 400] [--draws 1200] [--boot-reps 0] [--seed 42] [--bench-iters 0] [--no-intercept]"
    );
}

fn cmd_bench_bin(args: &[String]) -> mmqreg_core::Result<()> {
    if args.is_empty() {
        return Err(MmqregError::InvalidParameter(
            "usage: mmqreg bench-bin <fixture.bin> [--threads N] [--iters K] [--warmup W]".into(),
        ));
    }
    let path = PathBuf::from(&args[0]);
    let rest = &args[1..];
    let threads: usize = get_flag(rest, "--threads")
        .unwrap_or("1")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --threads".into()))?;
    let iters: usize = get_flag(rest, "--iters")
        .unwrap_or("0")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --iters".into()))?;
    let warmup: usize = get_flag(rest, "--warmup")
        .unwrap_or("2")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --warmup".into()))?;

    let fix = read_mmqreg_binary(&path)?;
    let (res, timing_opt) = if iters > 0 {
        for _ in 0..warmup {
            let _ = run_bench_bin_threaded(&fix, threads)?;
        }
        let mut times_ms = Vec::with_capacity(iters);
        let mut last_res = None;
        for _ in 0..iters {
            let t0 = Instant::now();
            let r = run_bench_bin_threaded(&fix, threads)?;
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            times_ms.push(dt);
            last_res = Some(r);
        }
        times_ms.sort_unstable_by(f64::total_cmp);
        let med = median_sorted(&times_ms);
        let min_v = times_ms.first().copied().unwrap_or(0.0);
        let max_v = times_ms.last().copied().unwrap_or(0.0);
        let final_res = last_res
            .ok_or_else(|| MmqregError::NumericalFailure("no benchmark iterations ran".into()))?;
        (final_res, Some((med, min_v, max_v)))
    } else {
        (run_bench_bin_threaded(&fix, threads)?, None)
    };

    println!("N_EFF={}", res.n_eff);
    println!("N_DROPPED={}", res.n_dropped);
    println!("DF_A={}", res.df_a);
    println!("DF_A_NN={}", res.df_a_non_nested);
    println!("MAP_ITERS_LOC={}", res.map_iters_loc);
    println!("MAP_ITERS_SCALE={}", res.map_iters_scale);
    println!("BANDWIDTH={:.12}", res.bandwidth);
    for j in 0..fix.k {
        println!("BETA_LOC_{j}={:.12}", res.beta_loc[j]);
        println!("GAMMA_{j}={:.12}", res.gamma_scale[j]);
    }
    for (q, &qt) in res.q_tau.iter().enumerate() {
        println!("Q_{q}={qt:.12}");
        println!("F_{q}={:.12}", res.densities[q]);
        for j in 0..fix.k {
            let idx = q * fix.k + j;
            println!("BETA_{q}_{j}={:.12}", res.beta_q[idx]);
            println!("SE_HC1_{q}_{j}={:.12}", res.se_hc1[idx]);
            println!("SE_CRV1_{q}_{j}={:.12}", res.se_crv1[idx]);
        }
    }
    if let Some((med, min_v, max_v)) = timing_opt {
        println!("BENCH_MEDIAN_MS={med:.6}");
        println!("BENCH_MIN_MS={min_v:.6}");
        println!("BENCH_MAX_MS={max_v:.6}");
        println!("BENCH_ITERS={iters}");
        println!("BENCH_THREADS={threads}");
    }
    Ok(())
}

fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn get_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name && i + 1 < args.len() {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn parse_csv_list(val: Option<&str>) -> Vec<String> {
    match val {
        None => Vec::new(),
        Some(s) => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
    }
}

fn parse_taus(val: &str) -> mmqreg_core::Result<Vec<f64>> {
    let mut out = Vec::new();
    for part in val.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let v: f64 = p
            .parse()
            .map_err(|_| MmqregError::InvalidParameter(format!("invalid quantile '{p}'")))?;
        out.push(v);
    }
    Ok(out)
}

fn cmd_mmqreg(args: &[String]) -> mmqreg_core::Result<()> {
    let input = get_flag(args, "--input")
        .ok_or_else(|| MmqregError::InvalidParameter("missing --input".into()))?;
    let y_name =
        get_flag(args, "--y").ok_or_else(|| MmqregError::InvalidParameter("missing --y".into()))?;
    let x_names = parse_csv_list(get_flag(args, "--x"));
    let fe_names = parse_csv_list(get_flag(args, "--fe"));
    let cl_names = parse_csv_list(get_flag(args, "--cluster"));
    let w_name = get_flag(args, "--weights");
    let taus = parse_taus(get_flag(args, "--taus").unwrap_or("0.1,0.5,0.9"))?;
    let kernel = KernelKind::parse(get_flag(args, "--kernel").unwrap_or("gaussian"))?;
    let bw_rule = BandwidthRule::parse(get_flag(args, "--bw").unwrap_or("silverman"))?;
    let vce = VceKind::parse(get_flag(args, "--vce").unwrap_or(if cl_names.is_empty() {
        "hc1"
    } else if cl_names.len() >= 2 {
        "crv2way"
    } else {
        "crv1"
    }))?;
    let scale_policy = ScalePolicy::parse(get_flag(args, "--scale-policy").unwrap_or("strict"))?;
    let hac_lags = match get_flag(args, "--hac-lags") {
        Some(s) => Some(
            s.parse::<usize>()
                .map_err(|_| MmqregError::InvalidParameter("invalid --hac-lags".into()))?,
        ),
        None => None,
    };
    let boot_reps: usize = get_flag(args, "--boot-reps")
        .unwrap_or("200")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --boot-reps".into()))?;
    let boot_seed: u64 = get_flag(args, "--boot-seed")
        .unwrap_or("42")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --boot-seed".into()))?;
    let threads: usize = get_flag(args, "--threads")
        .unwrap_or("1")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --threads".into()))?;
    let bench_iters: usize = get_flag(args, "--bench-iters")
        .unwrap_or("0")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --bench-iters".into()))?;
    let add_intercept = !has_flag(args, "--no-intercept");

    let table = CsvTable::from_path(&PathBuf::from(input))?;
    let n_raw_rows = table.n_rows;
    let mut num_cols: Vec<&str> =
        Vec::with_capacity(1 + x_names.len() + usize::from(w_name.is_some()));
    num_cols.push(y_name);
    for n in &x_names {
        num_cols.push(n.as_str());
    }
    if let Some(wn) = w_name {
        num_cols.push(wn);
    }
    let mut id_cols: Vec<&str> = Vec::with_capacity(fe_names.len() + cl_names.len());
    for n in &fe_names {
        id_cols.push(n.as_str());
    }
    for n in &cl_names {
        id_cols.push(n.as_str());
    }

    let (rows, n_missing_dropped) = table.complete_row_indices(&num_cols, &id_cols)?;
    let y = table.get_f64_rows(y_name, &rows)?;
    let mut x_cols = Vec::with_capacity(x_names.len());
    for name in &x_names {
        x_cols.push(table.get_f64_rows(name, &rows)?);
    }
    let mut fe_cols = Vec::with_capacity(fe_names.len());
    for name in &fe_names {
        fe_cols.push(table.get_id_u32_rows(name, &rows)?);
    }
    let mut cl_cols = Vec::with_capacity(cl_names.len());
    for name in &cl_names {
        cl_cols.push(table.get_id_u32_rows(name, &rows)?);
    }
    let weights = match w_name {
        Some(n) => Some(table.get_f64_rows(n, &rows)?),
        None => None,
    };

    let opts = MmqregOptions {
        kernel,
        bw_rule,
        vce,
        add_intercept,
        scale_policy,
        hac_lags,
        boot_reps,
        boot_seed,
        threads,
    };

    let (res, compute_median_ms) = if bench_iters > 0 {
        for _ in 0..2 {
            let _ = fit_mmqreg_with_options(
                &y,
                &x_cols,
                &fe_cols,
                &cl_cols,
                weights.as_deref(),
                &taus,
                &opts,
            )?;
        }
        let mut times = Vec::with_capacity(bench_iters);
        let mut last = None;
        for _ in 0..bench_iters {
            let t0 = Instant::now();
            let r = fit_mmqreg_with_options(
                &y,
                &x_cols,
                &fe_cols,
                &cl_cols,
                weights.as_deref(),
                &taus,
                &opts,
            )?;
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            last = Some(r);
        }
        times.sort_unstable_by(f64::total_cmp);
        let r = last.ok_or_else(|| MmqregError::NumericalFailure("no iterations ran".into()))?;
        (r, Some(median_sorted(&times)))
    } else {
        (
            fit_mmqreg_with_options(
                &y,
                &x_cols,
                &fe_cols,
                &cl_cols,
                weights.as_deref(),
                &taus,
                &opts,
            )?,
            None,
        )
    };

    let eq_tests: Vec<String> = res
        .cross_quantile_tests
        .iter()
        .map(|t| {
            format!(
                "{{\"regressor_idx\": {}, \"chi2\": {:.12}, \"df\": {}, \"p_value\": {:.12}}}",
                t.regressor_idx, t.chi2, t.df, t.p_value
            )
        })
        .collect();
    let timing_json = compute_median_ms
        .map(|v| format!("{v:.6}"))
        .unwrap_or_else(|| "null".to_string());
    let cond_json = if res.condition_number.is_finite() {
        format!("{:.6}", res.condition_number)
    } else {
        "null".to_string()
    };

    println!(
        "{{\n  \"taus\": {},\n  \"n_raw_rows\": {},\n  \"n_missing_dropped\": {},\n  \"n_orig\": {},\n  \"n_eff\": {},\n  \"n_dropped\": {},\n  \"n_nonpos_scale\": {},\n  \"k_kept\": {},\n  \"has_intercept\": {},\n  \"condition_number\": {},\n  \"df_a\": {},\n  \"df_a_non_nested\": {},\n  \"map_iters_loc\": {},\n  \"map_iters_scale\": {},\n  \"n_clusters\": {},\n  \"r2_loc_within\": {:.12},\n  \"r2_scale_within\": {:.12},\n  \"pseudo_r1\": {},\n  \"n_quantile_crossings\": {},\n  \"min_scale\": {:.12},\n  \"max_scale\": {:.12},\n  \"beta_loc\": {},\n  \"se_loc\": {},\n  \"gamma_scale\": {},\n  \"se_scale\": {},\n  \"q_tau\": {},\n  \"density\": {},\n  \"bandwidths\": {},\n  \"beta_q\": {},\n  \"se_q\": {},\n  \"z_q\": {},\n  \"p_q\": {},\n  \"cross_quantile_tests\": [{}],\n  \"joint_equality_chi2\": {:.12},\n  \"joint_equality_df\": {},\n  \"joint_equality_p\": {:.12},\n  \"compute_median_ms\": {}\n}}",
        fmt_f64_vec(&res.taus),
        n_raw_rows,
        n_missing_dropped,
        res.n_orig,
        res.n_eff,
        res.n_dropped,
        res.n_nonpos_scale,
        res.k_kept,
        res.has_intercept,
        cond_json,
        res.df_a,
        res.df_a_non_nested,
        res.map_iters_loc,
        res.map_iters_scale,
        res.n_clusters,
        res.r2_loc_within,
        res.r2_scale_within,
        fmt_f64_vec(&res.pseudo_r1),
        res.n_quantile_crossings,
        res.min_scale,
        res.max_scale,
        fmt_f64_vec(&res.beta_loc),
        fmt_f64_vec(&res.se_loc),
        fmt_f64_vec(&res.gamma_scale),
        fmt_f64_vec(&res.se_scale),
        fmt_f64_vec(&res.q_tau),
        fmt_f64_vec(&res.density),
        fmt_f64_vec(&res.bandwidths),
        fmt_f64_vec(&res.beta_q),
        fmt_f64_vec(&res.se_q),
        fmt_f64_vec(&res.z_q),
        fmt_f64_vec(&res.p_q),
        eq_tests.join(", "),
        res.joint_equality_chi2,
        res.joint_equality_df,
        res.joint_equality_p,
        timing_json,
    );
    Ok(())
}

fn cmd_ivqreg2(args: &[String]) -> mmqreg_core::Result<()> {
    let input = get_flag(args, "--input")
        .ok_or_else(|| MmqregError::InvalidParameter("missing --input".into()))?;
    let y_name =
        get_flag(args, "--y").ok_or_else(|| MmqregError::InvalidParameter("missing --y".into()))?;
    let d_names = parse_csv_list(get_flag(args, "--d"));
    let x_names = parse_csv_list(get_flag(args, "--x"));
    let z_names = parse_csv_list(get_flag(args, "--z"));
    let cl_name = get_flag(args, "--cluster");
    let tau: f64 = get_flag(args, "--tau")
        .unwrap_or("0.5")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --tau".into()))?;
    let method = IvqregMethod::parse(get_flag(args, "--method").unwrap_or("iqr"))?;
    let dual_pts: usize = get_flag(args, "--dual-grid-pts")
        .unwrap_or("101")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --dual-grid-pts".into()))?;
    let conf: f64 = get_flag(args, "--conf")
        .unwrap_or("0.95")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --conf".into()))?;
    let bench_iters: usize = get_flag(args, "--bench-iters")
        .unwrap_or("0")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --bench-iters".into()))?;
    let add_intercept = !has_flag(args, "--no-intercept");

    let table = CsvTable::from_path(&PathBuf::from(input))?;
    let n_raw_rows = table.n_rows;
    let mut num_cols: Vec<&str> =
        Vec::with_capacity(1 + d_names.len() + x_names.len() + z_names.len());
    num_cols.push(y_name);
    for n in &d_names {
        num_cols.push(n.as_str());
    }
    for n in &x_names {
        num_cols.push(n.as_str());
    }
    for n in &z_names {
        num_cols.push(n.as_str());
    }
    let id_cols: Vec<&str> = cl_name.into_iter().collect();
    let (rows, n_missing_dropped) = table.complete_row_indices(&num_cols, &id_cols)?;

    let y = table.get_f64_rows(y_name, &rows)?;
    let mut d_cols = Vec::with_capacity(d_names.len());
    for n in &d_names {
        d_cols.push(table.get_f64_rows(n, &rows)?);
    }
    let mut x_cols = Vec::with_capacity(x_names.len());
    for n in &x_names {
        x_cols.push(table.get_f64_rows(n, &rows)?);
    }
    let mut z_cols = Vec::with_capacity(z_names.len());
    for n in &z_names {
        z_cols.push(table.get_f64_rows(n, &rows)?);
    }
    let cluster = match cl_name {
        Some(n) => Some(table.get_id_u32_rows(n, &rows)?),
        None => None,
    };

    let (res, compute_median_ms) = if bench_iters > 0 {
        let _ = fit_ivqreg2(
            &y,
            &d_cols,
            &x_cols,
            &z_cols,
            cluster.as_deref(),
            tau,
            method,
            add_intercept,
            dual_pts,
            conf,
        )?;
        let mut times = Vec::with_capacity(bench_iters);
        let mut last = None;
        for _ in 0..bench_iters {
            let t0 = Instant::now();
            let r = fit_ivqreg2(
                &y,
                &d_cols,
                &x_cols,
                &z_cols,
                cluster.as_deref(),
                tau,
                method,
                add_intercept,
                dual_pts,
                conf,
            )?;
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            last = Some(r);
        }
        times.sort_unstable_by(f64::total_cmp);
        let r = last.ok_or_else(|| MmqregError::NumericalFailure("no iterations ran".into()))?;
        (r, Some(median_sorted(&times)))
    } else {
        (
            fit_ivqreg2(
                &y,
                &d_cols,
                &x_cols,
                &z_cols,
                cluster.as_deref(),
                tau,
                method,
                add_intercept,
                dual_pts,
                conf,
            )?,
            None,
        )
    };

    let bounded_json: Vec<&str> = res
        .dual
        .is_bounded
        .iter()
        .map(|&b| if b { "true" } else { "false" })
        .collect();
    let timing_json = compute_median_ms
        .map(|v| format!("{v:.6}"))
        .unwrap_or_else(|| "null".to_string());

    println!(
        "{{\n  \"tau\": {:.6},\n  \"n_raw_rows\": {},\n  \"n_missing_dropped\": {},\n  \"n_obs\": {},\n  \"p_d\": {},\n  \"p_x\": {},\n  \"p_z\": {},\n  \"alpha\": {},\n  \"se_alpha\": {},\n  \"z_alpha\": {},\n  \"p_alpha\": {},\n  \"beta\": {},\n  \"se_beta\": {},\n  \"first_stage_f\": {},\n  \"first_stage_f_robust\": {},\n  \"hansen_j\": {:.12},\n  \"hansen_j_p\": {:.12},\n  \"bandwidth\": {:.12},\n  \"dual\": {{\n    \"confidence_level\": {:.6},\n    \"critical_value\": {:.12},\n    \"df\": {},\n    \"stat_at_zero\": {:.12},\n    \"p_value_at_zero\": {:.12},\n    \"stat_at_estimate\": {:.12},\n    \"ci_low\": {},\n    \"ci_high\": {},\n    \"is_bounded\": [{}]\n  }},\n  \"compute_median_ms\": {}\n}}",
        res.tau,
        n_raw_rows,
        n_missing_dropped,
        res.n_obs,
        res.p_d,
        res.p_x,
        res.p_z,
        fmt_f64_vec(&res.alpha),
        fmt_f64_vec(&res.se_alpha),
        fmt_f64_vec(&res.z_alpha),
        fmt_f64_vec(&res.p_alpha),
        fmt_f64_vec(&res.beta),
        fmt_f64_vec(&res.se_beta),
        fmt_f64_vec(&res.first_stage_f),
        fmt_f64_vec(&res.first_stage_f_robust),
        res.hansen_j,
        res.hansen_j_p,
        res.bandwidth,
        res.dual.confidence_level,
        res.dual.critical_value,
        res.dual.df,
        res.dual.stat_at_zero,
        res.dual.p_value_at_zero,
        res.dual.stat_at_estimate,
        fmt_f64_vec(&res.dual.ci_low),
        fmt_f64_vec(&res.dual.ci_high),
        bounded_json.join(", "),
        timing_json,
    );
    Ok(())
}

fn cmd_qregpd(args: &[String]) -> mmqreg_core::Result<()> {
    let input = get_flag(args, "--input")
        .ok_or_else(|| MmqregError::InvalidParameter("missing --input".into()))?;
    let y_name =
        get_flag(args, "--y").ok_or_else(|| MmqregError::InvalidParameter("missing --y".into()))?;
    let d_names = parse_csv_list(get_flag(args, "--d"));
    let x_names = parse_csv_list(get_flag(args, "--x"));
    let z_names = parse_csv_list(get_flag(args, "--z"));
    let id_name = get_flag(args, "--id")
        .ok_or_else(|| MmqregError::InvalidParameter("missing --id".into()))?;
    let tau: f64 = get_flag(args, "--tau")
        .unwrap_or("0.5")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --tau".into()))?;
    let solver = QregpdSolver::parse(get_flag(args, "--solver").unwrap_or("both"))?;
    let n_chains: usize = get_flag(args, "--chains")
        .unwrap_or("4")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --chains".into()))?;
    let burn_in: usize = get_flag(args, "--burn")
        .unwrap_or("400")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --burn".into()))?;
    let draws_per_chain: usize = get_flag(args, "--draws")
        .unwrap_or("1200")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --draws".into()))?;
    let boot_reps: usize = get_flag(args, "--boot-reps")
        .unwrap_or("0")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --boot-reps".into()))?;
    let seed: u64 = get_flag(args, "--seed")
        .unwrap_or("42")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --seed".into()))?;
    let bench_iters: usize = get_flag(args, "--bench-iters")
        .unwrap_or("0")
        .parse()
        .map_err(|_| MmqregError::InvalidParameter("invalid --bench-iters".into()))?;
    let add_intercept = !has_flag(args, "--no-intercept");

    let table = CsvTable::from_path(&PathBuf::from(input))?;
    let n_raw_rows = table.n_rows;
    let mut num_cols: Vec<&str> =
        Vec::with_capacity(1 + d_names.len() + x_names.len() + z_names.len());
    num_cols.push(y_name);
    for n in &d_names {
        num_cols.push(n.as_str());
    }
    for n in &x_names {
        num_cols.push(n.as_str());
    }
    for n in &z_names {
        num_cols.push(n.as_str());
    }
    let (rows, n_missing_dropped) = table.complete_row_indices(&num_cols, &[id_name])?;

    let y = table.get_f64_rows(y_name, &rows)?;
    let mut d_cols = Vec::with_capacity(d_names.len());
    for n in &d_names {
        d_cols.push(table.get_f64_rows(n, &rows)?);
    }
    let mut x_cols = Vec::with_capacity(x_names.len());
    for n in &x_names {
        x_cols.push(table.get_f64_rows(n, &rows)?);
    }
    let mut z_cols = Vec::with_capacity(z_names.len());
    for n in &z_names {
        z_cols.push(table.get_f64_rows(n, &rows)?);
    }
    let panel_id = table.get_id_u32_rows(id_name, &rows)?;

    let cfg = QregpdConfig {
        tau,
        solver,
        add_intercept,
        n_chains,
        burn_in,
        draws_per_chain,
        boot_reps,
        seed,
    };

    let (res, compute_median_ms) = if bench_iters > 0 {
        let _ = fit_qregpd(&y, &d_cols, &x_cols, &z_cols, &panel_id, &cfg)?;
        let mut times = Vec::with_capacity(bench_iters);
        let mut last = None;
        for _ in 0..bench_iters {
            let t0 = Instant::now();
            let r = fit_qregpd(&y, &d_cols, &x_cols, &z_cols, &panel_id, &cfg)?;
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            last = Some(r);
        }
        times.sort_unstable_by(f64::total_cmp);
        let r = last.ok_or_else(|| MmqregError::NumericalFailure("no iterations ran".into()))?;
        (r, Some(median_sorted(&times)))
    } else {
        (
            fit_qregpd(&y, &d_cols, &x_cols, &z_cols, &panel_id, &cfg)?,
            None,
        )
    };

    let opt_vec = |v: &Option<Vec<f64>>| -> String {
        v.as_ref()
            .map(|inner| fmt_f64_vec(inner))
            .unwrap_or_else(|| "null".to_string())
    };
    let opt_f64 = |v: Option<f64>| -> String {
        v.map(|val| format!("{val:.12}"))
            .unwrap_or_else(|| "null".to_string())
    };
    let timing_json = compute_median_ms
        .map(|v| format!("{v:.6}"))
        .unwrap_or_else(|| "null".to_string());

    println!(
        "{{\n  \"tau\": {:.6},\n  \"n_raw_rows\": {},\n  \"n_missing_dropped\": {},\n  \"n_obs\": {},\n  \"n_units\": {},\n  \"p_d\": {},\n  \"p_x\": {},\n  \"p_tot\": {},\n  \"theta\": {},\n  \"se\": {},\n  \"z_stat\": {},\n  \"p_value\": {},\n  \"theta_smoothed\": {},\n  \"se_smoothed\": {},\n  \"mcmc_mean\": {},\n  \"mcmc_median\": {},\n  \"mcmc_sd\": {},\n  \"mcmc_accept_rate\": {},\n  \"mcmc_rhat_max\": {},\n  \"mcmc_ess_min\": {},\n  \"boot_se\": {},\n  \"hansen_j\": {:.12},\n  \"hansen_j_p\": {:.12},\n  \"bandwidth\": {:.12},\n  \"compute_median_ms\": {}\n}}",
        res.tau,
        n_raw_rows,
        n_missing_dropped,
        res.n_obs,
        res.n_units,
        res.p_d,
        res.p_x,
        res.p_tot,
        fmt_f64_vec(&res.theta),
        fmt_f64_vec(&res.se),
        fmt_f64_vec(&res.z_stat),
        fmt_f64_vec(&res.p_value),
        fmt_f64_vec(&res.theta_smoothed),
        fmt_f64_vec(&res.se_smoothed),
        opt_vec(&res.mcmc_mean),
        opt_vec(&res.mcmc_median),
        opt_vec(&res.mcmc_sd),
        opt_f64(res.mcmc_accept_rate),
        opt_f64(res.mcmc_rhat_max),
        opt_f64(res.mcmc_ess_min),
        opt_vec(&res.boot_se),
        res.hansen_j,
        res.hansen_j_p,
        res.bandwidth,
        timing_json,
    );
    Ok(())
}

fn fmt_f64_vec(vals: &[f64]) -> String {
    let items: Vec<String> = vals.iter().map(|v| format!("{v:.12}")).collect();
    format!("[{}]", items.join(", "))
}
