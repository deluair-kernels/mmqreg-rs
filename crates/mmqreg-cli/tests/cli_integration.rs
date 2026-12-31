use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mmqreg"))
}

#[test]
fn test_cli_bench_bin_and_error_codes() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();
    let fixture = root.join("data").join("mmqreg_odd_1k.bin");

    let out = Command::new(bin_path())
        .arg("bench-bin")
        .arg(&fixture)
        .output()
        .expect("run bench-bin");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = String::from_utf8_lossy(&out.stdout);
    assert!(txt.contains("N_EFF=999"));
    assert!(txt.contains("BETA_LOC_0="));
    assert!(txt.contains("SE_CRV1_2_0="));

    let bad = Command::new(bin_path())
        .arg("unknown-cmd")
        .output()
        .expect("run bad cmd");
    assert!(!bad.status.success());
}

#[test]
fn test_cli_csv_subcommands() {
    let tmp = std::env::temp_dir().join(format!("mmqreg_cli_test_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("mkdir");
    let csv_path = tmp.join("panel.csv");

    let mut csv = String::from("y,d,x,z,fe1,fe2,id\n");
    for i in 0..240 {
        let u = (i / 6) as f64;
        let z = ((i * 17 % 29) as f64 - 14.0) * 0.12;
        let x = ((i * 11 % 23) as f64 - 11.0) * 0.10;
        let eps = ((i * 31 % 19) as f64 - 9.0) * 0.08;
        let d = 0.25 * (u - 20.0) * 0.05 + 0.9 * z + 0.3 * x + 0.4 * eps;
        let y = 1.0 + 1.3 * d - 0.5 * x + (u - 20.0) * 0.04 + ((i % 6) as f64) * 0.05 + eps;
        let fe1 = i / 6;
        let fe2 = i % 6;
        csv.push_str(&format!("{y:.6},{d:.6},{x:.6},{z:.6},{fe1},{fe2},{fe1}\n"));
    }
    std::fs::write(&csv_path, csv).expect("write csv");

    let m_out = Command::new(bin_path())
        .args([
            "mmqreg",
            "--input",
            csv_path.to_str().expect("path"),
            "--y",
            "y",
            "--x",
            "d,x",
            "--fe",
            "fe1,fe2",
            "--cluster",
            "fe1",
            "--taus",
            "0.25,0.5,0.75",
        ])
        .output()
        .expect("run mmqreg");
    assert!(
        m_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&m_out.stderr)
    );
    let m_str = String::from_utf8_lossy(&m_out.stdout);
    assert!(m_str.contains("\"beta_q\""));
    assert!(m_str.contains("\"joint_equality_chi2\""));

    let iv_out = Command::new(bin_path())
        .args([
            "ivqreg2",
            "--input",
            csv_path.to_str().expect("path"),
            "--y",
            "y",
            "--d",
            "d",
            "--x",
            "x",
            "--z",
            "z",
            "--tau",
            "0.5",
            "--method",
            "iqr",
        ])
        .output()
        .expect("run ivqreg2");
    assert!(
        iv_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&iv_out.stderr)
    );
    let iv_str = String::from_utf8_lossy(&iv_out.stdout);
    assert!(iv_str.contains("\"dual\""));
    assert!(iv_str.contains("\"ci_low\""));

    let pd_out = Command::new(bin_path())
        .args([
            "qregpd",
            "--input",
            csv_path.to_str().expect("path"),
            "--y",
            "y",
            "--d",
            "d",
            "--x",
            "x",
            "--z",
            "z",
            "--id",
            "id",
            "--tau",
            "0.5",
            "--solver",
            "both",
            "--chains",
            "2",
            "--burn",
            "100",
            "--draws",
            "200",
        ])
        .output()
        .expect("run qregpd");
    assert!(
        pd_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&pd_out.stderr)
    );
    let pd_str = String::from_utf8_lossy(&pd_out.stdout);
    assert!(pd_str.contains("\"mcmc_mean\""));
    assert!(pd_str.contains("\"theta_smoothed\""));

    let _ = std::fs::remove_dir_all(&tmp);
}
