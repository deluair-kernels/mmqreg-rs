"""Numerical Class A parity, R/Python cross-checks, and malformed/singular guards."""

from __future__ import annotations

import csv
import json
import pathlib
import struct
import subprocess

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = ROOT / "build" / "silicon_mmqreg"
C_BIN = ROOT / "build" / "c_mmqreg"
RUST_BIN = ROOT / "target" / "release" / "mmqreg"


def parse_kv(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _read_mmqreg_bin(
    path: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    _magic, n, k, q, _g1, _g2, _gcl, _mi = struct.unpack("<8s7Q", raw[:64])
    off = 64
    taus = np.frombuffer(raw, dtype="<f8", count=q, offset=off).copy()
    off += q * 8
    y = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
    off += n * 8
    x = np.frombuffer(raw, dtype="<f8", count=k * n, offset=off).reshape(k, n).copy()
    off += k * n * 8
    fe1 = np.frombuffer(raw, dtype="<u4", count=n, offset=off).copy()
    off += n * 4
    fe2 = np.frombuffer(raw, dtype="<u4", count=n, offset=off).copy()
    off += n * 4
    cl = np.frombuffer(raw, dtype="<u4", count=n, offset=off).copy()
    return taus, y, x, fe1, fe2, cl


@pytest.mark.parametrize(
    "fixture_name",
    ["mmqreg_odd_1k.bin", "mmqreg_parity_2k.bin", "mmqreg_scale_50k.bin"],
)
def test_class_a_parity_silicon_c_rust(fixture_name: str) -> None:
    fixture = ROOT / "data" / fixture_name
    si = parse_kv(subprocess.check_output([str(SILICON_BIN), str(fixture)], text=True))
    ci = parse_kv(subprocess.check_output([str(C_BIN), str(fixture)], text=True))
    ri = parse_kv(subprocess.check_output([str(RUST_BIN), "bench-bin", str(fixture)], text=True))

    assert si["N_EFF"] == ci["N_EFF"] == ri["N_EFF"]
    assert si["N_DROPPED"] == ci["N_DROPPED"] == ri["N_DROPPED"]
    assert si["DF_A"] == ci["DF_A"] == ri["DF_A"]
    assert si["DF_A_NN"] == ci["DF_A_NN"] == ri["DF_A_NN"]
    assert si["MAP_ITERS_LOC"] == ci["MAP_ITERS_LOC"] == ri["MAP_ITERS_LOC"]
    assert si["MAP_ITERS_SCALE"] == ci["MAP_ITERS_SCALE"] == ri["MAP_ITERS_SCALE"]

    compare_keys = [k for k in ci if k in si and k not in {"TICKS_TOTAL", "CNTFRQ"}]
    for key in compare_keys:
        diff_sc = abs(si[key] - ci[key])
        diff_sr = abs(si[key] - ri[key])
        diff_cr = abs(ci[key] - ri[key])
        scale = max(1.0, abs(ci[key]))
        assert diff_sc / scale <= 1e-10, f"{fixture_name} {key}: Silicon={si[key]} vs C={ci[key]}"
        assert diff_sr / scale <= 1e-10, f"{fixture_name} {key}: Silicon={si[key]} vs Rust={ri[key]}"
        assert diff_cr / scale <= 1e-10, f"{fixture_name} {key}: C={ci[key]} vs Rust={ri[key]}"


def test_mmqreg_parity_vs_r_fixest_two_step(tmp_path: pathlib.Path) -> None:
    fixture = ROOT / "data" / "mmqreg_odd_1k.bin"
    _taus, y, x, fe1, fe2, cl = _read_mmqreg_bin(fixture)
    csv_path = tmp_path / "odd_1k.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "fe1", "fe2", "cl", *[f"x{j}" for j in range(x.shape[0])]])
        for i in range(len(y)):
            w.writerow(
                [float(y[i]), int(fe1[i]), int(fe2[i]), int(cl[i]), *[float(x[j, i]) for j in range(x.shape[0])]]
            )

    r_out = subprocess.check_output(
        [
            "Rscript",
            "-e",
            f"""
            suppressPackageStartupMessages(library(fixest))
            df <- read.csv("{csv_path}")
            m_loc <- feols(y ~ x0 + x1 + x2 + x3 | fe1 + fe2, data=df, vcov="hetero", fixef.tol=1e-11)
            obs_rm <- m_loc$obs_selection$obsRemoved
            df_eff <- if (is.null(obs_rm)) df else df[obs_rm, ]
            m_loc <- feols(y ~ x0 + x1 + x2 + x3 | fe1 + fe2, data=df_eff, vcov="hetero", fixef.tol=1e-11)
            e1 <- resid(m_loc)
            df_eff$abs_e1 <- abs(e1)
            m_scale <- feols(abs_e1 ~ x0 + x1 + x2 + x3 | fe1 + fe2, data=df_eff, vcov="hetero", fixef.tol=1e-11)
            e2 <- resid(m_scale)
            sig <- df_eff$abs_e1 - e2
            u <- e1 / sig
            q50 <- as.numeric(quantile(u, 0.5, type=7))
            b_loc <- coef(m_loc)
            g_sc <- coef(m_scale)
            b_q50 <- b_loc + q50 * g_sc
            for (j in seq_along(b_loc)) {{
              cat(sprintf("BL_%d=%.12f\\nGS_%d=%.12f\\nBQ_%d=%.12f\\n", j-1, b_loc[j], j-1, g_sc[j], j-1, b_q50[j]))
            }}
            cat(sprintf("Q50=%.12f\\n", q50))
            """,
        ],
        text=True,
    )
    r_kv = parse_kv(r_out)

    rust_mm = json.loads(
        subprocess.check_output(
            [
                str(RUST_BIN),
                "mmqreg",
                "--input",
                str(csv_path),
                "--y",
                "y",
                "--x",
                "x0,x1,x2,x3",
                "--fe",
                "fe1,fe2",
                "--cluster",
                "cl",
                "--taus",
                "0.5",
                "--vce",
                "crv1",
            ],
            text=True,
        )
    )
    assert abs(rust_mm["q_tau"][0] - r_kv["Q50"]) <= 1e-10
    for j in range(4):
        assert abs(rust_mm["beta_loc"][j] - r_kv[f"BL_{j}"]) <= 1e-10
        assert abs(rust_mm["gamma_scale"][j] - r_kv[f"GS_{j}"]) <= 1e-10
        assert abs(rust_mm["beta_q"][j] - r_kv[f"BQ_{j}"]) <= 1e-10


def test_ivqreg2_and_qregpd_endogenous_recovery(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(777)
    n = 700
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    v = 0.78 * u + 0.62 * rng.normal(size=n)
    d = 0.3 + 0.95 * z + 0.4 * x + v
    y = 1.0 + 1.5 * d - 0.7 * x + u

    # Naive OLS/median QR is severely biased above 1.5
    naive_beta = float(np.linalg.lstsq(np.column_stack([d, x, np.ones(n)]), y, rcond=None)[0][0])
    assert naive_beta > 1.85

    iv_csv = tmp_path / "iv.csv"
    with iv_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "d", "x", "z"])
        for i in range(n):
            w.writerow([float(y[i]), float(d[i]), float(x[i]), float(z[i])])

    for method in ("iqr", "smoothed"):
        out = json.loads(
            subprocess.check_output(
                [
                    str(RUST_BIN),
                    "ivqreg2",
                    "--input",
                    str(iv_csv),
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
                    method,
                ],
                text=True,
            )
        )
        assert abs(out["alpha"][0] - 1.5) < 0.16, f"{method}: alpha={out['alpha'][0]}"
        assert out["dual"]["ci_low"][0] <= 1.5 <= out["dual"]["ci_high"][0]

    # Nonadditive panel DGP for qregpd
    n_units = 150
    t_per = 6
    pd_csv = tmp_path / "panel_pd.csv"
    with pd_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "d", "x", "id"])
        for uid in range(n_units):
            alpha_i = rng.normal()
            for _ in range(t_per):
                xi = 0.25 * alpha_i + rng.normal()
                di = 0.75 * alpha_i + rng.normal()
                yi = 0.4 + 1.35 * di - 0.5 * xi + (0.6 + 0.3 * abs(alpha_i)) * (0.4 * alpha_i + rng.normal())
                w.writerow([float(yi), float(di), float(xi), uid])

    pd_out = json.loads(
        subprocess.check_output(
            [
                str(RUST_BIN),
                "qregpd",
                "--input",
                str(pd_csv),
                "--y",
                "y",
                "--d",
                "d",
                "--x",
                "x",
                "--id",
                "id",
                "--tau",
                "0.5",
                "--solver",
                "both",
                "--chains",
                "4",
                "--burn",
                "250",
                "--draws",
                "600",
            ],
            text=True,
        )
    )
    assert abs(pd_out["theta"][0] - 1.35) < 0.22
    assert abs(pd_out["theta_smoothed"][0] - 1.35) < 0.22
    assert pd_out["mcmc_rhat_max"] < 1.25


def test_malformed_and_truncated_input_guards(tmp_path: pathlib.Path) -> None:
    bad_file = tmp_path / "bad_magic.bin"
    bad_file.write_bytes(b"NOTVALID" + b"\x00" * 64)
    for binary_cmd in ([str(SILICON_BIN)], [str(C_BIN)], [str(RUST_BIN), "bench-bin"]):
        proc = subprocess.run([*binary_cmd, str(bad_file)], check=False, capture_output=True, text=True)
        assert proc.returncode != 0

    trunc_file = tmp_path / "truncated.bin"
    src = (ROOT / "data" / "mmqreg_odd_1k.bin").read_bytes()
    trunc_file.write_bytes(src[:128])
    for binary_cmd in ([str(SILICON_BIN)], [str(C_BIN)], [str(RUST_BIN), "bench-bin"]):
        proc = subprocess.run([*binary_cmd, str(trunc_file)], check=False, capture_output=True, text=True)
        assert proc.returncode != 0

    taus, y, x, fe1, fe2, cl = _read_mmqreg_bin(ROOT / "data" / "mmqreg_odd_1k.bin")
    n = len(y)
    k, q = x.shape[0], len(taus)
    g1 = int(fe1.max()) + 1
    g2 = int(fe2.max()) + 1
    gcl = int(cl.max()) + 1
    hdr = struct.pack("<8s7Q", b"MMQREG01", n, k, q, g1, g2, gcl, 500)

    def write_case(
        name: str,
        t_arr: np.ndarray,
        y_arr: np.ndarray,
        x_arr: np.ndarray,
        f1_arr: np.ndarray,
    ) -> pathlib.Path:
        p = tmp_path / name
        p.write_bytes(
            hdr
            + t_arr.astype("<f8").tobytes()
            + y_arr.astype("<f8").tobytes()
            + x_arr.astype("<f8").tobytes()
            + f1_arr.astype("<u4").tobytes()
            + fe2.astype("<u4").tobytes()
            + cl.astype("<u4").tobytes()
        )
        return p

    y_nan = y.copy()
    y_nan[17] = np.nan
    x_nan = x.copy()
    x_nan[1, 42] = np.nan
    t_nan = taus.copy()
    t_nan[0] = np.nan
    t_oob = taus.copy()
    t_oob[1] = 1.25
    fe1_oob = fe1.copy()
    fe1_oob[3] = g1 + 5
    x_sing = x.copy()
    x_sing[1, :] = x_sing[0, :]

    # Non-positive scale trigger: negative residual dispersion slope across x[0]
    y_neg_sig = y.copy()
    x_neg_sig = x.copy()
    x_neg_sig[0, 5:15] = 15.0
    y_neg_sig[5:15] = 10.5
    x_neg_sig[0, 15:25] = -15.0
    y_neg_sig[15:25] = y_neg_sig[15:25] + 25.0

    cases = [
        write_case("nan_y.bin", taus, y_nan, x, fe1),
        write_case("nan_x.bin", taus, y, x_nan, fe1),
        write_case("nan_tau.bin", t_nan, y, x, fe1),
        write_case("oob_tau.bin", t_oob, y, x, fe1),
        write_case("oob_fe1.bin", taus, y, x, fe1_oob),
        write_case("singular_x.bin", taus, y, x_sing, fe1),
        write_case("neg_scale.bin", taus, y_neg_sig, x_neg_sig, fe1),
    ]
    for case_path in cases:
        for binary_cmd in ([str(SILICON_BIN)], [str(C_BIN)], [str(RUST_BIN), "bench-bin"]):
            proc = subprocess.run([*binary_cmd, str(case_path)], check=False, capture_output=True, text=True)
            assert proc.returncode > 0, f"{binary_cmd} crashed/accepted {case_path.name} (rc={proc.returncode})"

    # Integer-overflow & huge-cardinality headers (must exit > 0 cleanly, never SIGSEGV/panic!)
    overflow_specs = [
        ("overflow_kn.bin", struct.pack("<8s7Q", b"MMQREG01", 4, 1 << 61, 1, 1, 1, 1, 1) + b"\x00" * 88),
        ("overflow_q.bin", struct.pack("<8s7Q", b"MMQREG01", 4, 1, 1 << 61, 1, 1, 1, 1) + b"\x00" * 120),
        ("overflow_n.bin", struct.pack("<8s7Q", b"MMQREG01", 1 << 61, 1, 1, 1, 1, 1, 1) + b"\x00" * 88),
        (
            "overflow_g1.bin",
            struct.pack("<8s7Q", b"MMQREG01", 4, 1, 1, 1 << 61, 1, 1, 1)
            + np.array([0.5], dtype="<f8").tobytes()
            + np.zeros(4, dtype="<f8").tobytes()
            + np.zeros(4, dtype="<f8").tobytes()
            + np.zeros(12, dtype="<u4").tobytes(),
        ),
        (
            "overflow_gcl.bin",
            struct.pack("<8s7Q", b"MMQREG01", 4, 1, 1, 1, 1, 1 << 61, 1)
            + np.array([0.5], dtype="<f8").tobytes()
            + np.zeros(4, dtype="<f8").tobytes()
            + np.zeros(4, dtype="<f8").tobytes()
            + np.zeros(12, dtype="<u4").tobytes(),
        ),
    ]
    for name, raw_bytes in overflow_specs:
        ov_path = tmp_path / name
        ov_path.write_bytes(raw_bytes)
        for binary_cmd in ([str(SILICON_BIN)], [str(C_BIN)], [str(RUST_BIN), "bench-bin"]):
            proc = subprocess.run([*binary_cmd, str(ov_path)], check=False, capture_output=True, text=True)
            assert proc.returncode > 0, (
                f"{binary_cmd} crashed/accepted overflow header {name} (rc={proc.returncode})"
            )


def test_real_nlswork_parity_rust_vs_r_fixest() -> None:
    nls_csv = ROOT / "data" / "nlswork.csv"
    assert nls_csv.is_file()
    rust_out = json.loads(
        subprocess.check_output(
            [
                str(RUST_BIN),
                "mmqreg",
                "--input",
                str(nls_csv),
                "--y",
                "ln_wage",
                "--x",
                "ttl_exp,tenure,msp,south,not_smsa",
                "--fe",
                "ind_code,year",
                "--cluster",
                "idcode",
                "--taus",
                "0.1,0.5,0.9",
                "--vce",
                "crv1",
            ],
            text=True,
        )
    )
    assert rust_out["n_raw_rows"] == 28534
    assert rust_out["n_missing_dropped"] == 793
    assert rust_out["n_eff"] == 27741
    assert rust_out["n_quantile_crossings"] == 0

    r_out = subprocess.check_output(
        [
            "Rscript",
            "-e",
            f"""
            suppressPackageStartupMessages(library(fixest))
            df <- read.csv("{nls_csv}")
            cols <- c("ln_wage", "ttl_exp", "tenure", "msp", "south", "not_smsa", "ind_code", "year", "idcode")
            df <- df[complete.cases(df[, cols]), ]
            m_loc <- feols(ln_wage ~ ttl_exp + tenure + msp + south + not_smsa | ind_code + year, data=df, fixef.tol=1e-11)
            e1 <- resid(m_loc)
            df$abs_e1 <- abs(e1)
            m_sc <- feols(abs_e1 ~ ttl_exp + tenure + msp + south + not_smsa | ind_code + year, data=df, fixef.tol=1e-11)
            e2 <- resid(m_sc)
            sig <- df$abs_e1 - e2
            u <- e1 / sig
            q50 <- as.numeric(quantile(u, 0.5, type=7))
            b_loc <- coef(m_loc)
            g_sc <- coef(m_sc)
            for (j in seq_along(b_loc)) {{
              cat(sprintf("BL_%d=%.12f\\nGS_%d=%.12f\\nBQ50_%d=%.12f\\n", j-1, b_loc[j], j-1, g_sc[j], j-1, b_loc[j] + q50*g_sc[j]))
            }}
            """,
        ],
        text=True,
    )
    r_kv = parse_kv(r_out)
    for j in range(5):
        assert abs(rust_out["beta_loc"][j] - r_kv[f"BL_{j}"]) <= 1e-10
        assert abs(rust_out["gamma_scale"][j] - r_kv[f"GS_{j}"]) <= 1e-10
        assert abs(rust_out["beta_q"][5 + j] - r_kv[f"BQ50_{j}"]) <= 1e-10
