"""Unified 5-way benchmark & parity receipt runner for mmqreg-rs (Silicon, C -O3, Rust, R, Python)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DATA_DIR = ROOT / "data"
OUTPUT_JSON = ROOT / "benchmarks" / "results.json"
MAXRSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


def parse_kv(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        try:
            out[k.strip()] = float(v.strip())
        except ValueError:
            pass
    return out


def run_timed(cmd: list[str], warmup: int, repeats: int) -> dict[str, Any]:
    last_stdout = ""
    for _ in range(max(1, warmup)):
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        last_stdout = res.stdout

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)
        last_stdout = res.stdout

    rss_res = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
    m = MAXRSS_RE.search(rss_res.stderr)
    if not m:
        raise RuntimeError(f"Failed to parse maxrss from /usr/bin/time -l:\n{rss_res.stderr}")
    maxrss_bytes = int(m.group(1))
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
        "peak_rss_mib": round(maxrss_bytes / (1024 * 1024), 3),
        "kv": parse_kv(last_stdout),
    }


def count_disassembly_insns(binary_path: pathlib.Path) -> tuple[int, int]:
    dis = subprocess.check_output(["otool", "-tvj", str(binary_path)], text=True)
    lines = dis.splitlines()
    insns = sum(1 for ln in lines if re.match(r"^[0-9a-f]{16}\t", ln))
    neon_insns = sum(1 for ln in lines if ".2d" in ln)
    return insns, neon_insns


def read_mmqreg_bin(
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mmqreg-rs 5-way scale benchmark")
    parser.add_argument("--out", "--output", dest="output", type=pathlib.Path, default=OUTPUT_JSON)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run full benchmark into a temporary receipt without overwriting benchmarks/results.json",
    )
    args = parser.parse_args()

    silicon_bin = BUILD_DIR / "silicon_mmqreg"
    c_bin = BUILD_DIR / "c_mmqreg"
    rust_bin = ROOT / "target" / "release" / "mmqreg"
    dataset = DATA_DIR / "mmqreg_scale_50k.bin"

    for req in (silicon_bin, c_bin, rust_bin, dataset):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required benchmark artifact: {req}")

    print("[bench] Running Silicon ARM64+NEON, C -O3, and Pure Rust on mmqreg_scale_50k.bin...")
    si_res = run_timed([str(silicon_bin), str(dataset)], warmup=2, repeats=7)
    c_res = run_timed([str(c_bin), str(dataset)], warmup=2, repeats=7)
    rs_res = run_timed([str(rust_bin), "bench-bin", str(dataset)], warmup=2, repeats=7)

    compare_keys = [k for k in c_res["kv"] if k in si_res["kv"] and k not in {"TICKS_TOTAL", "CNTFRQ"}]
    abs_diffs = []
    rel_diffs = []
    for k in compare_keys:
        for ref_val in (c_res["kv"][k], rs_res["kv"][k]):
            ad = abs(si_res["kv"][k] - ref_val)
            rd = ad / max(1.0, abs(ref_val))
            abs_diffs.append(ad)
            rel_diffs.append(rd)
    max_abs_diff = max(abs_diffs)
    max_rel_diff = max(rel_diffs)

    taus, y, x, fe1, fe2, cl = read_mmqreg_bin(dataset)
    n = len(y)
    k_cols = x.shape[0]
    q_cnt = len(taus)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        csv_path = tmp / "scale_50k.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            cols = ["y", "fe1", "fe2", "cl", *[f"x{j}" for j in range(k_cols)]]
            writer.writerow(cols)
            for i in range(n):
                writer.writerow(
                    [float(y[i]), int(fe1[i]), int(fe2[i]), int(cl[i]), *[float(x[j, i]) for j in range(k_cols)]]
                )

        r_script = tmp / "bench_r.R"
        r_script.write_text(
            f"""
suppressPackageStartupMessages(library(fixest))
df <- read.csv("{csv_path}")
m_loc <- feols(y ~ x0 + x1 + x2 + x3 + x4 + x5 | fe1 + fe2, data=df, cluster=~cl, nthreads=1)
e1 <- resid(m_loc)
df$abs_e1 <- abs(e1)
m_sc <- feols(abs_e1 ~ x0 + x1 + x2 + x3 + x4 + x5 | fe1 + fe2, data=df, cluster=~cl, nthreads=1)
e2 <- resid(m_sc)
sig <- df$abs_e1 - e2
u <- e1 / sig
taus <- c(0.1, 0.5, 0.9)
b_loc <- coef(m_loc)
g_sc <- coef(m_sc)
h <- bw.nrd0(u)
for (qi in seq_along(taus)) {{
  qt <- as.numeric(quantile(u, taus[qi], type=7))
  fq <- mean(dnorm((u - qt) / h)) / h
  bq <- b_loc + qt * g_sc
  if (qi == 1) cat(sprintf("BETA_0_0=%.12f\\nFQ_0=%.12f\\n", bq[1], fq))
}}
""",
            encoding="utf-8",
        )
        print("[bench] Running R fixest::feols (2-way HDFE location-scale mmqreg, nthreads=1) on 50k workload...")
        r_res = run_timed(["Rscript", str(r_script)], warmup=1, repeats=3)

        py_script = tmp / "bench_py.py"
        py_script.write_text(
            f"""
import struct
import numpy as np

raw = open("{dataset}", "rb").read()
_, n, k, q, g1, g2, gcl, max_it = struct.unpack("<8s7Q", raw[:64])
off = 64
taus = np.frombuffer(raw, dtype="<f8", count=q, offset=off)
off += q * 8
y = np.frombuffer(raw, dtype="<f8", count=n, offset=off)
off += n * 8
x = np.frombuffer(raw, dtype="<f8", count=k * n, offset=off).reshape(k, n)
off += k * n * 8
fe1 = np.frombuffer(raw, dtype="<u4", count=n, offset=off)
off += n * 4
fe2 = np.frombuffer(raw, dtype="<u4", count=n, offset=off)
off += n * 4
cl = np.frombuffer(raw, dtype="<u4", count=n, offset=off)

inv1 = 1.0 / np.bincount(fe1, minlength=g1)
inv2 = 1.0 / np.bincount(fe2, minlength=g2)

def map_cols(mat):
    for _ in range(max_it):
        mx = 0.0
        for c in range(mat.shape[0]):
            col = mat[c]
            m1 = np.bincount(fe1, weights=col, minlength=g1) * inv1
            mx = max(mx, float(np.max(np.abs(m1))))
            col -= m1[fe1]
            m2 = np.bincount(fe2, weights=col, minlength=g2) * inv2
            mx = max(mx, float(np.max(np.abs(m2))))
            col -= m2[fe2]
            m1b = np.bincount(fe1, weights=col, minlength=g1) * inv1
            mx = max(mx, float(np.max(np.abs(m1b))))
            col -= m1b[fe1]
        if mx <= 1e-11:
            break

mat = np.vstack([x.copy(), y[None, :].copy()])
map_cols(mat)
xdm = mat[:k].T
ydm = mat[k]
xtx_inv = np.linalg.inv(xdm.T @ xdm)
beta_loc = xtx_inv @ (xdm.T @ ydm)
e1 = ydm - xdm @ beta_loc
abs_e1 = np.abs(e1)
abs_dm = abs_e1[None, :].copy()
map_cols(abs_dm)
gamma_sc = xtx_inv @ (xdm.T @ abs_dm[0])
e2 = abs_dm[0] - xdm @ gamma_sc
sig = abs_e1 - e2
u = e1 / sig
inv_sig = 1.0 / sig
inv_sig_dm = inv_sig[None, :].copy()
map_cols(inv_sig_dm)
p_hat = inv_sig - inv_sig_dm[0]
v_bar = (xdm.T @ inv_sig) / n
sd = float(np.std(u, ddof=1))
iqr_s = float(np.percentile(u, 75) - np.percentile(u, 25)) / 1.3489795003921634
bw = 0.9 * min(sd, iqr_s) * (n ** -0.2)
xi1 = (xdm @ xtx_inv) * e1[:, None]
xi2 = (xdm @ xtx_inv) * e2[:, None]
v_xi1 = xi1 @ v_bar
v_xi2 = xi2 @ v_bar
qt = float(np.quantile(u, taus[0]))
z = (u - qt) / bw
fq = float(np.mean(0.3989422804014327 * np.exp(-0.5 * z * z)) / bw)
b0 = beta_loc + qt * gamma_sc
print(f"BETA_0_0={{b0[0]:.12f}}")
""",
            encoding="utf-8",
        )
        print("[bench] Running Python NumPy baseline on 50k scale workload...")
        py_res = run_timed([sys.executable, str(py_script)], warmup=1, repeats=3)

    insns, neon_insns = count_disassembly_insns(silicon_bin)
    bin_bytes = silicon_bin.stat().st_size

    payload = {
        "repo": "mmqreg-rs",
        "crate": "mmqreg",
        "domain": "econometrics",
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "primary_host": "m5",
        "dataset": {
            "name": "mmqreg_scale_50k",
            "n_obs": n,
            "n_features": k_cols,
            "n_quantiles": q_cnt,
            "threads": 1,
        },
        "engines": {
            "rust_m5": {
                "median_ms": rs_res["median_ms"],
                "scale_ms_median": rs_res["median_ms"],
                "peak_rss_mib": rs_res["peak_rss_mib"],
            },
            "silicon_m5": {
                "median_ms": si_res["median_ms"],
                "scale_ms_median": si_res["median_ms"],
                "peak_rss_mib": si_res["peak_rss_mib"],
            },
            "c_m5": {
                "median_ms": c_res["median_ms"],
                "scale_ms_median": c_res["median_ms"],
                "peak_rss_mib": c_res["peak_rss_mib"],
            },
            "python_m5": {
                "median_ms": py_res["median_ms"],
                "scale_ms_median": py_res["median_ms"],
                "peak_rss_mib": py_res["peak_rss_mib"],
            },
            "r_m5": {
                "median_ms": r_res["median_ms"],
                "scale_ms_median": r_res["median_ms"],
                "peak_rss_mib": r_res["peak_rss_mib"],
            },
        },
        "workloads": {
            "scale": {
                "raw_arm64": {
                    "median_ms": si_res["median_ms"],
                    "peak_rss_mib": si_res["peak_rss_mib"],
                },
                "rust": {
                    "median_ms": rs_res["median_ms"],
                    "peak_rss_mib": rs_res["peak_rss_mib"],
                },
                "c_o3": {
                    "median_ms": c_res["median_ms"],
                    "peak_rss_mib": c_res["peak_rss_mib"],
                },
                "python": {
                    "median_ms": py_res["median_ms"],
                    "peak_rss_mib": py_res["peak_rss_mib"],
                },
                "r": {
                    "median_ms": r_res["median_ms"],
                    "peak_rss_mib": r_res["peak_rss_mib"],
                },
            }
        },
        "speedups": {
            "rust_vs_python": round(py_res["median_ms"] / rs_res["median_ms"], 2),
            "rust_vs_r": round(r_res["median_ms"] / rs_res["median_ms"], 2),
            "silicon_vs_python": round(py_res["median_ms"] / si_res["median_ms"], 2),
            "silicon_vs_r": round(r_res["median_ms"] / si_res["median_ms"], 2),
            "silicon_vs_c": round(c_res["median_ms"] / si_res["median_ms"], 2),
        },
        "parity": {
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
        },
        "silicon": {
            "binary_bytes": bin_bytes,
            "binary_kib": round(bin_bytes / 1024.0, 2),
            "instructions": insns,
            "neon_instructions": neon_insns,
        },
    }

    if args.check:
        with tempfile.TemporaryDirectory() as tmp_out_dir:
            tmp_out = pathlib.Path(tmp_out_dir) / "results.json"
            tmp_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            check_data = json.loads(tmp_out.read_text(encoding="utf-8"))
            for eng, vals in check_data["engines"].items():
                ms = vals["median_ms"]
                if not (np.isfinite(ms) and ms > 0.0):
                    raise RuntimeError(f"Invalid live timing for {eng}: {ms}")
            if not (np.isfinite(max_abs_diff) and max_abs_diff <= 1e-10):
                raise RuntimeError(f"Parity max_abs_diff={max_abs_diff} > 1e-10")
        committed = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        for eng in payload["engines"]:
            if eng not in committed.get("engines", {}):
                raise RuntimeError(f"Committed results.json missing engine {eng}")
        print(f"[check] Live benchmark & committed {OUTPUT_JSON} verified (max_abs_diff={max_abs_diff:.3e})")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.chmod(args.output, 0o644)
        print(f"[bench] Wrote {args.output}")

    print(
        f"  Silicon={si_res['median_ms']}ms | Rust={rs_res['median_ms']}ms | C={c_res['median_ms']}ms | "
        f"Python={py_res['median_ms']}ms | R={r_res['median_ms']}ms"
    )
    print(f"  Parity max_abs_diff={max_abs_diff:.3e}, max_rel_diff={max_rel_diff:.3e}")


if __name__ == "__main__":
    main()
