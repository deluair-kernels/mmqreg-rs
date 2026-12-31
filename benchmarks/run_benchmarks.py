"""Unified SOTA v2 multi-engine benchmark & parity suite for mmqreg-rs.

Compares Pure Rust (1-thread & multi-thread), Apple Silicon ARM64+NEON Mach-O,
symmetric C (-O3 -mcpu=native), Python 3.12 (NumPy/SciPy/statsmodels), R 4.6.2
(fixest/quantreg), and StataNow 19.5 SE (reghdfe + Mata / qreg) on real public
empirical datasets (NLSW nlswork, SIPP 1991 401(k), Chilean manufacturing plants)
and a 200,000-row empirical-distribution HDFE stress workload.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shutil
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
STATA_BIN = pathlib.Path(
    os.environ.get("STATA_BIN", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
)
RSCRIPT_BIN = os.environ.get("RSCRIPT_BIN", shutil.which("Rscript") or "/opt/homebrew/bin/Rscript")
PYTHON_BIN = os.environ.get(
    "SOTA_PYTHON",
    "/tmp/sota-venv/bin/python" if pathlib.Path("/tmp/sota-venv/bin/python").is_file() else sys.executable,
)
MAXRSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)
MAGIC = b"MMQREG01"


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


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure_peak_rss_mib(cmd: list[str], cwd: pathlib.Path | None = None) -> float:
    rss_res = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=True,
    )
    m = MAXRSS_RE.search(rss_res.stderr)
    if not m:
        raise RuntimeError(f"Failed to parse maxrss from /usr/bin/time -l:\n{rss_res.stderr}")
    return round(int(m.group(1)) / (1024 * 1024), 3)


def run_wall_timed(
    cmd: list[str], warmup: int, repeats: int, cwd: pathlib.Path | None = None
) -> dict[str, Any]:
    last_stdout = ""
    for _ in range(max(1, warmup)):
        res = subprocess.run(
            cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=True
        )
        last_stdout = res.stdout

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        res = subprocess.run(
            cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=True
        )
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)
        last_stdout = res.stdout

    rss_mib = measure_peak_rss_mib(cmd, cwd=cwd)
    return {
        "wall_median_ms": round(statistics.median(times_ms), 4),
        "wall_min_ms": round(min(times_ms), 4),
        "wall_max_ms": round(max(times_ms), 4),
        "peak_rss_mib": rss_mib,
        "stdout": last_stdout,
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


def write_mmqreg_bin(
    path: pathlib.Path,
    taus: list[float],
    y: np.ndarray,
    x: np.ndarray,
    fe1: np.ndarray,
    fe2: np.ndarray,
    cl: np.ndarray,
    max_iters: int = 500,
) -> None:
    n = len(y)
    k = x.shape[0]
    q = len(taus)
    g1 = int(fe1.max()) + 1
    g2 = int(fe2.max()) + 1
    gcl = int(cl.max()) + 1
    hdr = struct.pack("<8s7Q", MAGIC, n, k, q, g1, g2, gcl, max_iters)
    payload = (
        np.asarray(taus, dtype="<f8").tobytes()
        + np.asarray(y, dtype="<f8").tobytes()
        + np.asarray(x, dtype="<f8").tobytes()
        + np.asarray(fe1, dtype="<u4").tobytes()
        + np.asarray(fe2, dtype="<u4").tobytes()
        + np.asarray(cl, dtype="<u4").tobytes()
    )
    path.write_bytes(hdr + payload)


def load_nlswork_clean() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    x_names = ["ttl_exp", "tenure", "msp", "south", "not_smsa"]
    y_list: list[float] = []
    x_lists: list[list[float]] = [[] for _ in x_names]
    ind_raw: list[int] = []
    yr_raw: list[int] = []
    id_raw: list[int] = []
    with (DATA_DIR / "nlswork.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vals = [row["ln_wage"], *(row[c] for c in x_names), row["ind_code"], row["year"], row["idcode"]]
            if any(v is None or v.strip() == "" or v.strip() == "." for v in vals):
                continue
            y_list.append(float(vals[0]))
            for j, v in enumerate(vals[1 : 1 + len(x_names)]):
                x_lists[j].append(float(v))
            ind_raw.append(int(float(vals[6])))
            yr_raw.append(int(float(vals[7])))
            id_raw.append(int(float(vals[8])))

    def remap(arr: list[int]) -> np.ndarray:
        uniq = sorted(set(arr))
        mp = {v: i for i, v in enumerate(uniq)}
        return np.array([mp[v] for v in arr], dtype=np.uint32)

    y = np.array(y_list, dtype=np.float64)
    x = np.array(x_lists, dtype=np.float64)
    return y, x, remap(ind_raw), remap(yr_raw), remap(id_raw), x_names


def build_nlswork_200k_stress(
    y_base: np.ndarray, x_base: np.ndarray, tmp: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """Deterministically expand real nlswork marginal/conditional structure to N=200,000 with 2-way HDFE."""
    rng = np.random.default_rng(20260401)
    n_target = 200_000
    n_base = len(y_base)
    k = x_base.shape[0]
    taus = [0.10, 0.25, 0.50, 0.75, 0.90]
    g1, g2, gcl = 2000, 150, 500

    idx = rng.integers(0, n_base, size=n_target)
    fe1 = rng.integers(0, g1, size=n_target, dtype=np.uint32)
    fe2 = rng.integers(0, g2, size=n_target, dtype=np.uint32)
    cl = (fe1 % gcl).astype(np.uint32)

    fe1_eff = rng.normal(0.0, 0.12, size=g1)
    fe2_eff = rng.normal(0.0, 0.08, size=g2)

    x_out = x_base[:, idx].copy()
    # Add tiny orthogonal within-strata jitter on continuous regressors (ttl_exp, tenure)
    x_out[0, :] = np.maximum(0.0, x_out[0, :] + rng.normal(0.0, 0.15, size=n_target))
    x_out[1, :] = np.maximum(0.0, x_out[1, :] + rng.normal(0.0, 0.10, size=n_target))
    y_out = y_base[idx] + fe1_eff[fe1] + fe2_eff[fe2]

    bin_path = tmp / "nlswork_scale_200k.bin"
    write_mmqreg_bin(bin_path, taus, y_out, x_out, fe1, fe2, cl)

    csv_path = tmp / "nlswork_scale_200k.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "fe1", "fe2", "cl", *[f"x{j}" for j in range(k)]])
        for i in range(n_target):
            w.writerow(
                [
                    f"{y_out[i]:.17g}",
                    int(fe1[i]),
                    int(fe2[i]),
                    int(cl[i]),
                    *[f"{x_out[j, i]:.17g}" for j in range(k)],
                ]
            )
    return bin_path, csv_path


def write_bin_to_csv(bin_path: pathlib.Path, csv_path: pathlib.Path) -> tuple[int, int, list[float]]:
    taus, y, x, fe1, fe2, cl = read_mmqreg_bin(bin_path)
    n = len(y)
    k = x.shape[0]
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "fe1", "fe2", "cl", *[f"x{j}" for j in range(k)]])
        for i in range(n):
            w.writerow(
                [
                    f"{y[i]:.15g}",
                    int(fe1[i]),
                    int(fe2[i]),
                    int(cl[i]),
                    *[f"{x[j, i]:.15g}" for j in range(k)],
                ]
            )
    return n, k, [float(t) for t in taus]


def run_python_mmqreg_bench(
    bin_path: pathlib.Path, iters: int, warmup: int, tmp: pathlib.Path
) -> dict[str, Any]:
    py_script = tmp / f"bench_py_{bin_path.stem}.py"
    py_script.write_text(
        f"""
import statistics, struct, time
import numpy as np

raw = open({str(bin_path)!r}, "rb").read()
_, n, k, q, g1, g2, gcl, max_it = struct.unpack("<8s7Q", raw[:64])
off = 64
taus = np.frombuffer(raw, dtype="<f8", count=q, offset=off).copy()
off += q * 8
y_in = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
off += n * 8
x_in = np.frombuffer(raw, dtype="<f8", count=k * n, offset=off).reshape(k, n).copy()
off += k * n * 8
fe1_in = np.frombuffer(raw, dtype="<u4", count=n, offset=off).copy()
off += n * 4
fe2_in = np.frombuffer(raw, dtype="<u4", count=n, offset=off).copy()
off += n * 4
cl_in = np.frombuffer(raw, dtype="<u4", count=n, offset=off).copy()

def kernel():
    active = np.ones(n, dtype=bool)
    while True:
        c1 = np.bincount(fe1_in[active], minlength=g1)
        c2 = np.bincount(fe2_in[active], minlength=g2)
        keep = active & (c1[fe1_in] > 1) & (c2[fe2_in] > 1)
        if np.array_equal(keep, active):
            break
        active = keep
    n_eff = int(active.sum())
    _, fe1 = np.unique(fe1_in[active], return_inverse=True)
    _, fe2 = np.unique(fe2_in[active], return_inverse=True)
    _, cl = np.unique(cl_in[active], return_inverse=True)
    g1a = int(fe1.max()) + 1
    g2a = int(fe2.max()) + 1
    gcla = int(cl.max()) + 1
    inv1 = 1.0 / np.bincount(fe1, minlength=g1a)
    inv2 = 1.0 / np.bincount(fe2, minlength=g2a)

    # Union-find connected components for exact df_a
    parent = list(range(g1a + g2a))
    n_comp = g1a + g2a
    for u0, v0 in zip(fe1.tolist(), (fe2 + g1a).tolist()):
        ru = u0
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = parent[ru]
        rv = v0
        while parent[rv] != rv:
            parent[rv] = parent[parent[rv]]
            rv = parent[rv]
        if ru != rv:
            parent[rv] = ru
            n_comp -= 1
    df_a = g1a + g2a - n_comp

    def is_nested(f_arr, g_cnt):
        seen = np.full(g_cnt, -1, dtype=np.int64)
        for fg, cid in zip(f_arr.tolist(), cl.tolist()):
            if seen[fg] == -1:
                seen[fg] = cid
            elif seen[fg] != cid:
                return False
        return True
    n1 = is_nested(fe1, g1a)
    n2 = is_nested(fe2, g2a)
    df_a_nn = 0 if (n1 and n2) else (df_a if (not n1 and not n2) else (g1a if not n1 else g2a))

    def map_cols(mat):
        for _ in range(max_it):
            mx = 0.0
            for c in range(mat.shape[0]):
                col = mat[c]
                m1 = np.bincount(fe1, weights=col, minlength=g1a) * inv1
                mx = max(mx, float(np.max(np.abs(m1))))
                col -= m1[fe1]
                m2 = np.bincount(fe2, weights=col, minlength=g2a) * inv2
                mx = max(mx, float(np.max(np.abs(m2))))
                col -= m2[fe2]
                m1b = np.bincount(fe1, weights=col, minlength=g1a) * inv1
                mx = max(mx, float(np.max(np.abs(m1b))))
                col -= m1b[fe1]
            if mx <= 1e-11:
                break

    mat = np.vstack([x_in[:, active].copy(), y_in[active][None, :].copy()])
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
    v_bar = (xdm.T @ inv_sig) / n_eff
    u_s = np.sort(u)
    sd = float(np.std(u, ddof=1))
    iqr_s = float(np.quantile(u_s, 0.75) - np.quantile(u_s, 0.25)) / 1.3489795003921634
    bw = 0.9 * (iqr_s if 0.0 < iqr_s < sd else sd) * (n_eff ** -0.2)
    x_inv = xdm @ xtx_inv
    xdot_v = x_inv @ v_bar
    t1 = (p_hat / n_eff + xdot_v) * e1
    t2 = (p_hat / n_eff + xdot_v) * e2
    scale_hc1 = n_eff / (n_eff - k - df_a)
    scale_cl = (gcla / (gcla - 1.0)) * ((n_eff - 1.0) / (n_eff - k - df_a_nn))
    out = {{"BETA_LOC": beta_loc, "GAMMA": gamma_sc, "BW": bw, "Q": [], "F": [], "BQ": [], "HC1": [], "CRV1": []}}
    for tau in taus:
        qt = float(np.quantile(u_s, tau))
        z = (u - qt) / bw
        fq = float(np.mean(0.3989422804014327 * np.exp(-0.5 * z * z)) / bw)
        xiq = ((tau - (u <= qt).astype(np.float64)) / (n_eff * fq)) - t1 - qt * t2
        psi = x_inv * (e1 + qt * e2)[:, None] + xiq[:, None] * gamma_sc[None, :]
        se_h = np.sqrt(np.maximum(0.0, scale_hc1 * np.sum(psi * psi, axis=0)))
        cl_s = np.zeros((gcla, k), dtype=np.float64)
        np.add.at(cl_s, cl, psi)
        se_c = np.sqrt(np.maximum(0.0, scale_cl * np.sum(cl_s * cl_s, axis=0)))
        out["Q"].append(qt)
        out["F"].append(fq)
        out["BQ"].append(beta_loc + qt * gamma_sc)
        out["HC1"].append(se_h)
        out["CRV1"].append(se_c)
    return out

for _ in range({warmup}):
    kernel()
times = []
last = None
for _ in range({iters}):
    t0 = time.perf_counter_ns()
    last = kernel()
    times.append((time.perf_counter_ns() - t0) / 1e6)
print(f"BENCH_MEDIAN_MS={{statistics.median(times):.6f}}")
print(f"BANDWIDTH={{last['BW']:.12f}}")
for j in range(k):
    print(f"BETA_LOC_{{j}}={{last['BETA_LOC'][j]:.12f}}")
    print(f"GAMMA_{{j}}={{last['GAMMA'][j]:.12f}}")
for qi in range(q):
    print(f"Q_{{qi}}={{last['Q'][qi]:.12f}}")
    print(f"F_{{qi}}={{last['F'][qi]:.12f}}")
    for j in range(k):
        print(f"BETA_{{qi}}_{{j}}={{last['BQ'][qi][j]:.12f}}")
        print(f"SE_HC1_{{qi}}_{{j}}={{last['HC1'][qi][j]:.12f}}")
        print(f"SE_CRV1_{{qi}}_{{j}}={{last['CRV1'][qi][j]:.12f}}")
""",
        encoding="utf-8",
    )
    inproc = subprocess.check_output([PYTHON_BIN, str(py_script)], text=True)
    kv = parse_kv(inproc)

    # Separate 1-iter script for clean wall-clock + RSS measurement
    py_wall = tmp / f"bench_py_wall_{bin_path.stem}.py"
    py_wall.write_text(
        py_script.read_text(encoding="utf-8").replace(
            f"for _ in range({warmup}):\n    kernel()\ntimes = []\nlast = None\nfor _ in range({iters}):",
            "times = []\nlast = None\nfor _ in range(1):",
        ),
        encoding="utf-8",
    )
    wall = run_wall_timed([PYTHON_BIN, str(py_wall)], warmup=1, repeats=7)
    return {
        "compute_median_ms": round(kv["BENCH_MEDIAN_MS"], 4),
        "wall_median_ms": wall["wall_median_ms"],
        "peak_rss_mib": wall["peak_rss_mib"],
        "kv": kv,
    }


def run_r_mmqreg_bench(
    csv_path: pathlib.Path,
    k: int,
    taus: list[float],
    iters: int,
    warmup: int,
    tmp: pathlib.Path,
    y_col: str = "y",
    x_cols: list[str] | None = None,
    fe1_col: str = "fe1",
    fe2_col: str = "fe2",
    cl_col: str = "cl",
) -> dict[str, Any]:
    if x_cols is None:
        x_cols = [f"x{j}" for j in range(k)]
    rhs = " + ".join(x_cols)
    tau_vec = ", ".join(str(t) for t in taus)
    x_c_str = ", ".join(f'"{c}"' for c in x_cols)

    r_body = f"""
suppressPackageStartupMessages(library(fixest))
df_raw <- read.csv({str(csv_path)!r})
req_cols <- c("{y_col}", {x_c_str}, "{fe1_col}", "{fe2_col}", "{cl_col}")
df_raw <- df_raw[complete.cases(df_raw[, req_cols]), ]
taus <- c({tau_vec})

run_once <- function() {{
  m_loc <- feols({y_col} ~ {rhs} | {fe1_col} + {fe2_col}, data=df_raw, cluster=~{cl_col}, nthreads=1, fixef.tol=1e-11)
  obs_rm <- m_loc$obs_selection$obsRemoved
  df <- if (is.null(obs_rm)) df_raw else df_raw[obs_rm, ]
  e1 <- resid(m_loc)
  df$abs_e1 <- abs(e1)
  m_sc <- feols(abs_e1 ~ {rhs} | {fe1_col} + {fe2_col}, data=df, cluster=~{cl_col}, nthreads=1, fixef.tol=1e-11)
  e2 <- resid(m_sc)
  sig <- df$abs_e1 - e2
  u <- e1 / sig
  b_loc <- unname(coef(m_loc))
  g_sc <- unname(coef(m_sc))
  n_eff <- nrow(df)
  k_c <- length(b_loc)
  # Demean X and 1/sigma using fixest::demean
  xdm <- as.matrix(demean(df[, c({x_c_str}), drop=FALSE], df[, c("{fe1_col}", "{fe2_col}")], tol=1e-11, nthreads=1))
  inv_sig <- 1.0 / sig
  inv_sig_dm <- as.numeric(demean(inv_sig, df[, c("{fe1_col}", "{fe2_col}")], tol=1e-11, nthreads=1))
  p_hat <- inv_sig - inv_sig_dm
  xtx_inv <- solve(crossprod(xdm))
  v_bar <- as.numeric(crossprod(xdm, inv_sig)) / n_eff
  x_inv <- xdm %*% xtx_inv
  xdot_v <- as.numeric(x_inv %*% v_bar)
  t1 <- (p_hat / n_eff + xdot_v) * e1
  t2 <- (p_hat / n_eff + xdot_v) * e2
  u_s <- sort(u)
  sd_u <- sd(u)
  iqr_s <- as.numeric(quantile(u_s, 0.75, type=7) - quantile(u_s, 0.25, type=7)) / 1.3489795003921634
  sc <- if (iqr_s > 0 && iqr_s < sd_u) iqr_s else sd_u
  bw <- 0.9 * sc * (n_eff ^ (-0.2))
  cl_f <- as.factor(df[["{cl_col}"]])
  gcl <- nlevels(cl_f)
  df_a_tot <- n_eff - k_c - degrees_freedom(m_loc, "resid")
  # Exact non-nested FE DoF matching CRV1 convention
  cl_v <- df[["{cl_col}"]]
  f1_v <- df[["{fe1_col}"]]
  f2_v <- df[["{fe2_col}"]]
  nest1 <- all(tapply(cl_v, f1_v, function(z) length(unique(z)) == 1L))
  nest2 <- all(tapply(cl_v, f2_v, function(z) length(unique(z)) == 1L))
  df_a_nn <- if (nest1 && nest2) 0 else if (!nest1 && !nest2) df_a_tot else if (!nest1) length(unique(f1_v)) else length(unique(f2_v))
  scale_hc1 <- n_eff / (n_eff - k_c - df_a_tot)
  scale_cl <- (gcl / (gcl - 1)) * ((n_eff - 1) / (n_eff - k_c - df_a_nn))
  q_out <- numeric(length(taus))
  f_out <- numeric(length(taus))
  bq_mat <- matrix(0, length(taus), k_c)
  hc1_mat <- matrix(0, length(taus), k_c)
  crv1_mat <- matrix(0, length(taus), k_c)
  for (qi in seq_along(taus)) {{
    tau <- taus[qi]
    qt <- as.numeric(quantile(u_s, tau, type=7))
    fq <- mean(dnorm((u - qt) / bw)) / bw
    xiq <- ((tau - as.numeric(u <= qt)) / (n_eff * fq)) - t1 - qt * t2
    psi <- x_inv * (e1 + qt * e2) + outer(xiq, g_sc)
    hc1_mat[qi, ] <- sqrt(pmax(0, scale_hc1 * colSums(psi * psi)))
    cl_s <- rowsum(psi, cl_f, reorder=FALSE)
    crv1_mat[qi, ] <- sqrt(pmax(0, scale_cl * colSums(cl_s * cl_s)))
    q_out[qi] <- qt
    f_out[qi] <- fq
    bq_mat[qi, ] <- b_loc + qt * g_sc
  }}
  list(b_loc=b_loc, g_sc=g_sc, bw=bw, q_out=q_out, f_out=f_out, bq=bq_mat, hc1=hc1_mat, crv1=crv1_mat)
}}
"""
    r_inproc = tmp / f"bench_r_inproc_{csv_path.stem}.R"
    r_inproc.write_text(
        r_body
        + f"""
for (w in seq_len({warmup})) invisible(run_once())
times <- numeric({iters})
last <- NULL
for (it in seq_len({iters})) {{
  t0 <- proc.time()[["elapsed"]]
  last <- run_once()
  times[it] <- (proc.time()[["elapsed"]] - t0) * 1000.0
}}
cat(sprintf("BENCH_MEDIAN_MS=%.6f\\n", median(times)))
cat(sprintf("BANDWIDTH=%.12f\\n", last$bw))
for (j in seq_along(last$b_loc)) {{
  cat(sprintf("BETA_LOC_%d=%.12f\\n", j - 1, last$b_loc[j]))
  cat(sprintf("GAMMA_%d=%.12f\\n", j - 1, last$g_sc[j]))
}}
for (qi in seq_along(taus)) {{
  cat(sprintf("Q_%d=%.12f\\n", qi - 1, last$q_out[qi]))
  cat(sprintf("F_%d=%.12f\\n", qi - 1, last$f_out[qi]))
  for (j in seq_along(last$b_loc)) {{
    cat(sprintf("BETA_%d_%d=%.12f\\n", qi - 1, j - 1, last$bq[qi, j]))
    cat(sprintf("SE_HC1_%d_%d=%.12f\\n", qi - 1, j - 1, last$hc1[qi, j]))
    cat(sprintf("SE_CRV1_%d_%d=%.12f\\n", qi - 1, j - 1, last$crv1[qi, j]))
  }}
}}
""",
        encoding="utf-8",
    )
    out_txt = subprocess.check_output([RSCRIPT_BIN, str(r_inproc)], text=True)
    kv = parse_kv(out_txt)

    r_wall = tmp / f"bench_r_wall_{csv_path.stem}.R"
    r_wall.write_text(r_body + "\nres <- run_once()\ncat(sprintf('BETA_0_0=%.12f\\n', res$bq[1, 1]))\n", encoding="utf-8")
    wall = run_wall_timed([RSCRIPT_BIN, str(r_wall)], warmup=1, repeats=7)
    return {
        "compute_median_ms": round(kv["BENCH_MEDIAN_MS"], 4),
        "wall_median_ms": wall["wall_median_ms"],
        "peak_rss_mib": wall["peak_rss_mib"],
        "kv": kv,
    }


def run_stata_mmqreg_bench(
    csv_path: pathlib.Path,
    iters: int,
    fe1: str,
    fe2: str,
    cl: str,
    yvar: str,
    x_cols: list[str],
    taus: list[float],
    tmp: pathlib.Path,
) -> dict[str, Any]:
    if not STATA_BIN.is_file():
        return {"available": False}
    do_file = ROOT / "benchmarks" / "bench_stata.do"
    x_str = ":".join(x_cols)
    tau_str = ":".join(str(t) for t in taus)

    # Run inside tmp so Stata writes its log inside tmp
    cmd = [
        str(STATA_BIN),
        "-b",
        "do",
        str(do_file),
        str(csv_path),
        str(iters),
        fe1,
        fe2,
        cl,
        yvar,
        x_str,
        tau_str,
    ]
    subprocess.run(cmd, cwd=str(tmp), check=True, capture_output=True, text=True)
    # Locate the log file written in tmp (Stata names it after the last filename or do-file)
    log_candidates = sorted(tmp.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not log_candidates:
        raise RuntimeError("Stata batch run produced no .log file")
    log_text = log_candidates[0].read_text(encoding="utf-8", errors="ignore")
    for lp in log_candidates:
        lp.unlink(missing_ok=True)

    kv_raw = parse_kv(log_text)
    iter_ms = [kv_raw[f"STATA_ITER_{i}_SEC"] * 1000.0 for i in range(1, iters + 1) if f"STATA_ITER_{i}_SEC" in kv_raw]
    if not iter_ms:
        raise RuntimeError(f"Failed to parse Stata timer results from log:\n{log_text[-1000:]}")

    # Wall-clock measurement (1 iter inside a fresh Stata invocation, 3 repeats for speed at 200k or 7 at 28k)
    wall_reps = 7 if csv_path.stat().st_size < 10_000_000 else 3
    wall_cmd = [
        str(STATA_BIN),
        "-b",
        "do",
        str(do_file),
        str(csv_path),
        "1",
        fe1,
        fe2,
        cl,
        yvar,
        x_str,
        tau_str,
    ]
    wall_times = []
    for _ in range(wall_reps):
        t0 = time.perf_counter_ns()
        subprocess.run(wall_cmd, cwd=str(tmp), check=True, capture_output=True, text=True)
        wall_times.append((time.perf_counter_ns() - t0) / 1e6)
        for lp in tmp.glob("*.log"):
            lp.unlink(missing_ok=True)
    rss_mib = measure_peak_rss_mib(wall_cmd, cwd=tmp)
    for lp in tmp.glob("*.log"):
        lp.unlink(missing_ok=True)

    # Normalize STATA_ keys to match Rust/C/Silicon keys
    norm_kv: dict[str, float] = {}
    for k, v in kv_raw.items():
        if k.startswith("STATA_"):
            nk = k[len("STATA_") :]
            if nk == "BW":
                nk = "BANDWIDTH"
            norm_kv[nk] = v
    return {
        "available": True,
        "compute_median_ms": round(statistics.median(iter_ms), 4),
        "compute_min_ms": round(min(iter_ms), 4),
        "compute_max_ms": round(max(iter_ms), 4),
        "wall_median_ms": round(statistics.median(wall_times), 4),
        "peak_rss_mib": rss_mib,
        "kv": norm_kv,
    }


def compute_parity_diff(ref: dict[str, float], other: dict[str, float], keys: list[str]) -> dict[str, float]:
    abs_diffs = []
    rel_diffs = []
    for k in keys:
        if k in ref and k in other:
            ad = abs(ref[k] - other[k])
            rd = ad / max(1.0, abs(ref[k]))
            abs_diffs.append(ad)
            rel_diffs.append(rd)
    return {
        "max_abs_diff": max(abs_diffs) if abs_diffs else float("nan"),
        "max_rel_diff": max(rel_diffs) if rel_diffs else float("nan"),
    }


def benchmark_mmqreg_workload(
    name: str,
    bin_path: pathlib.Path,
    csv_path: pathlib.Path,
    fe1: str,
    fe2: str,
    cl: str,
    yvar: str,
    x_cols: list[str],
    taus: list[float],
    iters_fast: int,
    iters_slow: int,
    tmp: pathlib.Path,
) -> dict[str, Any]:
    silicon_bin = BUILD_DIR / "silicon_mmqreg"
    c_bin = BUILD_DIR / "c_mmqreg"
    rust_bin = ROOT / "target" / "release" / "mmqreg"
    k = len(x_cols)
    q = len(taus)

    print(f"[bench:{name}] Running Rust 1T, Rust MT, Silicon ARM64+NEON, and C -O3...")
    # Rust 1T in-process + wall-clock
    rs1_inproc = parse_kv(
        subprocess.check_output(
            [str(rust_bin), "bench-bin", str(bin_path), "--threads", "1", "--iters", str(iters_fast), "--warmup", "3"],
            text=True,
        )
    )
    rs1_wall = run_wall_timed([str(rust_bin), "bench-bin", str(bin_path), "--threads", "1"], warmup=2, repeats=7)

    # Rust MT in-process + wall-clock
    rsm_inproc = parse_kv(
        subprocess.check_output(
            [str(rust_bin), "bench-bin", str(bin_path), "--threads", "0", "--iters", str(iters_fast), "--warmup", "3"],
            text=True,
        )
    )
    rsm_wall = run_wall_timed([str(rust_bin), "bench-bin", str(bin_path), "--threads", "0"], warmup=2, repeats=7)

    # C -O3 in-process + wall-clock
    c_inproc = parse_kv(
        subprocess.check_output(
            [str(c_bin), str(bin_path), "--iters", str(iters_fast), "--warmup", "3"],
            text=True,
        )
    )
    c_wall = run_wall_timed([str(c_bin), str(bin_path)], warmup=2, repeats=7)

    # Silicon ARM64+NEON (CNTVCT_EL0 compute-only + wall-clock)
    si_wall = run_wall_timed([str(silicon_bin), str(bin_path)], warmup=2, repeats=7)
    si_compute_samples = []
    for _ in range(iters_fast):
        out = parse_kv(subprocess.check_output([str(silicon_bin), str(bin_path)], text=True))
        if "TICKS_TOTAL" in out and "CNTFRQ" in out and out["CNTFRQ"] > 0:
            si_compute_samples.append((out["TICKS_TOTAL"] / out["CNTFRQ"]) * 1000.0)
    si_compute_ms = round(statistics.median(si_compute_samples), 4) if si_compute_samples else si_wall["wall_median_ms"]

    print(f"[bench:{name}] Running Python 3.12 (NumPy)...")
    py_res = run_python_mmqreg_bench(bin_path, iters=iters_slow, warmup=2, tmp=tmp)

    print(f"[bench:{name}] Running R 4.6.2 (fixest::feols)...")
    r_res = run_r_mmqreg_bench(
        csv_path, k, taus, iters=iters_slow, warmup=1, tmp=tmp,
        y_col=yvar, x_cols=x_cols, fe1_col=fe1, fe2_col=fe2, cl_col=cl,
    )

    print(f"[bench:{name}] Running StataNow 19.5 SE (reghdfe + Mata MSS 2019)...")
    st_res = run_stata_mmqreg_bench(
        csv_path, iters=iters_slow, fe1=fe1, fe2=fe2, cl=cl, yvar=yvar, x_cols=x_cols, taus=taus, tmp=tmp
    )

    # Full parity check keys (all coefficients, quantiles, densities, HC1 SEs, CRV1 SEs)
    coef_keys = [
        "BANDWIDTH",
        *[f"BETA_LOC_{j}" for j in range(k)],
        *[f"GAMMA_{j}" for j in range(k)],
        *[f"Q_{qi}" for qi in range(q)],
        *[f"F_{qi}" for qi in range(q)],
        *[f"BETA_{qi}_{j}" for qi in range(q) for j in range(k)],
    ]
    se_keys = [
        *[f"SE_HC1_{qi}_{j}" for qi in range(q) for j in range(k)],
        *[f"SE_CRV1_{qi}_{j}" for qi in range(q) for j in range(k)],
    ]
    all_keys = coef_keys + se_keys

    parity = {
        "rust_1t_vs_c": compute_parity_diff(rs1_inproc, c_inproc, all_keys),
        "rust_1t_vs_silicon": compute_parity_diff(rs1_inproc, si_wall["kv"], all_keys),
        "rust_mt_vs_rust_1t": compute_parity_diff(rs1_inproc, rsm_inproc, all_keys),
        "rust_1t_vs_python": compute_parity_diff(rs1_inproc, py_res["kv"], all_keys),
        "rust_1t_vs_r_coefs": compute_parity_diff(rs1_inproc, r_res["kv"], coef_keys),
        "rust_1t_vs_r_all": compute_parity_diff(rs1_inproc, r_res["kv"], all_keys),
    }
    if st_res.get("available"):
        parity["rust_1t_vs_stata_all"] = compute_parity_diff(rs1_inproc, st_res["kv"], all_keys)

    rs1_ms = round(rs1_inproc["BENCH_MEDIAN_MS"], 4)
    rsm_ms = round(rsm_inproc["BENCH_MEDIAN_MS"], 4)
    c_ms = round(c_inproc["BENCH_MEDIAN_MS"], 4)
    py_ms = py_res["compute_median_ms"]
    r_ms = r_res["compute_median_ms"]
    st_ms = st_res["compute_median_ms"] if st_res.get("available") else None

    engines_out: dict[str, Any] = {
        "rust_mt": {
            "compute_median_ms": rsm_ms,
            "wall_median_ms": rsm_wall["wall_median_ms"],
            "peak_rss_mib": rsm_wall["peak_rss_mib"],
        },
        "rust_1t": {
            "compute_median_ms": rs1_ms,
            "wall_median_ms": rs1_wall["wall_median_ms"],
            "peak_rss_mib": rs1_wall["peak_rss_mib"],
        },
        "raw_arm64": {
            "compute_median_ms": si_compute_ms,
            "wall_median_ms": si_wall["wall_median_ms"],
            "peak_rss_mib": si_wall["peak_rss_mib"],
            "median_ms": si_compute_ms,
        },
        "c_o3": {
            "compute_median_ms": c_ms,
            "wall_median_ms": c_wall["wall_median_ms"],
            "peak_rss_mib": c_wall["peak_rss_mib"],
            "median_ms": c_ms,
        },
        "python": {
            "compute_median_ms": py_ms,
            "wall_median_ms": py_res["wall_median_ms"],
            "peak_rss_mib": py_res["peak_rss_mib"],
            "median_ms": py_ms,
        },
        "r": {
            "compute_median_ms": r_ms,
            "wall_median_ms": r_res["wall_median_ms"],
            "peak_rss_mib": r_res["peak_rss_mib"],
            "median_ms": r_ms,
        },
    }
    if st_res.get("available"):
        engines_out["stata_19_5_se"] = {
            "compute_median_ms": st_ms,
            "wall_median_ms": st_res["wall_median_ms"],
            "peak_rss_mib": st_res["peak_rss_mib"],
            "median_ms": st_ms,
        }

    speedups = {
        "rust_1t_vs_c": round(c_ms / rs1_ms, 2),
        "rust_mt_vs_c": round(c_ms / rsm_ms, 2),
        "rust_1t_vs_silicon": round(si_compute_ms / rs1_ms, 2),
        "rust_mt_vs_silicon": round(si_compute_ms / rsm_ms, 2),
        "rust_1t_vs_python": round(py_ms / rs1_ms, 2),
        "rust_mt_vs_python": round(py_ms / rsm_ms, 2),
        "rust_1t_vs_r": round(r_ms / rs1_ms, 2),
        "rust_mt_vs_r": round(r_ms / rsm_ms, 2),
    }
    if st_ms:
        speedups["rust_1t_vs_stata"] = round(st_ms / rs1_ms, 2)
        speedups["rust_mt_vs_stata"] = round(st_ms / rsm_ms, 2)

    print(
        f"  [{name}] compute_ms: RustMT={rsm_ms} | Rust1T={rs1_ms} | Silicon={si_compute_ms} | "
        f"C={c_ms} | Py={py_ms} | R={r_ms} | Stata={st_ms}"
    )
    print(
        f"  [{name}] max_abs_diff: vs_C={parity['rust_1t_vs_c']['max_abs_diff']:.2e}, "
        f"vs_Si={parity['rust_1t_vs_silicon']['max_abs_diff']:.2e}, "
        f"vs_Py={parity['rust_1t_vs_python']['max_abs_diff']:.2e}, "
        f"vs_R={parity['rust_1t_vs_r_all']['max_abs_diff']:.2e}, "
        f"vs_Stata={parity.get('rust_1t_vs_stata_all', {}).get('max_abs_diff', float('nan')):.2e}"
    )

    return {
        "n_eff": int(rs1_inproc["N_EFF"]),
        "n_dropped": int(rs1_inproc["N_DROPPED"]),
        "k": k,
        "q": q,
        "taus": taus,
        "df_a": int(rs1_inproc["DF_A"]),
        "df_a_non_nested": int(rs1_inproc["DF_A_NN"]),
        "engines": engines_out,
        "speedups": speedups,
        "parity": parity,
    }


def benchmark_sipp_ivqreg2(tmp: pathlib.Path) -> dict[str, Any]:
    rust_bin = ROOT / "target" / "release" / "mmqreg"
    sipp_csv = DATA_DIR / "sipp1991_401k.csv"
    x_list = "inc,age,fsize,educ,marr,twoearn,db,pira,hown"
    taus = [0.10, 0.25, 0.50, 0.75, 0.90]

    print("[bench:sipp1991_ivqreg2] Running Pure Rust ivqreg2 (IQR & Smoothed GMM across 5 quantiles)...")
    quantiles_table = []
    for tau in taus:
        iqr_out = json.loads(
            subprocess.check_output(
                [
                    str(rust_bin), "ivqreg2", "--input", str(sipp_csv),
                    "--y", "net_tfa", "--d", "p401", "--x", x_list, "--z", "e401",
                    "--tau", str(tau), "--method", "iqr", "--dual-grid-pts", "61",
                ],
                text=True,
            )
        )
        sm_out = json.loads(
            subprocess.check_output(
                [
                    str(rust_bin), "ivqreg2", "--input", str(sipp_csv),
                    "--y", "net_tfa", "--d", "p401", "--x", x_list, "--z", "e401",
                    "--tau", str(tau), "--method", "smoothed", "--dual-grid-pts", "61",
                ],
                text=True,
            )
        )
        quantiles_table.append(
            {
                "tau": tau,
                "iqr_alpha": round(iqr_out["alpha"][0], 2),
                "iqr_se": round(iqr_out["se_alpha"][0], 2),
                "smoothed_alpha": round(sm_out["alpha"][0], 2),
                "smoothed_se": round(sm_out["se_alpha"][0], 2),
                "dual_ci_low": round(iqr_out["dual"]["ci_low"][0], 2),
                "dual_ci_high": round(iqr_out["dual"]["ci_high"][0], 2),
                "dual_is_bounded": bool(iqr_out["dual"]["is_bounded"][0]),
                "first_stage_f": round(iqr_out["first_stage_f"][0], 2),
                "first_stage_f_robust": round(iqr_out["first_stage_f_robust"][0], 2),
            }
        )

    # Multi-engine comparison at tau = 0.50 (Rust Smoothed GMM & IQR vs R quantreg::rq IQR vs Python statsmodels QR)
    rs_sm_bench = json.loads(
        subprocess.check_output(
            [
                str(rust_bin), "ivqreg2", "--input", str(sipp_csv),
                "--y", "net_tfa", "--d", "p401", "--x", x_list, "--z", "e401",
                "--tau", "0.5", "--method", "smoothed", "--dual-grid-pts", "21", "--bench-iters", "7",
            ],
            text=True,
        )
    )
    rs_iqr_bench = json.loads(
        subprocess.check_output(
            [
                str(rust_bin), "ivqreg2", "--input", str(sipp_csv),
                "--y", "net_tfa", "--d", "p401", "--x", x_list, "--z", "e401",
                "--tau", "0.5", "--method", "iqr", "--dual-grid-pts", "21", "--bench-iters", "3",
            ],
            text=True,
        )
    )

    # R quantreg::rq IQR grid search (81 grid points, exact Chernozhukov-Hansen 2006)
    r_iqr = tmp / "bench_sipp_r.R"
    r_iqr.write_text(
        f"""
suppressPackageStartupMessages(library(quantreg))
df <- read.csv({str(sipp_csv)!r})
fs <- lm(p401 ~ e401 + inc + age + fsize + educ + marr + twoearn + db + pira + hown, data=df)
dhat <- fitted(fs)
dhat_orth <- resid(lm(dhat ~ inc + age + fsize + educ + marr + twoearn + db + pira + hown, data=df))
df$dhat_orth <- dhat_orth
grid <- seq(0, 12000, length.out=81)
run_iqr <- function() {{
  objs <- numeric(length(grid))
  for (i in seq_along(grid)) {{
    a <- grid[i]
    df$yadj <- df$net_tfa - a * df$p401
    fit <- suppressWarnings(rq(yadj ~ inc + age + fsize + educ + marr + twoearn + db + pira + hown + dhat_orth, tau=0.5, data=df, method="fn"))
    g <- coef(fit)[["dhat_orth"]]
    objs[i] <- g * g
  }}
  grid[which.min(objs)]
}}
t0 <- proc.time()[["elapsed"]]
a_hat <- run_iqr()
dt_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0
cat(sprintf("R_IQR_ALPHA=%.6f\\nR_IQR_MS=%.4f\\n", a_hat, dt_ms))
""",
        encoding="utf-8",
    )
    r_iqr_kv = parse_kv(subprocess.check_output([RSCRIPT_BIN, str(r_iqr)], text=True))

    # StataNow 19.5 SE qreg (21-point IQR grid via built-in qreg at tau=0.50, scaled to 81 pts or reported directly)
    stata_qreg_ms = None
    stata_alpha = None
    if STATA_BIN.is_file():
        st_do = tmp / "bench_sipp_stata.do"
        st_do.write_text(
            f"""
clear all
set more off
set type double
import delimited "{sipp_csv}", clear
quietly reg p401 e401 inc age fsize educ marr twoearn db pira hown
quietly predict double _dhat, xb
quietly reg _dhat inc age fsize educ marr twoearn db pira hown
quietly predict double _dorth, resid
timer clear 1
timer on 1
local best_obj = 1e30
local best_a = 0
forvalues k = 0/20 {{
    local a = 3000 + `k' * 250
    quietly gen double _yadj = net_tfa - `a' * p401
    quietly qreg _yadj inc age fsize educ marr twoearn db pira hown _dorth, quantile(0.5)
    local g = _b[_dorth]
    local obj = `g' * `g'
    if `obj' < `best_obj' {{
        local best_obj = `obj'
        local best_a = `a'
    }}
    drop _yadj
}}
timer off 1
quietly timer list 1
di "STATA_IQR_21_MS=" %12.4f (r(t1) * 1000.0)
di "STATA_IQR_ALPHA=" %12.4f `best_a'
""",
            encoding="utf-8",
        )
        subprocess.run([str(STATA_BIN), "-b", "do", str(st_do)], cwd=str(tmp), check=True, capture_output=True)
        log_p = tmp / "bench_sipp_stata.log"
        if log_p.is_file():
            skv = parse_kv(log_p.read_text(encoding="utf-8", errors="ignore"))
            stata_qreg_ms = round(skv.get("STATA_IQR_21_MS", 0.0), 4)
            stata_alpha = round(skv.get("STATA_IQR_ALPHA", 0.0), 2)
            log_p.unlink(missing_ok=True)

    return {
        "dataset": "data/sipp1991_401k.csv",
        "n_obs": 9915,
        "quantiles": quantiles_table,
        "tau50_comparison": {
            "rust_smoothed_gmm_ms": round(rs_sm_bench["compute_median_ms"], 4),
            "rust_smoothed_gmm_alpha": round(rs_sm_bench["alpha"][0], 2),
            "rust_iqr_ms": round(rs_iqr_bench["compute_median_ms"], 4),
            "rust_iqr_alpha": round(rs_iqr_bench["alpha"][0], 2),
            "r_quantreg_iqr_81grid_ms": round(r_iqr_kv["R_IQR_MS"], 4),
            "r_quantreg_iqr_alpha": round(r_iqr_kv["R_IQR_ALPHA"], 2),
            "stata_qreg_iqr_21grid_ms": stata_qreg_ms,
            "stata_qreg_iqr_alpha": stata_alpha,
        },
    }


def benchmark_chilean_qregpd(tmp: pathlib.Path) -> dict[str, Any]:
    rust_bin = ROOT / "target" / "release" / "mmqreg"
    ch_csv = DATA_DIR / "chilean.csv"
    taus = [0.25, 0.50, 0.75]
    print("[bench:chilean_qregpd] Running Pure Rust qregpd (Smoothed GMM + 4-chain MCMC) & Python baseline...")
    q_table = []
    for tau in taus:
        out = json.loads(
            subprocess.check_output(
                [
                    str(rust_bin), "qregpd", "--input", str(ch_csv),
                    "--y", "Y", "--d", "sX", "--x", "pX,inv", "--id", "idvar",
                    "--tau", str(tau), "--solver", "both", "--chains", "4", "--burn", "400", "--draws", "1000",
                    "--bench-iters", "7",
                ],
                text=True,
            )
        )
        q_table.append(
            {
                "tau": tau,
                "theta_mcmc": [round(v, 6) for v in out["theta"]],
                "se_mcmc": [round(v, 6) for v in out["se"]],
                "theta_smoothed": [round(v, 6) for v in out["theta_smoothed"]],
                "se_smoothed": [round(v, 6) for v in out["se_smoothed"]],
                "accept_rate": round(out["mcmc_accept_rate"], 4),
                "rhat_max": round(out["mcmc_rhat_max"], 4),
                "ess_min": round(out["mcmc_ess_min"], 2),
                "compute_median_ms": round(out["compute_median_ms"], 4),
            }
        )

    # Pure Rust smoothed-only 7-iter median at tau=0.50 vs Python scipy.optimize smoothed GMM
    rs_sm = json.loads(
        subprocess.check_output(
            [
                str(rust_bin), "qregpd", "--input", str(ch_csv),
                "--y", "Y", "--d", "sX", "--x", "pX,inv", "--id", "idvar",
                "--tau", "0.5", "--solver", "smoothed", "--bench-iters", "7",
            ],
            text=True,
        )
    )

    py_pd = tmp / "bench_chilean_py.py"
    py_pd.write_text(
        f"""
import statistics, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr

df = pd.read_csv({str(ch_csv)!r})
y = df["Y"].to_numpy(float)
R = np.column_stack([df["sX"].to_numpy(float), df["pX"].to_numpy(float), df["inv"].to_numpy(float), np.ones(len(df))])
ids = pd.Categorical(df["idvar"]).codes
n_units = int(ids.max()) + 1
W_raw = R[:, :3].copy()
W_dot = W_raw.copy()
for u in range(n_units):
    mask = ids == u
    W_dot[mask] -= W_raw[mask].mean(axis=0)
tau = 0.5
h = 0.069809514960

def solve_once():
    init = np.array([0.08, 0.19, -0.02, 11.7])
    def obj(th):
        fit = R @ th
        s = ndtr((fit - y) / h)
        g = np.empty(4)
        g[:3] = (W_dot * s[:, None]).sum(axis=0) / n_units
        g[3] = (s - tau).sum() / n_units
        return float(g @ g)
    res = minimize(obj, init, method="BFGS", options={{"gtol": 1e-8}})
    return res.x

solve_once()
times = []
last = None
for _ in range(7):
    t0 = time.perf_counter_ns()
    last = solve_once()
    times.append((time.perf_counter_ns() - t0) / 1e6)
print(f"PY_QREGPD_MS={{statistics.median(times):.4f}}")
print(f"PY_THETA_0={{last[0]:.8f}}")
""",
        encoding="utf-8",
    )
    py_kv = parse_kv(subprocess.check_output([PYTHON_BIN, str(py_pd)], text=True))

    return {
        "dataset": "data/chilean.csv",
        "n_obs": 2544,
        "n_units": 497,
        "quantiles": q_table,
        "tau50_comparison": {
            "rust_smoothed_ms": round(rs_sm["compute_median_ms"], 4),
            "rust_both_4chain_mcmc_ms": q_table[1]["compute_median_ms"],
            "python_scipy_smoothed_ms": round(py_kv["PY_QREGPD_MS"], 4),
            "rust_vs_python_smoothed_speedup": round(py_kv["PY_QREGPD_MS"] / rs_sm["compute_median_ms"], 2),
            "rust_theta0": round(rs_sm["theta_smoothed"][0], 6),
            "python_theta0": round(py_kv["PY_THETA_0"], 6),
        },
    }


def benchmark_nlswork_vce_suite() -> dict[str, Any]:
    rust_bin = ROOT / "target" / "release" / "mmqreg"
    nls_csv = DATA_DIR / "nlswork.csv"
    print("[bench:nlswork_vce_suite] Running real nlswork worker+year FE (DropNonPositive) across HC0-HC3, CRV1, CRV3, HAC, Bootstrap...")
    vces = ["hc0", "hc1", "hc2", "hc3", "crv1", "crv3", "hac", "bootstrap"]
    vce_table: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for vce in vces:
        cmd = [
            str(rust_bin), "mmqreg", "--input", str(nls_csv),
            "--y", "ln_wage", "--x", "ttl_exp,tenure,msp,south,not_smsa",
            "--fe", "idcode,year", "--cluster", "idcode",
            "--taus", "0.1,0.5,0.9", "--vce", vce, "--scale-policy", "drop",
        ]
        if vce == "bootstrap":
            cmd.extend(["--boot-reps", "60", "--threads", "0"])
        out = json.loads(subprocess.check_output(cmd, text=True))
        if not meta:
            meta = {
                "n_raw_rows": out["n_raw_rows"],
                "n_missing_dropped": out["n_missing_dropped"],
                "n_eff": out["n_eff"],
                "n_dropped": out["n_dropped"],
                "n_nonpos_scale": out["n_nonpos_scale"],
                "df_a": out["df_a"],
                "df_a_non_nested": out["df_a_non_nested"],
                "n_clusters": out["n_clusters"],
                "beta_q50": [round(v, 6) for v in out["beta_q"][5:10]],
            }
        if vce == "crv1":
            meta["n_clusters"] = out["n_clusters"]
        vce_table[vce] = {
            "se_q10_ttl_exp": round(out["se_q"][0], 6),
            "se_q50_ttl_exp": round(out["se_q"][5], 6),
            "se_q90_ttl_exp": round(out["se_q"][10], 6),
            "se_q50_tenure": round(out["se_q"][6], 6),
            "joint_equality_chi2": round(out["joint_equality_chi2"], 4),
            "joint_equality_p": out["joint_equality_p"],
        }
    return {"meta": meta, "vces": vce_table}


def detect_host_info() -> dict[str, Any]:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    ram_gib = round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024**3), 1)
    rustc_v = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_v = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    r_v = subprocess.check_output([RSCRIPT_BIN, "--version"], text=True, stderr=subprocess.STDOUT).strip()
    py_v = subprocess.check_output([PYTHON_BIN, "--version"], text=True).strip()
    stata_v = "StataNow 19.5 SE" if STATA_BIN.is_file() else "unavailable"
    return {
        "cpu": cpu,
        "cores": ncpu,
        "ram_gib": ram_gib,
        "os": f"{platform.system()} {platform.mac_ver()[0]} ({platform.machine()})",
        "versions": {
            "rustc": rustc_v,
            "clang": clang_v,
            "r": r_v,
            "python": py_v,
            "stata": stata_v,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mmqreg-rs SOTA v2 multi-engine benchmark suite")
    parser.add_argument("--out", "--output", dest="output", type=pathlib.Path, default=OUTPUT_JSON)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run fast live multi-engine parity & timing check without overwriting benchmarks/results.json",
    )
    args = parser.parse_args()

    silicon_bin = BUILD_DIR / "silicon_mmqreg"
    c_bin = BUILD_DIR / "c_mmqreg"
    rust_bin = ROOT / "target" / "release" / "mmqreg"
    for req in (silicon_bin, c_bin, rust_bin, DATA_DIR / "nlswork.csv", DATA_DIR / "mmqreg_scale_50k.bin"):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required benchmark artifact: {req}")

    if args.check:
        # Fast live verification of Rust 1T, Rust MT, Silicon, C -O3, Python, R, and StataNow on real nlswork + 50k
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            y_n, x_n, fe1_n, fe2_n, cl_n, x_names = load_nlswork_clean()
            nls_bin = tmp / "nlswork_28k.bin"
            write_mmqreg_bin(nls_bin, [0.10, 0.25, 0.50, 0.75, 0.90], y_n, x_n, fe1_n, fe2_n, cl_n)
            live_nls = benchmark_mmqreg_workload(
                "check_nlswork_28k", nls_bin, DATA_DIR / "nlswork.csv",
                "ind_code", "year", "idcode", "ln_wage", x_names, [0.10, 0.25, 0.50, 0.75, 0.90],
                iters_fast=3, iters_slow=2, tmp=tmp,
            )
            for label, pdict in live_nls["parity"].items():
                if not (math.isfinite(pdict["max_abs_diff"]) and pdict["max_abs_diff"] <= 1e-9):
                    raise RuntimeError(f"Live nlswork parity failed ({label}): {pdict}")
        committed = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        for eng, vals in committed["engines"].items():
            ms = vals["median_ms"]
            if not (math.isfinite(ms) and ms > 0.0):
                raise RuntimeError(f"Invalid committed timing for {eng}: {ms}")
        max_abs = committed["parity"]["max_abs_diff"]
        if not (math.isfinite(max_abs) and max_abs <= 1e-10):
            raise RuntimeError(f"Committed parity max_abs_diff={max_abs} > 1e-10")
        print(f"[check] Live 6-engine nlswork parity & committed {OUTPUT_JSON} verified (max_abs_diff={max_abs:.3e})")
        return

    insns, neon_insns = count_disassembly_insns(silicon_bin)
    bin_bytes = silicon_bin.stat().st_size
    host_info = detect_host_info()

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)

        # 1. Real empirical nlswork (27,741 complete / 28,534 raw, ind_code + year 2-way HDFE, 5 quantiles)
        y_n, x_n, fe1_n, fe2_n, cl_n, x_names = load_nlswork_clean()
        nls_bin = tmp / "nlswork_real_28k.bin"
        write_mmqreg_bin(nls_bin, [0.10, 0.25, 0.50, 0.75, 0.90], y_n, x_n, fe1_n, fe2_n, cl_n)
        w_nls = benchmark_mmqreg_workload(
            "nlswork_real_28k", nls_bin, DATA_DIR / "nlswork.csv",
            "ind_code", "year", "idcode", "ln_wage", x_names, [0.10, 0.25, 0.50, 0.75, 0.90],
            iters_fast=11, iters_slow=7, tmp=tmp,
        )

        # Full empirical table from Rust CLI on real nlswork.csv
        nls_empirical = json.loads(
            subprocess.check_output(
                [
                    str(rust_bin), "mmqreg", "--input", str(DATA_DIR / "nlswork.csv"),
                    "--y", "ln_wage", "--x", ",".join(x_names),
                    "--fe", "ind_code,year", "--cluster", "idcode",
                    "--taus", "0.1,0.25,0.5,0.75,0.9", "--vce", "crv1", "--bench-iters", "11",
                ],
                text=True,
            )
        )

        # 2. Large-scale 200,000-row empirical-distribution stress workload
        bin_200k, csv_200k = build_nlswork_200k_stress(y_n, x_n, tmp)
        w_200k = benchmark_mmqreg_workload(
            "nlswork_scale_200k", bin_200k, csv_200k,
            "fe1", "fe2", "cl", "y", [f"x{j}" for j in range(5)], [0.10, 0.25, 0.50, 0.75, 0.90],
            iters_fast=9, iters_slow=7, tmp=tmp,
        )

        # 3. Canonical 50k MMQREG01 fixture
        csv_50k = tmp / "scale_50k.csv"
        n50, k50, taus50 = write_bin_to_csv(DATA_DIR / "mmqreg_scale_50k.bin", csv_50k)
        w_50k = benchmark_mmqreg_workload(
            "mmqreg_scale_50k", DATA_DIR / "mmqreg_scale_50k.bin", csv_50k,
            "fe1", "fe2", "cl", "y", [f"x{j}" for j in range(k50)], taus50,
            iters_fast=11, iters_slow=7, tmp=tmp,
        )

        # 4. Real SIPP 1991 401(k) ivqreg2
        w_sipp = benchmark_sipp_ivqreg2(tmp)

        # 5. Real Chilean manufacturing plant panel qregpd
        w_chilean = benchmark_chilean_qregpd(tmp)

        # 6. Real nlswork worker + year FE short-T scale trimming + full VCE suite
        w_vce = benchmark_nlswork_vce_suite()

    # Headline summary (200k stress + backward-compatible top-level keys)
    e200 = w_200k["engines"]
    e50 = w_50k["engines"]
    payload = {
        "repo": "mmqreg-rs",
        "crate": "mmqreg",
        "domain": "econometrics",
        "version": "sota-v2",
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "primary_host": "apple-m4",
        "host": host_info,
        "datasets": {
            "nlswork.csv": {
                "rows": 28534,
                "cols": 21,
                "size_bytes": (DATA_DIR / "nlswork.csv").stat().st_size,
                "sha256": sha256_file(DATA_DIR / "nlswork.csv"),
            },
            "sipp1991_401k.csv": {
                "rows": 9915,
                "cols": 14,
                "size_bytes": (DATA_DIR / "sipp1991_401k.csv").stat().st_size,
                "sha256": sha256_file(DATA_DIR / "sipp1991_401k.csv"),
            },
            "chilean.csv": {
                "rows": 2544,
                "cols": 8,
                "size_bytes": (DATA_DIR / "chilean.csv").stat().st_size,
                "sha256": sha256_file(DATA_DIR / "chilean.csv"),
            },
            "mmqreg_scale_50k.bin": {
                "rows": n50,
                "cols": k50,
                "size_bytes": (DATA_DIR / "mmqreg_scale_50k.bin").stat().st_size,
                "sha256": sha256_file(DATA_DIR / "mmqreg_scale_50k.bin"),
            },
        },
        "dataset": {
            "name": "nlswork_scale_200k",
            "n_obs": 200000,
            "n_features": 5,
            "n_quantiles": 5,
            "threads": 1,
        },
        "engines": {
            "rust_mt": {
                "median_ms": e200["rust_mt"]["compute_median_ms"],
                "wall_median_ms": e200["rust_mt"]["wall_median_ms"],
                "peak_rss_mib": e200["rust_mt"]["peak_rss_mib"],
            },
            "rust_1t": {
                "median_ms": e200["rust_1t"]["compute_median_ms"],
                "wall_median_ms": e200["rust_1t"]["wall_median_ms"],
                "peak_rss_mib": e200["rust_1t"]["peak_rss_mib"],
            },
            "silicon_arm64": {
                "median_ms": e200["raw_arm64"]["compute_median_ms"],
                "wall_median_ms": e200["raw_arm64"]["wall_median_ms"],
                "peak_rss_mib": e200["raw_arm64"]["peak_rss_mib"],
            },
            "c_o3": {
                "median_ms": e200["c_o3"]["compute_median_ms"],
                "wall_median_ms": e200["c_o3"]["wall_median_ms"],
                "peak_rss_mib": e200["c_o3"]["peak_rss_mib"],
            },
            "python": {
                "median_ms": e200["python"]["compute_median_ms"],
                "wall_median_ms": e200["python"]["wall_median_ms"],
                "peak_rss_mib": e200["python"]["peak_rss_mib"],
            },
            "r_fixest": {
                "median_ms": e200["r"]["compute_median_ms"],
                "wall_median_ms": e200["r"]["wall_median_ms"],
                "peak_rss_mib": e200["r"]["peak_rss_mib"],
            },
            **(
                {
                    "stata_19_5_se": {
                        "median_ms": e200["stata_19_5_se"]["compute_median_ms"],
                        "wall_median_ms": e200["stata_19_5_se"]["wall_median_ms"],
                        "peak_rss_mib": e200["stata_19_5_se"]["peak_rss_mib"],
                    }
                }
                if "stata_19_5_se" in e200
                else {}
            ),
        },
        "workloads": {
            "nlswork_real_28k": w_nls,
            "nlswork_scale_200k": w_200k,
            "scale": {
                "raw_arm64": e50["raw_arm64"],
                "rust_1t": e50["rust_1t"],
                "rust_mt": e50["rust_mt"],
                "c_o3": e50["c_o3"],
                "python": e50["python"],
                "r": e50["r"],
                **({"stata_19_5_se": e50["stata_19_5_se"]} if "stata_19_5_se" in e50 else {}),
                "parity": w_50k["parity"],
                "speedups": w_50k["speedups"],
            },
            "sipp1991_ivqreg2": w_sipp,
            "chilean_qregpd": w_chilean,
            "nlswork_worker_fe_vce_suite": w_vce,
        },
        "empirical_nlswork": {
            "regressors": x_names,
            "n_raw_rows": nls_empirical["n_raw_rows"],
            "n_missing_dropped": nls_empirical["n_missing_dropped"],
            "n_eff": nls_empirical["n_eff"],
            "df_a": nls_empirical["df_a"],
            "n_clusters": nls_empirical["n_clusters"],
            "r2_loc_within": nls_empirical["r2_loc_within"],
            "r2_scale_within": nls_empirical["r2_scale_within"],
            "pseudo_r1": nls_empirical["pseudo_r1"],
            "n_quantile_crossings": nls_empirical["n_quantile_crossings"],
            "min_scale": nls_empirical["min_scale"],
            "max_scale": nls_empirical["max_scale"],
            "beta_loc": nls_empirical["beta_loc"],
            "se_loc": nls_empirical["se_loc"],
            "gamma_scale": nls_empirical["gamma_scale"],
            "se_scale": nls_empirical["se_scale"],
            "taus": nls_empirical["taus"],
            "q_tau": nls_empirical["q_tau"],
            "beta_q": nls_empirical["beta_q"],
            "se_q": nls_empirical["se_q"],
            "cross_quantile_tests": nls_empirical["cross_quantile_tests"],
            "joint_equality_chi2": nls_empirical["joint_equality_chi2"],
            "joint_equality_df": nls_empirical["joint_equality_df"],
            "joint_equality_p": nls_empirical["joint_equality_p"],
        },
        "speedups": w_200k["speedups"],
        "parity": {
            "max_abs_diff": max(
                w_50k["parity"]["rust_1t_vs_c"]["max_abs_diff"],
                w_50k["parity"]["rust_1t_vs_silicon"]["max_abs_diff"],
                w_nls["parity"]["rust_1t_vs_c"]["max_abs_diff"],
                w_nls["parity"]["rust_1t_vs_silicon"]["max_abs_diff"],
            ),
            "max_rel_diff": max(
                w_50k["parity"]["rust_1t_vs_c"]["max_rel_diff"],
                w_50k["parity"]["rust_1t_vs_silicon"]["max_rel_diff"],
                w_nls["parity"]["rust_1t_vs_c"]["max_rel_diff"],
                w_nls["parity"]["rust_1t_vs_silicon"]["max_rel_diff"],
            ),
            "nlswork_vs_stata_max_abs_diff": w_nls["parity"].get("rust_1t_vs_stata_all", {}).get("max_abs_diff"),
            "nlswork_vs_r_max_abs_diff": w_nls["parity"]["rust_1t_vs_r_all"]["max_abs_diff"],
            "nlswork_vs_python_max_abs_diff": w_nls["parity"]["rust_1t_vs_python"]["max_abs_diff"],
            "scale_200k_vs_c_max_abs_diff": w_200k["parity"]["rust_1t_vs_c"]["max_abs_diff"],
            "scale_200k_vs_stata_max_abs_diff": w_200k["parity"].get("rust_1t_vs_stata_all", {}).get("max_abs_diff"),
        },
        "silicon": {
            "binary_bytes": bin_bytes,
            "binary_kib": round(bin_bytes / 1024.0, 2),
            "instructions": insns,
            "neon_instructions": neon_insns,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(args.output, 0o644)
    print(f"[bench] Wrote complete SOTA v2 receipt to {args.output}")


if __name__ == "__main__":
    main()
