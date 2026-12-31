//! Binary fixture (`MMQREG01`) reader and runner shared with the ARM64+NEON Silicon kernel and C `-O3` baseline.

use std::path::Path;

use crate::error::{MmqregError, Result};
use crate::mmqreg::fit_mmqreg_with_crv1;

const MAGIC: &[u8; 8] = b"MMQREG01";

/// Parsed `MMQREG01` binary fixture.
#[derive(Debug, Clone)]
pub struct MmqregBinaryFixture {
    /// Number of observations `N`.
    pub n: usize,
    /// Number of regressors `K`.
    pub k: usize,
    /// Number of quantiles `Q`.
    pub q: usize,
    /// Max FE1 cardinality `G1`.
    pub g1: usize,
    /// Max FE2 cardinality `G2`.
    pub g2: usize,
    /// Max cluster cardinality `GCL`.
    pub gcl: usize,
    /// Maximum MAP iterations.
    pub max_iters: usize,
    /// Target quantiles `taus` (length `Q`).
    pub taus: Vec<f64>,
    /// Outcome vector `y` (length `N`).
    pub y: Vec<f64>,
    /// Column-major regressors `x_cols[j][i]` (`K` columns of length `N`).
    pub x_cols: Vec<Vec<f64>>,
    /// First FE IDs (length `N`).
    pub fe1: Vec<u32>,
    /// Second FE IDs (length `N`).
    pub fe2: Vec<u32>,
    /// Cluster IDs (length `N`).
    pub cl: Vec<u32>,
}

/// Result of running the `MMQREG01` multi-quantile 2-way HDFE `mmqreg` workload.
#[derive(Debug, Clone)]
pub struct BenchBinResult {
    /// Active observations after singleton dropping.
    pub n_eff: usize,
    /// Dropped singleton count.
    pub n_dropped: usize,
    /// Total absorbed DoF.
    pub df_a: usize,
    /// Non-nested absorbed DoF.
    pub df_a_non_nested: usize,
    /// MAP iterations for location/X absorption.
    pub map_iters_loc: usize,
    /// MAP iterations for scale absorption.
    pub map_iters_scale: usize,
    /// Silverman bandwidth on standardized residuals `U`.
    pub bandwidth: f64,
    /// Location coefficients `beta_loc` (length `K`).
    pub beta_loc: Vec<f64>,
    /// Scale coefficients `gamma_scale` (length `K`).
    pub gamma_scale: Vec<f64>,
    /// Quantile values `q(tau)` (length `Q`).
    pub q_tau: Vec<f64>,
    /// Kernel density estimates `Den = f_U(q(tau))` (length `Q`).
    pub densities: Vec<f64>,
    /// Quantile regression coefficients `beta(tau)` (`Q * K`).
    pub beta_q: Vec<f64>,
    /// HC1 standard errors (`Q * K`).
    pub se_hc1: Vec<f64>,
    /// CRV1 cluster-robust standard errors (`Q * K`).
    pub se_crv1: Vec<f64>,
}

/// Read and validate an `MMQREG01` binary file.
pub fn read_mmqreg_binary(path: &Path) -> Result<MmqregBinaryFixture> {
    let raw = std::fs::read(path)
        .map_err(|e| MmqregError::ParseError(format!("failed to read {}: {e}", path.display())))?;
    parse_mmqreg_binary(&raw)
}

/// Parse and validate an `MMQREG01` byte slice.
pub fn parse_mmqreg_binary(raw: &[u8]) -> Result<MmqregBinaryFixture> {
    if raw.len() < 64 {
        return Err(MmqregError::ParseError(
            "file shorter than 64-byte header".into(),
        ));
    }
    if &raw[0..8] != MAGIC {
        return Err(MmqregError::ParseError(
            "invalid MMQREG01 magic header".into(),
        ));
    }
    let read_u64 = |off: usize| -> u64 {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&raw[off..off + 8]);
        u64::from_le_bytes(arr)
    };
    let to_usize = |v: u64, label: &str| -> Result<usize> {
        usize::try_from(v)
            .map_err(|_| MmqregError::ParseError(format!("{label} overflows platform usize")))
    };
    let n = to_usize(read_u64(8), "n")?;
    let k = to_usize(read_u64(16), "k")?;
    let q = to_usize(read_u64(24), "q")?;
    let g1 = to_usize(read_u64(32), "g1")?;
    let g2 = to_usize(read_u64(40), "g2")?;
    let gcl = to_usize(read_u64(48), "gcl")?;
    let max_iters = to_usize(read_u64(56), "max_iters")?;

    const MAX_CARD: usize = 1 << 23;
    const MAX_K: usize = 4096;
    if n < 3 || k == 0 || q == 0 || g1 == 0 || g2 == 0 || gcl == 0 || max_iters == 0 {
        return Err(MmqregError::ParseError(
            "invalid dimensions in MMQREG01 header".into(),
        ));
    }
    if k > MAX_K
        || g1 > MAX_CARD
        || g2 > MAX_CARD
        || gcl > MAX_CARD
        || gcl.checked_mul(k).is_none_or(|v| v > (1 << 24))
    {
        return Err(MmqregError::ParseError(
            "MMQREG01 header cardinality or regressor count exceeds safe bounds".into(),
        ));
    }
    let q_bytes = q
        .checked_mul(8)
        .ok_or_else(|| MmqregError::ParseError("q_bytes overflow".into()))?;
    let y_bytes = n
        .checked_mul(8)
        .ok_or_else(|| MmqregError::ParseError("y_bytes overflow".into()))?;
    let x_bytes = k
        .checked_mul(n)
        .and_then(|kn| kn.checked_mul(8))
        .ok_or_else(|| MmqregError::ParseError("x_bytes overflow".into()))?;
    let id_bytes = n
        .checked_mul(12)
        .ok_or_else(|| MmqregError::ParseError("id_bytes overflow".into()))?;
    let expected = 64usize
        .checked_add(q_bytes)
        .and_then(|v| v.checked_add(y_bytes))
        .and_then(|v| v.checked_add(x_bytes))
        .and_then(|v| v.checked_add(id_bytes))
        .ok_or_else(|| MmqregError::ParseError("fixture size overflow".into()))?;
    if raw.len() != expected {
        return Err(MmqregError::ParseError(format!(
            "truncated or oversized MMQREG01 file: got {} bytes, expected {expected}",
            raw.len()
        )));
    }

    let mut off = 64usize;
    let mut taus = Vec::with_capacity(q);
    for _ in 0..q {
        let mut b = [0u8; 8];
        b.copy_from_slice(&raw[off..off + 8]);
        let t = f64::from_le_bytes(b);
        if !t.is_finite() || t <= 0.0 || t >= 1.0 {
            return Err(MmqregError::ParseError(format!("invalid quantile tau={t}")));
        }
        taus.push(t);
        off += 8;
    }

    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let mut b = [0u8; 8];
        b.copy_from_slice(&raw[off..off + 8]);
        let v = f64::from_le_bytes(b);
        if !v.is_finite() {
            return Err(MmqregError::NonFiniteData(
                "non-finite y in binary fixture".into(),
            ));
        }
        y.push(v);
        off += 8;
    }

    let mut x_cols = Vec::with_capacity(k);
    for _ in 0..k {
        let mut col = Vec::with_capacity(n);
        for _ in 0..n {
            let mut b = [0u8; 8];
            b.copy_from_slice(&raw[off..off + 8]);
            let v = f64::from_le_bytes(b);
            if !v.is_finite() {
                return Err(MmqregError::NonFiniteData(
                    "non-finite X in binary fixture".into(),
                ));
            }
            col.push(v);
            off += 8;
        }
        x_cols.push(col);
    }

    let read_u32_vec = |start: &mut usize, bound: usize, label: &str| -> Result<Vec<u32>> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let mut b = [0u8; 4];
            b.copy_from_slice(&raw[*start..*start + 4]);
            let id = u32::from_le_bytes(b);
            if (id as usize) >= bound {
                return Err(MmqregError::ParseError(format!(
                    "{label} id {id} out of bounds (>= {bound})"
                )));
            }
            v.push(id);
            *start += 4;
        }
        Ok(v)
    };
    let fe1 = read_u32_vec(&mut off, g1, "fe1")?;
    let fe2 = read_u32_vec(&mut off, g2, "fe2")?;
    let cl = read_u32_vec(&mut off, gcl, "cl")?;

    Ok(MmqregBinaryFixture {
        n,
        k,
        q,
        g1,
        g2,
        gcl,
        max_iters,
        taus,
        y,
        x_cols,
        fe1,
        fe2,
        cl,
    })
}

/// Run the exact Class-A multi-quantile 2-way HDFE `mmqreg` workload on an `MMQREG01` fixture.
pub fn run_bench_bin(fix: &MmqregBinaryFixture) -> Result<BenchBinResult> {
    let fe_cols = vec![fix.fe1.clone(), fix.fe2.clone()];
    let cl_cols = vec![fix.cl.clone()];
    let (res, se_crv1) = fit_mmqreg_with_crv1(&fix.y, &fix.x_cols, &fe_cols, &cl_cols, &fix.taus)?;
    if res.k_kept != fix.k {
        return Err(MmqregError::NumericalFailure(
            "singular regressor matrix in MMQREG01 fixture".into(),
        ));
    }

    Ok(BenchBinResult {
        n_eff: res.n_eff,
        n_dropped: res.n_dropped,
        df_a: res.df_a,
        df_a_non_nested: res.df_a_non_nested,
        map_iters_loc: res.map_iters_loc,
        map_iters_scale: res.map_iters_scale,
        bandwidth: res.bandwidths[0],
        beta_loc: res.beta_loc,
        gamma_scale: res.gamma_scale,
        q_tau: res.q_tau,
        densities: res.density,
        beta_q: res.beta_q,
        se_hc1: res.se_q,
        se_crv1,
    })
}
