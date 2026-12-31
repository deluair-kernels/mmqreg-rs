//! Multi-way High-Dimensional Fixed Effects (HDFE) singleton dropping, exact DoF, and fast MAP demeaning.

use std::collections::HashMap;

use crate::error::{MmqregError, Result};

/// Preprocessed HDFE structure after singleton dropping and connected-component DoF calculation.
#[derive(Debug, Clone)]
pub struct HdfePlan {
    /// Original observation count.
    pub n_orig: usize,
    /// Effective active observations after singleton dropping.
    pub n_eff: usize,
    /// Number of dropped singleton observations.
    pub n_dropped: usize,
    /// Original indices of active observations (length `n_eff`).
    pub active_indices: Vec<usize>,
    /// Active weights (`1.0` if unweighted, length `n_eff`).
    pub weights_eff: Vec<f64>,
    /// Whether all active weights are identically `1.0` (enables unweighted SIMD-friendly fast path).
    pub is_unweighted: bool,
    /// Dense remapped FE group IDs per FE dimension (`fe_eff[m][i] in 0..g_act[m]`, compact `u32`).
    pub fe_eff: Vec<Vec<u32>>,
    /// Number of active levels per FE dimension.
    pub g_act: Vec<usize>,
    /// Inverse group weight sums per FE dimension (`inv_wsum[m][g]`).
    pub inv_wsum: Vec<Vec<f64>>,
    /// Total absorbed degrees of freedom `df_a`.
    pub df_a: usize,
    /// Absorbed degrees of freedom not nested inside cluster(s) (`df_a_non_nested`).
    pub df_a_non_nested: usize,
    /// Number of bipartite connected components (when `fe.len() >= 2`; `0` if `0` FEs, `g_act[0]` if `1` FE).
    pub n_components: usize,
}

impl HdfePlan {
    /// Build an HDFE plan with cascading singleton dropping, exact `df_a`, and cluster nesting checks.
    pub fn build(
        n: usize,
        fe_cols: &[&[u32]],
        weights: Option<&[f64]>,
        cluster_cols: &[&[u32]],
    ) -> Result<Self> {
        if n == 0 {
            return Err(MmqregError::InvalidInput(
                "cannot build HDFE plan with 0 observations".into(),
            ));
        }
        for (m, col) in fe_cols.iter().enumerate() {
            if col.len() != n {
                return Err(MmqregError::InvalidInput(format!(
                    "FE column {m} length {} != {n}",
                    col.len()
                )));
            }
        }
        for (c, col) in cluster_cols.iter().enumerate() {
            if col.len() != n {
                return Err(MmqregError::InvalidInput(format!(
                    "cluster column {c} length {} != {n}",
                    col.len()
                )));
            }
        }
        if let Some(w) = weights {
            if w.len() != n {
                return Err(MmqregError::InvalidInput("weights length != n".into()));
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() || wi < 0.0 {
                    return Err(MmqregError::NonFiniteData(format!(
                        "weight[{i}] must be finite and >= 0"
                    )));
                }
            }
        }

        let m_dims = fe_cols.len();
        let mut fe_dense: Vec<Vec<u32>> = Vec::with_capacity(m_dims);
        let mut fe_max_g: Vec<usize> = Vec::with_capacity(m_dims);
        for col in fe_cols {
            let (dense, g) = remap_dense_fast(col);
            fe_dense.push(dense);
            fe_max_g.push(g);
        }

        let mut active = vec![true; n];
        if let Some(w) = weights {
            for (i, &wi) in w.iter().enumerate() {
                if wi <= 0.0 {
                    active[i] = false;
                }
            }
        }

        if m_dims > 0 {
            let mut counts: Vec<Vec<u32>> = fe_max_g.iter().map(|&g| vec![0u32; g]).collect();
            loop {
                for cnt in counts.iter_mut().take(m_dims) {
                    cnt.fill(0);
                }
                for (i, &is_act) in active.iter().enumerate() {
                    if !is_act {
                        continue;
                    }
                    for m in 0..m_dims {
                        counts[m][fe_dense[m][i] as usize] += 1;
                    }
                }
                let mut dropped_any = false;
                for (i, is_act) in active.iter_mut().enumerate() {
                    if !*is_act {
                        continue;
                    }
                    let mut is_sing = false;
                    for m in 0..m_dims {
                        if counts[m][fe_dense[m][i] as usize] <= 1 {
                            is_sing = true;
                            break;
                        }
                    }
                    if is_sing {
                        *is_act = false;
                        dropped_any = true;
                    }
                }
                if !dropped_any {
                    break;
                }
            }
        }

        let active_indices: Vec<usize> = (0..n).filter(|&i| active[i]).collect();
        let n_eff = active_indices.len();
        if n_eff < 2 {
            return Err(MmqregError::InvalidInput(format!(
                "fewer than 2 active observations remain after singleton dropping ({n_eff})"
            )));
        }
        let n_dropped = n - n_eff;

        let is_unweighted = weights.is_none();
        let weights_eff: Vec<f64> = match weights {
            Some(w) => active_indices.iter().map(|&i| w[i]).collect(),
            None => vec![1.0; n_eff],
        };

        let mut fe_eff: Vec<Vec<u32>> = Vec::with_capacity(m_dims);
        let mut g_act: Vec<usize> = Vec::with_capacity(m_dims);
        let mut inv_wsum: Vec<Vec<f64>> = Vec::with_capacity(m_dims);
        for m in 0..m_dims {
            let mut map = vec![u32::MAX; fe_max_g[m]];
            let mut next_id = 0u32;
            let mut eff_col = Vec::with_capacity(n_eff);
            let dense_m = &fe_dense[m];
            for &orig_i in &active_indices {
                let raw_id = dense_m[orig_i] as usize;
                let mapped = if map[raw_id] == u32::MAX {
                    let id = next_id;
                    map[raw_id] = id;
                    next_id += 1;
                    id
                } else {
                    map[raw_id]
                };
                eff_col.push(mapped);
            }
            let g_cnt = next_id as usize;
            let mut wsum = vec![0.0_f64; g_cnt];
            if is_unweighted {
                for &g in &eff_col {
                    wsum[g as usize] += 1.0;
                }
            } else {
                for (i, &g) in eff_col.iter().enumerate() {
                    wsum[g as usize] += weights_eff[i];
                }
            }
            let inv: Vec<f64> = wsum
                .iter()
                .map(|&s| if s > 0.0 { 1.0 / s } else { 0.0 })
                .collect();
            fe_eff.push(eff_col);
            g_act.push(g_cnt);
            inv_wsum.push(inv);
        }

        let (df_a, n_components) = compute_df_a(&fe_eff, &g_act);

        let df_a_non_nested = if cluster_cols.is_empty() || m_dims == 0 {
            df_a
        } else {
            let mut non_nested_fe = Vec::new();
            let mut non_nested_g = Vec::new();
            for m in 0..m_dims {
                let nested =
                    is_fe_nested_in_clusters(&fe_eff[m], g_act[m], &active_indices, cluster_cols);
                if !nested {
                    non_nested_fe.push(fe_eff[m].clone());
                    non_nested_g.push(g_act[m]);
                }
            }
            compute_df_a(&non_nested_fe, &non_nested_g).0
        };

        Ok(Self {
            n_orig: n,
            n_eff,
            n_dropped,
            active_indices,
            weights_eff,
            is_unweighted,
            fe_eff,
            g_act,
            inv_wsum,
            df_a,
            df_a_non_nested,
            n_components,
        })
    }

    /// Demean multiple columns (`cols`, each of length `n_eff`) in place via symmetric Halperin MAP (single-threaded).
    pub fn demean_columns(
        &self,
        cols: &mut [Vec<f64>],
        tol: f64,
        max_iters: usize,
    ) -> Result<usize> {
        self.demean_columns_threaded(cols, tol, max_iters, 1)
    }

    /// Demean multiple columns (`cols`, each of length `n_eff`) in place via symmetric Halperin MAP,
    /// parallelizing across columns with `std::thread::scope` when `threads > 1`.
    pub fn demean_columns_threaded(
        &self,
        cols: &mut [Vec<f64>],
        tol: f64,
        max_iters: usize,
        threads: usize,
    ) -> Result<usize> {
        if self.fe_eff.is_empty() || cols.is_empty() {
            return Ok(0);
        }
        for col in cols.iter() {
            if col.len() != self.n_eff {
                return Err(MmqregError::InvalidInput(format!(
                    "column length {} != n_eff {}",
                    col.len(),
                    self.n_eff
                )));
            }
        }

        let m_dims = self.fe_eff.len();
        let max_g = *self.g_act.iter().max().unwrap_or(&0);

        // Multi-threaded independent per-column MAP when threads > 1 and workload is large enough
        let eff_threads = threads.min(cols.len());
        if eff_threads > 1 && self.n_eff >= 8192 {
            let chunk = cols.len().div_ceil(eff_threads);
            let max_it: usize = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(eff_threads);
                for slice in cols.chunks_mut(chunk) {
                    handles.push(scope.spawn(move || {
                        let mut gsum = vec![0.0_f64; max_g];
                        let mut local_max_it = 0usize;
                        for col in slice.iter_mut() {
                            let it =
                                self.demean_single_col_in_place(col, tol, max_iters, &mut gsum);
                            if it > local_max_it {
                                local_max_it = it;
                            }
                        }
                        local_max_it
                    }));
                }
                handles
                    .into_iter()
                    .filter_map(|h| h.join().ok())
                    .max()
                    .unwrap_or(0)
            });
            return Ok(max_it);
        }

        if m_dims == 1 {
            let fe = &self.fe_eff[0];
            let inv = &self.inv_wsum[0];
            let g_cnt = self.g_act[0];
            let mut gsum = vec![0.0_f64; g_cnt];
            for col in cols.iter_mut() {
                if self.is_unweighted {
                    let _ = project_single_fe_unweighted(col, fe, inv, g_cnt, &mut gsum);
                } else {
                    let _ = project_single_fe_weighted(
                        col,
                        fe,
                        &self.weights_eff,
                        inv,
                        g_cnt,
                        &mut gsum,
                    );
                }
            }
            return Ok(1);
        }

        let mut gsum = vec![0.0_f64; max_g];
        let mut iters = 0;
        for iter in 1..=max_iters {
            iters = iter;
            let mut max_delta = 0.0_f64;
            for col in cols.iter_mut() {
                let d = self.sweep_symmetric_col(col, &mut gsum);
                if d > max_delta {
                    max_delta = d;
                }
            }
            if max_delta <= tol {
                break;
            }
        }
        Ok(iters)
    }

    fn demean_single_col_in_place(
        &self,
        col: &mut [f64],
        tol: f64,
        max_iters: usize,
        gsum: &mut [f64],
    ) -> usize {
        if self.fe_eff.len() == 1 {
            if self.is_unweighted {
                let _ = project_single_fe_unweighted(
                    col,
                    &self.fe_eff[0],
                    &self.inv_wsum[0],
                    self.g_act[0],
                    gsum,
                );
            } else {
                let _ = project_single_fe_weighted(
                    col,
                    &self.fe_eff[0],
                    &self.weights_eff,
                    &self.inv_wsum[0],
                    self.g_act[0],
                    gsum,
                );
            }
            return 1;
        }
        let mut iters = 0;
        for iter in 1..=max_iters {
            iters = iter;
            let d = self.sweep_symmetric_col(col, gsum);
            if d <= tol {
                break;
            }
        }
        iters
    }

    #[inline]
    fn sweep_symmetric_col(&self, col: &mut [f64], gsum: &mut [f64]) -> f64 {
        let m_dims = self.fe_eff.len();
        let mut max_delta = 0.0_f64;
        if self.is_unweighted {
            for m in 0..m_dims {
                let d = project_single_fe_unweighted(
                    col,
                    &self.fe_eff[m],
                    &self.inv_wsum[m],
                    self.g_act[m],
                    gsum,
                );
                if d > max_delta {
                    max_delta = d;
                }
            }
            for m in (0..(m_dims - 1)).rev() {
                let d = project_single_fe_unweighted(
                    col,
                    &self.fe_eff[m],
                    &self.inv_wsum[m],
                    self.g_act[m],
                    gsum,
                );
                if d > max_delta {
                    max_delta = d;
                }
            }
        } else {
            for m in 0..m_dims {
                let d = project_single_fe_weighted(
                    col,
                    &self.fe_eff[m],
                    &self.weights_eff,
                    &self.inv_wsum[m],
                    self.g_act[m],
                    gsum,
                );
                if d > max_delta {
                    max_delta = d;
                }
            }
            for m in (0..(m_dims - 1)).rev() {
                let d = project_single_fe_weighted(
                    col,
                    &self.fe_eff[m],
                    &self.weights_eff,
                    &self.inv_wsum[m],
                    self.g_act[m],
                    gsum,
                );
                if d > max_delta {
                    max_delta = d;
                }
            }
        }
        max_delta
    }
}

#[inline]
fn project_single_fe_unweighted(
    col: &mut [f64],
    fe: &[u32],
    inv_wsum: &[f64],
    g_cnt: usize,
    gsum: &mut [f64],
) -> f64 {
    let gs = &mut gsum[..g_cnt];
    gs.fill(0.0);
    for (&v, &g) in col.iter().zip(fe.iter()) {
        gs[g as usize] += v;
    }
    let mut max_abs = 0.0_f64;
    for (m, &inv) in gs.iter_mut().zip(inv_wsum.iter()) {
        let val = *m * inv;
        *m = val;
        let a = val.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    for (v, &g) in col.iter_mut().zip(fe.iter()) {
        *v -= gs[g as usize];
    }
    max_abs
}

#[inline]
fn project_single_fe_weighted(
    col: &mut [f64],
    fe: &[u32],
    weights: &[f64],
    inv_wsum: &[f64],
    g_cnt: usize,
    gsum: &mut [f64],
) -> f64 {
    let gs = &mut gsum[..g_cnt];
    gs.fill(0.0);
    for ((&v, &w), &g) in col.iter().zip(weights.iter()).zip(fe.iter()) {
        gs[g as usize] += w * v;
    }
    let mut max_abs = 0.0_f64;
    for (m, &inv) in gs.iter_mut().zip(inv_wsum.iter()) {
        let val = *m * inv;
        *m = val;
        let a = val.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    for (v, &g) in col.iter_mut().zip(fe.iter()) {
        *v -= gs[g as usize];
    }
    max_abs
}

pub(crate) fn remap_dense_fast(raw: &[u32]) -> (Vec<u32>, usize) {
    let n = raw.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let max_val = raw.iter().copied().max().unwrap_or(0) as usize;
    let direct_cap = (4 * n).clamp(4096, 1 << 22);
    if max_val < direct_cap {
        let mut map = vec![u32::MAX; max_val + 1];
        let mut out = Vec::with_capacity(n);
        let mut next = 0u32;
        for &v in raw {
            let idx = v as usize;
            let mapped = if map[idx] == u32::MAX {
                let id = next;
                map[idx] = id;
                next += 1;
                id
            } else {
                map[idx]
            };
            out.push(mapped);
        }
        return (out, next as usize);
    }

    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for &v in raw {
        let next = map.len() as u32;
        let id = *map.entry(v).or_insert(next);
        out.push(id);
    }
    (out, map.len())
}

fn compute_df_a(fe_eff: &[Vec<u32>], g_act: &[usize]) -> (usize, usize) {
    match fe_eff.len() {
        0 => (0, 0),
        1 => (g_act[0], g_act[0]),
        _ => {
            let g0 = g_act[0];
            let g1 = g_act[1];
            let total = g0 + g1;
            let mut parent: Vec<usize> = (0..total).collect();
            let mut n_comp = total;

            let find = |parent: &mut [usize], mut x: usize| -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            };

            let fe0 = &fe_eff[0];
            let fe1 = &fe_eff[1];
            for (&f0, &f1) in fe0.iter().zip(fe1.iter()) {
                let u = f0 as usize;
                let v = g0 + (f1 as usize);
                let ru = find(&mut parent, u);
                let rv = find(&mut parent, v);
                if ru != rv {
                    parent[rv] = ru;
                    n_comp -= 1;
                }
            }
            let mut df = g0 + g1 - n_comp;
            for &gm in g_act.iter().skip(2) {
                df += gm.saturating_sub(1);
            }
            (df, n_comp)
        }
    }
}

fn is_fe_nested_in_clusters(
    fe_col_eff: &[u32],
    g_fe: usize,
    active_indices: &[usize],
    cluster_cols: &[&[u32]],
) -> bool {
    for cl_col in cluster_cols {
        let mut seen = vec![u64::MAX; g_fe];
        let mut nested = true;
        for (&fg_u32, &orig_i) in fe_col_eff.iter().zip(active_indices.iter()) {
            let fg = fg_u32 as usize;
            let cid = cl_col[orig_i] as u64;
            if seen[fg] == u64::MAX {
                seen[fg] = cid;
            } else if seen[fg] != cid {
                nested = false;
                break;
            }
        }
        if nested {
            return true;
        }
    }
    false
}
