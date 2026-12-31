//! Multi-way High-Dimensional Fixed Effects (HDFE) singleton dropping, exact DoF, and MAP demeaning.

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
    /// Dense remapped FE group IDs per FE dimension (`fe_eff[m][i] in 0..g_act[m]`).
    pub fe_eff: Vec<Vec<usize>>,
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
        let mut fe_dense: Vec<Vec<usize>> = Vec::with_capacity(m_dims);
        let mut fe_max_g: Vec<usize> = Vec::with_capacity(m_dims);
        for col in fe_cols {
            let (dense, g) = remap_dense(col);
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
            let mut counts: Vec<Vec<usize>> = fe_max_g.iter().map(|&g| vec![0; g]).collect();
            loop {
                for cnt in counts.iter_mut().take(m_dims) {
                    cnt.fill(0);
                }
                for i in 0..n {
                    if !active[i] {
                        continue;
                    }
                    for m in 0..m_dims {
                        counts[m][fe_dense[m][i]] += 1;
                    }
                }
                let mut dropped_any = false;
                for i in 0..n {
                    if !active[i] {
                        continue;
                    }
                    let mut is_sing = false;
                    for m in 0..m_dims {
                        if counts[m][fe_dense[m][i]] <= 1 {
                            is_sing = true;
                            break;
                        }
                    }
                    if is_sing {
                        active[i] = false;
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

        let weights_eff: Vec<f64> = match weights {
            Some(w) => active_indices.iter().map(|&i| w[i]).collect(),
            None => vec![1.0; n_eff],
        };

        let mut fe_eff: Vec<Vec<usize>> = Vec::with_capacity(m_dims);
        let mut g_act: Vec<usize> = Vec::with_capacity(m_dims);
        let mut inv_wsum: Vec<Vec<f64>> = Vec::with_capacity(m_dims);
        for m in 0..m_dims {
            let mut map = vec![usize::MAX; fe_max_g[m]];
            let mut next_id = 0usize;
            let mut eff_col = Vec::with_capacity(n_eff);
            for &orig_i in &active_indices {
                let raw_id = fe_dense[m][orig_i];
                let mapped = if map[raw_id] == usize::MAX {
                    let id = next_id;
                    map[raw_id] = id;
                    next_id += 1;
                    id
                } else {
                    map[raw_id]
                };
                eff_col.push(mapped);
            }
            let mut wsum = vec![0.0_f64; next_id];
            for (i, &g) in eff_col.iter().enumerate() {
                wsum[g] += weights_eff[i];
            }
            let inv: Vec<f64> = wsum
                .iter()
                .map(|&s| if s > 0.0 { 1.0 / s } else { 0.0 })
                .collect();
            fe_eff.push(eff_col);
            g_act.push(next_id);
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
            fe_eff,
            g_act,
            inv_wsum,
            df_a,
            df_a_non_nested,
            n_components,
        })
    }

    /// Demean multiple columns (`cols`, each of length `n_eff`) in place via symmetric Halperin MAP.
    pub fn demean_columns(
        &self,
        cols: &mut [Vec<f64>],
        tol: f64,
        max_iters: usize,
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
        if m_dims == 1 {
            let fe = &self.fe_eff[0];
            let inv = &self.inv_wsum[0];
            let g_cnt = self.g_act[0];
            let mut gsum = vec![0.0_f64; g_cnt];
            for col in cols.iter_mut() {
                gsum.fill(0.0);
                for i in 0..self.n_eff {
                    gsum[fe[i]] += self.weights_eff[i] * col[i];
                }
                for g in 0..g_cnt {
                    gsum[g] *= inv[g];
                }
                for i in 0..self.n_eff {
                    col[i] -= gsum[fe[i]];
                }
            }
            return Ok(1);
        }

        let max_g = *self.g_act.iter().max().unwrap_or(&0);
        let mut gsum = vec![0.0_f64; max_g];
        let mut max_delta;
        let mut iters = 0;

        for iter in 1..=max_iters {
            iters = iter;
            max_delta = 0.0_f64;
            for col in cols.iter_mut() {
                for m in 0..m_dims {
                    let delta = project_single_fe(
                        col,
                        &self.fe_eff[m],
                        &self.weights_eff,
                        &self.inv_wsum[m],
                        self.g_act[m],
                        &mut gsum,
                    );
                    if delta > max_delta {
                        max_delta = delta;
                    }
                }
                for m in (0..(m_dims - 1)).rev() {
                    let delta = project_single_fe(
                        col,
                        &self.fe_eff[m],
                        &self.weights_eff,
                        &self.inv_wsum[m],
                        self.g_act[m],
                        &mut gsum,
                    );
                    if delta > max_delta {
                        max_delta = delta;
                    }
                }
            }
            if max_delta <= tol {
                break;
            }
        }
        Ok(iters)
    }
}

fn project_single_fe(
    col: &mut [f64],
    fe: &[usize],
    weights: &[f64],
    inv_wsum: &[f64],
    g_cnt: usize,
    gsum: &mut [f64],
) -> f64 {
    gsum[..g_cnt].fill(0.0);
    for i in 0..col.len() {
        gsum[fe[i]] += weights[i] * col[i];
    }
    for g in 0..g_cnt {
        gsum[g] *= inv_wsum[g];
    }
    let mut max_abs = 0.0_f64;
    for i in 0..col.len() {
        let mean_g = gsum[fe[i]];
        let a = mean_g.abs();
        if a > max_abs {
            max_abs = a;
        }
        col[i] -= mean_g;
    }
    max_abs
}

fn remap_dense(raw: &[u32]) -> (Vec<usize>, usize) {
    let mut map: HashMap<u32, usize> = HashMap::new();
    let mut out = Vec::with_capacity(raw.len());
    for &v in raw {
        let next = map.len();
        let id = *map.entry(v).or_insert(next);
        out.push(id);
    }
    (out, map.len())
}

fn compute_df_a(fe_eff: &[Vec<usize>], g_act: &[usize]) -> (usize, usize) {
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
            for i in 0..fe0.len() {
                let u = fe0[i];
                let v = g0 + fe1[i];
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
    fe_col_eff: &[usize],
    g_fe: usize,
    active_indices: &[usize],
    cluster_cols: &[&[u32]],
) -> bool {
    for cl_col in cluster_cols {
        let mut seen = vec![u64::MAX; g_fe];
        let mut nested = true;
        for (i, &orig_i) in active_indices.iter().enumerate() {
            let fg = fe_col_eff[i];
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
