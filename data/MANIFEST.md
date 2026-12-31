# Data Manifest (`mmqreg-rs`)

Every empirical benchmark, parity check, and unit/integration test in `mmqreg-rs` traces to a checksum-verified dataset listed below.

## Real Public Empirical Datasets

| File | Source & Vintage | Rows | Cols | Size (bytes) | SHA-256 | Primary Estimator Use |
|---|---|---:|---:|---:|---|---|
| `data/nlswork.csv` | U.S. National Longitudinal Survey of Young Women (NLSW 1968–1988, 14–24 years old in 1968), exported from StataNow 19.5 SE `webuse nlswork` (vintage `27 Nov 2024`, `stata-press.com/data/r19/nlswork.dta`) | 28,534 | 21 | 2,152,816 | `3e735e3b3eec26affbfef061a3497747e74660640210bb312dec28e0cc6a59a4` | `mmqreg` / `xtqreg` 2-way & 3-way HDFE (`ind_code + year`, `idcode + year`, `ind_code + occ_code + year`), real missing values & singleton dropping; empirical basis for `200,000`-row stress panel |
| `data/sipp1991_401k.csv` | U.S. Survey of Income and Program Participation (1991 SIPP), canonical Chernozhukov & Hansen (2004, *REStat*; 2005; 2008) 401(k) household wealth dataset (`DoubleML` / `hdm` public mirror) | 9,915 | 14 | 510,098 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` | `ivqreg2` (IQR + Kaplan–Sun Smoothed GMM + weak-IV-robust dual inference): `net_tfa` on endogenous `p401` instrumented by `e401` with 9 household controls |
| `data/chilean.csv` | Chilean Manufacturing Plant Panel (ENIAM / Levinsohn–Petrin–Ackerberg–Caves–Frazer public production-function panel, 497 plants × 11 years) | 2,544 | 8 | 248,204 | `ba3db35eed094522dbdb55332f3bd2ec0299dc903e11773f545356e7582470de` | `qregpd` (Powell 2022 nonadditive FE panel QTE via Smoothed 2-Step GMM + 4-chain adaptive MCMC) and `mmqreg` plant-year panel |

### Real-World Missingness & Panel Structure Notes
- **`data/nlswork.csv`** contains genuine item nonresponse (`tenure`: 433 missing, `ind_code`: 341, `occ_code`: 121, `age`: 24, `msp`: 16, `south`: 8, `not_smsa`: 8, `union`: 9,296) and unbalanced panel singletons (`553` single-observation `idcode` workers in the core `28,078`-row complete-case extract, leaving `27,525` effective observations across `4,146` workers and `15` interview years). Under `ind_code + year` 2-way HDFE, `27,741` complete rows remain with strictly positive scale (`min_scale = 0.1636`). Under `idcode + year` 2-way HDFE, `59` short-$T$ observations have negative unrestricted fitted scale, exercising `ScalePolicy::DropNonPositive` (iteratively trimming to `27,466` strictly positive-scale rows).
- **`data/sipp1991_401k.csv`** has `0` missing entries across `9,915` U.S. households (`net_tfa` ranges from `-$502,302` to `$1,536,798`; `p401` participation rate `26.2%`, `e401` eligibility rate `37.1%`, strong first-stage $F > 15{,}000$).
- **`data/chilean.csv`** has `0` missing entries across `2,544` plant-year observations (`497` unique plants, `11` years; `91` singleton plants when absorbing `idvar + timevar`).

## Binary `MMQREG01` Cross-ISA Parity Fixtures (Silicon ARM64+NEON / C `-O3` / Pure Rust)

| File | Description | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `data/mmqreg_odd_1k.bin` | $N = 1{,}001$, $K = 4$, $Q = 3$, 2-way HDFE ($G_1 = 40, G_2 = 25$), 2 injected singletons (`n_eff = 999`) | 52,140 | `53e96bddf55f6adb263cd18b7c2f643d464934012a46292a700c2c0e81bc7aca` |
| `data/mmqreg_parity_2k.bin` | $N = 2{,}000$, $K = 5$, $Q = 3$, 2-way HDFE ($G_1 = 80, G_2 = 40$), 2 injected singletons (`n_eff = 1,998`) | 120,088 | `cc8a5023e082627cc7b9626c6acbe7c0563d9f96268a9b6450775d16198fe315` |
| `data/mmqreg_scale_50k.bin` | $N = 50{,}000$, $K = 6$, $Q = 3$, 2-way HDFE ($G_1 = 500, G_2 = 200, G_{\text{cl}} = 100$) | 3,400,088 | `5d13026dc754498ca6c1d4515359f69dec9bb193207432af10d1b50ae13bb2c1` |

## Large-Scale Empirical Stress Workload (`nlswork_scale_200k`)

Generated deterministically at benchmark time from `data/nlswork.csv` (replicated & stratified across $N = 200{,}000$ panel observations, $K = 5$ real wage regressors, $Q = 5$ quantiles $\tau \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$, $G_1 = 2{,}000$ worker-strata FE, $G_2 = 150$ industry-year FE, $G_{\text{cl}} = 500$ clusters) inside a temporary directory so committed repository size stays compact while measuring genuine large-scale multi-engine scaling across Rust, ARM64+NEON Silicon, C `-O3`, Python, R, and StataNow 19.5 SE.
