//! Dense linear algebra, Cholesky/PSD projection, distributions, and primal-dual interior-point QR.

use crate::error::{MmqregError, Result};

/// Solve `A * X = B` for `k x k` matrix `A` (row-major) and `k x rhs` `B` via
/// row/column-equilibrated partial-pivot Gauss-Jordan elimination (scale-invariant across orders of magnitude).
pub(crate) fn solve_linear(a: &[f64], b: &[f64], k: usize, rhs: usize) -> Result<Vec<f64>> {
    if k == 0 {
        return Ok(Vec::new());
    }
    if a.len() != k * k || b.len() != k * rhs {
        return Err(MmqregError::InvalidInput(
            "matrix dimension mismatch in solve_linear".into(),
        ));
    }
    let mut mat = a.to_vec();
    let mut out = b.to_vec();

    // Row equilibration: scale each row by its infinity norm
    let mut col_scale = vec![1.0_f64; k];
    for r in 0..k {
        let mut rmax = 0.0_f64;
        for c in 0..k {
            let v = mat[r * k + c].abs();
            if v > rmax {
                rmax = v;
            }
        }
        if !rmax.is_finite() || rmax <= 1e-30 {
            return Err(MmqregError::NumericalFailure(format!(
                "zero or non-finite row {r} in solve_linear"
            )));
        }
        let inv_r = 1.0 / rmax;
        for c in 0..k {
            mat[r * k + c] *= inv_r;
        }
        for c in 0..rhs {
            out[r * rhs + c] *= inv_r;
        }
    }
    // Column equilibration on row-scaled matrix
    for c in 0..k {
        let mut cmax = 0.0_f64;
        for r in 0..k {
            let v = mat[r * k + c].abs();
            if v > cmax {
                cmax = v;
            }
        }
        if !cmax.is_finite() || cmax <= 1e-30 {
            return Err(MmqregError::NumericalFailure(format!(
                "zero or non-finite column {c} in solve_linear"
            )));
        }
        let inv_c = 1.0 / cmax;
        col_scale[c] = inv_c;
        for r in 0..k {
            mat[r * k + c] *= inv_c;
        }
    }

    let piv_tol = 1e-12_f64;

    for col in 0..k {
        let mut piv_row = col;
        let mut max_val = mat[col * k + col].abs();
        for r in (col + 1)..k {
            let v = mat[r * k + col].abs();
            if v > max_val {
                max_val = v;
                piv_row = r;
            }
        }
        if !max_val.is_finite() || max_val <= piv_tol {
            return Err(MmqregError::NumericalFailure(format!(
                "singular matrix at pivot column {col} (scaled max_val={max_val:.3e})"
            )));
        }
        if piv_row != col {
            for c in col..k {
                mat.swap(col * k + c, piv_row * k + c);
            }
            for c in 0..rhs {
                out.swap(col * rhs + c, piv_row * rhs + c);
            }
        }
        let inv_piv = 1.0 / mat[col * k + col];
        for c in col..k {
            mat[col * k + c] *= inv_piv;
        }
        for c in 0..rhs {
            out[col * rhs + c] *= inv_piv;
        }
        for r in 0..k {
            if r == col {
                continue;
            }
            let factor = mat[r * k + col];
            if factor == 0.0 {
                continue;
            }
            for c in col..k {
                mat[r * k + c] -= factor * mat[col * k + c];
            }
            for c in 0..rhs {
                out[r * rhs + c] -= factor * out[col * rhs + c];
            }
        }
    }
    for r in 0..k {
        let sc = col_scale[r];
        for c in 0..rhs {
            out[r * rhs + c] *= sc;
        }
    }
    Ok(out)
}

/// Invert a `k x k` matrix via partial-pivot Gauss-Jordan elimination.
pub(crate) fn invert_matrix(a: &[f64], k: usize) -> Result<Vec<f64>> {
    let mut eye = vec![0.0; k * k];
    for i in 0..k {
        eye[i * k + i] = 1.0;
    }
    solve_linear(a, &eye, k, k)
}

/// Cholesky lower-triangular factor `L` (`A = L L'`) into pre-allocated buffer `l`.
pub(crate) fn cholesky_lower_into(a: &[f64], k: usize, l: &mut [f64]) -> Result<()> {
    if a.len() != k * k || l.len() != k * k {
        return Err(MmqregError::InvalidInput(
            "cholesky dimension mismatch".into(),
        ));
    }
    l.fill(0.0);
    for i in 0..k {
        for j in 0..=i {
            let mut sum = a[i * k + j];
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(MmqregError::NumericalFailure(
                        "matrix is not positive definite in Cholesky".into(),
                    ));
                }
                l[i * k + j] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    Ok(())
}

/// Cholesky lower-triangular factor `L` (`A = L L'`) for symmetric PD `k x k` matrix `A`.
pub(crate) fn cholesky_lower(a: &[f64], k: usize) -> Result<Vec<f64>> {
    let mut l = vec![0.0_f64; k * k];
    cholesky_lower_into(a, k, &mut l)?;
    Ok(l)
}

/// Solve `(L L') x = b` in place given lower-triangular `L` (size `k x k`). Zero heap allocations.
pub(crate) fn cholesky_solve_into(l: &[f64], b: &[f64], k: usize, out: &mut [f64]) {
    for i in 0..k {
        let mut s = b[i];
        let row = &l[i * k..i * k + i];
        for j in 0..i {
            s -= row[j] * out[j];
        }
        out[i] = s / l[i * k + i];
    }
    for i in (0..k).rev() {
        let mut s = out[i];
        for j in (i + 1)..k {
            s -= l[j * k + i] * out[j];
        }
        out[i] = s / l[i * k + i];
    }
}

/// Column-pivoted Householder QR rank detection directly on `X` (`k` columns of length `n`),
/// operating on `kappa(X)` instead of `kappa(X'X) = kappa(X)^2`.
/// Returns `(kept_original_indices_sorted, estimated_condition_number)`.
pub(crate) fn pivoted_qr_full_rank(
    x_cols: &[Vec<f64>],
    weights: Option<&[f64]>,
    tol: f64,
) -> (Vec<usize>, f64) {
    let k = x_cols.len();
    if k == 0 {
        return (Vec::new(), 1.0);
    }
    let n = x_cols[0].len();
    if n == 0 {
        return (Vec::new(), f64::INFINITY);
    }

    // Build unit-norm equilibrated columns so rank detection is invariant to regressor units
    let mut work: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut perm: Vec<usize> = Vec::with_capacity(k);
    let mut col_norms_sq: Vec<f64> = Vec::with_capacity(k);
    for (orig_j, col) in x_cols.iter().enumerate() {
        let mut c: Vec<f64> = match weights {
            Some(w) => col
                .iter()
                .zip(w)
                .map(|(&xi, &wi)| xi * wi.max(0.0).sqrt())
                .collect(),
            None => col.clone(),
        };
        let nsq: f64 = c.iter().map(|&v| v * v).sum();
        let nrm = nsq.sqrt();
        if !nrm.is_finite() || nrm <= 1e-15 {
            continue;
        }
        let inv = 1.0 / nrm;
        for v in &mut c {
            *v *= inv;
        }
        work.push(c);
        perm.push(orig_j);
        col_norms_sq.push(1.0);
    }

    let k_nz = work.len();
    if k_nz == 0 {
        return (Vec::new(), f64::INFINITY);
    }

    let max_rank = k_nz.min(n);
    let mut r_diag_abs: Vec<f64> = Vec::with_capacity(max_rank);
    let mut kept: Vec<usize> = Vec::with_capacity(max_rank);
    let r_tol = tol;

    for step in 0..max_rank {
        // Choose remaining column with largest residual 2-norm
        let mut piv = step;
        let mut best_sq = col_norms_sq[step];
        for (j, &sq) in col_norms_sq.iter().enumerate().take(k_nz).skip(step + 1) {
            if sq > best_sq {
                best_sq = sq;
                piv = j;
            }
        }
        if !best_sq.is_finite() || best_sq.sqrt() <= r_tol {
            break;
        }
        if piv != step {
            work.swap(step, piv);
            perm.swap(step, piv);
            col_norms_sq.swap(step, piv);
        }

        // Compute Householder vector v for work[step][step..n]
        let x0 = work[step][step];
        let mut tail_sq = 0.0_f64;
        for &v in &work[step][(step + 1)..n] {
            tail_sq += v * v;
        }
        let norm = (x0 * x0 + tail_sq).sqrt();
        if !norm.is_finite() || norm <= r_tol {
            break;
        }
        r_diag_abs.push(norm);
        kept.push(perm[step]);

        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let u0 = x0 + sign * norm;
        let mut v_norm_sq = u0 * u0 + tail_sq;
        if v_norm_sq <= 1e-30 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        work[step][step] = u0;

        // Apply reflection to remaining columns (step+1..k) and update residual norms
        let (left, right) = work.split_at_mut(step + 1);
        let v_col = &left[step][step..n];
        for (offset, col) in right.iter_mut().enumerate() {
            let mut dot = 0.0_f64;
            for (vi, &ci) in v_col.iter().zip(&col[step..n]) {
                dot += vi * ci;
            }
            let scale = beta * dot;
            for (vi, ci) in v_col.iter().zip(&mut col[step..n]) {
                *ci -= scale * vi;
            }
            // Recompute exact tail squared norm to avoid catastrophic cancellation
            let mut rem_sq = 0.0_f64;
            for &val in &col[(step + 1)..n] {
                rem_sq += val * val;
            }
            col_norms_sq[step + 1 + offset] = rem_sq;
        }
        let _ = &mut v_norm_sq;
    }

    kept.sort_unstable();
    let cond = match (r_diag_abs.first(), r_diag_abs.last()) {
        (Some(&hi), Some(&lo)) if lo > 0.0 => hi / lo,
        _ => f64::INFINITY,
    };
    (kept, cond)
}

/// Symmetric Jacobi eigendecomposition: returns `(eigenvalues, eigenvectors_row_major_cols)`.
pub(crate) fn symmetric_eigen(mat: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            a[i * k + j] = 0.5 * (mat[i * k + j] + mat[j * k + i]);
        }
    }
    let mut v = vec![0.0; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    for _ in 0..(50 * k * k + 20) {
        let mut p = 0;
        let mut q = 0;
        let mut max_off = 0.0_f64;
        for i in 0..k {
            for j in (i + 1)..k {
                let val = a[i * k + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
        let app = a[p * k + p];
        let aqq = a[q * k + q];
        let apq = a[p * k + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * k + p] = app - t * apq;
        a[q * k + q] = aqq + t * apq;
        a[p * k + q] = 0.0;
        a[q * k + p] = 0.0;
        for r in 0..k {
            if r == p || r == q {
                continue;
            }
            let arp = a[r * k + p];
            let arq = a[r * k + q];
            a[r * k + p] = c * arp - s * arq;
            a[p * k + r] = a[r * k + p];
            a[r * k + q] = s * arp + c * arq;
            a[q * k + r] = a[r * k + q];
        }
        for r in 0..k {
            let vrp = v[r * k + p];
            let vrq = v[r * k + q];
            v[r * k + p] = c * vrp - s * vrq;
            v[r * k + q] = s * vrp + c * vrq;
        }
    }
    let evals: Vec<f64> = (0..k).map(|d| a[d * k + d]).collect();
    (evals, v)
}

/// Moore-Penrose pseudoinverse of a symmetric `k x k` matrix via Jacobi SVD/eigendecomposition.
/// Returns `(pinv, numerical_rank)`.
pub(crate) fn pinv_symmetric(mat: &[f64], k: usize, rtol: f64) -> (Vec<f64>, usize) {
    if k == 0 {
        return (Vec::new(), 0);
    }
    let (evals, v) = symmetric_eigen(mat, k);
    let max_ev = evals.iter().map(|e| e.abs()).fold(0.0_f64, f64::max);
    let cutoff = (max_ev * rtol).max(1e-15);
    let mut out = vec![0.0_f64; k * k];
    let mut rank = 0usize;
    for d in 0..k {
        let lam = evals[d];
        if lam.abs() <= cutoff || !lam.is_finite() {
            continue;
        }
        rank += 1;
        let inv_lam = 1.0 / lam;
        for i in 0..k {
            let vi = v[i * k + d] * inv_lam;
            for j in 0..k {
                out[i * k + j] += vi * v[j * k + d];
            }
        }
    }
    (out, rank)
}

/// Identify non-collinear column indices from a `k x k` Gram matrix `X'X` via pivoted Cholesky.
pub(crate) fn identify_full_rank_cols(xtx: &[f64], k: usize, tol: f64) -> Vec<usize> {
    if k == 0 {
        return Vec::new();
    }
    let mut diag = vec![0.0; k];
    let mut max_diag = 0.0_f64;
    for i in 0..k {
        diag[i] = xtx[i * k + i].max(0.0);
        if diag[i] > max_diag {
            max_diag = diag[i];
        }
    }
    if max_diag <= 1e-20 || !max_diag.is_finite() {
        return Vec::new();
    }
    let mut l_mat = vec![0.0; k * k];
    let mut keep = Vec::new();
    for j in 0..k {
        let mut s = xtx[j * k + j];
        for &p in &keep {
            let v = l_mat[j * k + p];
            s -= v * v;
        }
        let scale = diag[j].max(max_diag * 1e-12).max(1e-20);
        if s > tol * scale && s.is_finite() {
            let d = s.sqrt();
            l_mat[j * k + j] = d;
            for i in (j + 1)..k {
                let mut dot = xtx[i * k + j];
                for &p in &keep {
                    dot -= l_mat[i * k + p] * l_mat[j * k + p];
                }
                l_mat[i * k + j] = dot / d;
            }
            keep.push(j);
        }
    }
    keep
}

/// Project a symmetric `k x k` matrix onto the PSD cone via Jacobi eigendecomposition.
pub(crate) fn project_psd(mat: &[f64], k: usize) -> Vec<f64> {
    if k == 0 {
        return Vec::new();
    }
    let (evals, v) = symmetric_eigen(mat, k);
    let mut out = vec![0.0; k * k];
    for (d, &ev) in evals.iter().enumerate() {
        let lam = ev.max(0.0);
        if lam == 0.0 {
            continue;
        }
        for i in 0..k {
            let vi = v[i * k + d] * lam;
            for j in 0..k {
                out[i * k + j] += vi * v[j * k + d];
            }
        }
    }
    out
}

/// Matrix-vector product `A * v` for row-major `r x c` matrix `A`.
pub(crate) fn mat_vec_mul(mat: &[f64], vec: &[f64], r: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; r];
    for i in 0..r {
        let mut s = 0.0;
        let row = &mat[i * c..(i + 1) * c];
        for j in 0..c {
            s += row[j] * vec[j];
        }
        out[i] = s;
    }
    out
}

/// Matrix-matrix product `A * B` for row-major `r x m` `A` and `m x c` `B`.
pub(crate) fn mat_mul(a: &[f64], b: &[f64], r: usize, m: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; r * c];
    for i in 0..r {
        for l in 0..m {
            let ail = a[i * m + l];
            if ail == 0.0 {
                continue;
            }
            for j in 0..c {
                out[i * c + j] += ail * b[l * c + j];
            }
        }
    }
    out
}

/// Sandwich product `bread * meat * bread'` for symmetric `k x k` matrices.
pub(crate) fn sandwich(bread: &[f64], meat: &[f64], k: usize) -> Vec<f64> {
    let tmp = mat_mul(bread, meat, k, k, k);
    let mut out = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut s = 0.0;
            for l in 0..k {
                s += tmp[i * k + l] * bread[j * k + l];
            }
            out[i * k + j] = s;
        }
    }
    out
}

/// Standard normal density `phi(z)`.
#[inline]
pub(crate) fn norm_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// High-accuracy `erf(x)` via Cody (1969) rational Chebyshev approximation (`< 1e-15`).
pub(crate) fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax < 1e-16 {
        return 0.0;
    }
    if ax >= 6.0 {
        return sign;
    }
    if ax <= 0.46875 {
        let a = [
            3.161_123_743_870_565_6e0,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        let b = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
        ];
        let ysq = ax * ax;
        let num = (((a[4] * ysq + a[0]) * ysq + a[1]) * ysq + a[2]) * ysq + a[3];
        let den = (((ysq + b[0]) * ysq + b[1]) * ysq + b[2]) * ysq + b[3];
        return x * (num / den);
    }
    if ax <= 4.0 {
        let c = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_375,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_3e3,
            2.153_115_354_746_038_4e-8,
        ];
        let d = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let mut xnum = c[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + c[i]) * ax;
            xden = (xden + d[i]) * ax;
        }
        let erfc = ((-ax * ax).exp()) * ((xnum + c[7]) / (xden + d[7]));
        return sign * (1.0 - erfc);
    }
    let p = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_228e-2,
        6.587_491_615_298_378e-4,
        1.631_538_713_730_209_8e-2,
    ];
    let q = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_5e0,
        5.279_051_029_514_285e-1,
        6.051_834_131_244_132e-2,
        2.335_204_976_268_691_9e-3,
    ];
    let ysq = 1.0 / (ax * ax);
    let mut xnum = p[5] * ysq;
    let mut xden = ysq;
    for i in 0..4 {
        xnum = (xnum + p[i]) * ysq;
        xden = (xden + q[i]) * ysq;
    }
    let res = ysq * (xnum + p[4]) / (xden + q[4]);
    let erfc = ((-ax * ax).exp()) * ((0.564_189_583_547_756_3 - res) / ax);
    sign * (1.0 - erfc)
}

/// Standard normal CDF `Phi(z)` (`< 1e-15`).
#[inline]
pub(crate) fn norm_cdf(z: f64) -> f64 {
    const INV_SQRT_2: f64 = 0.707_106_781_186_547_5;
    0.5 * (1.0 + erf_approx(z * INV_SQRT_2))
}

/// Inverse standard normal CDF `Phi^{-1}(p)` via Acklam rational approximation + Halley step.
pub(crate) fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    for _ in 0..2 {
        let err = norm_cdf(x) - p;
        let pdf = norm_pdf(x);
        if pdf > 1e-30 {
            x -= err / pdf;
        }
    }
    x
}

/// Two-sided normal p-value `2 * (1 - Phi(|z|))`.
#[inline]
pub(crate) fn two_sided_normal_p(z: f64) -> f64 {
    (2.0 * (1.0 - norm_cdf(z.abs()))).clamp(0.0, 1.0)
}

/// Chi-square survival function `P(chi2_df >= x)`.
pub(crate) fn chi2_sf(x: f64, df: usize) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if df == 0 {
        return 0.0;
    }
    gamma_q(0.5 * (df as f64), 0.5 * x)
}

fn ln_gamma(z: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_9,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn gamma_q(a: f64, x: f64) -> f64 {
    let lga = ln_gamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..400 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - lga).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=400 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        ((-x + a * x.ln() - lga).exp() * h).clamp(0.0, 1.0)
    }
}

/// Type-7 quantile on a pre-sorted slice.
pub(crate) fn type7_quantile_sorted(sorted: &[f64], tau: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = tau * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }
}

/// Silverman rule-of-thumb bandwidth on `vals` (unweighted or weighted).
pub(crate) fn silverman_bandwidth(
    vals: &[f64],
    sorted: &[f64],
    weights: Option<&[f64]>,
) -> Result<f64> {
    let n = vals.len();
    if n < 2 {
        return Err(MmqregError::InvalidInput(
            "need >= 2 observations for Silverman bandwidth".into(),
        ));
    }
    let (mean, sd) = match weights {
        None => {
            let m = vals.iter().sum::<f64>() / (n as f64);
            let m2 = vals.iter().map(|&v| (v - m) * (v - m)).sum::<f64>();
            (m, (m2 / ((n - 1) as f64)).sqrt())
        }
        Some(w) => {
            let sw = w.iter().sum::<f64>();
            if sw <= 0.0 {
                return Err(MmqregError::InvalidInput("sum of weights <= 0".into()));
            }
            let m = vals.iter().zip(w).map(|(&v, &wi)| v * wi).sum::<f64>() / sw;
            let m2 = vals
                .iter()
                .zip(w)
                .map(|(&v, &wi)| wi * (v - m) * (v - m))
                .sum::<f64>();
            (m, (m2 / sw).sqrt())
        }
    };
    let _ = mean;
    let q75 = type7_quantile_sorted(sorted, 0.75);
    let q25 = type7_quantile_sorted(sorted, 0.25);
    let iqr_scale = (q75 - q25) / 1.348_979_500_392_163_4;
    let scale = if iqr_scale > 0.0 && iqr_scale < sd {
        iqr_scale
    } else {
        sd
    };
    let bw = 0.9 * scale * (n as f64).powf(-0.2);
    if !bw.is_finite() || bw <= 0.0 {
        return Err(MmqregError::NumericalFailure(
            "degenerate Silverman bandwidth (zero variance)".into(),
        ));
    }
    Ok(bw)
}

/// Exact primal-dual Mehrotra predictor-corrector interior-point quantile regression solver:
/// minimizes `sum_i w_i * rho_tau(y_i - X_i' beta)` for column-major `x_cols` (`p` columns of length `n`).
pub(crate) fn qr_primal_dual(
    y: &[f64],
    x_cols: &[Vec<f64>],
    weights: Option<&[f64]>,
    tau: f64,
) -> Result<Vec<f64>> {
    let n = y.len();
    let p = x_cols.len();
    if p == 0 {
        return Ok(Vec::new());
    }
    if n < p {
        return Err(MmqregError::InvalidInput(
            "fewer observations than regressors in QR".into(),
        ));
    }
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(MmqregError::InvalidParameter(format!(
            "quantile tau={tau} must lie in (0, 1)"
        )));
    }

    // Scale rows by w_i (default 1.0) and equilibrate columns of X and y for numerical conditioning
    let mut yw = vec![0.0_f64; n];
    let mut xw: Vec<Vec<f64>> = vec![vec![0.0_f64; n]; p];
    match weights {
        Some(w) => {
            for i in 0..n {
                let wi = w[i].max(0.0);
                yw[i] = wi * y[i];
                for j in 0..p {
                    xw[j][i] = wi * x_cols[j][i];
                }
            }
        }
        None => {
            yw.copy_from_slice(y);
            for j in 0..p {
                xw[j].copy_from_slice(&x_cols[j]);
            }
        }
    }
    let y_scale = {
        let rms = (yw.iter().map(|&v| v * v).sum::<f64>() / (n as f64)).sqrt();
        if rms.is_finite() && rms > 1e-12 {
            rms
        } else {
            1.0
        }
    };
    let inv_y_scale = 1.0 / y_scale;
    for v in &mut yw {
        *v *= inv_y_scale;
    }
    let mut col_scales = vec![1.0_f64; p];
    for j in 0..p {
        let rms = (xw[j].iter().map(|&v| v * v).sum::<f64>() / (n as f64)).sqrt();
        if rms.is_finite() && rms > 1e-12 {
            col_scales[j] = rms;
            let inv_s = 1.0 / rms;
            for v in &mut xw[j] {
                *v *= inv_s;
            }
        }
    }

    // Warm-start beta via OLS
    let mut xtx = vec![0.0_f64; p * p];
    let mut xty = vec![0.0_f64; p];
    for a in 0..p {
        xty[a] = xw[a].iter().zip(&yw).take(n).map(|(&x, &y)| x * y).sum();
        for b in a..p {
            let s: f64 = xw[a]
                .iter()
                .zip(&xw[b])
                .take(n)
                .map(|(&x1, &x2)| x1 * x2)
                .sum();
            xtx[a * p + b] = s;
            xtx[b * p + a] = s;
        }
    }
    let mut beta = solve_linear(&xtx, &xty, p, 1).unwrap_or_else(|_| vec![0.0; p]);

    // RHS b = (1 - tau) * X' 1
    let mut rhs_b = vec![0.0_f64; p];
    for j in 0..p {
        rhs_b[j] = (1.0 - tau) * xw[j].iter().sum::<f64>();
    }

    let mut a = vec![1.0 - tau; n];
    let mut s = vec![tau; n];
    let mut w = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut resid = vec![0.0_f64; n];
    let mut abs_sum = 0.0_f64;
    for i in 0..n {
        let mut fit = 0.0;
        for j in 0..p {
            fit += xw[j][i] * beta[j];
        }
        let r = yw[i] - fit;
        resid[i] = r;
        abs_sum += r.abs();
    }
    let eps0 = (0.1 * (abs_sum / (n as f64))).max(0.05);
    for i in 0..n {
        if resid[i] >= 0.0 {
            w[i] = resid[i] + eps0;
            z[i] = eps0;
        } else {
            w[i] = eps0;
            z[i] = -resid[i] + eps0;
        }
    }

    let mut d_diag = vec![0.0_f64; n];
    let mut xdx = vec![0.0_f64; p * p];
    let mut xdx_chol = vec![0.0_f64; p * p];
    let mut xdr = vec![0.0_f64; p];
    let mut dbeta_aff = vec![0.0_f64; p];
    let mut dbeta = vec![0.0_f64; p];
    let mut tmp_vec = vec![0.0_f64; n];
    let mut rd = vec![0.0_f64; p];
    let mut rp = vec![0.0_f64; n];
    let mut ru = vec![0.0_f64; n];

    let mut da_aff = vec![0.0_f64; n];
    let mut ds_aff = vec![0.0_f64; n];
    let mut dz_aff = vec![0.0_f64; n];
    let mut dw_aff = vec![0.0_f64; n];
    let mut da = vec![0.0_f64; n];
    let mut ds = vec![0.0_f64; n];
    let mut dz = vec![0.0_f64; n];
    let mut dw = vec![0.0_f64; n];

    for _iter in 0..80 {
        let mut gap = 0.0_f64;
        let mut primal_obj = 0.0_f64;
        for i in 0..n {
            gap += a[i] * z[i] + s[i] * w[i];
            let mut fit = 0.0;
            for j in 0..p {
                fit += xw[j][i] * beta[j];
            }
            let e = yw[i] - fit;
            primal_obj += if e >= 0.0 { tau * e } else { (tau - 1.0) * e };
            rp[i] = e - w[i] + z[i];
            ru[i] = 1.0 - a[i] - s[i];
        }
        if gap / (1.0 + primal_obj.abs()) < 1e-11 {
            break;
        }
        for j in 0..p {
            let mut xa = 0.0;
            for i in 0..n {
                xa += xw[j][i] * a[i];
            }
            rd[j] = rhs_b[j] - xa;
        }

        for i in 0..n {
            let denom = (w[i] / s[i]) + (z[i] / a[i]);
            d_diag[i] = 1.0 / denom.max(1e-30);
        }

        // Factor SPD X' D X in place via Cholesky (zero heap allocations)
        xdx.fill(0.0);
        for j1 in 0..p {
            let c1 = &xw[j1];
            for j2 in j1..p {
                let c2 = &xw[j2];
                let mut sum = 0.0;
                for i in 0..n {
                    sum += d_diag[i] * c1[i] * c2[i];
                }
                xdx[j1 * p + j2] = sum;
                xdx[j2 * p + j1] = sum;
            }
        }
        if cholesky_lower_into(&xdx, p, &mut xdx_chol).is_err() {
            let mut max_d = 0.0_f64;
            for j in 0..p {
                max_d = max_d.max(xdx[j * p + j].abs());
            }
            let ridge = (max_d * 1e-10).max(1e-10);
            for j in 0..p {
                xdx[j * p + j] += ridge;
            }
            if cholesky_lower_into(&xdx, p, &mut xdx_chol).is_err() {
                for j in 0..p {
                    xdx[j * p + j] += (max_d * 1e-6).max(1e-6);
                }
                cholesky_lower_into(&xdx, p, &mut xdx_chol)?;
            }
        }

        // Affine step (c1 = -a*z, c2 = -s*w)
        for i in 0..n {
            let c1 = -a[i] * z[i];
            let c2 = -s[i] * w[i];
            tmp_vec[i] = rp[i] + (c1 / a[i]) - ((c2 - w[i] * ru[i]) / s[i]);
        }
        for j in 0..p {
            let mut sum = 0.0;
            let cj = &xw[j];
            for i in 0..n {
                sum += d_diag[i] * cj[i] * tmp_vec[i];
            }
            xdr[j] = sum - rd[j];
        }
        cholesky_solve_into(&xdx_chol, &xdr, p, &mut dbeta_aff);
        for i in 0..n {
            let mut xdb = 0.0;
            for j in 0..p {
                xdb += xw[j][i] * dbeta_aff[j];
            }
            let val = d_diag[i] * (tmp_vec[i] - xdb);
            da_aff[i] = val;
            ds_aff[i] = ru[i] - val;
            dz_aff[i] = (-a[i] * z[i] - z[i] * val) / a[i];
            dw_aff[i] = (-s[i] * w[i] - w[i] * ds_aff[i]) / s[i];
        }

        let alpha_p_aff = max_step_4(&a, &da_aff, &s, &ds_aff);
        let alpha_d_aff = max_step_4(&z, &dz_aff, &w, &dw_aff);
        let mut mu_aff = 0.0_f64;
        for i in 0..n {
            mu_aff += (a[i] + alpha_p_aff * da_aff[i]) * (z[i] + alpha_d_aff * dz_aff[i])
                + (s[i] + alpha_p_aff * ds_aff[i]) * (w[i] + alpha_d_aff * dw_aff[i]);
        }
        let mu = gap / (2.0 * (n as f64));
        mu_aff /= 2.0 * (n as f64);
        let sigma = (mu_aff / mu.max(1e-30)).powi(3).clamp(0.0, 1.0);
        let target = sigma * mu;

        // Corrector step
        for i in 0..n {
            let c1 = target - a[i] * z[i] - da_aff[i] * dz_aff[i];
            let c2 = target - s[i] * w[i] - ds_aff[i] * dw_aff[i];
            tmp_vec[i] = rp[i] + (c1 / a[i]) - ((c2 - w[i] * ru[i]) / s[i]);
        }
        for j in 0..p {
            let mut sum = 0.0;
            let cj = &xw[j];
            for i in 0..n {
                sum += d_diag[i] * cj[i] * tmp_vec[i];
            }
            xdr[j] = sum - rd[j];
        }
        cholesky_solve_into(&xdx_chol, &xdr, p, &mut dbeta);
        for i in 0..n {
            let mut xdb = 0.0;
            for j in 0..p {
                xdb += xw[j][i] * dbeta[j];
            }
            let c1 = target - a[i] * z[i] - da_aff[i] * dz_aff[i];
            let c2 = target - s[i] * w[i] - ds_aff[i] * dw_aff[i];
            let val = d_diag[i] * (tmp_vec[i] - xdb);
            da[i] = val;
            ds[i] = ru[i] - val;
            dz[i] = (c1 - z[i] * val) / a[i];
            dw[i] = (c2 - w[i] * ds[i]) / s[i];
        }

        let alpha_p = (0.995 * max_step_4(&a, &da, &s, &ds)).min(1.0);
        let alpha_d = (0.995 * max_step_4(&z, &dz, &w, &dw)).min(1.0);

        for j in 0..p {
            beta[j] += alpha_d * dbeta[j];
        }
        for i in 0..n {
            a[i] = (a[i] + alpha_p * da[i]).max(1e-15);
            s[i] = (s[i] + alpha_p * ds[i]).max(1e-15);
            z[i] = (z[i] + alpha_d * dz[i]).max(1e-15);
            w[i] = (w[i] + alpha_d * dw[i]).max(1e-15);
        }
    }

    for j in 0..p {
        beta[j] = beta[j] * y_scale / col_scales[j];
    }
    Ok(beta)
}

fn max_step_4(v1: &[f64], d1: &[f64], v2: &[f64], d2: &[f64]) -> f64 {
    let mut step = 1.0_f64;
    for i in 0..v1.len() {
        if d1[i] < 0.0 {
            let s = -v1[i] / d1[i];
            if s < step {
                step = s;
            }
        }
        if d2[i] < 0.0 {
            let s = -v2[i] / d2[i];
            if s < step {
                step = s;
            }
        }
    }
    step.max(0.0)
}
