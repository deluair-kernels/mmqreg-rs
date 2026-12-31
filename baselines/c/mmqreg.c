#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_STR "MMQREG01"
#define IQR_NORM_FACTOR 1.3489795003921634
#define INV_SQRT_2PI 0.3989422804014327

static int cmp_f64(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static size_t uf_find(size_t *parent, size_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static int invert_matrix(const double *a, double *inv, size_t k) {
    double *mat = (double *)malloc(k * k * sizeof(double));
    if (!mat) return -1;
    memcpy(mat, a, k * k * sizeof(double));
    for (size_t i = 0; i < k; ++i) {
        for (size_t j = 0; j < k; ++j) {
            inv[i * k + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    double max_diag = 0.0;
    for (size_t i = 0; i < k; ++i) {
        double d = fabs(mat[i * k + i]);
        if (d > max_diag) max_diag = d;
    }
    double piv_tol = 1e-11 * max_diag;
    if (piv_tol < 1e-14) piv_tol = 1e-14;

    for (size_t col = 0; col < k; ++col) {
        size_t piv = col;
        double mx = fabs(mat[col * k + col]);
        for (size_t r = col + 1; r < k; ++r) {
            double v = fabs(mat[r * k + col]);
            if (v > mx) {
                mx = v;
                piv = r;
            }
        }
        if (!isfinite(mx) || mx <= piv_tol) {
            free(mat);
            return -1;
        }
        if (piv != col) {
            for (size_t c = 0; c < k; ++c) {
                double t = mat[col * k + c];
                mat[col * k + c] = mat[piv * k + c];
                mat[piv * k + c] = t;
                t = inv[col * k + c];
                inv[col * k + c] = inv[piv * k + c];
                inv[piv * k + c] = t;
            }
        }
        double inv_p = 1.0 / mat[col * k + col];
        for (size_t c = 0; c < k; ++c) {
            mat[col * k + c] *= inv_p;
            inv[col * k + c] *= inv_p;
        }
        for (size_t r = 0; r < k; ++r) {
            if (r == col) continue;
            double f = mat[r * k + col];
            if (f == 0.0) continue;
            for (size_t c = 0; c < k; ++c) {
                mat[r * k + c] -= f * mat[col * k + c];
                inv[r * k + c] -= f * inv[col * k + c];
            }
        }
    }
    free(mat);
    return 0;
}

static size_t map_demean_cols(
    double *cols,
    size_t n_cols,
    size_t n_eff,
    const uint32_t *fe1_eff,
    const uint32_t *fe2_eff,
    size_t g1_act,
    size_t g2_act,
    const double *inv1,
    const double *inv2,
    double *gsum,
    size_t max_iters
) {
    size_t map_iters = 0;
    for (size_t iter = 1; iter <= max_iters; ++iter) {
        map_iters = iter;
        double max_delta = 0.0;
        for (size_t c = 0; c < n_cols; ++c) {
            double *col = cols + c * n_eff;
            memset(gsum, 0, g1_act * sizeof(double));
            for (size_t i = 0; i < n_eff; ++i) gsum[fe1_eff[i]] += col[i];
            for (size_t g = 0; g < g1_act; ++g) gsum[g] *= inv1[g];
            for (size_t i = 0; i < n_eff; ++i) {
                double m = gsum[fe1_eff[i]];
                if (fabs(m) > max_delta) max_delta = fabs(m);
                col[i] -= m;
            }

            memset(gsum, 0, g2_act * sizeof(double));
            for (size_t i = 0; i < n_eff; ++i) gsum[fe2_eff[i]] += col[i];
            for (size_t g = 0; g < g2_act; ++g) gsum[g] *= inv2[g];
            for (size_t i = 0; i < n_eff; ++i) {
                double m = gsum[fe2_eff[i]];
                if (fabs(m) > max_delta) max_delta = fabs(m);
                col[i] -= m;
            }

            memset(gsum, 0, g1_act * sizeof(double));
            for (size_t i = 0; i < n_eff; ++i) gsum[fe1_eff[i]] += col[i];
            for (size_t g = 0; g < g1_act; ++g) gsum[g] *= inv1[g];
            for (size_t i = 0; i < n_eff; ++i) {
                double m = gsum[fe1_eff[i]];
                if (fabs(m) > max_delta) max_delta = fabs(m);
                col[i] -= m;
            }
        }
        if (max_delta <= 1e-11) break;
    }
    return map_iters;
}

static double type7_quantile(const double *sorted, size_t n, double tau) {
    double pos = tau * (double)(n - 1);
    size_t lo = (size_t)floor(pos);
    size_t hi = (size_t)ceil(pos);
    if (lo == hi) return sorted[lo];
    double frac = pos - (double)lo;
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int run_kernel_once(
    size_t n, size_t k, size_t q, size_t g1, size_t g2, size_t gcl, size_t max_iters,
    const double *taus, const double *y_in, const double *x_in,
    const uint32_t *fe1_in, const uint32_t *fe2_in, const uint32_t *cl_in,
    int do_print
) {
    // 1. Iterative cascading singleton dropping
    uint8_t *active = (uint8_t *)malloc(n);
    uint32_t *cnt1 = (uint32_t *)calloc(g1, sizeof(uint32_t));
    uint32_t *cnt2 = (uint32_t *)calloc(g2, sizeof(uint32_t));
    memset(active, 1, n);
    for (;;) {
        memset(cnt1, 0, g1 * sizeof(uint32_t));
        memset(cnt2, 0, g2 * sizeof(uint32_t));
        for (size_t i = 0; i < n; ++i) {
            if (!active[i]) continue;
            cnt1[fe1_in[i]]++;
            cnt2[fe2_in[i]]++;
        }
        int dropped = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!active[i]) continue;
            if (cnt1[fe1_in[i]] <= 1 || cnt2[fe2_in[i]] <= 1) {
                active[i] = 0;
                dropped = 1;
            }
        }
        if (!dropped) break;
    }

    size_t n_eff = 0;
    for (size_t i = 0; i < n; ++i) n_eff += active[i];
    if (n_eff < 3) {
        free(cnt2); free(cnt1); free(active);
        fprintf(stderr, "fewer than 3 active observations\n");
        return 5;
    }
    size_t n_dropped = n - n_eff;

    uint32_t *map1 = (uint32_t *)malloc(g1 * sizeof(uint32_t));
    uint32_t *map2 = (uint32_t *)malloc(g2 * sizeof(uint32_t));
    uint32_t *mapc = (uint32_t *)malloc(gcl * sizeof(uint32_t));
    memset(map1, 0xFF, g1 * sizeof(uint32_t));
    memset(map2, 0xFF, g2 * sizeof(uint32_t));
    memset(mapc, 0xFF, gcl * sizeof(uint32_t));

    // cols holds K columns of X followed by Y
    double *cols = (double *)malloc((k + 1) * n_eff * sizeof(double));
    uint32_t *fe1_eff = (uint32_t *)malloc(n_eff * sizeof(uint32_t));
    uint32_t *fe2_eff = (uint32_t *)malloc(n_eff * sizeof(uint32_t));
    uint32_t *cl_eff = (uint32_t *)malloc(n_eff * sizeof(uint32_t));

    size_t g1_act = 0, g2_act = 0, gcl_act = 0, pos = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!active[i]) continue;
        for (size_t j = 0; j < k; ++j) {
            cols[j * n_eff + pos] = x_in[j * n + i];
        }
        cols[k * n_eff + pos] = y_in[i];

        uint32_t f1 = fe1_in[i];
        if (map1[f1] == UINT32_MAX) map1[f1] = (uint32_t)(g1_act++);
        fe1_eff[pos] = map1[f1];

        uint32_t f2 = fe2_in[i];
        if (map2[f2] == UINT32_MAX) map2[f2] = (uint32_t)(g2_act++);
        fe2_eff[pos] = map2[f2];

        uint32_t fc = cl_in[i];
        if (mapc[fc] == UINT32_MAX) mapc[fc] = (uint32_t)(gcl_act++);
        cl_eff[pos] = mapc[fc];
        pos++;
    }

    // 2. Connected components df_a & nested-FE detection
    size_t total_nodes = g1_act + g2_act;
    size_t *parent = (size_t *)malloc(total_nodes * sizeof(size_t));
    for (size_t i = 0; i < total_nodes; ++i) parent[i] = i;
    size_t n_comp = total_nodes;
    for (size_t i = 0; i < n_eff; ++i) {
        size_t r1 = uf_find(parent, fe1_eff[i]);
        size_t r2 = uf_find(parent, g1_act + fe2_eff[i]);
        if (r1 != r2) {
            parent[r2] = r1;
            n_comp--;
        }
    }
    size_t df_a = g1_act + g2_act - n_comp;

    uint32_t *seen1 = (uint32_t *)malloc(g1_act * sizeof(uint32_t));
    uint32_t *seen2 = (uint32_t *)malloc(g2_act * sizeof(uint32_t));
    memset(seen1, 0xFF, g1_act * sizeof(uint32_t));
    memset(seen2, 0xFF, g2_act * sizeof(uint32_t));
    int nest1 = 1, nest2 = 1;
    for (size_t i = 0; i < n_eff; ++i) {
        uint32_t c = cl_eff[i];
        uint32_t f1 = fe1_eff[i];
        uint32_t f2 = fe2_eff[i];
        if (seen1[f1] == UINT32_MAX) seen1[f1] = c;
        else if (seen1[f1] != c) nest1 = 0;
        if (seen2[f2] == UINT32_MAX) seen2[f2] = c;
        else if (seen2[f2] != c) nest2 = 0;
    }
    size_t df_a_nn = 0;
    if (!nest1 && !nest2) df_a_nn = df_a;
    else if (!nest1) df_a_nn = g1_act;
    else if (!nest2) df_a_nn = g2_act;

    if (gcl_act < 2 || n_eff <= k + df_a || n_eff <= k + df_a_nn) {
        fprintf(stderr, "insufficient degrees of freedom or clusters\n");
        return 6;
    }

    // 3. MAP inverses + Location MAP on X and Y
    double *inv1 = (double *)calloc(g1_act, sizeof(double));
    double *inv2 = (double *)calloc(g2_act, sizeof(double));
    for (size_t i = 0; i < n_eff; ++i) {
        inv1[fe1_eff[i]] += 1.0;
        inv2[fe2_eff[i]] += 1.0;
    }
    for (size_t g = 0; g < g1_act; ++g) inv1[g] = 1.0 / inv1[g];
    for (size_t g = 0; g < g2_act; ++g) inv2[g] = 1.0 / inv2[g];

    size_t max_g = g1_act > g2_act ? g1_act : g2_act;
    double *gsum = (double *)malloc(max_g * sizeof(double));

    size_t map_iters_loc = map_demean_cols(
        cols, k + 1, n_eff, fe1_eff, fe2_eff, g1_act, g2_act, inv1, inv2, gsum, max_iters
    );

    // Gram matrix X'X and inverse
    double *xtx = (double *)calloc(k * k, sizeof(double));
    double *xtx_inv = (double *)malloc(k * k * sizeof(double));
    for (size_t a = 0; a < k; ++a) {
        const double *xa = cols + a * n_eff;
        for (size_t b = a; b < k; ++b) {
            const double *xb = cols + b * n_eff;
            double s = 0.0;
            for (size_t i = 0; i < n_eff; ++i) s += xa[i] * xb[i];
            xtx[a * k + b] = s;
            xtx[b * k + a] = s;
        }
    }
    if (invert_matrix(xtx, xtx_inv, k) != 0) {
        fprintf(stderr, "singular X'X\n");
        return 5;
    }

    // beta_loc
    double *xty = (double *)malloc(k * sizeof(double));
    double *beta_loc = (double *)malloc(k * sizeof(double));
    const double *y_dm = cols + k * n_eff;
    for (size_t a = 0; a < k; ++a) {
        const double *xa = cols + a * n_eff;
        double s = 0.0;
        for (size_t i = 0; i < n_eff; ++i) s += xa[i] * y_dm[i];
        xty[a] = s;
    }
    for (size_t a = 0; a < k; ++a) {
        double s = 0.0;
        for (size_t b = 0; b < k; ++b) s += xtx_inv[a * k + b] * xty[b];
        beta_loc[a] = s;
    }

    double *e1 = (double *)malloc(n_eff * sizeof(double));
    double *abs_e1 = (double *)malloc(n_eff * sizeof(double));
    double *abs_e1_dm = (double *)malloc(n_eff * sizeof(double));
    for (size_t i = 0; i < n_eff; ++i) {
        double f = 0.0;
        for (size_t a = 0; a < k; ++a) f += cols[a * n_eff + i] * beta_loc[a];
        double r = y_dm[i] - f;
        e1[i] = r;
        double ar = fabs(r);
        abs_e1[i] = ar;
        abs_e1_dm[i] = ar;
    }

    // 4. Scale MAP on |e1| and gamma_scale
    size_t map_iters_scale = map_demean_cols(
        abs_e1_dm, 1, n_eff, fe1_eff, fe2_eff, g1_act, g2_act, inv1, inv2, gsum, max_iters
    );
    double *gamma_scale = (double *)malloc(k * sizeof(double));
    for (size_t a = 0; a < k; ++a) {
        const double *xa = cols + a * n_eff;
        double s = 0.0;
        for (size_t i = 0; i < n_eff; ++i) s += xa[i] * abs_e1_dm[i];
        xty[a] = s;
    }
    for (size_t a = 0; a < k; ++a) {
        double s = 0.0;
        for (size_t b = 0; b < k; ++b) s += xtx_inv[a * k + b] * xty[b];
        gamma_scale[a] = s;
    }

    double *e2 = (double *)malloc(n_eff * sizeof(double));
    double *u_vec = (double *)malloc(n_eff * sizeof(double));
    double *inv_sigma = (double *)malloc(n_eff * sizeof(double));
    double *inv_sigma_dm = (double *)malloc(n_eff * sizeof(double));
    for (size_t i = 0; i < n_eff; ++i) {
        double f = 0.0;
        for (size_t a = 0; a < k; ++a) f += cols[a * n_eff + i] * gamma_scale[a];
        double r2 = abs_e1_dm[i] - f;
        double sig = abs_e1[i] - r2;
        if (!isfinite(sig) || sig <= 1e-12) {
            fprintf(stderr, "non-positive fitted scale sigma_hat <= 0\n");
            return 6;
        }
        e2[i] = r2;
        u_vec[i] = e1[i] / sig;
        double invs = 1.0 / sig;
        inv_sigma[i] = invs;
        inv_sigma_dm[i] = invs;
    }

    // 5. FE projection of (1/sigma) -> p_hat = inv_sigma - inv_sigma_dm, and v_bar
    (void)map_demean_cols(
        inv_sigma_dm, 1, n_eff, fe1_eff, fe2_eff, g1_act, g2_act, inv1, inv2, gsum, max_iters
    );
    double *p_hat = (double *)malloc(n_eff * sizeof(double));
    for (size_t i = 0; i < n_eff; ++i) p_hat[i] = inv_sigma[i] - inv_sigma_dm[i];

    double *v_bar = (double *)malloc(k * sizeof(double));
    for (size_t a = 0; a < k; ++a) {
        const double *xa = cols + a * n_eff;
        double s = 0.0;
        for (size_t i = 0; i < n_eff; ++i) s += xa[i] * inv_sigma[i];
        v_bar[a] = s / (double)n_eff;
    }

    // 6. Sort U and compute Silverman bandwidth
    double *u_sorted = (double *)malloc(n_eff * sizeof(double));
    memcpy(u_sorted, u_vec, n_eff * sizeof(double));
    qsort(u_sorted, n_eff, sizeof(double), cmp_f64);

    double mean = 0.0;
    for (size_t i = 0; i < n_eff; ++i) mean += u_vec[i];
    mean /= (double)n_eff;
    double m2 = 0.0;
    for (size_t i = 0; i < n_eff; ++i) {
        double d = u_vec[i] - mean;
        m2 += d * d;
    }
    double sd = sqrt(m2 / (double)(n_eff - 1));
    double q75 = type7_quantile(u_sorted, n_eff, 0.75);
    double q25 = type7_quantile(u_sorted, n_eff, 0.25);
    double iqr_scale = (q75 - q25) / IQR_NORM_FACTOR;
    double scale = (iqr_scale > 0.0 && iqr_scale < sd) ? iqr_scale : sd;
    double bw = 0.9 * scale * pow((double)n_eff, -0.2);
    if (!isfinite(bw) || bw <= 0.0) {
        fprintf(stderr, "invalid Silverman bandwidth\n");
        return 5;
    }
    double inv_bw = 1.0 / bw;

    // 7. Precompute xtx_inv_vbar and per-obs v_xi1, v_xi2, xi1, xi2
    double *xtx_inv_vbar = (double *)malloc(k * sizeof(double));
    for (size_t a = 0; a < k; ++a) {
        double s = 0.0;
        for (size_t b = 0; b < k; ++b) s += xtx_inv[a * k + b] * v_bar[b];
        xtx_inv_vbar[a] = s;
    }

    double *xi1 = (double *)malloc(n_eff * k * sizeof(double));
    double *xi2 = (double *)malloc(n_eff * k * sizeof(double));
    double *v_xi1 = (double *)malloc(n_eff * sizeof(double));
    double *v_xi2 = (double *)malloc(n_eff * sizeof(double));
    double *tmp_x = (double *)malloc(k * sizeof(double));
    double *x_inv = (double *)malloc(k * sizeof(double));

    for (size_t i = 0; i < n_eff; ++i) {
        double xdot_v = 0.0;
        for (size_t a = 0; a < k; ++a) {
            double xa = cols[a * n_eff + i];
            tmp_x[a] = xa;
            xdot_v += xtx_inv_vbar[a] * xa;
        }
        v_xi1[i] = e1[i] * xdot_v;
        v_xi2[i] = e2[i] * xdot_v;
        for (size_t a = 0; a < k; ++a) {
            double s = 0.0;
            for (size_t b = 0; b < k; ++b) s += xtx_inv[a * k + b] * tmp_x[b];
            x_inv[a] = s;
        }
        for (size_t a = 0; a < k; ++a) {
            xi1[i * k + a] = x_inv[a] * e1[i];
            xi2[i * k + a] = x_inv[a] * e2[i];
        }
    }

    if (do_print) {
        printf("N_EFF=%zu\n", n_eff);
        printf("N_DROPPED=%zu\n", n_dropped);
        printf("DF_A=%zu\n", df_a);
        printf("DF_A_NN=%zu\n", df_a_nn);
        printf("MAP_ITERS_LOC=%zu\n", map_iters_loc);
        printf("MAP_ITERS_SCALE=%zu\n", map_iters_scale);
        printf("BANDWIDTH=%.12f\n", bw);
        for (size_t a = 0; a < k; ++a) {
            printf("BETA_LOC_%zu=%.12f\n", a, beta_loc[a]);
            printf("GAMMA_%zu=%.12f\n", a, gamma_scale[a]);
        }
    }

    double scale_hc1 = (double)n_eff / (double)(n_eff - k - df_a);
    double scale_cl = ((double)gcl_act / (double)(gcl_act - 1)) *
                      ((double)(n_eff - 1) / (double)(n_eff - k - df_a_nn));
    double inv_n = 1.0 / (double)n_eff;

    double *diag_hc1 = (double *)malloc(k * sizeof(double));
    double *cl_sums = (double *)malloc(gcl_act * k * sizeof(double));
    double *diag_cl = (double *)malloc(k * sizeof(double));

    for (size_t qi = 0; qi < q; ++qi) {
        double tau = taus[qi];
        double qt = type7_quantile(u_sorted, n_eff, tau);
        double sum_k = 0.0;
        for (size_t i = 0; i < n_eff; ++i) {
            double u = (u_vec[i] - qt) * inv_bw;
            sum_k += INV_SQRT_2PI * exp(-0.5 * u * u);
        }
        double dens = sum_k * inv_bw / (double)n_eff;
        if (!isfinite(dens) || dens <= 1e-15) {
            fprintf(stderr, "density near zero or non-finite\n");
            return 5;
        }
        double inv_f = 1.0 / dens;

        memset(diag_hc1, 0, k * sizeof(double));
        memset(cl_sums, 0, gcl_act * k * sizeof(double));

        for (size_t i = 0; i < n_eff; ++i) {
            double ind = (u_vec[i] <= qt) ? 1.0 : 0.0;
            double xi_q = inv_n * (tau - ind) * inv_f
                        - inv_n * p_hat[i] * e1[i]
                        - v_xi1[i]
                        - qt * (inv_n * p_hat[i] * e2[i] + v_xi2[i]);
            uint32_t c = cl_eff[i];
            for (size_t a = 0; a < k; ++a) {
                double p = xi1[i * k + a] + qt * xi2[i * k + a] + gamma_scale[a] * xi_q;
                diag_hc1[a] += p * p;
                cl_sums[c * k + a] += p;
            }
        }

        memset(diag_cl, 0, k * sizeof(double));
        for (size_t c = 0; c < gcl_act; ++c) {
            for (size_t a = 0; a < k; ++a) {
                double s = cl_sums[c * k + a];
                diag_cl[a] += s * s;
            }
        }

        if (do_print) {
            printf("Q_%zu=%.12f\n", qi, qt);
            printf("F_%zu=%.12f\n", qi, dens);
            for (size_t a = 0; a < k; ++a) {
                double bq = beta_loc[a] + qt * gamma_scale[a];
                double se_h = sqrt(fmax(0.0, scale_hc1 * diag_hc1[a]));
                double se_c = sqrt(fmax(0.0, scale_cl * diag_cl[a]));
                printf("BETA_%zu_%zu=%.12f\n", qi, a, bq);
                printf("SE_HC1_%zu_%zu=%.12f\n", qi, a, se_h);
                printf("SE_CRV1_%zu_%zu=%.12f\n", qi, a, se_c);
            }
        }
    }

    free(diag_cl); free(cl_sums); free(diag_hc1);
    free(x_inv); free(tmp_x); free(v_xi2); free(v_xi1); free(xi2); free(xi1);
    free(xtx_inv_vbar); free(u_sorted); free(v_bar); free(p_hat);
    free(inv_sigma_dm); free(inv_sigma); free(u_vec); free(e2);
    free(gamma_scale); free(abs_e1_dm); free(abs_e1); free(e1);
    free(beta_loc); free(xty); free(xtx_inv); free(xtx);
    free(gsum); free(inv2); free(inv1);
    free(seen2); free(seen1); free(parent);
    free(cl_eff); free(fe2_eff); free(fe1_eff); free(cols);
    free(mapc); free(map2); free(map1); free(cnt2); free(cnt1); free(active);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <fixture.bin> [--iters N] [--warmup W]\n", argv[0]);
        return 1;
    }
    size_t iters = 0;
    size_t warmup = 2;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = (size_t)strtoull(argv[++i], NULL, 10);
        }
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        fprintf(stderr, "invalid or too small file\n");
        return 2;
    }
    size_t fsize = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        perror("mmap");
        return 3;
    }
    const uint8_t *buf = (const uint8_t *)mapped;
    if (memcmp(buf, MAGIC_STR, 8) != 0) {
        munmap(mapped, fsize);
        fprintf(stderr, "invalid magic\n");
        return 4;
    }
    uint64_t hdr[7];
    memcpy(hdr, buf + 8, 56);
    uint64_t n64 = hdr[0];
    uint64_t k64 = hdr[1];
    uint64_t q64 = hdr[2];
    uint64_t g1_64 = hdr[3];
    uint64_t g2_64 = hdr[4];
    uint64_t gcl_64 = hdr[5];
    uint64_t max_iters_64 = hdr[6];

    const uint64_t MAX_CARD = (1ULL << 23);
    const uint64_t MAX_K = 4096ULL;
    if (n64 < 3 || k64 == 0 || q64 == 0 || g1_64 == 0 || g2_64 == 0 || gcl_64 == 0 || max_iters_64 == 0) {
        munmap(mapped, fsize);
        return 4;
    }
    if (k64 > MAX_K || g1_64 > MAX_CARD || g2_64 > MAX_CARD || gcl_64 > MAX_CARD ||
        gcl_64 > (1ULL << 24) / k64) {
        munmap(mapped, fsize);
        fprintf(stderr, "header dimension exceeds safe bounds\n");
        return 4;
    }
    uint64_t rem = (uint64_t)fsize - 64ULL;
    if (q64 > rem / 8ULL) {
        munmap(mapped, fsize);
        fprintf(stderr, "header q overflow/mismatch\n");
        return 4;
    }
    rem -= q64 * 8ULL;
    if (n64 > rem / 28ULL) {
        munmap(mapped, fsize);
        fprintf(stderr, "header n overflow/mismatch\n");
        return 4;
    }
    rem -= n64 * 20ULL;
    uint64_t stride_x = n64 * 8ULL;
    if (k64 > rem / stride_x || (rem % stride_x) != 0 || k64 * stride_x != rem) {
        munmap(mapped, fsize);
        fprintf(stderr, "header k*n overflow/mismatch\n");
        return 4;
    }
    size_t n = (size_t)n64;
    size_t k = (size_t)k64;
    size_t q = (size_t)q64;
    size_t g1 = (size_t)g1_64;
    size_t g2 = (size_t)g2_64;
    size_t gcl = (size_t)gcl_64;
    size_t max_iters = (size_t)max_iters_64;

    const double *taus = (const double *)(buf + 64);
    const double *y_in = (const double *)(buf + 64 + q * 8);
    const double *x_in = y_in + n;
    const uint32_t *fe1_in = (const uint32_t *)(x_in + k * n);
    const uint32_t *fe2_in = fe1_in + n;
    const uint32_t *cl_in = fe2_in + n;

    for (size_t qi = 0; qi < q; ++qi) {
        if (!isfinite(taus[qi]) || taus[qi] <= 0.0 || taus[qi] >= 1.0) {
            munmap(mapped, fsize);
            fprintf(stderr, "invalid quantile tau\n");
            return 4;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(y_in[i])) {
            munmap(mapped, fsize);
            fprintf(stderr, "non-finite y\n");
            return 4;
        }
        if (fe1_in[i] >= g1 || fe2_in[i] >= g2 || cl_in[i] >= gcl) {
            munmap(mapped, fsize);
            fprintf(stderr, "out-of-range FE or cluster ID\n");
            return 4;
        }
    }
    for (size_t idx = 0; idx < k * n; ++idx) {
        if (!isfinite(x_in[idx])) {
            munmap(mapped, fsize);
            fprintf(stderr, "non-finite X\n");
            return 4;
        }
    }

    int rc = 0;
    if (iters == 0) {
        rc = run_kernel_once(n, k, q, g1, g2, gcl, max_iters, taus, y_in, x_in, fe1_in, fe2_in, cl_in, 1);
    } else {
        for (size_t w = 0; w < warmup; ++w) {
            rc = run_kernel_once(n, k, q, g1, g2, gcl, max_iters, taus, y_in, x_in, fe1_in, fe2_in, cl_in, 0);
            if (rc != 0) break;
        }
        if (rc == 0) {
            double *times = (double *)malloc(iters * sizeof(double));
            for (size_t it = 0; it < iters; ++it) {
                double t0 = now_ms();
                int print_now = (it + 1 == iters) ? 1 : 0;
                rc = run_kernel_once(n, k, q, g1, g2, gcl, max_iters, taus, y_in, x_in, fe1_in, fe2_in, cl_in, print_now);
                double t1 = now_ms();
                times[it] = t1 - t0;
                if (rc != 0) break;
            }
            if (rc == 0) {
                qsort(times, iters, sizeof(double), cmp_f64);
                double med = (iters % 2 == 1) ? times[iters / 2] : 0.5 * (times[iters / 2 - 1] + times[iters / 2]);
                printf("BENCH_MEDIAN_MS=%.6f\n", med);
                printf("BENCH_MIN_MS=%.6f\n", times[0]);
                printf("BENCH_MAX_MS=%.6f\n", times[iters - 1]);
                printf("BENCH_ITERS=%zu\n", iters);
            }
            free(times);
        }
    }

    munmap(mapped, fsize);
    return rc;
}
