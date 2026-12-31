* benchmarks/bench_stata.do
* Same-host StataNow 19.5 SE exact Machado & Santos Silva (2019) 2-way HDFE mmqreg
* using reghdfe + Mata analytical MSS (2019) HC1 & CRV1 covariance.
* Usage: stata-se -b do benchmarks/bench_stata.do <csv_path> <iters> <fe1> <fe2> <cl> <y> <x_list> <tau_list>

clear all
set more off
set type double
set matsize 800

args csv_path iters fe1 fe2 cl yvar xlist taulist

if "`iters'" == "" local iters = 7
if "`fe1'" == "" local fe1 "ind_code"
if "`fe2'" == "" local fe2 "year"
if "`cl'" == "" local cl "idcode"
if "`yvar'" == "" local yvar "ln_wage"
if "`xlist'" == "" local xlist "ttl_exp:tenure:msp:south:not_smsa"
if "`taulist'" == "" local taulist "0.1:0.25:0.5:0.75:0.9"
local xlist = subinstr("`xlist'", ":", " ", .)
local taulist = subinstr("`taulist'", ":", " ", .)

import delimited "`csv_path'", clear

* Listwise complete cases
local allvars "`yvar' `xlist' `fe1' `fe2' `cl'"
foreach v of local allvars {
    quietly drop if missing(`v')
}

mata:
void mss_post_se(string scalar xlist_dm, string scalar e1v, string scalar e2v,
                 string scalar uv, string scalar phatv, string scalar invsigv,
                 string scalar clv, string scalar taulist,
                 real scalar df_a, real scalar df_a_nn,
                 real rowvector b_loc, real rowvector g_sc, real scalar do_print)
{
    real matrix Xdm, XTX, XTXi, Xinv, cl_sums
    real colvector e1, e2, u, u_s, phat, invsig, cl, xdotv, t1, t2, ecomb, xiq, pvec, taus
    real rowvector vbar, diag_hc1, diag_cl
    real scalar n, k, q, qi, tau, pos, lo, hi, frac, qt, q75, q25, sd, iqrs, sc, bw, invbw
    real scalar dens, invf, invn, scale_hc1, scale_cl, gcl, i, a, c
    real colvector uniq_cl

    Xdm = st_data(., tokens(xlist_dm))
    e1 = st_data(., e1v)
    e2 = st_data(., e2v)
    u = st_data(., uv)
    phat = st_data(., phatv)
    invsig = st_data(., invsigv)
    cl = st_data(., clv)
    taus = strtoreal(tokens(taulist))'

    n = rows(Xdm)
    k = cols(Xdm)
    q = rows(taus)
    invn = 1.0 / n

    XTX = cross(Xdm, Xdm)
    XTXi = invsym(XTX)
    vbar = cross(invsig, Xdm) * invn
    Xinv = Xdm * XTXi
    xdotv = Xinv * vbar'
    t1 = (invn * phat + xdotv) :* e1
    t2 = (invn * phat + xdotv) :* e2

    u_s = sort(u, 1)
    sd = sqrt(variance(u))

    // Type-7 quantile helper inline
    pos = 0.75 * (n - 1) + 1
    lo = floor(pos); hi = ceil(pos); frac = pos - lo
    q75 = u_s[lo] + frac * (u_s[hi] - u_s[lo])

    pos = 0.25 * (n - 1) + 1
    lo = floor(pos); hi = ceil(pos); frac = pos - lo
    q25 = u_s[lo] + frac * (u_s[hi] - u_s[lo])

    iqrs = (q75 - q25) / 1.3489795003921634
    sc = (iqrs > 0 & iqrs < sd) ? iqrs : sd
    bw = 0.9 * sc * (n ^ (-0.2))
    invbw = 1.0 / bw

    // Dense cluster IDs 1..gcl via panelsetup
    uniq_cl = uniqrows(cl)
    gcl = rows(uniq_cl)
    real colvector cl_ord, cl_idx
    cl_ord = order(cl, 1)
    real matrix panel_info
    panel_info = panelsetup(cl[cl_ord], 1)

    scale_hc1 = n / (n - k - df_a)
    scale_cl = (gcl / (gcl - 1)) * ((n - 1) / (n - k - df_a_nn))

    if (do_print) {
        printf("STATA_N_EFF=%g\n", n)
        printf("STATA_DF_A=%g\n", df_a)
        printf("STATA_DF_A_NN=%g\n", df_a_nn)
        printf("STATA_GCL=%g\n", gcl)
        printf("STATA_BW=%20.12f\n", bw)
        for (a = 1; a <= k; a++) {
            printf("STATA_BETA_LOC_%g=%20.12f\n", a - 1, b_loc[a])
            printf("STATA_GAMMA_%g=%20.12f\n", a - 1, g_sc[a])
        }
    }

    for (qi = 1; qi <= q; qi++) {
        tau = taus[qi]
        pos = tau * (n - 1) + 1
        lo = floor(pos); hi = ceil(pos); frac = pos - lo
        qt = u_s[lo] + frac * (u_s[hi] - u_s[lo])

        dens = mean(normalden((u :- qt) * invbw)) * invbw
        invf = 1.0 / dens
        ecomb = e1 + qt * e2
        xiq = (invn * invf) * (tau :- (u :<= qt)) - t1 - qt * t2

        real matrix Psi
        Psi = (Xinv :* ecomb) + xiq * g_sc
        diag_hc1 = colsum(Psi :* Psi)

        real matrix Psi_ord
        Psi_ord = Psi[cl_ord, .]
        cl_sums = J(gcl, k, 0)
        for (c = 1; c <= gcl; c++) {
            cl_sums[c, .] = colsum(panelsubmatrix(Psi_ord, c, panel_info))
        }
        diag_cl = colsum(cl_sums :* cl_sums)

        if (do_print) {
            printf("STATA_Q_%g=%20.12f\n", qi - 1, qt)
            printf("STATA_F_%g=%20.12f\n", qi - 1, dens)
            for (a = 1; a <= k; a++) {
                printf("STATA_BETA_%g_%g=%20.12f\n", qi - 1, a - 1, b_loc[a] + qt * g_sc[a])
                printf("STATA_SE_HC1_%g_%g=%20.12f\n", qi - 1, a - 1, sqrt(scale_hc1 * diag_hc1[a]))
                printf("STATA_SE_CRV1_%g_%g=%20.12f\n", qi - 1, a - 1, sqrt(scale_cl * diag_cl[a]))
            }
        }
    }
}
end

* Build demeaned X variable list names
local xdm_list ""
local k_vars = 0
foreach v of local xlist {
    local ++k_vars
    local xdm_list "`xdm_list' _xdm_`k_vars'"
}

* Warmup + timed runs
local total_runs = `iters' + 1
preserve
forvalues r = 1/`total_runs' {
    restore, preserve
    timer clear 1
    timer on 1

    quietly reghdfe `yvar' `xlist', absorb(`fe1' `fe2') vce(cluster `cl') residuals(_e1) tol(1e-11)
    quietly keep if e(sample)
    matrix _b_loc = e(b)
    local df_a = e(df_a) + e(df_a_nested)
    local df_a_nn = e(df_a)

    * Demean X columns using same HDFE
    local j = 0
    foreach v of local xlist {
        local ++j
        quietly reghdfe `v', absorb(`fe1' `fe2') residuals(_xdm_`j') tol(1e-11)
    }

    quietly gen double _abs_e1 = abs(_e1)
    quietly reghdfe _abs_e1 `xlist', absorb(`fe1' `fe2') residuals(_e2) tol(1e-11)
    matrix _g_sc = e(b)

    quietly gen double _sig = _abs_e1 - _e2
    quietly gen double _u = _e1 / _sig
    quietly gen double _invsig = 1.0 / _sig
    quietly reghdfe _invsig, absorb(`fe1' `fe2') residuals(_invsig_dm) tol(1e-11)
    quietly gen double _phat = _invsig - _invsig_dm

    local do_print = (`r' == `total_runs')
    mata: mss_post_se("`xdm_list'", "_e1", "_e2", "_u", "_phat", "_invsig", "`cl'", "`taulist'", `df_a', `df_a_nn', st_matrix("_b_loc")[1, 1..`k_vars'], st_matrix("_g_sc")[1, 1..`k_vars'], `do_print')

    timer off 1
    quietly timer list 1
    if `r' > 1 {
        local iter_idx = `r' - 1
        di "STATA_ITER_`iter_idx'_SEC=" %12.6f r(t1)
    }
}
restore
