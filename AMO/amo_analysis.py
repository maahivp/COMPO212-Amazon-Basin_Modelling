"""
Figures and statistics for the AMO part of the report.

Reads the parameters calibrated by amo_three_tank_v4.py (same folder, run it first);
nothing is recalibrated here. Baseline = group baseline, AMO = same 8 parameters
plus beta_P and beta_E. Errors are simulated minus observed.

Usage:  python amo_analysis.py [DATA_DIR] [V3_OUT_DIR] [--quick]
        (--quick reads the parameters of the v4 quick test)

Figures (V3_OUT_DIR/analysis/*.png and *.pdf)
   01 time series                   07 95 % CI of the difference in prediction error
   02 mean monthly discharge        08 Monte Carlo histogram
   03 monthly RMSE                  09 parameter sensitivity
   04 observed vs simulated         10 AMO index and long-term discharge variability
   05 error box plots               11 correlation AMO vs discharge anomalies
   06 error histogram               12 warm vs cool AMO phase box plots
Tables: hypothesis_tests.csv, correlations.csv, monte_carlo.csv, sensitivity.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import amo_three_tank_v4 as core            # sets plotting backend and style
import matplotlib.pyplot as plt

OUT = os.path.join(core.OUT_DIR, "analysis")
C_OBS, C_BASE, C_AMO = core.C_OBS, core.C_BASE, core.C_AMO
C_WARM, C_COOL, SHADE = "#c0392b", "#2c6fb0", "#f2f2f2"
MONTHS, X = core.MONTHS, np.arange(1, 13)
PAIRS = [("Baseline", C_BASE), ("AMO", C_AMO)]
NAMES = core.PARAMS + ["beta_P", "beta_E"]
TEX = ["$f_P$", "$S_{1,max}$", "$k_1$", "$b$", "$\\phi$", "$k_2$", "$k_3$", "$\\alpha$",
       "$\\beta_P$", "$\\beta_E$"]
UNIT = "10$^3$ m$^3$/s"

# Monte Carlo: relative normal perturbations with 5% standard deviation

N_MC, SIG_P, SIG_PET, SIG_PAR, MC_SEED = 300, 0.05, 0.05, 0.05, 42
SENS_STEP, SENS_BETA = 0.10, 0.05           # ±10% for baseline parameters, ±0.05 for betas
N_BOOT = 2000


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(df, p, fP=1.0, fE=1.0):
    """Simulated discharge in mm/d, with P and PET optionally scaled."""
    Q, E = np.empty(len(df)), np.empty(len(df))
    core.run_one(df.P.values * fP, df.PET.values * fE, df.AMO.values,
                 np.asarray(p, float), df.Q.dropna().iloc[0], Q, E)
    return Q


def rmse(o, s):
    return float(np.sqrt(np.mean((np.asarray(s) - np.asarray(o)) ** 2)))



# statistical tests

def corr_test(x, y):
    """Pearson r with an effective sample size for lag-1 autocorrelation
    (n_eff = n (1 - r1 r2) / (1 + r1 r2), Bretherton et al. 1999), 95 % CI from
    Fisher's z, and Spearman's rho. Yearly climate series are not independent, so
    the ordinary p-value is too small."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, r = len(x), np.corrcoef(x, y)[0, 1]
    lag1 = lambda v: np.corrcoef(v[:-1], v[1:])[0, 1]
    q = lag1(x) * lag1(y)
    ne = float(np.clip(n * (1 - q) / (1 + q), 4, n))
    t = r * np.sqrt((ne - 2) / (1 - r ** 2))
    z, h = np.arctanh(r), 1.96 / np.sqrt(ne - 3)
    return {"n": n, "n_eff": ne, "Pearson_r": r, "CI_low": np.tanh(z - h),
            "CI_high": np.tanh(z + h), "p_naive": stats.pearsonr(x, y)[1],
            "p_adjusted": 2 * stats.t.sf(abs(t), ne - 2),
            "Spearman_rho": stats.spearmanr(x, y)[0]}


def detrend(s):
    t = np.asarray(s.index, float)
    return s - np.polyval(np.polyfit(t, s, 1), t)


def circular_shift_p(values, flag):
    """Permutation p-value for a difference in means that keeps the autocorrelation:
    the warm/cool labels are shifted in time instead of being shuffled."""
    d = lambda f: values[f].mean() - values[~f].mean()
    null = np.array([d(np.roll(flag, k)) for k in range(len(flag))])
    return float((np.abs(null) >= abs(d(flag)) - 1e-12).mean())



# full observed record for AMO analysis

def observed_years():
    q = core.observed_m3s() / 1e3
    q = q[q.first_valid_index():q.last_valid_index()]
    amo = pd.read_csv(core.find_file("csu_amo.csv"), skipinitialspace=True)
    amo = amo.set_index("Year").apply(pd.to_numeric, errors="coerce")
    an = q - q.groupby(q.index.month).transform("mean")     # remove the seasonal cycle
    dry = an.index.month.isin(core.DRY_MONTHS)

    def yearly(s, need):
        g = s.groupby(s.index.year)
        return g.mean()[g.count() >= need]
    y = pd.DataFrame({"annual": yearly(an, 330), "Jan-Jun": yearly(an[~dry], 165),
                      "Jul-Dec": yearly(an[dry], 165)})
    y["AMO"] = amo.mean(axis=1, skipna=False).reindex(y.index)
    return y.dropna(subset=["annual", "AMO"])



def main():
    os.makedirs(OUT, exist_ok=True)
    df, to = core.load_data()
    to /= 1e3                                 # mm/d -> 10^3 m3/s
    pfile = os.path.join(core.OUT_DIR, "parameters.csv")
    if not os.path.exists(pfile):
        sys.exit(f"{pfile} not found: run amo_three_tank_v4.py first")
    par = pd.read_csv(pfile)
    par = par[par.setting == "Group"]
    neu = (df.neutral & df.Q.notna()).values
    tr, va = neu & df.train.values, neu & df.val.values
    obs = df.Q.values * to

    # select the baseline seed with the lowest training error
    b = par[par.model == "Baseline"]
    err = [rmse(obs[tr], run(df, p)[tr] * to) for p in b[NAMES].values]
    seed = b.seed.values[int(np.argmin(err))]
    th = {m: par[(par.model == m) & (par.seed == seed)][NAMES].values[0] for m, _ in PAIRS}
    print(f"\nSeed {seed} | beta_P = {th['AMO'][8]:+.4f}, beta_E = {th['AMO'][9]:+.4f}")
    d = pd.DataFrame({"Observed": obs, **{m: run(df, th[m]) * to for m in th}}, index=df.index)
    for m in th:
        d[f"e_{m}"] = d[m] - d.Observed
    v, t = d[va], d[tr]
    y0, y1 = df.index[df.val][0].year, df.index[-1].year
    vlab, tlab = f"{y0}–{y1}", f"1982–{y0}"
    mon = lambda s: s.groupby(s.index.month)
    rng = np.random.default_rng(0)

    # 01 time series
    w = d[df.val.values]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    non = ~df.neutral[df.val]
    ax.fill_between(w.index, 0, 1, where=non.values, transform=ax.get_xaxis_transform(),
                    color=SHADE, lw=0, zorder=0, label="El Niño / La Niña")
    for m, c in [("Observed", C_OBS)] + PAIRS:
        ax.plot(w.index, w[m], color=c, lw=2.0 if m == "Observed" else 1.3, label=m, ls="--" if m == "AMO" else "-")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.16 * (hi - lo))
    ax.set(xlabel="Year", ylabel=f"Discharge ({UNIT})", xlim=(w.index[0], w.index[-1]),
           title=f"Observed, baseline and AMO discharge (validation {vlab})")
    ax.legend(ncol=4, loc="upper right"); save(fig, "01_time_series")

    # 02 seasonal cycle
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    g = mon(v.Observed)
    ax.fill_between(X, g.quantile(.1).reindex(X), g.quantile(.9).reindex(X), color="#dcdcdc",
                    lw=0, label="Observed 10–90 % (daily)")
    for m, c in [("Observed", C_OBS)] + PAIRS:
        ax.plot(X, mon(v[m]).mean().reindex(X), color=c, lw=2, marker="o", ms=5, label=m,
                ls="--" if m == "AMO" else "-")
    ax.set(xticks=X, xticklabels=MONTHS, xlabel="Month", ylabel=f"Mean discharge ({UNIT})",
           title=f"Mean monthly discharge, neutral days ({vlab})")
    ax.legend(); save(fig, "02_seasonal_discharge")

    # 03 monthly RMSE
    mr = pd.DataFrame({m: np.sqrt(mon(v[f"e_{m}"] ** 2).mean()) for m in th}).reindex(X)
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, (m, c) in enumerate(PAIRS):
        ax.bar(X + (k - .5) * .4, mr[m], .37, color=c, label=m)
    ax.set(xticks=X, xticklabels=MONTHS, xlabel="Month", ylabel=f"RMSE ({UNIT})",
           ylim=(0, mr.max().max() * 1.18),
           title=f"Monthly prediction error, neutral days ({vlab})")
    ax.legend(ncol=2, loc="upper right"); save(fig, "03_monthly_rmse")
    better = int((mr.AMO < mr.Baseline).sum())
    print(f"AMO has the lower monthly RMSE in {better} of {int(mr.Baseline.notna().sum())} months")

    # 04 scatter
    lim = [d.Observed.min() * .85, d.Observed.max() * 1.05]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.9), sharex=True, sharey=True)
    for a, (m, c) in zip(ax, PAIRS):
        a.scatter(t.Observed, t[m], s=5, color="#c8c8c8", lw=0, rasterized=True,
                  label=f"Training {tlab}")
        a.scatter(v.Observed, v[m], s=5, color=c, alpha=.6, lw=0, rasterized=True,
                  label=f"Validation {vlab}")
        a.plot(lim, lim, color=C_OBS, lw=1, ls="--", label="1:1 line")
        s = core.scores(v.Observed.values, v[m].values)
        a.text(.04, .96, f"Validation\nNSE {s['NSE']:.3f}\nKGE {s['KGE']:.3f}\n"
               f"RMSE {s['RMSE']:.1f}", transform=a.transAxes, va="top")
        a.set(xlim=lim, ylim=lim, aspect="equal", title=m, xlabel=f"Observed ({UNIT})")
        a.legend(loc="lower right", fontsize=8, markerscale=3)
    ax[0].set_ylabel(f"Simulated ({UNIT})"); save(fig, "04_scatter")

    # 05 error box plots
    def boxes(a, data, pos, c, width):
        bp = a.boxplot(data, positions=pos, widths=width, patch_artist=True, whis=(5, 95),
                       showfliers=False, medianprops=dict(color="white", lw=1.6),
                       whiskerprops=dict(color=c), capprops=dict(color=c))
        for q in bp["boxes"]:
            q.set(facecolor=c, edgecolor=c)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True,
                           gridspec_kw={"width_ratios": [1, 3.2]})
    for k, (m, c) in enumerate(PAIRS):
        boxes(ax[0], [t[f"e_{m}"], v[f"e_{m}"]], np.array([1, 2]) + (k - .5) * .36, c, .3)
        byM = [v[f"e_{m}"][v.index.month == i] for i in X]
        ok = [i for i in X if len(byM[i - 1])]
        boxes(ax[1], [byM[i - 1] for i in ok], np.array(ok) + (k - .5) * .38, c, .32)
        ax[0].plot([], [], color=c, lw=7, label=m)
    for a in ax:
        a.axhline(0, color="#666", lw=.8)
    ax[0].set(xticks=[1, 2], xticklabels=["Training", "Validation"], xlim=(.5, 2.5),
              ylabel=f"Error, sim − obs ({UNIT})", title="All neutral days")
    ax[1].set(xticks=X, xticklabels=MONTHS, xlim=(.4, 12.6),
              title=f"By month, validation {vlab} (box: quartiles, whiskers: 5–95 %)")
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=2, loc="upper center",
               bbox_to_anchor=(.5, .03)); save(fig, "05_error_boxplot")

    # 06 error histogram
    e = np.concatenate([v.e_Baseline, v.e_AMO])
    bins = np.linspace(np.floor(e.min() / 5) * 5, np.ceil(e.max() / 5) * 5, 41)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m, c in PAIRS:
        x = v[f"e_{m}"]
        ax.hist(x, bins, histtype="stepfilled", color=c, alpha=.22)
        ax.hist(x, bins, histtype="step", color=c, lw=1.8,
                label=f"{m}: mean {x.mean():+.1f}, SD {x.std():.1f}")
        ax.axvline(x.mean(), color=c, lw=1.2, ls="--")
    ax.axvline(0, color="#666", lw=.8)
    top = ax.get_ylim()[1]
    ax.set(xlabel=f"Error, sim − obs ({UNIT})", ylabel="Number of days", ylim=(0, top * 1.2),
           title=f"Error distribution, neutral days ({vlab}); dashed: mean")
    ax.legend(loc="upper left"); save(fig, "06_error_histogram")

    # 07 CI for the difference in prediction error
    dry = df.index.month.isin(core.DRY_MONTHS)
    allv = df.val.values & df.Q.notna().values
    subsets = [("Neutral days, all months", va), ("Neutral days, Jan–Jun", va & ~dry),
               ("Neutral days, Jul–Dec", va & dry), ("All days, incl. El Niño / La Niña", allv)]
    ci = []
    for lab, k in subsets:
        q = d[k]
        ci.append((lab, *core.boot_rmse_diff(q.Observed, q.Baseline, q.AMO, rng)))
    fig, ax = plt.subplots(figsize=(8.5, 3.1))
    for i, (lab, est, lo, hi) in enumerate(ci[::-1]):
        ax.plot([lo, hi], [i, i], color=C_AMO, lw=2.4, solid_capstyle="round")
        ax.plot(est, i, "o", color=C_AMO, ms=8, mec="white", mew=1.5)
        ax.text(1.02, i, f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center",
                transform=ax.get_yaxis_transform(), fontsize=9)
    ax.axvline(0, color="#444", lw=1)
    ax.set(yticks=range(len(ci)), yticklabels=[c[0] for c in ci[::-1]], ylim=(-.6, len(ci) - .4),
           xlabel=f"RMSE(AMO) − RMSE(Baseline) ({UNIT}); negative: AMO is better",
           title=f"Difference in prediction error with 95 % CI ({vlab})")
    save(fig, "07_error_difference_ci")

    # 08 Monte Carlo
    mc = np.random.default_rng(MC_SEED)
    rows = []
    for _ in range(N_MC):
        fP, fE = np.maximum(1 + mc.normal(0, [SIG_P, SIG_PET]), 0.1)
        eps = 1 + mc.normal(0, SIG_PAR, 10)
        r = {}
        for m in th:                          # paired perturbations for both models
            p = th[m] * eps
            p[3], p[4] = max(p[3], 1.0), min(p[4], 0.99)
            q = run(df, p, fP, fE)[va] * to
            r[f"mean_{m}"], r[f"rmse_{m}"] = q.mean(), rmse(v.Observed, q)
        rows.append(r)
    M = pd.DataFrame(rows); M.to_csv(os.path.join(OUT, "monte_carlo.csv"), index=False)
    M["diff"] = M.rmse_AMO - M.rmse_Baseline
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    bins = np.histogram_bin_edges(M[["mean_Baseline", "mean_AMO"]].values.ravel(), 26)
    for m, c in PAIRS:
        ax[0].hist(M[f"mean_{m}"], bins, histtype="stepfilled", color=c, alpha=.22)
        lo, hi = np.percentile(M[f"mean_{m}"], [2.5, 97.5])
        ax[0].hist(M[f"mean_{m}"], bins, histtype="step", color=c, lw=1.8,
                   label=f"{m}: 95 % {lo:.0f}–{hi:.0f}")
    ax[0].axvline(v.Observed.mean(), color=C_OBS, lw=1.8, ls="--",
                  label=f"Observed: {v.Observed.mean():.0f}")
    ax[0].set(xlabel=f"Mean discharge ({UNIT})", ylabel="Number of simulations",
              ylim=(0, ax[0].get_ylim()[1] * 1.35), title=f"Simulated mean discharge (N = {N_MC})")
    ax[0].legend(loc="upper left", fontsize=9)
    ax[1].hist(M["diff"], 26, color=C_AMO, edgecolor="white", lw=.8)
    ax[1].axvline(0, color="#444", lw=1)
    ax[1].set(xlabel=f"RMSE(AMO) − RMSE(Baseline) ({UNIT})",
              title=f"AMO is better in {100 * (M['diff'] < 0).mean():.0f} % of simulations")
    save(fig, "08_monte_carlo")

    # 09 parameter sensitivity (one at a time)
    q0 = run(df, th["AMO"])[va] * to
    r0, m0, S = rmse(v.Observed, q0), q0.mean(), []
    for i, n in enumerate(NAMES):
        for sgn in (-1, 1):
            p = th["AMO"].copy()
            p[i] = p[i] + sgn * SENS_BETA if i >= 8 else p[i] * (1 + sgn * SENS_STEP)
            p[3], p[4] = max(p[3], 1.0), min(p[4], 0.99)
            q = run(df, p)[va] * to
            S.append({"parameter": n, "i": i, "step": sgn,
                      "RMSE_change_%": 100 * (rmse(v.Observed, q) / r0 - 1),
                      "mean_Q_change_%": 100 * (q.mean() / m0 - 1)})
    S = pd.DataFrame(S); S.drop(columns="i").to_csv(os.path.join(OUT, "sensitivity.csv"), index=False)
    order = S.groupby("i")["RMSE_change_%"].apply(lambda x: x.abs().max()).sort_values().index
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for a, col, lab in [(ax[0], "RMSE_change_%", "Change in RMSE (%)"),
                        (ax[1], "mean_Q_change_%", "Change in mean discharge (%)")]:
        for sgn, c, h in [(-1, C_COOL, .19), (1, C_WARM, -.19)]:
            a.barh(np.arange(10) + h, S[S.step == sgn].set_index("i")[col].reindex(order), .35,
                   color=c, label="decreased" if sgn < 0 else "increased")
        a.axvline(0, color="#444", lw=1); a.set_xlabel(lab)
    ax[0].set(yticks=range(10), yticklabels=[TEX[i] for i in order])
    fig.suptitle(f"One-at-a-time sensitivity of the AMO model: ±{100 * SENS_STEP:.0f} %, "
                 f"$\\beta$ ±{SENS_BETA} (validation, neutral days)", fontsize=11)
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=2, loc="upper center",
               bbox_to_anchor=(.5, .03)); save(fig, "09_sensitivity")

    # AMO analysis of the full observed record
    y = observed_years()
    span = f"{y.index[0]}–{y.index[-1]}"
    warm = (y.AMO > 0).values
    print(f"Observed record for the AMO analysis: {span}, {len(y)} complete years, "
          f"{warm.sum()} warm and {(~warm).sum()} cool")

    # 10 long-term variability
    full = y.reindex(range(y.index[0], y.index[-1] + 1))
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True)
    for a, col, lab in [(ax[0], "AMO", "AMO index\n(annual mean)"),
                        (ax[1], "annual", f"Discharge anomaly\n({UNIT})")]:
        a.bar(full.index, full[col], .8, alpha=.75,
              color=np.where(full.AMO > 0, C_WARM, C_COOL))
        a.plot(full.index, full[col].rolling(5, center=True, min_periods=4).mean(),
               color=C_OBS, lw=2, label="5-year running mean")
        a.axhline(0, color="#666", lw=.8); a.set_ylabel(lab)
    ax[0].set_title(f"AMO index and observed annual discharge anomaly ({span})\n"
                    "red: warm AMO year, blue: cool AMO year", fontsize=11)
    ax[0].legend(loc="upper left", fontsize=9); ax[1].set_xlabel("Year")
    save(fig, "10_amo_discharge_variability")

    # 11 correlation
    ok = df.Q.notna().values & (df.index >= core.SCORE_START)
    res = d.e_Baseline[ok]
    res = res.groupby(res.index.year).mean()
    a_res = df.AMO_raw[ok]; a_res = a_res.groupby(a_res.index.year).mean()
    C = {}
    for col, lab in [("annual", "Annual discharge"), ("Jan-Jun", "Jan–Jun discharge"),
                     ("Jul-Dec", "Jul–Dec discharge")]:
        s = y[[col, "AMO"]].dropna()
        C[lab] = corr_test(s.AMO, s[col])
    C["Annual discharge, detrended"] = corr_test(detrend(y.AMO), detrend(y.annual))
    C["Baseline residual (sim − obs)"] = corr_test(a_res, res)
    C = pd.DataFrame(C).T
    C.to_csv(os.path.join(OUT, "correlations.csv"), index_label="variable", encoding="utf-8-sig")
    print("\nCorrelation with the AMO index (p_adjusted accounts for autocorrelation)")
    print(C.round(3).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1, 1.05]})
    for f, c, lab in [(warm, C_WARM, "Warm"), (~warm, C_COOL, "Cool")]:
        ax[0].scatter(y.AMO[f], y.annual[f], s=36, color=c, ec="white", lw=.8, label=lab)
    k = np.polyfit(y.AMO, y.annual, 1); xx = np.array([y.AMO.min(), y.AMO.max()])
    ax[0].plot(xx, np.polyval(k, xx), color=C_OBS, lw=1.8, label="Linear fit")
    r = C.iloc[0]
    ax[0].axhline(0, color="#666", lw=.8)
    lo, hi = ax[0].get_ylim(); ax[0].set_ylim(lo, hi + .2 * (hi - lo))
    ax[0].set(xlabel="AMO index (annual mean)", ylabel=f"Annual discharge anomaly ({UNIT})",
              title=f"r = {r.Pearson_r:.2f}, adjusted p = {r.p_adjusted:.2f} ({span})")
    ax[0].legend(ncol=3, loc="upper left", fontsize=9)
    pos = np.arange(len(C))[::-1]
    ax[1].hlines(pos, C.CI_low.astype(float), C.CI_high.astype(float), color=C_OBS, lw=2.2)
    ax[1].plot(C.Pearson_r.astype(float), pos, "o", color=C_OBS, ms=8, mec="white", mew=1.5)
    ax[1].axvline(0, color="#444", lw=1)
    ax[1].set(yticks=pos, yticklabels=C.index, xlim=(-1, 1), ylim=(-.6, len(C) - .4),
              xlabel="Pearson r with the AMO index (95 % CI)",
              title="Correlation, corrected for autocorrelation")
    save(fig, "11_correlation")

    # 12 warm vs cool box plots
    tests, cols = [], [("annual", "Annual"), ("Jan-Jun", "Jan–Jun"), ("Jul-Dec", "Jul–Dec")]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (col, lab) in enumerate(cols):
        s = y[col].dropna(); f = (y.AMO[s.index] > 0).values; x = s.values
        for vals, c, off in [(x[f], C_WARM, -.2), (x[~f], C_COOL, .2)]:
            ax.boxplot([vals], positions=[i + off], widths=.32, showfliers=False,
                       patch_artist=True, whis=(0, 100), boxprops=dict(facecolor=c, alpha=.3, ec=c),
                       medianprops=dict(color=c, lw=2.2), whiskerprops=dict(color=c),
                       capprops=dict(color=c))
            ax.scatter(i + off + rng.uniform(-.09, .09, len(vals)), vals, s=14, color=c, lw=0,
                       alpha=.8, zorder=3)
        ps = circular_shift_p(x, f)
        ax.text(i, 1.02, f"p = {ps:.2f}", ha="center", transform=ax.get_xaxis_transform())
        D = x[f].mean() - x[~f].mean()
        tests += [(f"Warm vs cool AMO years, {lab} discharge", "Welch t-test", len(x), D,
                   stats.ttest_ind(x[f], x[~f], equal_var=False)[1]),
                  (f"Warm vs cool AMO years, {lab} discharge", "Mann-Whitney U", len(x), D,
                   stats.mannwhitneyu(x[f], x[~f])[1]),
                  (f"Warm vs cool AMO years, {lab} discharge",
                   "Circular-shift permutation (keeps autocorrelation)", len(x), D, ps)]
    ax.axhline(0, color="#666", lw=.8)
    ax.plot([], [], color=C_WARM, lw=7, alpha=.6, label=f"Warm (n = {warm.sum()})")
    ax.plot([], [], color=C_COOL, lw=7, alpha=.6, label=f"Cool (n = {(~warm).sum()})")
    ax.set(xticks=range(3), xticklabels=[c[1] for c in cols],
           ylabel=f"Discharge anomaly ({UNIT})")
    ax.set_title(f"Observed discharge in warm and cool AMO years ({span})", pad=24)
    fig.legend(*ax.get_legend_handles_labels(), ncol=2, loc="upper center",
               bbox_to_anchor=(.5, .03)); save(fig, "12_warm_cool_boxplot")

    # hypothesis tests
    for lab, kk in [("neutral days", va), ("all days", allv)]:
        q = d[kk]
        g = q.groupby(q.index.year)
        g = g.filter(lambda z: len(z) >= 60).groupby(lambda i: i.year)
        yr = lambda m: g.apply(lambda z: rmse(z.Observed, z[m]))
        diff = (yr("AMO") - yr("Baseline")).values
        name = f"Yearly RMSE, AMO vs Baseline, validation, {lab}"
        same = np.allclose(diff, 0)
        tests += [(name, "Paired t-test", len(diff), diff.mean(),
                   np.nan if same else stats.ttest_1samp(diff, 0)[1]),
                  (name, "Wilcoxon signed-rank", len(diff), diff.mean(),
                   np.nan if same else stats.wilcoxon(diff)[1])]
    for lab in ["Annual discharge", "Annual discharge, detrended", "Baseline residual (sim − obs)"]:
        tests.append((f"Correlation with AMO: {lab}", "Pearson, n_eff-adjusted t",
                      int(C.loc[lab, "n"]), C.loc[lab, "Pearson_r"], C.loc[lab, "p_adjusted"]))
    T = pd.DataFrame(tests, columns=["comparison", "test", "n", "effect", "p"])
    T["reject_H0_5%"] = np.where(T.p < .05, "yes", "no")
    T.to_csv(os.path.join(OUT, "hypothesis_tests.csv"), index=False, encoding="utf-8-sig")
    print("\nNote: annual discharge and the AMO are autocorrelated, so for warm vs cool use the\n"
          "circular-shift p-value; Welch and Mann-Whitney reject too often and are shown for reference.")
    print("\nHypothesis tests (H0: no difference / no correlation; effect in 10^3 m3/s, or r)")
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(T.round({"effect": 3, "p": 4}).to_string(index=False))

    print("\nRMSE(AMO) - RMSE(Baseline), 95 % CI from a bootstrap over years (10^3 m3/s)")
    for lab, est, lo, hi in ci:
        print(f"  {lab:36s}{est:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
    print(f"\nMonte Carlo: N = {N_MC}, sigma P {SIG_P}, PET {SIG_PET}, parameters {SIG_PAR}; "
          f"AMO better in {100 * (M['diff'] < 0).mean():.0f} % of runs")
    print(f"\nDone. 12 figures and 4 tables: {OUT}")


if __name__ == "__main__":
    main()
