"""
Final AMO experiment: seasonally dependent AMO model  (run amo_three_tank_v4.py first)

    P_eff(t) = f_P * P(t) * max[1 + beta_P * w(t) * A(t - tau), 0]

    beta_P : the only calibrated parameter; the 8 group-baseline parameters stay fixed
             and PET is not modified
    w(t)   : fixed seasonal weight, a cosine bell centred on 31 August that is zero
             outside June-November (peak of the North Atlantic influence on Amazon
             rainfall: July-October, Yoon and Zeng 2010); NOT tuned
    A      : 12-month mean AMO index minus its training mean
    tau    : 0, 3, 6 or 12 months, chosen by cross-validation INSIDE the training period

Decision rule, fixed in advance. The AMO is said to improve the model only if
    (1) it beats the baseline in cross-validation, and
    (2) the 95 % CI of its validation RMSE change lies below zero, and
    (3) it does better in validation than both controls:
        "Constant" (A = 1: only a dry-season rainfall correction) and
        "Trend"    (A = straight line in time).

Part 2 tests whether the AMO signal is already contained in the meteorological forcing:
does the BASELINE, which never sees the AMO index, reproduce the observed correlation
between the AMO and discharge?

Usage:  python amo_seasonal.py [DATA_DIR] [V3_OUT_DIR] [--quick]
"""

import os
import sys
import numpy as np
import pandas as pd
import amo_three_tank_v4 as core
from amo_analysis import corr_test
import matplotlib.pyplot as plt

TAUS, N_FOLDS, CENTRE, WIDTH = [0, 3, 6, 12], 4, 243, 184
GRID = np.linspace(-1, 1, 81)
MISS = "Baseline"


def add_drivers(df):
    a = pd.read_csv(core.find_file("csu_amo.csv"), skipinitialspace=True)
    a = a.melt(id_vars="Year", var_name="Mon", value_name="A")
    a.index = pd.to_datetime(a.Year.astype(int).astype(str) + "-" + a.Mon, format="%Y-%b")
    a = pd.to_numeric(a.A, errors="coerce").sort_index().dropna().rolling(12).mean()
    month = df.index.to_period("M").to_timestamp()
    x = df.index.dayofyear.values - CENTRE
    w = np.where(np.abs(x) < WIDTH / 2, 0.5 * (1 + np.cos(2 * np.pi * x / WIDTH)), 0.0)
    tr = df.train.values
    centre = lambda s: s - np.average(s[tr], weights=w[tr])
    for tau in TAUS:
        df[f"tau = {tau}"] = w * centre(a.shift(tau).reindex(month).bfill().values)
    df["Constant"] = w
    df["Trend"] = w * centre(df.Trend.values)
    df["w"] = w


def fit_beta(df, th, driver, score):
    """beta_P with the best NSE on the selected days (grid search, refined twice).
    The ET constraint belongs to the baseline calibration and is not used here: it has a
    kink at the baseline optimum and would hold beta_P at zero."""
    cal = df[df.index <= df.index[df.train][-1]]
    s, g = score[:len(cal)], GRID
    for _ in range(3):
        X = np.vstack([np.repeat(th[:, None], len(g), 1), g, np.zeros(len(g))])
        J = core.objective(cal.P.values, cal.PET.values, cal[driver].values, X,
                           cal.Q.dropna().iloc[0], cal.Q.values, s, cal.span.values,
                           cal.AET[cal.span].mean(), 0.0)
        b, h = g[int(np.argmin(J))], g[1] - g[0]
        g = np.clip(np.linspace(b - h, b + h, 21), -1, 1)
    return float(b)


def sim(df, th, driver, b):
    return core.simulate(df, np.r_[th, b, 0.0], driver)[0]


def experiment(df, ths, th, to):
    scored = (df.neutral & df.Q.notna()).values
    tr, va = scored & df.train.values, scored & df.val.values
    dry = df.index.month.isin(core.DRY_MONTHS)
    o = df.Q * to
    err = lambda q, m: float(np.sqrt(np.mean((q[m] * to - o.values[m]) ** 2)))
    base = sim(df, th, "Constant", 0.0)
    rows, sims = [[MISS, 0.0, err(base, tr), err(base, tr), err(base, va)]], {MISS: base}
    folds = [np.isin(np.arange(len(df)), f) for f in np.array_split(np.flatnonzero(tr), N_FOLDS)]
    amo = [f"tau = {t}" for t in TAUS]
    for c in amo + ["Constant", "Trend"]:
        held = np.full(len(df), np.nan)
        for f in folds:
            held[f] = sim(df, th, c, fit_beta(df, th, c, tr & ~f))[f]
        b = fit_beta(df, th, c, tr)
        sims[c] = sim(df, th, c, b)
        rows.append([c, b, err(sims[c], tr), err(held, tr), err(sims[c], va)])
    T = pd.DataFrame(rows, columns=["model", "beta_P", "RMSE_train", "RMSE_CV", "RMSE_val"])
    S = lambda c: pd.Series(sims[c] * to, df.index)
    for col, m in [("", va), ("_JulDec", va & dry)]:
        rng = np.random.default_rng(0)
        T[["change" + col, "lo" + col, "hi" + col]] = [
            core.boot_rmse_diff(o[m], S(MISS)[m], S(c)[m], rng) for c in T.model]
    T["role"] = np.where(T.model == MISS, "baseline", np.where(T.model.isin(amo), "AMO", "control"))
    best = T[T.role == "AMO"].sort_values("RMSE_CV").iloc[0]
    T["best_AMO"] = np.where(T.model == best.model, "*", "")
    print("\nPART 1: seasonally dependent AMO model (RMSE in 10^3 m3/s, neutral days)")
    print("change = validation RMSE minus RMSE of the baseline, 95 % CI; negative = better")
    with pd.option_context("display.width", 220):
        print(T.round(3).to_string(index=False))
    betas = [fit_beta(df, t, best.model, tr) for t in ths]
    print(f"\nLag chosen by cross-validation: {best.model} months. beta_P = {best.beta_P:+.3f}; "
          f"over the {len(ths)} baseline seeds {min(betas):+.3f} to {max(betas):+.3f} "
          "(expected sign: negative, warm AMO = less dry-season rain)")
    ctl = T[T.role == "control"].RMSE_val.min()
    checks = [("beats the baseline in cross-validation", best.RMSE_CV < T.RMSE_CV[0]),
              ("validation CI lies below zero", best.hi < 0),
              ("better than both controls in validation", best.RMSE_val < ctl)]
    for k, ok in checks:
        print(f"  [{'yes' if ok else 'NO '}] {k}")
    print("=> " + ("The seasonal AMO term improves the model."
                   if all(c[1] for c in checks) else
                   "No demonstrated improvement: stop here and keep the baseline."))
    return T, S(MISS)


def forcing_test(df, base, to):
    """Correlation of the AMO with rainfall, PET, observed and baseline-simulated discharge,
    all on the same days and years."""
    m = (df.index >= core.SCORE_START) & df.Q.notna()
    amo = df.AMO_raw[m].groupby(df.index[m].year).mean()

    def yearly(s, months):
        k = m & df.index.month.isin(months)
        return s[k].groupby(df.index[k].year).mean()
    jo, jd, yr = [7, 8, 9, 10], list(core.DRY_MONTHS), range(1, 13)
    obs = df.Q * to
    V = {"Rainfall, Jul–Oct (ERA5-Land)": yearly(df.P, jo),
         "Rainfall, annual (ERA5-Land)": yearly(df.P, yr),
         "PET, Jul–Oct (GLEAM)": yearly(df.PET, jo),
         "Discharge, Jul–Dec: observed": yearly(obs, jd),
         "Discharge, Jul–Dec: baseline": yearly(base, jd),
         "Residual, Jul–Dec (sim − obs)": yearly(base - obs, jd)}
    C = pd.DataFrame({k: corr_test(amo.reindex(v.index), v) for k, v in V.items()}).T
    print("\nPART 2: is the AMO signal already in the forcing? Correlation with the AMO, "
          f"{amo.index[0]}-{amo.index[-1]}")
    print(C[["n", "n_eff", "Pearson_r", "CI_low", "CI_high", "p_adjusted"]].round(3).to_string())
    ro, rb = C.Pearson_r["Discharge, Jul–Dec: observed"], C.Pearson_r["Discharge, Jul–Dec: baseline"]
    print(f"Observed discharge r = {ro:+.2f}; baseline, which never sees the AMO index, r = {rb:+.2f}.")
    print("Same sign and similar size supports 'the forcing already contains the AMO signal'; "
          "a baseline r near zero contradicts it.")
    return C


def figure(df, T, C, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.7), gridspec_kw={"width_ratios": [.8, 1, 1]})
    y = df.loc["2001"]
    ax[0].fill_between(np.arange(1, 366), y.w, color=core.C_AMO, alpha=.2, lw=0)
    ax[0].plot(np.arange(1, 366), y.w, color=core.C_AMO, lw=2)
    ax[0].set(xticks=np.cumsum([1, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]) + 14,
              xticklabels=[m[0] for m in core.MONTHS], ylabel="$w(t)$", ylim=(0, 1.08),
              title="(a) Seasonal weight")
    t = T[T.role != "baseline"].reset_index(drop=True); pos = np.arange(len(t))[::-1]
    for i, r in t.iterrows():
        c = core.C_AMO if r.role == "AMO" else core.C_TREND
        ax[1].plot([r.lo, r.hi], [pos[i]] * 2, color=c, lw=2.4)
        ax[1].plot(r.change, pos[i], "o", color=c, ms=8, mec="white", mew=1.5)
    lab = [(f"AMO, $\\tau$ = {m.split('= ')[1]} mo" if r == "AMO" else f"Control: {m.lower()}")
           + (" *" if s else "") for m, r, s in zip(t.model, t.role, t.best_AMO)]
    ax[1].set(yticks=pos, yticklabels=lab, ylim=(-.6, len(t) - .4), title="(b) Change relative to baseline",
              xlabel="Validation RMSE change (10$^3$ m$^3$/s), 95 % CI")
    pos = np.arange(len(C))[::-1]
    ax[2].hlines(pos, C.CI_low.astype(float), C.CI_high.astype(float), color=core.C_OBS, lw=2.2)
    ax[2].plot(C.Pearson_r.astype(float), pos, "o", color=core.C_OBS, ms=8, mec="white", mew=1.5)
    ax[2].set(yticks=pos, yticklabels=C.index, xlim=(-1, 1), ylim=(-.6, len(C) - .4),
              title="(c) Is the AMO signal in the forcing?", xlabel="Pearson r with the AMO (95 % CI)")
    for a in ax[1:]:
        a.axvline(0, color="#444", lw=1)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{path}.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    df, to = core.load_data(); to /= 1e3
    pfile = os.path.join(core.OUT_DIR, "parameters.csv")
    if not os.path.exists(pfile):
        sys.exit(f"{pfile} not found: run amo_three_tank_v4.py first")
    par = pd.read_csv(pfile)
    ths = par[(par.setting == "Group") & (par.model == "Baseline")][core.PARAMS].values.astype(float)
    add_drivers(df)
    tr = (df.neutral & df.Q.notna() & df.train).values
    # select the baseline seed with the lowest training error
    th = ths[int(np.argmin([((sim(df, t, "Constant", 0.0) - df.Q.values)[tr] ** 2).sum() for t in ths]))]
    T, base = experiment(df, ths, th, to)
    C = forcing_test(df, base, to)
    out = os.path.join(core.OUT_DIR, "seasonal"); os.makedirs(out, exist_ok=True)
    T.to_csv(os.path.join(out, "seasonal_amo.csv"), index=False)
    C.to_csv(os.path.join(out, "forcing_test.csv"), index_label="variable", encoding="utf-8-sig")
    figure(df, T, C, os.path.join(out, "14_seasonal_amo"))
    print(f"\nDone: {out}")


if __name__ == "__main__":
    main()
