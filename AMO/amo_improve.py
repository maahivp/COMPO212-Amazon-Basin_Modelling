"""
Can a better AMO formulation improve the model?  (run amo_three_tank_v4.py first)

The 8 group-baseline parameters stay fixed. Each candidate only changes HOW the AMO
index enters m_P = 1 + beta_P * X(t), m_E = 1 + beta_E * X(t):

    Current        X = A(t), 12-month mean, all year                 (used so far)
    Centred        X = A(t) minus its training mean, so the betas cannot act as a
                   constant bias correction
    Jul-Oct        centred, active in July-October only: the North Atlantic influence on
                   Amazon rainfall is strongest in the dry season (Yoon and Zeng, 2010)
    Jul-Oct fast   as Jul-Oct, with a 3-month mean (seasonal instead of slow signal)
    Slow           centred 60-month mean (only the multidecadal part)

Rules, fixed before looking at any result
    1. candidates are ranked by 4-fold cross-validation INSIDE the training period;
    2. the winner is accepted only if it beats the baseline there;
    3. the validation period is used once, to report the result (all rows are shown).

Second experiment, "rainfall unknown": P and PET are replaced by their training
climatology. ERA5-Land rainfall already contains any AMO effect on rain, so this
is the fairer test of whether the AMO index itself carries information on discharge.

Usage:  python amo_improve.py [DATA_DIR] [V3_OUT_DIR] [--quick]
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import amo_three_tank_v4 as core
import matplotlib.pyplot as plt

N_FOLDS, SEED = 4, 1
CANDS = ["Current", "Centred", "Jul-Oct", "Jul-Oct fast", "Slow"]
CLIM_CANDS = ["Centred", "Jul-Oct", "Jul-Oct fast", "Slow"]


def add_drivers(df):
    amo = pd.read_csv(core.find_file("csu_amo.csv"), skipinitialspace=True)
    amo = amo.melt(id_vars="Year", var_name="Mon", value_name="A")
    amo.index = pd.to_datetime(amo.Year.astype(int).astype(str) + "-" + amo.Mon, format="%Y-%b")
    a = pd.to_numeric(amo.A, errors="coerce").sort_index().dropna()
    month = df.index.to_period("M").to_timestamp()
    get = lambda k: pd.Series(a.rolling(k).mean().reindex(month).bfill().values, df.index)
    tr, dry = df.train.values, df.index.month.isin([7, 8, 9, 10])
    a3, a12, a60 = get(3), get(12), get(60)
    df["Current"] = a12
    df["Centred"] = a12 - a12[tr].mean()
    df["Jul-Oct"] = (a12 - a12[tr & dry].mean()) * dry
    df["Jul-Oct fast"] = (a3 - a3[tr & dry].mean()) * dry
    df["Slow"] = a60 - a60[tr].mean()


def fit(df, th, driver, use):
    """beta_P, beta_E calibrated on the training days selected by the mask `use`."""
    d = df.copy()
    d["Q"] = df.Q.where(use | ~df.train)      # hide the held-out days from the objective
    b, _ = core.fit_beta(d, th, driver, SEED)
    return b


def sse(df, th, driver, b, mask):
    Q, _ = core.simulate(df, np.r_[th, b], driver)
    return float(((Q - df.Q.values)[mask] ** 2).sum()), Q


def evaluate(df, th, cands, to, title):
    scored = (df.neutral & df.Q.notna()).values
    tr, va = scored & df.train.values, scored & df.val.values
    idx = np.flatnonzero(tr)
    folds = [np.isin(np.arange(len(df)), f) for f in np.array_split(idx, N_FOLDS)]
    r = lambda s, n: np.sqrt(s / n) * to
    s0, Q0 = sse(df, th, "Current", [0.0, 0.0], tr)
    rows = [["Baseline", 0.0, 0.0, r(s0, tr.sum()), r(s0, tr.sum()),
             r(sse(df, th, "Current", [0.0, 0.0], va)[0], va.sum())]]
    sims = {"Baseline": Q0}
    for c in cands:
        cv = 0.0
        for f in folds:
            b = fit(df, th, c, pd.Series(tr & ~f, df.index))
            cv += sse(df, th, c, b, f)[0]
        b = fit(df, th, c, pd.Series(tr, df.index))
        st, sims[c] = sse(df, th, c, b, tr)
        sv = sse(df, th, c, b, va)[0]
        rows.append([c, *b, r(st, tr.sum()), r(cv, tr.sum()), r(sv, va.sum())])
    T = pd.DataFrame(rows, columns=["model", "beta_P", "beta_E", "RMSE_train", "RMSE_CV",
                                    "RMSE_validation"])
    o, rng = df.Q * to, np.random.default_rng(0)
    ci = [core.boot_rmse_diff(o[va], pd.Series(sims["Baseline"] * to, df.index)[va],
                              pd.Series(sims[c] * to, df.index)[va], rng) for c in T.model]
    T["val_change"], T["CI_low"], T["CI_high"] = np.array(ci).T
    win = T.model[T.RMSE_CV.idxmin()]
    T["selected"] = np.where(T.model == win, "<- selected by CV", "")
    print(f"\n{title}\nRMSE in 10^3 m3/s; val_change = RMSE - RMSE(Baseline), 95 % CI; negative = better")
    with pd.option_context("display.width", 200):
        print(T.round(3).to_string(index=False))
    if win == "Baseline":
        print("=> No AMO formulation beats the baseline in cross-validation: keep the baseline.")
    else:
        w = T[T.model == win].iloc[0]
        v = ("confirmed: the improvement also holds in validation" if w.CI_high < 0 else
             "NOT confirmed: it is worse in validation" if w.CI_low > 0 else
             "not confirmed: no clear change in validation")
        print(f"=> '{win}' wins in cross-validation; {v}.")
    return T


def climatology(df, th):
    """P and PET replaced by smoothed training climatology; one factor on P removes
    the bias caused by losing the day-to-day variability."""
    d = df.copy()
    doy = np.minimum(df.index.dayofyear, 365)
    for c in ["P", "PET"]:
        m = df.loc[df.train, c].groupby(doy[df.train.values]).mean().reindex(range(1, 366)).values
        m = np.convolve(np.r_[m[-15:], m, m[:15]], np.ones(31) / 31, "valid")
        d[c] = m[doy - 1]
    tr = (df.neutral & df.Q.notna() & df.train).values
    P = d.P.values.copy()

    def cost(g):
        d["P"] = P * g
        return sse(d, th, "Current", [0.0, 0.0], tr)[0]
    d["P"] = P * minimize_scalar(cost, bounds=(0.7, 1.4), method="bounded").x
    d["AET"] = core.simulate(d, np.r_[th, 0, 0], "Current")[1]    # keeps the ET term neutral
    return d


def figure(T1, T2, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, T, t in [(ax[0], T1, "Observed rainfall (ERA5-Land)"),
                    (ax[1], T2, "Rainfall unknown (climatology)")]:
        T = T[T.model != "Baseline"]; y = np.arange(len(T))[::-1]
        a.hlines(y, T.CI_low, T.CI_high, color=core.C_AMO, lw=2.4)
        a.plot(T.val_change, y, "o", color=core.C_AMO, ms=8, mec="white", mew=1.5)
        a.axvline(0, color="#444", lw=1)
        a.set(yticks=y, ylim=(-.6, len(T) - .4), title=t,
              xlabel="Validation RMSE change (10$^3$ m$^3$/s), 95 % CI",
              yticklabels=[m + (" *" if s else "") for m, s in zip(T.model, T.selected)])
    fig.suptitle("AMO formulations relative to the baseline; negative = better, "
                 "* = selected by cross-validation", fontsize=10.5)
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
    par = par[(par.setting == "Group") & (par.model == "Baseline")]
    add_drivers(df)
    tr = (df.neutral & df.Q.notna() & df.train).values
    ths = par[core.PARAMS].values.astype(float)
    th = ths[int(np.argmin([sse(df, t, "Current", [0.0, 0.0], tr)[0] for t in ths]))]
    T1 = evaluate(df, th, CANDS, to, "EXPERIMENT 1: observed rainfall")
    T2 = evaluate(climatology(df, th), th, CLIM_CANDS, to,
                  "EXPERIMENT 2: rainfall unknown (climatology)")
    out = os.path.join(core.OUT_DIR, "improve"); os.makedirs(out, exist_ok=True)
    pd.concat([T1.assign(experiment="observed rainfall"), T2.assign(experiment="climatology")]) \
        .to_csv(os.path.join(out, "amo_formulations.csv"), index=False)
    figure(T1, T2, os.path.join(out, "13_amo_formulations"))
    print(f"\nDone: {out}")


if __name__ == "__main__":
    main()
