"""
Raw and anomaly accuracy, reported separately   (run amo_three_tank_v4.py first)

Monthly mean discharge Q(t), t = month of the record, m = calendar month.
    Q'_obs(t) = Q_obs(t) - mean of Q_obs over calendar month m in TRAINING
    Q'_sim(t) = Q_sim(t) - mean of Q_sim over calendar month m in TRAINING
Each series loses its OWN training climatology, so the seasonal bias of the model is
removed from the anomaly scores. It is therefore reported on its own:
    seasonal bias = RMS over the 12 calendar months of (sim - obs training climatology)

Scores: raw      NSE, RMSE, mean bias
        anomaly  r, RMSE and skill = 1 - sum (Q'_obs - Q'_sim)^2 / sum Q'_obs^2,
                 i.e. 0 = no better than always predicting the training climatology

Usage:  python anomaly_skill.py [DATA_DIR] [V3_OUT_DIR]
Output: V3_OUT_DIR/anomaly_skill.csv and anomaly_table.tex (ready for the report)
"""

import os
import numpy as np
import pandas as pd
import amo_three_tank_v4 as core

MODELS = {"Baseline": "Group Baseline", "AMO": "Group AMO"}
N_BOOT, MIN_DAYS = 2000, 20


def anomalies(M, train, cols):
    """Subtract from every column its own calendar-month mean over the training months."""
    clim = M.loc[train, cols].groupby(M.index[train].month).mean()
    if len(clim) < 12:
        raise SystemExit("a calendar month is missing in the training set")
    return M[cols] - clim.reindex(M.index.month).values, clim


def scores(M, A, clim, use, m):
    o, s, oa, sa = M.Observed[use], M[m][use], A.Observed[use], A[m][use]
    rm = lambda x: float(np.sqrt((x ** 2).mean()))
    return {"raw NSE": 1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum(),
            "raw RMSE": rm(s - o), "bias": (s - o).mean(),
            "seasonal bias": rm(clim[m] - clim.Observed),
            "anom r": np.corrcoef(oa, sa)[0, 1], "anom RMSE": rm(sa - oa),
            "anom skill": 1 - ((sa - oa) ** 2).sum() / (oa ** 2).sum()}


def boot(o, a, b, rng):
    """RMSE(b) - RMSE(a) with a 95 % CI from resampling whole years."""
    g = pd.DataFrame({"a": (a - o) ** 2, "b": (b - o) ** 2, "n": 1.0})
    g = g.groupby(g.index.year).sum().values
    f = lambda x: np.sqrt(x[..., 1] / x[..., 2]) - np.sqrt(x[..., 0] / x[..., 2])
    return f(g.sum(0)), *np.percentile(f(g[rng.integers(0, len(g), (N_BOOT, len(g)))].sum(1)), [2.5, 97.5])


def main():
    df, _ = core.load_data()
    s = pd.read_csv(os.path.join(core.OUT_DIR, "simulation.csv"), index_col=0, parse_dates=True) / 1e3
    d = pd.DataFrame({"Observed": s.Observed, **{k: s[v] for k, v in MODELS.items()}}).dropna()
    d = d[d.index >= core.SCORE_START]
    g = d.groupby(d.index.to_period("M").to_timestamp())
    M = g.mean()[g.Observed.count() >= MIN_DAYS]
    # exclude the incomplete month at the training/validation split
    split = df.index[df.train][-1]
    first = split.to_period("M").to_timestamp()
    whole = split.is_month_end
    tr = (M.index <= first) if whole else (M.index < first)
    va = M.index > first
    neutral = df.neutral.groupby(df.index.to_period("M").to_timestamp()).first().reindex(M.index).values.astype(bool)
    rows, ci, rng = [], [], np.random.default_rng(0)
    for lab, k in [("neutral", neutral), ("all", np.ones(len(M), bool))]:
        A, clim = anomalies(M, tr & k, ["Observed", *MODELS])
        for m in MODELS:
            for per, use in [("training", tr & k), ("validation", va & k)]:
                rows.append({"months": lab, "model": m, "period": per, "n": int(use.sum()),
                             **scores(M, A, clim, use, m)})
        u = va & k
        ci.append((lab, "raw", *boot(M.Observed[u], M.Baseline[u], M.AMO[u], rng)))
        ci.append((lab, "anomaly", *boot(A.Observed[u], A.Baseline[u], A.AMO[u], rng)))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(core.OUT_DIR, "anomaly_skill.csv"), index=False)
    print("\nMonthly means, RMSE and biases in 10^3 m3/s")
    with pd.option_context("display.width", 220):
        print(T.round(3).to_string(index=False))
    print("\nRMSE(AMO) - RMSE(Baseline), validation, 95 % CI; negative = AMO better")
    for lab, kind, e, lo, hi in ci:
        print(f"  {lab:8s} months, {kind:8s} {e:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    f = lambda v, n: f"${round(v, n) + 0.0:.{n}f}$"
    L = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Raw and anomaly accuracy of monthly mean discharge in the validation period. "
         r"RMSE and seasonal bias $B_s$ in $10^3\,\mathrm{m^3\,s^{-1}}$; $SS$: skill relative to the "
         r"training climatology.}", r"\label{tab:anomaly}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Raw} & & \multicolumn{3}{c}{Anomaly} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){5-7}", r"Model & NSE & RMSE & $B_s$ & $r$ & RMSE & $SS$ \\"]
    for lab, name in [("neutral", "Neutral months"), ("all", "All months")]:
        q = T[(T.months == lab) & (T.period == "validation")]
        L += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{name} ($n={q.n.iloc[0]}$)}}}} \\"]
        for _, r in q.iterrows():
            L.append(f"{r.model} & {f(r['raw NSE'], 3)} & {f(r['raw RMSE'], 1)} & {f(r['seasonal bias'], 1)} & "
                     f"{f(r['anom r'], 2)} & {f(r['anom RMSE'], 1)} & {f(r['anom skill'], 2)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(core.OUT_DIR, "anomaly_table.tex"), "w") as h:
        h.write("\n".join(L) + "\n")
    print("\n----- paste into the report -----\n" + "\n".join(L))


if __name__ == "__main__":
    main()
