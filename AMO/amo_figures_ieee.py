"""
Redraws the AMO figures for a two-column IEEE report: every figure is one column
wide (3.5 in) with 7-8 pt text and no title (the caption does that job).

Only redraws: all numbers are read from the results of amo_three_tank_v4.py,
amo_analysis.py and amo_seasonal.py, so nothing changes. Takes a few seconds.

Usage:  python amo_figures_ieee.py [DATA_DIR] [V3_OUT_DIR] [--quick]
Output: V3_OUT_DIR/ieee/*.pdf
"""

import os
import sys
import numpy as np
import pandas as pd
import amo_three_tank_v4 as core
import amo_analysis as an
import matplotlib
import matplotlib.pyplot as plt

W = 3.5
OUT = os.path.join(core.OUT_DIR, "ieee")
C_OBS, C_BASE, C_AMO, C_WARM, C_COOL = an.C_OBS, an.C_BASE, an.C_AMO, an.C_WARM, an.C_COOL
PAIRS, X, L = an.PAIRS, np.arange(1, 13), [m[0] for m in core.MONTHS]
U = "10$^3$ m$^3$/s"
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .6,
                     "grid.linewidth": .5, "xtick.major.width": .6, "ytick.major.width": .6,
                     "legend.handlelength": 1.6, "legend.columnspacing": 1.0,
                     "axes.titlesize": 7.5, "axes.titlelocation": "left"})


def need(*parts):
    p = os.path.join(core.OUT_DIR, *parts)
    if not os.path.exists(p):
        sys.exit(f"{p} not found: run amo_three_tank_v4.py, amo_analysis.py and "
                 "amo_seasonal.py first")
    return p


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=300, bbox_inches="tight", pad_inches=.02)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def new(h, rows=1, cols=1, **k):
    return plt.subplots(rows, cols, figsize=(W, h), layout="constrained", **k)


def top_legend(fig, ax, n):
    fig.legend(*ax.get_legend_handles_labels(), ncol=n, loc="outside upper center",
               borderaxespad=.1)


def forest(ax, est, lo, hi, labels, colours):
    y = np.arange(len(est))[::-1]
    for i in range(len(est)):
        ax.plot([lo[i], hi[i]], [y[i]] * 2, color=colours[i], lw=1.6)
        ax.plot(est[i], y[i], "o", color=colours[i], ms=4.5, mec="white", mew=.7)
    ax.axvline(0, color="#444", lw=.7)
    ax.set(yticks=y, yticklabels=labels, ylim=(-.6, len(est) - .4))


def main():
    for f in [("simulation.csv",), ("analysis", "monte_carlo.csv"), ("analysis", "sensitivity.csv"),
              ("analysis", "correlations.csv"), ("analysis", "hypothesis_tests.csv"),
              ("seasonal", "seasonal_amo.csv"), ("seasonal", "forcing_test.csv")]:
        need(*f)
    if tuple(int(k) for k in matplotlib.__version__.split(".")[:2]) < (3, 7):
        sys.exit("matplotlib >= 3.7 is needed: pip install --upgrade matplotlib")
    os.makedirs(OUT, exist_ok=True)
    df, _ = core.load_data()
    s = pd.read_csv(need("simulation.csv"), index_col=0, parse_dates=True) / 1e3
    d = pd.DataFrame({"Observed": s["Observed"], "Baseline": s["Group Baseline"],
                      "AMO": s["Group AMO"]})
    for m, _ in PAIRS:
        d["e_" + m] = d[m] - d.Observed
    neu = (df.neutral & df.Q.notna()).values
    tr, va = neu & df.train.values, neu & df.val.values
    v, t, mon = d[va], d[tr], lambda q: q.groupby(q.index.month)

    fig, ax = new(2.0)                                                    # discharge time series
    w = d[df.val.values]
    ax.fill_between(w.index, 0, 1, where=~df.neutral[df.val].values, lw=0, color="#ebebeb",
                    transform=ax.get_xaxis_transform(), label="El Niño/La Niña")
    for m, c in [("Observed", C_OBS)] + PAIRS:
        ax.plot(w.index, w[m], color=c, lw=1.3 if m == "Observed" else .8, label=m,
                ls="--" if m == "AMO" else "-")
    ax.set(xlabel="Year", ylabel=f"Discharge ({U})", xlim=(w.index[0], w.index[-1]))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
    top_legend(fig, ax, 4); save(fig, "c01_time_series")

    fig, ax = new(2.2)                                                    # seasonal cycle
    g = mon(v.Observed)
    ax.fill_between(X, g.quantile(.1).reindex(X), g.quantile(.9).reindex(X), color="#dcdcdc",
                    lw=0, label="Obs. 10–90 %")
    for m, c in [("Observed", C_OBS)] + PAIRS:
        ax.plot(X, mon(v[m]).mean().reindex(X), color=c, lw=1.3, marker="o", ms=2.8, label=m,
                ls="--" if m == "AMO" else "-")
    ax.set(xticks=X, xticklabels=L, xlabel="Month", ylabel=f"Mean discharge ({U})")
    top_legend(fig, ax, 4); save(fig, "c02_seasonal_discharge")

    fig, ax = new(1.9)                                                    # monthly RMSE
    for k, (m, c) in enumerate(PAIRS):
        ax.bar(X + (k - .5) * .4, np.sqrt(mon(v["e_" + m] ** 2).mean()).reindex(X), .37,
               color=c, label=m)
    ax.set(xticks=X, xticklabels=L, xlabel="Month", ylabel=f"RMSE ({U})")
    top_legend(fig, ax, 2); save(fig, "c03_monthly_rmse")

    lim = [d.Observed.min() * .85, d.Observed.max() * 1.05]              # observed vs simulated discharge
    fig, ax = new(2.0, 1, 2, sharey=True)
    for a, (m, c), p in zip(ax, PAIRS, "ab"):
        a.scatter(t.Observed, t[m], s=1.2, color="#c4c4c4", lw=0, rasterized=True)
        a.scatter(v.Observed, v[m], s=1.2, color=c, alpha=.6, lw=0, rasterized=True)
        a.plot(lim, lim, color=C_OBS, lw=.7, ls="--")
        q = core.scores(v.Observed.values, v[m].values)
        a.text(.05, .95, f"NSE {q['NSE']:.3f}\nKGE {q['KGE']:.3f}", transform=a.transAxes, va="top")
        a.set(xlim=lim, ylim=lim, aspect="equal", title=f"({p}) {m}", xlabel=f"Observed ({U})")
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax[0].set_ylabel(f"Simulated ({U})"); save(fig, "c04_scatter")

    fig, ax = new(3.3, 2, 1)                                              # error box plots
    def box(a, data, pos, c, wd):
        b = a.boxplot(data, positions=pos, widths=wd, patch_artist=True, whis=(5, 95),
                      showfliers=False, manage_ticks=False, medianprops=dict(color="white", lw=1),
                      whiskerprops=dict(color=c, lw=.8), capprops=dict(color=c, lw=.8))
        for q in b["boxes"]:
            q.set(facecolor=c, edgecolor=c)
    months = [i for i in X if (v.index.month == i).any()]
    for k, (m, c) in enumerate(PAIRS):
        box(ax[0], [t["e_" + m], v["e_" + m]], np.array([1, 2]) + (k - .5) * .3, c, .25)
        box(ax[1], [v["e_" + m][v.index.month == i] for i in months],
            np.array(months) + (k - .5) * .38, c, .32)
        ax[0].plot([], [], color=c, lw=5, label=m)
    for a in ax:
        a.axhline(0, color="#666", lw=.6); a.set_ylabel(f"Error ({U})")
    ax[0].set(xticks=[1, 2], xticklabels=["Training", "Validation"], xlim=(.4, 2.6),
              title="(a) All neutral days")
    ax[1].set(xticks=X, xticklabels=L, xlim=(.4, 12.6), xlabel="Month",
              title="(b) By month, validation")
    top_legend(fig, ax[0], 2); save(fig, "c05_error_boxplot")

    fig, ax = new(2.0)                                                    # error histogram
    e = np.r_[v.e_Baseline, v.e_AMO]
    bins = np.linspace(np.floor(e.min() / 5) * 5, np.ceil(e.max() / 5) * 5, 36)
    for m, c in PAIRS:
        x = v["e_" + m]
        ax.hist(x, bins, histtype="stepfilled", color=c, alpha=.2)
        ax.hist(x, bins, histtype="step", color=c, lw=1.1)
        ax.plot([], [], color=c, lw=1.3, label=f"{m} (mean {x.mean():+.1f}, SD {x.std():.1f})")
        ax.axvline(x.mean(), color=c, lw=.9, ls="--")
    ax.set(xlabel=f"Error, sim − obs ({U})", ylabel="Number of days")
    top_legend(fig, ax, 2); save(fig, "c06_error_histogram")

    dry, rng = df.index.month.isin(core.DRY_MONTHS), np.random.default_rng(0)   # RMSE difference confidence intervals
    ci = [core.boot_rmse_diff(d.Observed[k], d.Baseline[k], d.AMO[k], rng) for k in
          (va, va & ~dry, va & dry, df.val.values & df.Q.notna().values)]
    fig, ax = new(1.6)
    forest(ax, *np.array(ci).T, ["Neutral, all months", "Neutral, Jan–Jun", "Neutral, Jul–Dec",
                                 "All days"], [C_AMO] * 4)
    ax.set_xlabel(f"RMSE(AMO) − RMSE(Baseline) ({U})"); save(fig, "c07_error_difference_ci")

    M = pd.read_csv(need("analysis", "monte_carlo.csv")); D = M.rmse_AMO - M.rmse_Baseline   # Monte Carlo results
    fig, ax = new(3.2, 2, 1)
    bins = np.histogram_bin_edges(M[["mean_Baseline", "mean_AMO"]].values.ravel(), 24)
    for m, c in PAIRS:
        ax[0].hist(M["mean_" + m], bins, histtype="stepfilled", color=c, alpha=.2)
        ax[0].hist(M["mean_" + m], bins, histtype="step", color=c, lw=1.1)
        ax[0].plot([], [], color=c, lw=1.3, label=m)
    ax[0].axvline(v.Observed.mean(), color=C_OBS, lw=1.1, ls="--", label="Observed mean")
    ax[0].set(xlabel=f"Mean discharge ({U})", ylabel="Simulations", title="(a)")
    ax[1].hist(D, 24, color=C_AMO, ec="white", lw=.4); ax[1].axvline(0, color="#444", lw=.8)
    ax[1].set(xlabel=f"RMSE(AMO) − RMSE(Baseline) ({U})", ylabel="Simulations",
              title=f"(b) AMO better in {100 * (D < 0).mean():.0f} % of simulations")
    top_legend(fig, ax[0], 3); save(fig, "c08_monte_carlo")

    S = pd.read_csv(need("analysis", "sensitivity.csv"))                  # parameter sensitivity
    order = S.groupby("parameter")["RMSE_change_%"].apply(lambda x: x.abs().max()).sort_values().index
    tex = dict(zip(an.NAMES, an.TEX))
    fig, ax = new(2.6, 1, 2, sharey=True)
    for a, col, lab, p in [(ax[0], "RMSE_change_%", "Change in RMSE (%)", "(a)"),
                           (ax[1], "mean_Q_change_%", "Change in mean $Q$ (%)", "(b)")]:
        for sg, c, h in [(-1, C_COOL, .19), (1, C_WARM, -.19)]:
            a.barh(np.arange(len(order)) + h, S[S.step == sg].set_index("parameter")[col]
                   .reindex(order), .35, color=c, label="decreased" if sg < 0 else "increased")
        a.axvline(0, color="#444", lw=.7); a.set(xlabel=lab, title=p)
    ax[0].set(yticks=range(len(order)), yticklabels=[tex[i] for i in order])
    top_legend(fig, ax[0], 2); save(fig, "c09_sensitivity")

    y = an.observed_years(); warm = (y.AMO > 0).values                    # long-term discharge variability
    full = y.reindex(range(y.index[0], y.index[-1] + 1))
    fig, ax = new(2.7, 2, 1, sharex=True)
    for a, col, lab, p in [(ax[0], "AMO", "AMO index", "(a)"),
                           (ax[1], "annual", f"Anomaly ({U})", "(b)")]:
        a.bar(full.index, full[col], .8, alpha=.75, color=np.where(full.AMO > 0, C_WARM, C_COOL))
        a.plot(full.index, full[col].rolling(5, center=True, min_periods=4).mean(), color=C_OBS,
               lw=1.3, label="5-year running mean")
        a.axhline(0, color="#666", lw=.6); a.set_ylabel(lab); a.set_title(p)
    ax[1].set_xlabel("Year")
    for c, lab in [(C_WARM, "Warm year"), (C_COOL, "Cool year")]:
        ax[0].plot([], [], color=c, lw=5, alpha=.75, label=lab)
    top_legend(fig, ax[0], 3); save(fig, "c10_amo_discharge_variability")

    C = pd.read_csv(need("analysis", "correlations.csv"), index_col=0)    # AMO correlations
    fig, ax = new(3.8, 2, 1, height_ratios=[1.15, 1])
    for f, c, lab in [(warm, C_WARM, "Warm year"), (~warm, C_COOL, "Cool year")]:
        ax[0].scatter(y.AMO[f], y.annual[f], s=13, color=c, ec="white", lw=.4, label=lab)
    xx = np.array([y.AMO.min(), y.AMO.max()])
    ax[0].plot(xx, np.polyval(np.polyfit(y.AMO, y.annual, 1), xx), color=C_OBS, lw=1.2,
               label="Linear fit")
    ax[0].axhline(0, color="#666", lw=.6)
    ax[0].set(xlabel="AMO index (annual mean)", ylabel=f"Annual anomaly ({U})",
              title=f"(a) r = {C.Pearson_r.iloc[0]:.2f}, p = {C.p_adjusted.iloc[0]:.2f}")
    forest(ax[1], C.Pearson_r.values, C.CI_low.values, C.CI_high.values,
           [i.replace(" (sim − obs)", "").replace(" discharge", "") for i in C.index],
           [C_OBS] * len(C))
    ax[1].set(xlim=(-1, 1), xlabel="Pearson r with the AMO index (95 % CI)", title="(b)")
    top_legend(fig, ax[0], 3); save(fig, "c11_correlation")

    H = pd.read_csv(need("analysis", "hypothesis_tests.csv"))             # warm and cool AMO years
    ps = H[H.test.str.contains("Circular")].p.values
    fig, ax = new(2.4); rng = np.random.default_rng(0)
    for i, col in enumerate(["annual", "Jan-Jun", "Jul-Dec"]):
        q = y[col].dropna(); f = (y.AMO[q.index] > 0).values
        for z, c, o in [(q.values[f], C_WARM, -.2), (q.values[~f], C_COOL, .2)]:
            ax.boxplot([z], positions=[i + o], widths=.32, showfliers=False, patch_artist=True,
                       whis=(0, 100), manage_ticks=False, medianprops=dict(color=c, lw=1.4),
                       boxprops=dict(facecolor=c, alpha=.3, ec=c), whiskerprops=dict(color=c, lw=.8),
                       capprops=dict(color=c, lw=.8))
            ax.scatter(i + o + rng.uniform(-.09, .09, len(z)), z, s=5, color=c, lw=0, alpha=.8, zorder=3)
        ax.text(i, 1.02, f"p = {ps[i]:.2f}", ha="center", transform=ax.get_xaxis_transform())
    ax.axhline(0, color="#666", lw=.6)
    for c, lab in [(C_WARM, f"Warm (n = {warm.sum()})"), (C_COOL, f"Cool (n = {(~warm).sum()})")]:
        ax.plot([], [], color=c, lw=5, alpha=.5, label=lab)
    ax.set(xticks=range(3), xticklabels=["Annual", "Jan–Jun", "Jul–Dec"],
           ylabel=f"Discharge anomaly ({U})")
    top_legend(fig, ax, 2); save(fig, "c12_warm_cool_boxplot")

    T = pd.read_csv(need("seasonal", "seasonal_amo.csv"))                 # seasonal AMO experiment
    F = pd.read_csv(need("seasonal", "forcing_test.csv"), index_col=0)
    T = T[T.role != "baseline"]
    lab = [(f"$\\tau$ = {m.split('= ')[1]} months" if r == "AMO" else f"Control: {m.lower()}")
           + (" *" if b == "*" else "") for m, r, b in zip(T.model, T.role, T.best_AMO)]
    fig, ax = new(3.5, 2, 1)
    forest(ax[0], T.change.values, T.lo.values, T.hi.values, lab,
           [C_AMO if r == "AMO" else core.C_TREND for r in T.role])
    ax[0].set(xlabel=f"Validation RMSE change ({U}), 95 % CI", title="(a)")
    forest(ax[1], F.Pearson_r.values, F.CI_low.values, F.CI_high.values,
           ["Rainfall, Jul–Oct", "Rainfall, annual", "PET, Jul–Oct", "Observed $Q$, Jul–Dec",
            "Baseline $Q$, Jul–Dec", "Residual, Jul–Dec"], [C_OBS] * 6)
    ax[1].set(xlim=(-1, 1), xlabel="Pearson r with the AMO index (95 % CI)", title="(b)")
    save(fig, "c14_seasonal_amo")
    print(f"\nDone: 13 single-column figures in {OUT}")


if __name__ == "__main__":
    main()
