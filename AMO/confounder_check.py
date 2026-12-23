"""
Does the correlation with the AMO survive after controlling for confounders?
(run amo_three_tank_v4.py first)

Partial correlation: the confounder(s) are removed from both variables by linear
regression, and the residuals are correlated.
    time : linear trend (deforestation, warming, drift in the rainfall product, ...)
    ENSO : yearly mean Nino 3.4 anomaly
p-values use the effective sample size for autocorrelation, minus one degree of
freedom per confounder.   Usage: python confounder_check.py [DATA_DIR] [V3_OUT_DIR]
"""
import io
import os
import numpy as np
import pandas as pd
from scipy import stats
import amo_three_tank_v4 as core


def partial(x, y, Z):
    if Z.shape[1]:
        A = np.column_stack([np.ones(len(x)), Z])
        x, y = [v - A @ np.linalg.lstsq(A, v, rcond=None)[0] for v in (x, y)]
    n, k, r = len(x), Z.shape[1], np.corrcoef(x, y)[0, 1]
    q = np.corrcoef(x[:-1], x[1:])[0, 1] * np.corrcoef(y[:-1], y[1:])[0, 1]
    ne = np.clip(n * (1 - q) / (1 + q), 5 + k, n)
    t = r * np.sqrt((ne - 2 - k) / (1 - r ** 2))
    h = 1.96 / np.sqrt(ne - 3 - k)
    return r, np.tanh(np.arctanh(r) - h), np.tanh(np.arctanh(r) + h), 2 * stats.t.sf(abs(t), ne - 2 - k)


def main():
    df, to = core.load_data()
    s = pd.read_csv(os.path.join(core.OUT_DIR, "simulation.csv"), index_col=0, parse_dates=True)
    m = np.asarray((df.index >= core.SCORE_START) & df.Q.notna())
    yr = lambda v, mo: v[m & df.index.month.isin(mo)].groupby(lambda i: i.year).mean()
    a = np.loadtxt(io.StringIO(core.NINO34))
    nino = pd.Series(a[:, 1:].mean(1), a[:, 0].astype(int))
    amo, year = yr(df.AMO_raw, range(1, 13)), None
    Y = {"Rainfall, annual": yr(df.P, range(1, 13)), "Rainfall, Jul-Oct": yr(df.P, [7, 8, 9, 10]),
         "Observed Q, Jul-Dec": yr(df.Q * to, core.DRY_MONTHS),
         "Baseline Q, Jul-Dec": yr(s["Group Baseline"], core.DRY_MONTHS)}
    C = pd.DataFrame({"time": amo.index.astype(float), "ENSO": nino.reindex(amo.index)}, index=amo.index)
    print(f"\nAre these confounders? Correlation with the AMO, {amo.index[0]}-{amo.index[-1]}: "
          + ", ".join(f"{c} r = {np.corrcoef(amo, C[c])[0, 1]:+.2f}" for c in C))
    rows = []
    for name, y in Y.items():
        i = y.index
        for lab, c in [("nothing", []), ("time", ["time"]), ("ENSO", ["ENSO"]), ("time + ENSO", ["time", "ENSO"])]:
            rows.append([name, lab, *partial(amo[i].values, y.values, C.loc[i, c].values)])
    T = pd.DataFrame(rows, columns=["variable", "controlled for", "r", "CI_low", "CI_high", "p"])
    print("\nPartial correlation with the AMO index\n" + T.round(3).to_string(index=False))
    T.to_csv(os.path.join(core.OUT_DIR, "partial_correlations.csv"), index=False)


if __name__ == "__main__":
    main()
