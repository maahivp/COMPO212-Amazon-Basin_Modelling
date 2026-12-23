"""
Numerical checks of the RK4 solver for the calibrated group baseline
(run amo_three_tank_v4.py first).
  1. time-step convergence: dt = 1, 1/2, 1/4 day against dt = 1/16 day
  2. water balance: inflow - outflow - change of storage over the whole record
  3. effect of the initial storages: start with all storages halved / doubled
Usage: python rk4_check.py [DATA_DIR] [V3_OUT_DIR]
"""
import os
import numpy as np
import pandas as pd
from numba import njit
import amo_three_tank_v4 as core


@njit
def integrate(P, PET, p, S0, n):
    """n RK4 steps per day; returns Q at the end of each day and the total Ea and Q."""
    h, S1, S2, S3 = 1.0 / n, S0[0], S0[1], S0[2]
    out, E, V, peak = np.empty(len(P)), 0.0, 0.0, 0.0
    for t in range(len(P)):
        for _ in range(n):
            a = core.rhs(S1, S2, S3, P[t], PET[t], 0.0, p)
            b = core.rhs(S1 + h * a[0] / 2, S2 + h * a[1] / 2, S3 + h * a[2] / 2, P[t], PET[t], 0.0, p)
            c = core.rhs(S1 + h * b[0] / 2, S2 + h * b[1] / 2, S3 + h * b[2] / 2, P[t], PET[t], 0.0, p)
            d = core.rhs(S1 + h * c[0], S2 + h * c[1], S3 + h * c[2], P[t], PET[t], 0.0, p)
            E += h * (a[4] + 2 * b[4] + 2 * c[4] + d[4]) / 6
            V += h * (a[3] + 2 * b[3] + 2 * c[3] + d[3]) / 6
            S1 = max(S1 + h * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6, 1e-6)
            S2 = max(S2 + h * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6, 1e-6)
            S3 = max(S3 + h * (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6, 1e-6)
        out[t] = p[6] * max(S3, 1e-9) ** p[7]
        x = max(S1, 0.0) / p[1]
        lam = max(PET[t] / (core.LP * p[1]) * (x < core.LP) + p[3] * p[2] * x ** (p[3] - 1),
                  p[5], p[7] * out[t] / max(S3, 1e-9))
        peak = max(peak, lam)
    return out, E, V, S1 + S2 + S3, peak


def main():
    df, to = core.load_data()
    par = pd.read_csv(os.path.join(core.OUT_DIR, "parameters.csv"))
    par = par[(par.setting == "Group") & (par.model == "Baseline")]
    P, PET, Q0 = df.P.values, df.PET.values, df.Q.dropna().iloc[0]
    late = np.asarray(df.index >= core.SCORE_START)
    rows = []
    for r in par.itertuples(index=False):
        p = np.r_[np.array(r[4:12], float), 0.0, 0.0]
        S0 = np.array(core.initial_state(p, Q0))
        ref = integrate(P, PET, p, S0, 16)[0]
        e = {n: np.abs(integrate(P, PET, p, S0, n)[0] - ref).max() for n in (1, 2, 4)}
        q, E, V, S, lam = integrate(P, PET, p, S0, 1)
        lo, hi = integrate(P, PET, p, S0 * .5, 1)[0], integrate(P, PET, p, S0 * 2, 1)[0]
        dev = np.maximum(np.abs(lo - q), np.abs(hi - q))
        big = np.flatnonzero(dev > 0.01 * df.Q.mean())          # days with initial-state effect above 1% of mean flow
        rows.append({"seed": r.seed, "S1max": p[1], "1/k2 (days)": 1 / p[5], "err dt=1": e[1], "err dt=1/2": e[2], "err dt=1/4": e[4],
                     "balance %": 100 * (p[0] * P.sum() - E - V - (S - S0.sum())) / (p[0] * P.sum()),
                     "max |lambda| dt": lam,
                     "init effect": dev[late].max(), "in validation": dev[df.val.values].max(),
                     "below 1% from": df.index[min(big[-1] + 1, len(df) - 1)].year if len(big) else 1980})
    T = pd.DataFrame(rows)
    print("\nerr = max |Q - Q(dt=1/16)| in mm/d; init effect = max |change in Q| after spin-up, mm/d")
    num = ["seed", "err dt=1", "err dt=1/2", "err dt=1/4", "balance %", "max |lambda| dt"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.2e}".format):
        print(T[num].to_string(index=False))
    print("\nInfluence of the initial storages (all three halved or doubled), max |change in Q| in mm/d:"
          "\n'init effect' from 1982 on, 'in validation' from 2009 on, and the year in which it"
          "\nstays below 1 % of the mean discharge")
    print(T[["seed", "S1max", "1/k2 (days)", "init effect", "in validation", "below 1% from"]]
          .round({"S1max": 0, "1/k2 (days)": 0, "init effect": 4, "in validation": 5}).to_string(index=False))
    m = df.Q.mean()
    print(f"\nWorst case over {len(T)} seeds, for the report:")
    print(f"  time-step error (dt = 1 d)      {T['err dt=1'].max():.2e} mm/d "
          f"= {100 * T['err dt=1'].max() / m:.1e} % of mean discharge = {T['err dt=1'].max() * to:.2g} m3/s")
    print(f"  water-balance residual          {T['balance %'].abs().max():.1e} % of rainfall")
    print(f"  largest |lambda| dt             {T['max |lambda| dt'].max():.2f} (stable below 2.78)")
    print(f"  effect of initial storages      {T['init effect'].max():.2e} mm/d after {core.SCORE_START[:4]}, {T['in validation'].max():.2e} mm/d in validation")


if __name__ == "__main__":
    main()
