"""
Three-tank model of the Amazon at Obidos (17050001), version 4.
Uses Jasmine's neutral baseline exactly (06_ode_three_reservoir.ipynb), then adds the AMO
on top of it with all eight baseline parameters held fixed.

Group baseline (Jasmine's code)
    data         : daily_dataset_1980_2023.csv (ERA5-Land P, GLEAM PET and AET, Q_mm,
                   neutral_loose), used up to 2020-12-30, spin-up 1980-1981
    scored days  : neutral_loose days with observed Q; first 70 % training, last 30 % validation
    initial state: S1 = 0.5 S1max, S2 = 0.5 Q0 / k2, S3 = (Q0 / k3)^(1/alpha)
    discharge    : Q(t) = k3 S3^alpha at the start of day t, RK4 with dt = 1 day
    objective    : (1 - NSE) + 0.5 |mean Ea / mean GLEAM AET - 1|, both on training days
    parameters   : the ten seeds in tank_params_seeds.csv (not calibrated again)

Models, for every seed
    Baseline : Jasmine's 8 parameters
    AMO      : the SAME 8 parameters, only beta_P and beta_E calibrated
    Trend    : as AMO, but A(t) replaced by a straight line in time (control test:
               if a line does as well as the AMO, the AMO is not identified)
Settings
    Group      : Jasmine's parameters, alpha in [0.5, 2.0]
    Free alpha : calibrated here with Jasmine's bounds and optimiser, alpha in [0.2, 2.0]

Usage:  python amo_three_tank_v4.py [DATA_DIR] [OUT_DIR] [--quick] [--reuse]
DATA_DIR must hold daily_dataset_1980_2023.csv, tank_params_seeds.csv and csu_amo.csv.
"""

import io
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange
from scipy.optimize import differential_evolution
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = [a for a in sys.argv[1:] if a.startswith("--")]
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
QUICK, REUSE = "--quick" in FLAGS, "--reuse" in FLAGS
DATA_DIR = ARGS[0] if len(ARGS) > 0 else HERE
OUT_DIR = ARGS[1] if len(ARGS) > 1 else os.path.join(
    HERE, "out_amo_v4_quick" if QUICK else "out_amo_v4")

SIM_START, SIM_END, SCORE_START = "1980-01-01", "2020-12-30", "1982-01-01"
TRAIN_FRAC, LP, AMO_SMOOTH_MONTHS = 0.70, 0.7, 12
W_ET = 0.5                                   # weight of the ET penalty (Jasmine: w_E = 0.5)
DRY_MONTHS = (7, 8, 9, 10, 11, 12)
N_SEEDS, DE_ITER, DE_ITER_BETA, N_BOOT = 10, 80, 40, 2000
if QUICK:
    N_SEEDS, DE_ITER, DE_ITER_BETA, N_BOOT = 2, 5, 5, 200

PARAMS = ["f_P", "S1max", "k1", "b", "phi", "k2", "k3", "alpha"]
BOUNDS = [(0.7, 1.3), (100., 1500.), (1e-3, 0.1), (1.0, 6.0), (0.0, 1.0),
          (1e-3, 0.2), (1e-3, 0.5), (0.5, 2.0)]   # Jasmine's bounds
ALPHA_MIN = {"Group": 0.5, "Free alpha": 0.2}
SETTINGS, MODELS = list(ALPHA_MIN), ["Baseline", "AMO", "Trend"]
DATASET, GROUP_PARAMS = "daily_dataset_1980_2023.csv", "tank_params_seeds.csv"

C_OBS, C_BASE, C_AMO, C_TREND = "#1f2a3a", "#b5763a", "#1f76a6", "#8a8f98"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ececec",
                     "legend.frameon": False, "font.size": 10})

# Nino 3.4 anomaly (degC, base 1981-2010, ERSST), NOAA PSL, nina34.anom.data
NINO34 = """
1979 -0.03 0.02 0.10 0.10 -0.07 -0.01 -0.25 -0.14 0.38 0.12 0.36 0.56
1980 0.53 0.30 0.04 0.06 0.10 0.36 -0.01 -0.46 -0.38 -0.32 -0.05 0.16
1981 -0.54 -0.57 -0.24 -0.63 -0.30 -0.33 -0.60 -0.38 -0.22 -0.16 -0.50 -0.19
1982 0.13 -0.17 -0.01 0.17 0.50 0.86 0.40 0.61 1.43 1.81 1.83 2.17
1983 2.22 1.96 1.46 0.93 0.93 0.56 -0.06 -0.22 -0.42 -1.18 -1.09 -0.90
1984 -0.82 -0.25 -0.57 -0.55 -0.67 -0.84 -0.49 -0.31 -0.40 -0.77 -1.09 -1.29
1985 -0.95 -0.88 -0.85 -1.03 -0.89 -0.86 -0.50 -0.45 -0.56 -0.43 -0.33 -0.35
1986 -0.63 -0.43 -0.33 -0.28 -0.27 -0.13 0.06 0.35 0.54 0.61 1.09 1.15
1987 1.09 1.05 0.99 0.71 0.76 0.96 1.19 1.30 1.47 1.29 1.12 0.88
1988 0.72 0.04 0.08 -0.50 -1.28 -1.60 -1.45 -1.31 -1.09 -1.81 -2.08 -1.87
1989 -1.90 -1.38 -1.10 -1.07 -0.73 -0.43 -0.45 -0.69 -0.36 -0.34 -0.40 0.06
1990 -0.08 0.32 0.06 0.23 0.16 -0.06 0.23 0.15 0.15 0.22 0.10 0.28
1991 0.51 0.29 0.15 0.34 0.42 0.70 0.81 0.81 0.45 0.99 1.24 1.56
1992 1.72 1.54 1.38 1.38 1.16 0.69 0.35 0.02 -0.08 -0.29 -0.09 -0.08
1993 0.27 0.41 0.40 0.77 1.06 0.44 0.22 0.19 0.29 0.24 0.28 0.32
1994 0.20 -0.10 0.07 0.25 0.23 0.28 0.21 0.42 0.31 0.78 1.09 1.18
1995 0.89 0.80 0.43 0.23 -0.06 -0.10 -0.15 -0.64 -0.81 -0.87 -1.03 -0.99
1996 -0.82 -0.73 -0.55 -0.27 -0.23 -0.23 -0.24 -0.17 -0.38 -0.33 -0.27 -0.55
1997 -0.42 -0.24 -0.11 0.26 0.75 1.13 1.52 1.80 2.06 2.26 2.42 2.36
1998 2.33 1.98 1.43 0.79 0.88 -0.45 -0.65 -0.79 -1.04 -1.21 -1.10 -1.59
1999 -1.70 -1.22 -0.82 -0.72 -0.85 -0.79 -0.86 -1.04 -0.92 -1.02 -1.45 -1.57
2000 -1.55 -1.26 -0.97 -0.69 -0.75 -0.56 -0.53 -0.32 -0.32 -0.59 -0.69 -0.98
2001 -0.74 -0.70 -0.34 -0.29 -0.15 0.04 0.09 -0.03 -0.22 0.02 -0.27 -0.40
2002 -0.13 0.04 0.13 0.13 0.27 0.66 0.63 0.66 0.86 1.05 1.38 1.47
2003 0.56 0.62 0.43 0.06 -0.44 0.02 0.23 0.28 0.15 0.49 0.35 0.37
2004 0.33 0.27 0.04 0.21 0.11 0.20 0.57 0.65 0.66 0.67 0.79 0.79
2005 0.69 0.33 0.47 0.35 0.35 0.27 -0.13 -0.02 -0.03 -0.03 -0.45 -0.90
2006 -0.83 -0.67 -0.73 -0.20 -0.02 0.13 0.18 0.44 0.61 0.74 1.02 1.18
2007 0.69 0.15 -0.09 -0.10 -0.36 -0.09 -0.34 -0.66 -1.07 -1.26 -1.56 -1.61
2008 -1.75 -1.76 -1.16 -0.88 -0.69 -0.49 -0.03 -0.10 -0.24 -0.23 -0.36 -0.83
2009 -0.94 -0.73 -0.66 -0.20 0.21 0.56 0.70 0.60 0.61 0.93 1.47 1.80
2010 1.46 1.31 1.02 0.61 -0.10 -0.51 -0.91 -1.15 -1.43 -1.55 -1.41 -1.48
2011 -1.46 -1.10 -0.84 -0.65 -0.46 -0.17 -0.10 -0.57 -0.69 -0.97 -1.05 -0.95
2012 -0.82 -0.58 -0.48 -0.29 -0.17 0.15 0.39 0.57 0.36 0.23 0.35 -0.10
2013 -0.40 -0.48 -0.18 -0.07 -0.27 -0.37 -0.24 -0.47 -0.17 -0.24 0.10 -0.14
2014 -0.36 -0.45 -0.03 0.39 0.49 0.37 0.05 0.04 0.28 0.46 0.89 0.83
2015 0.59 0.53 0.61 1.00 1.06 1.27 1.52 1.79 2.04 2.30 2.61 2.54
2016 2.55 2.17 1.70 1.17 0.55 0.21 -0.22 -0.30 -0.34 -0.56 -0.53 -0.31
2017 -0.35 0.19 0.19 0.40 0.46 0.41 0.34 -0.06 -0.33 -0.23 -0.65 -0.86
2018 -0.84 -0.68 -0.71 -0.28 0.03 0.25 0.40 0.23 0.42 0.98 1.15 1.08
2019 0.85 0.80 0.95 0.82 0.79 0.72 0.52 0.18 0.06 0.75 0.81 0.67
2020 0.71 0.51 0.56 0.61 -0.06 -0.22 0.03 -0.42 -0.76 -1.08 -1.06 -1.10
2021 -1.08 -1.03 -0.67 -0.56 -0.36 -0.07 -0.24 -0.46 -0.55 -0.84 -0.80 -1.00
2022 -0.76 -0.76 -0.75 -0.84 -0.89 -0.56 -0.47 -0.79 -0.93 -0.83 -0.82 -0.72
2023 -0.65 -0.52 -0.04 0.18 0.52 0.89 1.07 1.31 1.53 1.72 2.09 1.99
"""



# input data

def find_file(name):
    for f in sorted(os.listdir(DATA_DIR)):
        if f.endswith(name):
            return os.path.join(DATA_DIR, f)
    raise FileNotFoundError(f"{name} not found in {DATA_DIR}")


def read_dataset():
    d = pd.read_csv(find_file(DATASET), index_col=0, parse_dates=True)
    return d


def observed_m3s():
    """Full observed discharge record 1980-2023 in m3/s (for the AMO figures)."""
    return read_dataset()["streamflow_m3s"]


def initial_state(p, Q0):
    """Jasmine's initial storages."""
    return 0.5 * p[1], 0.5 * Q0 / p[5], (Q0 / p[6]) ** (1 / p[7])


def load_data():
    d = read_dataset()
    df = pd.DataFrame(index=pd.date_range(SIM_START, SIM_END, freq="D"))
    df["Q"] = d["Q_mm"]
    df["P"] = d["p_era5land"]
    df["PET"] = d["pet_gleam"]
    df["AET"] = d["aet_gleam"]
    if df[["P", "PET", "AET"]].isna().any().any():
        sys.exit("missing P, PET or AET values before " + SIM_END)

    amo = pd.read_csv(find_file("csu_amo.csv"), skipinitialspace=True)
    amo = amo.melt(id_vars="Year", var_name="Mon", value_name="AMO")
    amo.index = pd.to_datetime(amo["Year"].astype(int).astype(str) + "-" + amo["Mon"],
                               format="%Y-%b")
    amo = pd.to_numeric(amo["AMO"], errors="coerce").sort_index().dropna()
    month = df.index.to_period("M").to_timestamp()
    df["AMO"] = amo.rolling(AMO_SMOOTH_MONTHS).mean().reindex(month).bfill().values
    df["AMO_raw"] = amo.reindex(month).values

    df["neutral"] = d["neutral_loose"].reindex(df.index).astype(bool).values
    ok = df.Q.notna() & (df.index >= SCORE_START)
    days = df.index[df.neutral & ok]
    split = days[int(TRAIN_FRAC * len(days))]          # Jasmine: cal <= idx[int(0.7 n)]
    df["train"] = (df.index >= SCORE_START) & (df.index <= split)
    df["val"] = df.index > split
    df["span"] = df.train & df.neutral & df.Q.notna()  # days of the ET constraint
    print(f"Neutral days {SCORE_START[:4]}-{SIM_END[:4]} with observed Q: {len(days)} "
          f"(training {int((df.train & df.neutral & ok).sum())}, validation "
          f"{int((df.val & df.neutral & ok).sum())}), training ends {split:%Y-%m-%d}")
    tt = (df.index - pd.Timestamp(SCORE_START)).days / (split - pd.Timestamp(SCORE_START)).days
    df["Trend"] = 2 * tt - 1                  # -1 at the start, +1 at the end of training
    area = float((d["streamflow_m3s"] * 86.4 / d["Q_mm"]).median())
    return df, area * 1e6 / 1000 / 86400



# Jasmine's RK4 model (dt = 1 day); 8 baseline parameters and 2 AMO coefficients

@njit
def rhs(S1, S2, S3, P, PET, A, p):
    S1, S2, S3 = max(S1, 0.0), max(S2, 0.0), max(S3, 1e-9)
    Ea = PET * max(1 + p[9] * A, 0.0) * min(S1 / (LP * p[1]), 1.0)
    D = p[2] * p[1] * (S1 / p[1]) ** p[3]
    Q = p[6] * S3 ** p[7]
    dS1 = p[0] * P * max(1 + p[8] * A, 0.0) - Ea - D
    return dS1, (1 - p[4]) * D - p[5] * S2, p[4] * D + p[5] * S2 - Q, Q, Ea


@njit
def run_one(P, PET, A, p, Q0, Qout, Eout):
    S1, S2, S3 = 0.5 * p[1], 0.5 * Q0 / p[5], (Q0 / p[6]) ** (1 / p[7])
    for t in range(len(P)):
        a = rhs(S1, S2, S3, P[t], PET[t], A[t], p)
        b = rhs(S1 + a[0] / 2, S2 + a[1] / 2, S3 + a[2] / 2, P[t], PET[t], A[t], p)
        c = rhs(S1 + b[0] / 2, S2 + b[1] / 2, S3 + b[2] / 2, P[t], PET[t], A[t], p)
        d = rhs(S1 + c[0], S2 + c[1], S3 + c[2], P[t], PET[t], A[t], p)
        Qout[t], Eout[t] = a[3], a[4]            # Q and Ea at the start of the day
        S1 = max(S1 + (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6, 1e-6)
        S2 = max(S2 + (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6, 1e-6)
        S3 = max(S3 + (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6, 1e-6)


@njit(parallel=True)
def objective(P, PET, A, X, Q0, Qobs, score, span, aet_mean, w_et):
    """J = (1 - NSE on scored days) + w_et * |mean Ea / GLEAM ET - 1| for each column."""
    J, n = np.empty(X.shape[1]), len(P)
    m = Qobs[score].mean()
    sst = ((Qobs[score] - m) ** 2).sum()
    for j in prange(X.shape[1]):
        Q, E = np.empty(n), np.empty(n)
        run_one(P, PET, A, X[:, j].copy(), Q0, Q, E)
        sse = e = 0.0
        for t in range(n):
            if score[t]:
                sse += (Q[t] - Qobs[t]) ** 2
            if span[t]:
                e += E[t]
        J[j] = sse / sst + w_et * abs(e / span.sum() / aet_mean - 1)
        if not np.isfinite(J[j]):
            J[j] = 1e6
    return J


def simulate(df, p, driver):
    Q, E = np.empty(len(df)), np.empty(len(df))
    run_one(df.P.values, df.PET.values, df[driver].values, np.asarray(p, float),
            df.Q.dropna().iloc[0], Q, E)
    return Q, E



# calibration

def minimise(df, build, bounds, driver, seed, iters, x0=None):
    """build(X) turns the search variables (nvar, npop) into (10, npop) parameters."""
    cal = df[df.index <= df.index[df.train][-1]]
    score = (cal.train & cal.neutral & cal.Q.notna()).values
    args = (cal.P.values, cal.PET.values, cal[driver].values)
    rest = (cal.Q.dropna().iloc[0], cal.Q.values, score, cal.span.values,
            cal.AET[cal.span].mean(), W_ET)

    def obj(x):
        J = objective(*args, build(x if x.ndim > 1 else x[:, None]), *rest)
        return J if x.ndim > 1 else J[0]

    r = differential_evolution(obj, bounds, strategy="currenttobest1bin", popsize=15,
                               recombination=0.9, maxiter=iters, seed=seed, tol=1e-6,
                               vectorized=True, updating="deferred", polish=False, x0=x0)
    return r.x, float(r.fun)


def fit_baseline(df, setting, seed):
    """Jasmine's calibration: linear bounds, best1bin, popsize 12, 80 iterations."""
    cal = df[df.index <= df.index[df.train][-1]]
    score = (cal.train & cal.neutral & cal.Q.notna()).values
    args = (cal.P.values, cal.PET.values, cal.AMO.values)
    rest = (cal.Q.dropna().iloc[0], cal.Q.values, score, cal.span.values,
            cal.AET[cal.span].mean(), W_ET)
    bounds = list(BOUNDS)
    bounds[7] = (ALPHA_MIN[setting], BOUNDS[7][1])
    obj = lambda x: objective(*args, np.r_[x, 0.0, 0.0][:, None], *rest)[0]
    r = differential_evolution(obj, bounds, seed=seed, maxiter=DE_ITER, popsize=12,
                               tol=1e-6, polish=False)
    return r.x, float(r.fun)


def fit_beta(df, theta, driver, seed):
    def build(x):
        X = np.empty((10, x.shape[1])); X[:8] = theta[:, None]; X[8:] = x
        return X
    return minimise(df, build, [(-0.3, 0.3)] * 2, driver, seed, DE_ITER_BETA, x0=[0.0, 0.0])


def calibrate_all(df):
    rows, given = [], find_file(GROUP_PARAMS)
    for setting in SETTINGS:
        fixed = None
        if setting == "Group":
            fixed = pd.read_csv(given).rename(columns={"fP": "f_P"})[PARAMS].values.astype(float)
            print(f"Group baseline: {len(fixed)} parameter sets read from {given}")
        for seed in range(1, (len(fixed) if fixed is not None else N_SEEDS) + 1):
            t = time.time()
            th, J = (fixed[seed - 1], np.nan) if fixed is not None else \
                fit_baseline(df, setting, seed)
            rows.append([setting, "Baseline", seed, J, *th, 0.0, 0.0])
            for m in ["AMO", "Trend"]:
                b, Jm = fit_beta(df, th, m, seed)
                rows.append([setting, m, seed, Jm, *th, *b])
            print(f"  {setting:10s} seed {seed:2d}  J = {J:.4f}  AMO {rows[-2][3]:.4f}  "
                  f"Trend {rows[-1][3]:.4f}  alpha = {th[7]:.3f}  ({time.time() - t:.0f} s)",
                  flush=True)
    return pd.DataFrame(rows, columns=["setting", "model", "seed", "J", *PARAMS,
                                       "beta_P", "beta_E"])



# model evaluation

def scores(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return {"NSE": 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum(),
            "KGE": 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2
                               + (s.mean() / o.mean() - 1) ** 2),
            "RMSE": np.sqrt(((s - o) ** 2).mean()), "bias_%": 100 * (s - o).mean() / o.mean()}


def boot_rmse_diff(o, a, b, rng):
    """RMSE(b) - RMSE(a), 95 % CI from resampling whole calendar years."""
    g = pd.DataFrame({"a": (a - o) ** 2, "b": (b - o) ** 2, "n": 1.0}).dropna()
    g = g.groupby(g.index.year).sum().values
    s = g[rng.integers(0, len(g), (N_BOOT, len(g)))].sum(1)
    f = lambda x: np.sqrt(x[..., 1] / x[..., 2]) - np.sqrt(x[..., 0] / x[..., 2])
    return f(g.sum(0)), *np.percentile(f(s), [2.5, 97.5])


def seasonal_derivatives(q):
    """Mean seasonal cycle and its 1st / 2nd time derivatives (per day, per day^2).
    Differentiating raw daily data only amplifies noise, so: average over years,
    then use a Savitzky-Golay filter (local cubic fit, 61 days, periodic)."""
    q = q.dropna()
    n = q.groupby(q.index.year).transform("count")
    q = q[n >= 350]            # complete years only: a gap would create a false kink
    q = q[~((q.index.month == 2) & (q.index.day == 29))]
    doy = pd.to_datetime("2001-" + q.index.strftime("%m-%d")).dayofyear
    c = q.groupby(doy).mean().reindex(range(1, 366)).interpolate(limit_direction="both").values
    return [savgol_filter(c, 61, 3, deriv=k, mode="wrap") for k in (0, 1, 2)]




# figures

def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, "figures", f"{name}.{ext}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)


def fig_seasonal(df, sims, labs):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    x = np.arange(1, 13)
    for a, per in zip(ax, ["train", "val"]):
        a.axvspan(6.5, 12.5, color="#f2f2f2", zorder=0)
        ok = df[per] & df.neutral & df.Q.notna()
        mean = lambda s: s[ok].groupby(s[ok].index.month).mean().reindex(x) / 1e3
        a.plot(x, mean(sims["Observed"]), color=C_OBS, marker="o", ms=4, lw=1.8, label="Observed")
        for key, c, ls, lab in [(("Group", "Baseline"), C_BASE, "--", "Group baseline"),
                                (("Group", "AMO"), C_AMO, "-", "Group baseline + AMO"),
                                (("Free alpha", "Baseline"), "#6a9a3a", "-.", "Free alpha")]:
            a.plot(x, mean(sims[key]), color=c, ls=ls, lw=1.8, label=lab)
        a.set(title=labs[per] + ", neutral days", xticks=x,
              xticklabels=[m[0] for m in MONTHS], xlabel="Month")
    ax[0].set_ylabel("Mean discharge (10$^3$ m$^3$/s)")
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.02))
    save(fig, "amo_seasonal")


def fig_curvature(df, sims, labs):
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 7.2), sharex=True)
    ok = df.val & df.Q.notna()
    for key, c, ls, lab in [("Observed", C_OBS, "-", "Observed"),
                            (("Group", "Baseline"), C_BASE, "--", "Group baseline"),
                            (("Free alpha", "Baseline"), "#6a9a3a", "-", "Free alpha")]:
        d = seasonal_derivatives(sims[key][ok] / 1e3)
        for a, y, k in zip(ax, d, [1, 30, 900]):
            a.plot(np.arange(1, 366), y * k, color=c, ls=ls, lw=1.7, label=lab)
    for a in ax:
        a.axvspan(182, 365, color="#f2f2f2", zorder=0)
    for a in ax[1:]:
        a.axhline(0, color="#666", lw=0.8)
    ax[0].set(ylabel="$Q$\n(10$^3$ m$^3$/s)",
              title=f"Mean seasonal cycle and its derivatives ({labs['val']}, all days)")
    ax[1].set_ylabel("d$Q$/d$t$\n(per month)")
    ax[2].set_ylabel("d$^2Q$/d$t^2$\n(per month$^2$)")
    ax[0].legend(loc="lower center", ncol=3, fontsize=9)
    ax[2].set(xticks=np.cumsum([1, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]),
              xticklabels=MONTHS, xlim=(1, 365))
    save(fig, "amo_curvature")


def fig_residual(df, sims, split):
    """Yearly residual on all observed days, with the AMO index underneath."""
    ok = df.Q.notna() & (df.index >= SCORE_START)
    ann = lambda s: s[ok].groupby(s[ok].index.year).mean()
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.8), sharex=True,
                           gridspec_kw={"height_ratios": [1.6, 1]})
    idx = ann(df.AMO_raw)
    for a in ax:
        a.axvspan(split.year + split.dayofyear / 366 - 0.5, idx.index[-1] + 0.5,
                  color="#f2f2f2", zorder=0)
        a.axhline(0, color="#666", lw=0.8)
    for k, (m, c) in enumerate(zip(MODELS, [C_BASE, C_AMO, C_TREND])):
        ax[0].bar(idx.index + (k - 1) * 0.28,
                  ann(sims[("Group", m)] - sims["Observed"]) / 1e3, 0.26, color=c, label=m)
    ax[0].set_ylabel("Residual, sim \u2212 obs\n(10$^3$ m$^3$/s)")
    ax[0].legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=9)
    ax[1].bar(idx.index, idx, 0.8, color=np.where(idx >= 0, "#c0392b", "#2c6fb0"))
    ax[1].set(ylabel="AMO index", xlabel="Year (validation shaded)")
    save(fig, "amo_residual")
    e = ann(sims[("Group", "Baseline")] - sims["Observed"])
    return np.corrcoef(e, idx)[0, 1], np.corrcoef(e, idx.index)[0, 1]





def main():
    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    print(f"Running {os.path.abspath(__file__)}"
          + (" | QUICK TEST: numbers are not usable" if QUICK else ""))
    df, to_m3s = load_data()
    split = df.index[df.train][-1]
    labs = {"train": f"Training 1982\u2013{split.year}",
            "val": f"Validation {split.year}\u2013{SIM_END[:4]}"}
    pfile = os.path.join(OUT_DIR, "parameters.csv")
    if REUSE and os.path.exists(pfile):
        par = pd.read_csv(pfile); print("Using saved parameters")
    else:
        par = calibrate_all(df); par.to_csv(pfile, index=False)

    # evaluate every seed
    obs, rows = df.Q * to_m3s, []
    masks = {"neutral": df.neutral, "neutral Jul-Dec": df.neutral & df.index.month.isin(DRY_MONTHS),
             "all days": pd.Series(True, df.index)}
    for p in par.itertuples(index=False):
        Q, E = simulate(df, p[4:], "Trend" if p.model == "Trend" else "AMO")
        for per in ["train", "val"]:
            for days, mk in masks.items():
                ok = (df[per] & mk & df.Q.notna()).values
                rows.append({"setting": p.setting, "model": p.model, "seed": p.seed,
                             "period": per, "days": days, "ET ratio": E[df.span].mean()
                             / df.AET[df.span].mean(), **scores(obs.values[ok], Q[ok] * to_m3s)})
    skill = pd.DataFrame(rows)
    skill.to_csv(os.path.join(OUT_DIR, "skill_all_seeds.csv"), index=False)

    # check against Jasmine's calibration scores
    jas = pd.read_csv(find_file(GROUP_PARAMS)).set_index("seed")
    b = skill[(skill.setting == "Group") & (skill.model == "Baseline") & (skill.days == "neutral")]
    mine = pd.DataFrame({"NSE_cal": b[b.period == "train"].set_index("seed").NSE,
                         "KGE_cal": b[b.period == "train"].set_index("seed").KGE,
                         "NSE_val": b[b.period == "val"].set_index("seed").NSE,
                         "KGE_val": b[b.period == "val"].set_index("seed").KGE,
                         "E_ratio": b[b.period == "train"].set_index("seed")["ET ratio"]})
    diff = (mine - jas[mine.columns].reindex(mine.index)).abs().max()
    print("\nReproduction of Jasmine's tank_params_seeds.csv, max |difference| over seeds:")
    print("  " + "  ".join(f"{k} {v:.1e}" for k, v in diff.items()))
    print("  identical" if diff.max() < 1e-6 else "  NOT identical: check the data file and settings")

    print("\nMedian over seeds (RMSE in m3/s)")
    med = skill.groupby(["period", "days", "setting", "model"], sort=False)[
        ["NSE", "KGE", "RMSE", "bias_%"]].median().round({"NSE": 3, "KGE": 3, "RMSE": 0, "bias_%": 2})
    med.to_csv(os.path.join(OUT_DIR, "skill_median.csv"))
    print(med.to_string())

    print("\nAMO and trend coefficients over seeds (min, median, max)")
    for s in SETTINGS:
        for m in ["AMO", "Trend"]:
            q = par[(par.setting == s) & (par.model == m)][["beta_P", "beta_E"]].quantile([0, .5, 1])
            print(f"  {s:10s} {m:6s} beta_P {np.round(q.beta_P.values, 3)}   "
                  f"beta_E {np.round(q.beta_E.values, 3)}")

    # simulate the seed with the lowest baseline training error
    sims = {"Observed": obs}
    for s in SETTINGS:
        tr = skill[(skill.setting == s) & (skill.model == "Baseline") & (skill.period == "train")
                   & (skill.days == "neutral")]
        seed = tr.loc[tr.NSE.idxmax(), "seed"]
        for p in par[(par.setting == s) & (par.seed == seed)].itertuples(index=False):
            Q, _ = simulate(df, p[4:], "Trend" if p.model == "Trend" else "AMO")
            sims[(s, p.model)] = pd.Series(Q * to_m3s, df.index)
    pd.DataFrame({k if isinstance(k, str) else " ".join(k): v for k, v in sims.items()}).to_csv(
        os.path.join(OUT_DIR, "simulation.csv"), index_label="date")

    ok = df.val & df.neutral & df.Q.notna()
    print("\nMean error by month, validation, neutral days (m3/s, negative = underestimated)")
    e = pd.DataFrame({"Group": sims[("Group", "Baseline")], "Group + AMO": sims[("Group", "AMO")],
                      "Free alpha": sims[("Free alpha", "Baseline")]})[ok].sub(obs[ok], axis=0)
    e = e.groupby(e.index.month).mean().round(0)
    e.index = [MONTHS[i - 1] for i in e.index]
    e.to_csv(os.path.join(OUT_DIR, "monthly_error.csv"), index_label="month")
    print(e.to_string())

    rng, dry = np.random.default_rng(0), df.index.month.isin(DRY_MONTHS)
    print("\nValidation RMSE change (m3/s), 95 % CI, negative = improvement, best seed")
    for lab, mk, a, c in [
            ("AMO - Baseline, neutral days", ok, ("Group", "Baseline"), ("Group", "AMO")),
            ("AMO - Baseline, all days", df.val, ("Group", "Baseline"), ("Group", "AMO")),
            ("AMO - Trend, neutral days", ok, ("Group", "Trend"), ("Group", "AMO")),
            ("Free alpha - Group, neutral Jul-Dec", ok & dry, ("Group", "Baseline"),
             ("Free alpha", "Baseline"))]:
        d, lo, hi = boot_rmse_diff(obs[mk], sims[a][mk], sims[c][mk], rng)
        v = "improved" if hi < 0 else "worse" if lo > 0 else "no clear change"
        print(f"  {lab:37s}{d:+7.0f}  [{lo:+.0f}, {hi:+.0f}]  {v}")

    fig_seasonal(df, sims, labs)
    fig_curvature(df, sims, labs)
    r_amo, r_t = fig_residual(df, sims, split)
    print(f"\nYearly baseline residual: corr with AMO = {r_amo:+.2f}, corr with time = {r_t:+.2f}")
    print(f"\nDone. Results: {OUT_DIR}")


if __name__ == "__main__":
    main()
