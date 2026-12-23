from pathlib import Path
import io
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
figures = folder / "Figures"
figures.mkdir(exist_ok=True)

models = ["Seasonal", "ENSO", "Baseline", "ENSO_corrected"]
labels = ["Seasonal", "Seasonal + ENSO", "Historical baseline", "Historical + ENSO"]
colours = ["#AA3377", "#0072B2", "#D55E00", "#007F72"]
styles = ["--", "-", "-", "--"]
units = r"($10^3$ m$^3$/s)"

results = pd.read_csv(folder / "ENSO_Discharge_Results.csv", parse_dates=["date"])
val = results.loc[results["val"]].copy()
val["month"] = val["date"].dt.month
months = np.arange(1, 13)
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.fontsize": 9})

def save(fig, name):
    fig.tight_layout(rect=(0, 0.06, 1, 1) if name.startswith("13_") else None)
    fig.savefig(figures / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(name, "saved", flush=True)

def rmse(obs, sim):
    return np.sqrt(np.mean((obs - sim)**2))

# mean seasonal cycle from all validation days
mean_q = val.groupby("month")[["Observed_m3s"] +
                              [m + "_m3s" for m in models]].mean()
mean_q.to_csv(folder / "ENSO_Monthly_Mean_Discharge.csv")
fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.1), sharex=True, sharey=True)
for j, ax in enumerate(axes):
    ax.plot(months, mean_q["Observed_m3s"]/1000, color="black",
            marker="o", markersize=3, label="Observed discharge", zorder=4)
    for i in range(2*j, 2*j+2):
        ax.plot(months, mean_q[models[i] + "_m3s"]/1000,
                color=colours[i], linestyle=styles[i], linewidth=1.6,
                label=labels[i], zorder=3 if styles[i] == "--" else 2)
    ax.set_ylabel("Mean discharge " + units)
    ax.set_title(["(a) Seasonal-input experiment", "(b) Historical-input experiment (shared baseline)"][j], loc="left")
    ax.set_xticks(months, month_names)
    ax.legend(ncol=3, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.10))
    ax.grid(alpha=0.2)
axes[-1].set_xlabel("Calendar month (all validation days)")
save(fig, "11_Mean_Seasonal_Cycle.png")

# rmse of daily errors grouped by month
monthly_rmse = pd.DataFrame(index=months)
monthly_rmse.index.name = "Month"
for m in models:
    sq_error = (val[m + "_m3s"] - val["Observed_m3s"])**2
    monthly_rmse[m] = np.sqrt(sq_error.groupby(val["month"]).mean())
monthly_rmse.to_csv(folder / "ENSO_Monthly_RMSE.csv")
print("\nMonthly RMSE (m3/s):")
print(monthly_rmse.round(2).to_string())
fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.6), sharex=True, sharey=True)
for j, ax in enumerate(axes):
    a, b = models[2*j:2*j+2]
    lower = int((monthly_rmse[b] < monthly_rmse[a]).sum())
    print(f"{b} improves on {a} in {lower}/12 calendar months")
    for i in range(2*j, 2*j+2):
        ax.plot(months, monthly_rmse[models[i]]/1000,
                color=colours[i], linestyle=styles[i], marker=["o", "s"][i % 2],
                markersize=4, label=labels[i])
    ax.set_title(f"({'ab'[j]}) {['Seasonal inputs', 'Historical inputs'][j]}: "
                 f"{lower}/12 calendar months with lower RMSE", loc="left")
    ax.set_ylabel("RMSE " + units)
    ax.set_xticks(months, month_names)
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
axes[-1].set_xlabel("Calendar month (all validation days)")
save(fig, "12_Monthly_RMSE.png")

# sensitivity using celine's shared rk4 solver
# plot-only mode uses saved sensitivity results
if "--plot-only" in sys.argv:
    sensitivity = pd.read_csv(folder / "ENSO_Parameter_Sensitivity.csv")
else:
    import shared_baseline as bm

    df, factor = bm.load_data()
    params = pd.read_csv(folder / "tank_params_seeds.csv")
    best = params.loc[params["NSE_cal"].idxmax()]
    p = best[["fP", *bm.PARAMS[1:]]].to_numpy(dtype=float)
    P = df["P"].to_numpy(dtype=float)
    PET = df["PET"].to_numpy(dtype=float)
    saved = results.set_index("date").reindex(df.index)
    obs = saved["Observed_m3s"].to_numpy()
    mask = saved["val"].fillna(False).to_numpy(dtype=bool) & np.isfinite(obs)
    Q0 = df["Q"].dropna().iloc[0]

    def simulate(P, PET, parameters):
        q, e = np.empty(len(P)), np.empty(len(P))
        bm.simulate(P, PET, parameters, Q0, q, e)
        return q * factor

    def max_difference(q, column):
        return np.max(np.abs(q[mask] - saved[column].to_numpy()[mask]))

    base_q = simulate(P, PET, p)
    base_diff = max_difference(base_q, "Baseline_m3s")
    print(f"\nBaseline reproduced: seed {int(best['seed'])}, "
          f"maximum validation difference = {base_diff:.6g} m3/s")
    if not np.isfinite(base_diff) or base_diff > 0.1:
        raise SystemExit("Sensitivity stopped: saved baseline does not match. "
                         "Check final parameters and data before running sensitivity.")

    # reproduce the exponential enso correction
    # check against the saved discharge before sensitivity runs
    nino = np.loadtxt(io.StringIO(bm.NINO34))
    index = pd.Series(nino[:, 1:].ravel(), index=pd.date_range(
        f"{int(nino[0, 0])}-01-01", periods=nino[:, 1:].size, freq="MS"))
    correction = pd.read_csv(folder / "ENSO_Correction_Parameters.csv").iloc[0]
    lagged = index.shift(int(correction["Lag"])).reindex(df.index.to_period("M").to_timestamp()).to_numpy()
    if not np.all(np.isfinite(lagged)):
        raise SystemExit("Missing ENSO index values; check the original forcing code.")

    beta_p, beta_pet = float(correction["beta_P"]), float(correction["beta_PET"])

    def adjusted(P, PET, bp, be):
        return P*np.exp(bp*lagged), PET*np.exp(be*lagged)

    P_enso, PET_enso = adjusted(P, PET, beta_p, beta_pet)
    q_enso = simulate(P_enso, PET_enso, p)
    enso_diff = max_difference(q_enso, "ENSO_corrected_m3s")
    print(f"ENSO-corrected maximum validation difference = {enso_diff:.6g} m3/s")
    if not np.isfinite(enso_diff) or enso_diff > 0.1:
        raise SystemExit("Sensitivity stopped: the ENSO forcing could not be reproduced. "
                         "Send the original notebook cell that applies the fitted correction. "
                         "Figures 11 and 12 have still been generated.")

    ref_rmse = rmse(obs[mask], q_enso[mask])
    ref_mean = q_enso[mask].mean()
    rows = []

    def record(name, direction, q):
        if not np.all(np.isfinite(q[mask])):
            raise ValueError(f"Non-finite output for {name}, {direction}")
        rows.append([name, direction,
                     100*(rmse(obs[mask], q[mask])/ref_rmse - 1),
                     100*(q[mask].mean()/ref_mean - 1)])

    # vary one hydrological parameter by ±10% without refitting
    for i, name in enumerate(bm.PARAMS):
        for sign in [-1, 1]:
            changed = p.copy()
            changed[i] *= 1 + sign*0.10
            if name == "phi" and not 0 <= changed[i] <= 1:
                raise ValueError("Perturbed routing fraction must remain between 0 and 1")
            record(name, sign, simulate(P_enso, PET_enso, changed))

    # vary each enso coefficient by ±0.05 (absolute)
    for name in ["beta_P", "beta_PET"]:
        for sign in [-1, 1]:
            bp = beta_p + sign*0.05 if name == "beta_P" else beta_p
            be = beta_pet + sign*0.05 if name == "beta_PET" else beta_pet
            a, b = adjusted(P, PET, bp, be)
            record(name, sign, simulate(a, b, p))

    sensitivity = pd.DataFrame(rows, columns=["Parameter", "Direction",
                               "RMSE change (%)", "Mean discharge change (%)"])
    sensitivity.to_csv(folder / "ENSO_Parameter_Sensitivity.csv", index=False)
    print("\nOne-at-a-time sensitivity (relative to unperturbed ENSO-corrected model):")
    print(sensitivity.round(3).to_string(index=False))
names = ["f_P", "S1max", "k1", "b", "phi", "k2", "k3", "alpha", "beta_P", "beta_PET"]
tick_labels = [r"$f_P$", r"$S_{1,max}$", r"$k_1$", r"$b$", r"$\phi$",
               r"$k_2$", r"$k_3$", r"$\alpha$", r"$\beta_P$", r"$\beta_{PET}$"]
y = np.arange(len(names))
fig, axes = plt.subplots(1, 2, figsize=(8.8, 5.5), sharey=True)
for ax, metric in zip(axes, ["RMSE change (%)", "Mean discharge change (%)"]):
    for sign, offset, colour, label in [
        (-1, -0.18, "#0072B2", "Decrease"),
        (1, 0.18, "#D55E00", "Increase")
    ]:
        values = sensitivity[sensitivity["Direction"] == sign].set_index("Parameter")
        ax.barh(y + offset, values.loc[names, metric], height=0.32,
                color=colour, edgecolor="black", linewidth=0.4, label=label)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(metric)
    ax.set_yticks(y, tick_labels)
    ax.grid(axis="x", alpha=0.2)
axes[0].invert_yaxis()
axes[0].set_title("(a) Validation RMSE")
axes[1].set_title("(b) Mean validation discharge")
axes[1].legend(frameon=False, loc="best")
fig.suptitle("Historical + ENSO: one-at-a-time parameter sensitivity", fontsize=11)
fig.text(0.5, 0.015, "Hydrological parameters ±10%; ENSO coefficients ±0.05 (absolute). No refitting.",
         ha="center", fontsize=8)
fig.subplots_adjust(bottom=0.14)

save(fig, "13_Parameter_Sensitivity.png")
print("\nAll three additional figures generated successfully.")
