from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
figures_dir = folder / "Figures"
figures_dir.mkdir(exist_ok=True)

# load saved notebook results
discharge = pd.read_csv(folder / "ENSO_Discharge_Results.csv",
                        parse_dates=["date"])
mc = pd.read_csv(folder / "ENSO_Monte_Carlo_Results.csv")
bootstrap = pd.read_csv(folder / "ENSO_Bootstrap_Results.csv")
confounding = pd.read_csv(folder / "ENSO_Confounding_Results.csv")
extreme = pd.read_csv(folder / "ENSO_Extreme_Events.csv",
                      parse_dates=["date"])
val = discharge[discharge["val"]].copy()

models = ["Seasonal", "ENSO", "Baseline", "ENSO_corrected"]
labels = ["Seasonal", "Seasonal + ENSO", "Historical baseline", "Historical + ENSO"]
names = dict(zip(models, labels))
colours = {"Seasonal": "#AA3377", "ENSO": "#0072B2",
           "Baseline": "#D55E00", "ENSO_corrected": "#007F72"}
line_styles = {"Seasonal": "--", "ENSO": "-",
               "Baseline": "-", "ENSO_corrected": "--"}
pairs = [("Seasonal", "ENSO"), ("Baseline", "ENSO_corrected")]
pair_labels = ["(Seasonal + ENSO) − Seasonal",
               "(Historical + ENSO) − Historical baseline"]
units = r"($10^3$ m$^3$/s)"

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(figures_dir / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(name, "saved", flush=True)


# climate lag correlations
lag_data = pd.read_csv(folder / "ENSO_Lag_Correlations.csv")

fig, ax = plt.subplots(figsize=(5.5, 3.5))
for variable, label, colour, marker in [
    ("P", "Precipitation", "#0072B2", "o"),
    ("PET", "PET", "#D55E00", "s")
]:
    ax.plot(lag_data["Lag"], lag_data[variable + " correlation"],
            marker=marker, color=colour, label=label)
ax.axhline(0, color="black", linewidth=0.8)
ax.set(xlabel="ENSO lead (months)", ylabel="Pearson correlation", xticks=range(7))
ax.axvline(1, color="#666666", linestyle=":", linewidth=1.0, label="Selected lag (1 month)")
ax.set_title("ENSO vs climate anomalies: training months")
ax.legend(loc="center right", fontsize=8)
ax.grid(alpha=0.2)
save(fig, "01_ENSO_Lag_Correlation.png")


# discharge over complete validation months
monthly = val.set_index("date")[
    ["Observed_m3s"] + [m + "_m3s" for m in models]
].resample("MS").mean().reindex(extreme["date"].to_numpy()) / 1000

fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.3), sharex=True, sharey=True)
for i, (ax, pair) in enumerate(zip(axes, pairs)):
    ax.plot(monthly.index, monthly["Observed_m3s"],
            color="black", label="Observed discharge", linewidth=1.2, zorder=4)
    for name in pair:
        ax.plot(monthly.index, monthly[name + "_m3s"],
                color=colours[name], label=names[name], linewidth=1.5,
                linestyle=line_styles[name],
                zorder=3 if line_styles[name] == "--" else 2)
    ax.set_ylabel("Discharge " + units)
    ax.set_title("(a) Seasonal-input experiment" if i == 0 else
                 "(b) Historical-input experiment (shared baseline)", loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10),
              ncol=3, frameon=False)
    ax.grid(alpha=0.2)
axes[-1].set_xlabel("Year (complete validation months: Apr 2009–Nov 2020)")
save(fig, "02_Discharge_Time_Series.png")


# observed vs simulated daily discharge
fig, axes = plt.subplots(2, 2, figsize=(7, 6.8), sharex=True, sharey=True)
obs = val["Observed_m3s"].to_numpy() / 1000
plot_data = val[["Observed_m3s"] + [m + "_m3s" for m in models]] / 1000
limits = [plot_data.min().min(), plot_data.max().max()]
for ax, name, label in zip(axes.ravel(), models, labels):
    sim = val[name + "_m3s"].to_numpy() / 1000
    ax.scatter(obs, sim, s=5, alpha=0.28, color=colours[name],
               edgecolors="none")
    ax.plot(limits, limits, "k--", linewidth=0.8)
    nse = 1 - ((obs - sim)**2).sum() / ((obs - obs.mean())**2).sum()
    ax.text(0.04, 0.94, f"NSE = {nse:.4f}", transform=ax.transAxes,
            va="top", fontsize=9)
    ax.set(xlim=limits, ylim=limits, title=f"({chr(97 + models.index(name))}) {label}")
    ax.set_aspect("equal", adjustable="box")
for ax in axes[:, 0]:
    ax.set_ylabel("Simulated " + units)
for ax in axes[-1, :]:
    ax.set_xlabel("Observed " + units)
save(fig, "03_Discharge_Scatter.png")


# daily errors (5th and 95th percentile whiskers)
fig, ax = plt.subplots(figsize=(7.1, 3.8))
errors = [(val[name + "_m3s"] - val["Observed_m3s"]) / 1000 for name in models]
boxes = ax.boxplot(errors, whis=(5, 95), showfliers=False,
                   patch_artist=True, medianprops={"color": "black"})
ax.set_xticks(range(1, len(labels) + 1),
              ["Seasonal", "Seasonal\n+ ENSO", "Historical\nbaseline", "Historical\n+ ENSO"])
for box, name in zip(boxes["boxes"], models):
    box.set_facecolor(colours[name])
    box.set_alpha(0.65)
ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_ylabel("Daily error (simulated − observed) " + units)
ax.set_title("Validation errors (whiskers: 5th–95th percentiles)")
ax.grid(axis="y", alpha=0.2)
save(fig, "04_Error_Boxplots.png")


# monthly anomalies by enso phase
fig, ax = plt.subplots(figsize=(5, 3.2))
phases = ["El Nino", "Neutral", "La Nina"]
anomalies = [extreme.loc[extreme["Phase"] == phase, "Observed_m3s_anomaly"] / 1000
             for phase in phases]
ax.boxplot(anomalies, whis=(5, 95), showfliers=True,
           flierprops={"marker": "x", "markersize": 5,
                       "markeredgecolor": "black"},
           medianprops={"color": "#D55E00", "linewidth": 1.4})
ax.set_xticks([1, 2, 3], [f"El Niño\n(n={len(anomalies[0])})",
                          f"Neutral\n(n={len(anomalies[1])})",
                          f"La Niña\n(n={len(anomalies[2])})"])
ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_ylabel("Observed monthly anomaly " + units)
ax.set_title("Validation months by concurrent ENSO phase")
ax.set_xlabel("n = number of complete months")
ax.grid(axis="y", alpha=0.2)
save(fig, "05_ENSO_Phase_Anomalies.png")


# bootstrap and paired t intervals
# use paired rmse from complete validation years
annual = val[val["date"].dt.year >= 2010].copy()
annual["year"] = annual["date"].dt.year
annual = annual.groupby("year").filter(
    lambda group: len(group) == (366 if pd.Timestamp(int(group.name), 1, 1).is_leap_year else 365)
)
annual_rmse = []
for year, data in annual.groupby("year"):
    obs = data["Observed_m3s"]
    row = {"Year": year}
    for name in models:
        row[name] = np.sqrt(((obs - data[name + "_m3s"])**2).mean())
    annual_rmse.append(row)
annual_rmse = pd.DataFrame(annual_rmse)
annual_rmse.to_csv(folder / "ENSO_Annual_RMSE.csv", index=False)

t_results = []
for reference, name in pairs:
    delta = annual_rmse[name] - annual_rmse[reference]
    n = len(delta)
    mean = delta.mean()
    se = delta.std(ddof=1) / np.sqrt(n)
    margin = t.ppf(0.975, n - 1) * se
    p = 2 * t.sf(abs(mean / se), n - 1) if se > 0 else np.nan
    t_results.append([reference, name, n, mean, mean - margin, mean + margin, p])
t_results = pd.DataFrame(t_results, columns=[
    "Reference", "Model", "Years", "Mean annual RMSE difference",
    "Lower 95% CI", "Upper 95% CI", "Paired t p-value"
])
# holm correction for both comparisons
p = t_results["Paired t p-value"].to_numpy()
order = np.argsort(p)
adjusted = np.empty(len(p))
adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
t_results["Holm p-value"] = adjusted
t_results.to_csv(folder / "ENSO_Annual_t_Intervals.csv", index=False)
print("\nStudent t confidence intervals (m3/s):")
print(t_results.round(4).to_string(index=False))

# use model minus baseline for bootstrap differences
boot = bootstrap.set_index(["Reference", "Model"]).loc[pairs].reset_index()
boot_plot = pd.DataFrame({
    "mean": -boot["RMSE improvement"],
    "low": -boot["Upper 95% CI"],
    "high": -boot["Lower 95% CI"]
})
t_plot = t_results.rename(columns={
    "Mean annual RMSE difference": "mean",
    "Lower 95% CI": "low", "Upper 95% CI": "high"
})
fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.0), sharex=True)
for ax, interval, heading in zip(axes, [boot_plot, t_plot],
    ["(a) Whole-year bootstrap: 95% CI (pooled RMSE, 2010–2019)",
     "(b) Student's t: 95% CI (mean annual RMSE, 2010–2019)"]):
    means = interval["mean"].to_numpy() / 1000
    low = interval["low"].to_numpy() / 1000
    high = interval["high"].to_numpy() / 1000
    for row, colour, y in zip(range(2), [colours["ENSO"],
                                            colours["ENSO_corrected"]], [1, 0]):
        ax.hlines(y, low[row], high[row], color=colour, linewidth=1.6)
        ax.vlines([low[row], high[row]], y - 0.08, y + 0.08,
                  color=colour, linewidth=1.4)
        ax.scatter(means[row], y, color=colour, s=25, zorder=3)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks([1, 0], pair_labels)
    ax.set_ylim(-0.4, 1.4)
    ax.set_title(heading, loc="left")
    ax.grid(axis="x", alpha=0.2)
axes[-1].set_xlabel("RMSE(model) - RMSE(reference) " + units
                    + "\nNegative = lower RMSE with ENSO; positive = higher RMSE with ENSO")
save(fig, "06_Bootstrap_Confidence_Intervals.png")


# monte carlo discharge and paired rmse differences
fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.3))
paired = mc.pivot(index="Run", columns="Model", values="RMSE")
mean_bins = np.linspace(mc["Mean discharge"].min() / 1000,
                        mc["Mean discharge"].max() / 1000, 31)
for col, (reference, name) in enumerate(pairs):
    ax = axes[0, col]
    for model in (reference, name):
        values = mc.loc[mc["Model"] == model, "Mean discharge"] / 1000
        ax.hist(values, bins=mean_bins, histtype="step", linewidth=1.6,
                color=colours[model], linestyle=line_styles[model],
                label=names[model])
    ax.axvline(val["Observed_m3s"].mean() / 1000, color="black",
               linestyle="--", linewidth=1, label="Observed mean")
    ax.set_title("(a) Seasonal inputs" if col == 0 else "(b) Historical inputs")
    ax.set_xlabel("Mean validation discharge " + units)
    ax.legend(fontsize=8)
    ax = axes[1, col]
    difference = (paired[name] - paired[reference]) / 1000
    ax.hist(difference, bins=30, color=colours[name], alpha=0.7,
            edgecolor="black", linewidth=0.65)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("RMSE(with ENSO) − RMSE(reference) " + units)
    ax.set_title(f"({'cd'[col]}) Lower RMSE with ENSO: {(difference < 0).mean()*100:.1f}%")
    ax.text(0.02, 0.96, "Negative = improvement", transform=ax.transAxes,
            va="top", fontsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel("Simulations")
save(fig, "07_Monte_Carlo_Histograms.png")


fig, ax = plt.subplots(figsize=(6, 3.5))
for name in models:
    values = mc.loc[mc["Model"] == name].sort_values("Run")
    ax.plot(values["Run"], values["RMSE"].expanding().mean()/1000,
            color=colours[name], label=names[name],
            linestyle=line_styles[name], linewidth=1.4,
            zorder=3 if line_styles[name] == "--" else 2)
ax.set(xlabel="Number of simulations per model", ylabel="Cumulative mean RMSE " + units)
ax.legend()
ax.grid(alpha=0.2)
save(fig, "08_Monte_Carlo_Convergence.png")


# correlations before and after controlling for amo and trend
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, period in zip(axes, ["Training", "Validation"]):
    data = confounding[confounding["Period"] == period]
    for column, colour, marker, style, label in [
        ("Seasonally adjusted", "#555555", "o", "-", "Seasonality removed"),
        ("Controlling AMO", "#0072B2", "s", "--", "Also controlling AMO"),
        ("Controlling AMO and trend", "#D55E00", "x", ":", "Also controlling AMO and trend")
    ]:
        ax.plot(data["Lag"], data[column], marker=marker, color=colour,
                linestyle=style, markerfacecolor="none", markersize=5,
                label=label)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title=period, xlabel="ENSO lead (months)", xticks=range(7))
    ax.grid(alpha=0.2)
axes[0].set_ylabel("ENSO–discharge correlation")
axes[1].legend(fontsize=8)
save(fig, "09_Confounding_Variables.png")


# extreme monthly discharge anomalies
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(extreme["date"], extreme["Observed_m3s_anomaly"] / 1000,
        color="black", label="Observed anomaly")
for event, colour in [("High", "#0072B2"), ("Low", "#D55E00")]:
    selected = extreme[extreme["Event"] == event]
    ax.scatter(selected["date"], selected["Observed_m3s_anomaly"] / 1000,
               color=colour, s=20, label=event + " extreme")
q_train = discharge.set_index("date")["Observed_m3s"].resample("MS").mean().loc["1982-01":"2009-02"]
q_anomaly = q_train - q_train.groupby(q_train.index.month).transform("mean")
ax.axhline(q_anomaly.quantile(0.05)/1000, color="#D55E00", linestyle="--",
           label="Training 5th percentile")
ax.axhline(q_anomaly.quantile(0.95)/1000, color="#0072B2", linestyle="--",
           label="Training 95th percentile")
ax.set(xlabel="Year", ylabel="Observed monthly anomaly " + units)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
          ncol=3, frameon=False, fontsize=8)
ax.grid(alpha=0.2)
save(fig, "10_Extreme_Discharge_Events.png")

print("\nAll figures generated successfully.")
