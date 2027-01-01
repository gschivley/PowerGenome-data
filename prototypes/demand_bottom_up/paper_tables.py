"""Tables and two figures of WHITEPAPER.md from stored results; sensitivity.py makes the third.

    uv run --with matplotlib python paper_tables.py    # after benchmark.py, compare_reeds.py and project.py
"""

from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c
import plots
import project

CASE = "aeo_data_centers"
INSIDE = {"NJ": "PJM", "MI+WI": "MISO"}  # regions that are also part of a larger one
GROUPS = {"Industry and rail": "industrial rail",
          "Other building uses": "residential_other commercial_other residential_water commercial_ventilation",
          "Building heating": "residential_heating commercial_heating",
          "Building cooling": "residential_cooling commercial_cooling",
          "Data centers": "data_center_it data_center_cooling", "Vehicles": "ev_light_duty ev_trucks_buses"}
COLORS = ["#8c8c8c", "#c9c9c9", plots.ORANGE, plots.BLUE, plots.CAT[2], plots.CAT[6]]


def accuracy():
    """2023 scores of this model and of EER's profiles by region."""
    t = pd.read_csv(c.RESULTS / "reeds_history.csv", header=[0, 1], index_col=0)
    e = pd.read_csv(c.RESULTS / "hourly_load_corrected_2023.csv", index_col=0)
    out = pd.DataFrame({(k, m): t[k, label] for k in ("corr", "shape_nrmse_%", "top100_scaled_%")
                        for m, label in (("model", "load_corrected"), ("EER", "EER 2021/2025"))})
    out.insert(0, ("GW", ""), e["avg_GW"].reindex(out.index))
    out.insert(1, ("energy_%", "model"), e["energy_%"].reindex(out.index))
    return out.sort_values(("GW", ""), ascending=False)


def accuracy_figure(t):
    t = t.iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 5.6), sharey=True)
    y = np.arange(len(t))
    for a, k, title in ((ax[0], "corr", "Hourly correlation"), (ax[1], "shape_nrmse_%", "Shape error, % of mean load")):
        a.hlines(y, t[k, "model"], t[k, "EER"], color=plots.GRID, lw=2, zorder=1)
        for m, color, label in (("EER", plots.ORANGE, "EER profiles from ReEDS"), ("model", plots.BLUE, "This model")):
            a.scatter(t[k, m], y, s=42, color=color, label=label, zorder=2, edgecolor="white", linewidth=1)
        a.set_title(title)
        a.grid(axis="y", visible=False)
        a.grid(axis="x", visible=True)
    ax[0].set_yticks(y, t.index)
    ax[0].tick_params(axis="y", length=0, labelcolor=plots.INK)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(plots.OUT / "accuracy_2023.png", dpi=160)


def end_uses():
    """TWh by end-use group and planning year, 48 states and DC, average of the 17 weather years."""
    def energy(job):
        return pd.read_parquet(c.DATA / f"projections/{CASE}/{job[1]}_{job[0]}.parquet").astype(float).sum()
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for y in project.PLANNING_YEARS:
            s = sum(pool.map(energy, [(y, x) for x in c.STATES])) / len(project.WEATHER_YEARS) / 1e6
            out[y] = {g: s[cols.split()].sum() for g, cols in GROUPS.items()}
            if abs(sum(out[y].values()) - s.sum()) > 0.01:
                raise ValueError("an output column is in no group")
    return pd.DataFrame(out)


def end_use_figure(t):
    fig, ax = plt.subplots(figsize=(9.5, 4))
    bottom = np.zeros(t.shape[1])
    x = np.arange(t.shape[1])
    for (name, v), color in zip(t.iterrows(), COLORS):
        ax.bar(x, v, bottom=bottom, color=color, width=0.62, label=name, edgecolor="white", linewidth=1)
        bottom += v.to_numpy()
    for i, total in enumerate(bottom):
        ax.annotate(f"{total:,.0f}", (i, total), xytext=(0, 3), textcoords="offset points", ha="center")
    ax.set_xticks(x, t.columns)
    ax.set_ylabel("TWh a year")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(plots.OUT / "end_use_growth.png", dpi=160)


if __name__ == "__main__":
    a = accuracy()
    print(a.round(3).to_string())
    alone = a.drop(index=list(INSIDE))
    for label, t in (("all 26", a), ("24 that do not overlap", alone)):
        print(label, "\n", t.median().round(3).to_string())
        print("mean |top 100|", t["top100_scaled_%"].abs().mean().round(2).to_dict(),
              "| model better: corr", (t["corr", "model"] > t["corr", "EER"]).sum(),
              "shape", (t["shape_nrmse_%", "model"] < t["shape_nrmse_%", "EER"]).sum(),
              "top 100", (t["top100_scaled_%", "model"].abs() < t["top100_scaled_%", "EER"].abs()).sum())
        gw = t["GW", ""]
        print("load-weighted corr", {m: round((t["corr", m] * gw).sum() / gw.sum(), 3) for m in ("model", "EER")},
              "shape", {m: round((t["shape_nrmse_%", m] * gw).sum() / gw.sum(), 2) for m in ("model", "EER")})
    accuracy_figure(a)
    u = end_uses()
    print(u.round(0).to_string(), "\n", u.sum().round(0).to_dict())
    end_use_figure(u)
