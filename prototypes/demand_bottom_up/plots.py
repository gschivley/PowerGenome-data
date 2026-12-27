"""Figures for the README: uv run --with matplotlib python plots.py [--load load_calibrated]"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import benchmark as b
import common as c
import outages

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
                     "legend.frameon": False, "lines.linewidth": 2, "axes.titlelocation": "left",
                     "axes.titlesize": 9.5})
OUT = c.HERE / "figures"


def weeks(hrs, year):
    """Hottest- and coldest-season weeks: the week holding each region's peak in each half-year."""
    names = ["TX (ERCOT)", "PJM", "NY", "FL", "OR+WA", "MISO"]
    names = [n for n in names if n in hrs]
    fig, ax = plt.subplots(len(names), 2, figsize=(9.5, 1.75 * len(names)), sharey="row")
    for row, n in zip(ax, names):
        d = hrs[n].tz_convert("Etc/GMT+6")
        ok = d[~d["masked"]]
        for a, months, season in ((row[0], (1, 2, 12), "winter"), (row[1], (6, 7, 8), "summer")):
            peak = ok.loc[ok.index.month.isin(months), "obs"].idxmax().floor("D")
            w = d.loc[peak - pd.Timedelta(days=3):peak + pd.Timedelta(days=4)] 
            a.plot(w.index, w["obs"] / 1e3, color=BLUE, label="EIA-930 metered")
            a.plot(w.index, w["model"] / 1e3, color=ORANGE, label="Model")
            for t in w.index[w["masked"]]:
                a.axvspan(t, t + pd.Timedelta(hours=1), color=GRID, lw=0)
            a.set_title(f"{n}, {season} peak week")
            a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %-d"))
            a.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=2))
        top = max(np.nanmax(line.get_ydata()) for a in row for line in a.lines if len(line.get_ydata()))
        row[0].set_ylim(0, 1.08 * top)
        row[0].set_ylabel("GW")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "peak_weeks.png", dpi=140)


def storm(hrs, year, region="ME", state="ME", start="2023-12-14", end="2023-12-26"):
    d = hrs[region].tz_convert(c.TZ[state]).loc[start:end]
    out = 100 * outages.share(year)[state].tz_convert(c.TZ[state]).loc[start:end]
    fig, (a, o) = plt.subplots(2, 1, figsize=(9.5, 4.2), sharex=True, height_ratios=(2.4, 1))
    a.plot(d.index, d["model"] / 1e3, color=ORANGE, label="Model (demand with no outages)")
    a.plot(d.index, d["obs"] / 1e3, color=BLUE, label="EIA-930 metered")
    bad = d.index[d["masked"]]
    for x in (a, o):
        x.axvspan(bad.min(), bad.max(), color="#efefef", lw=0, zorder=0)
    a.set_ylim(0)
    a.set_ylabel("GW")
    a.set_title(f"{c.STATE_NAMES[state]}, December 2023: gray hours are never scored or fitted")
    a.legend(loc="lower left", ncol=2)
    o.fill_between(out.index, out, color=BLUE, alpha=0.1, lw=0)
    o.plot(out.index, out, color=BLUE)
    o.set_ylim(0)
    o.set_ylabel("% customers out")
    o.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %-d", tz=d.index.tz))
    fig.tight_layout()
    fig.savefig(OUT / "storm_maine.png", dpi=140)


def end_uses(loads):
    def group(col):
        sector, use = col.split("|")
        if sector == "ev":
            return "EV charging"
        if "data_center" in use:
            return "Data centers"
        if use in ("heating", "cooling"):
            return f"Space {use}"
        return {"residential": "Other residential", "commercial": "Other commercial",
                "industrial": "Industry and rail", "transportation": "Industry and rail"}.get(sector)
    order = ["Industry and rail", "Other commercial", "Other residential", "Data centers",
             "EV charging", "Space heating", "Space cooling"]
    t = 0
    for df in loads.values():
        df = df.drop(columns="solar|small_scale")
        g = df.T.groupby([group(x) for x in df.columns]).sum().T
        t = t + g.groupby(g.index.tz_convert("Etc/GMT+6").floor("D")).mean()
    t = t[order].iloc[1:-1] / 1e3
    fig, a = plt.subplots(figsize=(9.5, 4))
    a.stackplot(t.index, t.T.to_numpy(), colors=CAT, labels=order, edgecolor="white", linewidth=0.6)
    a.set_ylabel("Daily average, GW")
    a.set_title("Modelled 2023 demand by end use, 48 states and DC (rooftop solar not subtracted)")
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    a.margins(x=0)
    h, lab = a.get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="center right")
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(OUT / "end_uses.png", dpi=140)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--load", default="load_calibrated")
    folder = ap.parse_args().load
    OUT.mkdir(exist_ok=True)
    loads = b.load(2023, folder)
    hrs = b.hourly(loads, 2023)
    weeks(hrs, 2023)
    storm(hrs, 2023)
    end_uses(loads)
