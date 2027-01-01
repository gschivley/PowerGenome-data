"""How the shape of demand changes from 2025 to 2050, and which loads change it, for WHITEPAPER.md.

    uv run --with matplotlib python shape_future.py [SCENARIO]    # default aeo_data_centers; needs project.py output

Demand is before rooftop solar, 48 states and DC, 17 weather years. National hours of the day are Central time; Census divisions use the
local time of their largest state. "Without growth" holds one group of loads at its 2025 level and lets the others grow, which shows
what that group does to the shape. The last table sets the same measures beside EER's profiles (48 states, 15 weather years).
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c
import compare_reeds
import paper_tables
import plots
import project

YEARS = project.PLANNING_YEARS
WINTER, SUMMER = (12, 1, 2), (6, 7, 8, 9)
CENTRAL = "America/Chicago"


def read(job):
    case, year, state = job
    d = pd.read_parquet(c.DATA / f"projections/{case}/{state}_{year}.parquet").astype(float)
    return pd.DataFrame({g: d[cols.split()].sum(axis=1) for g, cols in paper_tables.GROUPS.items()})


def national(case):
    """{planning year: MW by group and hour} and {(planning year, division): MW}."""
    us, div = {}, {}
    with ProcessPoolExecutor(8) as pool:
        for y in YEARS:
            parts = dict(zip(c.STATES, pool.map(read, [(case, y, s) for s in c.STATES])))
            us[y] = sum(parts.values())
            for d, states in c.DIVISIONS.items():
                div[y, d] = sum(parts[s].sum(axis=1) for s in states.split())
    return us, div


def measures(load, zone=CENTRAL):
    """Shape of an hourly series: averages over weather years, on local time."""
    local = load.index.tz_convert(zone)
    s = pd.Series(load.to_numpy(), local.tz_localize(None))
    s = s[~s.index.duplicated()]
    full = s.groupby(s.index.year).transform("size") >= 8750  # local years cut by the ends of the data do not count
    s = s[full]
    year, month = s.index.year, s.index.month
    w, h = month.isin(WINTER), month.isin(SUMMER)
    peak, mean = s.groupby(year).max(), s.groupby(year).mean()
    day = s.groupby(s.index.normalize())
    low_high = pd.DataFrame({"range": day.max() - day.min(), "mean": day.mean()})
    ramp = (s.diff(3).groupby(year).max() / mean).mean()

    def hour(mask):  # most common clock hour among each year's 20 highest days
        top = s[mask].groupby(s[mask].index.normalize()).agg(["max", "idxmax"])
        top = top.groupby(top.index.year, group_keys=False).apply(lambda t: t.nlargest(20, "max"))
        return int(top["idxmax"].dt.hour.mode().iloc[0])
    return {"load_factor": (mean / peak).mean(), "daily_swing": (low_high["range"].mean() / s.mean()),
            "steepest_3h_rise": ramp, "winter_over_summer": (s[w].groupby(year[w]).max() / s[h].groupby(year[h]).max()).mean(),
            "summer_peak_hour": hour(h), "winter_peak_hour": hour(w),
            "weekend_over_weekday": s[s.index.dayofweek >= 5].mean() / s[s.index.dayofweek < 5].mean(),
            "night_over_mean": s[s.index.hour.isin((0, 1, 2, 3, 4))].mean() / s.mean()}


def at_peak(us):
    """Average GW by group in the 50 highest summer and winter hours of all weather years."""
    out = {}
    for y in (YEARS[0], YEARS[-1]):
        total, month = us[y].sum(axis=1), us[y].index.tz_convert(CENTRAL).month
        for season, months in (("summer", SUMMER), ("winter", WINTER)):
            out[season, y] = us[y].loc[total[month.isin(months)].nlargest(50).index].mean() / 1e3
    return pd.DataFrame(out)


def profile(load, months):
    local = load.index.tz_convert(CENTRAL)
    m = local.month.isin(months)
    return load[m].groupby(local.hour[m]).mean()


def figure(us):
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=True)
    shades = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, 4))
    for col, (title, months) in enumerate((("Winter", WINTER), ("Summer", (6, 7, 8)))):
        for y, color in zip((2025, 2030, 2040, 2050), shades):
            t = us[y].sum(axis=1)
            ax[0, col].plot(profile(t, months) / t.mean(), color=color, label=str(y))
        ax[0, col].set_title(f"{title}: load relative to the year's mean")
        grow = (profile(us[2050], months) - profile(us[2025], months)) / 1e3
        ax[1, col].stackplot(grow.index, grow.clip(lower=0).T.to_numpy(), colors=paper_tables.COLORS, labels=list(grow),
                             edgecolor="white", linewidth=0.6)
        fall = grow.clip(upper=0)
        ax[1, col].stackplot(grow.index, fall.T.to_numpy(), colors=paper_tables.COLORS)
        ax[1, col].axhline(0, color=plots.MUTED, lw=0.8)
        ax[1, col].set_title(f"{title}: growth from 2025 to 2050, GW")
        ax[1, col].set_xlabel("Hour, Central time")
        ax[1, col].set_xticks([0, 6, 12, 18, 23])
        ax[1, col].margins(x=0)
    for row in ax:
        top = max(a.get_ylim()[1] for a in row)
        low = min(a.get_ylim()[0] for a in row)
        for a in row:
            a.set_ylim(low, top)
    ax[0, 1].legend(loc="upper left", ncol=2)
    h, lab = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(plots.OUT / "shape_future.png", dpi=160)


if __name__ == "__main__":
    case = sys.argv[1] if len(sys.argv) > 1 else "aeo_data_centers"
    us, div = national(case)
    t = pd.DataFrame({y: measures(d.sum(axis=1)) for y, d in us.items()})
    t.to_csv(c.RESULTS / f"shape_future_{case}.csv")
    print(t.round(3).to_string())
    total, held = us[2050].sum(axis=1), {}
    for g in us[2050]:
        held[g] = measures(total - us[2050][g] + us[2025][g])
    print("\n2050 without growth in\n", pd.DataFrame(held).round(3).to_string())
    p = at_peak(us)
    print("\nGW in the 50 highest hours\n", p.round(0).to_string(), "\n", p.sum().round(0).to_dict())
    rows = {(project.DIVISION_NAMES[d], y): measures(div[y, d], c.TZ[max(s.split(), key=lambda x: c.annual_sales(2023).sum(axis=1)[x])])
            for d, s in c.DIVISIONS.items() for y in (2025, 2050)}
    print("\n", pd.DataFrame(rows).T.round(3).to_string())
    rows = {}
    for y in (2025, 2050):
        both = {"This model": compare_reeds.ours(y, case)} | {v: compare_reeds.eer(k, y) for k, v in compare_reeds.CASES.items()}
        common = both["This model"].index.intersection(both["EER baseline (AEO2023)"].index)
        rows |= {(k, y): measures(v.loc[common].sum(axis=1)) for k, v in both.items()}
    print("\n", pd.DataFrame(rows).T.sort_index().round(3).to_string())
    if case == "aeo_data_centers":
        figure(us)
