"""Shape of modeled load against metered load: hours of the day, months, weekends, peaks and ramps.

    uv run --with matplotlib python shape_check.py 2023 2024    # needs load_calibrated for those years

benchmark.py scores hour by hour. This asks which parts of the shape are right. Both series are divided by their own mean over the same
hours, so differences in annual energy do not count. Hours masked for outages are left out. Local time is that of the region's largest state.
The metered load is EIA-930 demand, except for California and Colorado (eia930.py says why); --raw scores those two against EIA-930 as published.
"Contiguous U.S." is the sum of the 24 regions that do not overlap, 98% of sales.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import benchmark as b
import common as c
import compare_reeds
import eia930
import plots

US = "Contiguous U.S."
INSIDE = ("NJ", "MI+WI")  # also part of PJM and MISO
SEASONS = {"Winter": (12, 1, 2), "Spring": (3, 4, 5), "Summer": (6, 7, 8), "Fall": (9, 10, 11)}
MIN_DAY = 24  # hours of a local day that must be present for its peak and range to count


def hours(year, eer=False):
    """{region: obs, model, masked, local time}, MW, with the national sum first. `eer` puts EER's IRA low in place of this model."""
    loads = b.load(year, "load_calibrated")
    out = b.hourly(loads, year)
    if eer:
        theirs = compare_reeds.published_mean().reindex(c.hours(year))
        for n, d in out.items():
            share = eia930.region(year, n)[1]
            d["model"] = sum(b.busbar(b.metered_total(theirs[s], loads[s], s, year, k))
                             for s, k in share[share.index.isin(theirs)].iterrows())
    zone = {n: c.TZ[eia930.region(year, n)[1]["total"].mul(c.annual_sales(year).sum(axis=1)).dropna().idxmax()] for n in out}
    parts = [d for n, d in out.items() if n not in INSIDE]
    weight = np.array([d["model"].mean() for d in parts])
    us = pd.DataFrame({k: sum(d[k] for d in parts) for k in ("obs", "model")})
    # National hours are dropped when regions with 5% of load are out or missing.
    bad = np.column_stack([(d["masked"] | d["obs"].isna()).to_numpy() for d in parts]) @ weight / weight.sum()
    us["obs"] = sum(d["obs"].fillna(d["model"] * d["obs"].mean() / d["model"].mean()) for d in parts)
    us["masked"] = bad >= 0.05
    zone[US] = "America/Chicago"
    return {n: d.tz_convert(zone[n]) for n, d in ({US: us} | out).items()}


def unit(d):
    d = d[~d["masked"].astype(bool)].dropna()
    return d[["obs", "model"]] / d[["obs", "model"]].mean()


def daily_profile(u):
    """Mean load by season and local hour, relative to the annual mean."""
    season = pd.Series({m: s for s, ms in SEASONS.items() for m in ms})
    return u.groupby([season.loc[u.index.month].to_numpy(), u.index.hour]).mean()


def measures(d):
    u = unit(d)
    p = daily_profile(u)
    within = p - p.groupby(level=0).transform("mean")  # the daily pattern alone
    month = u.groupby(u.index.month).mean()
    weekend = pd.Series(u.index.dayofweek >= 5, u.index)
    wk = u[weekend].mean() / u[~weekend].mean()
    day = u.groupby(u.index.normalize())
    full = day.size() >= MIN_DAY
    peak_hour = pd.DataFrame({k: u[k].groupby(u.index.normalize()).idxmax()[full].dt.hour for k in u})
    apart = (peak_hour["model"] - peak_hour["obs"]).abs()
    apart = np.minimum(apart, 24 - apart)
    swing = (day.max() - day.min())[full]
    ramp = u.diff(3)[(u.index.to_series().diff(3) == pd.Timedelta("3h")).to_numpy()].abs().quantile(0.95)
    q = u.quantile(np.arange(0.01, 1, 0.01))
    top = [set(u[k].nlargest(100).index.normalize()) for k in ("obs", "model")]
    return {"day_corr": np.mean([w["obs"].corr(w["model"]) for _, w in within.groupby(level=0)]),
            "day_err_%": 100 * (within["model"] - within["obs"]).abs().mean(),
            "month_err_%": 100 * (month["model"] - month["obs"]).abs().mean(),
            "duration_err_%": 100 * (q["model"] - q["obs"]).abs().mean(),
            "peak_hour_within_1h_%": 100 * (apart <= 1).mean(),
            "top_days_shared_%": 100 * len(top[0] & top[1]) / len(top[0]),
            **{f"{n}_{k}": v[k] for n, v in (("load_factor", 1 / u.max()), ("weekend", wk), ("daily_swing", swing.mean()),
                                             ("ramp_3h", ramp)) for k in ("obs", "model")}}


def figure(data, year):
    names = [US, "PJM", "MISO", "TX (ERCOT)", "SPP", "FL", "CA", "Southern", "NY", "OR+WA", "MA", "AZ"]
    fig, ax = plt.subplots(4, 3, figsize=(9.5, 9), sharex=True)
    for a, n in zip(ax.flat, names):
        p = daily_profile(unit(data[n]))
        for season, color in (("Winter", plots.BLUE), ("Summer", plots.ORANGE)):
            a.plot(p.loc[season, "obs"], color=color, lw=1.8, label=f"{season}, metered")
            a.plot(p.loc[season, "model"], color=color, lw=1.8, ls=(0, (2, 1.4)), label=f"{season}, model")
        a.set_title({"CA": "California", "NY": "New York", "FL": "Florida", "TX (ERCOT)": "Texas (ERCOT)", "MA": "Massachusetts",
                     "AZ": "Arizona", "Southern": "Southern Company", "OR+WA": "Oregon and Washington"}.get(n, n))
        a.set_xticks([0, 6, 12, 18, 23])
    for a in ax[:, 0]:
        a.set_ylabel("Load / annual mean")
    for a in ax[-1]:
        a.set_xlabel("Local hour")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(plots.OUT / f"shape_{year}.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("years", type=int, nargs="*", default=[2023])
    ap.add_argument("--raw", action="store_true", help="California and Colorado against EIA-930 as published")
    ap.add_argument("--eer", action="store_true", help="EER's IRA low profiles instead of this model (weather years to 2023)")
    a = ap.parse_args()
    if a.raw:
        repaired = eia930.areas

        def published(year):
            t = repaired(year).copy()
            for area in ("CISO", "PSCO"):
                t[area] = eia930.clean(eia930.published(year, area))
            return t
        eia930.areas = published
    for y in a.years:
        data = hours(y, a.eer)
        t = pd.DataFrame({n: measures(d) for n, d in data.items()}).T
        t.to_csv(c.RESULTS / f"shape_{y}{'_raw' if a.raw else ''}{'_eer' if a.eer else ''}.csv")
        print(y, "(against EIA-930 as published)" if a.raw else "")
        print(t.round(3).to_string())
        print("median of regions\n", t.drop(index=US).median().round(3).to_string())
        if not (a.raw or a.eer):
            figure(data, y)
