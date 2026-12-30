"""Test the cooling level against day-to-day changes in metered load (EIA-930), May to September.

    uv run python cooling_check.py

calibrate.py adjusts the cooling that ResStock and ComStock simulate to the summer rise in EIA's monthly sales. Monthly
sales cannot tell cooling from other summer load. Hot and mild days of the same month can: they differ in
cooling and little else. For each region this finds the multiple of modelled cooling that gives metered load
its response to temperature and humidity. EIA-930 has no part in setting the level, so it is a separate test.
The multiple covers everything that rises with heat, including fans and refrigeration the model has wrong.
Outage days are left out. EER's hourly profiles are put through the same test.
"""

import numpy as np
import pandas as pd

import benchmark as b
import build
import common as c
import compare_reeds
import eia930
import outages

COOLING = ["residential|cooling", "commercial|cooling"]
INSIDE = ("NJ", "MI+WI")  # parts of PJM and MISO, left out of the national figure
FOLDERS = {"load": "simulated", "load_calibrated": "calibrated"}


def slope(y, x, weather):
    """Response of y per unit of x, counting only the variation in both that weather explains."""
    fitted = weather @ np.linalg.lstsq(weather, x, rcond=None)[0]
    return (fitted @ y) / (fitted @ x)


def by_day(hourly, weather, tz):
    """Daily means May to September, less the mean of their month and day type; weather terms separately."""
    d = hourly.join(weather)
    day = d.index.tz_convert(tz).tz_localize(None).normalize()
    whole = d.notna().all(axis=1).groupby(day).all()
    d = d.groupby(day).mean()
    d["t_before"] = d["t"].shift(1)
    d["hot"], d["hot_before"] = (d["t"] - 20).clip(lower=0), (d["t_before"] - 20).clip(lower=0)
    d = d[whole & d.index.month.isin(range(5, 10))].dropna()
    cal = c.calendar(d.index.tz_localize(tz) + pd.Timedelta(hours=12), next(s for s, z in c.TZ.items() if z == tz))
    d = d[(cal["daytype"].to_numpy() < 2) | (d.index.dayofweek == 6)]  # no holidays
    d = d - d.groupby([d.index.month, d.index.dayofweek.to_series(index=d.index).clip(lower=4)]).transform("mean")
    return d[list(hourly)], d[["t", "t_before", "hot", "hot_before", "hr"]].to_numpy()


def region(year, name, loads, theirs):
    obs, share = eia930.region(year, name)
    size = pd.Series({s: k["total"] * loads["load"][s].sum(axis=1).mean() for s, k in share.iterrows()})
    size /= size.sum()
    bad = outages.mask(year)[list(size.index)].mul(size).sum(axis=1) >= 0.05
    weather = sum(c.weather(s).reindex(obs.index)[["t", "hr"]] * k for s, k in size.items())
    d = pd.DataFrame({"obs": obs.where(~bad)})
    for f, data in loads.items():
        d[f] = sum(b.busbar(b.metered(data[s], s, year, k)) for s, k in share.iterrows())
        d[f"{f}_cooling"] = sum(data[s][u] * k[u.split("|")[0]] for s, k in share.iterrows() for u in COOLING) / (1 - b.LOSS)
    d["eer"] = sum(b.busbar(b.metered_total(theirs[s], loads["load_calibrated"][s], s, year, k))
                   for s, k in share.iterrows() if s in theirs)
    x, w = by_day(d, weather, c.TZ[size.idxmax()])
    x = {k: v.to_numpy() for k, v in x.items()}
    row = {"year": year, "region": name, "GW": obs.mean() / 1e3}
    for f, label in FOLDERS.items():
        s = {k: slope(x[k], x[f"{f}_cooling"], w) for k in ("obs", f, "eer")}
        row[f"{label} TWh"] = d[f"{f}_cooling"].sum() / 1e6
        row[f"{label} needs x"] = 1 + s["obs"] - s[f]
        row[f"{label} response"] = s[f] / s["obs"]
        row["EER response"] = s["eer"] / s["obs"]
    return row


if __name__ == "__main__":
    rows = []
    for y in (2022, 2023):
        eer = (compare_reeds.eer("IRAlow", 2021) + compare_reeds.eer("IRAlow", 2025)) / 2
        data = {f: b.load(y, f) for f in FOLDERS}
        rows += [region(y, n, data, eer.reindex(c.hours(y))) for n in eia930.REGIONS]
    t = pd.DataFrame(rows).set_index(["year", "region"])
    t.to_csv(c.RESULTS / "cooling_check.csv")
    print(t.round(2).to_string())
    for y, g in t.drop(index=list(INSIDE), level="region").groupby("year"):
        for label in FOLDERS.values():
            print(y, f"{label}: cooling needs x", round(np.average(g[f"{label} needs x"], weights=g[f"{label} TWh"]), 3),
                  "| response to heat, model / metered", round(np.average(g[f"{label} response"], weights=g["GW"]), 3))
        print(y, "EER response / metered", round(np.average(g["EER response"], weights=g["GW"]), 3))
