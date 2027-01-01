"""Two tests of the hourly correction (correct.py) that average scores do not show. About a minute.

    uv run python correct_check.py    # needs data/load for 2022 to 2024 and results/factors_2022.csv

1. Extreme weather. The hottest and coldest 2% of hours by daily mean temperature are left out of the fit, then predicted. This stands for
   weather years with days beyond any in 2022 to 2024.
2. Storms. The correction is fitted with and without the screen for events (outages.unfit). The difference in an event is how much
   demand held down by it the correction would have learned.
"""

import correct  # first: it sets one thread per process

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import common as c
import eia930
import outages

YEARS = (2022, 2023, 2024)
TAIL = 0.02
EVENTS = [("Winter Storm Elliott", "TN", "2022-12-23 12:00", "2022-12-25 06:00"), ("Winter Storm Elliott", "KY", "2022-12-23 12:00", "2022-12-25 06:00"),
          ("Winter Storm Elliott", "NC", "2022-12-24 06:00", "2022-12-25 06:00"), ("Winter Storm Elliott", "PA", "2022-12-23 12:00", "2022-12-25 06:00"),
          ("Hurricane Ian", "FL", "2022-09-28 12:00", "2022-10-01 00:00"), ("Hurricane Beryl", "TX", "2024-07-08 08:00", "2024-07-11 00:00"),
          ("Hurricane Helene", "SC", "2024-09-27 08:00", "2024-09-30 00:00"), ("Hurricane Milton", "FL", "2024-10-09 18:00", "2024-10-12 00:00"),
          ("Michigan ice storm", "MI", "2023-02-22 18:00", "2023-02-26 00:00"), ("Maine windstorm", "ME", "2023-12-18 12:00", "2023-12-21 00:00"),
          ("Winter Storm Uri (not fitted)", "TX", "2021-02-14 06:00", "2021-02-19 00:00"),
          ("Winter Storm Uri (not fitted)", "OK", "2021-02-14 06:00", "2021-02-19 00:00")]


def nothing(year):
    return outages.mask(year) & False


def tails(job):
    """Shape error, % of mean load, in the hottest and coldest hours: uncorrected, held out of the fit, and fitted."""
    name, parts, size = job
    x, d = pd.concat([correct.inputs(size, p.index) for p in parts]), pd.concat(parts)
    ok = ~d["skip"].to_numpy()
    t = x["t"].groupby(x.index.tz_convert(c.TZ[size.idxmax()]).floor("D")).transform("mean")
    weight = (d["base"] / (1 + (d["solar"] / d["base"] / correct.SOLAR_HALF) ** 2)).to_numpy()
    rows = []
    for side, tail in (("cold", t < t[ok].quantile(TAIL)), ("hot", t > t[ok].quantile(1 - TAIL))):
        test = ok & tail.to_numpy()
        base, true = d["base"][test], d["ratio"][test] * d["base"][test]
        row = {"region": name, "side": side, "uncorrected": 1.0}
        for label, use in (("held out", ok & ~tail.to_numpy()), ("fitted", ok)):
            model = HistGradientBoostingRegressor(**correct.TREES)
            row[label] = model.fit(x[use], d["ratio"][use].clip(*correct.LIMITS), sample_weight=weight[use] / weight.mean()).predict(x[test])
        for k in ("uncorrected", "held out", "fitted"):
            row[k] = 100 * ((base * row[k] - true) ** 2).mean() ** 0.5 / true.mean()
        rows.append(row)
    return rows


def job(args):
    kind, payload = args
    return tails(payload) if kind == "tails" else correct.fit_region(payload)


if __name__ == "__main__":
    with ProcessPoolExecutor(len(YEARS)) as pool:
        loads = dict(zip(YEARS, pool.map(correct.calibrated, YEARS, [2022] * len(YEARS))))
    jobs = []
    for screen in (outages.unfit, nothing):
        for n in eia930.REGIONS:
            parts = [correct.observed(loads[y], y, n, screen) for y in YEARS]
            jobs.append(("fit", (n, [p[0] for p in parts], parts[0][1])))
    screened = len(eia930.REGIONS)
    with ProcessPoolExecutor(8) as pool:
        out = list(pool.map(job, jobs + [("tails", j[1]) for j in jobs[:screened]]))
    t = pd.DataFrame([r for rows in out[2 * screened:] for r in rows])
    t.to_csv(c.RESULTS / "correction_extremes.csv", index=False)
    print(t.groupby("side")[["uncorrected", "held out", "fitted"]].median().round(2).to_string())
    print("regions better held out than uncorrected", (t["held out"] < t["uncorrected"]).groupby(t["side"]).sum().to_dict())
    with_screen, without = (correct.by_state(dict(out[i:i + screened]), loads) for i in (0, screened))
    e = pd.DataFrame([(n, s, *(100 * (f[s].loc[a:z].iloc[:-1].mean() - 1) for f in (with_screen, without))) for n, s, a, z in EVENTS],
                     columns=["event", "state", "screened_%", "unscreened_%"])
    e.to_csv(c.RESULTS / "correction_events.csv", index=False)
    print(e.round(1).to_string())
