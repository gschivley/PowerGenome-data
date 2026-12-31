"""Hourly correction of today's loads, learned from metered load (EIA-930) outside outages.

    uv run python correct.py --fit 2022 --factors 2022 --apply 2023 2024        # for tests: data/load_corrected
    uv run python correct.py --fit 2022 2023 2024 --factors 2023                # for project.py

For each EIA-930 region, boosted trees learn the ratio of metered to modelled load from weather, hour, day type and month.
EER corrects its bottom-up load the same way (Sup3rLoad, Scientific Data, 2026). What is and is not learned:

- Demand held down by events is left out: large outages with a day before and three days after, any hour with more than 0.5% of a
  state's customers out, load shed, and appeals to use less (outages.unfit). Losses to smaller outages are added back.
  Wind speed is not an input either: it would mark storms, and leaving it out costs no accuracy.
- Rooftop solar stays separate. Metered load has the solar added back first, and sunshine is not an input, so an error in the solar
  estimate is not passed to demand hour by hour. Hours count for less as solar grows relative to load.
- Data centers and vehicles are taken out first and never corrected: they have their own models, and today's meters say little
  about them. project.py corrects only as much of each other load as exists today.
- A state's energy in the fitted years does not change. States take the ratios of the regions that serve them.

Output: data/correction/{fit years}.parquet, multipliers by state for every hour of 2007-2024.
"""

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per region instead

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import benchmark as b
import calibrate
import common as c
import eia930
import outages

YEARS = range(2007, 2025)
OUT = c.DATA / "correction"
INPUTS = ["t", "hr", "t6", "t24", "hour", "daytype", "month"]
TREES = dict(max_iter=150, learning_rate=0.05, min_samples_leaf=60, l2_regularization=5, random_state=0)
LIMITS = (0.7, 1.4)
SOLAR_HALF = 0.2  # solar as a share of gross load at which an hour counts half
INSIDE = {"NJ": "PJM", "MI": "MISO", "WI": "MISO"}  # states with their own region, not to take the larger one's too


def separate(columns):
    """Loads that are never corrected."""
    return [x for x in columns if x.startswith("ev") or "data_center" in x]


@lru_cache(maxsize=None)
def index():
    out = c.hours(YEARS[0])
    for y in YEARS[1:]:
        out = out.append(c.hours(y))
    return out


def inputs(size, when):
    """Weather averaged over states by load, and the calendar of the largest state."""
    w = sum(c.weather(s)[["t", "hr"]] * k for s, k in (size / size.sum()).items())
    for h in (6, 24):
        w[f"t{h}"] = w["t"].ewm(halflife=h).mean()
    return w.reindex(when).join(c.calendar(when, size.idxmax()))[INPUTS]


def calibrated(year, factor_year):
    """Loads of `year` with the EIA sales multipliers fitted on `factor_year`."""
    f = pd.read_csv(c.RESULTS / f"factors_{factor_year}.csv", index_col=["state", "sector"])
    f = {k: r.dropna().to_dict() for k, r in f.iterrows()}
    return {s: calibrate.apply(df, s, f, factor_year) for s, df in b.load(year).items()}


def observed(loads, year, name, screen=outages.unfit):
    """Metered load of the correctable part of a region's demand, before solar, with the same from the model."""
    obs, share = eia930.region(year, name)
    base, rest, solar, lost = 0, 0, 0, 0
    for s, k in share.iterrows():
        gross = b.by_sector(loads[s].drop(columns=b.SOLAR), s, year)
        part = b.by_sector(loads[s].assign(**{x: 0.0 for x in loads[s] if x not in separate(loads[s])}).drop(columns=b.SOLAR), s, year)
        base = base + ((gross - part) * k[list(b.SECTOR)]).sum(axis=1)
        rest = rest + (part * k[list(b.SECTOR)]).sum(axis=1)
        solar = solar - b.seen_solar(loads[s], s, year, k)
        lost = lost + b.lost_energy(gross * k[list(b.SECTOR)], s, year).sum(axis=1)
    size = pd.Series({s: k["total"] * loads[s].sum(axis=1).mean() for s, k in share.iterrows()})
    d = pd.DataFrame({"base": base, "rest": rest, "solar": solar, "lost": lost})
    # The rule that scoring uses, on the wider set of state-hours, so every hour left out of the score is left out here.
    d["skip"] = b.affected(screen(year), share, year) | obs.isna()
    meter = obs * (1 - b.LOSS * (b.LOSS_FIXED + (1 - b.LOSS_FIXED) * obs / obs.mean()))
    ok = ~d["skip"]
    model = base + rest - solar - lost
    d["ratio"] = (meter * model[ok].mean() / meter[ok].mean() + solar + lost - rest) / base
    return d, size


def fit_region(job):
    """Hourly ratio on all weather years for one region, from `parts`, one table per fitted year."""
    name, parts, size = job
    x = pd.concat([inputs(size, d.index)[~d["skip"].to_numpy()] for d in parts])
    d = pd.concat([d[~d["skip"]] for d in parts])
    weight = d["base"] / d["base"].mean() / (1 + (d["solar"] / d["base"] / SOLAR_HALF) ** 2)
    model = HistGradientBoostingRegressor(**TREES).fit(x, d["ratio"].clip(*LIMITS), sample_weight=weight)
    return name, pd.Series(model.predict(inputs(size, index())), index())


def fit(loads, screen=outages.unfit, workers=8):
    """{region: hourly ratio}. `loads`: {year: loads by state}."""
    jobs = []
    for name in eia930.REGIONS:
        parts = [observed(loads[y], y, name, screen) for y in loads]
        jobs.append((name, [p[0] for p in parts], parts[0][1]))
    with ProcessPoolExecutor(workers) as pool:
        return dict(pool.map(fit_region, jobs))


def by_state(ratios, loads):
    """Multipliers by state, scaled so that each state's energy over the years of `loads` stays the same."""
    share = pd.DataFrame({n: eia930.region(max(loads), n)[1]["total"] for n in ratios}).reindex(c.STATES).fillna(0)
    for s, larger in INSIDE.items():
        share.loc[s, larger] = 0
    if (share.sum(axis=1) <= 0).any():
        raise ValueError("a state has no region")
    out = pd.DataFrame(ratios) @ share.div(share.sum(axis=1), axis=0).T
    for s in out:
        base = pd.concat([d[s].drop(columns=[b.SOLAR, *separate(d[s])]).sum(axis=1) for d in loads.values()])
        out[s] *= base.sum() / (base * out[s].reindex(base.index)).sum()
    return out


def apply(df, factor):
    """Correct every load of one state that may be corrected."""
    out = df.copy()
    cols = [x for x in df if x != b.SOLAR and x not in separate(df)]
    out[cols] = df[cols].mul(factor.reindex(df.index), axis=0)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--fit", type=int, nargs="+", default=[2022])
    ap.add_argument("--factors", type=int, default=2022, help="year of the EIA sales multipliers")
    ap.add_argument("--apply", type=int, nargs="*", default=[])
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    loads = {y: calibrated(y, a.factors) for y in {*a.fit, *a.apply}}
    fitted = {y: loads[y] for y in a.fit}
    factor = by_state(fit(fitted), fitted)
    factor.astype("float32").to_parquet(OUT / f"{'_'.join(map(str, a.fit))}.parquet")
    print("multiplier over all hours\n", factor.stack().describe(percentiles=[.001, .01, .5, .99, .999]).round(3).to_string())
    folder = c.DATA / f"load_corrected/fit_{'_'.join(map(str, a.fit))}"
    folder.mkdir(parents=True, exist_ok=True)
    for y in a.apply:
        for s, df in loads[y].items():
            apply(df, factor[s]).drop(columns=b.SOLAR).astype("float32").to_parquet(folder / f"{y}_{s}.parquet")
