"""How much of the building load comes from simulations and how much from corrections, for docs/corrections.md.

    uv run python corrections.py 2023    # needs correct.py output for the tests (correction/2022.parquet)

The model is rebuilt with its corrections added one at a time, and scored against metered load (EIA-930) and state sales each time:

  simulated    ResStock and ComStock energy and shapes on the year's weather, with customer growth. Nothing fitted to load or sales
  aeo          building end uses other than heating and cooling scaled to AEO2025's national totals
  shape        the settings fitted to 2022 hourly load: heating levels off, cooling lags, smaller daily swing
  sales        multipliers by state for heating, cooling and other uses, fitted to 2022 EIA sales
  hourly       the hourly correction learned from 2022 metered load: the finished model

`sales_only` goes from the simulations straight to the sales multipliers. Industry, vehicles and data centers are the same in every step until `sales`.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import benchmark as b
import build
import calibrate
import common as c
import correct
import eia930

FIT = 2022
STEPS = {"simulated": (True, False), "aeo": (True, True), "shape": (False, True)}


def built(job):
    year, raw, aeo = job
    return {s: d.astype(float).assign(**{b.SOLAR: -build.solar(year, s, d.index)}) for s, d in build.build(year, raw=raw, aeo=aeo)[0].items()}


def layers(year):
    """{step: {state: loads}}"""
    jobs = {(y, *v): None for v in STEPS.values() for y in ((year, FIT) if v != (True, True) else (year,))}
    with ProcessPoolExecutor(2) as pool:
        jobs = dict(zip(jobs, pool.map(built, jobs)))
    out = {k: jobs[year, *v] for k, v in STEPS.items()}
    def sales(raw, aeo):
        first = jobs[FIT, raw, aeo]
        lag = min((0, 0.25, 0.5), key=lambda x: calibrate.fit(first, FIT, x)[1])
        return calibrate.fit(first, FIT, lag)[0]
    f = sales(True, False)
    out["sales_only"] = {s: calibrate.apply(d, s, f, FIT) for s, d in out["simulated"].items()}
    f = sales(False, True)
    out["sales"] = {s: calibrate.apply(d, s, f, FIT) for s, d in out["shape"].items()}
    factor = pd.read_parquet(c.DATA / f"correction/{FIT}.parquet")
    out["hourly"] = {s: correct.apply(d, factor[s]) for s, d in out["sales"].items()}
    return out


def score(loads, year):
    m = b.monthly(loads, year).query("sector in ['residential', 'commercial']")
    a = m.groupby(["state"]).sum()
    t = pd.DataFrame({k: b.score(v) for k, v in b.hourly(loads, year).items()}).T
    return {"corr": t["corr"].median(), "shape_error": t["shape_nrmse_%"].median(), "top100_scaled": t["top100_scaled_%"].abs().mean(),
            "energy_error": t["energy_%"].abs().median(), "state_year_error": 100 * (a["model"] / a["eia"] - 1).abs().mean(),
            "state_month_error": 100 * (m.groupby(["state", "month"]).sum().pipe(lambda x: x["model"] / x["eia"]) - 1).abs().mean()}


def energy(loads):
    uses = [f"{s}|{u}" for s in ("residential", "commercial") for u in ("heating", "cooling")]
    return pd.DataFrame({s: d[uses].sum() / 1e6 for s, d in loads.items()}).T


if __name__ == "__main__":
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2023
    x = layers(year)
    t = pd.DataFrame({k: score(v, year) for k, v in x.items()}).T
    e = {k: energy(v) for k, v in x.items()}
    t = t.join(pd.DataFrame({k: v.sum() for k, v in e.items()}).T)
    print(t.round(3).to_string())
    t.to_csv(c.RESULTS / f"corrections_{year}.csv")
    net = (e["hourly"] / e["simulated"])
    net.to_csv(c.RESULTS / f"corrections_by_state_{year}.csv")
    w = e["simulated"]
    print("finished / simulated energy by state\n", net.describe(percentiles=[.1, .5, .9]).round(2).to_string())
    print("sum:", (e["hourly"].sum() / w.sum()).round(2).to_dict())
    print(net.round(2).to_string())
