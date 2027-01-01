"""Adjust end uses to EIA state sales in one year and test on another.

    uv run python calibrate.py --fit 2022 --apply 2022 2023 2024    # for tests: data/load_calibrated/fit_2022
    uv run python calibrate.py --fit 2023                           # for project.py: results/factors_2023.csv only

For each state and sector, monthly EIA sales (rooftop solar and outage losses added back) are fitted
with three multipliers: heating, cooling and everything else. Industry gets one. Heating and cooling are pulled
toward 1, the energy ResStock and ComStock simulate, and the rest toward the sector's overall factor, so that a
month-to-month wobble cannot turn into a large change in heating or cooling. Industry also takes the average seasonal pattern of EIA's industrial sales over
SEASON_YEARS years, which carries irrigation pumping (July is 1.6 times the mean month in Idaho). Months in which outages cost more than MAX_LOST of a state's energy are left
out: billing data then depend on how the lost energy is estimated.

EIA-930 hourly demand is not used here. (It set the shape settings in build.py and shapes.py, on 2022; 2023 and 2024 are the test years.) docs/calibration.md describes the method.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

import benchmark as b
import common as c

MAX_LOST = 0.01
# Penalty on multipliers that differ from 1 (heating, cooling) or from the sector's overall factor (base). 0.6 scored best on 2022.
RIDGE = {"heating": 0.6, "cooling": 0.6, "base": 0.15}
BOUNDS = (0.4, 2.5)
SEASON_YEARS = 5
INDUSTRY_BOUNDS = (0.05, 10)  # one factor per state, and the state split it corrects is weak


def groups(df, sector):
    """Monthly-fit components of one sector: {name: columns}."""
    cols = [x for x in df.columns if x.startswith(sector + "|")]
    if sector not in ("residential", "commercial"):
        return {"base": cols}
    heat = [x for x in cols if x.endswith("|heating")]
    cool = [x for x in cols if x.endswith("|cooling")]
    fixed = [x for x in cols if "data_center" in x]  # from the EPRI/LBNL inventory; not adjusted
    return {"heating": heat, "cooling": cool,
            "base": [x for x in cols if x not in heat + cool + fixed]}


def industry_season(state, year):
    """Industrial load per day by month against the year's mean, average of the years up to `year`."""
    s = c.eia_sales().query("state == @state and sector == 'industrial' and @year - @SEASON_YEARS < year <= @year")
    s = s.set_index(["year", "month"])["mwh"].unstack()
    if s.empty or not (s.sum(axis=1) > 0).all():  # DC reports almost none
        return pd.Series(1.0, range(1, 13))
    days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    return (s.div(s.sum(axis=1), axis=0) * days.sum() / days).mean()


def add_season(df, state, year):
    """Replace the seasonal pattern of industrial load (dsgrid's is nearly flat) with EIA's."""
    cols = [x for x in df if x.startswith("industrial|")]
    local = df.index.tz_convert(c.TZ[state])
    total = df[cols].sum(axis=1)
    now = total.groupby(local.month).transform("mean") / total.mean()
    out = df.copy()
    out[cols] = df[cols].mul(local.month.map(industry_season(state, year)) / now, axis=0)
    return out


def monthly_parts(df, state, sector, year, lag):
    month = df.index.tz_convert(c.TZ[state]).month
    parts = pd.DataFrame({g: df[cols].sum(axis=1) for g, cols in groups(df, sector).items()})
    sales = b.by_sector(df, state, year)[sector]
    parts["fixed"] = sales - parts.sum(axis=1)  # EVs, data centers, rooftop solar
    parts["lost"] = b.lost_energy(b.by_sector(df, state, year), state, year).get(sector, 0.0)
    m = parts.groupby(month).sum() / 1e6
    # Bills are read through the month, so part of a month's sales is the previous month's use.
    return (1 - lag) * m + lag * m.shift(1) if lag else m


def fit(loads, year, lag):
    eia = c.eia_sales().query("year == @year").set_index(["state", "sector", "month"])["mwh"].sort_index() / 1e6
    factors, resid = {}, []
    for s, df in loads.items():
        for sector in ("residential", "commercial", "industrial"):
            p = monthly_parts(df if sector != "industrial" else add_season(df, s, year), s, sector, year, lag)
            y = eia[s, sector].reindex(p.index) + p["lost"] - p["fixed"]
            x = p.drop(columns=["fixed", "lost"])
            ok = x.notna().all(axis=1) & (p["lost"] <= MAX_LOST * eia[s, sector].reindex(p.index))
            x, y = x[ok], y[ok]
            bounds = INDUSTRY_BOUNDS if sector == "industrial" else BOUNDS
            overall = float(np.clip(y.sum() / x.to_numpy().sum(), *bounds))
            penalty = np.sqrt(len(x)) * np.diag(x.mean() * [RIDGE[g] for g in x])
            target = [overall if g == "base" else 1.0 for g in x]
            a = np.vstack([x.to_numpy(), penalty])
            t = np.concatenate([y, penalty @ target])
            k = lsq_linear(a, t, bounds=bounds).x
            factors[s, sector] = dict(zip(x.columns, k))
            resid.append(((x.to_numpy() @ k - y) / eia[s, sector].mean()).rename((s, sector)))
    r = pd.concat(resid, axis=1).drop(index=1, errors="ignore")  # January, for a fair lag comparison
    return factors, float((r ** 2).mean().mean() ** 0.5)


def apply(df, state, factors, year):
    """Multipliers and industrial season fitted on `year`."""
    out = add_season(df, state, year)
    for sector in ("residential", "commercial", "industrial"):
        for g, cols in groups(df, sector).items():
            out[cols] *= factors[state, sector][g]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=int, default=2022)
    ap.add_argument("--apply", type=int, nargs="*", default=[], help="years to write loads for; projections need none")
    a = ap.parse_args()
    loads = b.load(a.fit)
    trials = {lag: fit(loads, a.fit, lag) for lag in (0, 0.25, 0.5)}
    print("monthly residual (share of mean) by billing lag:", {k: round(v[1], 4) for k, v in trials.items()})
    lag = min(trials, key=lambda k: trials[k][1])
    factors = trials[lag][0]
    c.RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame(factors).T.rename_axis(["state", "sector"])
    table.to_csv(c.RESULTS / f"factors_{a.fit}.csv")
    print(f"lag {lag}; multipliers:")
    print(table.groupby("sector").describe(percentiles=[.1, .5, .9]).T.unstack().round(2).to_string())
    folder = c.DATA / f"load_calibrated/fit_{a.fit}"
    folder.mkdir(parents=True, exist_ok=True)
    for y in a.apply:
        for s, df in (loads if y == a.fit else b.load(y)).items():
            apply(df, s, factors, a.fit).drop(columns=b.SOLAR).astype("float32").to_parquet(folder / f"{y}_{s}.parquet")
