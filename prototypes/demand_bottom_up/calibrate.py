"""Adjust end uses to EIA state sales in one year and test on another.

    uv run python calibrate.py --fit 2022 --apply 2022 2023

For each state and sector, monthly EIA sales (rooftop solar and outage losses added back) are fitted
with three multipliers: heating, cooling and everything else. Industry gets one. The multipliers are
pulled toward a common value so that a month-to-month wobble cannot turn into a large change in
heating or cooling. Months in which outages cost more than MAX_LOST of a state's energy are left
out: billing data then depend on how the lost energy is estimated.

EIA-930 hourly demand is not used here. (build.DAMPING was set with 2022's; 2023 is the test year.) Results go to
data/load_calibrated.
"""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

import benchmark as b
import common as c

MAX_LOST = 0.01
RIDGE = 0.15  # penalty on multipliers that differ from the sector's overall factor
BOUNDS = (0.4, 2.5)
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
            p = monthly_parts(df, s, sector, year, lag)
            y = eia[s, sector].reindex(p.index) + p["lost"] - p["fixed"]
            x = p.drop(columns=["fixed", "lost"])
            ok = x.notna().all(axis=1) & (p["lost"] <= MAX_LOST * eia[s, sector].reindex(p.index))
            x, y = x[ok], y[ok]
            bounds = INDUSTRY_BOUNDS if sector == "industrial" else BOUNDS
            overall = float(np.clip(y.sum() / x.to_numpy().sum(), *bounds))
            size = x.mean()
            penalty = RIDGE * np.sqrt(len(x)) * np.diag(size)
            a = np.vstack([x.to_numpy(), penalty])
            t = np.concatenate([y, penalty @ np.full(x.shape[1], overall)])
            k = lsq_linear(a, t, bounds=bounds).x
            factors[s, sector] = dict(zip(x.columns, k))
            resid.append(((x.to_numpy() @ k - y) / eia[s, sector].mean()).rename((s, sector)))
    r = pd.concat(resid, axis=1).drop(index=1, errors="ignore")  # January, for a fair lag comparison
    return factors, float((r ** 2).mean().mean() ** 0.5)


def apply(df, state, factors):
    out = df.copy()
    for sector in ("residential", "commercial", "industrial"):
        for g, cols in groups(df, sector).items():
            out[cols] *= factors[state, sector][g]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=int, default=2022)
    ap.add_argument("--apply", type=int, nargs="+", default=[2022, 2023])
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
    folder = c.DATA / "load_calibrated"
    folder.mkdir(exist_ok=True)
    for y in a.apply:
        for s, df in (loads if y == a.fit else b.load(y)).items():
            apply(df, s, factors).astype("float32").to_parquet(folder / f"{y}_{s}.parquet")
