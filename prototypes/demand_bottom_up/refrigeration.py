"""Commercial refrigeration: supermarkets and walk-ins respond to outdoor temperature, equipment indoors does not.

    uv run python refrigeration.py    # refits RESPONSE and tests it on 2012 weather

Compressors work harder as it gets hotter where they release heat. Supermarket racks and walk-ins do that
outdoors. Reach-ins, vending machines, beverage coolers, ice machines and prep tables do it inside the building,
which is held at a steady temperature. Shares of energy are from Navigant's 2009 study for DOE (Table 3-1).

ComStock is used for the response only, with one national function for each kind of equipment:
- its state totals are noisy samples, simulate 30 TWh of AEO's 104, and leave grocery stores out of California;
- its loads drop at midnight and noon in every state at once (at other hours in the 2012 release), as if all stores
  defrosted together. Load here has no pattern by clock hour other than temperature's.
States share each kind of equipment by 2023 employment (QCEW) or households.
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import common as c
import stock

SHARE = {"supermarket": 0.56, "walk_in": 0.12, "indoor": 0.32}
# Load relative to a day below 0 C: rise per degree above each knot (C). Fitted to ComStock 2025 R3, 2018 weather.
RESPONSE = {"supermarket": {0: 0.0037, 10: 0.0058, 15: 0.0029}, "walk_in": {0: 0.0010, 15: 0.0152, 20: 0.0088}, "indoor": {}}
LAG = {"supermarket": 6}  # half-life in hours of the temperature that stores follow; walk-ins follow the hour's
KNOTS = (0, 5, 10, 15, 20, 25, 30)


def temperature(kind, state, index):
    t = c.weather(state)["t"]
    return (t.ewm(halflife=LAG[kind]).mean() if kind in LAG else t).reindex(index)


def relative(kind, t):
    """Load at temperature `t` against load below 0 C."""
    return 1 + sum(slope * np.clip(t - knot, 0, None) for knot, slope in RESPONSE[kind].items())


def split():
    """Share of each kind of equipment by state, before the effect of climate."""
    homes = c.eia_sales().query("sector == 'residential' and year == 2023").groupby("state")["customers"].mean()
    size = {"supermarket": stock.food_employment("445"), "walk_in": stock.food_employment("722"), "indoor": homes}
    return pd.DataFrame(size).reindex(c.STATES).apply(lambda x: x / x.sum())


def load(state, index):
    """MW for 100 TWh a year nationally at the same temperature everywhere; build.py scales it to AEO."""
    part = split().loc[state]
    # Relative to 15 C, so that hot states use more for the same equipment.
    return sum(SHARE[k] * part[k] * relative(k, temperature(k, state, index)) / relative(k, 15.0)
               for k in SHARE) * 100e6 / 8766


def simulated(state, kind, year=2018):
    """ComStock's hourly load of grocery stores, or of the other buildings, which have only walk-ins."""
    df = pd.read_parquet(c.DATA / f"buildings{'' if year == 2018 else year}/com_{state}.parquet").astype(float)
    cols = [x for x in df if x.startswith("refrigeration|") and x.endswith("|grocery") == (kind == "supermarket")]
    return df[cols].sum(axis=1)


def fit(kind):
    """One response for all states, each free to have its own level."""
    x, y = [], []
    for s in c.STATES:
        load = simulated(s, kind)
        if load.sum() > 0:
            t = temperature(kind, s, load.index).to_numpy()
            x.append(np.column_stack([np.ones(len(t)), *[np.clip(t - k, 0, None) for k in KNOTS]]))
            y.append((load / load.mean()).to_numpy())
    level = np.ones(len(x))
    for _ in range(10):  # alternate between the shared response and each state's level
        coef = nnls(np.vstack(x), np.concatenate([a * b for a, b in zip(y, level)]))[0]
        coef /= coef[0]
        level = np.array([(a @ coef).mean() for a in x])
    return dict(zip(KNOTS, coef[1:].round(4)))


def daily_fit(kind, state, year):
    """(daily correlation, simulated and modelled rise in % per C above 15 C)."""
    sim = simulated(state, kind, year)
    if sim.sum() == 0:
        return None
    t = c.weather(state)["t"].reindex(sim.index)
    d = pd.DataFrame({"sim": sim / sim.mean(), "model": relative(kind, temperature(kind, state, sim.index)), "t": t}).groupby(sim.index.floor("D")).mean()
    d["model"] /= d["model"].mean()
    warm = d[d["t"] > 15]
    return d["sim"].corr(d["model"]), *(100 * np.polyfit(warm["t"], warm[k], 1)[0] for k in ("sim", "model"))


if __name__ == "__main__":
    for k in ("supermarket", "walk_in"):
        print(k, "refitted", {a: float(b) for a, b in fit(k).items() if b}, "in use", RESPONSE[k])
        for y, states in ((2018, c.STATES), (2012, ("MN", "FL", "NY"))):
            r = pd.DataFrame({s: v for s in states if (v := daily_fit(k, s, y))}, index=["corr", "sim", "model"]).T
            if len(r):
                print(y, f"{len(r)} states, daily", r.median().round(3).to_dict(), "lowest corr", round(r["corr"].min(), 3))
    now = split()
    total = sum(now[k] * v for k, v in SHARE.items())
    print("% of the nation:", (100 * total).round(1).sort_values(ascending=False).head(8).to_dict())
