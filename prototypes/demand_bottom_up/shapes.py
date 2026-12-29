"""Weather response of building end uses, learned from NREL's building simulations.

This is EER's approach (regressions trained on building simulations, then run on other weather),
with state-level ResStock/ComStock in place of its older city-level simulations.

For each state, weather-sensitive end use, local clock hour and day type, hourly MWh is a
non-negative combination of hinges in temperature and its 6 h and 24 h smoothed values, plus humidity,
sun and wind terms. Non-negative hinges make the response monotone (colder never means less heating)
and continue in a straight line beyond the weather it was trained on. A hinge needs MIN_HOURS of
training data past its knot, or its slope is arbitrary: without that rule Florida's August 2023 cooling
came out three times the 2018 peak. End uses without a weather
response keep their simulated mean by month, day type and hour.
"""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import common as c

GROUPS = {
    "res": {
        "heating": "heating heating_hp_bkup heating_hp_bkup_fa",
        "cooling": "cooling", "fans": "heating_fans_pumps cooling_fans_pumps",
        "water": "hot_water hot_water_solar_th", "refrigerator": "refrigerator",
        "freezer": "freezer", "dryer": "clothes_dryer", "washer": "clothes_washer",
        "dishwasher": "dishwasher", "cooking": "range_oven", "television": "television",
        "lighting": "lighting_exterior lighting_garage lighting_interior",
        "other": "plug_loads ceiling_fan mech_vent permanent_spa_heat permanent_spa_pump "
                 "pool_heater pool_pump well_pump"},
    "com": {
        "heating": "heating", "cooling": "cooling heat_rejection",
        "ventilation": "fans pumps heat_recovery", "water": "water_systems",
        "lighting": "interior_lighting exterior_lighting", "refrigeration": "refrigeration",
        "equipment": "interior_equipment"}}
# End uses fitted on weather, and which side of the response each may use.
WEATHER_USES = {"res": {"heating": "cold", "cooling": "hot", "fans": "both", "water": "both"},
                "com": {"heating": "cold", "cooling": "hot", "ventilation": "both"}}
MIN_HOURS = 15  # training hours past a knot, per clock hour and day type (with its neighbours)
NEIGHBOUR = 0.4  # weight of the clock hours on either side
RIDGE = 0.02
# Simulated homes all heat harder and harder as it gets colder; metered load levels off. Heating is
# raised to this power around its annual mean, keeping 2018 energy. Fitted to 2022 EIA-930 winter load
# outside outages, where 0.65 to 0.8 fit about equally well; 2023 tests it.
HEATING_POWER = 0.7
# Metered cooling load trails the simulations: they run high in late morning and low from 9 pm to midnight
# in nearly every region. Cooling is smoothed over the hours before (exponential, half-life in hours).
# Fitted to 2022 EIA-930 load outside outages; 2023 tests it.
COOLING_LAG = {"res": 1.5, "com": 0.5}
COLD_KNOTS, HOT_KNOTS = (18, 13, 8, 2, -5, -12), (12, 16, 20, 24, 28, 32)


def simulated(sector, state, year=2018, folder=None):
    folder = c.DATA / (folder or ("buildings" if year == 2018 else f"buildings{year}"))
    df = pd.read_parquet(folder / f"{sector}_{state}.parquet")
    use = df.columns.str.split("|").str[0]
    known = {u: g for g, us in GROUPS[sector].items() for u in us.split()}
    lost = set(use) - set(known) - {"ev_charging"}
    if lost:
        raise ValueError(f"unmapped end uses in {sector} {state}: {lost}")
    keep = use != "ev_charging"  # EVs are modelled separately
    return df.loc[:, keep].T.groupby([known[u] for u in use[keep]]).sum().T


def design(w, index, side):
    """Regressors for the hours in `index` (all non-negative)."""
    ema6, ema24 = w["t"].ewm(halflife=6).mean(), w["t"].ewm(halflife=24).mean()
    x = {"const": pd.Series(1.0, w.index)}
    if side in ("cold", "both"):
        x |= {f"c{k}": (k - w["t"]).clip(lower=0) for k in COLD_KNOTS}
        x |= {f"c6_{k}": (k - ema6).clip(lower=0) for k in (15, 0)}
        x |= {f"c24_{k}": (k - ema24).clip(lower=0) for k in (16, 2)}
        x["wind"] = w["ws"] * (15 - w["t"]).clip(lower=0) / 10
        x["dark"] = (800 - w["ghi"]).clip(lower=0) / 800 * (15 - w["t"]).clip(lower=0) / 10
    if side in ("hot", "both"):
        x |= {f"h{k}": (w["t"] - k).clip(lower=0) for k in HOT_KNOTS}
        x |= {f"h6_{k}": (ema6 - k).clip(lower=0) for k in (18, 26)}
        x |= {f"h24_{k}": (ema24 - k).clip(lower=0) for k in (16, 24)}
        x["humid"] = (w["hr"] - 9).clip(lower=0) * (w["t"] > 16)
        x["sun"] = w["ghi"] / 100 * (w["t"] - 14).clip(0, 10) / 10
    return pd.DataFrame(x).reindex(index)


def _cells(index, state):
    cal = c.calendar(index, state)
    return (cal["daytype"].clip(upper=1) * 24 + cal["hour"]).to_numpy()  # weekday / day off


def fit_cells(x, y, cells):
    """Non-negative coefficients for each of the 48 day-type and clock-hour cells."""
    coef, hinge = np.zeros((48, x.shape[1])), np.arange(x.shape[1]) > 0
    for k in np.unique(cells):
        day, hour = divmod(k, 24)
        weight = np.zeros(len(y))
        weight[cells == k] = 1
        weight[np.isin(cells, [day * 24 + (hour + d) % 24 for d in (-1, 1)])] = NEIGHBOUR
        rows = weight > 0
        a, w = x[rows], np.sqrt(weight[rows])
        ok = ~hinge | ((a > 0).sum(axis=0) >= MIN_HOURS)
        a = a[:, ok]
        ridge = RIDGE * np.sqrt((w @ w) * (a ** 2).mean(axis=0)) * hinge[ok]
        coef[k, ok] = nnls(np.vstack([a * w[:, None], np.diag(ridge)]),
                           np.concatenate([y[rows] * w, np.zeros(ok.sum())]), maxiter=5000)[0]
    return coef


class Response:
    """Hourly response of one state's buildings, by end use."""

    def __init__(self, sector, state, year=2018, folder=None, uses=None):
        self.sector, self.state = sector, state
        sim = simulated(sector, state, year, folder)
        # Refrigeration has its own model (refrigeration.py).
        sim = sim[uses] if uses else sim.drop(columns="refrigeration", errors="ignore")
        w = c.weather(state)
        cells = _cells(sim.index, state)
        self.coef, self.profile = {}, {}
        for use, side in WEATHER_USES[sector].items():
            if use not in sim:
                continue
            x, y = design(w, sim.index, side).to_numpy(), sim[use].to_numpy(dtype=float)
            self.coef[use] = side, fit_cells(x, y, cells)
        if "heating" in sim:
            h = sim["heating"].clip(lower=0)
            self.heating_mean = h.mean()
            if self.heating_mean > 0:
                self.heating_gain = h.sum() / ((h / self.heating_mean) ** HEATING_POWER).sum()
        cal = c.calendar(sim.index, state)
        for use in sim.columns.difference(list(self.coef)):
            self.profile[use] = sim[use].groupby([cal["month"], cal["daytype"], cal["hour"]]).mean()

    def predict(self, index, raw=False):
        """MW by end use. `raw` leaves out the heating levelling and cooling lag, to compare with simulations."""
        w, cells = c.weather(self.state), _cells(index, self.state)
        out = {}
        for use, (side, coef) in self.coef.items():
            out[use] = np.einsum("ij,ij->i", design(w, index, side).to_numpy(), coef[cells])
        cal = c.calendar(index, self.state)
        key = pd.MultiIndex.from_frame(cal[["month", "daytype", "hour"]])
        for use, prof in self.profile.items():
            out[use] = prof.reindex(key).to_numpy()
        df = pd.DataFrame(out, index=index)
        if df.isna().any().any():
            raise ValueError(f"{self.sector} {self.state}: gaps in the profile")
        if "heating" in df and not raw and self.heating_mean > 0:
            df["heating"] = self.heating_gain * (df["heating"] / self.heating_mean) ** HEATING_POWER
        if "cooling" in df and not raw:
            df["cooling"] = df["cooling"].ewm(halflife=COOLING_LAG[self.sector]).mean()
        return df


def score(sim, pred):
    err = pred - sim
    top = sim.nlargest(100).index
    return {"energy_err": err.sum() / sim.sum(), "nrmse": (err ** 2).mean() ** 0.5 / sim.mean(),
            "corr": sim.corr(pred), "peak_err": pred.max() / sim.max() - 1,
            "top100_err": pred[top].sum() / sim[top].sum() - 1}


def test_other_year(states, year=2012):
    """Fit on 2018 weather, predict the same buildings simulated on another year's weather."""
    rows = []
    for state in states:
        for sector in ("res", "com"):
            if not (c.DATA / f"buildings{year}/{sector}_{state}.parquet").exists():
                continue
            sim = simulated(sector, state, year).drop(columns="refrigeration", errors="ignore")
            pred = Response(sector, state).predict(sim.index, raw=True)
            for use in [*WEATHER_USES[sector], "total"]:
                a, b = ((sim.sum(axis=1), pred.sum(axis=1)) if use == "total"
                        else (sim[use], pred[use]))
                rows.append({"state": state, "sector": sector, "use": use,
                             "twh": a.sum() / 1e6} | score(a, b))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(test_other_year(sys.argv[1:] or ["MN", "FL", "NY"]).round(3).to_string())
