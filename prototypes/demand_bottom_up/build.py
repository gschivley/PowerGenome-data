"""Assemble hourly electricity demand by state and subsector.

    uv run python build.py 2023

Writes data/load/{year}_{state}.parquet: MW at the customer meter, UTC hour beginning, one column per
"sector|subsector". This is demand before rooftop solar, which PowerGenome treats as a generator.
`solar` exists only so that benchmark.py and calibrate.py can compare with metered load, which is net of it.
Nothing here uses EIA sales or EIA-930 load; benchmark.py compares with those, and calibrate.py
adjusts to them.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

import common as c
import data_centers
import dsgrid
import ev
import refrigeration
import shapes
import stock

COMMERCIAL_AEO = {"heating": ["heating"], "cooling": ["cooling"], "ventilation": ["ventilation"],
                  "water": ["water"], "lighting": ["lighting"], "refrigeration": ["refrigeration"]}


LED_FACTOR = 0.6  # street lighting energy now against dsgrid's 2012, for LED conversions


# How much of the simulated swing within each month to keep. dsgrid's industrial profiles follow assumed
# work schedules (steel uses six times as much on weekdays as on weekends and holidays), and ComStock's equipment
# stands in for loads that do not stop at night. Fitted to 2022 EIA-930 shapes outside outages; 2023
# tests them.
DAMPING = {"industrial": 0.2, "commercial|equipment": 0.2}
# California's businesses follow their simulated schedule in full. Chosen on 2022, tested on 2023, and also closer
# for Los Angeles and Sacramento, which are metered apart from California ISO. It makes other states worse.
STATE_DAMPING = {"CA": {"commercial|equipment": 1.0}}
# How much of the swing within each day to keep for the other building loads, cooling aside. The simulations swing
# more than metered load does nearly everywhere. Regional load cannot tell which of these uses is at fault, so they share
# one value, fitted to 2022 EIA-930 load outside outages without California; 2023 and 2024 test it.
DAY_SWING = 0.85
DAY_USES = [f"residential|{u}" for u in ("heating", "water", "cooking", "dishwasher", "dryer", "washer", "refrigerator",
                                         "freezer", "lighting", "television", "other")]
DAY_USES += [f"commercial|{u}" for u in ("heating", "ventilation", "water", "lighting")]


def damp_day(load):
    """Pull hourly loads toward their mean over the 24 hours around them, keeping DAY_SWING of the difference."""
    return DAY_SWING * load + (1 - DAY_SWING) * load.rolling(24, center=True, min_periods=12).mean()


def damp(df, state, raw=False):
    """Pull schedule-driven loads toward their monthly mean, by weather year, and other building loads toward their daily mean."""
    local = df.index.tz_convert(c.TZ[state])
    month = [local.year, local.month]
    df = df.copy()
    for prefix, keep in (DAMPING | STATE_DAMPING.get(state, {})).items():
        cols = [x for x in df if x.startswith(prefix)]
        df[cols] = keep * df[cols] + (1 - keep) * df[cols].groupby(month).transform("mean")
    cols = [x for x in DAY_USES if x in df and not raw]
    df[cols] = damp_day(df[cols].astype(float))
    return df


def available_states():
    return [s for s in c.STATES if all((c.DATA / f"buildings/{k}_{s}.parquet").exists()
                                       for k in ("res", "com"))]


@lru_cache(maxsize=None)
def customers(sector):
    s = c.eia_sales().query("sector == @sector")
    return s.pivot_table(index="year", columns="state", values="customers", aggfunc="mean")


def buildings(year, states, raw=False):
    """Uncalibrated simulated buildings run on `year` weather, scaled for customer growth since 2018."""
    keys = [(sector, s, year, raw) for sector in ("res", "com") for s in states]
    with ProcessPoolExecutor(6) as pool:
        out = dict(zip([k[:2] for k in keys], pool.map(_building, keys)))
    return out


def _building(key):
    sector, state, year, raw = key
    return building_load(shapes.Response(sector, state), c.hours(year), year, raw)


def building_load(model, index, year, raw=False):
    """MW by end use of one state's homes or businesses in `year` on the weather of `index`."""
    count = customers({"res": "residential", "com": "commercial"}[model.sector])[model.state]
    out = model.predict(index, raw) * count[year] / count[2018]
    if model.sector == "com":  # its state split is already of 2023
        out["refrigeration"] = refrigeration.load(model.state, index)
    return out


@lru_cache(maxsize=None)
def nonbuilding_profiles():
    """dsgrid shapes: mean by state, month, day type and hour, for each industry and other load."""
    frames = {}
    ind = pd.concat([dsgrid.read("industrial"), dsgrid.read("industrial_gaps")], axis=1)
    groups = {k: v[1] for k, v in stock.IND.items()}
    groups["other_manufacturing"] = stock.OTHER_MANUFACTURING
    codes = ind.columns.get_level_values(0)
    national = ind.T.groupby(level=0).sum().T.sum()
    share = {}
    emp = stock.employment()
    for g, prefixes in groups.items():
        mine = [k for k in national.index if k.startswith(tuple(prefixes.split()))]
        block = ind.loc[:, codes.isin(mine)]
        frames[g] = block.T.groupby(level=1).sum().T
        # State share: mean of dsgrid's 2012 split and 2023 employment, weighted by the energy of
        # each 4-digit industry.
        a = frames[g].sum().reindex(c.STATES).fillna(0)
        e = emp.reindex(mine).fillna(0)
        e = e.div(e.sum(axis=1).replace(0, np.nan), axis=0).fillna(0).mul(national[mine], axis=0)
        share[g] = 0.5 * a / a.sum() + 0.5 * e.sum() / e.sum().sum()
    for g, name in (("water_systems", "municipal_water"), ("rail", "trans_rail_hourly")):
        d = dsgrid.read(name)
        frames[g] = d.T.groupby(level=1).sum().T
        share[g] = frames[g].sum().reindex(c.STATES).fillna(0) / frames[g].sum().sum()
    d = dsgrid.read("outdoor_lighting")["roadway"]
    frames["street_lighting"], share["street_lighting"] = d, d.sum().reindex(c.STATES) / d.sum().sum()
    totals = {g: frames[g].sum().sum() / 1e6 for g in ("water_systems", "street_lighting")}
    return frames, share, totals


def profile(frame, state, index):
    """Average the 2012 shape by month, day type and local hour, and lay it on another year."""
    if state not in frame or not frame[state].any():  # no such load here; its share is zero
        return np.ones(len(index)) / len(index)
    cal = c.calendar(frame.index, state)
    mean = frame[state].groupby([cal["month"], cal["daytype"], cal["hour"]]).mean()
    cal = c.calendar(index, state)
    values = mean.reindex(pd.MultiIndex.from_frame(cal[["month", "daytype", "hour"]])).to_numpy()
    return values / values.sum()


def solar(year, state, index):
    """Small-scale PV, MW: ERA5 irradiance with a temperature derate, scaled by month so that `year`
    matches EIA's generation. `index` may cover other years: same panels, other weather."""
    def panel(when):
        w = c.weather(state).reindex(when)
        ghi = w["ghi"]
        return ghi * (1 - 0.004 * (w["t"] + 0.025 * ghi - 25)), c.calendar(when, state)["month"]
    shape, month = panel(c.hours(year))
    eia = c.solar_generation(year).get(state, pd.Series(0, range(1, 13)))
    rate = eia / shape.groupby(month).sum()
    shape, month = panel(index)
    return shape * month.map(rate).fillna(0)


# End uses that keep the energy of ResStock and ComStock. AEO's national totals for them are a third lower than the simulations'
# and than what state sales support; AEO still sets their growth after 2023 (project.py).
SIMULATED_LEVEL = ("heating", "cooling")


def build(year, states=None, raw=False, aeo=True):
    """Loads by state and the AEO scaling of building end uses. For corrections.py: `raw` leaves out the fitted shape settings of
    buildings, and without `aeo` every building end use stays at the simulations' own level."""
    states = states or available_states()
    index = c.hours(year)
    national = stock.national(year)
    bld = buildings(year, states, raw)
    if aeo and len(states) == len(c.STATES):
        def scale(sector, use, target):
            if use in SIMULATED_LEVEL:
                return 1.0
            return target / (sum(bld[sector, s][use].sum() for s in states) / 1e6)
    else:  # partial builds while data is missing keep the simulations' own totals
        def scale(sector, use, target):
            return 1.0
    frames, share, totals = nonbuilding_profiles()
    it, evs = data_centers.it_load(year), ev.load(year, index)
    # AEO's commercial "computing", "office", "cooking" and "other" cover data centers, water
    # systems, street lighting and everything ComStock calls equipment.
    com = national["commercial"]
    dc_twh = data_centers.LBNL_2023_TWH
    lighting_twh = totals["street_lighting"] * LED_FACTOR
    equipment = (com[["computing", "office", "cooking", "other"]].sum() - dc_twh
                 - totals["water_systems"] - lighting_twh)
    k = {("res", u): scale("res", u, t + (national["residential", "computers"] if u == "other" else 0))
         for u, t in national["residential"].items() if u != "computers"}
    k |= {("com", u): scale("com", u, com[a].sum()) for u, a in COMMERCIAL_AEO.items()}
    k["com", "equipment"] = scale("com", "equipment", equipment)
    out = {}
    for s in states:
        col = {}
        for sector, name in (("res", "residential"), ("com", "commercial")):
            for use, v in bld[sector, s].items():
                col[f"{name}|{use}"] = v * k[sector, use]
        for use, v in data_centers.load(s, index, it[s]).items():
            col[f"commercial|{use}"] = v
        for g, twh in (("water_systems", totals["water_systems"]), ("street_lighting", lighting_twh)):
            col[f"commercial|{g}"] = profile(frames[g], s, index) * share[g][s] * twh * 1e6
        for g, twh in national["industrial"].items():
            col[f"industrial|{g}"] = profile(frames[g], s, index) * share[g][s] * twh * 1e6
        col["transportation|rail"] = (profile(frames["rail"], s, index) * share["rail"][s]
                                      * national["transportation", "rail"] * 1e6)
        col["ev|light_duty"] = evs[s]
        out[s] = damp(pd.DataFrame(col, index=index), s, raw).astype("float32")
    return out, k


if __name__ == "__main__":
    folder = c.DATA / "load"
    folder.mkdir(exist_ok=True)
    for y in map(int, sys.argv[1:] or ["2023"]):
        result, factors = build(y)
        for s, df in result.items():
            if df.isna().any().any():
                raise ValueError(f"{s}: missing values in {df.columns[df.isna().any()].tolist()}")
            df.to_parquet(folder / f"{y}_{s}.parquet")
        (folder / f"scale_{y}.json").write_text(
            json.dumps({f"{a}|{b}": float(v) for (a, b), v in factors.items()}))
        print(y, len(result), "states; AEO / simulated by end use:")
        print(pd.Series(factors).round(2).to_string())
