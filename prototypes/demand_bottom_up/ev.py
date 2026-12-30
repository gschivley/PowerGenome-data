"""Light-duty EV charging with a temperature adjustment.

Annual energy = registered vehicles (AFDC) x charging per vehicle implied by AEO2025. The hourly
pattern comes from NREL's TEMPO state profiles (local hour x weekday/weekend); its own 2012 weather
effect is averaged out and replaced by `efficiency_penalty`, driven by the local daily temperature.
"""

import duckdb
import numpy as np
import pandas as pd

import common as c
import stock

PHEV_SHARE = 0.4


def efficiency_penalty(t):
    """Energy per mile relative to about 21 C, for cabin conditioning, battery and air density.

    Piecewise linear through values typical of fleet telematics and of AAA's 2019 chamber tests with
    climate control on: +12% at 10 C, +30% at 0 C, +45% at -10 C, +60% at -20 C, +10% at 32 C,
    +17% at 38 C. An assumption to refine, not a fit.
    """
    return np.interp(t, [-25, -20, -10, 0, 10, 18, 24, 32, 38],
                     [1.65, 1.60, 1.45, 1.30, 1.12, 1.0, 1.0, 1.10, 1.17])


def tempo_profiles(model_year="2024"):
    """Average charging by state, local daytype and hour (weekday 0, day off 1), summing to 1/day."""
    cache = c.DATA / "tempo_profiles.parquet"
    if not cache.exists():
        df = duckdb.sql(f"""
            select state, time_est, sum(value) as mwh
            from '{c.RAW}/tempo/reference.parquet'
            where cast(tempo_project_model_years as varchar) = '{model_year}' group by 1, 2""").df()
        df.to_parquet(cache)
    df = pd.read_parquet(cache)
    # EST clock, hour beginning, 2012; keep it as the state's local clock hour.
    stamp = pd.DatetimeIndex(pd.to_datetime(df["time_est"]))
    stamp = stamp.tz_convert("UTC") if stamp.tz else stamp.tz_localize("Etc/GMT+5").tz_convert("UTC")
    out = {}
    for state, rows in df.groupby("state").indices.items():
        if state not in c.STATE_NAMES:
            continue
        local = stamp[rows].tz_convert(c.TZ[state])
        s = pd.Series(df["mwh"].to_numpy()[rows])
        p = s.groupby([(local.dayofweek >= 5).astype(int), local.hour]).mean()
        out[state] = p / p.groupby(level=0).sum().mean()
    return pd.DataFrame(out)


def shape(state, index):
    """(charging relative to an average hour at 21 C, temperature penalty alone)."""
    prof = tempo_profiles()["MD" if state == "DC" else state] * 24
    penalty = efficiency_penalty(c.weather(state)["t"].rolling(24, min_periods=1).mean().reindex(index))
    cal = c.calendar(index, state)
    key = pd.MultiIndex.from_arrays([cal["daytype"].clip(upper=1), cal["hour"]])
    hourly = prof.reindex(key).to_numpy()
    # Mean 1 over the hours asked for: a plain average of the two day types would count weekends as often as weekdays.
    return hourly / hourly.mean() * penalty, penalty


def load(year, index):
    """MW by state from the vehicles registered in `year`."""
    reg = c.ev_registrations(year)
    kwh = (reg["bev"] + PHEV_SHARE * reg["phev"]) * stock.ev_kwh_per_vehicle(PHEV_SHARE)
    shapes = {s: shape(s, index) for s in c.STATES}
    # Energy per vehicle is a national average, so normalize the penalty nationally, not by state:
    # cold states then use more per vehicle.
    mean = sum(kwh[s] / kwh.sum() * shapes[s][1].mean() for s in c.STATES)
    return pd.DataFrame({s: shapes[s][0] * kwh[s] / 1000 / len(index) / mean for s in c.STATES},
                        index=index)
