"""Test the formula for new efficient data centers against measured sites. Nothing here sets a parameter.

    uv run python data_center_check.py

- Google's US campuses, PUE by quarter of 2023 and 2024 (inputs/google_campus_pue.csv), against the formula on the state's weather.
  Most cool by evaporation; Storey County, Nevada behaves like an air-cooled site.
- NREL's Energy Systems Integration Facility, PUE and weather every minute (https://data.nlr.gov/submissions/300; put the two
  parquet files in data/raw/esif). Liquid cooled with warm water and no chillers: about the best that can be done.
"""

import numpy as np
import pandas as pd

import common as c
import data_centers

AIR = ["Storey County, Nevada"]


def campuses():
    """Measured and modeled PUE by campus and quarter, averaged over years with all four quarters."""
    d = pd.read_csv(c.HERE / "inputs/google_campus_pue.csv", comment="#")
    d = d[d.groupby(["campus", "year"])["pue"].transform("size") == 4]
    out = []
    for (campus, state), g in d.groupby(["campus", "state"]):
        w = c.weather(state).tz_convert(c.TZ[state])
        p = data_centers.efficient_pue(w, 0.0 if campus in AIR else 1.0)
        model = p.groupby([p.index.year, p.index.quarter]).mean()
        out.append(g.assign(model=[model[k] for k in zip(g["year"], g["quarter"])]))
    return pd.concat(out).groupby(["campus", "quarter"])[["pue", "model"]].mean().unstack()


def esif():
    """Hourly PUE of NREL's facility by wet-bulb temperature, 2019-2023, with the formula for an evaporative site."""
    folder = c.RAW / "esif"
    parts = ["cooling_kw", "hvac_kw", "pump_kw", "plug_and_light_kw"]
    p = pd.read_parquet(next(folder.glob("*PUE.parquet"))).set_index("ts").sort_index()["2019":"2023"]
    w = pd.read_parquet(next(folder.glob("*outside.parquet"))).set_index("ts").sort_index()["2019":"2023"]
    p = p[(p["it_power_kw"] > 300) & (p[parts] >= 0).all(axis=1) & (p[parts] < 500).all(axis=1)]
    p = p[["it_power_kw", *parts]].resample("h").mean()
    w = w[["outdoor_air_temp", "outdoor_air_humidity"]]
    w = w[(w["outdoor_air_temp"] > -25) & (w["outdoor_air_humidity"] > 1)].resample("h").mean()
    t, rh = (w["outdoor_air_temp"] - 32) / 1.8, w["outdoor_air_humidity"]
    d = pd.DataFrame({"t": t, "twb": c.wet_bulb(t, rh), "pue": 1 + p[parts].sum(axis=1) / p["it_power_kw"]}).dropna()
    d["model"] = data_centers.efficient_pue(d, 1.0)
    return d.groupby(pd.cut(d["twb"], [-30, 0, 8, 12, 16, 20, 30]), observed=True).agg(
        hours=("pue", "size"), pue=("pue", "mean"), model=("model", "mean"))


if __name__ == "__main__":
    x = campuses()
    print(x.round(3).to_string())
    swing = pd.DataFrame({k: x[k][3] - x[k][1] for k in ("pue", "model")})
    print("\nthird minus first quarter\n", swing.round(3).to_string())
    evap = swing.drop(index=AIR)
    print("\nevaporative campuses:", len(evap), "mean PUE", x.drop(index=AIR).mean().unstack(0).mean().round(3).to_dict(),
          "mean swing", evap.mean().round(3).to_dict(), "correlation of swings", round(evap.corr().iloc[0, 1], 2))
    if (c.RAW / "esif").exists():
        print("\nNREL facility by wet-bulb temperature\n", esif().round(4).to_string())
