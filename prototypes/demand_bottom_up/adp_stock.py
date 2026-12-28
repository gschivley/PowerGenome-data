"""Build scenarios/eer_current_policy from the stock EER published for its 2024 Annual Decarbonization Perspective.

    uv run --with python-calamine python adp_stock.py ADP2024_detailed_output_data.xlsx

EER publishes no stock with the profiles ReEDS uses. ADP 2024 has stock by state, and its Current Policy
scenario is the closest to the ReEDS default (IRA low): 6,776 TWh in 2050 against 6,451. Run project.py
for the reference case first; the water heating step reads it.

heating.csv             Homes with heat pumps, hybrids included. States start at ResStock's share in 2025 and
                        reach EER's in 2050. `from_resistance` is EER's loss of resistance heat over its
                        gain in heat pumps.
commercial_heating.csv  EER's growth in commercial heating electricity since 2025, split between heat pumps
                        and electric boilers or furnaces by the growth of each in its stock.
end_uses.csv            Home water heaters: electric units and their heat pump share, replacing AEO's, which
                        assumes far more heat pump water heaters.
evs.csv                 Cars and passenger trucks with EER's energy per vehicle.
trucks.csv              EER's energy of all other electric road vehicles by type.

Data centers, industry, cooling and everything else stay at AEO2025 Reference.
"""

import sys

import numpy as np
import pandas as pd

import common as c
import ev
import scenario

SCENARIO, NAME = "CURRENT POLICY", "eer_current_policy"
YEARS = list(scenario.PLANNING_YEARS)
WATER_RATIO = 2.9  # electricity per resistance / heat pump water heater, fitted to EER's energy and stock
COMMERCIAL_COP = 3.3  # assumed, only to split EER's commercial heating growth between equipment types
LIGHT = ["passenger car", "passenger truck"]
TRUCKS = {"light_commercial_twh": ["light-commercial truck", "motorcycle"],
          "medium_twh": ["single unit short-haul truck", "refuse truck", "motor home", "other bus"],
          "regional_twh": ["combination short-haul truck"],
          "long_haul_twh": ["combination long-haul truck", "single unit long-haul truck"],
          "transit_bus_twh": ["transit bus"], "school_bus_twh": ["school bus"]}


def sheet(path, name):
    return pd.read_excel(path, sheet_name=name, header=None, engine="calamine")


def tidy(raw, scenario_row, first):
    """Rows of a sheet with a scenario and year header, for SCENARIO and the planning years."""
    names = raw.iloc[scenario_row, first:].ffill()
    years = pd.to_numeric(raw.iloc[scenario_row + 1, first:], errors="coerce")
    keep = names.index[(names == SCENARIO) & years.isin(YEARS)]
    if len(keep) != len(YEARS):
        raise ValueError(f"expected one column per planning year, found {len(keep)}")
    d = raw.loc[scenario_row + 2:, [1, 3, 4, *keep]]
    d.columns = ["subsector", "tech", "state", *years[keep].astype(int)]
    return d.assign(state=d["state"].map(STATE)).dropna(subset=["state"])


STATE = {v.lower(): k for k, v in c.STATE_NAMES.items()}


def kind(tech):
    if "Gas Heat Pump" in tech:
        return "other"
    if "Heat Pump" in tech or "ASHP" in tech:
        return "heat_pump"
    return "resistance" if "Electric" in tech and "Hybrid" not in tech and "Solar" not in tech else "other"


def by_kind(stock, subsector):
    """{kind: units by state and planning year}."""
    d = stock[stock["subsector"] == subsector]
    g = d.groupby([d["tech"].map(kind), "state"])[YEARS].sum().astype(float)
    return {k: g.loc[k].reindex(c.STATES) for k in ("heat_pump", "resistance", "other")}


def energy(path):
    """TWh by (subsector, state) and planning year."""
    d = sheet(path, "Final energy demand")
    top = d.index[d[2] == "electricity"][0]
    header = d.loc[:top - 1]
    col = [k for k in d if (header[k] == SCENARIO).any()]
    if len(col) != 1:
        raise ValueError(f"expected one {SCENARIO} column, found {col}")
    d = d[(d[2] == "electricity") & d[5].isin(YEARS)]
    if set(d[3].str.lower()) != {"mmbtu"}:
        raise ValueError(f"unexpected units {d[3].unique()}")
    d = d.assign(subsector=d[1], state=d[4].map(STATE), year=d[5].astype(int),
                 twh=d[col[0]].astype(float) * 0.29307107e-6)
    return d.pivot_table(index=["subsector", "state"], columns="year", values="twh", aggfunc="sum")[YEARS]


def home_heating(stock):
    n = by_kind(stock, "residential space heating")
    total = sum(n.values())
    hp, res = n["heat_pump"] / total, n["resistance"] / total
    now = scenario.reference()["heating"].set_index(["state", "planning_year"])["heat_pump_share"].unstack()
    gap = now[2025] - hp[2025]
    share = pd.DataFrame({y: hp[y] + gap * (2050 - y) / 25 for y in YEARS}).clip(0, 1)
    lost = ((res[2025] - res[2050]) / (hp[2050] - hp[2025])).clip(0, 1)
    return stack(heat_pump_share=share, from_resistance=pd.DataFrame({y: lost for y in YEARS}))


def commercial_heating(stock, twh):
    n = by_kind(stock, "commercial space heating")
    total = sum(n.values())
    gain = {k: (n[k] / total).sub(n[k][2025] / total[2025], axis=0).clip(lower=0) for k in n}
    hp, res = gain["heat_pump"] / COMMERCIAL_COP, gain["resistance"]
    part = (hp / (hp + res)).fillna(0)
    e = twh.loc["commercial space heating"].reindex(c.STATES)
    added = e.sub(e[2025], axis=0).clip(lower=0)
    return stack(heat_pump_twh=added * part, resistance_twh=added * (1 - part))


def water_heating(stock):
    """Energy relative to AEO's, both measured from 2025."""
    n = by_kind(stock, "residential water heating")
    use = n["resistance"] + n["heat_pump"] / WATER_RATIO
    ref = pd.DataFrame({y: {s: pd.read_parquet(c.DATA / f"projections/aeo_data_centers/{s}_{y}.parquet",
                                               columns=["residential_water"]).iloc[:, 0].sum()
                            for s in c.STATES} for y in YEARS})
    multiple = use.div(use[2025], axis=0) / ref.div(ref[2025], axis=0)
    return stack(stock=multiple).assign(sector="residential", end_use="water")


def vehicles(stock, twh):
    d = stock[stock["subsector"].isin(LIGHT)]
    bev = d[d["tech"].str.endswith("_electric")].groupby("state")[YEARS].sum()
    phev = d[d["tech"].str.endswith("_phev")].groupby("state")[YEARS].sum()
    n = (bev + ev.PHEV_SHARE * phev).astype(float).reindex(c.STATES)
    light = twh.loc[LIGHT].groupby(level="state").sum().reindex(c.STATES)
    return stack(light_duty_vehicles=n, kwh_per_vehicle=light * 1e9 / n)


def trucks(twh):
    return stack(**{k: twh.loc[v].groupby(level="state").sum().reindex(c.STATES) for k, v in TRUCKS.items()})


def stack(**values):
    t = pd.concat({k: v.rename_axis(index="state", columns="planning_year").stack() for k, v in values.items()}, axis=1)
    if t.isna().any().any() or np.isinf(t.to_numpy()).any():
        raise ValueError("gaps in the EER tables")
    return t.reset_index()


if __name__ == "__main__":
    path = sys.argv[1]
    stock = tidy(sheet(path, "Demand-side stock"), 2, 5)
    twh = energy(path)
    folder = scenario.FOLDER / NAME
    folder.mkdir(parents=True, exist_ok=True)
    note = ("# From EER's Annual Decarbonization Perspective 2024, Current Policy scenario, by adp_stock.py. "
            "Do not edit; copy to a new scenario.\n")
    for name, t in {"heating": home_heating(stock), "commercial_heating": commercial_heating(stock, twh),
                    "end_uses": water_heating(stock), "evs": vehicles(stock, twh),
                    "trucks": trucks(twh)}.items():
        keys = ["planning_year", "state", *scenario.KEYS.get(name, [])]
        with open(folder / f"{name}.csv", "w") as f:
            f.write(note)
            t[keys + [k for k in t if k not in keys]].to_csv(f, index=False, float_format="%.5g")
        print(name, "\n", t.groupby("planning_year").sum(numeric_only=True).round(2).to_string())
