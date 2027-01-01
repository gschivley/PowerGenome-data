"""Stock and efficiency assumptions for the planning years, as editable tables.

    uv run python scenario.py my_case      # writes scenarios/my_case/*.csv filled with reference values
    # edit the numbers, delete rows or whole files you do not need
    uv run python project.py --scenario my_case

Anything missing keeps the reference, so a scenario can be a single row. The reference is AEO2025 Reference
except for data centers, which follow a forecast of 2030 IT capacity by state (siting_case.py writes it to
BASELINE, which git ignores). Without that file only scenarios with their own data centers run, such as
aeo_data_centers. Join names with + to combine scenarios, for example high_heat_pumps+aeo_data_centers; for a
table found in several, the last one counts. A row
applies to one state, or to every state when `state` is US; a state's own rows win over US rows.
Planning years between rows are interpolated, and the first and last rows extend to the ends.
Blank cells also mean the reference value. Efficiency is relative to the reference in the same year:
1.25 means the same service for 1/1.25 of the electricity.

heating.csv       heat_pump_share        homes with a heat pump as main heating, 0 to 1
                  from_resistance        share of added heat pumps replacing electric resistance heat;
                                         the rest replace gas, oil and propane and add load
                  heat_pump_efficiency   of all heat pumps
home_upgrades.csv  homes refitted since 2024; the reference follows AEO's cooling shell index and water heater efficiency
                  insulated_share        homes with full insulation, sealing and tight ducts (ResStock's upgrade 16).
                                         Above the reference it also lowers heating
                  heat_pump_water_heater_share   of homes that heat water with electricity
commercial_heating.csv  electric heating added to today's in businesses; the reference is 0
                  heat_pump_twh          a year, average weather; per state, so avoid US rows
                  resistance_twh         electric boilers, furnaces and heaters
data_centers.csv  county                 5-digit FIPS or any label; blank = whole state. Rows for a
                                         state replace that state's total, so list all its counties.
                                         A whole state is split among counties by data_centers.by_county
                  capacity_mw            IT capacity
                  utilization            average IT load / IT capacity, 0 to 1
                  evaporative_share      share of IT load on evaporative cooling; the rest is air cooled
                  cooling_efficiency     of fans, chillers and compressors (not power conversion)
                  efficient_share        share of IT load in new, efficient sites; the reference builds it up with
                                         growth and replacement (data_centers.efficient_share). 0 = as today
end_uses.csv      sector, end_use        as in build.py; `all` for every end use of a sector
                  stock, efficiency      energy changes by stock / efficiency
evs.csv           light_duty_vehicles    battery EVs; a plug-in hybrid counts as 0.4
                  kwh_per_vehicle        per year, averaged over weather years and the nation
trucks.csv        light_commercial_twh   class 2b-3 trucks and vans
                  medium_twh             class 4-7 trucks
                  regional_twh           class 8 trucks that return to a depot
                  long_haul_twh          class 8 trucks on long trips
                  transit_bus_twh, school_bus_twh
                  long_haul_en_route_share  charged during the day on the road; the rest overnight
"""

import sys
from functools import lru_cache

import numpy as np
import pandas as pd

import common as c
import data_centers
import ev
import stock
import trucks

PLANNING_YEARS = (2025, 2030, 2035, 2040, 2045, 2050)
FOLDER = c.HERE / "scenarios"
UTILIZATION = 0.5  # LBNL-2001637 puts servers near half of rated power; used with AEO's data centers
BASELINE = c.HERE / "inputs/local_data_centers.csv"  # planning_year, state, capacity_mw, utilization
VALUES = {
    "heating": ["heat_pump_share", "from_resistance", "heat_pump_efficiency"],
    "home_upgrades": ["insulated_share", "heat_pump_water_heater_share"],
    "commercial_heating": ["heat_pump_twh", "resistance_twh"],
    "data_centers": ["capacity_mw", "utilization", "evaporative_share", "cooling_efficiency", "efficient_share"],
    "end_uses": ["stock", "efficiency"],
    "evs": ["light_duty_vehicles", "kwh_per_vehicle"],
    "trucks": [*trucks.COLUMNS, "long_haul_en_route_share"]}
KEYS = {"data_centers": ["county"], "end_uses": ["sector", "end_use"]}
END_USES = {
    "residential": "cooling water fans refrigerator freezer dryer washer dishwasher cooking "
                   "television lighting other",
    "commercial": "heating cooling ventilation water lighting refrigeration equipment "
                  "water_systems street_lighting",
    "industrial": " ".join([*stock.IND, "other_manufacturing"]), "transportation": "rail"}


@lru_cache(maxsize=None)
def heating_stock():
    """Homes, heating MWh today and MWh if converted, by (state, system)."""
    t = pd.read_csv(c.HERE / "inputs/heating_stock.csv", keep_default_na=False)
    return t.set_index(["state", "system"]).astype(float).unstack(fill_value=0.0)


def aeo_heat_pump_share(year):
    a = stock.aeo(year)
    pre = "Residential Equipment : Equipment Stock : Main Space Heaters : "
    homes = {k[0]: v for k, v in a.items() if k[0].startswith(pre) and k[1] == "millions"}
    total = homes.pop(pre + "Total", None) or sum(homes.values())
    return (homes[pre + "Electric Heat Pumps"] + homes[pre + "Geothermal Heat Pumps"]) / total


@lru_cache(maxsize=None)
def home_savings():
    """Electricity after a retrofit / before, by state, and today's TWh (fetch_home_efficiency.py)."""
    return pd.read_csv(c.HERE / "inputs/home_efficiency.csv", index_col="state")


def upgrade_share(use, needed):
    """Share of homes that must be refitted for national energy to fall to `needed` times today's."""
    t = home_savings()
    national = (t[use] * t[f"{use}_twh"]).sum() / t[f"{use}_twh"].sum()
    return min(max((1 - needed) / (1 - national), 0), 1)


def _reference_home_upgrades(year):
    """Refits that reproduce AEO's gains since 2024 in home cooling shells and electric water heaters."""
    shell = "Residential Equipment : Building Shell Efficiency Index: Space Cooling : All Homes", "2015=1.00"
    tank = "Residential Equipment : Stock Average Efficiency : Water Heaters : Electric", "EF"
    now, then = stock.aeo(2024), stock.aeo(year)
    return pd.DataFrame({"insulated_share": upgrade_share("cooling", then[shell] / now[shell]),
                         "heat_pump_water_heater_share": upgrade_share("water", now[tank] / then[tank])}, c.STATES)


def _reference_heating(year):
    """ResStock's share in each state, moved by AEO's national gain; states with fewer heat pumps
    have more room and gain more."""
    homes = heating_stock()["homes"]
    now = homes["heat_pump"] / homes.sum(axis=1)
    gain = aeo_heat_pump_share(year) - aeo_heat_pump_share(2024)
    national = homes["heat_pump"].sum() / homes.to_numpy().sum()
    share = now + (1 - now) * gain / (1 - national)
    rest = homes["resistance"] / (homes["resistance"] + homes["other"])
    return pd.DataFrame({"heat_pump_share": share, "from_resistance": rest, "heat_pump_efficiency": 1.0})


def aeo_data_centers():
    """IT load for which data centers' electricity, IT and cooling together, grows as AEO2025's commercial computing on
    average weather. project.use_growth takes that same energy out of AEO's commercial total. Placed by the pipeline."""
    import project
    it = data_centers.it_load(project.BASE)
    w = {s: c.weather(s).reindex(project.weather_index()) for s in c.STATES}
    old, new = (pd.Series({s: data_centers.pue(w[s], efficient=e).mean() for s in c.STATES}) for e in (0.0, 1.0))
    growth = [project.data_center_growth(y) for y in PLANNING_YEARS]
    path = data_centers.grow_energy(it, growth, PLANNING_YEARS, old, new)
    return pd.concat({y: pd.DataFrame({"capacity_mw": path[y] / UTILIZATION, "utilization": UTILIZATION})
                      for y in PLANNING_YEARS}, names=["planning_year", "state"])


def _reference_data_centers():
    """The forecast in BASELINE; capacity stays blank without it, and load() then stops."""
    index = pd.MultiIndex.from_product([PLANNING_YEARS, c.STATES], names=["planning_year", "state"])
    t = pd.DataFrame({"capacity_mw": np.nan, "utilization": UTILIZATION}, index)
    if BASELINE.exists():
        t = pd.read_csv(BASELINE, comment="#", keep_default_na=False).set_index(index.names).astype(float)
        if t.index.has_duplicates or not index.isin(t.index).all():
            raise ValueError(f"{BASELINE}: needs one row for every state and planning year")
        _check(t, ["capacity_mw", "utilization"], BASELINE)
        t = t.loc[index]
    return t.assign(county="", evaporative_share=data_centers.EVAP_SHARE, cooling_efficiency=1.0,
                    efficient_share=np.nan).reset_index()


@lru_cache(maxsize=None)
def reference():
    """{table: rows for every state and planning year}."""
    import project  # projections of energy live there
    out = {k: [] for k in VALUES}
    for y in PLANNING_YEARS:
        out["heating"].append(_reference_heating(y).assign(planning_year=y))
        out["home_upgrades"].append(_reference_home_upgrades(y).assign(planning_year=y))
        out["commercial_heating"].append(pd.DataFrame(
            0.0, c.STATES, VALUES["commercial_heating"]).assign(planning_year=y))
        light, heavy = project.ev_energy(y)
        out["trucks"].append(heavy.assign(planning_year=y, long_haul_en_route_share=trucks.EN_ROUTE_SHARE))
        kwh = stock.ev_kwh_per_vehicle(ev.PHEV_SHARE, y)
        out["evs"].append(pd.DataFrame({"light_duty_vehicles": light * 1e9 / kwh, "kwh_per_vehicle": kwh}).assign(planning_year=y))
    tables = {k: pd.concat(v).rename_axis("state").reset_index() for k, v in out.items() if v}
    tables["data_centers"] = _reference_data_centers()
    tables["end_uses"] = pd.DataFrame(
        [("US", y, s, u, 1.0, 1.0) for s, uses in END_USES.items() for u in uses.split()
         for y in PLANNING_YEARS],
        columns=["state", "planning_year", "sector", "end_use", "stock", "efficiency"])
    return tables


def _check(t, values, path):
    """Stop on values that cannot be: blanks are fine."""
    for v in values:
        x = t[v].dropna()
        most = 1 if "share" in v or v in ("from_resistance", "utilization") else np.inf
        if (x < 0).any() or (x > most).any() or np.isinf(x).any() or ("efficiency" in v and (x == 0).any()):
            raise ValueError(f"{path}: {v} out of range")


def _read(name, table):
    folders = [FOLDER / n for n in name.split("+")]
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(f"no scenario {folder}")
    paths = [f / f"{table}.csv" for f in folders if (f / f"{table}.csv").exists()]
    if not paths:
        return None
    path = paths[-1]
    # NA handling: only empty cells are missing.
    t = pd.read_csv(path, dtype={"county": str, "state": str}, comment="#",
                    keep_default_na=False, na_values={v: [""] for v in VALUES[table]})
    need = {"planning_year", "state", *KEYS.get(table, [])} - {"county"}
    unknown = set(t.columns) - need - set(VALUES[table]) - {"county"}
    if need - set(t.columns) or unknown:
        raise ValueError(f"{path}: missing columns {need - set(t.columns)}, unknown {unknown}")
    bad = set(t["state"]) - set(c.STATES) - {"US"}
    if bad:
        raise ValueError(f"{path}: unknown states {sorted(bad)}")
    if table == "data_centers":
        t["county"] = t.get("county", "")
        blank = t["county"] == ""
        if (~blank & t["state"].isin([*t.loc[blank, "state"], "US"])).any():
            raise ValueError(f"{path}: a state needs rows for the whole state or for counties, not both; US rows take no county")
    if table == "end_uses":
        known = {(s, u) for s, uses in END_USES.items() for u in [*uses.split(), "all"]}
        wrong = set(zip(t["sector"], t["end_use"])) - known
        if wrong:
            raise ValueError(f"{path}: unknown end uses {sorted(wrong)}")
    for v in VALUES[table]:
        t[v] = pd.to_numeric(t[v]) if v in t else np.nan
    _check(t, VALUES[table], path)
    if t.duplicated(["planning_year", "state", *KEYS.get(table, [])]).any():
        raise ValueError(f"{path}: duplicate rows")
    return t


def _path(rows, value):
    """Value for every planning year from the rows that give one, or None."""
    r = rows.dropna(subset=[value]).sort_values("planning_year")
    return np.interp(PLANNING_YEARS, r["planning_year"], r[value]) if len(r) else None


def load(name=None, need_data_centers=True):
    """Tables for a scenario, indexed by (state, planning year[, county]); end uses as multipliers."""
    ref, out = reference(), {}
    for table in ("heating", "home_upgrades", "commercial_heating", "evs", "trucks"):
        base = ref[table].set_index(["state", "planning_year"])[VALUES[table]].astype(float)
        mine = _read(name, table) if name else None
        if mine is not None:
            for scope in ("US", *c.STATES):
                rows = mine[mine["state"] == scope]
                for v in VALUES[table] if len(rows) else ():
                    path = _path(rows, v)
                    for s in (c.STATES if scope == "US" else [scope]) if path is not None else ():
                        base.loc[[(s, y) for y in PLANNING_YEARS], v] = path
        out[table] = base
    out["data_centers"] = _data_centers(ref["data_centers"], _read(name, "data_centers") if name else None)
    if need_data_centers and out["data_centers"].isna().any().any():
        raise FileNotFoundError(f"no {BASELINE}: make it with siting_case.py, or add aeo_data_centers to the scenario")
    out["end_uses"] = _end_uses(_read(name, "end_uses") if name else None)
    return out


def _data_centers(ref, mine):
    parts = []
    for s, base in ref.groupby("state"):
        sites = {"": base}
        if mine is not None:
            own = mine[mine["state"] == s]
            sites = dict(list(own.groupby("county"))) if len(own) else {"": mine[mine["state"] == "US"]}
        for county, rows in sites.items():
            site = {}
            for v in VALUES["data_centers"]:
                path = _path(rows, v)
                if path is None and v == "capacity_mw" and len(sites) > 1:
                    raise ValueError(f"data_centers: {s} {county} needs capacity_mw")
                site[v] = path if path is not None else base[v].to_numpy(float)
            if np.isnan(site["efficient_share"]).any():
                site["efficient_share"] = data_centers.efficient_share(
                    site["capacity_mw"] * site["utilization"], PLANNING_YEARS)
            parts.append(pd.DataFrame(site | {"state": s, "county": county,
                                              "planning_year": PLANNING_YEARS}))
    return pd.concat(parts).set_index(["state", "planning_year", "county"]).sort_index()


def _end_uses(mine):
    cols = [f"{s}|{u}" for s, uses in END_USES.items() for u in uses.split()]
    out = pd.DataFrame(1.0, pd.MultiIndex.from_product([c.STATES, PLANNING_YEARS]), cols)
    if mine is None:
        return out
    mine = mine.assign(m=mine["stock"].fillna(1) / mine["efficiency"].fillna(1),
                       order=2 * (mine["state"] != "US") + (mine["end_use"] != "all"))
    # General rows first, so a state's or an end use's own row replaces them.
    for (_, state, sector, use), rows in mine.groupby(["order", "state", "sector", "end_use"]):
        path = _path(rows, "m")
        for s in c.STATES if state == "US" else [state]:
            for col in [x for x in cols if x.startswith(sector + "|")] if use == "all" else [f"{sector}|{use}"]:
                out.loc[[(s, y) for y in PLANNING_YEARS], col] = path
    return out


def heating_energy(row, state):
    """(energy of today's equipment that remains, energy of added heat pumps), relative to 2018 MWh."""
    t = heating_stock().loc[state]
    homes, now, new = t["homes"], t["heating_mwh"], t["if_heat_pump_mwh"]
    each = {k: now[k] / homes[k] if homes[k] else 0.0 for k in homes.index}
    each_new = {k: new[k] / homes[k] if homes[k] else 0.0 for k in homes.index}
    added = row["heat_pump_share"] * homes.sum() - homes["heat_pump"]
    if added < 0:  # fewer heat pumps than today: those homes go back to resistance or fuel heat
        lost = -added
        left = (now["heat_pump"] - lost * each["heat_pump"]) / row["heat_pump_efficiency"]
        return left + now["resistance"] + lost * row["from_resistance"] * each["resistance"], 0.0
    from_res = min(added * row["from_resistance"], homes["resistance"])
    from_other = min(added - from_res, homes["other"])
    from_res = min(added - from_other, homes["resistance"])
    kept = now["heat_pump"] / row["heat_pump_efficiency"] + now["resistance"] - from_res * each["resistance"]
    gained = (from_res * each_new["resistance"] + from_other * each_new["other"]) / row["heat_pump_efficiency"]
    return kept, gained


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = FOLDER / sys.argv[1]
    folder.mkdir(parents=True)  # never overwrites an existing scenario
    for table, rows in reference().items():
        order = ["planning_year", "state", *KEYS.get(table, []), *VALUES[table]]
        rows[order].to_csv(folder / f"{table}.csv", index=False, float_format="%.7g")
    print("wrote", folder)
