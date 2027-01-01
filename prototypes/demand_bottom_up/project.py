"""Hourly demand by state for 2025-2050 planning years on 2007-2023 weather (AEO2025 Reference).

    uv run python project.py [--scenario my_case]

Needs data/load/scale_2023.json (build.py), results/factors_2023.csv (calibrate.py --fit 2023) and
data/correction/2022_2023_2024.parquet (correct.py --fit 2022 2023 2024 --factors 2023).

1. The calibrated 2023 model is run on every weather year. Only the weather and the calendar change.
2. Each end use grows as in AEO2025. AEO assumes warming; dividing its heating and cooling by its own
   degree days takes that out, so the weather in the result is the historical weather and nothing else.
3. State growth differs by Census division as in AEO, within each sector. Inside a division, states
   grow alike. End uses keep AEO's national totals. Industry in Texas and New Mexico then starts from
   EIA's 2025 sales (`industry_start`), which adds to the national total.
4. New heat pumps change the shape of home heating, using ResStock's cold climate heat pump package.
   Businesses can add heat pumps (ComStock's package) or resistance heat (none in the reference).
5. Better insulation changes the shape of home cooling, and heat pump water heaters that of water heating, by as
   much as AEO's efficiency gains imply. Energy stays AEO's.
6. EVs: AEO energy by division. Within a division, states move from 2023 EV registrations toward
   household counts by 2050. Trucks and buses charge by type (trucks.py).
7. Data centers: IT capacity by state from scenario.py, with cooling from each hour's weather.
8. The hourly correction learned from metered load (correct.py) is applied to as much of each load as exists
   today. Growth, vehicles and data centers are not corrected. --uncorrected leaves it out.

scenario.py turns the stock and efficiency assumptions behind steps 4 to 7 into editable tables.

Output: data/projections/{scenario}/{state}_{planning_year}.parquet, MW at the meter, hour beginning UTC, all
weather years in sequence, before rooftop solar (a generator, not negative load). totals.parquet has state sums.
"""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

import build
import calibrate
import common as c
import data_centers
import ev
import scenario
import shapes
import stock
import trucks

WEATHER_YEARS = range(2007, 2024)
PLANNING_YEARS = scenario.PLANNING_YEARS
BASE = 2023
CORRECTION = "2022_2023_2024"  # years of metered load it was learned from
RECORD = "run.json"  # code version and inputs of a finished run
OUT, TMP = c.DATA / "projections", c.DATA / "projection_base"
DIVISION_NAMES = {1: "New England", 2: "Middle Atlantic", 3: "East North Central",
                  4: "West North Central", 5: "South Atlantic", 6: "East South Central",
                  7: "West South Central", 8: "Mountain", 9: "Pacific"}
TWH = stock.TWH_PER_QUAD
LONG_HAUL_SHARE = 0.45  # of heavy truck electricity, as in EER's Current Policy case in 2050; AEO has no split
COMMERCIAL_HEAT_PUMPS = "buildings_up55"  # variable speed; buildings_up57 has standard ones
# Industry here starts from EIA's sales of the first planning year. Oil and gas electrification and crypto mining in and around
# the Permian Basin outran both the 2023 fit and AEO. Elsewhere the same step scored worse in 2025 (docs/industry.md).
LATEST_LEVEL = ("TX", "NM")
AEO_SITES = c.HERE / "scenarios/aeo_data_centers"  # every case's data centers are compared with these
KEEP = {"residential": ("heating", "cooling", "water"), "commercial": ("heating", "cooling", "ventilation")}


@lru_cache(maxsize=None)
def weather_index():
    index = c.hours(WEATHER_YEARS[0])
    for y in WEATHER_YEARS[1:]:
        index = index.append(c.hours(y))
    return index


def group(column):
    """Output column for a modelled one."""
    sector, use = column.split("|")
    if use in ("data_center_it", "data_center_cooling"):
        return use
    if sector == "industrial":
        return "industrial"
    if use == "rail":
        return "rail"
    return f"{sector}_{use if use in KEEP[sector] else 'other'}"


def base_uses(state):
    """2023 stock of `state` on all weather years, by detailed end use, MW."""
    index, years = weather_index(), weather_index().tz_convert("Etc/GMT+5").year
    scale = json.loads((c.DATA / f"load/scale_{BASE}.json").read_text())
    out = {}
    for sector, name in (("res", "residential"), ("com", "commercial")):
        for use, v in build.building_load(shapes.Response(sector, state), index, BASE).items():
            out[f"{name}|{use}"] = v * scale[f"{sector}|{use}"]
    frames, share, totals = build.nonbuilding_profiles()
    national = stock.national(BASE)
    flat = {("industrial", g): national["industrial", g] for g in national["industrial"].index}
    flat |= {("transportation", "rail"): national["transportation", "rail"],
             ("commercial", "water_systems"): totals["water_systems"],
             ("commercial", "street_lighting"): totals["street_lighting"] * build.LED_FACTOR}
    for (sector, g), twh in flat.items():
        parts = [build.profile(frames[g], state, index[years == y]) for y in WEATHER_YEARS]
        out[f"{sector}|{g}"] = np.concatenate(parts) * share[g][state] * twh * 1e6
    df = build.damp(pd.DataFrame(out, index=index), state)
    f = pd.read_csv(c.RESULTS / f"factors_{BASE}.csv", index_col=["state", "sector"]).loc[state]
    df = calibrate.apply(df, state, {(state, s): f.loc[s].dropna().to_dict() for s in f.index}, BASE)
    return df.astype("float32")


def heat_pump_heating(state):
    """Home heating shape if every home had a cold climate heat pump, mean 1."""
    r = shapes.Response("res", state, folder="buildings_up4", uses=["heating"])
    h = build.damp_day(r.predict(weather_index())["heating"])
    return (h / h.mean()).to_numpy(dtype="float32")


def home_upgrades(state):
    """Shapes, mean 1, of home cooling after full insulation and of water heating with heat pump water heaters."""
    index = weather_index()
    cooling = shapes.Response("res", state, folder="buildings_up16", uses=["cooling"]).predict(index)["cooling"]
    water = shapes.Response("res", state, folder="buildings_up9", uses=["water"]).predict(index)["water"]
    return {use: (h / h.mean()).to_numpy(dtype="float32")
            for use, h in (("cooling", cooling), ("water", build.damp_day(water)))}


def refit(load, shape, saving, share, ref):
    """`load` with `share` of homes refitted. A refitted home uses `saving` times the energy, with `shape`.
    `load` already has the energy of the reference share, so at that share only its shape changes."""
    return ((1 - share) * load + share * saving * load.mean() * shape) / (1 - ref + ref * saving)


def commercial_heating(state):
    """Shapes of added electric heating in businesses, mean 1: (heat pump, resistance).

    Heat pumps: ComStock's buildings refitted with heat pump rooftop units or boilers. Resistance: its
    electric heating today.
    """
    out = []
    for folder in (COMMERCIAL_HEAT_PUMPS, None):
        h = shapes.Response("com", state, folder=folder, uses=["heating"]).predict(weather_index())["heating"]
        h = build.damp_day(h)
        out.append((h / h.mean()).to_numpy(dtype="float32"))
    return out


def use_growth(year):
    """National growth from 2023 to `year` by detailed end use, on constant weather."""
    p, now = stock.aeo_energy(year), stock.national(BASE)
    dd = {y: {k: stock.aeo(y)[f"Residential : {n} Degree Days : United States", u]
              for k, n, u in (("heating", "Heating", "HDD"), ("cooling", "Cooling", "CDD"))}
          for y in (2024, year)}
    ed = c.degree_days()
    ratio = {}
    for (sector, use), e in p.items():
        base = now[sector, use]
        if use in ("heating", "cooling"):
            col = {"heating": "hdd", "cooling": "cdd"}[use]
            e *= dd[2024][use] / dd[year][use]
            base *= ed.loc[(2024, 10), col] / ed.loc[(BASE, 10), col]
        ratio[sector, use] = e / base
    dc = data_center_growth(year)
    _, _, totals = build.nonbuilding_profiles()
    def equipment(s, dc_twh):
        return s["commercial"][["computing", "office", "cooking", "other"]].sum() - dc_twh
    fixed = totals["water_systems"] + totals["street_lighting"] * build.LED_FACTOR
    ratio["commercial", "equipment"] = (
        (equipment(p, dc * data_centers.LBNL_2023_TWH) - fixed)
        / (equipment(now, data_centers.LBNL_2023_TWH) - fixed))
    ratio["residential", "other"] = (p["residential"][["other", "computers"]].sum()
                                     / now["residential"][["other", "computers"]].sum())
    ratio["commercial", "water_systems"] = ratio["commercial", "street_lighting"] = 1.0
    return pd.Series(ratio)


def data_center_growth(year):
    name = "Commercial : Purchased Electricity : Computing", "quads"
    return stock.aeo(year)[name] / stock.aeo(2024)[name]


def division_growth(year):
    """AEO growth of each division relative to the nation, by sector, since 2024."""
    out = {}
    solar = c.solar_generation(BASE).groupby("state").sum().reindex(c.STATES).fillna(0)
    solar = (solar / solar.sum()).groupby(c.DIVISION).sum()
    for sector in ("residential", "commercial", "industrial"):
        e = {}
        for y in (2024, year):
            a = stock.aeo(y)
            e[y] = pd.Series({d: a[f"Energy Use : {sector.title()} : Electricity, {n}", "quads"]
                              for d, n in DIVISION_NAMES.items()})
            if sector == "residential":  # division sales are net of rooftop solar
                e[y] += solar * a["Residential : Electricity : Generation for Own Use", "quads"]
        g = e[year] / e[2024]
        out[sector] = g / (e[year].sum() / e[2024].sum())
    return pd.DataFrame(out)


def growth_table(year, annual):
    """Multiplier on 2023 loads by (state, column). `annual`: mean-weather energy, same layout."""
    uses = use_growth(year)
    rel = division_growth(year)
    div = annual.index.map(c.DIVISION)
    table = pd.DataFrame(index=annual.index, columns=annual.columns, dtype=float)
    for col in annual.columns:
        sector, use = col.split("|")
        r = rel[sector].reindex(div).to_numpy() if sector in rel else np.ones(len(div))
        # Regional differences only redistribute an end use; its national growth stays AEO's.
        r = r * annual[col].sum() / (annual[col] * r).sum()
        table[col] = r * uses[sector, use]
    return table


def site_energy(sites, year):
    """TWh a year of data centers, IT and cooling together, by state for some states. `sites`: a scenario's data center table."""
    out = {}
    for s in LATEST_LEVEL:
        w = c.weather(s).reindex(weather_index())
        out[s] = sum(r["capacity_mw"] * r["utilization"] * data_centers.pue(
            w, r["evaporative_share"], r["cooling_efficiency"], r["efficient_share"]).mean()
            for _, r in sites.loc[(s, year)].iterrows()) * 8766 / 1e6
    return pd.Series(out, dtype=float)


def industry_start(now, sold, extra):
    """Multiplier on industry in every planning year, so that it starts from the latest sales in the states of LATEST_LEVEL.
    `now`: projected TWh that year, `sold`: EIA's, `extra`: data center TWh that the case adds to AEO's there. Miners and
    some other data centers are billed as industry, so `extra` counts toward the gap. It never lowers industry."""
    return 1 + (sold - now - extra.clip(lower=0)).clip(lower=0) / now


def ev_energy(year):
    """TWh by state: light duty, and a table of trucks and buses by type."""
    a = stock.aeo(year)
    pre = "Transportation Energy Use : "
    light = a[pre + "Light-Duty Vehicle : Electricity", "trillion Btu"] * TWH / 1000
    def tbtu(*names):
        return sum(a[f"{n} : Electric{'' if n.startswith('Freight') else 'ity'}", "trillion Btu"]
                   for n in names) * TWH / 1000
    use = "Freight : Truck Stock : Use : "
    heavy = {"light_commercial_twh": tbtu(pre + "Commercial Light Trucks", use + "Light Medium"),
             "medium_twh": tbtu(use + "Medium"),
             "regional_twh": tbtu(use + "Heavy") * (1 - LONG_HAUL_SHARE),
             "long_haul_twh": tbtu(use + "Heavy") * LONG_HAUL_SHARE,
             "transit_bus_twh": tbtu(pre + "Bus : Transit Bus"),
             "school_bus_twh": tbtu(pre + "Bus : School Bus")}
    div = pd.Series({d: a[f"Energy Use : Transportation : Electricity, {n}", "quads"]
                     for d, n in DIVISION_NAMES.items()})
    div /= div.sum()
    reg, homes = c.ev_registrations(BASE), build.customers("residential").loc[BASE, c.STATES]
    now = reg["bev"] + ev.PHEV_SHARE * reg["phev"]
    d = pd.Series(c.DIVISION).reindex(c.STATES)
    def within(x):
        return x / x.groupby(d).transform("sum")
    late = min(max((year - 2024) / (2050 - 2024), 0), 1)
    share = d.map(div) * ((1 - late) * within(now) + late * within(homes))
    return share * light, pd.DataFrame({k: share * v for k, v in heavy.items()})


def first_pass(state):
    """Annual energy by detailed use, and the EV temperature penalty, averaged over weather years."""
    df = base_uses(state)
    part = TMP / f"{state}.{os.getpid()}.part"  # renamed when whole, so scenarios can run side by side
    df.to_parquet(part)
    part.rename(TMP / f"{state}.parquet")
    _, penalty = ev.shape(state, weather_index())
    return state, df.sum() / len(WEATHER_YEARS), float(penalty.mean())


def data_center_load(state, sites, weather, now):
    """MW by county (IT, cooling and losses) for one state and planning year. Sites given for the state as a
    whole are split among counties; `now` is the state's IT MW in 2025."""
    if list(sites.index) == [""]:
        r = sites.loc[""]
        mw = r["capacity_mw"] * r["utilization"]
        split = data_centers.by_county(state, mw, now)
        sites = pd.DataFrame([r] * len(split), split.index)
    else:
        split = sites["capacity_mw"] * sites["utilization"]
    it, cooling = {}, {}
    for county, r in sites.iterrows():
        it[county] = split[county]
        cooling[county] = it[county] * (data_centers.pue(
            weather, r["evaporative_share"], r["cooling_efficiency"], r["efficient_share"]) - 1)
    return pd.Series(it), pd.DataFrame(cooling)


def correct_today(out, today, factor):
    """Apply the hourly correction to the part of each load that exists today, by energy: all of a load that shrinks, and
    today's share of one that grows."""
    for col in today.columns.intersection(out.columns):
        now, then = today[col].sum(), out[col].sum()
        if then > 0:
            out[col] *= 1 + min(1, now / then) * (factor - 1)
    return out


def second_pass(args):
    state, growth, case, ref, penalty, folder, corrected = args
    index = weather_index()
    base = pd.read_parquet(TMP / f"{state}.parquet")
    hp, refitted, saving = heat_pump_heating(state), home_upgrades(state), scenario.home_savings().loc[state]
    added = case["commercial_heating"]
    com_hp, com_res = commercial_heating(state) if added.to_numpy().any() else (0.0, 0.0)
    charge, cold = ev.shape(state, index)
    truck_shapes = trucks.shapes(state, index)
    weather = c.weather(state).reindex(index)
    totals = {}
    first = case["data_centers"].loc[PLANNING_YEARS[0]]
    it_now = (first["capacity_mw"] * first["utilization"]).sum()
    groups = [group(x) for x in base.columns]
    today = base.T.groupby(groups).sum().T
    if corrected:
        factor = pd.read_parquet(c.DATA / f"correction/{CORRECTION}.parquet", columns=[state])[state].reindex(index)
        if factor.isna().any():
            raise ValueError(f"{state}: the correction does not cover every weather hour")
    for y in PLANNING_YEARS:
        df = base * (growth[y] * case["end_uses"].loc[y].reindex(growth[y].index).fillna(1)).astype("float32")
        # Heating energy is AEO's, changed by how far this case's heat pumps are from the reference.
        kept, gained = scenario.heating_energy(case["heating"].loc[y], state)
        h = df["residential|heating"]
        h = h / sum(scenario.heating_energy(ref["heating"].loc[y], state))
        df["residential|heating"] = kept * h + gained * h.mean() * hp
        done, usual = case["home_upgrades"].loc[y], ref["home_upgrades"].loc[y]
        for use, col in (("cooling", "insulated_share"), ("water", "heat_pump_water_heater_share")):
            df[f"residential|{use}"] = refit(df[f"residential|{use}"], refitted[use], saving[use], done[col], usual[col])
        # Insulation saves about the same share of heating in every hour, so heating keeps its shape.
        df["residential|heating"] *= ((1 - done["insulated_share"] * (1 - saving["heating"]))
                                      / (1 - usual["insulated_share"] * (1 - saving["heating"])))
        df["commercial|heating"] += (added.loc[y, "heat_pump_twh"] * com_hp
                                     + added.loc[y, "resistance_twh"] * com_res) * 1e6 / 8766
        out = df.T.groupby(groups).sum().T
        if corrected:
            out = correct_today(out, today, factor)
        it, cooling = data_center_load(state, case["data_centers"].loc[y], weather, it_now)
        out["data_center_it"], out["data_center_cooling"] = it.sum(), cooling.sum(axis=1)
        if list(cooling) != [""]:
            (cooling + it).astype("float32").round(1).to_parquet(
                folder / f"{state}_{y}_data_centers_by_county.parquet")
        evs = case["evs"].loc[y]
        light_twh = evs["light_duty_vehicles"] * evs["kwh_per_vehicle"] / 1e9
        out["ev_light_duty"] = charge * light_twh * 1e6 / 8766 / penalty
        out["ev_trucks_buses"] = cold * trucks.load(truck_shapes, case["trucks"].loc[y]) / penalty
        bad = out.columns[~np.isfinite(out).all()]  # sums would hide missing values
        if len(bad):
            raise ValueError(f"{state} {y}: missing or infinite load in {list(bad)}")
        totals[y] = out.sum(axis=1).astype("float32")
        out.astype("float32").round(1).to_parquet(folder / f"{state}_{y}.parquet")
    return state, pd.DataFrame(totals)


def inputs(name, corrected):
    """Files that a run depends on and that change with a new fit or scenario."""
    out = [c.DATA / f"load/scale_{BASE}.json", c.RESULTS / f"factors_{BASE}.csv", *sorted((c.HERE / "inputs").glob("*.csv"))]
    if corrected:
        out.append(c.DATA / f"correction/{CORRECTION}.parquet")
    for n in name.split("+") if name else ():
        out += sorted((scenario.FOLDER / n).glob("*.csv"))
    # The private forecast matters only to runs without their own data centers.
    own = any(p.name == "data_centers.csv" for p in out)
    out = [p for p in out if not (own and p == scenario.BASELINE)]
    aeo = AEO_SITES / "data_centers.csv"
    return out if aeo in out or not LATEST_LEVEL else [*out, aeo]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def code_version():
    """Git commit, with + if files have changed since."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=c.HERE, capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain", "-uno", ".") else "")


@lru_cache(maxsize=None)
def check(folder):
    """Stop if a projection is unfinished or was made from inputs that have changed since."""
    if not (folder / RECORD).exists():
        raise FileNotFoundError(f"{folder.name}: no finished projection; run project.py")
    used = json.loads((folder / RECORD).read_text())["inputs"]
    changed = [p for p, d in used.items() if not (c.HERE / p).exists() or digest(c.HERE / p) != d]
    if changed:
        raise ValueError(f"{folder.name} was made from other versions of {changed}; run project.py again")


def run(name, workers, states=c.STATES, corrected=True):
    folder = OUT / ((name or "reference") + ("" if corrected else "_uncorrected"))
    folder.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    (folder / RECORD).unlink(missing_ok=True)  # written last, so a run that stops half way has none
    used = {str(p.relative_to(c.HERE)): digest(p) for p in inputs(name, corrected)}
    case, ref = scenario.load(name), scenario.load(need_data_centers=False)
    with ProcessPoolExecutor(workers) as pool:
        first = list(pool.map(first_pass, states))
        annual = pd.DataFrame({s: a for s, a, _ in first}).T
        penalties = pd.Series({s: p for s, _, p in first})
        growth = {y: growth_table(y, annual) for y in PLANNING_YEARS}
        here = [s for s in LATEST_LEVEL if s in states]
        if here:
            y, col = PLANNING_YEARS[0], [x for x in annual if x.startswith("industrial|")]
            aeo = scenario.load(str(AEO_SITES))["data_centers"]
            start = industry_start((annual * growth[y]).loc[here, col].sum(axis=1) / 1e6, c.annual_sales(y)["industrial"][here],
                                   (site_energy(case["data_centers"], y) - site_energy(aeo, y))[here])
            print("industry raised to the latest sales:", start.round(3).to_dict())
            for g in growth.values():
                g.loc[here, col] = g.loc[here, col].mul(start, axis=0)
        # One national norm from the reference fleet: cold states use more per vehicle.
        fleet = ref["evs"]["light_duty_vehicles"].groupby("state").sum().reindex(states)
        penalty = (penalties * fleet).sum() / fleet.sum()
        jobs = [(s, {y: growth[y].loc[s] for y in PLANNING_YEARS},
                 {k: v.loc[s] for k, v in case.items()},
                 {k: ref[k].loc[s] for k in ("heating", "home_upgrades")}, penalty, folder, corrected)
                for s in states]
        totals = dict(pool.map(second_pass, jobs))
    wide = pd.concat({y: pd.DataFrame({s: totals[s][y] for s in states}) for y in PLANNING_YEARS},
                     names=["planning_year"])
    wide.round().astype("int32").reset_index().to_parquet(folder / "totals.parquet")
    (folder / RECORD).write_text(json.dumps({"code": code_version(), "inputs": used}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scenario", help="folders in scenarios/, joined with + (see scenario.py); default the reference")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--uncorrected", action="store_true", help="leave out the hourly correction; for comparison")
    a = ap.parse_args()
    run(a.scenario, a.workers, corrected=not a.uncorrected)
