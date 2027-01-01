"""How far the 2050 national totals move with the assumptions behind them, for WHITEPAPER.md.

    uv run --with matplotlib python sensitivity.py    # needs project.py output for aeo_data_centers and
                                                      # high_heat_pumps+aeo_data_centers
    uv run python sensitivity.py combined             # tests adding effects up against full runs of project.py (5 minutes)

Each driver has a low and a high case. For data centers (low), vehicles and
industry they come from EIA: AEO2025's side cases or AEO2023's Reference case. The others are listed in `effects`. A
driver's effect is an hourly change in national load, so peaks are recomputed and never scaled. `draws` then moves all
drivers at once. Each is independent and is drawn in its own units (`Driver.below`, `Driver.above`) from a triangular distribution
with its mode at the central case and its ends at the low and high cases, so the longer side is drawn more often. Between the
central case and an end, the hourly change is taken as proportional, and the changes of the drivers are added, except that
the effect of data center efficiency grows with data center energy (`interactions`). `combined` tests this against full runs.
A driver without a low case is drawn from the central case up. The calibration year is one of two, each half of the time. The ends
are the author's choice, so the resulting range describes these assumptions. It is not a probability forecast.

Two more cases change the model's conditions and are reported on their own: weather 1 C warmer, and car charging spread evenly.

Everything is for the 48 states and 15 weather years of the EER comparison (compare_reeds.py), before rooftop solar.
"""

import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build
import common as c
import compare_reeds
import data_centers
import method_figures
import plots
import project
import scenario
import shapes

YEAR, CASE = 2050, "aeo_data_centers"
DRAWS, SEED = 5000, 1
NAMES = {"res": "residential", "com": "commercial"}
FACTOR = {"heating": "heating", "cooling": "cooling", "water": "base", "ventilation": "base", "other": "base"}
# Settings of the building response: fitted value in shapes.py, and the range tried here.
POWERS = {"low": 0.65, "high": 0.8}   # 0.65 to 0.8 fit 2022 about equally well
LAGS = {"low": 2.0, "high": 0.5}      # times the fitted half-lives
AEO_SERIES = {
    "computing": ("Commercial : Purchased Electricity : Computing", "quads"),
    "industry": ("Industrial : Total Industrial Sector Use Excluding H2 Production : Purchased Electricity", "quads"),
    "cars": ("Transportation Energy Use : Light-Duty Vehicle : Electricity", "trillion Btu"),
    "light_trucks": ("Transportation Energy Use : Commercial Light Trucks : Electricity", "trillion Btu"),
    "light_medium": ("Freight : Truck Stock : Use : Light Medium : Electric", "trillion Btu"),
    "medium": ("Freight : Truck Stock : Use : Medium : Electric", "trillion Btu"),
    "heavy": ("Freight : Truck Stock : Use : Heavy : Electric", "trillion Btu")}
EER_DATA_CENTERS = 924  # TWh in 2050 in the EER baseline (README)


class Driver(NamedTuple):
    low: np.ndarray | None  # change in national load at each end, MW by hour
    high: np.ndarray | None
    low_text: str
    high_text: str
    below: float  # distance from the central case to each end, in the driver's own units
    above: float


def aeo_cases():
    """2050 values of AEO_SERIES by AEO2025 case."""
    rows, wanted = {}, {v: k for k, v in AEO_SERIES.items()}
    with zipfile.ZipFile(c.RAW / "aeo/AEO2025.zip").open("AEO2025.txt") as f:
        for line in f:
            if b"Electric" not in line[:400]:
                continue
            d = json.loads(line)
            key = wanted.get((re.sub(r", [^,]+, AEO2025$", "", d["name"]), d.get("units")))
            if key and "data" in d:
                rows.setdefault(d["series_id"].split(".")[2], {})[key] = float(
                    {str(y): v for y, v in d["data"]}[str(YEAR)])
    t = pd.DataFrame(rows).T
    t["trucks"] = t.pop("light_trucks") + t.pop("light_medium") + t.pop("medium") + t.pop("heavy")
    return t


def level(h, sim, power):
    """Heating levelled off as in shapes.Response.predict, with another exponent."""
    mean = sim.mean()
    return sim.sum() / ((sim / mean) ** power).sum() * (h / mean) ** power


def ratio(new, old, year=None):
    """Hourly new / old; with `year`, the change is taken at equal energy in that weather year, as calibration would."""
    r = np.divide(new, old, out=np.ones(len(new)), where=old > 1e-9)
    if year is not None and new[year].sum() > 0:
        r *= old[year].sum() / new[year].sum()
    return r


def state_effects(state, keep):
    """Hourly MW of one state by output column, and the change that each driver makes."""
    index = project.weather_index()
    d = pd.read_parquet(c.DATA / f"projections/{CASE}/{state}_{YEAR}.parquet").astype(float)
    if not d.index.equals(index):
        raise ValueError(f"{state}: projection and weather hours differ")
    base_year = np.asarray(index.tz_convert("Etc/GMT+5").year == project.BASE)
    out = {}

    def add(name, column, r):
        out[name] = out.get(name, 0) + d[column].to_numpy() * (r - 1)

    f = {y: pd.read_csv(c.RESULTS / f"factors_{y}.csv", index_col=["state", "sector"]).loc[state] for y in (2022, 2023)}
    change = f[2022] / f[2023]
    for column in d:
        sector, _, use = column.partition("_")
        if sector in NAMES.values():
            add("calibration", column, change.loc[sector, FACTOR[use]])
    add("calibration", "industrial", change.loc["industrial", "base"])

    w = c.weather(state)
    hot = method_figures.warmer(w)
    original = c.weather
    for sector, name in NAMES.items():
        uses = [u for u in ("heating", "cooling", "water", "ventilation") if f"{name}_{u}" in d
                and u in shapes.WEATHER_USES[sector]]
        m = shapes.Response(sector, state, uses=uses)
        sim = shapes.simulated(sector, state)["heating"].clip(lower=0)
        def predict():
            p = m.predict(index)
            return p.apply(lambda v: build.damp_day(v) if f"{name}|{v.name}" in build.DAY_USES else v)
        raw, now = m.predict(index, raw=True), predict()
        for side, power in POWERS.items():
            add(f"heating_shape_{side}", f"{name}_heating",
                ratio(build.damp_day(level(raw["heating"], sim, power)).to_numpy(), now["heating"].to_numpy(), base_year))
        for side, times in LAGS.items():
            smooth = raw["cooling"].ewm(halflife=times * shapes.COOLING_LAG[sector]).mean().to_numpy()
            add(f"cooling_lag_{side}", f"{name}_cooling", ratio(smooth, now["cooling"].to_numpy(), base_year))
        c.weather = lambda s: hot  # this process only; put back below
        try:
            after = predict()
        finally:
            c.weather = original
        for use in uses:
            add("warmer", f"{name}_{use}", ratio(after[use].to_numpy(), now[use].to_numpy()))
    share = scenario.load(CASE)["data_centers"].loc[(state, YEAR), "efficient_share"].item()
    before, later, old, new = (data_centers.pue(x.reindex(index), efficient=e).to_numpy() - 1
                               for x, e in ((w, share), (hot, share), (w, 0), (w, 1)))
    add("warmer", "data_center_cooling", ratio(later, before))
    add("pue_high", "data_center_cooling", ratio(old, before))
    add("pue_low", "data_center_cooling", ratio(new, before))
    # Cars: the same energy each local day, spread evenly over it.
    cars = d["ev_light_duty"]
    day = index.tz_convert(c.TZ[state]).tz_localize(None).normalize()
    out["even_charging"] = (cars.groupby(day).transform("mean") - cars).to_numpy()
    return d.to_numpy()[keep], {k: v[keep] for k, v in out.items()}, list(d)


def effects():
    """National base load by column and every driver's {low, high} change, MW by hour."""
    index = project.weather_index()
    common = index.intersection(compare_reeds.eer("IRAlow", YEAR).index)
    keep = index.isin(common)
    with ProcessPoolExecutor(10) as pool:
        parts = list(pool.map(partial(state_effects, keep=keep), c.STATES))
    base = pd.DataFrame(sum(p[0] for p in parts), index[keep], parts[0][2])
    e = {k: sum(p[1][k] for p in parts) for k in parts[0][1]}

    a = aeo_cases()
    a = a / a.loc["REF2025"]
    print("AEO 2050 values relative to AEO2025 Reference\n", a.round(2).to_string())
    side = a.drop(index=["AEO2023REF", "REF2025"])
    grown = project.use_growth(YEAR)
    centers = base[["data_center_it", "data_center_cooling"]].sum(axis=1).to_numpy()
    centers_twh = centers.sum() / 15 / 1e6
    cars, trucks = base["ev_light_duty"].to_numpy(), base["ev_trucks_buses"].to_numpy()
    industry = base["industrial"].to_numpy()
    cooling = sum(base[f"{n}_cooling"].to_numpy() * (1 - 1 / grown[n, "cooling"]) for n in NAMES.values())
    pumps = (compare_reeds.ours(YEAR, f"high_heat_pumps+{CASE}").sum(axis=1)
             - compare_reeds.ours(YEAR, CASE).sum(axis=1)).reindex(common).to_numpy(float)
    low, high = side.min(), side.max()
    efficient = np.average(scenario.load(CASE)["data_centers"].xs(YEAR, level="planning_year")["efficient_share"],
                           weights=scenario.load(CASE)["data_centers"].xs(YEAR, level="planning_year")["capacity_mw"])
    vehicles = {k: ((v["cars"] - 1) * cars + (v["trucks"] - 1) * trucks) for k, v in (("low", low), ("high", high))}
    drivers = {
        "Data center energy": Driver((a.loc["AEO2023REF", "computing"] - 1) * centers, (EER_DATA_CENTERS / centers_twh - 1) * centers,
                                     "AEO2023 Reference", "EER baseline's 924 TWh",
                                     1 - a.loc["AEO2023REF", "computing"], EER_DATA_CENTERS / centers_twh - 1),  # TWh
        "Data center efficiency": Driver(e["pue_low"], e["pue_high"], "every site efficient by 2050", "no better than today",
                                         1 - efficient, efficient),  # share of sites, at the same computing
        "Electric vehicles": Driver(vehicles["low"], vehicles["high"], "AEO2025 Alternative Transportation",
                                    "cars and trucks each at their highest in any AEO2025 side case",
                                    -vehicles["low"].sum(), vehicles["high"].sum()),  # TWh
        "Industrial energy": Driver((low["industry"] - 1) * industry, (high["industry"] - 1) * industry,
                                    "AEO2025 Low Economic Growth", "AEO2025 High Economic Growth",
                                    1 - low["industry"], high["industry"] - 1),  # TWh
        "Cooling growth": Driver(-cooling, cooling, "none after 2023", "twice AEO2025's", 1, 1),
        "Home heat pumps": Driver(None, pumps, "none below the central case", "60% of homes", 0, 1),
        "Heating shape": Driver(e["heating_shape_low"], e["heating_shape_high"], "exponent 0.65", "exponent 0.80",
                                shapes.HEATING_POWER - POWERS["low"], POWERS["high"] - shapes.HEATING_POWER),
        "Cooling lag": Driver(e["cooling_lag_low"], e["cooling_lag_high"], "twice as long", "half as long",
                              LAGS["low"] - 1, 1 - LAGS["high"]),  # times the fitted half-life
        "Calibration year": Driver(e["calibration"], None, "2022 multipliers", "none (2023 is central)", 1, 0)}
    conditions = {"Weather 1 °C warmer": e["warmer"], "Cars charge evenly over the day": e["even_charging"]}
    return base, drivers, conditions


def yearly_peaks(load, blocks):
    """GW by season, weather year and case; load is hours × cases."""
    return {k: np.array([load[b].max(axis=0) for b in v]) / 1e3 for k, v in blocks.items()}


def peaks(load, blocks):
    """(TWh, summer peak GW, winter peak GW), averages over weather years."""
    p = yearly_peaks(load, blocks)
    return load.sum(axis=0) / 15 / 1e6, p["summer"].mean(axis=0), p["winter"].mean(axis=0)


def amounts(drivers, n, rng):
    """How far each draw goes toward each driver's low and high case, 0 to 1: draws × (low, high of each driver)."""
    out = []
    for name, d in drivers.items():
        if name == "Calibration year":
            pick = rng.integers(0, 2, n)
            out += [pick, np.zeros(n)]
            continue
        x = rng.triangular(-d.below, 0, d.above, n)
        out += [np.clip(-x, 0, None) / (d.below or 1), np.clip(x, 0, None) / (d.above or 1)]
    return np.column_stack(out)


def interactions(drivers, amount):
    """Changes (hours × 4) and amounts (cases × 4) for the one pair that multiplies: efficiency acts on all the computing there is."""
    names = list(drivers)
    e, p = names.index("Data center energy"), names.index("Data center efficiency")
    scale = {0: -drivers[names[e]].below, 1: drivers[names[e]].above}
    pairs = [(i, j) for i in (0, 1) for j in (0, 1)]
    change = np.column_stack([scale[i] * drivers[names[p]][j] for i, j in pairs])
    return change.astype("float32"), np.column_stack([amount[:, 2 * e + i] * amount[:, 2 * p + j] for i, j in pairs])


def moved(total, drivers, amount):
    """National load (hours × cases) with the drivers moved by `amount` (cases × low, high of each driver)."""
    zero = np.zeros(len(total))
    d = np.column_stack([v if v is not None else zero for x in drivers.values() for v in (x.low, x.high)]).astype("float32")
    change, both = interactions(drivers, amount)
    return total[:, None].astype("float32") + d @ amount.T.astype("float32") + change @ both.T.astype("float32")


def draws(base, drivers, blocks):
    amount = amounts(drivers, DRAWS, np.random.default_rng(SEED))
    total, out = base.sum(axis=1).to_numpy(), []
    for i in range(0, DRAWS, 250):
        load = moved(total, drivers, amount[i:i + 250])
        p = yearly_peaks(load, blocks)
        out.append((*peaks(load, blocks), (p["winter"] > p["summer"]).sum(axis=0)))
    return pd.DataFrame({k: np.concatenate([o[j] for o in out])
                         for j, k in enumerate(("TWh", "summer_GW", "winter_GW", "years_winter_above"))})


def season_blocks(index):
    year, month = compare_reeds.year_of(index), index.tz_convert("Etc/GMT+6").month
    return year, {k: [np.flatnonzero((year == y) & month.isin(m)) for y in sorted(set(year))]
                  for k, m in (("summer", [6, 7, 8, 9]), ("winter", [12, 1, 2]))}


COMBINED = {  # drivers moved together, and the end each goes to
    "Data centers large and no better than today": {"Data center energy": "high", "Data center efficiency": "high"},
    "All use drivers low": dict.fromkeys(["Data center energy", "Data center efficiency", "Electric vehicles", "Industrial energy",
                                          "Cooling growth"], "low"),
    "All use drivers high": dict.fromkeys(["Data center energy", "Data center efficiency", "Electric vehicles", "Industrial energy",
                                           "Cooling growth", "Home heat pumps"], "high")}


def scenario_tables(sides, drivers, base):
    """The ends of COMBINED as scenario tables, right for YEAR only."""
    case, a, out = scenario.load(CASE), aeo_cases(), {}
    a = a / a.loc["REF2025"]
    side = a.drop(index=["AEO2023REF", "REF2025"])
    move = {k: getattr(side, "min" if v == "low" else "max")() for k, v in sides.items()}
    sites = case["data_centers"].xs(YEAR, level="planning_year").reset_index()[["state", "capacity_mw", "utilization", "efficient_share"]]
    centers = base[["data_center_it", "data_center_cooling"]].to_numpy().sum()
    if name := sides.get("Data center energy"):
        sites["capacity_mw"] *= 1 + getattr(drivers["Data center energy"], name).sum() / centers
    if name := sides.get("Data center efficiency"):
        sites["efficient_share"] = float(name == "low")
    out["data_centers"] = sites
    uses = []
    if "Electric vehicles" in sides:
        m = move["Electric vehicles"]
        out["evs"] = (case["evs"].xs(YEAR, level="planning_year")[["light_duty_vehicles"]] * m["cars"]).reset_index()
        out["trucks"] = (case["trucks"].xs(YEAR, level="planning_year")[[*project.trucks.COLUMNS]] * m["trucks"]).reset_index()
    if "Industrial energy" in sides:
        uses.append(("US", "industrial", "all", move["Industrial energy"]["industry"]))
    if name := sides.get("Cooling growth"):
        for s in NAMES.values():
            none = 1 / project.use_growth(YEAR)[s, "cooling"]
            uses.append(("US", s, "cooling", none if name == "low" else 2 - none))
    if uses:
        out["end_uses"] = pd.DataFrame(uses, columns=["state", "sector", "end_use", "stock"])
    out = {k: t.assign(planning_year=YEAR) for k, t in out.items()}
    # Today's data centers set where industry starts (project.industry_start), so they keep their own row.
    first = scenario.PLANNING_YEARS[0]
    today = case["data_centers"].xs(first, level="planning_year").reset_index()[list(sites)].assign(planning_year=first)
    out["data_centers"] = pd.concat([today, out["data_centers"]])
    return out


def combined():
    """Energy and peaks of COMBINED when effects are added up, and from full runs of the model."""
    base, drivers, _ = effects()
    _, blocks = season_blocks(base.index)
    total, rows = base.sum(axis=1).to_numpy(), []
    center = np.array(peaks(total[:, None], blocks))[:, 0]
    pumps = scenario.FOLDER / "high_heat_pumps/heating.csv"
    for name, sides in COMBINED.items():
        ends = np.array([[float(sides.get(k) == v) for k in drivers for v in ("low", "high")]])
        added = np.array(peaks(moved(total, drivers, ends), blocks))[:, 0]
        slug = "test_" + name.lower().replace(" ", "_")
        folder = c.DATA / "test_scenarios" / slug
        folder.mkdir(parents=True, exist_ok=True)
        for k, t in scenario_tables(sides, drivers, base).items():
            t.to_csv(folder / f"{k}.csv", index=False)
        if "Home heat pumps" in sides:
            (folder / "heating.csv").write_text(pumps.read_text())
        scenario.FOLDER, usual = folder.parent, scenario.FOLDER
        try:
            project.run(slug, workers=8)
        finally:
            scenario.FOLDER = usual
        full = compare_reeds.ours(YEAR, slug).sum(axis=1).reindex(base.index).to_numpy(float)
        full = np.array(peaks(full[:, None], blocks))[:, 0]
        rows += [(name, k, *(v - center)) for k, v in (("added", added), ("full model", full))]
    t = pd.DataFrame(rows, columns=["case", "method", "TWh", "summer_GW", "winter_GW"])
    t.to_csv(c.RESULTS / "sensitivity_combined.csv", index=False)
    print(t.round(1).to_string())


def figure(t):
    t = t[t["kind"] == "driver"]
    names = list(t["name"].drop_duplicates())[::-1]
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.6), sharey=True)
    for a, k, label in zip(ax, ("TWh", "summer_GW", "winter_GW"), ("Energy, TWh", "Summer peak, GW", "Winter peak, GW")):
        for side, color in (("low", plots.BLUE), ("high", plots.ORANGE)):
            v = t[t["side"] == side].set_index("name")[k].reindex(names)
            a.barh(names, v, color=color, height=0.62, label=f"{side.title()} case")
            for i, x in enumerate(v):
                if abs(x) >= 0.5:
                    a.annotate(f"{x:+.0f}", (x, i), xytext=(3 if x > 0 else -3, 0), textcoords="offset points",
                               ha="left" if x > 0 else "right", va="center", fontsize=7.5, color=plots.MUTED)
        a.axvline(0, color=plots.MUTED, lw=0.8)
        a.set_title(f"Change in {label[0].lower() + label[1:]}")
        a.grid(axis="y", visible=False)
        a.grid(axis="x", visible=True)
        a.margins(x=0.24)
        a.tick_params(axis="y", length=0, labelcolor=plots.INK)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(plots.OUT / "sensitivity.png", dpi=160)


if __name__ == "__main__":
    if sys.argv[1:] == ["combined"]:
        combined()
        raise SystemExit
    base, drivers, conditions = effects()
    year, blocks = season_blocks(base.index)
    total = base.sum(axis=1).to_numpy()
    center = np.array(peaks(total[:, None], blocks))[:, 0]
    print("central", center.round(1))
    rows = [("central", "Central case", "", "", *center)]
    for name, d in drivers.items():
        for side, v, text in (("low", d.low, d.low_text), ("high", d.high, d.high_text)):
            change = np.zeros(3) if v is None else np.array(peaks((total + v)[:, None], blocks))[:, 0] - center
            rows.append(("driver", name, side, text, *change))
    for name, v in conditions.items():
        rows.append(("condition", name, "", "", *(np.array(peaks((total + v)[:, None], blocks))[:, 0] - center)))
    t = pd.DataFrame(rows, columns=["kind", "name", "side", "case", "TWh", "summer_GW", "winter_GW"])
    t.to_csv(c.RESULTS / "sensitivity.csv", index=False)
    print(t.round(1).to_string())
    mc = draws(base, drivers, blocks)
    q = mc.drop(columns="years_winter_above").quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    q.loc["winter above summer"] = [np.nan, np.nan, (mc["winter_GW"] > mc["summer_GW"]).mean()]
    n = mc["years_winter_above"]
    print(f"winter peak above summer peak: average of years in {(mc['winter_GW'] > mc['summer_GW']).mean():.2%} of draws, "
          f"in at least one weather year in {(n > 0).mean():.2%}, in {n.mean() / 15:.2%} of all weather years")
    q.to_csv(c.RESULTS / "sensitivity_draws.csv")
    print(q.round(2).to_string())
    yearly = pd.Series(total, base.index).groupby(year).agg(["sum", "max"])
    print("by weather year: TWh", (yearly["sum"].agg(["min", "max"]) / 1e6).round(0).tolist(),
          "peak GW", (yearly["max"].agg(["min", "max"]) / 1e3).round(0).tolist())
    figure(t)
