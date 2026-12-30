"""Numbers and figures for METHODS.md and docs/: which end uses respond to temperature, and what the profiles look like.

    uv run --with matplotlib python method_figures.py    # needs build.py, calibrate.py and project.py output

The response is measured, not looked up: the calibrated 2023 model is run again with every hour 1 C warmer
(same relative humidity, sun and wind), and each end use's change is recorded.
"""

from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build
import calibrate
import common as c
import data_centers
import ev
import plots
import shapes
import trucks

YEAR = 2023
HEAT, COOL, AIR, WATER = plots.ORANGE, plots.BLUE, plots.CAT[2], plots.CAT[6]
GRAYS = ["#8c8c8c", "#b3b3b3", "#d4d4d4"]  # end uses that do not respond to temperature
# Panel -> [(label, columns, color)], stacked from the bottom.
STACKS = {
    "Homes": [
        ("Appliances and cooking", "residential|refrigerator residential|freezer residential|dryer residential|washer "
         "residential|dishwasher residential|cooking residential|television", GRAYS[0]),
        ("Lighting", "residential|lighting", GRAYS[1]),
        ("Plug loads and other", "residential|other", GRAYS[2]),
        ("Water heating", "residential|water", WATER), ("Fans and pumps", "residential|fans", AIR),
        ("Cooling", "residential|cooling", COOL), ("Heating", "residential|heating", HEAT)],
    "Businesses, without data centers": [
        ("Equipment and water heating", "commercial|equipment commercial|water", GRAYS[0]),
        ("Lighting", "commercial|lighting", GRAYS[1]),
        ("Water systems, street lighting", "commercial|water_systems commercial|street_lighting", GRAYS[2]),
        ("Refrigeration", "commercial|refrigeration", WATER), ("Ventilation", "commercial|ventilation", AIR),
        ("Cooling", "commercial|cooling", COOL), ("Heating", "commercial|heating", HEAT)],
    "Industry, rail, data centers and cars": [
        ("Industry and rail", "industrial transportation|rail", GRAYS[0]),
        ("Data center computing", "commercial|data_center_it", GRAYS[2]),
        ("Data center cooling and losses", "commercial|data_center_cooling", COOL),
        ("Car charging", "ev|light_duty", HEAT)]}
NAMES = {"res": "residential", "com": "commercial"}


def warmer(w, by=1.0):
    """The same weather `by` degrees warmer at the same relative humidity."""
    def vapour(t):
        return np.exp(17.67 * t / (t + 243.5))
    out = w.copy()
    out["t"] = w["t"] + by
    out["hr"] = w["hr"] * vapour(out["t"]) / vapour(w["t"])
    out["twb"] = w["twb"] + by  # close enough for a 1 C step
    return out


def state_loads(state):
    """(calibrated 2023 load, the same 1 C warmer), MW by detailed end use."""
    now = pd.read_parquet(c.DATA / f"load_calibrated/{YEAR}_{state}.parquet").astype(float)
    index, warm = now.index, now.copy()
    models = {name: shapes.Response(sector, state) for sector, name in NAMES.items()}
    def loads(name):
        d = build.building_load(models[name], index, YEAR).astype(float)
        return d.apply(lambda v: build.damp_day(v) if f"{name}|{v.name}" in build.DAY_USES else v)
    before = {name: loads(name) for name in models}
    charge = ev.shape(state, index)[0]
    original = c.weather
    hot = warmer(original(state))
    c.weather = lambda s: hot  # this process only; put back below
    try:
        for name in models:
            after = loads(name)
            for use in after:
                a, b = before[name][use], after[use]
                col = now[f"{name}|{use}"]
                if np.allclose(a, b):
                    continue
                if not np.allclose(a * col.sum() / a.sum(), col, rtol=1e-3, atol=1e-3 * col.max()):
                    raise ValueError(f"{state} {name} {use}: load is not the response times a constant")
                warm[f"{name}|{use}"] = b * col.sum() / a.sum()
        warm["ev|light_duty"] = now["ev|light_duty"] * ev.shape(state, index)[0] / charge
    finally:
        c.weather = original
    it = now["commercial|data_center_it"]
    warm["commercial|data_center_cooling"] = it * (data_centers.pue(hot.reindex(index)) - 1)
    return state, now, warm


def response_table(loads):
    """National energy by end use and its change per degree, for the year and for its hot and cold hours."""
    now = sum(n for n, _ in loads.values())
    warm = sum(w for _, w in loads.values())
    total, change = now.sum(axis=1), warm - now
    summer, winter = total.index.month.isin((6, 7, 8, 9)), total.index.month.isin((12, 1, 2))
    top = {k: total[m].nlargest(50).index for k, m in (("summer", summer), ("winter", winter))}
    t = pd.DataFrame({"twh": now.sum() / 1e6, "twh_per_c": change.sum() / 1e6,
                      "pct_per_c": 100 * change.sum() / now.sum()})
    for k, hours in top.items():
        t[f"{k}_peak_gw"] = now.loc[hours].mean() / 1e3
        t[f"{k}_peak_gw_per_c"] = change.loc[hours].mean() / 1e3
    return t


def example(state="TX", when="2023-08-17 22:00"):
    """Home cooling of one hour, step by step."""
    import json
    when = pd.Timestamp(when, tz="UTC")
    index = c.hours(YEAR)
    m = shapes.Response("res", state)
    raw, final = m.predict(index, raw=True)["cooling"], m.predict(index)["cooling"]
    growth = build.customers("residential").loc[YEAR, state] / build.customers("residential").loc[2018, state]
    scale = json.loads((c.DATA / f"load/scale_{YEAR}.json").read_text())["res|cooling"]
    factor = pd.read_csv(c.RESULTS / "factors_2022.csv", index_col=["state", "sector"]).loc[(state, "residential"), "cooling"]
    result = pd.read_parquet(c.DATA / f"load_calibrated/{YEAR}_{state}.parquet").loc[when, "residential|cooling"]
    print(f"\n{state} {when}: {c.weather(state).loc[when, ['t', 'hr', 'ghi']].round(1).to_dict()}")
    print(f"response {raw[when]:,.0f} MW; after lag {final[when]:,.0f}; customers x{growth:.3f}; AEO x{scale:.3f}; "
          f"calibration x{factor:.3f}; product {final[when] * growth * scale * factor:,.0f}; file {result:,.0f}")


def daily_profiles(loads):
    """Average weekday by local hour, January and July, summed over states; gray does not respond to temperature.
    One figure for all sectors, and one each for homes and businesses."""
    total = 0
    for s, (df, _) in loads.items():
        cal = c.calendar(df.index, s)
        keep = (cal["daytype"] == 0) & cal["month"].isin((1, 7))
        total = total + df[keep].groupby([cal["month"][keep], cal["hour"][keep]]).mean() / 1e3
    homes, businesses, _ = STACKS
    for name, titles in (("method_daily_profiles", list(STACKS)), ("homes_daily", [homes]), ("businesses_daily", [businesses])):
        fig, ax = plt.subplots(len(titles), 2, figsize=(9.5, 2.9 * len(titles)), sharex=True, sharey="row", squeeze=False)
        for row, title in zip(ax, titles):
            parts = STACKS[title]
            for a, month, label in zip(row, (1, 7), ("January", "July")):
                t = total.loc[month]
                y = [t[[x for x in t if x in cols.split() or x.split("|")[0] in cols.split()]].sum(axis=1)
                     for _, cols, _ in parts]
                y = [np.append(v, v.iloc[0]) for v in y]
                areas = a.stackplot(range(25), y, colors=[k for *_, k in parts], edgecolor="white", linewidth=0.8)
                a.set_title(f"{title}, {label}")
                a.set_xlim(0, 24)
                a.set_xticks(range(0, 25, 6))
            row[0].set_ylabel("GW")
            row[1].legend(areas[::-1], [k for k, *_ in parts][::-1], loc="center left", bbox_to_anchor=(1.02, 0.5))
        for a in ax[-1]:
            a.set_xlabel("Local hour, weekdays")
        fig.tight_layout()
        fig.savefig(plots.OUT / f"{name}.png", dpi=140)


def responses(states=("MN", "VA", "TX")):
    """Daily load of each building end use that responds, against the day's mean temperature."""
    panels = {"residential|heating": "Home heating", "residential|cooling": "Home cooling",
              "residential|fans": "Home fans and pumps", "residential|water": "Home water heating",
              "commercial|heating": "Business heating", "commercial|cooling": "Business cooling",
              "commercial|ventilation": "Business ventilation", "commercial|refrigeration": "Business refrigeration"}
    curves = {}
    for s in states:
        df = pd.read_parquet(c.DATA / f"projection_base/{s}.parquet")
        day = df.index.tz_convert(c.TZ[s]).tz_localize(None).normalize()
        t = c.weather(s)["t"].reindex(df.index).groupby(day).mean()
        load = 100 * df[list(panels)].groupby(day).mean() / df.sum(axis=1).mean()
        curves[s] = load.groupby((t / 2).round() * 2).agg(["mean", "size"])
    for name, prefix in (("method_temperature_response", ""), ("homes_temperature", "residential"),
                         ("businesses_temperature", "commercial")):
        cols = [x for x in panels if x.startswith(prefix)]
        rows = len(cols) // 4
        fig, ax = plt.subplots(rows, 4, figsize=(9.5, 0.6 + 2.15 * rows), sharex=True, squeeze=False)
        for s, color in zip(states, (COOL, AIR, HEAT)):
            for a, col in zip(ax.flat, cols):
                b = curves[s][col]
                b = b[b["size"] >= 20]
                a.plot(b.index, b["mean"], color=color, label=c.STATE_NAMES[s])
        for a, col in zip(ax.flat, cols):
            a.set_title(panels[col])
            a.set_ylim(0)
        for a in ax[:, 0]:
            a.set_ylabel("% of state mean load")
        for a in ax[-1]:
            a.set_xlabel("Daily mean, °C")
        fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper right", ncol=3)
        fig.tight_layout(rect=(0, 0, 1, 0.95 if rows > 1 else 0.9))
        fig.savefig(plots.OUT / f"{name}.png", dpi=140)


def data_center_cooling(states=("AZ", "VA", "OR")):
    """Power per unit of IT load, by temperature and on an average July day."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.1))
    t = np.arange(-25, 41.0)
    w = pd.DataFrame({"t": t, "twb": t})
    a.plot(t, data_centers.pue(w, 0), color=HEAT, label="Air cooled, by dry-bulb temperature")
    a.plot(t, data_centers.pue(w, 1), color=COOL, label="Evaporative, by wet-bulb temperature")
    a.plot(t, data_centers.pue(w, efficient=1), color=AIR, label="New efficient sites, 40% evaporative")
    a.set_title("Facility power / IT power (PUE) by temperature")
    a.set_xlabel("Temperature in the hour, °C")
    a.set_ylim(1)
    a.legend(loc="upper left")
    index = c.hours(YEAR)
    for s, color in zip(states, (HEAT, AIR, COOL)):
        cal = c.calendar(index, s)
        july = (cal["month"] == 7).to_numpy()
        day = data_centers.pue(c.weather(s).reindex(index))[july].groupby(cal["hour"][july]).mean()
        b.plot(day.index, day, color=color, label=c.STATE_NAMES[s])
    b.set_title("PUE on the average day of July 2023, today's equipment")
    b.set_xlabel("Local hour")
    b.set_xticks(range(0, 25, 6))
    b.set_ylim(1)
    b.legend(loc="lower left", ncol=3)
    fig.tight_layout()
    fig.savefig(plots.OUT / "data_centers_pue.png", dpi=140)


def industry(states=("ID", "CA", "TX", "OH")):
    """Industry's average week before and after damping, and its season in EIA sales."""
    index = c.hours(YEAR)
    frames, share, _ = build.nonbuilding_profiles()
    national = build.stock.national(YEAR)["industrial"]
    raw = kept = 0
    for s in c.STATES:
        df = pd.DataFrame({f"industrial|{g}": build.profile(frames[g], s, index) * share[g][s] * twh * 1e3
                           for g, twh in national.items()}, index=index)
        local = index.tz_convert(c.TZ[s])
        hour = local.dayofweek * 24 + local.hour
        raw = raw + df.sum(axis=1).groupby(hour).mean()
        kept = kept + build.damp(df, s).sum(axis=1).groupby(hour).mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.1))
    a.plot(raw.index, raw / raw.mean(), color="#8c8c8c", label="dsgrid's schedules")
    a.plot(kept.index, kept / kept.mean(), color=COOL, label="Used: 20% of the swing")
    a.set_xticks(range(0, 168, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], ha="left")
    a.set_title("Average week, 1 = mean load")
    a.set_ylim(0)
    a.legend(loc="lower left", ncol=2)
    for s, color in zip(states, plots.CAT):
        season = calibrate.industry_season(s, YEAR)
        b.plot(season.index, season, color=color, label=c.STATE_NAMES[s])
    b.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    b.set_title("Season from EIA industrial sales, 1 = mean load")
    b.set_ylim(0)
    b.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(plots.OUT / "industry_shape.png", dpi=140)
    print("industry week, highest and lowest hour:", *((x.max() / x.mean()).round(2) for x in (raw, kept)),
          *((x.min() / x.mean()).round(2) for x in (raw, kept)))


def charging():
    """Charging by local hour and day type, before temperature; 1 = the average weekday hour."""
    index = c.hours(YEAR)
    cal = c.calendar(index, "IL")
    shape = trucks.shapes("IL", index)
    cars = ev.tempo_profiles()[c.STATES].mean(axis=1) * 24
    shape.insert(0, "car", cars.reindex(pd.MultiIndex.from_arrays(
        [cal["daytype"].clip(upper=1), cal["hour"]])).to_numpy())
    titles = {"car": "Cars", "light_commercial": "Vans and light trucks", "medium": "Medium trucks",
              "regional": "Regional tractors", "long_haul": "Long haul, at depots", "en_route": "Long haul, on the road",
              "transit_bus": "Transit buses", "school_bus": "School buses"}
    mean = shape.groupby([cal["daytype"], cal["hour"]]).mean()
    mean /= mean.loc[0].mean()
    fig, ax = plt.subplots(2, 4, figsize=(9.5, 4.6), sharex=True)
    for a, (k, title) in zip(ax.flat, titles.items()):
        for day, name, color in ((0, "Weekday", COOL), (1, "Saturday", AIR), (2, "Sunday or holiday", HEAT)):
            a.plot(mean.loc[day].index, mean.loc[day][k], color=color, label=name,
                   lw=2, ls="--" if day == 2 else "-")
        a.set_title(title)
        a.set_ylim(0)
        a.set_xticks(range(0, 25, 6))
    for a in ax[1]:
        a.set_xlabel("Local hour")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper right", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(plots.OUT / "method_charging.png", dpi=140)


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        loads = {s: (n, w) for s, n, w in pool.map(state_loads, c.STATES)}
    t = response_table(loads)
    pd.set_option("display.width", 200)
    print(t.round(2).to_string())
    moves = t["twh_per_c"].abs() > 1e-6
    print("\nrespond:", sorted(t.index[moves]), "\nshare of energy, summer peak, winter peak in uses that respond:",
          *(round(t.loc[moves, k].sum() / t[k].sum(), 3) for k in ("twh", "summer_peak_gw", "winter_peak_gw")))
    print(t.sum().round(1).to_string())
    example()
    daily_profiles(loads)
    responses()
    data_center_cooling()
    industry()
    charging()
