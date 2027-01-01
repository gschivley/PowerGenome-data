"""Compare modelled demand with EIA state sales (861M) and EIA-930 hourly demand.

    uv run python benchmark.py 2023 [--load load]

Outages (see outages.py): hours with widespread outages or load shed are never scored, and EIA sales
are compared after adding back the energy that customers without power would have used.
"""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

import build
import common as c
import eia930
import outages

LOSS = 0.051  # average T&D loss, share of generation (EPA eGRID2022, US grid gross loss)
LOSS_FIXED = 0.3  # share of losses that does not vary with load (transformer cores)
SECTOR = {"residential": "residential", "commercial": "commercial", "industrial": "industrial",
          "transportation": "transportation"}
SOLAR = "solar|small_scale"
EV_HOME = 0.8  # share of light-duty charging billed as residential, the rest commercial


TEST_FIT = 2022  # tests read loads fitted on this year; other fits have their own folders
FOLDERS = {f: f"{f}/fit_{TEST_FIT}" for f in ("load_calibrated", "load_corrected")}
PART = 0.05  # share of a region's load that must be affected by an event for the region's hour to be left out


def load(year, folder="load"):
    """Demand by state from data/`folder` (see FOLDERS), plus rooftop solar (negative) as SOLAR. The files hold demand only; metered load
    and EIA sales are net of rooftop solar, so comparing with them needs it."""
    out = {}
    for f in sorted((c.DATA / FOLDERS.get(folder, folder)).glob(f"{year}_*.parquet")):
        df = pd.read_parquet(f).astype(float)
        out[f.stem[-2:]] = df.assign(**{SOLAR: -build.solar(year, f.stem[-2:], df.index)})
    return out


def by_sector(df, state, year):
    """Hourly sales by EIA sector: EVs split home/public, rooftop solar netted by EIA's sector mix."""
    col = df.columns.str.split("|").str[0]
    out = pd.DataFrame({s: df.loc[:, col == s].sum(axis=1) for s in SECTOR})
    out["residential"] += EV_HOME * df["ev|light_duty"]
    out["commercial"] += (1 - EV_HOME) * df["ev|light_duty"]
    if SOLAR in df:
        for s, share in solar_mix(year).loc[state].items():
            out[s] += share * df[SOLAR]
    return out


def solar_mix(year):
    if year not in _MIX:
        raw = pd.read_excel(c.RAW / f"eia861m/small_scale_solar_{year}.xlsx",
                            sheet_name="Monthly Totals- States", header=None).iloc[3:]
        g = raw[[8, 9, 10]].apply(pd.to_numeric, errors="coerce").groupby(raw[2]).sum()
        g.columns = ["residential", "commercial", "industrial"]
        _MIX[year] = g.div(g.sum(axis=1).replace(0, np.nan), axis=0).reindex(c.STATES).fillna(1 / 3)
    return _MIX[year]


_MIX = {}


# Behind-the-meter solar in ISO-NE's load, MW AC on 1 July: ISO-NE's 2023 and 2024 PV forecasts, peak reduction by
# state over the regional ratio of reduction to capacity. ISO-NE counts many projects as supply, so this is less
# than EIA's small-scale capacity in most states. In Vermont it is more: 1-5 MW plants lower load there.
BEHIND_METER = {2022: ({"CT": 194.2, "MA": 482.0, "ME": 44.5, "NH": 49.2, "RI": 26.2, "VT": 140.8}, 0.295),
                2023: ({"CT": 222.3, "MA": 538.9, "ME": 65.7, "NH": 58.9, "RI": 35.7, "VT": 137.4}, 0.273),
                2024: ({"CT": 217.3, "MA": 554.3, "ME": 80.9, "NH": 65.9, "RI": 39.4, "VT": 138.8}, 0.255)}  # forecast


@lru_cache(maxsize=None)
def solar_seen(year, state):
    """Solar that lowers the state's metered load, as a multiple of EIA's small-scale solar."""
    if year > max(BEHIND_METER):  # later years keep the last ratio
        return solar_seen(max(BEHIND_METER), state)
    reduction, ratio = BEHIND_METER.get(year, ({}, 1))
    if state not in reduction:
        return 1.0
    raw = pd.read_excel(c.RAW / f"eia861m/small_scale_solar_{year}.xlsx",
                        sheet_name="Monthly Totals- States", header=None)
    july = raw[(raw[2] == state) & (pd.to_numeric(raw[1], errors="coerce") == 7)]
    return reduction[state] / ratio / float(july[7].iloc[0])


@lru_cache(maxsize=None)
def winter_solar(year, state):
    """By month, output of New England's metered solar plants over EIA's estimate for small solar, 1 in summer.

    Each is first divided by the month's sunshine and by its own May to August level. In January EIA has small solar
    making 1.6 to 1.8 times as much per unit of sunshine as in summer, but metered plants make 0.9 to 1.05 times,
    probably because of snow. Only December to March are changed, and only in what is scored."""
    out = pd.Series(1.0, range(1, 13))
    if state in BEHIND_METER[2022][0]:
        index = c.hours(year)
        month = index.tz_convert(c.TZ[state]).month
        sun = c.weather("MA")["ghi"].reindex(index).groupby(month).sum()  # where most plants are
        plants = eia930.solar_plants(year, "ISNE").groupby(month).sum() / sun
        small = build.solar(year, "MA", index).groupby(month).sum() / sun
        ratio = (plants / plants.loc[5:8].mean()) / (small / small.loc[5:8].mean())
        out.loc[[12, 1, 2, 3]] = ratio.loc[[12, 1, 2, 3]]
    return out


def seen_solar(df, state, year, share):
    """Solar as the region's meters see it, MW (negative)."""
    month = df.index.tz_convert(c.TZ[state]).month
    return df[SOLAR] * share["solar"] * solar_seen(year, state) * winter_solar(year, state).loc[month].to_numpy()


WHOLE = pd.Series(1.0, [*SECTOR, "solar"])


def metered(df, state, year, share=WHOLE):
    """Model load as the grid operator's meters would see it, MW at the customer, for `share` of the state."""
    gross = by_sector(df.drop(columns=SOLAR), state, year)
    return (gross * share[list(SECTOR)]).sum(axis=1) + seen_solar(df, state, year, share)


def metered_total(gross, df, state, year, share=WHOLE):
    """The same for a model without sectors (EER's), given this model's `df` for the solar and the sector mix."""
    mine = by_sector(df.drop(columns=SOLAR), state, year)
    inside = (mine * share[list(SECTOR)]).sum(axis=1) / mine.sum(axis=1)
    return gross * inside + seen_solar(df, state, year, share)


def solar_response(year, states=("ME", "NH", "VT", "CT", "RI", "MA", "NM")):
    """Response of metered load to sunshine, as a multiple of that of the modelled small-scale solar.
    A check on `solar_seen` from metered load; nothing uses it. Regression within each month, hour and day type for 9 am to 3 pm, with temperature and humidity."""
    out = {}
    for s in states:
        obs, share = eia930.region(year, s)
        w, cal = c.weather(s).reindex(obs.index), c.calendar(obs.index, s)
        solar = -build.solar(year, s, obs.index) * share.loc[s, "solar"]
        ok = ~outages.mask(year)[s] & obs.notna() & cal["hour"].between(9, 15)
        key = [cal["month"][ok], cal["hour"][ok], cal["daytype"].clip(upper=1)[ok]]
        x = pd.DataFrame({"ghi": w["ghi"], "t": w["t"], "t2": w["t"] ** 2, "hr": w["hr"]})[ok].astype(float)
        x -= x.groupby(key).transform("mean")
        slope = [np.linalg.lstsq(x, (y := v[ok].astype(float)) - y.groupby(key).transform("mean"),
                                 rcond=None)[0][0] for v in (obs, solar)]
        out[s] = slope[0] / slope[1]
    return pd.Series(out)


def busbar(mw):
    """Meter load to generation-level load, with losses that grow with load."""
    rate = LOSS * (LOSS_FIXED + (1 - LOSS_FIXED) * mw / mw.mean())
    return mw / (1 - rate)


def lost_energy(sectors, state, year):
    """MW not served because customers were without power (homes and businesses only)."""
    out = outages.share(year)[state]
    return sectors[["residential", "commercial"]].mul(out, axis=0)


def monthly(loads, year):
    """Model and EIA by state, month and sector (TWh). EIA months follow the local calendar."""
    eia = c.eia_sales().query("year == @year").set_index(["state", "month", "sector"])["mwh"]
    rows = []
    for s, df in loads.items():
        sec = by_sector(df, s, year)
        month = df.index.tz_convert(c.TZ[s]).month
        model = sec.groupby(month).sum().stack()
        lost = lost_energy(sec, s, year).groupby(month).sum().stack()
        t = pd.DataFrame({"model": model, "lost": lost}).fillna(0)
        t.index = pd.MultiIndex.from_tuples([(s, *i) for i in t.index],
                                            names=["state", "month", "sector"])
        t["eia"] = eia.reindex(t.index).fillna(0) + t["lost"]
        rows.append(t / 1e6)
    return pd.concat(rows)


def affected(flags, share, year):
    """Hours in which the flagged states of a region (`share` as from eia930.region) make up PART or more of its load.
    States weigh by their sales inside the region, so every model is scored, and corrected, on the same hours."""
    weight = share["total"] * c.annual_sales(year).sum(axis=1).reindex(share.index)
    return flags[list(share.index)].mul(weight / weight.sum()).sum(axis=1) >= PART - 1e-9


def hourly(loads, year, regions=None):
    """Observed and modelled MW by region with the outage mask, for regions whose states are built."""
    mask = outages.mask(year)
    out = {}
    for name in regions or eia930.REGIONS:
        obs, share = eia930.region(year, name)
        if set(share.index) - set(loads):
            continue
        model = sum(busbar(metered(loads[s], s, year, k)) for s, k in share.iterrows())
        out[name] = pd.DataFrame({"obs": obs, "model": model, "masked": affected(mask, share, year)})
    return out


def score(d):
    """Scores over the hours that are not masked. The top 100 are the hours of highest metered load. `top100_%` is the error of
    their mean, `top100_scaled_%` the same once the year's energy matches, `top100_hourly_%` the mean absolute error hour by
    hour, and `top100_shared` how many of them are also among the model's own top 100."""
    d = d[~d["masked"]].dropna()
    o, m = d["obs"], d["model"]
    shape = m * o.mean() / m.mean()
    day_o, day_m = o.groupby(o.index.floor("D")).mean(), shape.groupby(shape.index.floor("D")).mean()
    top = o.nlargest(100).index
    return {"avg_GW": o.mean() / 1e3, "energy_%": 100 * (m.mean() / o.mean() - 1),
            "corr": o.corr(m), "daily_corr": day_o.corr(day_m),
            "nrmse_%": 100 * ((m - o) ** 2).mean() ** 0.5 / o.mean(),
            "shape_nrmse_%": 100 * ((shape - o) ** 2).mean() ** 0.5 / o.mean(),
            "peak_%": 100 * (m.max() / o.max() - 1), "top100_%": 100 * (m[top].mean() / o[top].mean() - 1),
            "top100_scaled_%": 100 * (shape[top].mean() / o[top].mean() - 1),
            "top100_hourly_%": 100 * (m[top] / o[top] - 1).abs().mean(),
            "top100_shared": len(top.intersection(m.nlargest(100).index)),
            "load_factor": o.mean() / o.max(), "model_LF": m.mean() / m.max(),
            "masked_h": np.nan}


def peak_errors(t):
    """How well peaks are met, over regions."""
    size = ["top100_scaled_%", "top100_%", "top100_hourly_%", "peak_%"]
    return pd.concat([t[size].abs().mean().add_prefix("mean abs "), t[["top100_shared"]].median().add_prefix("median ")])


def summary(year, folder="load", show=True):
    loads = load(year, folder)
    mon = monthly(loads, year)
    ann = mon.groupby(["state", "sector"]).sum().unstack()
    tot = mon.groupby(["state", "month"]).sum()
    hrs = hourly(loads, year)
    table = pd.DataFrame({k: score(v) for k, v in hrs.items()}).T
    table["masked_h"] = [int(v["masked"].sum()) for v in hrs.values()]
    if show:
        print(f"== {folder} {year}: {len(loads)} states")
        sec = mon.groupby("sector")[["model", "eia", "lost"]].sum()
        sec["err_%"] = 100 * (sec["model"] / sec["eia"] - 1)
        err = (ann["model"] / ann["eia"] - 1) * 100
        sec["state MAPE_%"] = err.abs().mean()
        sec["weighted MAPE_%"] = 100 * (ann["model"] - ann["eia"]).abs().sum() / ann["eia"].sum()
        print(sec.round(2).to_string())
        t = tot.groupby("state")[["model", "eia"]].sum()
        print("state totals: MAPE %.1f%%" % (100 * (t.model / t.eia - 1).abs().mean()),
              "| monthly totals: MAPE %.1f%%" % (100 * (tot.model / tot.eia - 1).abs().mean()))
        print(table.round(2).to_string())
        print(peak_errors(table).round(2).to_string())
    return mon, table, hrs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("year", type=int, nargs="?", default=2023)
    ap.add_argument("--load", default="load")
    a = ap.parse_args()
    c.RESULTS.mkdir(exist_ok=True)
    m, t, _ = summary(a.year, a.load)
    m.to_csv(c.RESULTS / f"monthly_{a.load}_{a.year}.csv")
    t.to_csv(c.RESULTS / f"hourly_{a.load}_{a.year}.csv")
