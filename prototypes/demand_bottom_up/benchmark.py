"""Compare modelled demand with EIA state sales (861M) and EIA-930 hourly demand.

    uv run python benchmark.py 2023 [--load load]

Outages (see outages.py): hours with widespread outages or load shed are never scored, and EIA sales
are compared after adding back the energy that customers without power would have used.
"""

import argparse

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


def load(year, folder="load"):
    """Demand by state, plus rooftop solar (negative) as SOLAR. The files hold demand only; metered load
    and EIA sales are net of rooftop solar, so comparing with them needs it."""
    out = {}
    for f in sorted((c.DATA / folder).glob(f"{year}_*.parquet")):
        df = pd.read_parquet(f).astype(float)
        out[f.stem[-2:]] = df.assign(**{SOLAR: -build.solar(year, f.stem[-2:], df.index)})
    return out


def by_sector(df, state, year):
    """Hourly sales by EIA sector: EVs split home/public, rooftop solar netted by EIA's sector mix."""
    col = df.columns.str.split("|").str[0]
    out = pd.DataFrame({s: df.loc[:, col == s].sum(axis=1) for s in SECTOR})
    out["residential"] += EV_HOME * df["ev|light_duty"]
    out["commercial"] += (1 - EV_HOME) * df["ev|light_duty"]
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


# Solar that lowers ISO-NE's metered load, as a multiple of EIA's small-scale solar. ISO-NE counts many
# Massachusetts and Rhode Island projects as supply, and Vermont's 1-5 MW plants as lower load. From
# `solar_seen(2022)`; the other three states are near 1. This changes only what is scored, never the model.
SOLAR_SEEN = {"VT": 2.5, "RI": 0.2, "MA": 0.45}


def metered(df, state):
    """Model load as the grid operator's meters would see it, MW at the customer."""
    return df.sum(axis=1) + (SOLAR_SEEN.get(state, 1) - 1) * df[SOLAR]


def solar_seen(year, states=("ME", "NH", "VT", "CT", "RI", "MA")):
    """Response of metered load to sunshine, as a multiple of that of the modelled small-scale solar.

    Regression within each month, hour and day type for 9 am to 3 pm, with temperature and humidity."""
    out = {}
    for s in states:
        obs, _ = eia930.region(year, s)
        w, cal = c.weather(s).reindex(obs.index), c.calendar(obs.index, s)
        solar = -build.solar(year, s, obs.index)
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


def hourly(loads, year, regions=None):
    """Observed and modelled MW by region with the outage mask, for regions whose states are built."""
    mask = outages.mask(year)
    out = {}
    for name in regions or eia930.REGIONS:
        obs, share = eia930.region(year, name)
        if set(share) - set(loads):
            continue
        model = sum(busbar(metered(loads[s], s)) * k for s, k in share.items())
        weight = pd.Series({s: k * loads[s].sum(axis=1).mean() for s, k in share.items()})
        # A region's hour is dropped when states with at least 5% of its load are affected.
        bad = mask[list(share)].mul(weight / weight.sum()).sum(axis=1) >= 0.05
        out[name] = pd.DataFrame({"obs": obs, "model": model, "masked": bad})
    return out


def score(d):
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
            "load_factor": o.mean() / o.max(), "model_LF": m.mean() / m.max(),
            "masked_h": np.nan}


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
