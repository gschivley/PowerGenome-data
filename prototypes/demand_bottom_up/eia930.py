"""EIA-930 hourly demand for regions that line up with whole states.

A region is a set of balancing areas (or their subregions) and the share of each state's 2023 retail
sales, by sector, served inside them (EIA-861), so the model's states can be added up to match the meter.
"""

import re
from functools import lru_cache

import numpy as np
import pandas as pd

import common as c
import ferc714

# region: (930 areas, EIA-861 balancing-area codes, states allowed; None = every state with sales there)
REGIONS = {
    "ME": (["ISNE:4001"], ["ISNE"], ["ME"]), "NH": (["ISNE:4002"], ["ISNE"], ["NH"]),
    "VT": (["ISNE:4003"], ["ISNE"], ["VT"]), "CT": (["ISNE:4004"], ["ISNE"], ["CT"]),
    "RI": (["ISNE:4005"], ["ISNE"], ["RI"]),
    "MA": (["ISNE:4006", "ISNE:4007", "ISNE:4008"], ["ISNE"], ["MA"]),
    "NY": (["NYIS"], ["NYIS"], ["NY"]),
    "NJ": (["PJM:AE", "PJM:JC", "PJM:PS", "PJM:RECO"], ["PJM"], ["NJ"]),
    "PJM": (["PJM"], ["PJM"], None),
    "Carolinas": (["DUK", "CPLE", "CPLW", "SC", "SCEG"], ["DUK", "CPLE", "CPLW", "SC", "SCEG"], None),
    "Southern": (["SOCO"], ["SOCO"], None),
    "FL": (["FPL", "FPC", "TEC", "SEC", "FMPP", "JEA", "TAL", "GVL", "HST"],
           ["FPL", "FPC", "TEC", "SEC", "FMPP", "JEA", "TAL", "GVL", "HST"], ["FL"]),
    "TVA": (["TVA"], ["TVA"], None), "KY (LGEE)": (["LGEE"], ["LGEE"], None),
    "MISO": (["MISO"], ["MISO"], None),
    "MI+WI": (["MISO:0027"], ["MISO"], ["MI", "WI"]),
    "SPP": (["SWPP"], ["SWPP"], None),
    "TX (ERCOT)": (["ERCO"], ["ERCO"], ["TX"]),
    "CO": (["PSCO"], ["PSCO"], ["CO"]), "NM": (["PNM"], ["PNM"], ["NM"]),
    "AZ": (["AZPS", "SRP", "TEPC"], ["AZPS", "SRP", "TEPC"], ["AZ"]),
    "NV": (["NEVP"], ["NEVP"], ["NV"]), "MT": (["NWMT"], ["NWMT"], ["MT"]),
    "UT+ID+WY": (["PACE", "IPCO"], ["PACE", "IPCO"], None),
    "OR+WA": (["BPAT", "PACW", "PGE", "PSEI", "SCL", "TPWR", "GCPD", "DOPD", "CHPD", "AVA"],
              ["BPAT", "PACW", "PGE", "PSEI", "SCL", "TPWR", "GCPD", "DOPD", "CHPD", "AVA"], None),
    "CA": (["CISO", "LDWP", "BANC", "TIDC", "IID"], ["CISO", "LDWP", "BANC", "TIDC", "IID"], ["CA"]),
}


# Readings that are wrong for a known period, UTC, start inclusive, end exclusive. Rhode Island's load jumps by 0.6 GW, half as much
# again, at midnight on 15 July 2024 and drops back at the next midnight. No other zone of New England changes.
# The 2025 ones were found without the model, before it was scored on that year (docs/test_2025.md).
FAULTS = {"ISNE:4005": [("2024-07-15 04:00", "2024-07-16 04:00"), ("2025-04-17 04:00", "2025-04-18 04:00")],
          "LDWP": [("2025-01-20 08:00", "2025-01-23 08:00"), ("2025-07-11 16:00", "2025-07-14 07:00")],
          "PACW": [("2025-06-01 07:00", "2025-09-01 07:00")]}
SECTORS = {"residential": "Megawatthours", "commercial": "Megawatthours.1", "industrial": "Megawatthours.2",
           "transportation": "Megawatthours.3", "total": "Megawatthours.4"}


def _number(x):
    return pd.to_numeric(x, errors="coerce").fillna(0)


@lru_cache(maxsize=None)
def shares():
    """Share of each state's 2023 sales by balancing area: one column per sector, "total", and "solar".

    Sales are bundled plus delivery-only. Solar is net-metered capacity. An area's mix can be far from its
    state's: PNM has 60% of New Mexico's home sales, 32% of industrial sales and three quarters of the solar.
    Western Wisconsin (Northern States Power and Dairyland's cooperatives) is its own area, "MISO:LRZ1",
    because EIA-930's zone for Michigan and Wisconsin leaves it out."""
    d = pd.read_excel(c.RAW / "eia861/2023/Sales_Ult_Cust_2023.xlsx", sheet_name="States", header=2)
    d = d[d["Service Type"].isin(["Bundled", "Delivery"])]
    area = d["BA Code"].str.strip()
    west = (d["State"] == "WI") & ((d["Ownership"] == "Cooperative")
                                   | d["Utility Name"].str.startswith("Northern States Power"))
    mwh = pd.DataFrame({k: _number(d[v]) for k, v in SECTORS.items()})
    t = mwh.groupby([d["State"].rename("state"), area.mask(west, "MISO:LRZ1").rename("area")]).sum()
    n = pd.read_excel(c.RAW / "eia861/2023/Net_Metering_2023.xlsx", sheet_name=0, header=2)
    mw = _number(n["Total"]) * n["Type"].map({"DC": 0.8}).fillna(1)
    t["solar"] = mw.groupby([n["State"].rename("state"), n["BA Code"].str.strip().rename("area")]).sum()
    t["solar"] = t["solar"].fillna(0).clip(lower=0)
    whole = t.groupby("state").transform("sum")
    t = (t / whole.where(whole > 0)).astype(float)
    return t.apply(lambda x: x.fillna(t["total"]))


def clean(s):
    """Drop impossible values (zeros, and spikes or dropouts against the surrounding week)."""
    s = s.where(s > 0)
    med = s.rolling(24 * 7, center=True, min_periods=24).median()
    s = s.where((s < 2.6 * med) & (s > 0.3 * med))
    jump = (s / s.rolling(5, center=True, min_periods=2).median() - 1).abs()
    return s.where((jump < 0.3) & ~stuck(s))


def stuck(s, hours=6, spread=0.001):
    """True in runs of at least `hours` hours that stay within `spread` of one value: a frozen meter, not load.
    Southwest Power Pool's reading is 26,285 MW for most of 15 to 22 March 2024."""
    r = s.rolling(hours)
    flat = (r.max() - r.min()) < spread * r.mean()
    return flat[::-1].rolling(hours, min_periods=1).max()[::-1] > 0


@lru_cache(maxsize=None)
def solar_plants(year, area):
    """MW from the metered solar plants of a balancing area."""
    keys = ["Balancing Authority", "UTC Time at End of Hour"]
    # From mid-2024 EIA splits solar by whether the plant has a battery: "Solar with ..." and "Solar without ...".
    parts = [pd.read_csv(c.RAW / f"eia930/BAL_{year}_{h}.csv", thousands=",", low_memory=False, usecols=lambda x: x in keys
                         or re.fullmatch(r"Net Generation \(MW\) from Solar( with(out)? Integrated Battery Storage)?", x))
             for h in ("Jan_Jun", "Jul_Dec")]
    out = []
    for d in parts:
        d = d[d[keys[0]] == area]
        time = pd.to_datetime(d[keys[1]], format="%m/%d/%Y %I:%M:%S %p", utc=True) - pd.Timedelta(hours=1)
        mw = d.drop(columns=keys).astype(float).sum(axis=1, min_count=1)
        out.append(pd.Series(mw.to_numpy(), index=time))
    return pd.concat(out).groupby(level=0).mean().reindex(c.hours(year))


def published(year, area):
    """MW of a balancing area's EIA-930 demand as published."""
    use = ["Balancing Authority", "UTC Time at End of Hour", "Demand (MW)"]
    d = pd.concat(pd.read_csv(c.RAW / f"eia930/BAL_{year}_{h}.csv", thousands=",", low_memory=False, usecols=use)
                  for h in ("Jan_Jun", "Jul_Dec"))
    d = d[d[use[0]] == area]
    time = pd.to_datetime(d[use[1]], format="%m/%d/%Y %I:%M:%S %p", utc=True) - pd.Timedelta(hours=1)
    return pd.Series(d[use[2]].astype(float).to_numpy(), index=time).groupby(level=0).mean().reindex(c.hours(year))


@lru_cache(maxsize=None)
def areas(year):
    out = {}
    for kind, keys in (("BAL", ["Balancing Authority"]), ("SUB", ["Balancing Authority", "Sub-Region"])):
        d = pd.concat(pd.read_csv(c.RAW / f"eia930/{kind}_{year}_{h}.csv", thousands=",",
                                  low_memory=False,
                                  usecols=[*keys, "UTC Time at End of Hour", "Demand (MW)"])
                      for h in ("Jan_Jun", "Jul_Dec"))
        time = pd.to_datetime(d["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
        name = d[keys].astype(str).agg(":".join, axis=1) if len(keys) > 1 else d[keys[0]]
        t = pd.Series(d["Demand (MW)"].astype(float).to_numpy(),
                      index=[time - pd.Timedelta(hours=1), name])
        t = t.groupby(level=[0, 1]).mean().unstack()
        out[kind] = t.reindex(c.hours(year))
    t = pd.concat(out.values(), axis=1)
    # California ISO's EIA-930 demand is an hour late from mid-May 2022 to at least the end of 2023, and
    # counts batteries charging as demand (2 GW at midday in 2023). Its own load has neither problem.
    t["CISO"] = pd.read_csv(c.RAW / f"caiso/{year}.csv", index_col=0, parse_dates=True)["demand"].reindex(t.index)
    t["PSCO"] = ferc714.psco(year)  # its EIA-930 demand has worse faults; see ferc714.py
    for area, windows in FAULTS.items():
        for start, end in windows:
            t.loc[(t.index >= pd.Timestamp(start, tz="UTC")) & (t.index < pd.Timestamp(end, tz="UTC")), area] = np.nan
    t = t.apply(clean)
    # Rockland Electric (2% of New Jersey) reads 148 MW in every hour it reports, so its gaps lose nothing.
    t["PJM:RECO"] = 148.0
    return t


def region(year, name):
    """(observed MW, share of each state's sales by sector and of its solar inside the region)."""
    parts, codes, states = REGIONS[name]
    a = areas(year)
    obs = a[[p for p in parts if p in a and a[p].notna().mean() > 0.4]]
    if name == "MISO":
        codes = [*codes, "MISO:LRZ1"]
    t = shares()
    share = t[t.index.get_level_values("area").isin(codes)].groupby("state").sum()
    share = share[share["total"] > 0.002] if states is None else share.loc[states]
    return obs.sum(axis=1, min_count=obs.shape[1]), share[share.index.isin(c.STATES)]
