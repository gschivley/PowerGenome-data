"""EIA-930 hourly demand for regions that line up with whole states.

A region is a set of balancing areas (or their subregions) and the share of each state's 2023 retail
sales served inside them (EIA-861), so the model's states can be added up to match the meter.
"""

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


@lru_cache(maxsize=None)
def sales_shares():
    """Share of each state's 2023 sales by balancing area (bundled plus delivery-only sales)."""
    d = pd.read_excel(c.RAW / "eia861/2023/Sales_Ult_Cust_2023.xlsx", sheet_name="States", header=2)
    d = d[d["Service Type"].isin(["Bundled", "Delivery"])]
    mwh = pd.to_numeric(d["Megawatthours.4"], errors="coerce").fillna(0)
    t = mwh.groupby([d["State"], d["BA Code"].str.strip()]).sum().unstack(fill_value=0)
    return t.div(t.sum(axis=1), axis=0).reindex(c.STATES)


def clean(s):
    """Drop impossible values (zeros, and spikes or dropouts against the surrounding week)."""
    s = s.where(s > 0)
    med = s.rolling(24 * 7, center=True, min_periods=24).median()
    s = s.where((s < 2.6 * med) & (s > 0.3 * med))
    jump = (s / s.rolling(5, center=True, min_periods=2).median() - 1).abs()
    return s.where(jump < 0.3)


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
    return t.apply(clean)


def region(year, name):
    """(observed MW, {state: share of that state's load inside the region})."""
    parts, codes, states = REGIONS[name]
    a = areas(year)
    obs = a[[p for p in parts if p in a and a[p].notna().mean() > 0.4]]
    share = sales_shares()[[k for k in codes if k in sales_shares()]].sum(axis=1)
    share = share[share > 0.002] if states is None else share[states]
    return obs.sum(axis=1, min_count=obs.shape[1]), share[np.isfinite(share)].to_dict()
