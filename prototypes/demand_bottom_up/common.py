"""Paths, state lists, weather, calendar and EIA readers shared by the demand model."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

HERE = Path(__file__).parent
DATA, RAW, RESULTS = HERE / "data", HERE / "data" / "raw", HERE / "results"
STATE_NAMES = {
    "AL": "Alabama", "AR": "Arkansas", "AZ": "Arizona", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DC": "District of Columbia", "DE": "Delaware", "FL": "Florida",
    "GA": "Georgia", "IA": "Iowa", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "MA": "Massachusetts", "MD": "Maryland", "ME": "Maine",
    "MI": "Michigan", "MN": "Minnesota", "MO": "Missouri", "MS": "Mississippi", "MT": "Montana",
    "NC": "North Carolina", "ND": "North Dakota", "NE": "Nebraska", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NV": "Nevada", "NY": "New York", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
    "VA": "Virginia", "VT": "Vermont", "WA": "Washington", "WI": "Wisconsin",
    "WV": "West Virginia", "WY": "Wyoming"}
STATES = list(STATE_NAMES)
DIVISIONS = {
    1: "CT MA ME NH RI VT", 2: "NJ NY PA", 3: "IL IN MI OH WI", 4: "IA KS MN MO ND NE SD",
    5: "DC DE FL GA MD NC SC VA WV", 6: "AL KY MS TN", 7: "AR LA OK TX",
    8: "AZ CO ID MT NM NV UT WY", 9: "CA OR WA"}
DIVISION = {s: d for d, states in DIVISIONS.items() for s in states.split()}
# Main time zone of each state's load (states split by a zone boundary take the larger part).
TZ = {s: "America/New_York" for s in
      "CT DC DE FL GA IN KY MA MD ME MI NC NH NJ NY OH PA RI SC VA VT WV".split()}
TZ |= {s: "America/Chicago" for s in
       "AL AR IA IL KS LA MN MO MS ND NE OK SD TN TX WI".split()}
TZ |= {s: "America/Denver" for s in "CO ID MT NM UT WY".split()}
TZ |= {s: "America/Los_Angeles" for s in "CA NV OR WA".split()}
TZ["AZ"] = "America/Phoenix"
SECTORS = ("residential", "commercial", "industrial", "transportation")


def hours(year):
    """Every hour (beginning, UTC) of a calendar year on the UTC-5 clock."""
    return pd.date_range(f"{year}-01-01 05:00", f"{year + 1}-01-01 04:00", freq="h", tz="UTC",
                         name="time")


@lru_cache(maxsize=None)
def weather(state):
    """Hourly ERA5 at population-weighted points. DC uses Maryland's."""
    path = DATA / "weather" / f"era5ncar_{'MD' if state == 'DC' else state}.parquet"
    w = pd.read_parquet(path).rename(columns={
        "temperature_2m": "t", "dew_point_2m": "td", "shortwave_radiation": "ghi",
        "wind_speed_10m": "ws"})
    # ERA5 radiation is the mean of the hour before its stamp; everything here is hour beginning.
    w["ghi"] = w["ghi"].shift(-1).fillna(0)
    # Magnus vapour pressure -> humidity ratio (g/kg at sea-level pressure).
    e = 6.112 * np.exp(17.67 * w["td"] / (w["td"] + 243.5))
    w["hr"] = 622 * e / (1013.25 - e)
    es = 6.112 * np.exp(17.67 * w["t"] / (w["t"] + 243.5))
    rh = (100 * e / es).clip(5, 100)
    w["twb"] = wet_bulb(w["t"], rh)
    return w


def wet_bulb(t, rh):
    """Stull (2011) wet-bulb temperature from dry bulb (C) and relative humidity (%)."""
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def calendar(index, state):
    """Local clock hour, month, day type (0 weekday, 1 Saturday, 2 Sunday or holiday)."""
    local = index.tz_convert(TZ[state])
    dates = local.tz_localize(None).normalize()
    holidays = USFederalHolidayCalendar().holidays(dates.min(), dates.max())
    major = holidays[~((holidays.month == 10) | ((holidays.month == 11) & (holidays.day < 15))
                       | ((holidays.month == 2)))]  # Columbus, Veterans, Presidents: normal days
    friday = [d + pd.Timedelta(days=1) for d in holidays if d.month == 11 and d.day > 20]
    off = dates.isin(major.union(pd.DatetimeIndex(friday)))
    daytype = np.where(off | (local.dayofweek == 6), 2, np.where(local.dayofweek == 5, 1, 0))
    return pd.DataFrame({"hour": local.hour, "month": local.month, "daytype": daytype}, index=index)


@lru_cache(maxsize=None)
def eia_sales():
    """EIA-861M retail sales (MWh) and customers by year, month, state and sector."""
    raw = pd.read_excel(RAW / "eia861m/sales_revenue.xlsx", sheet_name="Monthly-States", header=None)
    body = raw.iloc[3:]
    body = body[pd.to_numeric(body[0], errors="coerce").notna()]
    out = []
    for i, sector in enumerate((*SECTORS, "total")):
        out.append(pd.DataFrame({
            "year": body[0].astype(int), "month": body[1].astype(int), "state": body[2],
            "sector": sector, "mwh": pd.to_numeric(body[5 + 4 * i], errors="coerce"),
            "customers": pd.to_numeric(body[6 + 4 * i], errors="coerce")}))
    return pd.concat(out).query("state in @STATE_NAMES").reset_index(drop=True)


def annual_sales(year):
    s = eia_sales().query("year == @year")
    return s.pivot_table(index="state", columns="sector", values="mwh", aggfunc="sum") / 1e6


@lru_cache(maxsize=None)
def solar_generation(year):
    """EIA-861M small-scale PV generation (MWh) by state and month."""
    raw = pd.read_excel(RAW / f"eia861m/small_scale_solar_{year}.xlsx",
                        sheet_name="Monthly Totals- States", header=None).iloc[3:]
    raw = raw[pd.to_numeric(raw[0], errors="coerce").notna()]
    g = raw[[8, 9, 10]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    total = pd.to_numeric(raw[11], errors="coerce").fillna(g)
    return pd.Series(total.to_numpy(), index=pd.MultiIndex.from_arrays(
        [raw[2], raw[1].astype(int)], names=["state", "month"])).sort_index()


@lru_cache(maxsize=None)
def degree_days():
    """EIA population-weighted degree days: columns hdd/cdd by (year, census division; 10 = US)."""
    out = {}
    for name, code in (("hdd", "11"), ("cdd", "12")):
        d = pd.read_csv(RAW / f"eia_mer/t01{code}.csv")
        d = d[d["YYYYMM"].astype(str).str.endswith("13")]
        out[name] = pd.Series(pd.to_numeric(d["Value"], errors="coerce").to_numpy(),
                              index=[d["YYYYMM"] // 100, d["Column_Order"]])
    return pd.DataFrame(out)


@lru_cache(maxsize=None)
def ev_registrations(year):
    html = (RAW / f"afdc/registrations_{year}.html").read_text()
    rows = {}
    for tr in re.findall(r"<tr.*?</tr>", html, re.S):
        cells = [re.sub(r"<[^>]+>|\s+", " ", c).strip()
                 for c in re.findall(r"<t[dh].*?</t[dh]>", tr, re.S)]
        if cells and cells[0] in STATE_NAMES.values():
            rows[cells[0]] = [int(c.replace(",", "")) for c in cells[1:3]]
    names = {v: k for k, v in STATE_NAMES.items()}
    out = pd.DataFrame(rows, index=["bev", "phev"]).T.rename(index=names)
    if len(out) != len(STATES):
        raise ValueError(f"{len(out)} states in the registration table")
    return out
