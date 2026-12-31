"""National energy by end use (AEO2025) and the state shares used to spread it.

AEO2025 Reference starts in 2024. `national(year)` moves the 2024 values to another year with EIA
degree days (space conditioning) and EIA customer counts (everything else in buildings).
"""

import hashlib
import json
import os
import re
import zipfile
from functools import lru_cache

import pandas as pd

import common as c

TWH_PER_QUAD = 293.07107
AEO = "AEO.2025.REF2025."
RES_NAMES = {"heating": "Space Heating", "cooling": "Space Cooling", "water": "Water Heating",
             "fans": "Fans and Pumps", "refrigerator": "Refrigeration", "freezer": "Freezers",
             "dryer": "Clothes Dryers", "washer": "Clothes Washers", "dishwasher": "Dishwashers",
             "cooking": "Cooking", "lighting": "Lighting", "television": "Televisions",
             "computers": "Computers", "other": "Other Uses"}
COM_NAMES = {"heating": "Space Heating", "cooling": "Space Cooling", "water": "Water Heating",
             "ventilation": "Ventilation", "lighting": "Lighting", "refrigeration": "Refrigeration",
             "cooking": "Cooking", "office": "Office Equipment", "computing": "Computing",
             "other": "Other Uses"}
# AEO industry -> (series name, NAICS codes of the matching dsgrid / QCEW sectors)
IND = {
    "food": ("Food Industry : Energy Use", "311 312"),
    "paper": ("Paper Industry : Energy Use", "322"),
    "bulk_chemicals": ("Bulk Chemical : Energy Use : Heat and Power", "3251 3252 3253"),
    "light_chemicals": ("Other Manufacturing : Light Chemicals : Use", "3254 3255 3256 3259"),
    "refining": ("Refining Industry : Total Energy Use", "324"),
    "glass": ("Glass Industry : Energy Use", "3272"),
    "cement": ("Cement Industry : Energy Use", "3273"),
    "steel": ("Iron and Steel : Energy Use", "3311 3312"),
    "aluminum": ("Aluminum Industry : Energy Use", "3313"),
    "fabricated_metal": ("Metal-based Durables : Fabricated Metal Products : Use", "332"),
    "machinery": ("Metal-based Durables : Machinery : Use", "333"),
    "computers_electronics": ("Metal-based Durables : Computers : Use", "334"),
    "electrical": ("Metal-based Durables : Electrical Equipment : Use", "335"),
    "transport_equipment": ("Metal-based Durables : Transportation Equipment : Use", "336"),
    "agriculture": ("Nonmanufacturing : Energy Use : Agriculture", "11"),
    "construction": ("Nonmanufacturing : Energy Use : Construction", "23"),
    "mining": ("Nonmanufacturing : Energy Use : Mining", "21"),
}
OTHER_MANUFACTURING = "313 314 315 316 321 323 326 3271 3274 3279 3314 3315 337 339"


AEO_SERIES = (r"Residential : Electricity : |Commercial : Purchased Electricity : |"
              r"Purchased Electricity|Transportation Energy Use|Total Vehicle Stock|"
              r"Freight : Truck Stock : Use : |Energy Use : \w+ : Electricity, |Degree Days|Main Space Heaters|"
              r"Commercial : Nonmarketed Renewable Fuels : Solar Photovoltaic|"
              r"Building Shell Efficiency Index|Stock Average Efficiency : Water Heaters : Electric")


@lru_cache(maxsize=None)
def aeo_table():
    """AEO2025 Reference series used here: rows (name, units), one column per year."""
    source = c.RAW / "aeo/AEO2025.zip"
    # The name changes with the series wanted and with the download, so an old copy is never read.
    key = hashlib.sha256(f"{AEO} {AEO_SERIES} {source.stat().st_size} {source.stat().st_mtime_ns}".encode()).hexdigest()[:8]
    cache = c.DATA / f"aeo_reference_{key}.parquet"
    if not cache.exists():
        keep, rows = re.compile(AEO_SERIES), {}
        with zipfile.ZipFile(source).open("AEO2025.txt") as f:
            for line in f:
                if AEO.encode() not in line[:80]:
                    continue
                d = json.loads(line)
                name = d["name"].replace(", Reference, AEO2025", "")
                if keep.search(name) and "units" in d and "data" in d:
                    rows[name, d["units"]] = {str(y): v for y, v in d["data"]}
        table = pd.DataFrame(rows).T.apply(pd.to_numeric, errors="coerce")
        table.index.names = ["name", "units"]
        part = cache.with_suffix(f".{os.getpid()}.part")  # renamed when whole: runs may start side by side
        table.reset_index().to_parquet(part)
        part.rename(cache)
    return pd.read_parquet(cache).set_index(["name", "units"])


@lru_cache(maxsize=None)
def aeo(year=2024):
    return aeo_table()[str(year)].dropna().to_dict()


def _tbtu(name, year):
    a = aeo(year)
    for key in (f"{name} : Purchased Electricity",
                f"{name} : Purchased Electricity excluding Oil Shale"):
        if (key, "trillion Btu") in a:
            return a[key, "trillion Btu"] * TWH_PER_QUAD / 1000
    raise KeyError(name)


def aeo_energy(year):
    """AEO's own TWh by (sector, end use), on AEO's assumed weather."""
    a, out = aeo(year), {}
    for sector, prefix, names in (
            ("residential", "Residential : Electricity", RES_NAMES),
            ("commercial", "Commercial : Purchased Electricity", COM_NAMES)):
        for use, label in names.items():
            out[sector, use] = a[f"{prefix} : {label}", "quads"] * TWH_PER_QUAD
    for use, (name, _) in IND.items():
        out["industrial", use] = _tbtu(name, year)
    total = (a["Industrial : Total Industrial Sector Use Excluding H2 Production : "
               "Purchased Electricity", "quads"]) * TWH_PER_QUAD
    out["industrial", "other_manufacturing"] = total - sum(
        v for (s, _), v in out.items() if s == "industrial")
    out["transportation", "rail"] = TWH_PER_QUAD / 1000 * sum(
        a[f"Transportation Energy Use : Rail : {k} Rail : Electricity", "trillion Btu"]
        for k in ("Commuter", "Intercity", "Transit"))
    return pd.Series(out)


def national(year=2023):
    """TWh by (sector, end use) for a past year, before data centers and EVs are split out."""
    out, dd = aeo_energy(2024), c.degree_days()
    cust = c.eia_sales().groupby(["year", "sector"])["customers"].sum()
    for sector in ("residential", "commercial"):
        out[sector] = (out[sector] * cust[year, sector] / cust[2024, sector]).to_numpy()
        out[sector, "heating"] *= dd.hdd[year, 10] / dd.hdd[2024, 10]
        out[sector, "cooling"] *= dd.cdd[year, 10] / dd.cdd[2024, 10]
    return out


def ev_kwh_per_vehicle(phev_share=0.4, year=2024):
    """Annual charging per battery EV implied by AEO's light-duty energy and stock; a plug-in
    hybrid counts as `phev_share` of a battery EV."""
    a = aeo(year)
    stock = "Light-Duty Vehicle Sales : Total Vehicle Stock"
    bev, phev = (a[f"{stock} : {k}", "millions"] for k in ("Electric", "Plug-in Electric Hybrid"))
    twh = a["Transportation Energy Use : Light-Duty Vehicle : Electricity", "trillion Btu"]
    return twh * TWH_PER_QUAD / (bev + phev_share * phev)


def _state(titles):
    """State codes of QCEW's statewide area titles, such as "Texas -- Statewide"."""
    return titles.str.replace(r" -- Statewide|, not unknown", "", regex=True).map({v: k for k, v in c.STATE_NAMES.items()})


@lru_cache(maxsize=None)
def food_employment(code):
    """QCEW 2023 private employment by state: 445 food and beverage retailers, 722 restaurants and bars."""
    with zipfile.ZipFile(c.RAW / "qcew/2023_annual_by_industry.zip") as z:
        name = next(n for n in z.namelist() if f"2023.annual {code} " in n)
        d = pd.read_csv(z.open(name), dtype=str)
    d = d[(d["own_code"] == "5") & d["area_fips"].str.endswith("000")]
    out = d["annual_avg_emplvl"].astype(float).groupby(_state(d["area_title"])).sum().reindex(c.STATES)
    if not (out > 0).all():
        raise ValueError(f"no employment for {code} in {out.index[~(out > 0)].tolist()}")
    return out


@lru_cache(maxsize=None)
def employment():
    """QCEW 2023 employment by (NAICS 3- or 4-digit or sector, state). Where BLS suppresses a
    state's figure, establishments times the national employment per establishment stand in."""
    out = {}
    with zipfile.ZipFile(c.RAW / "qcew/2023_annual_by_industry.zip") as z:
        for name in z.namelist():
            m = re.search(r"2023\.annual (\d{2,4}) (?:NAICS )?", name)
            if not m or not (len(m[1]) == 4 and m[1][0] == "3" or m[1] in ("11", "21", "23")):
                continue
            d = pd.read_csv(z.open(name), dtype=str, usecols=[
                "area_fips", "own_code", "area_title", "disclosure_code",
                "annual_avg_estabs_count", "annual_avg_emplvl"])
            d = d[(d["own_code"] == "5") & d["area_fips"].str.endswith("000")]
            d = d.assign(emp=d["annual_avg_emplvl"].astype(float),
                         est=d["annual_avg_estabs_count"].astype(float))
            us = d[d["area_fips"] == "US000"]
            d = d[d["area_fips"].str[:2].str.isdigit()]
            d["state"] = _state(d["area_title"])
            hidden = d["disclosure_code"] == "N"
            per_est = ((us["emp"].iloc[0] - d.loc[~hidden, "emp"].sum())
                       / max(d.loc[hidden, "est"].sum(), 1)) if len(us) else 0
            d.loc[hidden, "emp"] = d["est"] * max(per_est, 0)
            out[m[1]] = d.dropna(subset=["state"]).groupby("state")["emp"].sum()
    return pd.DataFrame(out).T.reindex(columns=c.STATES).fillna(0)
