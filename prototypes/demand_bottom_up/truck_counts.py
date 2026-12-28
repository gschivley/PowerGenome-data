"""Truck traffic by day and hour, from New York State DOT's continuous vehicle classification counts.

    uv run --with python-calamine python truck_counts.py    # writes inputs/truck_days.csv, truck_hours.csv

Hourly counts by direction and FHWA vehicle class, 2018, 2019 and 2022 (2020-21 left out for the pandemic),
about 90 stations and 110 MB. Single units are classes 5-7, combinations classes 8-13. Days with a
missing hour and federal holidays are dropped; each station's Saturdays and Sundays are compared with its own
weekdays in the same month. Vehicles passing a counter are a sample of miles driven, which is what charging follows.
"""

import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

import common as c

SEARCH = "https://dot.ny.gov/dam_api/search"  # behind the page .../technical-services/data/traffic-data
FOLDER = c.RAW / "nysdot_class"
YEARS = (2018, 2019, 2022)
GROUPS = {"single": range(5, 8), "combination": range(8, 14)}
INTERSTATE = (1, 11)  # functional classes: rural, urban
KEY = ["RCSTA", "fc", "FEDERAL_DIRECTION"]


def fetch():
    FOLDER.mkdir(parents=True, exist_ok=True)
    files, offset = {}, 0
    while True:
        r = requests.get(SEARCH, timeout=60, params={"query": "filename:(CC_CLASS*)", "limit": 100,
                                                     "offset": offset, "expand": "embeds", "sort": "filename"})
        r.raise_for_status()
        items = r.json()["items"]
        files |= {x["filename"]: x["embeds"]["original"]["url"] for x in items}
        offset += 100
        if len(items) < 100:
            break
    names = [n for n in files if re.fullmatch(rf"CC_Class_Data_R\d\d_({'|'.join(map(str, YEARS))})\.zip", n)]
    def get(name):
        if not (FOLDER / name).exists():
            r = requests.get(files[name], timeout=300)
            r.raise_for_status()
            (FOLDER / name).write_bytes(r.content)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, names))
    return [FOLDER / n for n in sorted(names)]


def read(path):
    """Trucks by station, direction, date and hour (0-23), lanes added up."""
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        body = io.BytesIO(z.read(name))
    d = pd.read_csv(body, low_memory=False) if name.endswith("csv") else pd.read_excel(body, engine="calamine")
    d.columns = [str(x).strip().upper() for x in d.columns]
    d = d[pd.to_numeric(d["TOTAL"], errors="coerce") > 0]  # blank or zero: no count
    out = pd.DataFrame({
        "RCSTA": d["RCSTA"].astype(str), "fc": pd.to_numeric(d["FUNCTIONAL_CLASS"], errors="coerce"),
        "FEDERAL_DIRECTION": d["FEDERAL_DIRECTION"].astype(str),
        "date": pd.to_datetime(dict(year=d["YEAR"], month=d["MONTH"], day=d["DAY"])),
        "hour": pd.to_numeric(d["DATA_INTERVAL"]).astype(int) - 1})
    for g, classes in GROUPS.items():
        out[g] = d[[f"CLASS_F{i}" for i in classes]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    return out.groupby([*KEY, "date", "hour"])[list(GROUPS)].sum().reset_index()


def summarize(d):
    """(Saturday and Sunday / weekday trucks by group and road, combinations on interstates by hour)."""
    d = d[d.groupby([*KEY, "date"])["hour"].transform("nunique") == 24]
    d = d[~d["date"].isin(USFederalHolidayCalendar().holidays(d["date"].min(), d["date"].max()))]
    dow = d["date"].dt.dayofweek
    d = d.assign(day=np.select([dow == 5, dow == 6], ["saturday", "sunday"], "weekday"),
                 month=d["date"].dt.to_period("M"))
    daily = d.groupby([*KEY, "month", "day", "date"])[list(GROUPS)].sum()
    m = daily.groupby([*KEY, "month", "day"]).mean().unstack("day").dropna()
    road = m.index.get_level_values("fc").isin(INTERSTATE)
    rows = {}
    for g in GROUPS:
        for name, part in (("all", m), ("interstate", m[road]), ("other", m[~road])):
            t = part[g].sum()
            rows[g, name] = {"stations": part.index.get_level_values("RCSTA").nunique(),
                             "saturday": t["saturday"] / t["weekday"], "sunday": t["sunday"] / t["weekday"]}
    hours = d[d["fc"].isin(INTERSTATE)].groupby(["hour", "day"])["combination"].sum().unstack()
    hours = hours[["weekday", "saturday", "sunday"]]
    return (pd.DataFrame(rows).T.rename_axis(["trucks", "road"]).astype({"stations": int}),
            hours / hours.sum())


if __name__ == "__main__":
    paths = fetch()
    with ProcessPoolExecutor(8) as pool:
        days, hours = summarize(pd.concat(pool.map(read, paths)))
    for name, t in (("truck_days", days), ("truck_hours", hours)):
        with open(c.HERE / f"inputs/{name}.csv", "w") as f:
            f.write("# New York State DOT continuous vehicle classification counts, 2018, 2019 and 2022; "
                    "made by truck_counts.py\n")
            t.to_csv(f, float_format="%.4f")
        print(t.round(3).to_string())
