"""Reduce NREL's state-level building simulations to hourly electricity by end use.

ResStock 2025 R1 and ComStock 2025 R3 (amy2018 weather, baseline stock) publish one 15-minute CSV
per state x building type. Each is streamed, summed to hours, and only the electricity end uses are
kept. Timestamps are Eastern Standard Time at the *end* of each interval for every state; the output
is indexed by UTC hour-beginning. California commercial uses ComStock 2024 R2, because 2025 R3 left
out service water heating there (KI-006 in the dataset's KNOWN_ISSUES.md).

Output: data/buildings/{res,com}_{state}.parquet, MWh per hour, columns "end use|building type".

`--weather 2012` fetches the same baseline buildings run on 2012 weather into data/buildings2012;
only the out-of-sample test in shapes.py uses it. `--upgrade 4 --sectors res` fetches homes refitted with
cold climate heat pumps into data/buildings_up4, which project.py uses for the shape of future heating;
`--upgrade 55 --sectors com` does the same for businesses (variable speed heat pumps, 17 GB streamed), and 57
for standard heat pumps. The release's lookup file swaps 56 and 57 (KI-030): in the data, 56 is the package
with insulation. Likewise `--upgrade 16 --sectors res`
(insulation, air sealing and duct sealing) and `--upgrade 9 --sectors res` (heat pump water heaters), 16 GB each,
give the shapes of future home cooling and water heating. Package numbers differ between releases, so California uses R3 here.
"""

import argparse
import io
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BUCKET = "https://oedi-data-lake.s3.amazonaws.com"
ROOT = "nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock"
RELEASES = {"res": "2025/resstock_amy2018_release_1", "com": "2025/comstock_amy2018_release_3"}
COM_CA = "2024/comstock_amy2018_release_2"
RELEASES_2012 = {"res": "2025/resstock_amy2012_release_1", "com": "2025/comstock_amy2012_release_2"}
DATA = Path(__file__).parent / "data"
STATES = ("AL AR AZ CA CO CT DC DE FL GA IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE NH NJ "
          "NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY").split()
SKIP = {"net", "total", "purchased", "pv"}


def get(url, **kw):
    for attempt in range(6):
        try:
            r = requests.get(url, timeout=120, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def list_files(sector, state, year, upgrade=0):
    if year == 2012:
        release = RELEASES_2012[sector]
    else:
        release = COM_CA if (sector, state, upgrade) == ("com", "CA", 0) else RELEASES[sector]
    prefix = f"{ROOT}/{release}/timeseries_aggregates/by_state/upgrade={upgrade}/state={state}/"
    xml = get(f"{BUCKET}/", params={"list-type": 2, "prefix": prefix}).text
    return [k for k in re.findall(r"<Key>([^<]+\.csv)</Key>", xml)]


def end_use(column):
    m = re.fullmatch(r"out\.electricity\.(\w+)\.energy_consumption(?:\.\.kwh|\.kwh)?", column)
    return m.group(1) if m and m.group(1) not in SKIP else None


def reduce_file(key, year):
    raw = get(f"{BUCKET}/{key}").content
    header = pd.read_csv(io.BytesIO(raw), nrows=0).columns
    uses = {c: end_use(c) for c in header if end_use(c)}
    df = pd.read_csv(io.BytesIO(raw), usecols=["timestamp", *uses])
    hour = (pd.to_datetime(df.pop("timestamp")) - pd.Timedelta(minutes=15)).dt.floor("h")
    out = df.rename(columns=uses).groupby(hour).sum() / 1000
    if len(out) != 8760:  # 2012 runs leave out one day too
        raise ValueError(f"{key}: {len(out)} hours")
    out.index = (out.index + pd.Timedelta(hours=5)).tz_localize("UTC").rename("time")
    return out.loc[:, out.sum() > 0].astype("float32")


def reduce_state(sector, state, year=2018, upgrade=0):
    folder = "buildings" + (str(year) if year != 2018 else "") + (f"_up{upgrade}" if upgrade else "")
    path = DATA / folder / f"{sector}_{state}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return f"{path.name} cached"
    parts = {}
    for key in list_files(sector, state, year, upgrade):
        kind = re.search(rf"-{state.lower()}-(.+)\.csv$", key).group(1)
        parts[kind] = reduce_file(key, year)
    if not parts:
        raise ValueError(f"no files for {sector} {state}")
    df = pd.concat(parts, axis=1)
    df.columns = [f"{use}|{kind}" for kind, use in df.columns]
    df.to_parquet(path.with_suffix(".part"))
    path.with_suffix(".part").rename(path)
    return f"{path.name} {len(parts)} types {df.to_numpy().sum() / 1e6:.1f} TWh"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--weather", type=int, default=2018, choices=(2012, 2018))
    ap.add_argument("--upgrade", type=int, default=0, help="retrofit package, see above")
    ap.add_argument("--sectors", nargs="+", default=["res", "com"])
    ap.add_argument("--states", nargs="+", default=STATES)
    args = ap.parse_args()
    failed = 0
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(reduce_state, s, st, args.weather, args.upgrade): (s, st)
                for s in args.sectors for st in args.states}
        for job in as_completed(jobs):
            try:
                print(job.result(), flush=True)
            except Exception as e:  # report and carry on; a rerun picks up what is missing
                failed += 1
                print("FAILED", jobs[job], repr(e)[:200], flush=True)
    sys.exit(bool(failed))
