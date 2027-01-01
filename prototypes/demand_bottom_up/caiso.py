"""California ISO's own load and battery output, averaged from its 5-minute daily files to hours.

    uv run python caiso.py 2022 2023    # writes data/raw/caiso/{year}.csv
"""

import subprocess
import sys

import pandas as pd

import common as c

URL = "https://www.caiso.com/outlook/history/{}/{}.csv"
KINDS = {"demand": ("Current demand",), "storage": ("Total batteries", "Batteries")}  # column names over time
FOLDER = c.RAW / "caiso"


def download(dates):
    """Fetch missing days with curl, 8 at a time."""
    todo = [(d, k) for d in dates for k in KINDS if not (FOLDER / f"days/{k}_{d}.csv").exists()]
    if not todo:
        return
    (FOLDER / "days").mkdir(parents=True, exist_ok=True)
    config = "\n".join(f'url = "{URL.format(d, k)}"\noutput = "{FOLDER}/days/{k}_{d}.csv"' for d, k in todo)
    subprocess.run(["curl", "-sS", "--fail", "--retry", "3", "--max-time", "60", "--parallel", "--parallel-max", "8",
                    "--config", "-"], input=config, text=True)


def day(date, kind):
    """5-minute MW for one local day, indexed by UTC time; None if the file is missing."""
    path = FOLDER / f"days/{kind}_{date}.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d = d[d["Time"].astype(str).str.fullmatch(r"\d\d:\d\d")]
    v = pd.to_numeric(d[next(n for n in KINDS[kind] if n in d)], errors="coerce")
    v.index = pd.DatetimeIndex(pd.to_datetime(f"{date} " + d["Time"], format="%Y%m%d %H:%M")).tz_localize(
        c.TZ["CA"], ambiguous="NaT", nonexistent="NaT")  # clock-change hours are left out
    return v[v.index.notna() & ~v.index.duplicated()].tz_convert("UTC")


def fetch(year):
    dates = pd.date_range(f"{year - 1}-12-31", f"{year + 1}-01-01").strftime("%Y%m%d")
    download(dates)
    out = {}
    for kind in KINDS:
        parts = [day(d, kind) for d in dates]
        print(year, kind, "missing days:", [d for d, p in zip(dates, parts) if p is None])
        hour = pd.concat([p for p in parts if p is not None]).sort_index().resample("h")
        out[kind] = hour.mean().where(hour.count() >= 9)
    pd.DataFrame(out).reindex(c.hours(year)).round(1).to_csv(FOLDER / f"{year}.csv")


if __name__ == "__main__":
    for y in map(int, sys.argv[1:] or ("2022", "2023")):
        fetch(y)
