"""Download the public inputs other than building simulations (see fetch_buildings.py).

Files already present are kept. `--only NAME` limits the run to paths containing NAME.
ERA5 state weather comes from fetch_weather.py.
"""

import argparse
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

RAW = Path(__file__).parent / "data" / "raw"
EIA = "https://www.eia.gov/electricity"
DSGRID = "https://oedi-data-lake.s3.amazonaws.com/dsgrid-2018-efs/dsgrid_site_energy_state_hourly"
TEMPO = ("https://nrel-pds-dsgrid.s3.amazonaws.com/tempo/tempo-2022/v1.0.0/state_level_simplified/"
         "table.parquet/scenario=reference/"
         "part-00002-09c7528a-4f52-4b31-a959-f50d217ea38c.c000.snappy.parquet")
FIGSHARE = "https://ndownloader.figshare.com/files"

FILES = {
    # EIA benchmarks and small-scale solar
    "eia861m/sales_revenue.xlsx": f"{EIA}/data/eia861m/xls/sales_revenue.xlsx",
    **{f"eia861m/small_scale_solar_{y}.xlsx":
       f"{EIA}/data/eia861m/archive/xls/small_scale_solar_{y}.xlsx" for y in (2022, 2023, 2024)},
    **{f"eia861/f861{y}.zip": f"{EIA}/data/eia861/archive/zip/f861{y}.zip" for y in (2022, 2023)},
    **{f"eia930/{short}_{y}_{h}.csv": f"{EIA}/gridmonitor/sixMonthFiles/EIA930_{long}_{y}_{h}.csv"
       for short, long in (("BAL", "BALANCE"), ("SUB", "SUBREGION"))
       for y in (2022, 2023, 2024) for h in ("Jan_Jun", "Jul_Dec")},
    # 2025, only for the test in docs/test_2025.md
    "eia861m/small_scale_solar_2025.xlsx": f"{EIA}/data/eia861m/archive/xls/small_scale_solar_2025.xlsx",
    **{f"eia930/{short}_2025_{h}.csv": f"{EIA}/gridmonitor/sixMonthFiles/EIA930_{long}_2025_{h}.csv"
       for short, long in (("BAL", "BALANCE"), ("SUB", "SUBREGION")) for h in ("Jan_Jun", "Jul_Dec")},
    # FERC Form 714 hourly load by planning area, cleaned by Catalyst Cooperative's PUDL (CC BY 4.0, 160 MB)
    "ferc714/hourly.parquet": "https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/stable/"
        "out_ferc714__hourly_planning_area_demand.parquet",
    # Degree days by census division (Monthly Energy Review tables 1.11 and 1.12)
    **{f"eia_mer/t01{t}.csv": f"https://www.eia.gov/totalenergy/data/browser/csv.php?tbl=T01.{t}"
       for t in (11, 12)},
    # AEO2025 bulk file (Reference case: national energy by end use and industry)
    **{f"reeds/demand_EER2025_{k}.h5":
       f"https://zenodo.org/api/records/18435264/files/demand_EER2025_{k}.h5/content"
       for k in ("Baseline_AEO2023", "IRAlow", "100by2050")},
    "aeo/AEO2025.zip": "https://www.eia.gov/opendata/bulk/AEO2025.zip",
    # ORNL EAGLE-I county outages, every 15 minutes (~1.2 GB a year)
    "eaglei/MCC.csv": f"{FIGSHARE}/42547708",
    "eaglei/coverage_history.csv": f"{FIGSHARE}/42547714",
    "eaglei/outages_2022.csv": f"{FIGSHARE}/42547897",
    "eaglei/outages_2023.csv": f"{FIGSHARE}/44574907",
    "eaglei/outages_2024.csv": f"{FIGSHARE}/53581661",
    "eaglei/outages_2025.csv": f"{FIGSHARE}/62164877",
    # EV registrations (AFDC/NLR) and employment by industry (BLS QCEW)
    **{f"afdc/registrations_{y}.html": f"https://afdc.energy.gov/vehicle-registration?year={y}"
       for y in (2022, 2023, 2024, 2025)},
    "qcew/2023_annual_by_industry.zip":
        "https://data.bls.gov/cew/data/files/2023/csv/2023_annual_by_industry.zip",
    # NREL: when trucks and buses are parked at their depots (telematics summary)
    "nrel_fleets/MHDV_Operations_Summaries.xlsx":
        "https://data.nlr.gov/system/files/231/1709657061-MHDV_Operations_Summaries.xlsx",
    # Data centers operating, under construction and planned by county (MIT license), from DOE's Speed to
    # Power viewer; February 2026 archive by Christopher Dunlap
    "data_centers/counties.csv": "https://raw.githubusercontent.com/ctdunlap32/"
        "data-center-flexibility-resource-adequacy/6c7bd78b2e1b2f41ce54b1a4c752dae2b1d78b03/"
        "data/raw/dc_capacity_mapped.csv",
    # NREL dsgrid: EV charging (TEMPO) and non-building state hourly loads (2012 weather)
    "tempo/reference.parquet": TEMPO,
    **{f"dsgrid/{n}.dsg": f"{DSGRID}/{n}.dsg" for n in
       ("industrial", "industrial_gaps", "commercial_gaps", "municipal_water", "outdoor_lighting",
        "trans_rail_hourly")},
}


def fetch(name):
    path = RAW / name
    if path.exists():
        return f"kept {name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(5):
        try:
            with requests.get(FILES[name], stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            part.rename(path)
            return f"got  {name} {path.stat().st_size / 1e6:.1f} MB"
        except requests.RequestException as e:
            if attempt == 4:
                return f"FAILED {name}: {e}"
            time.sleep(3 * 2 ** attempt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="")
    names = [n for n in FILES if ap.parse_args().only in n]
    with ThreadPoolExecutor(6) as pool:
        lines = list(pool.map(fetch, names))
    print("\n".join(lines))
    for y in (2022, 2023):
        z, out = RAW / f"eia861/f861{y}.zip", RAW / f"eia861/{y}"
        if z.exists() and not out.exists():
            zipfile.ZipFile(z).extractall(out)
    sys.exit(any(line.startswith("FAILED") for line in lines))
