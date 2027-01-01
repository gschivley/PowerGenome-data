"""What insulation and heat pump water heaters save in each state, from ResStock's household table.

    uv run python fetch_home_efficiency.py

Writes inputs/home_efficiency.csv: electricity after the retrofit / before, on 2018 weather. Insulation is
upgrade 16 (air sealing, attic and wall insulation, duct sealing); heating and cooling count every home. Water
heating is upgrade 9, counting only homes that heat water with electricity today, so that homes leaving gas do
not hide the saving. project.py uses these with the hourly shapes in data/buildings_up16 and data/buildings_up9
(fetch_buildings.py). Only the needed columns are read, straight from NREL's public files.
"""

import duckdb
import pandas as pd

import common as c
from fetch_buildings import BUCKET, RELEASES, ROOT

BASE = f"{BUCKET}/{ROOT}/{RELEASES['res']}/metadata_and_annual_results/national/full/parquet"
USES = {"heating": (16, ("heating", "heating_hp_bkup"), "true"), "cooling": (16, ("cooling",), "true"),
        "water": (9, ("hot_water",), "a.\"in.water_heater_fuel\" = 'Electricity'")}

if __name__ == "__main__":
    db = duckdb.connect()
    db.execute("install httpfs; load httpfs")
    out = {}
    for use, (upgrade, columns, homes) in USES.items():
        def kwh(t):
            return " + ".join(f'coalesce({t}."out.electricity.{k}.energy_consumption..kwh", 0)' for k in columns)
        d = db.sql(f"""select a."in.state" as state, sum(a.weight * ({kwh('b')})) as after, sum(a.weight * ({kwh('a')})) as before,
                              count(*) as homes, count(b.bldg_id) as matched
                       from '{BASE}/upgrade0.parquet' a left join '{BASE}/upgrade{upgrade}.parquet' b on a.bldg_id = b.bldg_id
                       where {homes} group by 1""").df().set_index("state").loc[c.STATES]
        print(use, "nation", round(d["after"].sum() / d["before"].sum(), 3), "homes", d["homes"].sum(), "matched", d["matched"].sum())
        out[use] = d["after"] / d["before"]
        out[f"{use}_twh"] = d["before"] / 1e9
    t = pd.DataFrame(out).round(4)
    print(t.describe().round(3).to_string())
    t.rename_axis("state").to_csv(c.HERE / "inputs/home_efficiency.csv")
