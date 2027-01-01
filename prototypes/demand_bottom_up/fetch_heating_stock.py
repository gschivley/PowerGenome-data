"""Homes and electric heating by state and heating system, from ResStock's household table.

    uv run python fetch_heating_stock.py

Writes inputs/heating_stock.csv: today's homes by system (`heat_pump`, `resistance`, `other`), their
electricity for heating, and in `if_heat_pump_mwh` what the same homes would use after ResStock's cold
climate heat pump package (upgrade 4), all on 2018 weather. project.py reads it to turn a heat pump
share into energy. Only the needed columns are read, straight from NREL's public files.
"""

import duckdb

import common as c
from fetch_buildings import BUCKET, RELEASES, ROOT

COLUMNS = ("out.electricity.heating.energy_consumption..kwh",
           "out.electricity.heating_hp_bkup.energy_consumption..kwh")

if __name__ == "__main__":
    base = f"{BUCKET}/{ROOT}/{RELEASES['res']}/metadata_and_annual_results/national/full/parquet"
    heat = " + ".join(f'coalesce(x."{k}", 0)' for k in COLUMNS)
    db = duckdb.connect()
    db.execute("install httpfs; load httpfs")
    names = [r[0] for r in db.sql(f"describe select * from '{base}/upgrade0.parquet'").fetchall()]
    key = "bldg_id" if "bldg_id" in names else names[0]
    df = db.sql(f"""
        with a as (select x."{key}" as id, x."in.state" as state, x.weight as w, {heat} as kwh,
                          x."in.hvac_heating_type" as type, x."in.heating_fuel" as fuel
                   from '{base}/upgrade0.parquet' x),
             b as (select x."{key}" as id, x.weight as w, {heat} as kwh from '{base}/upgrade4.parquet' x)
        select a.state, case when a.type ilike '%heat pump%' then 'heat_pump'
                             when a.fuel = 'Electricity' then 'resistance' else 'other' end as system,
               sum(a.w) as homes, sum(a.w * a.kwh) / 1000 as heating_mwh,
               sum(a.w * b.kwh) / 1000 as if_heat_pump_mwh, count(*) as samples, count(b.id) as matched
        from a left join b on a.id = b.id group by 1, 2 order by 1, 2""").df()
    df = df[df["state"].isin(c.STATES)].round(0)
    print(df.groupby("system")[["homes", "heating_mwh", "if_heat_pump_mwh", "samples", "matched"]].sum())
    df.drop(columns=["samples", "matched"]).to_csv(c.HERE / "inputs/heating_stock.csv", index=False)
