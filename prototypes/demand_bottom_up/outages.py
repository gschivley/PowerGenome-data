"""Hourly share of customers without power, by state, from ORNL EAGLE-I county outage records.

EIA's metered demand and sales leave out load that storms or operator-ordered shedding cut off.
Two uses in the benchmark: hours with large outages are not scored, and the energy lost is added
back to EIA's monthly and annual sales before comparing. Nothing is ever calibrated to those hours.

EAGLE-I samples every 15 minutes (UTC) and leaves out counties with no outage, so a missing county
counts as zero. That makes the share a lower bound where a utility stopped reporting.
"""

import sys

import duckdb
import pandas as pd

import common as c

THRESHOLD = 0.02  # share of a state's customers out that marks an hour as outage-affected
PAD = 6  # hours masked on each side, for restoration pickup and ramping
# Shedding or emergency curtailment that a customer-outage count misses (rotating cuts last under an
# hour each). UTC, start inclusive, end exclusive. Sources: FERC/NERC Winter Storm Elliott report.
SHED = {
    2022: {"TN": [("2022-12-23 12:00", "2022-12-25 00:00")],
           "KY": [("2022-12-23 18:00", "2022-12-24 18:00")],
           "MS": [("2022-12-23 12:00", "2022-12-25 00:00")],
           "AL": [("2022-12-23 12:00", "2022-12-25 00:00")],
           "NC": [("2022-12-24 06:00", "2022-12-25 00:00")],
           "SC": [("2022-12-24 06:00", "2022-12-25 00:00")]},
}


def build(year):
    path = c.RAW / f"eaglei/outages_{year}.csv"
    names = {v: k for k, v in c.STATE_NAMES.items()}
    col = duckdb.sql(f"select * from read_csv('{path}', all_varchar=true) limit 1").columns[3]
    df = duckdb.sql(f"""
        select state, date_trunc('hour', cast(run_start_time as timestamp)) as time,
               sum(try_cast("{col}" as double)) / 4 as out
        from read_csv('{path}', all_varchar=true) group by 1, 2""").df()
    df["state"] = df["state"].map(names)
    out = df.dropna(subset=["state"]).pivot_table(index="time", columns="state", values="out",
                                                  aggfunc="sum")
    out.index = out.index.tz_localize("UTC")
    customers = c.eia_sales().query("year == @year and sector == 'total'")
    customers = customers.groupby("state")["customers"].mean()
    share = out.reindex(c.hours(year)).fillna(0).reindex(columns=c.STATES, fill_value=0) / customers
    share.astype("float32").to_parquet(c.DATA / f"outage_share_{year}.parquet")
    return share


def share(year):
    return pd.read_parquet(c.DATA / f"outage_share_{year}.parquet")


def mask(year):
    """True where a state-hour must not be used to score or calibrate the model."""
    hit = share(year)[c.STATES] > THRESHOLD
    out = hit.astype(float).rolling(2 * PAD + 1, center=True, min_periods=1).max() > 0
    for state, windows in SHED.get(year, {}).items():
        for start, end in windows:
            out.loc[(out.index >= pd.Timestamp(start, tz="UTC"))
                    & (out.index < pd.Timestamp(end, tz="UTC")), state] = True
    return out


if __name__ == "__main__":
    for y in map(int, sys.argv[1:] or ("2022", "2023")):
        build(y)
        s, m = share(y), mask(y)
        print(y, "masked share of state-hours: %.2f%%" % (100 * m.to_numpy().mean()))
        daily = s.groupby(s.index.floor("D")).mean().stack().sort_values(ascending=False)
        print(daily.head(12).round(3).to_string())
