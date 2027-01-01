"""Hourly share of customers without power, by state, from ORNL EAGLE-I county outage records.

EIA's metered demand and sales leave out load that storms or operator-ordered shedding cut off.
Three uses: hours with large outages are not scored (`mask`), the energy lost is added back to EIA's
monthly and annual sales before comparing, and correct.py leaves out a much wider set of hours when it
learns from metered load (`unfit`), so that the correction cannot learn demand that an event held down.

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
# Hours when operators asked customers to use less, paid them to, or were short of supply. Few customers were out, so the
# outage count shows nothing. Used only in `unfit`. UTC, start inclusive, end exclusive.
APPEALS = {2022: {}, 2023: {}, 2024: {}}
# Winter Storm Elliott: load shed at TVA, LG&E and KU, and in the Carolinas; appeals and paid reductions in PJM, and emergencies
# in MISO and SPP (FERC/NERC report). PJM's appeal ran to the morning of 25 December.
for _s in ("AL AR DC DE GA IA IL IN KS KY LA MD MI MN MO MS NC ND NE NJ OH OK PA SC SD TN VA WI WV").split():
    APPEALS[2022][_s] = [("2022-12-23 12:00", "2022-12-26 00:00")]
# California's Flex Alerts, 31 August to 9 September 2022, from 4 pm; the text message of 6 September took off 1.5 GW or more.
APPEALS[2022]["CA"] = [(f"2022-{d} 22:00", pd.Timestamp(f"2022-{d} 22:00") + pd.Timedelta(hours=8))
                       for d in ("08-31", *(f"09-{i:02d}" for i in range(1, 10)))]
# ERCOT's list of conservation requests (Use of Energy Conservation, January 2024). Afternoon and evening of each day,
# except January 2024, which was 6 to 10 am.
for _d in ("2022-07-11 2022-07-13 2023-06-20 2023-08-17 2023-08-20 2023-08-24 2023-08-25 2023-08-26 "
           "2023-08-27 2023-08-29 2023-08-30 2023-09-06 2023-09-07").split():
    APPEALS[int(_d[:4])].setdefault("TX", []).append((f"{_d} 18:00", pd.Timestamp(f"{_d} 18:00") + pd.Timedelta(hours=10)))
APPEALS[2024]["TX"] = [("2024-01-15 11:00", "2024-01-15 17:00"), ("2024-01-16 11:00", "2024-01-16 17:00")]
SMALL = 0.005  # share of customers out above which an hour is not learned from
BEFORE, AFTER = 24, 72  # hours not learned from around an event above THRESHOLD: evacuation and closures, then slow recovery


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


def unfit(year):
    """True where metered load may be held down by an event, so that nothing may be learned from the state-hour.

    Wider than `mask`. Load is already 1% low in hours with 1 to 2% of customers out, and stays low past the 6 hours that `mask`
    allows after an event."""
    s = share(year)[c.STATES]
    big = mask(year)  # already holds PAD hours on each side
    wide = pd.concat([big.shift(i, fill_value=False) for i in range(-(BEFORE - PAD), AFTER - PAD + 1, PAD)]).groupby(level=0).any()
    out = wide | (s > SMALL)
    for state, windows in APPEALS.get(year, {}).items():
        for start, end in windows:
            out.loc[(out.index >= pd.Timestamp(start, tz="UTC")) & (out.index < pd.Timestamp(end, tz="UTC")), state] = True
    return out


if __name__ == "__main__":
    for y in map(int, sys.argv[1:] or ("2022", "2023")):
        build(y)
        s, m = share(y), mask(y)
        print(y, "masked share of state-hours: %.2f%%" % (100 * m.to_numpy().mean()))
        daily = s.groupby(s.index.floor("D")).mean().stack().sort_values(ascending=False)
        print(daily.head(12).round(3).to_string())
