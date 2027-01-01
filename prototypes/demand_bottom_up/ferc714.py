"""Hourly load that Public Service Company of Colorado (PSCO) filed with FERC, in place of its EIA-930 demand.

PSCO's EIA-930 demand has three faults in 2022 and 2023:
- From 27 February to 6 March 2023 it is only the net flow to neighbouring areas (0.2 to 0.4 GW, not 4 to 5).
- From June 2023 it gains load in sunny hours, 0.4 to 0.8 GW at midday, just as its reported solar output more
  than doubles. The load filed with FERC, and PSCO's own day-ahead forecast, do not.
- Until 1 August 2022 it holds about 0.7 GW that is not in the sales EIA-861 assigns to PSCO. The FERC filing
  holds it too, so those months are left out.

Source: FERC Form 714 as cleaned by Catalyst Cooperative's PUDL (fetch_inputs.py downloads it).
"""

import pandas as pd

import common as c

PSCO = 124  # PUDL's number for the respondent
START = pd.Timestamp("2022-08-01", tz=c.TZ["CO"])


def on_time(s, tz):
    """Move a filing to UTC hour beginning. PSCO's hours are 1 h late in standard time and 2 h in daylight time.

    Measured against EIA-930 in the months before its faults, not against the model."""
    late = [1 + bool(t.dst()) for t in s.index.tz_convert(tz)]
    s = pd.Series(s.to_numpy(), index=s.index - pd.to_timedelta(late, unit="h"))
    return s.groupby(level=0).mean()  # the two hours that meet when the clocks go back


def psco(year):
    """MW by UTC hour beginning; empty before START."""
    lo, hi = pd.Timestamp(year - 1, 12, 30), pd.Timestamp(year + 1, 1, 3)
    d = pd.read_parquet(c.RAW / "ferc714/hourly.parquet", columns=["datetime_utc", "demand_reported_mwh"],
                        filters=[("respondent_id_ferc714", "==", PSCO), ("datetime_utc", ">=", lo),
                                 ("datetime_utc", "<", hi)])
    s = d.set_index("datetime_utc")["demand_reported_mwh"].tz_localize("UTC").sort_index()
    s = on_time(s, c.TZ["CO"]).reindex(c.hours(year))
    return s[s.index >= START].reindex(s.index)
