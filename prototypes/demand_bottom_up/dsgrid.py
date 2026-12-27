"""State-hourly non-building loads from NREL's dsgrid 2018 EFS dataset (2012 weather year).

Each sector holds an array (state, end use, hour) plus maps that give every member an index into it
and a scale. Times are Eastern Standard, hour ending. Only shapes and state shares are used
downstream; national totals come from AEO2025.
"""

import h5py
import pandas as pd

import common as c

MISSING = 2**32 - 1  # index of a member that is absent from a sector


def read(name):
    """Hourly 2012 MWh, columns (sector, state), index UTC hour beginning; end uses summed."""
    out = {}
    with h5py.File(c.RAW / f"dsgrid/{name}.dsg") as f:
        geos = [g.decode() for g in f["enumerations/geography"]["id"]]
        times = pd.to_datetime([t.decode() for t in f["enumerations/time"]["id"]], utc=True)
        times = times - pd.Timedelta(hours=1)
        for sector, group in f["data"].items():
            data = group["data"][:]
            gmap, tmap, emap = (group[k][:] for k in ("geographies", "times", "enduses"))
            if (tmap["idx"] == MISSING).any():
                raise ValueError(f"{name} {sector}: incomplete time map")
            for state, (idx, scale) in zip(geos, gmap):
                if state in c.STATE_NAMES and idx != MISSING and scale != 0:
                    total = sum(data[idx, k] * s for k, s in emap if k != MISSING)
                    out[sector, state] = total[tmap["idx"]] * tmap["scale"] * scale
    return pd.DataFrame(out, index=times)
