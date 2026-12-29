"""Compare with the EER demand profiles published for ReEDS (doi.org/10.5281/zenodo.18435264).

    uv run python compare_reeds.py history    # EER and this model against EIA-930, 2023
    uv run python compare_reeds.py future [SCENARIO]    # 2025-2050, three EER cases

EER's profiles are end-use load at the meter, before rooftop solar, stamped at the end of each hour in
UTC-6; 48 states without DC. This model's projections are on the same basis and are put on the same
clock, states and 15 weather years. EER's profiles were reconciled with metered load, so they contain
past outages; hours masked for outages are left out of the 2023 comparison but not of the future one.
"""

import sys
from functools import lru_cache

import h5py
import numpy as np
import pandas as pd

import benchmark as b
import build
import common as c
import eia930
import outages
from scenario import PLANNING_YEARS

CASES = {"Baseline_AEO2023": "EER baseline (AEO2023)", "IRAlow": "EER IRA low (ReEDS default)",
         "100by2050": "EER 100% by 2050"}
OURS = "This model"
STATES = [s for s in c.STATES if s != "DC"]


@lru_cache(maxsize=4)
def eer(case, planning_year):
    """MW by state, UTC hour beginning."""
    with h5py.File(c.RAW / f"reeds/demand_EER2025_{case}.h5") as f:
        g = f[str(planning_year)]
        time = pd.to_datetime([t.decode() for t in g["datetime"][:]], utc=True)
        return pd.DataFrame({s: g[s][:] for s in STATES}, index=time - pd.Timedelta(hours=1), dtype="float32")


def ours(planning_year, folder="reference"):
    t = pd.read_parquet(c.DATA / f"projections/{folder}/totals.parquet",
                        filters=[("planning_year", "==", planning_year)])
    return t.set_index("time")[STATES].astype("float32")


def year_of(index):
    """Weather year on EER's UTC-6 clock (its stamps end the hour)."""
    year = (index + pd.Timedelta(hours=1)).tz_convert("Etc/GMT+6").year
    hours = pd.Series(year).value_counts()
    if len(hours) != 15 or hours.min() < 8750:
        raise ValueError(f"expected 15 full weather years, got {hours.to_dict()}")
    return year


def history(year=2023):
    index, rows = c.hours(year), []
    theirs = ((eer("IRAlow", 2021) + eer("IRAlow", 2025)) / 2).reindex(index)
    loads = {f: b.load(year, f) for f in ("load", "load_calibrated")}
    for name in eia930.REGIONS:
        obs, share = eia930.region(year, name)
        share = share[share.index.isin(STATES)]
        mask = outages.mask(year)[list(share.index)].any(axis=1)
        models = {f: sum(b.busbar(b.metered(d[s], s, year, k)) for s, k in share.iterrows()) for f, d in loads.items()}
        models["EER 2021/2025"] = sum(b.busbar(b.metered_total(theirs[s], loads["load_calibrated"][s], s, year, k))
                                      for s, k in share.iterrows())
        for label, model in models.items():
            d = pd.DataFrame({"obs": obs, "model": model, "masked": mask}).dropna()
            sc = b.score(d)
            rows.append({"region": name, "model": label, "corr": sc["corr"], "shape_nrmse_%": sc["shape_nrmse_%"],
                         "top100_%": 100 * ((1 + sc["top100_%"] / 100) / (1 + sc["energy_%"] / 100) - 1)})
    t = pd.DataFrame(rows).pivot(index="region", columns="model")
    print(t.round(2).to_string(), "\nmedian\n", t.median().unstack(0).round(3).to_string())
    print("mean absolute top-100 error\n", t["top100_%"].abs().mean().round(2).to_string())
    t.to_csv(c.RESULTS / "reeds_history.csv")


def describe(load, label, planning_year):
    """National and state summaries of one case, by weather year then averaged."""
    y = year_of(load.index)
    us = load.sum(axis=1)
    month = load.index.tz_convert("Etc/GMT+6").month
    winter, summer = month.isin([12, 1, 2]), month.isin([6, 7, 8, 9])
    peak = us.groupby(y).max()
    nat = {"case": label, "planning_year": planning_year, "TWh": us.groupby(y).sum().mean() / 1e6,
           "peak_GW": peak.mean() / 1e3, "peak_GW_max": peak.max() / 1e3,
           "winter_peak_GW": us[winter].groupby(y[winter]).max().mean() / 1e3,
           "summer_peak_GW": us[summer].groupby(y[summer]).max().mean() / 1e3}
    nat["load_factor"] = nat["TWh"] * 1e3 / 8.76 / nat["peak_GW"]
    st = pd.DataFrame({"TWh": load.groupby(y).sum().mean() / 1e6,
                       "winter_peak_GW": load[winter].groupby(y[winter]).max().mean() / 1e3,
                       "summer_peak_GW": load[summer].groupby(y[summer]).max().mean() / 1e3})
    return nat, st.assign(case=label, planning_year=planning_year)


def future(folder="reference"):
    tag = "" if folder == "reference" else f"_{folder}"
    national, states, shape, profile = [], [], [], []
    for p in PLANNING_YEARS:
        mine = ours(p, folder)
        cases = {OURS: mine} | {label: eer(k, p) for k, label in CASES.items()}
        common = mine.index.intersection(cases[CASES["IRAlow"]].index)
        for label, d in cases.items():
            d = d.loc[common]
            n, s = describe(d, label, p)
            national.append(n)
            states.append(s)
            local = common.tz_convert("Etc/GMT+6")
            season = np.select([local.month.isin([12, 1, 2]), local.month.isin([6, 7, 8])],
                               ["winter", "summer"], "other")
            profile.append(d.sum(axis=1).groupby([season, local.hour]).mean().rename_axis(["season", "hour"])
                           .rename("MW").reset_index().assign(case=label, planning_year=p))
            if label != OURS:
                o = mine.loc[common]
                shape.append(pd.DataFrame({"corr": o.corrwith(d), "mean_ratio": o.mean() / d.mean()})
                             .assign(case=label, planning_year=p))
    n = pd.DataFrame(national)
    n.to_csv(c.RESULTS / f"reeds_national{tag}.csv", index=False)
    pd.concat(states).rename_axis("state").to_csv(c.RESULTS / f"reeds_states{tag}.csv")
    s = pd.concat(shape).rename_axis("state")
    s.to_csv(c.RESULTS / f"reeds_shape{tag}.csv")
    pd.concat(profile).to_csv(c.RESULTS / f"reeds_profiles{tag}.csv", index=False)
    print(n.round(2).to_string())
    print(s.groupby(["case", "planning_year"])["corr"].describe()[["min", "50%", "max"]].round(3).to_string())


if __name__ == "__main__":
    c.RESULTS.mkdir(exist_ok=True)
    {"history": history, "future": future}[sys.argv[1]](*sys.argv[2:])
