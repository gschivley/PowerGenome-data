"""Score the frozen model once on a year it was not fitted to. docs/test_2025.md has the rules.

    uv run python holdout.py 2025              # 2024 is a rehearsal: run B must repeat the published 2024 test
    uv run python holdout.py 2025 --meters     # only look for meter faults, without the model

Needs `build.py {year}`, `outages.py {year}` and weather to the end of the year. Reads the fitted multipliers, repeats the fit of the
hourly correction and stops unless it gives the stored one, so nothing learned can differ from what projections use.
"""

import argparse
import sys

import pandas as pd

import benchmark as b
import build
import common as c
import correct
import eia930
import project

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 2025
# Set on import, because worker processes import this file again.
STORED = c.DATA / "correction"
correct.YEARS = range(2007, max(YEAR, 2024) + 1)
project.WEATHER_YEARS = (*range(2007, 2024), YEAR)
project.PLANNING_YEARS = (2025,)
project.LATEST_LEVEL = ()  # added after the test, from 2025 sales
project.CORRECTION = f"holdout_{YEAR}/2022_2023_2024"
project.OUT, project.TMP = c.DATA / f"holdout/{YEAR}", c.DATA / f"holdout/{YEAR}/base"
SCENARIO = "aeo_data_centers"


def correction(fit_years, factor_year):
    """Multipliers by state through YEAR, checked against the stored ones."""
    name = "_".join(map(str, fit_years))
    path = STORED / f"holdout_{YEAR}/{name}.parquet"
    if not path.exists():
        loads = {y: correct.calibrated(y, factor_year) for y in fit_years}
        new = correct.by_state(correct.fit(loads), loads).astype("float32")
        old = pd.read_parquet(STORED / f"{name}.parquet")
        gap = float((new.reindex(old.index) - old).abs().max().max())
        print(f"correction {name}: largest difference from the stored one {gap:.1e}")
        if not gap < 1e-5:
            raise ValueError("the correction is not the stored one")
        path.parent.mkdir(exist_ok=True)
        new.to_parquet(path)
    return pd.read_parquet(path)


def projection():
    """Planning year 2025 on the weather of YEAR, with the columns that benchmark.py reads."""
    if not (project.OUT / SCENARIO / project.RECORD).exists():
        project.OUT.mkdir(parents=True, exist_ok=True)
        project.run(SCENARIO, 6)
    names = {"industrial": "industrial|all", "rail": "transportation|rail", "ev_light_duty": "ev|light_duty",
             "ev_trucks_buses": "commercial|trucks", "data_center_it": "commercial|data_center_it",
             "data_center_cooling": "commercial|data_center_cooling"}
    out = {}
    for s in c.STATES:
        d = pd.read_parquet(project.OUT / SCENARIO / f"{s}_2025.parquet").reindex(c.hours(YEAR)).astype(float)
        d = d.rename(columns=lambda x: names.get(x, x.replace("_", "|", 1)))
        out[s] = d.assign(**{b.SOLAR: -build.solar(YEAR, s, d.index)})
    return out


def meters():
    """Signs of meter faults in EIA-930 alone: gaps, days far from the operator's forecast or from the same weeks of last year."""
    now, before = eia930.areas(YEAR), eia930.areas(YEAR - 1)
    use = ["Balancing Authority", "UTC Time at End of Hour", "Demand Forecast (MW)"]
    d = pd.concat(pd.read_csv(c.RAW / f"eia930/BAL_{YEAR}_{h}.csv", thousands=",", low_memory=False, usecols=use)
                  for h in ("Jan_Jun", "Jul_Dec"))
    time = pd.to_datetime(d[use[1]], format="%m/%d/%Y %I:%M:%S %p", utc=True) - pd.Timedelta(hours=1)
    plan = pd.Series(d[use[2]].astype(float).to_numpy(), index=[time, d[use[0]]]).groupby(level=[0, 1]).mean().unstack().reindex(now.index)
    rows, days = [], []
    for name, (parts, _, _) in eia930.REGIONS.items():
        for p in parts:
            if p not in now or p not in before:
                print(f"{name}: {p} is missing in", [y for y, a in ((YEAR, now), (YEAR - 1, before)) if p not in a])
                continue
            s, old = now[p], before[p]
            row = {"region": name, "area": p, "missing_%": 100 * s.isna().mean(), "missing_before_%": 100 * old.isna().mean(),
                   "mean_change_%": 100 * (s.mean() / old.mean() - 1)}
            parent = p.split(":")[0]
            if ":" in p:  # a zone: compare its share of the parent with the weeks around it
                base = now[parent] if parent in now else None
            else:
                base = plan[p] if p in plan and plan[p].notna().mean() > 0.5 else None
            if base is not None:
                r = (s / base).where(base > 0)
                r = r / r.rolling(24 * 28, center=True, min_periods=24 * 7).median()
                day = r.groupby(r.index.tz_convert("Etc/GMT+6").floor("D")).median()
                row["odd_days"] = int(((day - 1).abs() > 0.12).sum())
                days += [(p, str(t.date()), round(v, 2)) for t, v in day.items() if abs(v - 1) > 0.12]
                lag = {k: s.corr(base.shift(k)) for k in (-2, -1, 0, 1, 2)}
                row["best_lag"] = max(lag, key=lag.get)
            rows.append(row)
    t = pd.DataFrame(rows)
    print(t.round(2).to_string(index=False))
    print("days more than 12% from the usual ratio to the forecast (areas) or the whole system (zones):")
    for p, g in pd.DataFrame(days, columns=["area", "day", "ratio"]).groupby("area"):
        print(" ", p, ", ".join(f"{x.day} {x.ratio}" for x in g.itertuples()))


def rival():
    """Error of last year's sales as a guess at this year's, with outage losses left as reported."""
    s = c.eia_sales().query("sector != 'total'")
    t = s[s["year"].isin([YEAR - 1, YEAR])].groupby(["year", "state", "month"])["mwh"].sum().unstack("year")
    a = t.groupby("state").sum()
    return {k: 100 * (x[YEAR - 1] / x[YEAR] - 1).abs().mean() for k, x in (("state_year_%", a), ("state_month_%", t))} | {
        "energy_%": 100 * (a[YEAR - 1].sum() / a[YEAR].sum() - 1)}


def main():
    first, second = correction([2022], 2022), correction([2022, 2023, 2024], 2023)
    old, new = correct.calibrated(YEAR, 2022), correct.calibrated(YEAR, 2023)
    runs = {"A finished": {s: correct.apply(d, second[s]) for s, d in new.items()},
            "B test fit": {s: correct.apply(d, first[s]) for s, d in old.items()},
            "C projection": projection(), "A uncorrected": new}
    hours = {name: b.hourly(loads, YEAR) for name, loads in runs.items()}
    # The finished model again with this year's meter faults left in
    for area, windows in eia930.FAULTS.items():
        eia930.FAULTS[area] = [w for w in windows if not w[0].startswith(str(YEAR))]
    eia930.areas.cache_clear()
    hours["A, faults kept"], runs["A, faults kept"] = b.hourly(runs["A finished"], YEAR), runs["A finished"]
    summary, regions, sales = {}, [], []
    for name, loads in runs.items():
        hrs = hours[name]
        t = pd.DataFrame({k: b.score(v) for k, v in hrs.items()}).T
        t["masked_h"] = [int(v["masked"].sum()) for v in hrs.values()]
        m = b.monthly(loads, YEAR)
        by_month = m.groupby(["state", "month"]).sum()
        by_year = by_month.groupby("state").sum()
        size = ["energy_%", "top100_scaled_%", "top100_%", "top100_hourly_%", "peak_%"]
        summary[name] = pd.concat([t[["corr", "daily_corr", "shape_nrmse_%", "top100_shared"]].median(), t[size].abs().mean().add_prefix("abs_"),
                                   pd.Series({"state_year_%": 100 * (by_year.model / by_year.eia - 1).abs().mean(),
                                              "state_month_%": 100 * (by_month.model / by_month.eia - 1).abs().mean(),
                                              "national_sales_%": 100 * (by_year.model.sum() / by_year.eia.sum() - 1)})])
        regions.append(t.assign(run=name))
        sales.append(m.groupby(["state", "sector"]).sum().assign(run=name))
    summary = pd.DataFrame(summary)
    print(summary.round(3).to_string())
    print("last year's sales unchanged:", {k: round(v, 2) for k, v in rival().items()})
    regions = pd.concat(regions).rename_axis("region").reset_index().set_index(["run", "region"])
    print(regions.loc["A finished"].round(3).to_string())
    summary.to_csv(c.RESULTS / f"holdout_{YEAR}.csv")
    regions.to_csv(c.RESULTS / f"holdout_{YEAR}_regions.csv")
    pd.concat(sales).to_csv(c.RESULTS / f"holdout_{YEAR}_sales.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("year", type=int, nargs="?", default=2025)
    ap.add_argument("--meters", action="store_true", help="only look for meter faults")
    meters() if ap.parse_args().meters else main()
