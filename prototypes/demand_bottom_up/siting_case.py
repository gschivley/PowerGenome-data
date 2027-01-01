"""Data center inputs: the reference, a higher case and AEO2025's.

    uv run --with python-calamine python siting_case.py WORKBOOK.xlsx
    uv run python siting_case.py                # only AEO2025's, from public data

The workbook gives IT capacity by state in 2030 (GW): columns `Lower forecast` and `Higher forecast` of the sheet
`State estimates`. The lower one becomes the reference (scenario.BASELINE), the higher one
scenarios/local_data_centers_higher. 2025 is the capacity DOE lists as operating, or the AEO case's load where that
is higher. It runs at scenario.UTILIZATION (50%), which fits the electricity EIA measured that year. Capacity grows by
the same MW each year to 2030, then at the national rates of EER's ADP 2024.

Utilization, average IT load / IT capacity, is FULL for a site that has filled up. A new one fills over five years
(RAMP), so a state that is building fast has a lower average (`active_share`). The model adds cooling and splits states
among counties.
Files named local_* are ignored by git, because the workbook may not be public.
"""

import sys

import pandas as pd

import common as c
import data_centers
import scenario

# Of a full site. EPRI (Powering Intelligence 2026, p. 15) measured 0.75 at a hyperscale site and 0.57 at smaller shared ones.
FULL = 0.7
RAMP = (0.2, 0.4, 0.6, 0.8)  # share of a new site's capacity in use in its first years, then all of it (EPRI, p. 14)
PUE = 1.2  # turns DOE's facility MW into IT, as in the workbook
GROWTH = {(2030, 2035): 0.0507, (2035, 2050): 0.0230}  # a year, ADP 2024 IT energy


def capacity(path):
    """GW of IT in 2030 by state: lower, higher."""
    t = pd.read_excel(path, sheet_name="State estimates", header=None, engine="calamine")
    top = t.index[t[0] == "Code"][0]
    t = t.set_axis(t.loc[top], axis=1).loc[top + 1:]
    t = t[t["Code"].isin(c.STATES)].set_index("Code")[["Lower forecast", "Higher forecast"]].astype(float)
    if t.isna().any().any() or len(t) < 48 or t.index.duplicated().any():
        raise ValueError("missing state values; the workbook may have formulas without saved results")
    return t.set_axis(["lower", "higher"], axis=1)


def growth_since_2030(year):
    g = 1.0
    for (start, end), rate in GROWTH.items():
        g *= (1 + rate) ** min(max(year - start, 0), end - start)
    return g


def capacity_2025(aeo):
    """IT MW by state in 2025 at scenario.UTILIZATION: DOE's operating capacity, at least the load of `aeo`."""
    operating = data_centers.pipeline()["operating"].groupby("state").sum() / PUE
    now = (aeo["capacity_mw"] * aeo["utilization"]).loc[2025] / scenario.UTILIZATION
    return now.clip(lower=operating.reindex(now.index).fillna(0))


def active_share(mw):
    """Share of capacity in use, when sites added since the first year fill up by RAMP. `mw`: a row per state, a column per year."""
    added = mw.diff(axis=1).clip(lower=0).fillna(0)
    empty = sum((1 - r) * added.shift(k, axis=1, fill_value=0) for k, r in enumerate(RAMP))
    return (1 - empty / mw.where(mw > 0)).fillna(1.0)


def table(gw, today):
    """MW and utilization by planning year and state from GW in 2030 and MW in 2025."""
    today = today.reindex(gw.index)
    mw = pd.DataFrame({y: today + (gw * 1000 - today) * (y - 2025) / 5 if y < 2030 else gw * 1000 * growth_since_2030(y)
                       for y in range(2025, scenario.PLANNING_YEARS[-1] + 1)})
    use = FULL * active_share(mw)
    use[2025] = scenario.UTILIZATION
    years = list(scenario.PLANNING_YEARS)
    return pd.concat({y: pd.DataFrame({"capacity_mw": mw[y], "utilization": use[y]}) for y in years},
                     names=["planning_year", "state"])


def write(path, t, note):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# {note} Made by siting_case.py.\n")
        t.to_csv(f, float_format="%.7g")
    print(path.relative_to(c.HERE), t["capacity_mw"].groupby("planning_year").sum().round(-2).to_dict())


if __name__ == "__main__":
    aeo = scenario.aeo_data_centers()
    write(scenario.FOLDER / "aeo_data_centers/data_centers.csv", aeo,
          "Electricity for IT and cooling grows as AEO2025 Reference's commercial computing, placed by projects under construction and planned.")
    if len(sys.argv) > 1:
        gw, today = capacity(sys.argv[1]), capacity_2025(aeo)
        write(scenario.BASELINE, table(gw["lower"], today), "Lower forecast of IT capacity in 2030.")
        write(scenario.FOLDER / "local_data_centers_higher/data_centers.csv", table(gw["higher"], today),
              "Higher forecast of IT capacity in 2030.")
