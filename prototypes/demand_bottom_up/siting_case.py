"""Data center inputs: the reference, a higher case and AEO2025's.

    uv run --with python-calamine python siting_case.py WORKBOOK.xlsx
    uv run python siting_case.py                # only AEO2025's, from public data

The workbook gives IT capacity by state in 2030 (GW): columns `Lower forecast` and `Higher forecast` of the sheet
`State estimates`. The lower one becomes the reference (scenario.BASELINE), the higher one
scenarios/local_data_centers_higher. 2025 is the capacity DOE lists as operating, or the AEO case's load where that
is higher. It runs at scenario.UTILIZATION (50%), not the forecast's 70%: new sites are still filling up, and at 70%
2025 would exceed the electricity EIA measured that year. After 2030 every state grows at the
national rates of EER's ADP 2024. The model adds cooling and splits states among counties.
Files named local_* are ignored by git, because the workbook may not be public.
"""

import sys

import pandas as pd

import common as c
import data_centers
import scenario

UTILIZATION = 0.7  # from 2030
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


def table(gw, today):
    """MW and utilization by planning year and state from GW in 2030 and MW in 2025."""
    mw = {2025: today.reindex(gw.index)} | {
        y: gw * 1000 * growth_since_2030(y) for y in scenario.PLANNING_YEARS if y >= 2030}
    t = pd.concat(mw, names=["planning_year", "state"]).to_frame("capacity_mw").assign(utilization=UTILIZATION)
    t.loc[2025, "utilization"] = scenario.UTILIZATION
    return t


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
