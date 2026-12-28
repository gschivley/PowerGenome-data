"""Data center inputs: the reference, a higher case and AEO2025's.

    uv run --with python-calamine python siting_case.py WORKBOOK.xlsx
    uv run python siting_case.py                # only AEO2025's, from public data

The workbook gives IT capacity by state in 2030 (GW): columns `Lower forecast` and `Higher forecast` of the sheet
`State estimates`. The lower one becomes the reference (scenario.BASELINE), the higher one
scenarios/local_data_centers_higher. 2025 is the same as in the AEO case. After 2030 every state grows at the
national rates of EER's ADP 2024. The model adds cooling and splits states among counties.
Files named local_* are ignored by git, because the workbook may not be public.
"""

import sys

import pandas as pd

import common as c
import scenario

UTILIZATION = 0.7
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


def table(gw, aeo):
    """MW and utilization by planning year and state from GW in 2030; 2025 keeps the average load of `aeo`."""
    today = (aeo["capacity_mw"] * aeo["utilization"]).loc[2025] / UTILIZATION
    mw = {2025: today.reindex(gw.index)} | {
        y: gw * 1000 * growth_since_2030(y) for y in scenario.PLANNING_YEARS if y >= 2030}
    return pd.concat(mw, names=["planning_year", "state"]).to_frame("capacity_mw").assign(utilization=UTILIZATION)


def write(path, t, note):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# {note} Made by siting_case.py.\n")
        t.to_csv(f, float_format="%.7g")
    print(path.relative_to(c.HERE), t["capacity_mw"].groupby("planning_year").sum().round(-2).to_dict())


if __name__ == "__main__":
    aeo = scenario.aeo_data_centers()
    write(scenario.FOLDER / "aeo_data_centers/data_centers.csv", aeo,
          "AEO2025 Reference growth in commercial computing, placed by projects under construction and planned.")
    if len(sys.argv) > 1:
        gw = capacity(sys.argv[1])
        write(scenario.BASELINE, table(gw["lower"], aeo), "Lower forecast of IT capacity in 2030.")
        write(scenario.FOLDER / "local_data_centers_higher/data_centers.csv", table(gw["higher"], aeo),
              "Higher forecast of IT capacity in 2030.")
