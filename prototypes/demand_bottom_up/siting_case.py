"""Data center scenarios from a workbook of 2030 IT capacity by state.

    uv run --with python-calamine python siting_case.py WORKBOOK.xlsx
    uv run python project.py --scenario local_data_centers_lower

Reads the columns `Lower forecast` and `Higher forecast` (GW of IT) from the sheet `State estimates` and writes
scenarios/local_data_centers_lower and _higher. 2025 is the reference. After 2030 every state grows at
the national rates of EER's ADP 2024. The model adds cooling and splits states among counties.
Folders named local_* are ignored by git, because the workbook may not be public.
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


if __name__ == "__main__":
    gw = capacity(sys.argv[1])
    ref = scenario.reference()["data_centers"].query("planning_year == 2025").set_index("state")
    today = ref["capacity_mw"] * ref["utilization"] / UTILIZATION
    for case in gw:
        mw = {2025: today.reindex(gw.index)} | {
            y: gw[case] * 1000 * growth_since_2030(y) for y in scenario.PLANNING_YEARS if y >= 2030}
        t = pd.concat(mw, names=["planning_year", "state"]).rename("capacity_mw").reset_index()
        folder = scenario.FOLDER / f"local_data_centers_{case}"
        folder.mkdir(parents=True, exist_ok=True)
        t.assign(utilization=UTILIZATION).to_csv(folder / "data_centers.csv", index=False, float_format="%.6g")
        print(folder.name, t.groupby("planning_year")["capacity_mw"].sum().round(-2).to_dict())
