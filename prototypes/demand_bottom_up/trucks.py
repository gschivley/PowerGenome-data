"""Hourly charging of trucks and buses, by vehicle type.

Depot charging follows NREL's telematics summary (Bruchon et al. 2024, NREL/TP-5400-88241): the share of a day's
charging in each local hour if every vehicle charges evenly while parked at its home base. That is slow or
managed charging; plugging in at full power on arrival would move load from the night to the early evening.

Long-haul trucks take part of their energy on the road (`long_haul_en_route_share`). No hourly data on that
was found, so it follows combination trucks on New York's interstates, by hour, for weekdays, Saturdays and
Sundays. Weekdays there are close to the national default of the AASHTO pavement design guide (Table 2.4.7 of
Mississippi DOT's traffic load spectra report, rosap dot_24151). The rest charges like regional tractors, overnight.

Trucks' energy on Saturdays and Sundays relative to weekdays comes from highway counts by vehicle class
(truck_counts.py): single units for light commercial and medium trucks, combinations off the interstates for
regional tractors, and for long haul the mean of combinations on New York's interstates and on Oregon's highways
(10 weigh-in-motion sites, 2018; Table 7.10 of rosap dot_56275). Holidays count as Sundays. Buses use NREL's
fleets: share of vehicles that move times their median distance. Depot charging before noon belongs to the
previous day's driving.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

import common as c

FILE = c.RAW / "nrel_fleets/MHDV_Operations_Summaries.xlsx"
# type -> (NREL category, weight classes, vocations; None = all but long distance)
TYPES = {
    "light_commercial": ("Truck", ["2b_3"], None),
    "medium": ("Truck", ["4_5", "6_7"], None),
    "regional": ("Truck", ["8"], None),
    "long_haul": ("Truck", ["8"], ["Regional"]),
    "transit_bus": ("Transit Bus", None, None),
    "school_bus": ("School Bus", None, None)}
COLUMNS = [f"{k}_twh" for k in TYPES]
EN_ROUTE_SHARE = 0.5  # of long-haul energy; "about 50%" in US studies cited by Canada's NRC (NR16-489-2023)
OREGON = (0.59, 0.55)  # combination trucks on Saturdays and Sundays / weekdays
COUNTED = {"light_commercial": ("single", "all"), "medium": ("single", "all"),
           "regional": ("combination", "other"), "long_haul": ("combination", "interstate")}


def _summary(sheet):
    t = pd.read_excel(FILE, sheet_name=sheet)
    return t.assign(  # the two sheets label buses differently
        Category=t["Category"].str.title(), Class=t["Class"].fillna("All").astype(str),
        Vocation=t["Vocation"].fillna(""), day=t["Days"].map(
        {"Weekday": 0, "Weekend": 1, "Saturday": 1, "Sunday": 1}))


def _activity(s):
    """Relative daily energy per vehicle: share of vehicles that move x median miles. NREL gives no share
    for transit buses, so their weekends come out nearly as busy as weekdays."""
    return s["Pct_of_Included_Active"].fillna(1) * s["DVMT_p50"]


@lru_cache(maxsize=None)
def profiles():
    """(depot share of a day's charging by local hour, energy of a weekday, Saturday and Sunday relative to a
    weekday), by vehicle type."""
    curves, stats = _summary("Load_Curves"), _summary("Statistics")
    stats["energy"] = _activity(stats)
    counts = pd.read_csv(c.HERE / "inputs/truck_days.csv", comment="#", index_col=["trucks", "road"])
    shape, days = {}, {}
    for name, (category, classes, vocations) in TYPES.items():
        def pick(t):
            t = t[t["Category"] == category]
            if classes:
                t = t[t["Class"].isin(classes) & (t["Vocation"].isin(vocations) if vocations
                                                  else t["Vocation"] != "Long Distance")]
            return t
        s = pick(stats)
        s = s.assign(weight=s["energy"] * s["Vocation_Pct_Of_Included_Class"].fillna(1))
        if name in COUNTED:
            days[name] = counts.loc[COUNTED[name], ["saturday", "sunday"]].to_numpy(float)
        else:
            # Vocation shares sum to 1 within a class and day; classes and the two weekend days are averaged.
            daily = s.groupby(["day", "Class", "Days"])["weight"].sum().groupby("day").mean()
            days[name] = np.repeat(daily[1] / daily[0], 2)
        k = pick(curves)
        k = k[k["day"] == 0].merge(s[s["day"] == 0][["Class", "Vocation", "weight"]], on=["Class", "Vocation"])
        p = (k["Charging_Share"] * k["weight"]).groupby(k["Hour"]).sum()
        shape[name] = p / p.sum()
    days["long_haul"] = (days["long_haul"] + OREGON) / 2
    shape = pd.DataFrame(shape)
    days = pd.DataFrame({k: [1.0, *v] for k, v in days.items()})
    if shape.isna().any().any() or days.isna().any().any() or len(shape) != 24:
        raise ValueError("gaps in the depot charging curves")
    return shape, days


@lru_cache(maxsize=None)
def road():
    """Share of a day's highway truck traffic by local hour, on weekdays, Saturdays and Sundays."""
    t = pd.read_csv(c.HERE / "inputs/truck_hours.csv", comment="#", index_col="hour")
    return t[["weekday", "saturday", "sunday"]].to_numpy()


def shapes(state, index):
    """Charging by vehicle type on every hour of `index`, mean 1, before the effect of temperature.
    `long_haul` is the overnight part and `en_route` the part on the road."""
    depot, days = profiles()
    cal = c.calendar(index, state)
    hour, today = cal["hour"].to_numpy(), cal["daytype"].to_numpy()
    drove = c.calendar(index - pd.Timedelta(hours=12), state)["daytype"].to_numpy()
    out = {k: depot[k].to_numpy()[hour] * days[k].to_numpy()[drove] for k in TYPES}
    out["en_route"] = road()[hour, today] * days["long_haul"].to_numpy()[today]
    out = pd.DataFrame(out, index=index)
    return out / out.mean()


def load(shape, row):
    """Average-weather MW from `shapes` and a row of the scenario's trucks table."""
    e = {k: row[f"{k}_twh"] for k in TYPES}
    e["en_route"] = e["long_haul"] * row["long_haul_en_route_share"]
    e["long_haul"] -= e["en_route"]
    return sum(shape[k] * v for k, v in e.items()) * 1e6 / 8766


if __name__ == "__main__":
    depot, days = profiles()
    print((100 * depot.assign(en_route=road()[:, 0])).round(1).to_string())
    print(days.round(2).to_string())
