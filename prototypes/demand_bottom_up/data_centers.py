"""Data center load: flat IT load plus power-delivery losses and weather-dependent cooling.

IT energy by state comes from EPRI's 2023 state loads, scaled to LBNL's 176 TWh national total, and
divided by the modelled annual PUE of that state, so hot states get more cooling per unit of IT.

Growth after 2023 goes to states and counties in proportion to projects under construction and planned in
DOE's Speed to Power data (`pipeline`), counting 90% of the first and 20% of the second, while the 2023 load
stays where it is. The national electricity, IT and cooling together, is AEO's (`grow_energy`): the pipeline only says where.

Two cooling systems, each a share of IT load that can vary by state and year:
- air:  air-cooled chillers or DX, half with economizers. COP falls with dry-bulb temperature.
- evap: water-cooled plant or adiabatic economizer (large campuses). Driven by wet-bulb temperature.
The parameters are engineering approximations set so that the 2023 national PUE is close to LBNL's
1.4; they aren't fitted to load data. LBNL-2001637, section 4, gives the system types.

Equipment improves as it is built (`efficient_share`). EFFICIENT stands for new liquid-cooled sites: warmer
cooling water, so only part of the heat ever needs a compressor, and lower power losses. Its national PUE is 1.14,
as LBNL's 2025 update (LBNL-2001758) has for facilities serving AI. Both kinds of plant respond to each hour's weather.
"""

from functools import lru_cache

import numpy as np
import pandas as pd

import common as c

LBNL_2023_TWH = 176.0
BUILT = {"construction_mw": 0.9, "planned_mw": 0.2}  # share of announced capacity that counts
EVAP_SHARE = 0.4
AIR = {"fixed": 0.24, "fans": 0.08, "econ_share": 0.5}
EVAP = {"fixed": 0.14, "fans": 0.05, "chiller": 0.16}
EFFICIENT = {"fixed": 0.07, "fans": 0.03, "compressed": 0.35}  # compressed: share of heat that needs a compressor
LIFE = 25  # years to replace the plant that runs in the first planning year
# Share of the plant installed in a year that is efficient. 0.27 takes LBNL's fleet to its PUE of 1.36 in 2030
# (`fit_new_share`); all of it from 2040 is an assumption.
NEW_EFFICIENT = {2030: 0.27, 2040: 1.0}
LBNL_UPDATE = {"twh": {2024: 192.0, 2030: 649.0}, "pue": {2024: 1.45, 2030: 1.36}}


def pue(w, evap_share=EVAP_SHARE, efficiency=1.0, efficient=0.0):
    """Hourly facility power / IT power. `efficiency` divides fans, compressors and chillers; `efficient` is
    the share of IT load in efficient sites."""
    old, new = todays_pue(w, evap_share, efficiency), efficient_pue(w, evap_share, efficiency)
    return (1 - efficient) * old + efficient * new


def efficient_pue(w, evap_share=EVAP_SHARE, efficiency=1.0):
    e = EFFICIENT
    cop = (7.0 - 0.12 * w["t"]).clip(2.2, 7.0)
    heat = 1 + e["fixed"] * 0.6 + e["fans"]
    air = heat * ((w["t"] - 5) / 15).clip(0, 1) / cop  # every site has an economizer
    evap = EVAP["chiller"] * ((w["twb"] - 8) / 14).clip(0, 1.2)
    return 1 + e["fixed"] + (
        e["fans"] + e["compressed"] * (evap_share * evap + (1 - evap_share) * air)) / efficiency


def efficient_share(it, years, new=None):
    """Share of IT load in efficient sites in each of `years`, from IT load `it` in those years. It starts at 0.
    Growth and the replacement of the first year's plant over LIFE years are efficient by NEW_EFFICIENT."""
    new = NEW_EFFICIENT if new is None else new
    every = np.arange(years[0], years[-1] + 1)
    it = np.interp(every, years, np.asarray(it, float))
    build = np.interp(every, list(new), list(new.values()))
    efficient, out = 0.0, [0.0]
    for i in range(1, len(every)):
        if it[i] < it[i - 1]:
            efficient *= it[i] / it[i - 1]
        replaced = min(it[0] / LIFE, it[i] - efficient) if i <= LIFE else 0
        efficient += build[i] * (max(it[i] - it[i - 1], 0) + replaced)
        out.append(efficient / it[i] if it[i] else 0.0)
    return np.array(out)[np.searchsorted(every, years)]


def fit_new_share():
    """Constant share of new plant that is efficient, for which LBNL's fleet reaches its 2030 PUE."""
    years, u = list(LBNL_UPDATE["twh"]), LBNL_UPDATE
    old, new = (sum(it_load().pipe(lambda x: x / x.sum())[s] * f(c.weather(s).reindex(c.hours(2023))).mean()
                    for s in c.STATES) for f in (todays_pue, efficient_pue))
    it = [u["twh"][y] / u["pue"][y] for y in years]
    need = (old - u["pue"][years[-1]]) / (old - new)
    return need / efficient_share(it, years, {years[0]: 1.0})[-1], old, new


def todays_pue(w, evap_share=EVAP_SHARE, efficiency=1.0):
    cop = (7.0 - 0.12 * w["t"]).clip(2.2, 7.0)
    # Sites with economizers need no compressor below 5 C and full mechanical cooling above 20 C.
    compressor = (1 - AIR["econ_share"]) + AIR["econ_share"] * ((w["t"] - 5) / 15).clip(0, 1)
    heat = 1 + AIR["fixed"] * 0.6 + AIR["fans"]  # IT plus losses released indoors
    air = 1 + AIR["fixed"] + (AIR["fans"] + heat * compressor / cop) / efficiency
    evap = 1 + EVAP["fixed"] + (
        EVAP["fans"] + EVAP["chiller"] * ((w["twb"] - 8) / 14).clip(0, 1.2)) / efficiency
    return evap_share * evap + (1 - evap_share) * air


def it_load(year=2023, evap_share=EVAP_SHARE, national_twh=LBNL_2023_TWH):
    """Average IT MW by state."""
    mwh = pd.read_csv(c.HERE / "inputs/data_center_load_2023.csv", comment="#",
                      index_col="state")["mwh"].reindex(c.STATES).fillna(0)
    mwh *= national_twh * 1e6 / mwh.sum()
    index = c.hours(year)
    mean_pue = pd.Series({s: pue(c.weather(s).reindex(index), evap_share).mean() for s in c.STATES})
    return mwh / mean_pue / len(index)


@lru_cache(maxsize=None)
def pipeline():
    """MW by state and county (FIPS): `operating` today and `added`, the weighted pipeline."""
    t = pd.read_csv(c.RAW / "data_centers/counties.csv", dtype={"full_fips": str})
    t = t[t["full_fips"].notna()]
    codes = {name: s for s, name in c.STATE_NAMES.items()}
    mw = t[["current_mw", *BUILT]].astype(float).fillna(0)
    out = pd.DataFrame({"state": t["state"].map(codes), "county": t["full_fips"].str.zfill(5),
                        "operating": mw["current_mw"], "added": sum(mw[k] * v for k, v in BUILT.items())})
    return out.dropna(subset="state").set_index(["state", "county"]).sort_index()  # drops Alaska and Hawaii


def site_growth(it, growth):
    """Average IT MW by state when the nation grows by the factor `growth` from `it`."""
    if growth < 1:
        return it * growth
    added = pipeline()["added"].groupby("state").sum().reindex(it.index).fillna(0)
    return it + (growth - 1) * it.sum() * added / added.sum()


def grow_energy(it, growth, years, old, new):
    """IT MW by year and state for which facility energy, IT and cooling together, grows by `growth` (one factor a year).
    `old` and `new` are each state's average PUE of today's and of efficient plant. As plant improves, the same
    electricity runs more computing, so IT grows faster than energy."""
    growth = np.asarray(growth, float)
    target, factor = growth * (it * old).sum(), growth.copy()
    for _ in range(100):
        path = pd.DataFrame({y: site_growth(it, f) for y, f in zip(years, factor)})
        share = pd.DataFrame({s: efficient_share(path.loc[s], years) for s in it.index}, index=years).T
        energy = (path * (share.mul(new, axis=0) + (1 - share).mul(old, axis=0))).sum().to_numpy()
        if np.allclose(energy, target, rtol=1e-7, atol=0):
            return path
        factor = factor * target / energy
    raise ArithmeticError("data center energy did not settle")


def by_county(state, mw, now):
    """Split a state's IT MW: today's (`now`) by operating capacity, the rest by the pipeline.
    States without load or county data return one row without a county."""
    p = pipeline()
    if mw <= 0 or state not in p.index.get_level_values("state"):
        return pd.Series({"": mw})
    p = p.loc[state]
    both = p.sum(axis=1)
    if both.sum() == 0:
        return pd.Series({"": mw})
    operating, added = (p[k] if p[k].sum() else both for k in ("operating", "added"))
    old = min(mw, now)
    out = old * operating / operating.sum() + (mw - old) * added / added.sum()
    return out[out > 0]


def load(state, index, it_mw, evap_share=EVAP_SHARE):
    p = pue(c.weather(state).reindex(index), evap_share)
    return pd.DataFrame({"data_center_it": it_mw, "data_center_cooling": it_mw * (p - 1)},
                        index=index)


if __name__ == "__main__":
    idx = c.hours(2023)
    rows = {}
    for s in ("AZ", "FL", "MN", "OR", "TX", "VA", "WA"):
        w = c.weather(s).reindex(idx)
        rows[s] = {k: f(pue(w, e)) for k, e in (("air", 0), ("evap", 1), ("mix", EVAP_SHARE))
                   for k, f in ((k, np.mean), (k + "_max", np.max), (k + "_min", np.min))}
    print(pd.DataFrame(rows).T.round(3).to_string())
    it = it_load()
    print("IT TWh", it.sum() * 8.76e-3, "national PUE", LBNL_2023_TWH / (it.sum() * 8.76e-3))
    print("efficient share of new plant, today's PUE, efficient PUE:", fit_new_share())
