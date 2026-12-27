"""Data center load: flat IT load plus power-delivery losses and weather-dependent cooling.

IT energy by state comes from EPRI's 2023 state loads, scaled to LBNL's 176 TWh national total, and
divided by the modelled annual PUE of that state, so hot states get more cooling per unit of IT.

Two cooling systems, each a share of IT load that can vary by state and year:
- air:  air-cooled chillers or DX, half with economizers. COP falls with dry-bulb temperature.
- evap: water-cooled plant or adiabatic economizer (large campuses). Driven by wet-bulb temperature.
The parameters are engineering approximations set so that the 2023 national PUE is close to LBNL's
1.4; they aren't fitted to load data. LBNL-2001637, section 4, gives the system types.
"""

import numpy as np
import pandas as pd

import common as c

LBNL_2023_TWH = 176.0
EVAP_SHARE = 0.4
AIR = {"fixed": 0.24, "fans": 0.08, "econ_share": 0.5}
EVAP = {"fixed": 0.14, "fans": 0.05, "chiller": 0.16}


def pue(w, evap_share=EVAP_SHARE, efficiency=1.0):
    """Hourly facility power / IT power. `efficiency` divides fans, compressors and chillers."""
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
