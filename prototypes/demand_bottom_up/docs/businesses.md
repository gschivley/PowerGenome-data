# Businesses

[Overview](../METHODS.md) · [Weather response](weather_response.md) · [Homes](homes.md) · **Businesses** · [Data centers](data_centers.md) · [Industry](industry.md) · [Transport](transport.md) · [Calibration and testing](calibration.md) · [Model or correction](corrections.md)

The commercial sector used 1,219 TWh in 2023 in the calibrated model, without data centers, which have [their own page](data_centers.md). Heating, cooling and ventilation follow each hour's weather, and
refrigeration partly does. Everything else follows a schedule.

![Average weekday in January and July for businesses, by end use](../figures/businesses_daily.png)

*Average weekday in 2023, 48 states and DC, by local hour. Colored end uses respond to temperature; gray ones do not.*

## End uses

| End use | 2023 TWh | Annual energy from | Hourly shape | +1 °C changes annual energy by | +1 °C changes the summer / winter peak by, GW |
|---|---|---|---|---|---|
| Ventilation: fans, pumps, heat recovery | 196 | AEO2025 | [Response](weather_response.md), both sides | +1% | +0.7 / −0.1 |
| Cooling, including heat rejection | 215 | ComStock | Response, hot side, lagged | +12% | +8.5 / +0.6 |
| Refrigeration | 101 | AEO2025 | [Own response](#refrigeration) for supermarkets and walk-ins; flat for equipment indoors | +1% | +0.1 / 0 |
| Heating | 66 | ComStock | Response, cold side, levelled off | −10% | 0 / −1.9 |
| Equipment | 360 | AEO2025 computing, office, cooking and other, minus data centers, water systems and street lighting | Schedule, [damped](#equipment) | 0 | 0 |
| Lighting | 154 | AEO2025 | Schedule | 0 | 0 |
| Municipal water systems | 70 | dsgrid 2012 | Schedule, from dsgrid | 0 | 0 |
| Street lighting | 36 | 60% of dsgrid 2012, for LED conversions | Schedule, from dsgrid | 0 | 0 |
| Water heating | 20 | AEO2025 | Schedule | 0 | 0 |

The last two columns are measured by running the calibrated 2023 model again with every hour 1 °C warmer (`method_figures.py`). Peaks are the 50 highest national hours.

![Daily load of four business end uses against daily mean temperature](../figures/businesses_temperature.png)

*Daily load on 17 weather years, 2023 stock. Vertical scales differ.*

## How a profile is built

The steps are those for [homes](homes.md#how-a-profile-is-built), with ComStock's simulations and commercial customers:

1. **Shape** from the weather response or, for scheduled uses, ComStock's or dsgrid's mean by month × day type × clock hour.
2. **Customers:** × growth in commercial customers since 2018. This applies to ComStock's end uses. Water systems and street lighting use dsgrid's 2012 state shares.
3. **National energy:** × one national factor per end use to match AEO2025, except heating and cooling, which [keep ComStock's energy](corrections.md#why-heating-and-cooling-start-from-the-simulations).
4. **Swing:** heating, ventilation, water heating and lighting keep 85% of their [daily swing](weather_response.md#three-corrections). Equipment is [damped](#equipment) instead. Cooling, refrigeration,
   water systems and street lighting are left alone.
5. **Calibration:** × three multipliers per state (heating, cooling, everything else).

The median state's multipliers:

| | Heating | Cooling | Everything else |
|---|---|---|---|
| Fitted on 2022, used for tests | 0.96 | 1.00 | 1.00 |
| Fitted on 2023, used for projections | 1.04 | 1.02 | 1.08 |

## Equipment

ComStock's equipment also has to stand in for loads that run all night. Its swing around each month's mean is therefore cut to 20% (`build.DAMPING`), which was fitted to 2022 hourly load:

```math
L_{t} = 0.2\,r_{t} + 0.8\,\bar r_{m}
```

$r$ is the scheduled load and $\bar r_m$ its mean in month $m$.

**California keeps its full schedule** (`build.STATE_DAMPING`). Its metered daytime load needs it, in 2023 as well as in 2022, when the choice was made. The same is true of Los Angeles and Sacramento, which are metered apart
from California ISO. It makes other states worse.

## Refrigeration

`refrigeration.py`. Compressors work harder as it gets hotter where they release their heat, so what matters is whether that is outdoors:

| Equipment | Share of energy | Heat goes | State split | Rise per °C on days above 15 °C |
|---|---|---|---|---|
| Supermarket systems | 56% | Outdoors | Jobs in food stores | 1.1% |
| Walk-in coolers and freezers elsewhere | 12% | Outdoors | Jobs in restaurants | 1.9% |
| Reach-ins, vending machines, beverage coolers, ice machines, prep tables | 32% | Into the building | Households | 0 |

The shares are from Navigant's 2009 study for DOE. Each kind has one national response, relative to load below 0 °C:

```math
\begin{aligned}
R_{\text{supermarket}} &= 1 + 0.0037\,[T^{(6)}]_+ + 0.0058\,[T^{(6)}-10]_+ + 0.0029\,[T^{(6)}-15]_+ \\
R_{\text{walk-in}} &= 1 + 0.0010\,[T]_+ + 0.0152\,[T-15]_+ + 0.0088\,[T-20]_+ \\
R_{\text{indoor}} &= 1
\end{aligned}
```

```math
L_{s,t} \propto 0.56\,e_{s}\,\frac{R_{\text{supermarket}}}{R_{\text{supermarket}}(15)}
 + 0.12\,d_{s}\,\frac{R_{\text{walk-in}}}{R_{\text{walk-in}}(15)} + 0.32\,n_{s}
```

$T$ is temperature in °C, $T^{(6)}$ the same smoothed with a 6-hour half-life, and $[x]_+$ is $x$ if positive and otherwise 0. $e_s$, $d_s$ and $n_s$ are the state's shares of food store jobs, restaurant jobs and households.

**The responses are fitted to ComStock's** grocery stores and to its other buildings. They follow daily load in the simulations with median correlations of 0.98 and 0.99. The 2012 runs have walk-ins but no grocery stores.
For those walk-ins the daily correlation is 0.99, and the rise is 1.9% per °C against 1.6% simulated.

**ComStock sets only the response.** Its hourly pattern and state totals are not used, for three reasons:

- Load falls sharply at midnight and noon in every state at once, as if all stores defrosted together. The 2012 runs do so at other hours.
- It simulates 30 TWh of AEO's 104, and its state samples are small. Grocery store refrigeration per household differs more than sixfold between the 10th and 90th percentile of states.
- California's file, from an older release, has no grocery stores at all.

Refrigeration therefore has no schedule by clock hour. Any drop at night, when doors stay shut, is missing.

## 2025 to 2050

Each end use grows as in AEO2025, with AEO's differences between Census divisions. As in [homes](homes.md#building-stock-and-efficiency), that growth includes new buildings and more efficient equipment, but hourly shapes do not change with them. ComStock supports that for cooling: variable speed rooftop units save nearly the same share in the top 100 hours as over the year ([test](homes.md#building-stock-and-efficiency)). Water systems and street lighting stay constant. With AEO2025's assumptions:

| TWh, average of 17 weather years | 2025 | 2050 | Hourly shape |
|---|---|---|---|
| Cooling | 215 | 255 | Unchanged |
| Heating | 80 | 75 | Unchanged, unless a scenario adds electric heating |
| Ventilation | 206 | 285 | Unchanged |
| Other, including refrigeration | 780 | 810 | Each use unchanged; the mix shifts |

Scenarios can add electric heating. Added heat pumps use a response fitted to ComStock's buildings with variable speed heat pumps. Added resistance heat uses today's heating response. Standard heat pumps
(ComStock package 57) give the same 2050 winter peak within 0.1 GW.

## Change the assumptions

| Table | What it sets |
|---|---|
| `commercial_heating.csv` | TWh of heat pumps and resistance heat added, by state. The reference has none |
| `end_uses.csv` | Stock and efficiency of any commercial end use, by state or nationally |

The [README](../README.md#planning-years-and-scenarios) shows how.

## Limits

- **Heating by state deserves little confidence.** It is small, and monthly sales identify it poorly: its multipliers change by a median of 8%, and in a tenth of states by 26% or more, between the 2022 and 2023 fits.
- **Calibration hits its limits in Iowa,** for all three multipliers, and in Rhode Island for heating.
- **Refrigeration's equipment shares are from 2009,** and ice machines with outdoor condensers are counted as indoor. California's strip malls have about twice the equipment load of other states' in the older ComStock release, so a little
  refrigeration may be counted twice there.
- **Hybrid heat pumps count as full heat pumps.** EER's 2050 stock has them in about 14% of commercial heating.
- **Schedules are from 2018 simulations and 2012 (dsgrid).** Changes in office work since then are not in them.

## Code and sources

`shapes.py` (response), `refrigeration.py`, `dsgrid.py` (water systems, street lighting), `stock.py` (AEO energy), `build.py` (assembly and damping), `calibrate.py`, `project.py`. Data: ComStock 2025 R3 (2024 R2 for California),
AEO2025, dsgrid, QCEW employment, Navigant 2009; links are in the [README](../README.md#sources).
