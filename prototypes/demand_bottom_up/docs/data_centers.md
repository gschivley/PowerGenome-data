# Data centers

[Overview](../METHODS.md) · [Weather response](weather_response.md) · [Homes](homes.md) · [Businesses](businesses.md) · **Data centers** · [Industry](industry.md) · [Transport](transport.md) · [Calibration and testing](calibration.md)

Data centers used 176 TWh in 2023: 124 TWh for computing (IT) and 52 TWh for cooling and power losses. IT load is the same in every hour. Cooling follows each hour's temperature.

![Data center power per unit of IT load, by temperature and by hour in July](../figures/data_centers_pue.png)

*Left: the two formulas. Right: the result for three states with the default mix of cooling.*

## How a profile is built

**1. IT load by state.** EPRI's 2023 load by state is scaled to LBNL's national 176 TWh, then divided by the state's modeled annual PUE and spread evenly over the year. PUE is facility power divided by IT power.

**2. Cooling and power losses** are IT load × (PUE − 1). PUE is calculated for every hour from two kinds of plant:

| | Air cooled (60% of IT load) | Evaporative (40%) |
|---|---|---|
| Driven by | Dry-bulb temperature | Wet-bulb temperature |
| Fixed power losses, per unit of IT | 0.24 | 0.14 |
| Fans | 0.08 | 0.05 |
| Compressors and chillers | Efficiency falls as it gets hotter: COP = 7.0 − 0.12 × °C, between 2.2 and 7. Half the sites have economizers, which need no compressor below 5 °C and full mechanical cooling above 20 °C | None below 8 °C wet bulb, rising in a straight line to 0.19 at 24.8 °C |

The model adds IT, cooling and losses. Data centers are not calibrated: EIA sales are fitted around them.

## Equations

For IT load $I$, evaporative share $v$ (0.4) and cooling efficiency $\eta$ (1 unless a scenario changes it), with dry-bulb temperature $T$ and wet-bulb temperature $T_w$ in °C:

```math
L = I\left[(1-v)\,\mathrm{PUE}_{\text{air}} + v\,\mathrm{PUE}_{\text{evap}}\right]
```

```math
\mathrm{PUE}_{\text{air}} = 1.24 + \frac{1}{\eta}\left(0.08 + 1.224\,\frac{0.5+0.5\,\mathrm{clip}\!\left(\frac{T-5}{15},0,1\right)}{\mathrm{clip}(7-0.12\,T,\ 2.2,\ 7)}\right)
```

```math
\mathrm{PUE}_{\text{evap}} = 1.14 + \frac{1}{\eta}\left(0.05 + 0.16\,\mathrm{clip}\!\left(\frac{T_w-8}{14},0,1.2\right)\right)
```

$\mathrm{clip}(x,a,b)$ holds $x$ between $a$ and $b$. 1.224 is the heat to remove per unit of IT load: IT itself, 60% of the power losses, and the fans. `test_model.py` checks these equations against the code.

## How much temperature matters

| | |
|---|---|
| +1 °C in every hour | +2% cooling and losses; +0.2 GW at the summer peak |
| Annual PUE, 2023 | 1.42 nationally, from 1.36 in Montana to 1.50 in Florida |
| Cooling and losses at the national peaks, 2023 | 8.1 GW in summer, 4.7 GW in winter, on 14.2 GW of IT load |

The parameters are engineering estimates set to land near LBNL's national average of 1.4. They are not fitted to load data.

The output column `data_center_cooling` includes the fixed power losses, although those do not change with temperature.

## 2025 to 2050

| Case | National IT load | Where it goes |
|---|---|---|
| `aeo_data_centers` | Grows as AEO2025's commercial computing | 2023 load stays where it is. Growth follows DOE's list of projects: 90% of capacity under construction and 20% of planned capacity |
| Reference | A forecast of IT capacity by state in 2030, which is not in this repository | As in the forecast |
| Your own | Capacity × utilization, by state or county | As in your table |

With AEO2025's growth, average over 17 weather years:

| TWh | 2025 | 2035 | 2050 |
|---|---|---|---|
| IT | 130 | 209 | 420 |
| Cooling and losses | 54 | 88 | 178 |

**Siting matters.** Compared with fixed 2023 shares, placing growth by projects moves 67 TWh to Texas in 2050 and takes 38 TWh from Virginia. The project pattern of February 2026 is held to 2050.
It does not bring states closer to EER, whose profiles have more load in Virginia and California.

**Counties.** A state's IT load is split among counties: today's load by operating capacity, and growth by projects. `{state}_{year}_data_centers_by_county.parquet` has each county's hourly load. Cooling uses the state's weather.

## Change the assumptions

`data_centers.csv` has a row per state or county and planning year:

| Column | Meaning | Default |
|---|---|---|
| `capacity_mw` | IT capacity | From the reference |
| `utilization` | Average IT load / IT capacity | From the reference; 0.5 with AEO2025's data centers |
| `evaporative_share` | Share of IT load on evaporative cooling | 0.4 |
| `cooling_efficiency` | Of fans, chillers and compressors, relative to today | 1 |

This puts Virginia's data centers in two counties, with Loudoun's fleet moving off evaporative cooling between 2030 and 2050. The capacities are illustrative:

| planning_year | state | county | capacity_mw | utilization | evaporative_share | cooling_efficiency |
|---|---|---|---|---|---|---|
| 2025 | VA | 51107 | 4000 | 0.5 | 0.4 | 1 |
| 2030 | VA | 51107 | 7000 | 0.5 | 0.4 | 1 |
| 2050 | VA | 51107 | 12000 | 0.5 | 0 | 1.2 |
| 2025 | VA | 51153 | 1000 | 0.5 | 0.4 | 1 |

Rows for a state replace its total, so list all of its counties. The [README](../README.md#data-centers-in-the-reference) explains how to supply the reference's forecast.

## Limits

- **The cooling formula has not been checked against metered facilities.**
- **One mix of cooling everywhere:** 40% evaporative in every state, unless a scenario changes it.
- **IT load is flat.** Real load varies with use, and flexible computing is not modeled.
- **Crypto mining is not separate.**
- **2024 tests hold data centers at their 2023 level,** which probably explains part of the energy shortfall in Texas and the Southwest Power Pool that year.

## Code and sources

`data_centers.py` (PUE, state and county split), `siting_case.py` (scenario tables), `project.py`. Data: EPRI, LBNL, DOE's Speed to Power list, AEO2025; links are in the [README](../README.md#sources).
