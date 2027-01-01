# Data centers

[Overview](../METHODS.md) · [Weather response](weather_response.md) · [Homes](homes.md) · [Businesses](businesses.md) · **Data centers** · [Industry](industry.md) · [Transport](transport.md) · [Calibration and testing](calibration.md) · [Model or correction](corrections.md)

Data centers used 176 TWh in 2023: 124 TWh for computing (IT) and 52 TWh for cooling and power losses. IT load is the same in every hour. Cooling follows each hour's temperature, in every planning year. Equipment gets more efficient as new sites open and old plant is replaced.

![Data center power per unit of IT load, by temperature and by hour in July](../figures/data_centers_pue.png)

*Left: the formulas for today's two kinds of plant, and for new efficient sites with the default mix of cooling. Right: today's plant in three states, with that mix.*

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

These describe today's equipment. New efficient sites use warmer cooling water, so only 35% of their heat ever needs a compressor, and lose less power:

```math
\mathrm{PUE}_{\text{new}} = 1.07 + \frac{1}{\eta}\left(0.03 + 0.35\left[(1-v)\,1.072\,\frac{\mathrm{clip}\!\left(\frac{T-5}{15},0,1\right)}{\mathrm{clip}(7-0.12\,T,\ 2.2,\ 7)} + v\,0.16\,\mathrm{clip}\!\left(\frac{T_w-8}{14},0,1.2\right)\right]\right)
```

With a share $e$ of IT load in efficient sites, the load is $I\left[(1-e)\,\mathrm{PUE}_{\text{today}} + e\,\mathrm{PUE}_{\text{new}}\right]$, where $\mathrm{PUE}_{\text{today}}$ is the bracket in the first equation. $e$ is 0 in 2025 and in all tests against metered load.

$\mathrm{clip}(x,a,b)$ holds $x$ between $a$ and $b$. 1.224 and 1.072 are the heat to remove per unit of IT load: IT itself, 60% of the power losses, and the fans. `test_model.py` checks these equations against the code.

## How much temperature matters

| | |
|---|---|
| +1 °C in every hour | +2% cooling and losses; +0.2 GW at the summer peak |
| Annual PUE, 2023 | 1.42 nationally, from 1.36 in Montana to 1.50 in Florida |
| Cooling and losses at the national peaks, 2023 | 8.1 GW in summer, 4.7 GW in winter, on 14.2 GW of IT load |

The parameters are engineering estimates set to land near LBNL's national average of 1.4. They are not fitted to load data.

## Check against measured sites

`data_center_check.py` compares the formula for efficient sites with two public measurements. Neither set a parameter.

**Google's campuses** publish PUE by quarter. Sixteen US campuses that behave as evaporative, and one that behaves as air cooled (Storey County, Nevada), against the formula on their state's weather, 2023 and 2024:

| | Measured PUE | Formula | Summer minus winter quarter, measured | Formula |
|---|---|---|---|---|
| Evaporative, average of 16 | 1.096 | 1.123 | +0.038 | +0.041 |
| Air cooled, 1 | 1.171 | 1.163 | +0.080 | +0.096 |

- **The seasonal response is right on average.** It is only roughly right by campus: the correlation of the 16 swings is 0.5. Berkeley County, SC, Jackson County, AL and Midlothian, TX match within 0.002. Council Bluffs and Papillion vary less than the formula says.
- **The level is a little high for Google,** which runs some of the most efficient sites. The model's 1.14 is LBNL's average for all operators.
- Which campuses are evaporative is inferred from their numbers. Google does not say.

**NREL's computing center** in Golden, Colorado, reports PUE every minute. It is cooled by warm water without chillers, which is about the best that can be done:

| Wet-bulb temperature, °C | Below 0 | 0 to 8 | 8 to 12 | 12 to 16 | 16 to 20 | Above 20 |
|---|---|---|---|---|---|---|
| Measured PUE, 2019 to 2023 | 1.034 | 1.030 | 1.032 | 1.038 | 1.045 | 1.055 |
| Formula, evaporative | 1.100 | 1.100 | 1.108 | 1.124 | 1.138 | 1.151 |

Both are flat in the cold and start to rise at about 8 to 12 °C. The formula rises twice as much, as it should for sites that still need some chilling.

**Weather at the sites themselves makes little difference.** With 2024 weather from points near each data center county instead of the state's average, national PUE changes by 0.002 for both kinds of plant. The largest change for today's plant among the 20 states with most capacity is +0.018, in Washington, whose data centers are in its hot, dry east. The state's weather is therefore kept.

The output column `data_center_cooling` includes the fixed power losses, although those do not change with temperature.

## 2025 to 2050

| Case | National IT load | Where it goes |
|---|---|---|
| `aeo_data_centers` | Electricity for IT and cooling together grows as AEO2025's commercial computing | 2023 load stays where it is. Growth follows DOE's list of projects: 90% of capacity under construction and 20% of planned capacity |
| Reference | A forecast of IT capacity by state in 2030, which is not in this repository, times [utilization](#from-capacity-to-energy) | As in the forecast |
| Your own | Capacity × utilization, by state or county | As in your table |

With AEO2025's growth, average over 17 weather years:

| TWh | 2025 | 2035 | 2050 |
|---|---|---|---|
| IT | 130 | 219 | 496 |
| Cooling and losses | 54 | 77 | 99 |

**Energy follows AEO, and efficiency decides how much of it is computing.** AEO's commercial total already includes data centers. The model takes 176 TWh times AEO's growth out of that total and puts the same amount back as its own data centers, so the commercial total
stays AEO's. IT load is solved to match (`data_centers.grow_energy`):

```math
\sum_s I_{s,y}\,\overline{P}_{s,y} = g_y \sum_s I_{s,2023}\,\overline{P}_{s,2023}
```

$I$ is IT load, $\overline{P}$ average PUE and $g$ AEO's growth. As cooling improves, the same electricity runs more computing. A forecast of IT capacity, as in the reference, works the other way: IT load is given, and better cooling lowers the electricity.

### From capacity to energy

This applies to the reference and any other capacity forecast read by `siting_case.py`, not to `aeo_data_centers`, which starts from energy.

Utilization is average IT load divided by IT capacity. A full site runs at 70%. A new one fills over five years: 20% of its capacity is in use in the first year, then 40%, 60%, 80% and all of it. So a state's average depends on how fast it is building:

```math
u_{s,y} = 0.7\left(1 - \frac{1}{C_{s,y}}\sum_{k=0}^{3}(0.8-0.2k)\,\max\left(C_{s,y-k}-C_{s,y-k-1},\,0\right)\right)
```

$C$ is IT capacity. It grows by the same MW each year from 2025 to 2030. After that it grows 5.07% a year to 2035 and 2.30% a year to 2050, the rates of IT energy in EER's ADP 2024. Capacity in place in 2025 counts as full from 2030.

| Value | Basis |
|---|---|
| 70% for a full site | A judgment between two measurements by EPRI: 75% at a large hyperscale site and 57% at smaller shared sites |
| 20 points a year | EPRI, from how state commercial and industrial sales lagged behind capacity |
| 50% in 2025 | Fitted: brings 2025 demand close to EIA's sales. EPRI's ramp alone would give about 40% |

EPRI's own totals show the same pattern. Its 184 TWh on 40 GW in 2024 is about 40% of capacity at its PUE of 1.32. Its medium case for 2030, 596 TWh on 96 GW, is 54 to 57%, for a PUE of 1.32 down to 1.25; EPRI gives no PUE for 2030.

LBNL's 50% is not comparable: it is a share of the grid connection, which is larger than IT capacity. Nor is the 94% in ADP's inputs, which is a limit on average load relative to peak.

**Energy grows faster than capacity from 2030 to 2035,** because sites built before 2030 are still filling. ADP's rates are for energy, so using them for capacity makes energy grow faster than in ADP in those years. Applying them to energy instead would leave the sites of 2030 partly empty for good.

### How equipment improves

| Setting | Value | Basis |
|---|---|---|
| PUE of new efficient sites, national average | 1.14 | LBNL's 2025 update: 1.145 in 2024 and 1.136 in 2030 for facilities serving AI |
| Share of new plant that is efficient, to 2030 | 27% | Fitted: with LBNL's growth, it brings the national PUE to LBNL's 1.36 in 2030 |
| The same, 2030 to 2040 | Rises in a straight line to 100% | Assumed |
| Life of today's plant | 25 years | Assumed: 4% of 2025's plant is replaced each year |

New plant is growth in IT load plus replacement. Each state or county has its own path, so places that grow fast improve fast. A site that opens after 2025 with today's kind of plant keeps it to 2050.

With AEO2025's growth:

| | 2025 | 2030 | 2035 | 2040 | 2045 | 2050 |
|---|---|---|---|---|---|---|
| Share of IT load in efficient sites | 0% | 10% | 25% | 48% | 67% | 80% |
| National PUE | 1.42 | 1.39 | 1.35 | 1.29 | 1.23 | 1.20 |

National PUE stays above LBNL's 1.36 in 2030 here because AEO2025's data centers grow more slowly than LBNL's. Slower growth means fewer new sites.

LBNL explains its falling average the same way: IT load is moving to sites with liquid cooling, and it does not expect the PUE of those sites to change much. EER assumes far more, 1.15 for the whole fleet by 2035.

**Siting matters.** Compared with fixed 2023 shares, placing growth by projects moves 70 TWh to Texas in 2050 and takes 40 TWh from Virginia. The project pattern of February 2026 is held to 2050.
It does not bring states closer to EER, whose profiles have more load in Virginia and California.

**Counties.** A state's IT load is split among counties: today's load by operating capacity, and growth by projects. `{state}_{year}_data_centers_by_county.parquet` has each county's hourly load. Cooling uses the state's weather.

## Change the assumptions

`data_centers.csv` has a row per state or county and planning year:

| Column | Meaning | Default |
|---|---|---|
| `capacity_mw` | IT capacity | From the reference |
| `utilization` | Average IT load / IT capacity, 0 to 1 | From the reference; 0.5 with AEO2025's data centers |
| `evaporative_share` | Share of IT load on evaporative cooling | 0.4 |
| `cooling_efficiency` | Of fans, chillers and compressors, relative to the formulas above | 1 |
| `efficient_share` | Share of IT load in new efficient sites. 0 keeps today's equipment, 1 gives PUE near 1.14 | Built up from growth and replacement |

This puts Virginia's data centers in two counties, with Loudoun's fleet moving off evaporative cooling between 2030 and 2050. The capacities are illustrative:

| planning_year | state | county | capacity_mw | utilization | evaporative_share | cooling_efficiency |
|---|---|---|---|---|---|---|
| 2025 | VA | 51107 | 4000 | 0.5 | 0.4 | 1 |
| 2030 | VA | 51107 | 7000 | 0.5 | 0.4 | 1 |
| 2050 | VA | 51107 | 12000 | 0.5 | 0 | 1.2 |
| 2025 | VA | 51153 | 1000 | 0.5 | 0.4 | 1 |

Rows for a state replace its total, so list all of its counties. A state cannot have both county rows and a row for the whole state. The [README](../README.md#data-centers-in-the-reference) explains how to supply the reference's forecast.

## Limits

- **How fast new sites fill up is one national assumption,** and real sites differ. In the reference it matters most in 2030, when many sites are new.
- **The formula for today's plant has not been checked against metered facilities.** The one for efficient sites [has](#check-against-measured-sites), mostly against one operator. How cooling splits between fans, compressors and losses is an engineering estimate.
- **How fast equipment improves after 2030 is assumed.** The [white paper](../WHITEPAPER.md#81-one-assumption-at-a-time) tests the range from no improvement to every site efficient by 2050.
- **One mix of cooling everywhere:** 40% evaporative in every state, unless a scenario changes it.
- **IT load is flat.** Real load varies with use, and flexible computing is not modeled.
- **Crypto mining is not separate.**
- **2024 tests hold data centers at their 2023 level,** which probably explains part of the energy shortfall in Texas and the Southwest Power Pool that year. Another part is [industry in the Permian Basin](industry.md#texas-and-new-mexico-start-from-2025-sales).

## Code and sources

`data_centers.py` (PUE, state and county split), `siting_case.py` (scenario tables), `project.py`. Data: EPRI, LBNL's 2024 report and [2025 update](https://www.energy.gov/documents/united-states-data-center-energy-usage-report-2025-update) (LBNL-2001758, section 3.5), DOE's Speed to Power list, AEO2025; links are in the [README](../README.md#sources).
