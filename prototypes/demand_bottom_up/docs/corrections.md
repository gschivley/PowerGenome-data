# How much is model and how much is correction

[Overview](../METHODS.md) · [Weather response](weather_response.md) · [Homes](homes.md) · [Businesses](businesses.md) · [Data centers](data_centers.md) · [Industry](industry.md) · [Transport](transport.md) · [Calibration and testing](calibration.md) · **Model or correction**

Home and business heating and cooling come from building simulations. Two corrections then change them: one to match state sales, one to match metered load hour by hour. This page measures how much each does. Data center cooling is a formula with no correction at all, checked against measured sites.

**In short, for 2023:**

| | Comes from | Energy after all corrections, against the model alone | Middle 80% of states |
|---|---|---|---|
| Home heating | ResStock | 1.07 × | 0.84 to 1.52 |
| Home cooling | ResStock | 1.07 × | 1.00 to 1.48 |
| Business heating | ComStock | 1.15 × | 0.77 to 1.62 |
| Business cooling | ComStock | 0.96 × | 0.87 to 1.29 |
| Data center cooling | Engineering formula | 1 (not corrected) | 1 |

- **National levels are close to the simulations.** State levels are not always: a tenth of states need home heating raised by half or more, mostly warm ones such as Florida, Arizona and Louisiana.
- **Hourly shape owes more to fitting than energy does.** The simulations alone reach a median correlation of 0.92 with metered load. Settings and corrections fitted to 2022 raise that to 0.98 in 2023.
- **None of this proves an end use right.** Metered data exist only for totals, so the corrections can hide errors that offset each other.

## What each layer adds

`corrections.py` rebuilds the model with its layers added one at a time. Everything fitted uses 2022; the scores are for the other years. Shape error and top 100 hours are defined in the [white paper](../WHITEPAPER.md#2-scope-and-definitions).

| Layer, cumulative | What it is | Kind | Correlation 2023 / 2024 | Shape error 2023 / 2024 | State sales error by month 2023 / 2024 |
|---|---|---|---|---|---|
| 1. Simulations | ResStock and ComStock on the year's weather × customer growth since 2018 | Model | 0.916 / 0.907 | 9.2% / 9.8% | 10.9% / 10.8% |
| 2. AEO levels | National energy of end uses other than heating and cooling | Outside estimate | 0.921 / 0.912 | 7.9% / 8.8% | 12.2% / 11.6% |
| 3. Shape settings | Heating levels off, cooling lags, smaller daily swing: five national numbers | Fitted to 2022 hourly load | 0.940 / 0.929 | 6.9% / 7.3% | 12.7% / 11.8% |
| 4. Sales multipliers | Three per state and sector | Fitted to 2022 EIA sales | 0.960 / 0.966 | 4.8% / 5.2% | 4.5% / 5.4% |
| 5. Hourly correction | One multiplier per state and hour | Learned from 2022 metered load | 0.984 / 0.985 | 3.4% / 3.8% | 4.3% / 5.3% |

*Medians of 26 regions for hourly measures. State sales are homes and businesses only, mean absolute error. Industry, vehicles and data centers are the same in the first three rows.*

- **Going straight from the simulations to the sales multipliers,** without layers 2 and 3, gives 0.954 and 7.8% in 2023. So the shape settings matter: they cut that error to 4.8%.
- **AEO's levels do not improve state sales.** They lower the shape error, but the sales multipliers then have to bring other home uses down to a median of 0.77 times AEO's.

## Heating and cooling, step by step

| 2023, TWh | Simulated | After shape settings | After sales multipliers | After the hourly correction |
|---|---|---|---|---|
| Home heating | 219 | 243 | 234 | 234 |
| Home cooling | 401 | 401 | 433 | 431 |
| Business heating | 57 | 62 | 66 | 66 |
| Business cooling | 223 | 223 | 215 | 215 |

The levelling-off of heating keeps energy the same in 2018, the simulated year. 2023 was milder, which is why it adds energy here.

**What is simulated:** the response to temperature, humidity, sun and wind for every state, clock hour and day type; how energy splits among states; and the shape of heat pump heating in planning years. The [weather response](weather_response.md) reproduces the simulations with a correlation of 0.93 to 1.00.

**What is fitted, with no physical model behind it:**

| Setting | Effect |
|---|---|
| Heating to the power 0.7 | Changes how fast heating rises in extreme cold. It stands in for something the simulations miss, and the cause is not known. Shifting the temperature at which heating starts by 1 to 3 °C did not replace it |
| Cooling lag, 1.5 h and 0.5 h | Moves cooling later in the day |
| Daily swing × 0.85 | Shrinks the difference between day and night in heating and most uses other than cooling |
| Sales multipliers | Raise or lower heating and cooling by state |
| Hourly correction | On average it moves an hour by 2.8%. 98% of hours change by less than 10% |

## Why heating and cooling start from the simulations

Until December 2026 the model first scaled heating and cooling to AEO2025's national totals, then calibrated them to sales. AEO's totals are about a third below the simulations for home heating, home cooling and business cooling (0.65, 0.65 and 0.68 times). Calibration mostly put that energy back, with median multipliers of 1.6 for home heating and 1.7 for home cooling.

Now they keep the simulations' energy, and the sales multipliers are held near 1. AEO still sets growth after 2023. The change makes the corrections smaller at the same accuracy:

| | Before | Now |
|---|---|---|
| Median multiplier, home heating / cooling | 1.59 / 1.74 | 0.93 / 1.17 |
| Median multiplier, business heating / cooling | 0.95 / 1.39 | 0.96 / 1.00 |
| Building multipliers at a limit, 2023 fit | 22 of 294 | 4 of 294 |
| Median change between the 2022 and 2023 fits, home / business heating | 12% / 15% | 3% / 8% |
| Shape error 2023 / 2024, finished model | 3.5% / 3.7% | 3.4% / 3.8% |
| Mean miss in the top 100 hours 2023 / 2024, finished model | 1.7% / 2.1% | 1.2% / 1.6% |
| Largest hourly correction in any state | Florida, × 1.39 | Vermont, × 1.24 |

*The 2.1% includes a day of faulty readings in Rhode Island, which has since been [dropped](calibration.md#metered-load-used-for-tests). On the same readings the model now had 2.0%.*

**Florida's cold load is the clearest gain.** The hourly correction used to raise it by 33% on average below 5 °C. It now raises it by 9%, because the model itself is close.

**The simulations' cooling level has outside support.** On hot days against mild ones, simulated cooling changes load by 0.98 times what meters show in 2023. The sales multipliers raise that to 1.06, slightly too much, and the hourly correction brings it to 1.04 ([test](calibration.md#calibration-to-eia-sales)).

Part of the better stability comes from the stronger pull toward 1, not from better data.

## Multipliers by state

States where the finished energy is furthest from the simulations in 2023 (`results/corrections_by_state_2023.csv` has all of them):

| | Raised most | Lowered most |
|---|---|---|
| Home heating | FL 1.93, VT 1.92, AZ 1.80, NH 1.62, LA 1.56 | CO 0.61, MN 0.78, ND 0.82, CA 0.83, SD 0.83 |
| Home cooling | ND 1.92, WA 1.69, MT 1.67, ID 1.64, CO 1.49 | AZ 0.92, NM 0.95, OK 0.97 |
| Business heating | FL 2.42, LA 2.36, TX 2.32, AZ 2.12, NJ 1.70 | IA 0.43, RI 0.49, NM 0.51, SD 0.71 |
| Business cooling | DE 1.92, VT 1.89, RI 1.50, SD 1.37 | IA 0.40, ND 0.40, WY 0.51, VA 0.80 |

- **Warm states need more home heating than ResStock gives, and some cold states less.** The likely causes are the number of homes with electric heat and how they use it. Sales data cannot tell which.
- **Large cooling multipliers in cold states apply to small loads** and may stand in for other summer use.
- **Iowa's commercial multipliers are all at the lower limit.** The model counts data centers as commercial, and some of Iowa's may be billed as industrial. Moving them in the calibration improved little and is not confirmed by EIA, so it was not adopted.

## Data center cooling

Nothing here is fitted to load, and no correction applies.

| Part | Basis |
|---|---|
| How cooling varies with the hour's dry-bulb and wet-bulb temperature | Engineering formula |
| National average PUE today, 1.42 | Parameters set to land near LBNL's 1.4 |
| Average PUE of new efficient sites, 1.14 | Set to LBNL's figure |
| 27% of new plant efficient to 2030 | Fitted to LBNL's 2030 PUE |
| All new plant efficient from 2040, 25-year life, 40% evaporative | Assumed |

The formula for efficient sites was checked against measured ones, and nothing was changed as a result ([details](data_centers.md#check-against-measured-sites)). **The formula for today's plant, which is 100% of load in 2025, has not been checked,** because no public measurements were found.

## What the corrections mean for 2050

- **Sales multipliers carry forward in full.** A state whose home cooling is raised 1.5 times in 2023 keeps that in 2050.
- **The hourly correction applies only to as much of each load as exists today,** and never to vehicles or data centers.
- **Stock and efficiency change energy, not shape,** except where homes switch to heat pumps ([homes](homes.md#2025-to-2050)).

`corrections.py 2023` prints the tables.
