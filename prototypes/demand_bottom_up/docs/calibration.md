# Calibration and testing

[Overview](../METHODS.md) · [Weather response](weather_response.md) · [Homes](homes.md) · [Businesses](businesses.md) · [Data centers](data_centers.md) · [Industry](industry.md) · [Transport](transport.md) · **Calibration and testing** · [Model or correction](corrections.md)

This page covers how the model is fitted to EIA sales, how outages are handled, and what metered load it is tested against. The scores are in the [white paper](../WHITEPAPER.md#6-accuracy-in-2023-and-2024).

## Calibration to EIA sales

`calibrate.py` corrects the level of end uses in each state. An end use keeps its hourly shape, except for industry's [season](industry.md#how-a-profile-is-built). Monthly EIA-861M sales are fitted with a few multipliers for each state:

| Sector | Multipliers | Held fixed |
|---|---|---|
| Residential | Heating; cooling; everything else | Cars |
| Commercial | Heating; cooling; everything else | Data centers, cars |
| Industrial | One | |
| Rail | Not calibrated | |

- Fans, ventilation, water heating and refrigeration are in "everything else", although they respond to temperature.
- Sales are first put on the model's basis: rooftop solar and energy lost to outages are added back. Months in which outages cost more than 1% of sales are left out.
- Bills are read through the month, so a quarter of each month's sales is treated as the previous month's use. Of 0, a quarter and a half, a quarter fits best in both years.
- Heating and cooling multipliers are pulled toward 1, which is ResStock's and ComStock's own energy. The multiplier for everything else is pulled toward the sector's overall factor, less strongly. All are held between 0.4 and 2.5 (0.05 and 10 for industry). The strength of the pull was chosen on 2022.

**Tests use multipliers fitted on 2022,** applied to 2023 and 2024. **Projections use multipliers fitted on 2023.** Median multipliers are in the [homes](homes.md#how-a-profile-is-built), [businesses](businesses.md#how-a-profile-is-built)
and [industry](industry.md#how-a-profile-is-built) documents. White paper section 5.1 shows how stable they are.

Hourly load is not used in this step. It set the six national shape settings and California's exception, on 2022 ([list](../METHODS.md#fitted-settings)).

**The simulated cooling level holds.** `cooling_check.py` tests it with data that did not set it: how metered load changes between hot and mild days of the same month. With cooling as simulated, the model's response is 0.97 times the metered one in 2022 and 0.98 times in 2023. After calibration to sales
it is 1.04 and 1.06 times. With cooling at AEO's level it was about 0.67. White paper section 6.3 has the details.

## Outages

Metered load drops when storms cut customers off, so matching it would teach the model that storms reduce demand. ORNL's EAGLE-I county records give the share of each state's customers without power.

- An hour is masked when more than 2% of a state's customers are out, plus 6 hours on each side. Load shedding in Winter Storm Elliott (December 2022, Southeast) is added by hand.
- A region's hour is masked when the masked states together have 5% or more of its load (`benchmark.affected`). States weigh by their sales inside the region, so every model is scored on the same hours.
- Masked hours are never used to score hourly load or to fit the hourly correction.
- The hourly correction applies the same rule to a wider set of state-hours, described next, so it leaves out every masked hour and many more.
- Before comparing with EIA sales, energy that customers without power would have used is added back.
- The model's own output has no outages in it: it is what would have been used.

## Hourly correction

After calibration, `correct.py` corrects today's loads hour by hour. For each region it learns the ratio of metered to modeled load:

```math
\rho_{r,t} = \frac{M_{r,t}\,k_r + S_{r,t} + O_{r,t} - F_{r,t}}{B_{r,t}} \approx \hat\rho_r\,(T_t,\;q_t,\;\bar T_{6,t},\;\bar T_{24,t},\;\text{hour},\;\text{day type},\;\text{month})
```

$M$ is metered load less line losses, $k$ scales it to the model's energy, $S$ is rooftop solar, $O$ is load lost to small outages, $F$ is vehicles and data centers, and $B$ is all other modeled load. $T$ is temperature, $q$ humidity and $\bar T_h$ temperature smoothed with a half-life of $h$ hours. $\hat\rho$ is a set of 150 boosted regression trees, fitted by region. A state takes the ratios of the regions that serve it, and is then scaled so that its energy over all fitted years together does not change. A single year's can.

**It must not learn that storms reduce demand.** It leaves out a region's hour when states with 5% or more of its load, together, meet any of these conditions (`outages.unfit`):

| Condition | Why |
|---|---|
| is masked for scoring (above) | Load is 2% to 14% short with more than 2% of customers out |
| has more than 0.5% of customers out | Load is already about 1% short with 1% to 2% out |
| is within 24 hours before or 72 hours after an hour with more than 2% out | Evacuation and closures come first; load is still 1% short 6 to 12 hours after |
| had an operator emergency (`outages.APPEALS`) | Appeals and paid reductions lower load with few customers out: 23 to 25 December 2022 in 28 states and DC, California's Flex Alerts of 2022, and days on ERCOT's list |

- That is 4% of state-hours, against 1% for scoring. The scores in ordinary hours are the same with and without it.
- Without the screen, load in Winter Storm Elliott would be 2 to 4 points lower in Tennessee, Kentucky, North Carolina and Pennsylvania ([table](../WHITEPAPER.md#52-outages)).
- Wind speed is not an input, because it would mark storms. It adds no accuracy.

**It must not absorb rooftop solar errors.** Solar is added back to metered load, sunshine is not an input, and an hour counts for half when solar is 20% of load.

**In planning years it applies only to what exists today.** For a load with energy $E_{2023}$ now and $E_y$ in the planning year, the multiplier is $1 + \min(1, E_{2023}/E_y)(\hat\rho - 1)$. This is worked out for each output column from its energy over all weather years, so columns get different multipliers. Vehicles and data centers are never corrected.

**Fitted years.** Tests use 2022 alone. Projections use 2022 to 2024. `project.py --uncorrected` leaves the correction out. White paper sections [6.1](../WHITEPAPER.md#61-hourly-load) and [6.6](../WHITEPAPER.md#66-extreme-weather) have the scores and the test on extreme weather.

## Metered load used for tests

Metered load is EIA-930 demand, except in Colorado and California, where it has faults.

**Colorado is scored against the hourly load its main utility files with FERC** (Form 714, `ferc714.py`). The EIA-930 demand of Public Service Company of Colorado (PSCO) has two faults:

- From 27 February to 6 March 2023 it is only the utility's net flow to neighbors.
- From June 2023 it gains 0.4 to 0.8 GW at midday, as its reported solar output more than doubles. The FERC load does not, nor does PSCO's own day-ahead forecast. The cause is not known.

The change of source took Colorado's 2023 correlation from 0.79 to 0.96, with no change to the model. The FERC hours are late by one hour in winter and two in summer, measured against EIA-930, and are corrected. January to July 2022 is left out:
both sources then hold about 0.7 GW that is not in the sales EIA assigns to PSCO.

**California is scored against California ISO's own load** (`caiso.py`). Its EIA-930 demand also has two faults:

- From mid-May 2022 to at least the end of 2023 it is stamped an hour late. Record peaks and the October 2023 eclipse show up an hour after California ISO reported them.
- It counts batteries charging as demand, about 2 GW at midday in 2023.

The change of source took California's 2023 correlation from 0.84 to 0.90, with no change to the model. The rest of the gap was the model's: daytime load was too low because commercial schedules were [flattened](businesses.md#equipment) as in other states.

**Frozen readings are dropped everywhere.** `eia930.stuck` removes runs of six hours or more that stay within 0.1% of one value. The longest are SPP's from 15 to 22 March 2024 and Public Service Electric and Gas's from 9 to 18 May 2023. Rockland Electric in New Jersey reads 148 MW in every hour
it reports, so that value also fills its gaps.

**One day is dropped by hand.** Rhode Island's reading jumps by 0.6 GW at midnight on 15 July 2024 and drops back at the next midnight, while the other zones of New England do not change (`eia930.FAULTS`).

## Peak measures

`benchmark.py` reports peaks in four ways, because one number hides a lot. All use the 100 hours of highest metered load, or the year's highest hour. The [white paper](../WHITEPAPER.md#61-hourly-load) has the results.

| Column | Meaning |
|---|---|
| `top100_scaled_%` | Error of the average over the 100 hours, after scaling the model to the metered annual energy. The headline measure |
| `top100_%` | The same without scaling, so errors in annual energy count |
| `top100_hourly_%` | Average absolute error of the 100 hours, one by one, without scaling. Errors cannot cancel |
| `peak_%` | Error of the highest hour of the year, without scaling |
| `top100_shared` | How many of the 100 hours are also among the model's own 100 highest |

## Matching regions to meters

- A region's share of a state is taken by sector and for solar separately (`eia930.shares`), because an area's mix can be far from its state's. EER's totals get the same shares, using this model's sector mix.
- The model is before rooftop solar and metered load is after it, so solar is subtracted for the comparison only: EIA's monthly generation shaped by ERA5 sunshine.
- ISO New England counts much small solar as supply, not as lower load. `benchmark.solar_seen` uses its own count of capacity behind the meter: 0.25 to 0.3 times EIA's in Rhode Island, 0.6 in Maine and about 3 in Vermont.
- `benchmark.winter_solar` lowers New England's solar from December to March to follow metered solar plants. EIA's estimate for small solar is too high then, probably because of snow.

These steps apply to both models and never touch the model's output.

## EER's clock

The time stamps of EER's weather years 2016 to 2023 run an hour later than the data record says, so comparisons move them an hour earlier. Weather years 2007 to 2013 are off by different amounts in different states and are left as published
(`compare_reeds.py clock`). This is inferred from the data; the publishers have not confirmed it. White paper section 6.1 has the evidence.

## What was tried and dropped

- **Starting heating and cooling from AEO2025's national totals.** Calibration mostly undid it ([details](corrections.md#why-heating-and-cooling-start-from-the-simulations)).
- **Billing data centers as industrial in Iowa and Nebraska,** to explain Iowa's low commercial multipliers. It changed no regional score by a useful amount.
- **Cooling that levels off in extreme heat,** as heating does in extreme cold, made both 2022 and 2023 worse.
- **Rooftop solar shifted later** would fit California and New England better, but the model's solar is already centered within 8 minutes of solar noon.
- **Wind speed and 72-hour smoothed temperature in the hourly correction** added no accuracy.

## Limits

- **Only regional totals are tested.** No end use has been checked against submetered data, so errors in two end uses could offset each other.
- **2023 and 2024 are not untouched.** Errors in both years were examined during development, and the inputs of the hourly correction were chosen with both in view, though it was fitted on 2022. White paper section 5.3 explains what the tests do and do not show.
