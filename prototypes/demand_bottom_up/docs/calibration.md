# Calibration and testing

[Overview](../METHODS.md) · [Weather response](weather_response.md) · [Homes](homes.md) · [Businesses](businesses.md) · [Data centers](data_centers.md) · [Industry](industry.md) · [Transport](transport.md) · **Calibration and testing**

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
- Multipliers are pulled toward the sector's overall factor and held between 0.4 and 2.5 (0.05 and 10 for industry).

**Tests use multipliers fitted on 2022,** applied to 2023 and 2024. **Projections use multipliers fitted on 2023.** Median multipliers are in the [homes](homes.md#how-a-profile-is-built), [businesses](businesses.md#how-a-profile-is-built)
and [industry](industry.md#how-a-profile-is-built) documents. White paper section 5.1 shows how stable they are.

Hourly load is not used here. It set the six national shape settings and California's exception, on 2022 ([list](../METHODS.md#fitted-settings)).

**The calibrated cooling level is high, and holds.** Calibration raises cooling to 1.46 times AEO's. `cooling_check.py` tests this with data that did not set it: how metered load changes between hot and mild days of the same month. The model's response is
1.01 times the metered one in 2022 and 1.00 times in 2023; with cooling at AEO's level it would be 0.68 and 0.67. White paper section 6.3 has the details.

## Outages

Metered load drops when storms cut customers off, so matching it would teach the model that storms reduce demand. ORNL's EAGLE-I county records give the share of each state's customers without power.

- An hour is masked when more than 2% of a state's customers are out, plus 6 hours on each side. Load shedding in Winter Storm Elliott (December 2022, Southeast) is added by hand.
- Masked hours are never used for fitting or scoring hourly load. A region is masked when states with 5% or more of its load are.
- Before comparing with EIA sales, energy that customers without power would have used is added back.
- The model's own output has no outages in it: it is what would have been used.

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

- **Cooling that levels off in extreme heat,** as heating does in extreme cold, made both 2022 and 2023 worse.
- **Rooftop solar shifted later** would fit California and New England better, but the model's solar is already centered within 8 minutes of solar noon.
- **Fitting each region's daily shape** would shrink the errors that remain, but only by fitting the model to its own test.

## Limits

- **Only regional totals are tested.** No end use has been checked against submetered data, so errors in two end uses could offset each other.
- **2023 and 2024 are not untouched.** Errors in both years were examined during development. White paper section 5.3 explains what the tests do and do not show.
