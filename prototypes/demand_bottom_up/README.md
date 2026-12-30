# Bottom-up hourly electricity demand by state (first pass)

Hourly demand for the 48 contiguous states and DC, built from end uses, with weather responses for
heating, cooling, ventilation, water heating and refrigeration, EV charging and data center cooling.
Demand is before rooftop solar. It is a prototype: nothing here feeds the PowerGenome data release yet.

**[WHITEPAPER.md](WHITEPAPER.md) is the full account for an outside reader:** method, tests, projections to 2050 with ranges, and limits. It uses public
data only.

**[METHODS.md](METHODS.md) explains how the hourly profiles are built for each sector, and which end uses depend on
temperature.**

## Results

**2023 check.** The calibrated model was fitted on 2022 and scored on 2023 in 26 regions, with outage
hours left out. Errors are medians across regions, except the top 100 hours: a mean
absolute error after removing the annual energy difference.

| 2023 against metered load | Hourly correlation | Shape error | Top 100 hours |
|---|---|---|---|
| This model, uncalibrated | 0.906 | 8.0% | 14.4% |
| This model, calibrated | 0.960 | 4.9% | 3.2% |
| EER profiles from ReEDS, clock corrected | 0.987 | 3.2% | 1.6% |
| EER profiles from ReEDS, as published | 0.957 | 5.5% | 1.7% |

**EER's profiles are closer to 2023 load than this model,** with the higher correlation in 24 of 26 regions, but they appear to be fitted to 2023's own metered load, storm outages included. This model was fitted on 2022.
The time stamps of EER's weather years 2016 to 2023 run an hour later than the data record says, so comparisons here move them an hour earlier. Weather years 2007 to 2013 are off by
different amounts in different states and are left as published (`compare_reeds.py clock`). This is inferred from the data; the publishers have not confirmed it.
White paper section 6.1 has the evidence.

**2024 check.** No setting was fitted to 2024. The median correlation is 0.961, the shape error 5.5% and the top 100 hour miss 3.9%.
The average day matches national EIA-930 load with a correlation of 0.99. Its swing is right in 2023 and 6% too large in 2024; it was 8% and 14% too large before
`build.DAY_SWING` cut the daily swing of building loads other than cooling to 85%, a value fitted on 2022. Swings in New England and Florida are now too small. White paper sections 6.5
and 7.2 cover the shape today and how it changes to 2050.

In 2023, against EIA state sales, the mean error is 1.5% a year and 3.1% a month. The weakest regions are Vermont
(correlation 0.87), Michigan and Wisconsin (0.93) and New Mexico (0.93).

Metered load is EIA-930 demand, except in Colorado and California, where it has faults.

**Colorado is scored against the hourly load its main utility files with FERC** (Form 714). The EIA-930 demand of Public
Service Company of Colorado (PSCO) is only its net flow to neighbors from 27 February to 6 March 2023. From June 2023 it also
gains 0.4 to 0.8 GW at midday, as its reported solar output more than doubles; the FERC load does not, nor does PSCO's own
day-ahead forecast. The cause of that second fault is not known. The change of source took Colorado's 2023 correlation from 0.79
to 0.96, with no change to the model. The FERC hours are late by one hour in winter
and two in summer, measured against EIA-930 (`ferc714.py`). January to July 2022 is left out: both sources then hold about 0.7 GW
that is not in the sales EIA assigns to PSCO.

**California is scored against California ISO's own load**, not its EIA-930 demand, which has two faults in these years.
From mid-May 2022 to at least the end of 2023 it is stamped an hour late: record peaks and the October 2023 eclipse
show up an hour after California ISO reported them. It also counts batteries charging as demand, about 2 GW at midday in 2023.
Changing the source took California's 2023 correlation from 0.84 to 0.90 with no change to the model. The rest of the gap was
the model's: daytime load was too low because commercial schedules were flattened as in other states
(`build.STATE_DAMPING`). Keeping them, a choice made on 2022, gives 0.94 in 2023. California still runs 3% below metered energy.

**What is left, region by region.** Except where a year is given, they appear in both 2022 and 2023. None has been tuned away:

| Region | Correlation | What is left | Likely cause |
|---|---|---|---|
| Vermont | 0.87 | 5% to 9% low from December to February, 13% to 15% high in May | Not known; perhaps small hydro that lowers metered load in spring |
| Michigan and Wisconsin | 0.93 | 4% to 6% low from midnight to 4 am | Perhaps pumping at the Ludington storage plant, but daily hydro output does not confirm it |
| New Mexico | 0.93 | 11% below metered energy; high on summer evenings, low on winter nights | Perhaps differences within the state: one weather series and one cooling stock serve both PNM and the hotter south |
| Maine, New Hampshire, Rhode Island, Massachusetts | 0.93 to 0.95 | 1% to 12% low on summer mornings; 4% to 8% low in July 2023 | Not known |
| California | 0.93 | 6% to 8% high from 5 to 9 pm, up to 11% low in the morning | Not known; it does not follow time-of-use hours, and solar timing is right |
| Montana | 0.94 | 2% to 7% low in July and August | Not known |
| All others | 0.95 or more | | |

One other change was tried and dropped. Rooftop solar shifted later would fit California and New England better, but the model's solar is
already centered within 8 minutes of solar noon.

**Cooling level.** Calibration to EIA sales raises cooling to 1.46 times AEO's. `cooling_check.py` tests that
with data that did not set it: how metered load changes between hot and mild days of the same month. National
averages over regions, outage days left out:

| Response of load to heat, model / metered | 2022 | 2023 |
|---|---|---|
| Cooling at AEO's level | 0.68 | 0.67 |
| Calibrated (used) | 1.01 | 1.00 |
| EER profiles from ReEDS | 1.00 | 1.00 |

So the calibrated level stands, and EER's profiles hold about the same cooling even though its annual tables list less.
"Cooling" here includes anything else that rises with heat. Arizona is too sensitive (1.30 and 1.19) and
Massachusetts and Utah, Idaho and Wyoming not enough (0.79 to 0.87). Making cooling level off in extreme heat, as heating does
in extreme cold, made both years worse.

**Refrigeration in businesses** now responds to outdoor temperature only where heat is released outdoors (`refrigeration.py`). That leaves the
scores about the same, because it is under 3% of load, but moves it between states: in 2023 California has 8.0 TWh instead of 2.6 and Indiana 1.4 instead of 2.9.

**2025 to 2050 against the EER profiles published for ReEDS.** 48 states, at the meter, before rooftop
solar, averages over 15 weather years. This model's rows use AEO2025's data center growth (`aeo_data_centers`),
not the model's reference, which has a data center forecast that is not in this repository:

| | 2025 TWh | 2050 TWh | 2050 summer peak GW | 2050 winter peak GW |
|---|---|---|---|---|
| This model, AEO2025 throughout | 4,055 | 5,991 | 1,004 | 816 |
| This model, EER Current Policy stock | 4,074 | 6,991 | 1,126 | 1,056 |
| EER baseline | 4,056 | 5,501 | 904 | 797 |
| EER IRA low (ReEDS default) | 4,094 | 6,451 | 1,004 | 992 |
| EER 100% by 2050 | 4,097 | 8,037 | 1,202 | 1,244 |

Similar totals hide different end uses. In 2050 this model has 468 TWh more transport, 336 TWh more
industry and 326 TWh less data center load than the EER baseline. The
[full report](https://claude.ai/artifact/Vd7jYxMxqfq7CczQDrz4HB) covers daily shapes, states and limits.
It is private until its owner shares it.

![Modeled and metered load in the weeks of the 2023 winter and summer peaks](figures/peak_weeks.png)

![A Maine storm: metered load falls, modeled demand does not](figures/storm_maine.png)

## How EER does it, and what this model uses instead

Evolved Energy Research (EER) multiplies annual energy for each subsector by an 8,760-hour shape, sums
the shapes, and reconciles the sum to observed system load. The table is from Annex A2 of Net-Zero
America (Table 20 and the text around it), the fullest public description. EER's later slides mention
ResStock and ComStock; I found no public document with the current details.

| Load | EER (Annex A2) | This model |
|---|---|---|
| Annual energy | EnergyPATHWAYS stock model, AEO and other inputs | AEO2025 Reference, 2024 values moved to the target year with EIA degree days and customer counts |
| Home and commercial heating, cooling | Regressions on NREL building simulations in selected cities, run on county degree days | Regressions on every state's ResStock 2025 R1 and ComStock 2025 R3 results, run on hourly ERA5 weather |
| Home appliances, water heating | NEEA metering study (RBSA) | ResStock |
| Commercial lighting, ventilation, refrigeration, other | EPRI Load Shape Library 5.0 | ComStock; for refrigeration, only its response to temperature |
| Industry, agriculture | California load research data, EPRI shapes | dsgrid 2012 profiles by industry; state split from dsgrid and 2023 employment (QCEW) |
| Light-duty EVs | 2016/17 National Household Travel Survey | NREL TEMPO charging profiles, 2023 registrations (AFDC), temperature penalty on energy per mile |
| Medium and heavy vehicles | Flat | Planning years only: AEO energy by weight class; depot charging from NREL fleet telematics, weekends and on-road charging from highway truck counts, with the EV temperature penalty |
| Data centers | Siting from a facility database; in EER's 2024 results cooling is the same share of IT load in every state | EPRI state loads scaled to LBNL's 176 TWh; growth placed by county with DOE's list of projects under construction and planned; hourly PUE from dry-bulb and wet-bulb temperature |
| Reconciliation | To FERC 714 system load | Optional: monthly EIA state sales, fitted on 2022 and tested on 2023, plus five national shape settings and one for California, fitted to 2022 hourly load |

## Outages

Metered load drops when storms cut customers off, so matching it would teach the model that storms
reduce demand. ORNL's EAGLE-I county records give the share of each state's customers without power.

- An hour is masked when more than 2% of a state's customers are out, plus 6 hours on each side. Load
  shedding in Winter Storm Elliott (December 2022, Southeast) is added by hand.
- Masked hours are never scored. A region is masked when states with 5% or more of its load are.
- Before comparing with EIA sales, energy that customers without power would have used is added back,
  and months where that exceeds 1% of a sector's sales are left out of the calibration.
- A region's share of a state is taken by sector and for solar separately (`eia930.shares`), because an area's mix can
  be far from its state's. EER's totals get the same shares, using this model's sector mix.
- ISO-NE counts much small solar as supply, not as lower load. `benchmark.solar_seen` uses its own count of capacity behind
  the meter: 0.25 to 0.3 times EIA's in Rhode Island, 0.6 in Maine and about 3 in Vermont. `benchmark.winter_solar` also
  lowers New England's solar from December to March to follow metered solar plants. EIA's estimate for small solar is too
  high then, probably because of snow. Both apply to both models and never touch the model's output.
- The model's own output has no outages in it: it is what would have been used.

## Run it

```bash
uv run python fetch_inputs.py       # EIA, EAGLE-I, AFDC, QCEW, TEMPO, dsgrid, truck depots, data center counties (about 4 GB)
uv run --with s3fs python fetch_weather.py --end 2025-01   # ERA5 by state from the NSF NCAR mirror
uv run python caiso.py 2022 2023 2024    # California ISO's own load, 5-minute files (about 10 MB)
uv run python fetch_buildings.py    # ResStock and ComStock state files (about 15 GB streamed)
uv run python outages.py
uv run python build.py 2022 2023    # data/load
uv run python calibrate.py --fit 2022 --apply 2022 2023   # data/load_calibrated
uv run python benchmark.py 2023 --load load
uv run python benchmark.py 2023 --load load_calibrated
uv run --with matplotlib python plots.py
uv run --with matplotlib python method_figures.py   # numbers and figures in METHODS.md; needs project.py output
uv run python compare_reeds.py history   # EER profiles against 2023 load
uv run python compare_reeds.py clock     # how late EER's hours are; needs project.py output
uv run python cooling_check.py           # cooling against hot and mild days, 2022 and 2023
uv run python compare_reeds.py future    # needs project.py output, below
uv run python outages.py 2024 && uv run python build.py 2024 && uv run python calibrate.py --fit 2022 --apply 2024   # the 2024 test
uv run --with matplotlib python shape_check.py 2023 2024   # shape against EIA-930
uv run --with matplotlib python shape_future.py     # shape from 2025 to 2050; needs project.py output
uv run --with matplotlib python paper_tables.py     # tables and figures in WHITEPAPER.md
uv run --with matplotlib python sensitivity.py      # 2050 ranges; needs aeo_data_centers and high_heat_pumps+aeo_data_centers
```

Projections use weather from 2007 to 2023; 2024 is only a test year. `fetch_weather.py` took 19 minutes for 13 months and matched
the existing files where they overlap. The full 218 months would take several hours. It resumes if interrupted.

| File | Purpose |
|---|---|
| `stock.py` | National energy by end use; industry mapping |
| `shapes.py` | Weather response of building end uses; run it for the 2012 holdout test |
| `dsgrid.py` | Industrial, water system, street lighting and rail profiles |
| `refrigeration.py` | Commercial refrigeration: supermarkets and walk-ins follow outdoor temperature, equipment indoors does not |
| `ev.py`, `trucks.py`, `data_centers.py` | Car charging; truck and bus charging by type; IT load and cooling |
| `truck_counts.py` | Weekend and hourly truck traffic from New York's vehicle class counts (results are in `inputs/`) |
| `siting_case.py` | The reference's data centers from a workbook of 2030 capacity by state; AEO2025's from public data |
| `build.py` | Puts the parts together, one file per state and year |
| `outages.py` | Outage shares and the mask |
| `ferc714.py` | Load that Colorado's main utility filed with FERC, which replaces its EIA-930 demand |
| `caiso.py` | California ISO's own load and battery output, which replace its EIA-930 demand |
| `eia930.py`, `benchmark.py` | Observed load for regions that match whole states; scores |
| `calibrate.py` | Heating, cooling and base multipliers from monthly sales |
| `cooling_check.py` | Tests the cooling level against day-to-day changes in metered load |
| `scenario.py`, `project.py` | Editable assumptions; planning years on all weather years |
| `adp_stock.py` | Scenario tables from EER's ADP 2024 stock |
| `fetch_heating_stock.py` | Homes and heating electricity by system and state, from ResStock |
| `method_figures.py` | Which end uses respond to temperature, measured; figures for METHODS.md |
| `fetch_weather.py` | Hourly ERA5 at population-weighted points (`inputs/weather_points.csv`) |
| `shape_check.py`, `shape_future.py` | Load shape against EIA-930; how and why the shape changes from 2025 to 2050 |
| `paper_tables.py`, `sensitivity.py` | Tables and figures of WHITEPAPER.md; how 2050 totals move with the assumptions |
| `compare_reeds.py`, `plots.py` | EER profiles published for ReEDS, 2023 and 2025 to 2050; figures |

## Planning years and scenarios

`project.py` runs the calibrated model for 2025, 2030, ..., 2050 on weather years 2007 to 2023. End uses
grow as in AEO2025 Reference, and states follow AEO's growth for their Census division. AEO assumes
warming; its own degree days are divided out, so the only weather is the historical weather.

**Data centers in the reference** follow a forecast of IT capacity by state in 2030, not AEO, which has far less
growth. `siting_case.py` reads the forecast from a workbook and writes `inputs/local_data_centers.csv`. 2025 is the
capacity DOE lists as operating in February 2026, at 50% average use. With that, 2025 demand is close to EIA's 2025 sales
plus rooftop solar; at the forecast's 70% it would be about 100 TWh too high. Git ignores
that file because the forecast is not public, so a fresh clone cannot run the reference. It can run any scenario
with its own data centers: `aeo_data_centers` keeps AEO2025's, and names joined with `+` combine scenarios, such as
`high_heat_pumps+aeo_data_centers`.

Every stock and efficiency assumption can be changed in a table:

```bash
uv run python fetch_buildings.py --upgrade 4 --sectors res   # heat pump simulations, about 7 GB
uv run python fetch_buildings.py --upgrade 55 --sectors com  # the same for businesses, 17 GB
uv run python calibrate.py --fit 2023 --apply 2023           # multipliers used for projections
uv run python project.py --scenario aeo_data_centers         # data/projections/aeo_data_centers
uv run python project.py                                     # the reference; needs a data center forecast, below
uv run python scenario.py my_case      # writes scenarios/my_case/*.csv filled with reference values
uv run python project.py --scenario my_case                  # data/projections/my_case
```

Keep only the rows you change. For example, this puts Virginia's data centers in two counties, with
Loudoun's fleet moving off evaporative cooling between 2030 and 2050 (`data_centers.csv`). The
capacities are illustrative, and well below the reference case for Virginia:

| planning_year | state | county | capacity_mw | utilization | evaporative_share | cooling_efficiency |
|---|---|---|---|---|---|---|
| 2025 | VA | 51107 | 4000 | 0.5 | 0.4 | 1 |
| 2030 | VA | 51107 | 7000 | 0.5 | 0.4 | 1 |
| 2050 | VA | 51107 | 12000 | 0.5 | 0 | 1.2 |
| 2025 | VA | 51153 | 1000 | 0.5 | 0.4 | 1 |

And this takes every state to 60% heat pumps by 2050, 25% more efficient than AEO's (`heating.csv`):

| planning_year | state | heat_pump_share | from_resistance | heat_pump_efficiency |
|---|---|---|---|---|
| 2025 | US | | | 1 |
| 2050 | US | 0.6 | | 1.25 |

(A share given only for 2050 applies to every year, so add a 2025 row with today's share for a ramp;
the exported table has each state's.)

- `data_centers.csv`: capacity, utilization, evaporative share, cooling efficiency, by state or county.
  A state total is split among counties: today's load by operating capacity, growth by the projects under
  construction and planned. `{state}_{year}_data_centers_by_county.parquet` has the hourly load of each county;
  cooling still follows the state's weather.
- `heating.csv`: share of homes heated by heat pumps, what they replace, efficiency. The share changes
  both energy and shape: `inputs/heating_stock.csv` has each state's electricity use for today's
  systems and for the same homes with a cold climate heat pump.
- `commercial_heating.csv`: electricity of heat pumps and of resistance heat added in businesses, TWh by state.
- `end_uses.csv`: stock and efficiency for any other end use, by state or nationally.
- `evs.csv`: vehicles, kWh per vehicle.
- `trucks.csv`: energy of six truck and bus types, and the share of long-haul energy charged on the road.

Four scenarios are included. `aeo_data_centers` replaces the reference's data centers with AEO2025's. The results
below all include it. `example` shows the table formats. `high_heat_pumps` takes every state from
today's share to 60% of homes in 2050: the national winter peak rises from 816 to 872 GW in 2050, about a
third of the way to EER's IRA low case, and 14 states peak in winter instead of 6.

`eer_current_policy` uses the stock EER published for its 2024 Annual Decarbonization Perspective. EER
published none with the ReEDS profiles; this is its closest scenario to IRA low, not the same one.
`adp_stock.py` builds the tables from EER's workbook (after a run of `aeo_data_centers`):

```bash
uv run --with python-calamine python adp_stock.py ADP2024_detailed_output_data.xlsx
uv run python project.py --scenario eer_current_policy+aeo_data_centers
uv run python compare_reeds.py future eer_current_policy+aeo_data_centers
```

It takes home heat pumps, water heaters and cars from EER's stock, and energy per car, truck and bus energy and
added commercial heating from EER's energy. Industry and cooling stay at AEO, and here data centers too. In 2050:

| | `aeo_data_centers` | `eer_current_policy+aeo_data_centers` | The same, trucks flat | EER IRA low |
|---|---|---|---|---|
| Energy, TWh | 5,991 | 6,991 | 6,991 | 6,451 |
| Winter peak, GW | 816 | 1,056 | 995 | 992 |
| Summer peak, GW | 1,004 | 1,126 | 1,106 | 1,004 |
| States that peak in winter | 6 | 16 | 14 | 29 |
| Median state correlation with IRA low | 0.84 | 0.85 | 0.90 | |

EER keeps trucks flat, so its profiles match better without truck profiles. That does not make flat charging
right: fleets park, and so charge, in the evening and overnight, when winter load is highest.

To set the reference's data centers, give `siting_case.py` a workbook with IT capacity by state in 2030 (its docstring
has the layout). Its lower case becomes the reference and its higher case `scenarios/local_data_centers_higher`, also
ignored by git:

```bash
uv run --with python-calamine python siting_case.py WORKBOOK.xlsx
```

`scenario.py` has the full rules. Misspelled states, end uses and columns stop with an error.

## Assumptions to replace

- **Six national shape settings** were fitted to 2022 hourly load outside outages: `HEATING_POWER`
  (heating levels off in extreme cold), `COOLING_LAG` (metered
  cooling trails the simulations, with a half-life of 1.5 hours for homes and 0.5 for businesses) `DAY_SWING` (building loads other than cooling keep 85% of their daily swing) and the two `DAMPING` values (industrial and commercial equipment
  schedules are pulled toward their monthly mean).
- **Data center cooling mix.** 40% of IT load evaporative or water cooled, 60% air cooled, the same
  everywhere, unless `data_centers.csv` says otherwise. PUE parameters are engineering estimates set to give LBNL's
  national average of about 1.4.
- **Cooling growth** is AEO's: 17% for homes and 19% for businesses from 2023 to 2050, on constant weather. With none, the
  2050 summer peak would be 55 GW lower. EER's load responds to heat less than this model's by 2050: this model's
  response is 1.08 times EER IRA low's in 2025 and 1.24 times in 2050.
- **EV temperature penalty.** Typical published values (+30% at 0 C, +10% at 32 C), not a fit.
- **Industry by month** follows the last five years of EIA industrial sales in each state, which adds
  irrigation (Idaho's July is 1.6 times its average month). It is not weather dependent.
- **Industry by state.** dsgrid is 2012 and employment is a weak guide to electricity use.
- **Street lighting** uses 60% of dsgrid's 2012 energy, for LED conversions.
- **Crypto mining** is not a separate load.
- **Commercial heat pumps** are only in scenarios that add them (`commercial_heating.csv`). Their shape is
  ComStock's variable speed package. Standard heat pumps (package 57) give the same 2050 winter peak within
  0.1 GW. The simulations replaced an estimate that was too high in extreme cold.
- **Hybrid heat pumps** count as full heat pumps, which overstates load in extreme cold. EER's 2050 stock has
  them in about 6% of homes and 14% of commercial heating.
- **Truck charging** assumes vehicles charge evenly while parked at their depot. Plugging in at full power on
  arrival would raise the early evening further. Half of long-haul energy is charged on the road, following
  highway truck traffic; anything from none to all of it moves the 2050 winter peak of `eer_current_policy` by
  about 10 GW. All trucks get the cars' temperature penalty.
- **Trucks on weekends** follow highway counts, which are far above NREL's fleets (0.2 to 0.3 of a weekday). In New York
  single-unit trucks run at 0.52 of a weekday on Saturdays and 0.35 on Sundays, combination trucks at 0.44 and 0.38.
  Counts around Washington, DC give 0.36 and 0.42 to 0.45 for the whole weekend, and Oregon's highways 0.57 for combinations.
  No count separates commercial vans from private pickups, so vans follow single-unit trucks. Weekend activity 30%
  higher or lower moves the 2050 winter peak of `eer_current_policy` by about 7 GW.
- **Data center siting.** In `aeo_data_centers` the national total is AEO's, and growth after 2023 is placed by 90% of the capacity under
  construction and 20% of the capacity planned in February 2026 in DOE's Speed to Power data, and that pattern is held
  to 2050. Compared with fixed 2023 shares it moves 67 TWh to Texas in 2050 and takes 38 TWh from Virginia. It does
  not bring states closer to EER, whose profiles have more load in Virginia and California. The reference takes
  state totals from its forecast and uses the same projects only to split states among counties.
- **Rooftop solar** is not in any output: PowerGenome models it as a separate resource. EIA sales and
  metered load are net of it, so calibration and scoring use EIA monthly generation shaped by ERA5
  sunshine to put both on the same basis.

## Sources

- EER method: [Net-Zero America Annex A2](https://netzeroamerica.princeton.edu/img/NZA%20Annex%20A2%20-%20Technical%20appendix%20to%20EER%20report.pdf);
  [EnergyPATHWAYS code](https://github.com/energyPATHWAYS/EnergyPATHWAYS);
  [EER load shapes shared by UCS](https://github.com/ucsusa/eer_load_shapes)
- EER stock: Annual Decarbonization Perspective 2024, detailed output data workbook, Evolved Energy Research
- Annual energy: [AEO2025](https://www.eia.gov/outlooks/aeo/);
  [EIA-861M](https://www.eia.gov/electricity/data/eia861m/); [EIA-861](https://www.eia.gov/electricity/data/eia861/)
- Hourly load: [EIA-930](https://www.eia.gov/electricity/gridmonitor/); [California ISO daily files](https://www.caiso.com/todays-outlook);
  [its peak load history](https://www.caiso.com/documents/californiaisopeakloadhistory.pdf) and
  [eclipse report](https://www.caiso.com/documents/performance-of-isos-system-during-october-14-2023-eclipse.pdf), used to check the clock
- New England's solar behind the meter: ISO-NE's [2023](https://www.iso-ne.com/static-assets/documents/2023/04/2023_pv_forecast_final.pdf) and
  [2024](https://www.iso-ne.com/static-assets/documents/100010/2024_pv_forecast_final_updated.pdf) PV forecasts
- Colorado's hourly load: FERC Form 714, from Catalyst Cooperative's [PUDL](https://docs.catalyst.coop/pudl/) (CC BY 4.0)
- Buildings: [ResStock and ComStock](https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=nrel-pds-building-stock%2F)
- Refrigeration: [Navigant for DOE, 2009](https://www1.eere.energy.gov/buildings/pdfs/commercial_refrigeration_equipment_research_opportunities.pdf), Table 3-1;
  [CBECS 2018, Table E5](https://www.eia.gov/consumption/commercial/data/2018/ce/pdf/e5.pdf), a check on the total;
  [QCEW](https://www.bls.gov/cew/) employment
- Industry profiles: [dsgrid EFS data](https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=dsgrid-2018-efs%2F)
- Trucks and buses: [NREL depot operations and load curves](https://data.openei.org/submissions/8280) (CC BY 4.0);
  [New York State DOT continuous vehicle classification counts](https://dot.ny.gov/divisions/engineering/technical-services/data/traffic-data);
  [Oregon weigh-in-motion counts](https://rosap.ntl.bts.gov/view/dot/56275), Table 7.10;
  [Washington, DC area classification counts](https://www.arcgis.com/home/item.html?id=9b961906bb9246a59202fc0f55a6c3b6);
  national hourly truck traffic (a check), Table 2.4.7 in [Mississippi DOT's traffic load spectra report](https://rosap.ntl.bts.gov/view/dot/24151);
  on-road share of long-haul charging, [NRC Canada NR16-489-2023](https://publications.gc.ca/collections/collection_2025/cnrc-nrc/NR16-489-2023-eng.pdf)
- EVs: [AFDC registrations](https://afdc.energy.gov/vehicle-registration);
  [TEMPO on dsgrid](https://data.openei.org/s3_viewer?bucket=nrel-pds-dsgrid&prefix=tempo%2F)
- Data centers: [EPRI, Powering Intelligence](https://www.epri.com/research/products/3002028905);
  [LBNL, 2024 United States Data Center Energy Usage Report](https://eta-publications.lbl.gov/publications/2024-lbnl-data-center-energy-usage-report);
  counties from [DOE's Speed to Power viewer, archived by Christopher Dunlap](https://github.com/ctdunlap32/data-center-flexibility-resource-adequacy) (MIT)
- Outages: [EAGLE-I](https://doi.org/10.6084/m9.figshare.24237376)
