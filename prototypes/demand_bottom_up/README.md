# Bottom-up hourly electricity demand by state

## Goal

**Give PowerGenome hourly electricity demand for each of the 48 contiguous states, from 2025 to 2050, that shows what people would use in any weather and lets you change the assumptions behind it.**

In practice, that means:

- **Built from end uses.** Heating, cooling, vehicles, data centers and industry are modeled separately, so their growth changes the shape of demand as well as the total.
- **Driven by weather.** Each planning year is run on the same 17 historical weather years (2007 to 2023), so demand can be paired with wind and solar for the same hours.
- **All demand, served or not.** Load lost to storms and load shedding is included, because a planning model has to be able to meet it. The hourly correction does not learn from known events of this kind.
- **Before rooftop solar.** PowerGenome treats rooftop solar as a separate resource.
- **Easy to change.** Vehicles, heat pumps, home upgrades, data centers and efficiency are [editable tables](#planning-years-and-scenarios), by state.
- **Tested.** Years that were not used for fitting are compared with metered load and with the EER profiles that ReEDS uses.

It does not forecast climate change, prices or demand response.

**Status:** a prototype covering the 48 contiguous states and DC. Nothing here feeds the PowerGenome data release yet.

## Documents

| Read | For |
|---|---|
| [White paper](WHITEPAPER.md) | The full account for an outside reader: method, tests, projections to 2050 with ranges, and limits. Public data only |
| [Methods overview](METHODS.md) | How hourly profiles are built, and which end uses depend on temperature |
| Sector documents | [Homes](docs/homes.md) · [Businesses](docs/businesses.md) · [Data centers](docs/data_centers.md) · [Industry](docs/industry.md) · [Transport](docs/transport.md) |
| Shared methods | [Weather response](docs/weather_response.md) · [Calibration and testing](docs/calibration.md) · [Model or correction](docs/corrections.md) |

**On this page:** [Goal](#goal) · [Results](#results) · [How EER does it](#how-eer-does-it-and-what-this-model-uses-instead) · [Run it](#run-it) · [Planning years and scenarios](#planning-years-and-scenarios) · [Sources](#sources)

## Results

**2023 check.** The model was fitted on 2022 and scored on 2023 in 26 regions, with outage
hours left out. Errors are medians across regions, except the top 100 hours: a mean
absolute error after removing the annual energy difference.

| 2023 against metered load | Hourly correlation | Shape error | Top 100 hours |
|---|---|---|---|
| This model, uncalibrated | 0.940 | 6.9% | 8.8% |
| This model, calibrated to state sales | 0.960 | 4.8% | 3.7% |
| This model, with the hourly correction | 0.984 | 3.4% | 1.2% |
| EER profiles from ReEDS, clock corrected | 0.987 | 3.2% | 1.7% |
| EER profiles from ReEDS, as published | 0.957 | 5.5% | 1.8% |

**The two are now about equally close to 2023 load:** each has the lower shape error in about half of the regions (this model in 12 of 26). EER's profiles appear to be fitted to 2023's own metered load, storm outages included. This model was fitted on 2022.
The [hourly correction](docs/calibration.md#hourly-correction) learns from metered load, but never from storms, load shedding or conservation appeals.
EER's hours are stamped late, so comparisons move most of them an hour earlier ([details](docs/calibration.md#eers-clock)).

**2024 check.** No setting was fitted to 2024. The median correlation is 0.985, the shape error 3.8% and the top 100 hour miss 1.6%.
Without scaling to the year's energy, peaks miss by more: 3.5% on average over the top 100 hours in 2023 and 3.6% in 2024 ([all measures](WHITEPAPER.md#61-hourly-load)).
The swing of the average national day is 1% too large in 2023 and 3% too large in 2024.

**2025 test.** The finished model was frozen and scored once on 2025, under [rules set beforehand](docs/test_2025.md). The hourly shape held up: correlation 0.988, shape error 3.4%, top 100 hour miss 1.5%.
Energy did not: national sales are 3.0% low, mostly businesses and Texas industry, and the AEO2025 projection for 2025 is 2.0% low. Repeating 2024's sales would have been closer by state.
Since then, projections start industry in Texas and New Mexico from 2025 sales ([why](docs/industry.md#texas-and-new-mexico-start-from-2025-sales)).

**Model or correction?** Heating and cooling keep the energy that ResStock and ComStock simulate, changed nationally by −4% to +15% to match sales. The fitted parts matter more for hourly shape. [This page](docs/corrections.md) measures each step.

**State sales.** In 2023 the mean error against EIA is 1.4% a year and 3.0% a month.

**What is left.** Montana is the one region that the correction makes worse in 2023. New Mexico, Vermont and the rest of New England keep seasonal errors of 2% to 7%. The white paper [lists them](WHITEPAPER.md#64-errors-that-remain).

Colorado and California are scored against other load data, because their EIA-930 demand has faults. [Calibration and testing](docs/calibration.md#metered-load-used-for-tests) has the evidence, the treatment of outages and the test of the cooling level.

**2025 to 2050 against the EER profiles published for ReEDS.** 48 states and DC, at the meter, before rooftop
solar, averages over 15 weather years. EER's Maryland includes DC, so this model's DC is counted there. This model's rows use AEO2025's data center growth (`aeo_data_centers`),
not the model's reference, which has a data center forecast that is not in this repository:

| | 2025 TWh | 2050 TWh | 2050 summer peak GW | 2050 winter peak GW |
|---|---|---|---|---|
| This model, AEO2025 throughout | 4,093 | 6,015 | 999 | 836 |
| This model, EER Current Policy stock | 4,112 | 7,015 | 1,119 | 1,080 |
| EER baseline | 4,056 | 5,501 | 904 | 797 |
| EER IRA low (ReEDS default) | 4,094 | 6,451 | 1,004 | 992 |
| EER 100% by 2050 | 4,097 | 8,037 | 1,202 | 1,244 |

Similar totals hide different end uses. In 2050 this model has 455 TWh more transport, 370 TWh more
industry and 330 TWh less data center load than the EER baseline. The
[full report](https://claude.ai/artifact/Vd7jYxMxqfq7CczQDrz4HB) covers daily shapes, states and limits.
It is private until its owner shares it.

![Modeled and metered load in the weeks of the 2023 winter and summer peaks](figures/peak_weeks.png)

![A Maine storm: metered load falls, modeled demand does not](figures/storm_maine.png)

## How EER does it, and what this model uses instead

Evolved Energy Research (EER) multiplies annual energy for each subsector by an 8,760-hour shape, sums
the shapes, and reconciles the sum to observed system load. The table is from the
[ADP 2024 documentation](https://media.evolved.energy/downloads/wix/294abc_32a1866a60e14ef7936e8ff514eb0333.pdf) (Table 17) and the
[Sup3rLoad paper](https://www.nature.com/articles/s41597-026-08915-4), which has the most detail.

| Load | EER | This model |
|---|---|---|
| Annual energy | EnergyPATHWAYS stock model, AEO and other inputs | AEO2025 Reference, 2024 values moved to the target year with EIA degree days and customer counts |
| Home and commercial heating, cooling | Neural networks trained on ResStock and ComStock county simulations | Regressions on every state's ResStock 2025 R1 and ComStock 2025 R3 results, run on hourly ERA5 weather |
| Home appliances, water heating | NEEA metering study (RBSA) | ResStock |
| Commercial lighting, ventilation, refrigeration, other | EPRI Load Shape Library 5.0 | ComStock; for refrigeration, only its response to temperature |
| Industry, agriculture | California load research data, EPRI shapes | dsgrid 2012 profiles by industry; state split from dsgrid and 2023 employment (QCEW) |
| Light-duty EVs | NREL EVI-Pro Lite charging at seven temperatures; 38% away from home (Sup3rLoad) | NREL TEMPO charging profiles, 2023 registrations (AFDC), temperature penalty on energy per mile |
| Medium and heavy vehicles | LBNL HEVI-LOAD, by day of week and hour | Planning years only: AEO energy by weight class; depot charging from NREL fleet telematics, weekends and on-road charging from highway truck counts, with the EV temperature penalty |
| Data centers | PUE falls to 1.15 by 2035 | EPRI state loads scaled to LBNL's 176 TWh; growth placed by county with DOE's list of projects under construction and planned; hourly PUE from dry-bulb and wet-bulb temperature, falling as efficient sites are added |
| Match to state sales | EIA State Energy Data System, annual | EIA-861M by month and sector |
| Match to hourly load | Neural network of system load on weather by ReEDS zone, 2016 to 2023 without 2020 and 2021; corrects only the base-year part of each load. No treatment of outages is described | Boosted trees by region, 2022 to 2024, on the same principle; events that hold demand down are left out. Before it, six national shape settings and one for California, fitted to 2022 |

## Run it

```bash
uv run python fetch_inputs.py       # EIA, EAGLE-I, AFDC, QCEW, TEMPO, dsgrid, truck depots, data center counties (about 4 GB)
uv run --with s3fs python fetch_weather.py --end 2025-01   # ERA5 by state from the NSF NCAR mirror
uv run python caiso.py 2022 2023 2024    # California ISO's own load, 5-minute files (about 10 MB)
uv run python fetch_buildings.py    # ResStock and ComStock state files (about 15 GB streamed)
uv run python outages.py 2022 2023 2024
uv run python build.py 2022 2023 2024    # data/load
uv run python calibrate.py --fit 2022 --apply 2022 2023 2024   # data/load_calibrated/fit_2022, for the tests
uv run python correct.py --fit 2022 --factors 2022 --apply 2023 2024   # data/load_corrected/fit_2022, for the tests
uv run python correct_check.py      # the correction in storms and in extreme weather
uv run python benchmark.py 2023 --load load
uv run python benchmark.py 2023 --load load_calibrated
uv run python benchmark.py 2023 --load load_corrected    # and 2024
uv run python compare_reeds.py history   # EER profiles against 2023 load
uv run python cooling_check.py           # cooling against hot and mild days, 2022 and 2023
uv run python corrections.py 2023        # model against correction, layer by layer; also 2024
uv run python data_center_check.py       # data center cooling against measured sites
uv run --with matplotlib python plots.py
uv run --with matplotlib python shape_check.py 2023 2024   # shape against EIA-930
```

Then make the [projections](#scenarios). These read their output, and stop if it was made from other inputs than the current ones:

```bash
uv run python compare_reeds.py clock                       # how late EER's hours are
uv run python compare_reeds.py future aeo_data_centers     # and each other scenario
uv run --with matplotlib python method_figures.py          # numbers and figures in METHODS.md and docs/
uv run --with matplotlib python shape_future.py            # shape from 2025 to 2050; also high_heat_pumps+aeo_data_centers and eer_current_policy+aeo_data_centers
uv run --with matplotlib python paper_tables.py            # tables and figures in WHITEPAPER.md
uv run --with matplotlib python sensitivity.py             # 2050 ranges
uv run --with matplotlib python sensitivity.py combined    # adding effects up against full runs, about 5 minutes
```

The 2025 test needs a year more of weather:

```bash
uv run --with s3fs python fetch_weather.py --start 2025-01 --end 2026-01 --append
uv run python caiso.py 2025
uv run python outages.py 2025
uv run python build.py 2025
uv run python holdout.py 2025
```

Projections use weather from 2007 to 2023; 2024 is a test year, and one of the three years behind their hourly correction. `fetch_weather.py` took 19 minutes for 13 months and matched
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
| `outages.py` | Outage shares, the mask for scoring, and the wider screen for the hourly correction |
| `ferc714.py` | Load that Colorado's main utility filed with FERC, which replaces its EIA-930 demand |
| `caiso.py` | California ISO's own load and battery output, which replace its EIA-930 demand |
| `eia930.py`, `benchmark.py` | Observed load for regions that match whole states; scores |
| `calibrate.py` | Heating, cooling and base multipliers from monthly sales |
| `correct.py`, `correct_check.py` | Hourly correction learned from metered load outside events; its tests |
| `corrections.py` | How much of heating, cooling and accuracy comes from simulations and how much from each correction |
| `data_center_check.py` | Data center cooling formula against Google's campuses and NREL's facility |
| `cooling_check.py` | Tests the cooling level against day-to-day changes in metered load |
| `scenario.py`, `project.py` | Editable assumptions; planning years on all weather years |
| `adp_stock.py` | Scenario tables from EER's ADP 2024 stock |
| `fetch_home_efficiency.py` | What insulation and heat pump water heaters save by state, from ResStock |
| `fetch_heating_stock.py` | Homes and heating electricity by system and state, from ResStock |
| `method_figures.py` | Which end uses respond to temperature, measured; figures for METHODS.md and docs/ |
| `fetch_weather.py` | Hourly ERA5 at population-weighted points (`inputs/weather_points.csv`) |
| `shape_check.py`, `shape_future.py` | Load shape against EIA-930; how and why the shape changes from 2025 to 2050 |
| `paper_tables.py`, `sensitivity.py` | Tables and figures of WHITEPAPER.md; how 2050 totals move with the assumptions |
| `holdout.py` | The single test of the frozen model on 2025 |
| `compare_reeds.py`, `plots.py` | EER profiles published for ReEDS, 2023 and 2025 to 2050; figures |

## Planning years and scenarios

`project.py` runs the calibrated model for 2025, 2030, ..., 2050 on weather years 2007 to 2023. End uses
grow as in AEO2025 Reference, and states follow AEO's growth for their Census division. AEO assumes
warming; its own degree days are divided out, so the only weather is the historical weather.

### Data centers in the reference

These follow a forecast of IT capacity by state in 2030, not AEO, which has far less
growth. `siting_case.py` reads the forecast from a workbook and writes `inputs/local_data_centers.csv`. 2025 is the
capacity DOE lists as operating in February 2026, at 50% average use. With that, 2025 demand is close to EIA's 2025 sales
plus rooftop solar. Later years use 70% for full sites and less where many are new, because [new sites take years to fill
up](docs/data_centers.md#from-capacity-to-energy). Git ignores
that file because the forecast is not public, so a fresh clone cannot run the reference. It can run any scenario
with its own data centers: `aeo_data_centers` keeps AEO2025's, and names joined with `+` combine scenarios, such as
`high_heat_pumps+aeo_data_centers`.

### Scenarios

Every stock and efficiency assumption can be changed in a table:

```bash
uv run python fetch_buildings.py --upgrade 4 --sectors res   # heat pump simulations, about 7 GB
uv run python fetch_buildings.py --upgrade 55 --sectors com  # the same for businesses, 17 GB
uv run python fetch_buildings.py --upgrade 16 --sectors res  # insulated homes, 16 GB
uv run python fetch_buildings.py --upgrade 9 --sectors res   # heat pump water heaters, 16 GB
uv run python calibrate.py --fit 2023                        # multipliers used for projections
uv run python correct.py --fit 2022 2023 2024 --factors 2023  # hourly correction used for projections
uv run python project.py --scenario aeo_data_centers         # data/projections/aeo_data_centers
uv run python project.py --scenario aeo_data_centers --uncorrected
uv run python project.py --scenario high_heat_pumps+aeo_data_centers
uv run python project.py --scenario insulated_homes+aeo_data_centers
uv run python project.py --scenario eer_current_policy+aeo_data_centers
uv run python project.py                                     # the reference; needs a data center forecast, see above
uv run python scenario.py my_case      # writes scenarios/my_case/*.csv filled with reference values
uv run python project.py --scenario my_case                  # data/projections/my_case
```

Keep only the rows you change. For example, this takes Ohio from today's 6% of homes with heat pumps to 60% in 2050, and makes heat pumps in every state 25% more efficient than AEO's by 2050 (`heating.csv`):

| planning_year | state | heat_pump_share | from_resistance | heat_pump_efficiency |
|---|---|---|---|---|
| 2025 | US | | | 1 |
| 2050 | US | | | 1.25 |
| 2025 | OH | 0.0612 | | |
| 2050 | OH | 0.6 | | |

- **Give a start and an end.** The first and last rows extend to the ends of the period, so a share given only for 2050 applies to every year.
- **Use a state's own rows for a ramp,** because today's share differs by state. The table that `scenario.py` writes has each one. A state's rows for a column replace the US rows, so the state needs its own end row too.
- `scenarios/high_heat_pumps` does this for all states.

| Table | What it sets | Details |
|---|---|---|
| `heating.csv` | Share of homes heated by heat pumps, what they replace, efficiency. The share changes both energy and shape | [Homes](docs/homes.md#2025-to-2050) |
| `home_upgrades.csv` | Share of homes with full insulation, and of electric water heaters that are heat pumps. Both change energy and shape | [Homes](docs/homes.md#building-stock-and-efficiency) |
| `commercial_heating.csv` | Electricity of heat pumps and of resistance heat added in businesses, TWh by state | [Businesses](docs/businesses.md#2025-to-2050) |
| `data_centers.csv` | Capacity, utilization, evaporative share, cooling efficiency, share of efficient sites, by state or county | [Data centers](docs/data_centers.md#change-the-assumptions), with an example |
| `end_uses.csv` | Stock and efficiency for any other end use, by state or nationally | |
| `evs.csv` | Vehicles, kWh per vehicle | [Transport](docs/transport.md) |
| `trucks.csv` | Energy of six truck and bus types, and the share of long-haul energy charged on the road | [Transport](docs/transport.md#trucks-and-buses) |

### Included scenarios

Five scenarios are included. `aeo_data_centers` replaces the reference's data centers with AEO2025's. The results
below all include it. `example` shows the table formats. `high_heat_pumps` takes every state from
today's share to 60% of homes in 2050: the national winter peak rises from 836 to 897 GW in 2050, about a
third of the way to EER's IRA low case, and 14 states peak in winter instead of 7.

`insulated_homes` refits 60% of homes with full insulation by 2050, against 19% in the reference. It lowers 2050 energy by
102 TWh, the summer peak by 34 GW and the winter peak by 24 GW.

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

| | `aeo_data_centers` | `eer_current_policy+aeo_data_centers` | EER IRA low |
|---|---|---|---|
| Energy, TWh | 6,015 | 7,015 | 6,451 |
| Winter peak, GW | 836 | 1,080 | 992 |
| Summer peak, GW | 999 | 1,119 | 1,004 |
| States that peak in winter | 7 | 24 | 29 |
| Median state correlation with IRA low | 0.86 | 0.86 | |

Vehicle charging explains part of the difference in shape. In EER's newer data car charging is spread more evenly over the day and trucks charge mostly in the afternoon;
here both peak in the evening and overnight, when winter load is highest.

To set the reference's data centers, give `siting_case.py` a workbook with IT capacity by state in 2030 (its docstring
has the layout). Its lower case becomes the reference and its higher case `scenarios/local_data_centers_higher`, also
ignored by git:

```bash
uv run --with python-calamine python siting_case.py WORKBOOK.xlsx
```

`scenario.py` has the full rules. Misspelled states, end uses and columns stop with an error, and so do impossible values: an efficiency of zero, a utilization above 1, or rows for both a whole state and its counties.

## Assumptions to replace first

Each sector document lists its settings and limits, and [METHODS.md](METHODS.md#fitted-settings) has all of them in two tables. These matter most:

- **Cooling growth** is AEO's: 17% for homes and 19% for businesses from 2023 to 2050, on constant weather. With none, the 2050 summer peak would be 56 GW lower. EER's load responds to heat less than this model's by 2050: this model's
  response is 1.08 times EER IRA low's in 2025 and 1.22 times in 2050.
- **Vehicle charging is unmanaged,** and its [temperature effect](docs/transport.md#temperature) uses typical published values, not a fit.
- **Data center siting** follows [today's projects](docs/data_centers.md#2025-to-2050) through 2050. [Cooling](docs/data_centers.md#equations) is an engineering formula, and [how fast it improves](docs/data_centers.md#how-equipment-improves) after 2030 is assumed.
- **Industry by state** rests on 2012 data and employment, and its [season](docs/industry.md#how-a-profile-is-built) does not depend on weather.

## Sources

- EER method: [ADP 2024 technical documentation](https://media.evolved.energy/downloads/wix/294abc_32a1866a60e14ef7936e8ff514eb0333.pdf);
  [Sup3rLoad paper](https://www.nature.com/articles/s41597-026-08915-4) and [data](https://data.openei.org/submissions/8750); [Net-Zero America Annex A2](https://netzeroamerica.princeton.edu/img/NZA%20Annex%20A2%20-%20Technical%20appendix%20to%20EER%20report.pdf);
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
  [EPRI, Powering Intelligence 2026](https://esca.epri.com/products/3002034696/) (utilization and ramp-up);
  [LBNL, 2024 United States Data Center Energy Usage Report](https://eta-publications.lbl.gov/publications/2024-lbnl-data-center-energy-usage-report); its [2025 update](https://www.energy.gov/documents/united-states-data-center-energy-usage-report-2025-update);
  counties from [DOE's Speed to Power viewer, archived by Christopher Dunlap](https://github.com/ctdunlap32/data-center-flexibility-resource-adequacy) (MIT)
- Data center checks: [Google's PUE by campus](https://www.datacenters.google/efficiency); [ESIF data center PUE](https://data.nlr.gov/submissions/300), National Laboratory of the Rockies (CC BY)
- Outages: [EAGLE-I](https://doi.org/10.6084/m9.figshare.24237376)
