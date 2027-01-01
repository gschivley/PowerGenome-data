# How the hourly profiles are built

This is the overview. Each sector has its own document, which can be read alone.

| Document | Covers |
|---|---|
| [Homes](docs/homes.md) | Heating, cooling, water heating, fans, appliances, lighting, plug loads; a worked example |
| [Businesses](docs/businesses.md) | Heating, cooling, ventilation, refrigeration, lighting, equipment, water systems, street lighting |
| [Data centers](docs/data_centers.md) | IT load, hourly cooling, siting by state and county |
| [Industry](docs/industry.md) | 18 industries, including agriculture, mining and construction |
| [Transport](docs/transport.md) | Cars, trucks, buses and rail |
| [Weather response](docs/weather_response.md) | The method homes and businesses share, plus the weather data and calendar behind every sector |
| [Calibration and testing](docs/calibration.md) | EIA sales, outages, and the metered load used for tests |
| [Model or correction](docs/corrections.md) | How much of heating, cooling and data center load is modeled, and how much is fitted |

The [README](README.md) covers running the model and changing assumptions. The [white paper](WHITEPAPER.md) has accuracy, results to 2050 and uncertainty.

## The method in one equation

Every end use in every state is an annual energy times an hourly shape:

```text
load(state, end use, hour) = national energy × state share × hourly shape × calibration × growth to the planning year
                             AEO2025*          simulations,   weather or     EIA monthly   AEO2025 or a
                                               dsgrid, EVs    schedule       state sales   scenario table
```

\* Building heating and cooling keep the simulations' energy; AEO2025 sets only their growth.

The sum is then [corrected hour by hour](docs/calibration.md#hourly-correction) toward metered load, except for vehicles and data centers. The correction never learns from storms, load shedding or conservation appeals.

There are two kinds of shape:

- **Weather-driven.** Load is a function of that hour's weather. A new weather year gives a new profile. Ten end uses work this way today, and trucks and buses do in planning years.
- **Schedule-driven.** Load is an average by month, day type and clock hour. It repeats every year, apart from which dates are weekends and holidays.

In 2023, weather-driven end uses are 37% of energy, 56% of load in the 50 highest summer hours and 40% in the 50 highest winter hours.

The output is MW at the customer's meter, by hour beginning in UTC. It is **demand, not metered load**: it is before rooftop solar, excludes transmission and distribution losses, and has no storm outages in it.

![Average weekday in January and July by sector and end use](figures/method_daily_profiles.png)

*Average weekday in 2023, 48 states and DC, by local hour, before the hourly correction. Colored end uses respond to temperature; gray ones do not.*

## Which end uses depend on temperature

The last two columns are measured: `method_figures.py` reruns the calibrated 2023 model with every hour 1 °C warmer at the same relative humidity. End uses not in this table did not change at all. The hourly correction is not included: it multiplies all of a state's corrected loads alike, so with it even scheduled loads vary a little with the weather.

| End use | Responds to | How the response is set | 2023 TWh | Change in annual energy for +1 °C | Change in summer / winter peak hours, GW |
|---|---|---|---|---|---|
| [Home cooling](docs/homes.md) | Heat, humidity, sun | Fitted to ResStock | 433 | +15% | +20.5 / +0.9 |
| [Home heating](docs/homes.md) | Cold, wind, darkness | Fitted to ResStock | 234 | −11% | 0 / −6.6 |
| [Home fans and pumps](docs/homes.md) | Both sides | Fitted to ResStock | 31 | +7% | +0.8 / −0.2 |
| [Home water heating](docs/homes.md) | Both sides, mostly cold | Fitted to ResStock | 106 | −1% | 0 / −0.4 |
| [Business cooling](docs/businesses.md) | Heat, humidity, sun | Fitted to ComStock | 215 | +12% | +8.5 / +0.6 |
| [Business heating](docs/businesses.md) | Cold, wind, darkness | Fitted to ComStock | 66 | −10% | 0 / −1.9 |
| [Business ventilation](docs/businesses.md) | Both sides | Fitted to ComStock | 196 | +1% | +0.7 / −0.1 |
| [Business refrigeration](docs/businesses.md#refrigeration) | Heat, for supermarkets and walk-ins only | One national function per equipment type, fitted to ComStock | 101 | +1% | +0.1 / 0 |
| [Data center cooling](docs/data_centers.md) | Dry-bulb and wet-bulb temperature | Engineering formula | 52 | +2% | +0.2 / 0 |
| [Car charging](docs/transport.md#temperature) | Mean temperature of the last 24 hours | Published values | 13 | −1% | 0 / 0 |

Trucks and buses, which exist only in planning years, respond as cars do.

**These do not depend on temperature:**

| Sector | End uses |
|---|---|
| Homes | Refrigerators, freezers, dryers, washers, dishwashers, cooking, television, lighting, plug loads and other (which includes ceiling fans, pool and spa equipment, well pumps and mechanical ventilation) |
| Businesses | Lighting, equipment, water heating, municipal water systems, street lighting |
| Data centers | Computing (IT) load |
| Industry | All 18 industries, including agriculture and its irrigation |
| Transport | Rail |

Two consequences to remember:

- Some of these loads do vary by season, because their averages are taken by month: lighting is higher in winter, irrigation in summer. But a hot July has the same irrigation as a cool one.
- **Output columns mix the two kinds.** In the projection files, `residential_other` contains home fans and `commercial_other` contains refrigeration. Both respond to temperature slightly.

## 2025 to 2050

`project.py` runs the calibrated 2023 model on weather years 2007 to 2023, then grows each end use to the planning year. The hourly correction is applied to as much of each load as exists today.

| Load | Energy in planning years | Does the hourly shape change? |
|---|---|---|
| Buildings, except the rows below | AEO2025 growth by end use, which includes [new buildings, insulation and equipment efficiency](docs/homes.md#building-stock-and-efficiency) | No |
| [Home heating](docs/homes.md#2025-to-2050) | AEO2025, then adjusted to the scenario's heat pump share and efficiency | Yes. Homes that switch use the response of cold climate heat pumps |
| [Home cooling and water heating](docs/homes.md#building-stock-and-efficiency) | AEO2025, then adjusted to the scenario's insulation and heat pump water heaters | Yes. Insulated homes and heat pump water heaters each have their own response |
| [Business heating](docs/businesses.md#2025-to-2050) | AEO2025, plus electric heating added by a scenario (none in the reference) | Only with added heating |
| [Data centers](docs/data_centers.md#2025-to-2050) | IT capacity × utilization by state, from the reference's forecast or a scenario table | Cooling follows weather. It gets more efficient as new sites open and plant is replaced |
| [Industry](docs/industry.md#2025-to-2050), rail | AEO2025 growth | No |
| [Cars](docs/transport.md#2025-to-2050) | AEO2025 or a scenario table | No. State shares move from today's registrations toward household counts |
| [Trucks and buses](docs/transport.md#2025-to-2050) | AEO2025 or a scenario table, by type | The total shifts as the mix of types changes |

**Regional growth.** Homes, businesses and industry follow AEO's differences between Census divisions. States within a division grow alike, and each end use keeps AEO's national total. AEO's division sales for homes are net of rooftop solar, so solar is added back first.

**Weather stays historical.** AEO assumes warming. Its own degree days $DD$ are divided out of heating and cooling, and no other warming is added:

```math
g_y = \frac{E^{\text{AEO}}_{y}}{E^{\text{AEO}}_{2024}}\cdot\frac{DD^{\text{AEO}}_{2024}}{DD^{\text{AEO}}_{y}}\cdot\frac{N_{2024}}{N_{2023}}
```

$g_y$ is growth from 2023 to year $y$, $E$ energy and $N$ customers.

**The total shape changes a lot,** because end uses grow at different rates. The [white paper](WHITEPAPER.md#72-how-the-load-shape-changes) measures how, and which loads cause it. With AEO2025's data centers, weather-driven columns go from 34% of energy in 2025 to 39% in
2050, mostly because vehicles are added. In the highest summer hours they are 55% and then 56%. (These shares leave out home fans and refrigeration, which are inside the "other" columns.)

## Fitted settings

These were fitted to 2022 hourly load outside outages:

| Setting | Value | Details |
|---|---|---|
| `shapes.HEATING_POWER` | 0.7 | [Heating levels off in extreme cold](docs/weather_response.md#three-corrections) |
| `shapes.COOLING_LAG` | 1.5 h homes, 0.5 h businesses | [Cooling lags the weather](docs/weather_response.md#three-corrections) |
| `build.DAY_SWING` | 0.85 | [Smaller daily swing](docs/weather_response.md#three-corrections) of most building loads other than cooling |
| `build.DAMPING` | 0.2 industry, 0.2 commercial equipment | [Industry](docs/industry.md#how-a-profile-is-built), [equipment](docs/businesses.md#equipment) |
| `build.STATE_DAMPING` | 1.0 for California's commercial equipment | [Equipment](docs/businesses.md#equipment) |

The first four rows are the six national settings. The [hourly correction](docs/calibration.md#hourly-correction) is fitted to 2022 hourly load for tests and to 2022 to 2024 for projections. Two other groups were fitted to other data: the [calibration multipliers](docs/calibration.md), to monthly EIA sales, and the [refrigeration responses](docs/businesses.md#refrigeration), to ComStock.

## Assumed settings

| Setting | Value | Basis |
|---|---|---|
| `refrigeration.SHARE` | 56% supermarkets, 12% walk-ins, 32% indoors | Navigant 2009, Table 3-1 |
| `refrigeration.LAG` | 6 h for supermarkets | Judgment |
| Hinge positions, neighbor weight, ridge, 15-hour rule | See [weather response](docs/weather_response.md#the-regressions) | Judgment |
| `ev.efficiency_penalty` | +30% at 0 °C, +10% at 32 °C | Typical published values |
| `ev.PHEV_SHARE` | 0.4 of a battery EV | Assumed |
| Data center cooling | 40% evaporative, PUE formulas | Engineering estimates near LBNL's averages: about 1.4 today, 1.14 for new efficient sites. The second is [checked against measured sites](docs/data_centers.md#check-against-measured-sites) |
| `data_centers.NEW_EFFICIENT` | 27% of new plant is efficient to 2030, 100% from 2040 | [Fitted to LBNL's 2030 average](docs/data_centers.md#how-equipment-improves), then assumed |
| `data_centers.LIFE` | 25 years to replace today's plant | Assumed |
| `data_centers.BUILT` | 90% of capacity under construction, 20% of planned | Assumed |
| `build.LED_FACTOR` | 0.6 of 2012 street lighting energy | Assumed |
| `trucks.EN_ROUTE_SHARE` | 0.5 | Published US studies |
| `project.LONG_HAUL_SHARE` | 0.45 of heavy truck energy | EER's Current Policy case in 2050 |

## Limits that apply everywhere

- **One weather series per state,** and one time zone. Large states with several climates, and states split by a time zone, are averaged.
- **Schedules are from 2012 (dsgrid) and 2018 (ResStock, ComStock).** Changes in work patterns since then are not in them.
- **Not modeled:** price response, managed or flexible charging, crypto mining as its own load, rooftop solar and home batteries.

Each sector document lists its own limits.
