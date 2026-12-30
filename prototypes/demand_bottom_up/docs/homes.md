# Homes

[Overview](../METHODS.md) · [Weather response](weather_response.md) · **Homes** · [Businesses](businesses.md) · [Data centers](data_centers.md) · [Industry](industry.md) · [Transport](transport.md) · [Calibration and testing](calibration.md)

Homes used 1,506 TWh in 2023 in the calibrated model, before rooftop solar. Heating, cooling, fans and water heating follow each hour's weather. Everything else follows a schedule. Cars charged at home are in
[Transport](transport.md).

![Average weekday in January and July for homes, by end use](../figures/homes_daily.png)

*Average weekday in 2023, 48 states and DC, by local hour. Colored end uses respond to temperature; gray ones do not.*

## End uses

| End use | 2023 TWh | Hourly shape | +1 °C changes annual energy by | +1 °C changes the summer / winter peak by, GW |
|---|---|---|---|---|
| Cooling | 416 | [Response](weather_response.md), hot side, lagged | +15% | +19.7 / +0.8 |
| Heating, including heat pump backup | 239 | Response, cold side, levelled off | −11% | 0 / −7.0 |
| Water heating | 109 | Response, both sides, mostly cold | −1% | 0 / −0.4 |
| Fans and pumps for heating and cooling | 32 | Response, both sides | +7% | +0.8 / −0.2 |
| Plug loads and other: computers, ceiling fans, mechanical ventilation, pools, spas, well pumps | 465 | Schedule | 0 | 0 |
| Refrigerators and freezers | 98 | Schedule | 0 | 0 |
| Dryers, washers, dishwashers, cooking | 77 | Schedule | 0 | 0 |
| Lighting | 42 | Schedule | 0 | 0 |
| Television | 29 | Schedule | 0 | 0 |

The last two columns are measured by running the calibrated 2023 model again with every hour 1 °C warmer (`method_figures.py`). Peaks are the 50 highest national hours.

![Daily load of four home end uses against daily mean temperature](../figures/homes_temperature.png)

*Daily load on 17 weather years, 2023 stock. Vertical scales differ. Virginia heats more with electricity than Minnesota, so its curve is steeper.*

## How a profile is built

1. **Shape.** ResStock's 2018 simulations give each state either a [weather response](weather_response.md) or, for scheduled uses, a mean by month × day type × clock hour. Both are run on the target year's weather and
   calendar. ResStock's EV charging is removed, because cars are modeled separately.
2. **Customers.** Each state is multiplied by its growth in residential customers since 2018 (EIA-861M).
3. **National energy.** Each end use gets one national factor, so that its total matches AEO2025. AEO starts in 2024, so its 2024 values are first moved to the target year with EIA customer
   counts and, for heating and cooling, degree days. State shares therefore come from ResStock and national totals from AEO.
4. **Daily swing.** Every use except cooling and fans keeps 85% of its [daily swing](weather_response.md#three-corrections).
5. **Calibration.** Three multipliers per state (heating, cooling, everything else) match [monthly EIA sales](calibration.md).

As an equation, for state $s$, end use $u$ and year $y$:

```math
L_{s,u,t} = r'_{s,u,t}\times \frac{N_{s,y}}{N_{s,2018}}\times A_u \times f_{s,u}
```

$r'$ is the shape after the daily swing correction, $N$ customers, $A_u$ the national factor for AEO2025 and $f_{s,u}$ the calibration multiplier.

**Calibration changes homes a lot.** The median state's multipliers:

| | Heating | Cooling | Everything else |
|---|---|---|---|
| Fitted on 2022, used for tests | 1.59 | 1.74 | 0.80 |
| Fitted on 2023, used for projections | 1.30 | 1.79 | 0.80 |

"Cooling" after calibration includes anything else that rises with heat, such as pool pumps.

## Worked example

Home cooling in Texas on August 17, 2023, 5 to 6 pm local time (22:00 UTC). The population-weighted temperature is 40.6 °C and the humidity ratio 11.1 g/kg.

| Step | MW |
|---|---|
| Response for 5 pm on a weekday, from ResStock's 2018 simulations | 33,954 |
| After the 1.5-hour lag | 31,146 |
| × 1.099, growth in residential customers since 2018 | |
| × 0.651, national factor to match AEO2025 | |
| × 1.456, calibration to 2022 Texas sales | **32,456** |

This matches the stored output. `method_figures.py` prints it.

## 2025 to 2050

Each end use grows as in AEO2025, with AEO's differences between Census divisions. With AEO2025's assumptions:

| TWh, average of 17 weather years | 2025 | 2050 | Hourly shape |
|---|---|---|---|
| Cooling | 407 | 478 | Unchanged |
| Heating | 260 | 243 | Changes as homes switch to heat pumps |
| Water heating | 109 | 53 | Unchanged |
| Other, including fans | 743 | 961 | Each use unchanged; the mix shifts |

**Heat pumps change the shape of heating.** Homes that switch use a second response, fitted to ResStock's homes with cold climate heat pumps, with the same levelling-off and daily swing correction:

```math
L^{\text{heat}}_{t} = K_y\,L_{t} + G_y\,\bar L\,\frac{H^{\text{hp}}_{t}}{\bar H^{\text{hp}}}
```

$L$ is heating grown as in AEO, and $H^{\text{hp}}$ the heat pump response. $K_y$ and $G_y$ are the energy of the remaining and the added equipment, relative to AEO2025's case, so they sum to 1 there. They come from
`inputs/heating_stock.csv`, which has each state's heating electricity today and for the same homes with a cold climate heat pump.

AEO2025 has few new heat pumps: from 14.5% of homes in 2024 to 17.0% in 2050. Each state starts from ResStock's share. States with fewer heat pumps gain more.

## Change the assumptions

| Table | What it sets |
|---|---|
| `heating.csv` | Share of homes with heat pumps, what they replace, efficiency |
| `end_uses.csv` | Stock and efficiency of any other home end use, by state or nationally |

The [README](../README.md#planning-years-and-scenarios) shows how. `high_heat_pumps` is a ready example with 60% of homes on heat pumps in 2050.

## Limits

- **All existing electric heat in a state has one shape.** Heat pumps and resistance heat are separated only for homes that switch.
- **Hybrid heat pumps count as full heat pumps,** which overstates load in extreme cold. EER's 2050 stock has them in about 6% of homes.
- **Water heating keeps today's shape,** although AEO2025 halves its energy by 2050. Colder inlet water in winter is captured only through temperature.
- **Calibration hits its limits in some states.** In the 2023 fit, home heating is at the maximum in Vermont and New Hampshire, and home cooling in seven states: Connecticut, Idaho, Maine, Montana,
  New Hampshire, Rhode Island and Wyoming.
- **Schedules are from 2018 simulations.** More working from home since then is not in them.
- **Not modeled:** home batteries, price response and managed loads. Rooftop solar is left out on purpose: PowerGenome has it as a separate resource.

## Code and sources

`shapes.py` (response), `stock.py` (AEO energy), `build.py` (assembly), `calibrate.py`, `project.py` and `scenario.py` (planning years), `fetch_heating_stock.py`. Data: ResStock 2025 R1, AEO2025, EIA-861M; links are in the
[README](../README.md#sources).
