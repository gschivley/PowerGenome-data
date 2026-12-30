# Transport

[Overview](../METHODS.md) · [Weather response](weather_response.md) · [Homes](homes.md) · [Businesses](businesses.md) · [Data centers](data_centers.md) · [Industry](industry.md) · **Transport** · [Calibration and testing](calibration.md)

Transport is small today and the largest source of growth to 2050. Cars, trucks and buses use more energy per mile in cold and in very hot weather. Rail does not depend on temperature.

| TWh with AEO2025's assumptions | 2025 | 2035 | 2050 | Depends on temperature |
|---|---|---|---|---|
| Cars and other light-duty vehicles | 25 | 317 | 700 | Yes |
| Trucks and buses | 3 | 60 | 104 | Yes |
| Rail | 7 | 8 | 9 | No |

The 2023 benchmark has 13 TWh of car charging and 7 TWh of rail. Trucks and buses are left out of it, because their load is so small.

![Charging by local hour for cars, trucks and buses](../figures/method_charging.png)

*Charging before the temperature effect; 1 is the average weekday hour. Cars are the mean of the state profiles.*

## Cars

`ev.py` builds light-duty charging from three parts:

1. **Energy.** Registered vehicles (AFDC) × charging per vehicle implied by AEO2025. A plug-in hybrid counts as 0.4 of a battery EV.
2. **Hour and day.** NREL's TEMPO charging profiles for each state, averaged by clock hour for weekdays and weekends. Holidays count as weekends. TEMPO's own 2012 weather effect is averaged out. DC uses Maryland's.
3. **Temperature.** [Below](#temperature). It changes how much is charged, not when.

Charging is unmanaged: it does not respond to prices or the grid. When the model is compared with EIA sales, 80% of car charging counts as residential and the rest as commercial (`benchmark.EV_HOME`).

## Trucks and buses

`trucks.py` applies to planning years only.

| Type | Hours | Saturday and Sunday against a weekday |
|---|---|---|
| Vans and light trucks | While parked at the depot, from NREL fleet telematics | 0.52, 0.35, from New York truck counts |
| Medium trucks | Depot | 0.52, 0.35 |
| Regional tractors | Depot | 0.37, 0.31 |
| Long haul | Half at the depot; half on the road, following truck traffic on New York interstates by hour | 0.52, 0.48, from New York and Oregon counts |
| Transit buses | Depot | 0.98, 0.98, from NREL fleets |
| School buses | Depot | 0.46, 0.46, from NREL fleets |

- **Depot charging is spread evenly over the time each vehicle is parked.** Plugging in at full power on arrival would raise the early evening further.
- **Charging before noon belongs to the previous day's driving,** so early Saturday is still a weekday's charging and early Monday is a Sunday's.
- **Holidays count as Sundays.**

**Why highway counts set the weekends.** NREL's truck fleets drive only 0.2 to 0.3 of a weekday on weekends, far below the counts. In New York, single-unit trucks run at 0.52 of a weekday on Saturdays and 0.35 on Sundays, and
combination trucks at 0.44 and 0.38. Counts around Washington, DC give 0.36 and 0.42 to 0.45 for the whole weekend, and Oregon's highways 0.57 for combinations. No count separates commercial vans from private pickups, so vans follow
single-unit trucks.

## Rail

AEO2025 energy for commuter, intercity and transit rail, with dsgrid's state shares and its mean by month × day type × clock hour. It is not calibrated.

## Temperature

Energy per mile depends on the mean temperature of the last 24 hours. This covers cabin heating and cooling, the battery and air density. For a state's vehicles:

```math
L_{s,t} = \bar E_{s}\; p_{k}\; \frac{\varphi\!\left(\bar T^{24h}_{s,t}\right)}{\bar\varphi}
```

$\bar E_s$ is the vehicles' average load, $p_k$ the charging profile for clock hour and day type $k$, with a mean near 1 ([see Limits](#limits)), and $\bar T^{24h}$ the plain mean of the last 24 hours. $\varphi$ is energy per mile, in straight lines between these points and
constant beyond them:

| °C | −25 | −20 | −10 | 0 | 10 | 18 | 24 | 32 | 38 |
|---|---|---|---|---|---|---|---|---|---|
| $\varphi$ | 1.65 | 1.60 | 1.45 | 1.30 | 1.12 | 1.00 | 1.00 | 1.10 | 1.17 |

$\bar\varphi$ is the average of $\varphi$ over the national car fleet. It is one number for all states, so cold states use more per vehicle. Trucks and buses use the same $\varphi$ and $\bar\varphi$ as cars.

Across a whole year the effects of cold and heat nearly cancel: 1 °C warmer in every hour lowers car charging by 1%.

`ev.efficiency_penalty` has typical published values, not a fit. `test_model.py` checks the table against the code.

## 2025 to 2050

- **Cars.** AEO2025's stock grows from 7.7 million battery EV equivalents in 2025 to 134 million in 2050, and use per vehicle from 3,250 to 5,110 kWh a year. Within a Census division, state shares move from 2023 registrations toward household counts by 2050.
- **Trucks and buses.** AEO2025's energy by weight class. Heavy trucks are split 45% long haul and 55% regional (`project.LONG_HAUL_SHARE`), as in EER's Current Policy case in 2050. State shares follow cars.
- **Shape.** Each state's car profile is fixed. The truck and bus total shifts as the mix of types changes:

| TWh, average weather | 2025 | 2050 |
|---|---|---|
| Vans and light trucks | 0.6 | 55.2 |
| Medium trucks | 0.1 | 5.2 |
| Regional tractors | 0.4 | 16.4 |
| Long haul | 0.4 | 13.4 |
| Transit buses | 1.0 | 7.1 |
| School buses | 0.2 | 6.4 |

Vehicles move the national winter peak from morning to evening by 2035. The [white paper](../WHITEPAPER.md#72-how-the-load-shape-changes) measures this.

## Change the assumptions

| Table | What it sets |
|---|---|
| `evs.csv` | Vehicles, in battery EV equivalents, and kWh per vehicle |
| `trucks.csv` | Energy of the six truck and bus types, and the share of long-haul energy charged on the road |

The [README](../README.md#planning-years-and-scenarios) shows how.

## Limits

- **Car charging is about 2% above its input energy,** a known error in the code. `ev.tempo_profiles` averages a weekday and a day off equally, although weekdays are more common and have more charging. It adds 0.3 TWh in 2023
  and 16 TWh in 2050 (700 TWh instead of 684). Trucks and buses are not affected.
- **No managed charging, vehicle-to-grid supply or price response.** Spreading car charging evenly over the day would lower the 2050 summer peak by 14 GW and the winter peak by 21 GW.
- **Trucks have the cars' temperature effect,** and their weekends come from counts in two states.
- **On-road charging has no hourly data.** It follows traffic. Half of long-haul energy is assumed to be charged on the road; anything from none to all of it moves the 2050 winter peak of `eer_current_policy` by about 10 GW.
- **Weekend truck activity** 30% higher or lower moves the same peak by about 7 GW.
- **State shares follow today's registrations at first,** which favors early adopters.

## Code and sources

`ev.py`, `trucks.py`, `truck_counts.py` (weekend and hourly traffic), `dsgrid.py` (rail), `project.py`. Data: TEMPO, AFDC, NREL depot telematics, New York and Oregon traffic counts, AEO2025; links are in the [README](../README.md#sources).
