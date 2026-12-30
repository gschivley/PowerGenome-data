# How the hourly profiles are built

This document explains how each hour of demand is constructed, sector by sector, and which end uses depend on
temperature. [README.md](README.md) has the results, how to run the model and how to change assumptions.

**Contents:** [Summary](#summary) · [Which end uses depend on temperature](#which-end-uses-depend-on-temperature) ·
[Equations by sector](#equations-by-sector) ·
[Weather and calendar](#weather-and-calendar) · [The temperature response](#the-temperature-response-of-buildings) ·
[Homes](#homes) · [Businesses](#businesses) · [Data centers](#data-centers) · [Industry](#industry) ·
[Transport](#transport) · [Calibration](#calibration-to-eia-sales) · [2025 to 2050](#2025-to-2050) ·
[Worked example](#worked-example) · [Fitted and assumed settings](#fitted-and-assumed-settings) · [Limits](#limits)

## Summary

Every end use in every state is an annual energy times an hourly shape:

```text
load(state, end use, hour) = national energy × state share × hourly shape × calibration × growth to the planning year
                             AEO2025           simulations,   weather or     EIA monthly   AEO2025 or a
                                               dsgrid, EVs    schedule       state sales   scenario table
```

There are two kinds of shape:

- **Weather-driven.** Load is a function of that hour's temperature and other weather, with a separate function for
  each clock hour. A new weather year gives a new profile. Ten end uses work this way.
- **Schedule-driven.** Load is an average by month, day type and clock hour. It repeats every year, apart from which dates
  are weekends and holidays. All other end uses work this way.

In 2023, weather-driven end uses are 36% of energy, 55% of load in the 50 highest summer hours and 40% in the 50 highest
winter hours.

The output is MW at the customer's meter, by hour beginning in UTC. It is **demand, not metered load**: it is before
rooftop solar, excludes transmission and distribution losses, and has no storm outages in it.

![Average weekday in January and July by sector and end use](figures/method_daily_profiles.png)

*Average weekday in 2023, 48 states and DC, by local hour. Colored end uses respond to temperature; gray ones do not.*

## Which end uses depend on temperature

The last two columns are measured: `method_figures.py` reruns the calibrated 2023 model with every hour 1 °C warmer at the
same relative humidity. End uses not in this table did not change at all.

| End use | Responds to | How the response is set | 2023 TWh | Change in annual energy for +1 °C | Change in summer / winter peak hours, GW |
|---|---|---|---|---|---|
| Home cooling | Heat, humidity, sun | Fitted to ResStock | 416 | +15% | +19.7 / +0.8 |
| Home heating | Cold, wind, darkness | Fitted to ResStock | 239 | −11% | 0 / −7.0 |
| Home fans and pumps | Both sides | Fitted to ResStock | 32 | +7% | +0.8 / −0.2 |
| Home water heating | Both sides, mostly cold | Fitted to ResStock | 109 | −1% | 0 / −0.4 |
| Business cooling | Heat, humidity, sun | Fitted to ComStock | 186 | +12% | +7.4 / +0.5 |
| Business heating | Cold, wind, darkness | Fitted to ComStock | 57 | −10% | 0 / −1.7 |
| Business ventilation | Both sides | Fitted to ComStock | 205 | +1% | +0.7 / −0.1 |
| Business refrigeration | Heat, for supermarkets and walk-ins only | One national function per equipment type, fitted to ComStock | 105 | +1% | +0.1 / 0 |
| Data center cooling | Dry-bulb and wet-bulb temperature | Engineering formula | 52 | +2% | +0.2 / 0 |
| Car charging | Mean temperature of the last 24 hours | Published values | 13 | −1% | 0 / 0 |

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

- Some of these loads do vary by season, because their averages are taken by month: lighting is higher in winter, irrigation
  in summer. But a hot July has the same irrigation as a cool one.
- **Output columns mix the two kinds.** In the projection files, `residential_other` contains home fans and `commercial_other`
  contains refrigeration. Both respond to temperature slightly.

![Daily load against daily mean temperature for eight building end uses](figures/method_temperature_response.png)

*Daily load on 17 weather years, 2023 stock, as a share of each state's mean load without data centers and vehicles.
Vertical scales differ. Virginia heats more with electricity than Minnesota, so its curve is steeper.*

## Equations by sector

These are the equations the code uses. `test_model.py` recomputes them independently and checks that they match.

| Symbol | Meaning |
|---|---|
| $T,\ T_w$ | Dry-bulb and wet-bulb temperature in the hour, °C |
| $T^{(n)}$ | Temperature smoothed over past hours with a half-life of $n$ hours |
| $q,\ G,\ W$ | Humidity ratio (g/kg), solar radiation (W/m²), wind speed (m/s) |
| $[x]_+$ | $x$ if positive, otherwise 0 |
| $\mathrm{clip}(x,a,b)$ | $x$ held between $a$ and $b$ |
| $k$ | One of 48 cells: clock hour × weekday or day off |

```math
T^{(n)}_t = 2^{-1/n}\,T^{(n)}_{t-1} + \left(1-2^{-1/n}\right) T_t
```

### Homes and businesses: heating, cooling, fans, ventilation, home water heating

The cold side and hot side of the response, in MW, with coefficients $a, b \ge 0$ fitted separately for each state, end use and cell $k$:

```math
\begin{aligned}
\text{cold}_k ={}& \sum_{K \in \{18,13,8,2,-5,-12\}} a_{k,K}\,[K-T]_+
 + \sum_{K \in \{15,0\}} a^{(6)}_{k,K}\,[K-T^{(6)}]_+
 + \sum_{K \in \{16,2\}} a^{(24)}_{k,K}\,[K-T^{(24)}]_+ \\
 &+ \left(a^{W}_{k}\,W + a^{D}_{k}\,\frac{[800-G]_+}{800}\right)\frac{[15-T]_+}{10}
\end{aligned}
```

```math
\begin{aligned}
\text{hot}_k ={}& \sum_{K \in \{12,16,20,24,28,32\}} b_{k,K}\,[T-K]_+
 + \sum_{K \in \{18,26\}} b^{(6)}_{k,K}\,[T^{(6)}-K]_+
 + \sum_{K \in \{16,24\}} b^{(24)}_{k,K}\,[T^{(24)}-K]_+ \\
 &+ b^{q}_{k}\,[q-9]_+\,\mathbf{1}(T>16) + b^{G}_{k}\,\frac{G}{100}\cdot\frac{\mathrm{clip}(T-14,\,0,\,10)}{10}
\end{aligned}
```

| End use | Load before scaling, $r$ |
|---|---|
| Heating | $\gamma\left(\dfrac{c_k+\text{cold}_k}{\bar h}\right)^{0.7}$, where $\bar h$ is mean simulated heating in 2018 and $\gamma$ keeps 2018 energy: $\gamma = \sum h \big/ \sum (h/\bar h)^{0.7}$ |
| Cooling | $c_k+\text{hot}_k$, then smoothed with a half-life of 1.5 hours (homes) or 0.5 hours (businesses) |
| Home fans and pumps, home water heating, business ventilation | $c_k+\text{cold}_k+\text{hot}_k$ |
| All other uses | Mean for the month, day type and clock hour: no temperature term |

$c_k \ge 0$ is the load that does not depend on weather. The load of state $s$ in year $y$ is then

```math
L_{s,t} = r_{s,t}\times \frac{N_{s,y}}{N_{s,2018}}\times A_u \times f_{s,u}
```

with $N$ customers, $A_u$ the national factor that matches AEO2025, and $f_{s,u}$ the calibration multiplier for heating, cooling or everything else.
To see fitted coefficients, use `shapes.Response("res", "TX").coef["cooling"]`: one row per cell, columns in the order of `shapes.design`.

### Businesses: refrigeration

One national response for each kind of equipment, relative to load below 0 °C:

```math
\begin{aligned}
R_{\text{supermarket}} &= 1 + 0.0037\,[T^{(6)}]_+ + 0.0058\,[T^{(6)}-10]_+ + 0.0029\,[T^{(6)}-15]_+ \\
R_{\text{walk-in}} &= 1 + 0.0010\,[T]_+ + 0.0152\,[T-15]_+ + 0.0088\,[T-20]_+ \\
R_{\text{indoor}} &= 1
\end{aligned}
```

```math
L_{s,t} \propto 0.56\,e_{s}\,\frac{R_{\text{supermarket}}}{R_{\text{supermarket}}(15)}
 + 0.12\,d_{s}\,\frac{R_{\text{walk-in}}}{R_{\text{walk-in}}(15)} + 0.32\,n_{s}
```

where $e_s$, $d_s$ and $n_s$ are the state's shares of food store jobs, restaurant jobs and households.

### Data centers

For IT load $I$, evaporative share $v$ (0.4) and cooling efficiency $\eta$ (1 unless a scenario changes it):

```math
L = I\left[(1-v)\,\mathrm{PUE}_{\text{air}} + v\,\mathrm{PUE}_{\text{evap}}\right]
```

```math
\mathrm{PUE}_{\text{air}} = 1.24 + \frac{1}{\eta}\left(0.08 + 1.224\,\frac{0.5+0.5\,\mathrm{clip}\!\left(\frac{T-5}{15},0,1\right)}{\mathrm{clip}(7-0.12\,T,\ 2.2,\ 7)}\right)
```

```math
\mathrm{PUE}_{\text{evap}} = 1.14 + \frac{1}{\eta}\left(0.05 + 0.16\,\mathrm{clip}\!\left(\frac{T_w-8}{14},0,1.2\right)\right)
```

1.224 is the heat to remove per unit of IT load: IT itself, 60% of the power losses, and the fans.

### Cars, trucks and buses

```math
L_{s,t} = \bar E_{s}\; p_{k}\; \frac{\varphi\!\left(\bar T^{24h}_{s,t}\right)}{\bar\varphi}
```

$\bar E_s$ is the vehicles' average load, $p_k$ the charging profile with mean 1, and $\bar T^{24h}$ the plain mean of the last 24 hours. $\varphi$ is energy
per mile, in straight lines between these points and constant beyond them:

| °C | −25 | −20 | −10 | 0 | 10 | 18 | 24 | 32 | 38 |
|---|---|---|---|---|---|---|---|---|---|
| $\varphi$ | 1.65 | 1.60 | 1.45 | 1.30 | 1.12 | 1.00 | 1.00 | 1.10 | 1.17 |

$\bar\varphi$ is its average over the national car fleet, one number for all states.

### Industry and rail

No temperature term. With $D$ the dsgrid profile, $\bar D_m$ its mean in month $m$, and $S_{s,m}$ the state's average seasonal pattern in EIA sales:

```math
L_{s,t} \propto \left(0.2\,D_{s,t} + 0.8\,\bar D_{s,m}\right) S_{s,m}
```

(In the code $S$ replaces the month-to-month pattern left in $D$.) Rail is $D$ itself.

### Planning years

The temperature response stays the same except for home heating, which is split between today's equipment and added heat pumps:

```math
L^{\text{heat}}_{t} = K_y\,L_{t} + G_y\,\bar L\,\frac{H^{\text{hp}}_{t}}{\bar H^{\text{hp}}}
```

$H^{\text{hp}}$ is the same heating equation fitted to ResStock's homes with cold climate heat pumps. $K_y$ and $G_y$ are the energy of
remaining and added equipment. Growth in heating and cooling removes AEO's warming with its own degree days $DD$:

```math
g_y = \frac{E^{\text{AEO}}_{y}}{E^{\text{AEO}}_{2024}}\cdot\frac{DD^{\text{AEO}}_{2024}}{DD^{\text{AEO}}_{y}}\cdot\frac{N_{2024}}{N_{2023}}
```

## Weather and calendar

**Weather** (`common.weather`) is hourly ERA5 from December 2006 to January 2024. Each state has a few points placed by
clustering its counties by population, and the state's weather is their population-weighted mean. DC uses Maryland's. The variables are:

| Variable | Used for |
|---|---|
| Dry-bulb temperature | All weather-driven end uses |
| Humidity ratio, from dew point | Cooling, fans, ventilation, home water heating |
| Solar radiation, moved one hour earlier because ERA5 stamps the end of the hour | Sun and darkness terms |
| Wind speed | Heating side of the response |
| Wet-bulb temperature (Stull's formula) | Evaporative data center cooling |

**Calendar** (`common.calendar`). People follow the clock, so shapes are looked up by local time, including daylight saving.
Each state has one time zone, that of the larger part of its load. There are three day types: weekday, Saturday, and Sunday
or holiday. Major federal holidays and the day after Thanksgiving count as Sundays; Presidents, Columbus and Veterans days
count as weekdays. Weather-driven building end uses and cars have only two day types: weekday and day off. Refrigeration has none.

## The temperature response of buildings

This covers heating, cooling, fans, ventilation and home water heating (`shapes.py`). Refrigeration is simpler and has [its own section](#refrigeration).

**Training data.** NREL's ResStock 2025 R1 and ComStock 2025 R3 simulate each state's buildings on 2018 weather. The model
takes their hourly electricity by end use, summed over building types. California's businesses use ComStock 2024 R2, because
2025 R3 left out water heating there.

**One function per clock hour.** For each state and end use there are 48 separate regressions: 24 clock hours × weekday or day
off. That is how the schedule enters: 30 °C at 5 pm on a weekday and 30 °C at 5 am on a Sunday have different functions.
Each regression also uses the clock hours on either side, with a weight of 0.4, for more data and smoother profiles.

**Terms.** Load is a constant plus a weighted sum of these terms. A hinge at 20 °C is zero below 20 °C and rises by one per
degree above it, so several hinges make a curve out of straight pieces.

| Side | Terms |
|---|---|
| Cold | Hinges below 18, 13, 8, 2, −5 and −12 °C |
| | The same for temperature smoothed with a 6-hour half-life (below 15 and 0 °C) and a 24-hour half-life (below 16 and 2 °C), for heat stored in buildings |
| | Wind speed × degrees below 15 °C |
| | Darkness × degrees below 15 °C |
| Hot | Hinges above 12, 16, 20, 24, 28 and 32 °C |
| | Smoothed temperature: 6-hour (above 18 and 26 °C) and 24-hour (above 16 and 24 °C) |
| | Humidity ratio above 9 g/kg, when warmer than 16 °C |
| | Sunshine, phased in from 14 to 24 °C |

Heating gets the cold side only and cooling the hot side only. Fans, ventilation and home water heating get both.

**Rules that keep it sensible:**

- Weights cannot be negative, so colder weather never means less heating.
- A hinge is used only with at least 15 training hours past it. Without this, Florida's August 2023 cooling came out at three
  times its 2018 peak.
- Beyond the training weather the last slope continues in a straight line.
- A small ridge penalty keeps similar terms from taking extreme weights.

**Two corrections** follow, because simulated buildings differ from metered load in the same way in most regions. Both
were fitted to 2022 hourly load outside outages and tested on 2023:

1. *Heating levels off in extreme cold.* Heating is raised to the power 0.7 around its annual mean, then rescaled to keep its
   2018 energy. The simulations rise faster and faster as it gets colder; metered load does not.
2. *Cooling lags.* Cooling is smoothed over the preceding hours, with a half-life of 1.5 hours in homes and 0.5 in businesses.
   Without it, load was too high in late morning and too low from 9 pm to midnight.

The same levelling-off was tested for cooling and rejected, because it made both years worse.

**Holdout test.** ResStock and ComStock were also run on 2012 weather. Trained on 2018 and run on 2012 (`python shapes.py`),
without the two corrections:

| | Hourly correlation (MN, FL, NY) | Energy error |
|---|---|---|
| Home heating | 0.99, 0.96, 0.99 | −1%, +8%, 0% |
| Home cooling | 0.99, 0.99, 0.99 | −6%, 0%, 0% |
| Home water heating | 0.96, 0.93, 0.98 | +4%, −2%, +1% |
| Business heating | 0.99, 0.93, 0.99 | −11%, +9%, −5% |
| Business cooling | 0.99, 1.00, 0.99 | −7%, +3%, +8% |
| Business ventilation | 0.98, 0.99, 0.98 | +15%, +6%, +22% |

The commercial 2012 runs come from an earlier ComStock release (2025 R2), so part of the ventilation gap may be a changed building model.

## Homes

| End use | Annual energy | Hourly shape | Depends on temperature |
|---|---|---|---|
| Heating, including heat pump backup | AEO2025 | Response, cold side, levelled off | Yes |
| Cooling | AEO2025 | Response, hot side, lagged | Yes |
| Fans and pumps for heating and cooling | AEO2025 | Response, both sides | Yes |
| Water heating | AEO2025 | Response, both sides | Yes |
| Refrigerators, freezers, dryers, washers, dishwashers, cooking, television, lighting | AEO2025, each on its own | ResStock mean by month × day type × clock hour | No |
| Other: plug loads, computers, ceiling fans, mechanical ventilation, pools, spas, well pumps | AEO2025 "other" plus computers | ResStock mean by month × day type × clock hour | No |

How the pieces combine (`build.py`):

1. Run the ResStock response or schedule on the target year's weather and calendar.
2. Multiply each state by its growth in residential customers since 2018 (EIA-861M).
3. Multiply each end use by one national factor so that the total matches AEO2025. AEO starts in 2024, so its 2024 values
   are first moved to the target year with EIA customer counts and, for heating and cooling, degree days. State shares therefore
   come from ResStock and national totals from AEO.
4. Cut the [daily swing](#daily-swing) of every use except cooling and fans.
5. Calibrate to state sales ([below](#calibration-to-eia-sales)).

Water heating has no seasonal term of its own. Colder inlet water in winter is captured only through the 24-hour temperature.

ResStock's EV charging is removed, since cars are modeled separately.

## Businesses

| End use | Annual energy | Hourly shape | Depends on temperature |
|---|---|---|---|
| Heating | AEO2025 | Response, cold side, levelled off | Yes |
| Cooling, including heat rejection | AEO2025 | Response, hot side, lagged | Yes |
| Ventilation: fans, pumps, heat recovery | AEO2025 | Response, both sides | Yes |
| Refrigeration | AEO2025 | [National response](#refrigeration) for supermarkets and walk-ins; flat for equipment indoors | Partly |
| Lighting | AEO2025 | ComStock mean by month × day type × clock hour | No |
| Water heating | AEO2025 | ComStock mean by month × day type × clock hour | No |
| Equipment | AEO2025 computing, office, cooking and other, minus the three rows below | ComStock mean, damped | No |
| Municipal water systems | dsgrid 2012 | dsgrid mean by month × day type × clock hour | No |
| Street lighting | 60% of dsgrid 2012, for LED conversions | dsgrid mean by month × day type × clock hour | No |
| Data centers | EPRI and LBNL | [Next section](#data-centers) | Cooling only |

The steps are the same as for homes, with commercial customers.

**Damping.** ComStock's equipment also has to stand in for loads that run all night. Its swing around each month's mean is therefore cut to
20%, which was fitted to 2022 hourly load:

```text
damped load = 0.2 × scheduled load + 0.8 × mean of the month
```

California keeps its full schedule. Its metered daytime load needs it, in 2023 as well as in 2022, when the choice was made.

### Daily swing

`build.damp_day`. The simulations swing more within the day than metered load does. After calibration to 2022, regional swings were about 10% too large on average. Home heating, water heating,
appliances, lighting and plug loads, and business heating, ventilation, water heating and lighting, are therefore pulled toward their mean over the 24 hours around each hour:

```text
corrected load = 0.85 × load + 0.15 × mean of the 24 hours around it
```

Energy does not change. Nor does the response to temperature over a day or longer, but the response to a single hour's temperature is 15% smaller. Heat pumps added in planning years get the same
correction. Cooling already has its lag, and business equipment has its damping. Regional load cannot separate these uses, so the single value says nothing about any one of them.

### Refrigeration

`refrigeration.py`. Compressors work harder as it gets hotter where they release their heat, so what matters is whether that is outdoors:

| Equipment | Share of energy | Heat goes | State split | Rise per °C on days above 15 °C |
|---|---|---|---|---|
| Supermarket systems | 56% | Outdoors | Jobs in food stores | 1.1% |
| Walk-in coolers and freezers elsewhere | 12% | Outdoors | Jobs in restaurants | 1.9% |
| Reach-ins, vending machines, beverage coolers, ice machines, prep tables | 32% | Into the building | Households | 0 |

The shares are from Navigant's 2009 study for DOE. The two responses are fitted to ComStock's grocery stores and to its other buildings,
each as one function for all states. They follow daily load in the simulations with median correlations of 0.98 and 0.99. The 2012 runs have
walk-ins but no grocery stores. For those walk-ins the daily correlation is 0.99, and the rise is 1.9% per °C against 1.6% simulated.

ComStock sets only the response. Its hourly pattern and state totals are not used, for three reasons:

- Load falls sharply at midnight and noon in every state at once, as if all stores defrosted together. The 2012 runs do so at other hours.
- It simulates 30 TWh of AEO's 104, and its state samples are small. Grocery store refrigeration per household differs more than sixfold
  between the 10th and 90th percentile of states.
- California's file, from an older release, has no grocery stores at all.

Refrigeration therefore has no schedule by clock hour. Any drop at night, when doors stay shut, is missing.

## Data centers

`data_centers.py` splits load into two parts.

- **Computing (IT)** is flat: the same MW in every hour. It does not depend on temperature.
- **Cooling and power losses** are IT load × (PUE − 1), where PUE is facility power over IT power. It is calculated for every hour
  from two kinds of plant:

| | Air cooled (60% of IT load) | Evaporative (40%) |
|---|---|---|
| Driven by | Dry-bulb temperature | Wet-bulb temperature |
| Fixed power losses, per unit of IT | 0.24 | 0.14 |
| Fans | 0.08 | 0.05 |
| Compressors and chillers | Efficiency falls as it gets hotter: COP = 7.0 − 0.12 × °C, between 2.2 and 7. Half the sites have economizers, which need no compressor below 5 °C and full mechanical cooling above 20 °C | None below 8 °C wet bulb, rising in a straight line to 0.19 at 24.8 °C |

![Energy per mile and PUE against temperature](figures/method_formulas.png)

*The two responses set by formula instead of fitted to simulations. Left: all vehicles. Right: data centers.*

Annual PUE in 2023 is 1.42 nationally, from 1.36 in Montana to 1.50 in Florida, close to LBNL's 1.4. The parameters are engineering
estimates, not fits. The fixed losses are part of the "cooling" output column although they do not change with temperature.

For 2023, state energy is EPRI's, scaled to LBNL's national 176 TWh. For planning years, see [below](#2025-to-2050).

## Industry

No part of industry depends on temperature (`dsgrid.py`, `build.py`, `calibrate.add_season`).

There are 18 groups: food, paper, bulk chemicals, light chemicals, refining, glass, cement, steel, aluminum, fabricated metal,
machinery, computers and electronics, electrical equipment, transport equipment, agriculture, construction, mining, and other manufacturing.

1. **National energy** is AEO2025's for each group; other manufacturing is the remainder.
2. **State share** is the average of two splits: dsgrid's 2012 electricity and 2023 employment (QCEW).
3. **Hour and day** follow dsgrid's 2012 profile for that industry and state, averaged by month × day type × clock hour.
4. **Damping** cuts the swing around each month's mean to 20%, as for commercial equipment. dsgrid assumes work schedules that
   metered load does not show. For example, it has steel using six times as much on weekdays as on weekends and holidays.
5. **Season.** The month-to-month pattern is replaced by the state's own, averaged over five years of EIA industrial sales. It
   carries irrigation: Idaho's July is 1.6 times its average month.

Real irrigation and some process loads do respond to weather. Here they follow the average season only.

## Transport

### Cars

`ev.py` builds light-duty charging from three parts:

1. **Energy.** Registered vehicles (AFDC) × charging per vehicle implied by AEO2025. A plug-in hybrid counts as 0.4 of a battery EV.
2. **Hour and day.** NREL's TEMPO charging profiles for each state, averaged by clock hour for weekdays and weekends.
   Holidays count as weekends. TEMPO's own 2012 weather effect is averaged out.
3. **Temperature.** Energy per mile depends on the mean temperature of the last 24 hours: +12% at 10 °C, +30% at 0 °C, +45% at −10 °C
   and +10% at 32 °C, against 18 to 24 °C. This covers cabin heating and cooling, the battery and air density. It changes how much is
   charged, not when. It is normalized nationally, so cold states use more per vehicle.

### Trucks and buses

`trucks.py` applies to planning years only. Their load is small today (about 3 TWh in 2025) and is left out of the 2023 benchmark.

| Type | Hours | Saturday and Sunday against a weekday |
|---|---|---|
| Vans and light trucks | While parked at the depot, from NREL fleet telematics | 0.52, 0.35, from New York truck counts |
| Medium trucks | Depot | 0.52, 0.35 |
| Regional tractors | Depot | 0.37, 0.31 |
| Long haul | Half at the depot; half on the road, following truck traffic on New York interstates by hour | 0.52, 0.48, from New York and Oregon counts |
| Transit buses | Depot | 0.98, 0.98, from NREL fleets |
| School buses | Depot | 0.46, 0.46, from NREL fleets |

Depot charging is spread evenly over the time each vehicle is parked. Charging before noon belongs to the previous day's driving,
so early Saturday is still a weekday's charging and early Monday is a Sunday's. Trucks and buses get the cars' temperature effect.

![Charging by local hour for cars, trucks and buses](figures/method_charging.png)

*Charging before the temperature effect; 1 is the average weekday hour. Cars are the mean of the state profiles.*

### Rail

AEO2025 energy with dsgrid's state shares and its mean by month × day type × clock hour. It does not depend on temperature.

## Calibration to EIA sales

`calibrate.py` corrects the level of end uses in each state. An end use keeps its hourly shape, except for the industrial season above.

Monthly EIA-861M sales are fitted with a few multipliers for each state:

| Sector | Multipliers |
|---|---|
| Residential, commercial | Heating; cooling; everything else |
| Industrial | One |

- Fans, ventilation, water heating and refrigeration are in "everything else", although they respond to temperature.
- Data centers and cars are held fixed. Rail is not calibrated.
- Sales are first put on the model's basis: rooftop solar and energy lost to outages are added back. Months in which outages cost
  more than 1% of sales are left out.
- Bills are read through the month, so a quarter of each month's sales is treated as the previous month's use. Of 0, a quarter and a half,
  a quarter fits best in both years.
- Multipliers are pulled toward the sector's overall factor and held between 0.4 and 2.5 (0.05 and 10 for industry).

Benchmarks use multipliers fitted on 2022 and tested on 2023. Projections use multipliers fitted on 2023. In the 2022 fit the median state's
multipliers are 1.6 for home heating, 1.7 for home cooling, 0.8 for other home uses, and 0.95, 1.35 and 1.03 for businesses. The higher
cooling level was tested against data that did not set it, and holds ([README](README.md#results)).

**Outages.** Hours when more than 2% of a state's customers were without power, and 6 hours on each side, are never used for fitting or
scoring hourly load. Load shedding in Winter Storm Elliott (December 2022) is added to these hours by hand. The model is not lowered to match metered load in a storm.

## 2025 to 2050

`project.py` runs the calibrated 2023 model on weather years 2007 to 2023, then grows each end use to the planning year. The weather is
historical: AEO's assumed warming is divided out, and no other warming is added.

| Load | Energy in planning years | Does the hourly shape change? |
|---|---|---|
| Buildings, except heating | AEO2025 growth by end use, with AEO's regional differences by Census division | No |
| Home heating | AEO2025, then adjusted to the scenario's heat pump share and efficiency | Yes. Homes that switch use ResStock's cold climate heat pump response, with the same levelling-off |
| Business heating | AEO2025, plus electric heating added by a scenario (none in the reference) | Yes. Added heat pumps use ComStock's response with heat pumps; added resistance heat uses today's |
| Industry, rail | AEO2025 growth | No |
| Data centers | IT capacity × utilization by state, from the reference's forecast or a scenario table | Cooling follows weather, and changes with cooling type and efficiency |
| Cars | AEO2025 or a scenario table. State shares within a division move from today's registrations toward household counts by 2050 | No |
| Trucks and buses | AEO2025 or a scenario table, by type | Total shape shifts as the mix of types changes |

The total shape still changes a lot, because end uses grow at different rates; the [white paper](WHITEPAPER.md#72-how-the-load-shape-changes) measures how, and which loads cause it. With AEO2025's data centers, weather-driven columns go
from 33% of energy in 2025 to 39% in 2050, mostly because vehicles are added. In the highest summer hours they are 51% and then 54%. (These
shares leave out home fans and refrigeration, which are inside the "other" columns.)

County data center files split a state's IT load among counties. Cooling uses the state's weather.

## Worked example

Home cooling in Texas on August 17, 2023, 5 to 6 pm local time (22:00 UTC). The population-weighted temperature is 40.6 °C and the
humidity ratio 11.1 g/kg.

| Step | MW |
|---|---|
| Response for 5 pm on a weekday, from ResStock's 2018 simulations | 33,954 |
| After the 1.5-hour lag | 31,146 |
| × 1.099, growth in residential customers since 2018 | |
| × 0.651, national factor to match AEO2025 | |
| × 1.456, calibration to 2022 Texas sales | **32,456** |

This matches the stored output. `method_figures.py` prints it.

## Fitted and assumed settings

| Setting | Value | Basis |
|---|---|---|
| `shapes.HEATING_POWER` | 0.7 | Fitted to 2022 hourly load; 0.65 to 0.8 fit about equally well |
| `shapes.COOLING_LAG` | 1.5 h homes, 0.5 h businesses | Fitted to 2022 hourly load |
| `build.DAMPING` | 0.2 industry, 0.2 commercial equipment | Fitted to 2022 hourly load |
| `build.DAY_SWING` | 0.85, all building loads except cooling, fans in homes, refrigeration in businesses and equipment | Fitted to 2022 hourly load without California |
| `build.STATE_DAMPING` | 1.0 for California's commercial equipment | Chosen on 2022 hourly load |
| Calibration multipliers | By state and sector | Fitted to monthly EIA sales |
| `refrigeration.SHARE` | 56% supermarkets, 12% walk-ins, 32% indoors | Navigant 2009, Table 3-1 |
| `refrigeration.RESPONSE`, `LAG` | See the equations | Fitted to ComStock; the lag was set by judgment |
| Hinge positions, neighbor weight, ridge, 15-hour rule | See above | Set by judgment |
| `ev.efficiency_penalty` | +30% at 0 °C, +10% at 32 °C | Typical published values |
| Data center cooling | 40% evaporative, PUE formula | Engineering estimates near LBNL's average |
| `build.LED_FACTOR` | 0.6 | Assumed |
| `trucks.EN_ROUTE_SHARE` | 0.5 | Published US studies |
| `project.LONG_HAUL_SHARE` | 0.45 of heavy truck energy | EER's Current Policy case in 2050 |

## Limits

- **Buildings are fitted on one weather year.** Heat or cold beyond 2018's is a straight-line extension.
- **One weather series per state.** Large states with several climates, and states split by a time zone, are averaged.
- **Weather-driven end uses have no separate season term,** so holidays from school, summer occupancy and cold inlet water show up only
  through temperature.
- **Refrigeration's equipment shares are from 2009,** and ice machines with outdoor condensers are counted as indoor. California's strip malls have about twice the equipment load of other states' in
  the older ComStock release, so a little refrigeration may be counted there too.
- **"Cooling" after calibration includes anything else that rises with heat,** such as pool pumps or irrigation billed to homes or businesses.
- **All existing electric heat in a state has one shape.** Heat pumps and resistance heat are separated only for homes that switch.
- **Schedules are from 2012 (dsgrid) and 2018 (ResStock, ComStock).** Changes in work patterns since then are not in them.
- **Not modeled:** price response, managed or flexible charging, crypto mining as its own load, rooftop solar and home batteries.
- **ISO New England's meters** count solar differently from EIA. The benchmark corrects for this; the profiles are not affected.
