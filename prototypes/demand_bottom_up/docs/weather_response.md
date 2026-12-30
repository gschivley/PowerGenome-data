# How buildings respond to weather

[Overview](../METHODS.md) · **Weather response** · [Homes](homes.md) · [Businesses](businesses.md) · [Data centers](data_centers.md) · [Industry](industry.md) · [Transport](transport.md) · [Calibration and testing](calibration.md) · [Model or correction](corrections.md)

Homes and businesses share one method, described here: `shapes.py` turns weather into heating, cooling, fan, ventilation and home water heating load.
This page also covers the weather data and the calendar, which every sector uses. Commercial refrigeration has [its own response](businesses.md#refrigeration), and so do
[data centers](data_centers.md) and [vehicles](transport.md).

## Weather

Weather is hourly ERA5, from December 2006 to January 2025 (`common.weather`). Each state has 2 to 8 points, placed by clustering its counties by population. The
state's weather is their population-weighted mean. DC uses Maryland's.

| Variable | Used for |
|---|---|
| Dry-bulb temperature | All weather-driven end uses |
| Humidity ratio, from dew point | Cooling, fans, ventilation, home water heating |
| Solar radiation, moved one hour earlier because ERA5 stamps the end of the hour | Sun and darkness terms |
| Wind speed | Cold side of the response |
| Wet-bulb temperature (Stull's formula) | Evaporative data center cooling |

## Calendar

People follow the clock, so shapes are looked up by local time, including daylight saving (`common.calendar`). Each state has one time zone, that of the larger part
of its load.

There are three day types: weekday, Saturday, and Sunday or holiday. Major federal holidays and the day after Thanksgiving count as Sundays. Presidents,
Columbus and Veterans days count as weekdays. The weather response and cars use only two day types: weekday and day off.

## The regressions

**Training data.** NREL's ResStock 2025 R1 and ComStock 2025 R3 simulate each state's buildings on 2018 weather. The model takes their hourly electricity
by end use, summed over building types. California's businesses use ComStock 2024 R2, because 2025 R3 left out water heating there.

**One function per clock hour.** Each state and end use has 48 regressions: 24 clock hours × weekday or day off. This is how schedules enter: 30 °C at 5 pm on a weekday and
30 °C at 5 am on a Sunday have different functions. Each regression also uses the clock hours on either side, with a weight of 0.4.

**Terms.** Load is a constant plus a weighted sum of these terms. A hinge at 20 °C is zero below 20 °C and rises by one per degree above it, so several hinges make a curve out
of straight pieces.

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

| End use | Sides used |
|---|---|
| Heating | Cold |
| Cooling | Hot |
| Home fans and pumps, home water heating, business ventilation | Both |

**Rules that keep it sensible:**

- Weights cannot be negative, so colder weather never means less heating.
- A hinge is used only with at least 15 training hours past it. Without this, Florida's August 2023 cooling came out at three times its 2018 peak.
- Beyond the training weather, the last slope continues in a straight line.
- A small ridge penalty keeps similar terms from taking extreme weights.

## Equations

| Symbol | Meaning |
|---|---|
| $T$ | Dry-bulb temperature in the hour, °C |
| $T^{(n)}$ | Temperature smoothed over past hours with a half-life of $n$ hours |
| $q,\ G,\ W$ | Humidity ratio (g/kg), solar radiation (W/m²), wind speed (m/s) |
| $[x]_+$ | $x$ if positive, otherwise 0 |
| $\mathrm{clip}(x,a,b)$ | $x$ held between $a$ and $b$ |
| $k$ | One of the 48 cells: clock hour × weekday or day off |
| $a, b, c \ge 0$ | Coefficients fitted for each state, end use and cell |

```math
T^{(n)}_t = 2^{-1/n}\,T^{(n)}_{t-1} + \left(1-2^{-1/n}\right) T_t
```

The cold and hot sides, in MW:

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
| Heating | $\gamma\left(\dfrac{c_k+\text{cold}_k}{\bar h}\right)^{0.7}$, where $\bar h$ is mean simulated heating in 2018 and $\gamma = \sum h \big/ \sum (h/\bar h)^{0.7}$ keeps 2018 energy |
| Cooling | $c_k+\text{hot}_k$, then smoothed with a half-life of 1.5 hours (homes) or 0.5 hours (businesses) |
| Home fans and pumps, home water heating, business ventilation | $c_k+\text{cold}_k+\text{hot}_k$ |

$c_k$ is the load that does not depend on weather. The [daily swing correction](#three-corrections) then gives, for every use in its list,

```math
r'_{t} = 0.85\,r_{t} + 0.15\,\overline{r}^{24h}_{t}
```

where $\overline{r}^{24h}_{t}$ is the mean over the 24 hours around $t$. For other uses $r' = r$.

To see fitted coefficients, use `shapes.Response("res", "TX").coef["cooling"]`: one row per cell, columns in the order of `shapes.design`.
`test_model.py` computes the terms again on its own and checks that they match the code.

## Three corrections

Simulated buildings differ from metered load in the same way in most regions. All three corrections were fitted to 2022 hourly load outside outages, then tested on 2023 and 2024.

| Correction | Setting | Applies to | Why |
|---|---|---|---|
| Heating levels off in extreme cold | `shapes.HEATING_POWER` = 0.7 | Heating | Simulated heating rises faster and faster as it gets colder; metered load does not. 0.65 to 0.8 fit about equally well |
| Cooling lags the weather | `shapes.COOLING_LAG` = 1.5 h homes, 0.5 h businesses | Cooling | Without it, load was too high in late morning and too low from 9 pm to midnight |
| Smaller daily swing | `build.DAY_SWING` = 0.85 | Homes: heating, water heating, appliances, lighting, plug loads. Businesses: heating, ventilation, water heating, lighting | Regional swings were about 10% too large on average |

Three notes on the daily swing:

- Energy does not change. Nor does the response to temperature over a day or longer, but the response to a single hour's temperature is 15% smaller.
- It leaves out cooling, home fans, commercial refrigeration, commercial equipment (which has [its own damping](businesses.md#equipment)), water systems, street lighting, data centers
  and vehicles.
- Regional load cannot separate these uses, so the single value says nothing about any one of them. It was fitted without California.

Making cooling level off in extreme heat was also tested and rejected, because it made both 2022 and 2023 worse.

## Holdout test

ResStock and ComStock were also run on 2012 weather. This is how the regressions trained on 2018 do on 2012 (`python shapes.py`), without the three corrections:

| | Hourly correlation (MN, FL, NY) | Energy error |
|---|---|---|
| Home heating | 0.99, 0.96, 0.99 | −1%, +8%, 0% |
| Home cooling | 0.99, 0.99, 0.99 | −6%, 0%, 0% |
| Home fans and pumps | 0.99, 0.99, 0.99 | −2%, 0%, 0% |
| Home water heating | 0.96, 0.93, 0.98 | +4%, −2%, +1% |
| Business heating | 0.99, 0.93, 0.99 | −11%, +9%, −5% |
| Business cooling | 0.99, 1.00, 0.99 | −7%, +3%, +8% |
| Business ventilation | 0.98, 0.99, 0.98 | +15%, +6%, +22% |

This shows that the regressions reproduce the simulations, not that the simulations match real buildings. The commercial 2012 runs come from an earlier ComStock release (2025 R2), so part of the
ventilation gap may be a changed building model.

## Limits

- **Fitted on one weather year.** Heat or cold beyond 2018's is a straight-line extension.
- **One weather series per state.** Large states with several climates are averaged.
- **No separate season term.** School holidays, summer occupancy and cold inlet water show up only through temperature.
- **Hinge positions, the neighbor weight, the ridge and the 15-hour rule** were set by judgment.
