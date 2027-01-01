# Hourly electricity demand by state, 2025 to 2050: a bottom-up model with weather response

Working paper, December 2026. Prototype: nothing here feeds the PowerGenome data release yet.

## Abstract

Capacity expansion and resource adequacy models need hourly electricity demand for future years, under many weather years, with
new loads such as electric vehicles and data centers in it. This paper documents an open model that builds that demand from end
uses for the 48 contiguous states and the District of Columbia. Annual energy comes from the U.S. Energy Information
Administration's Annual Energy Outlook 2025 (AEO2025). Hourly shapes come from building simulations, industrial profiles and
vehicle data, and heating, cooling, vehicle charging and data center cooling respond to each hour's weather. The model is calibrated to monthly state
electricity sales in 2022, then corrected hour by hour toward 2022 metered load. The correction does not learn from storms, load shedding or conservation appeals, so it does not carry their lost demand into the
profiles. The result is checked against 2023 and 2024 metered load in 26 regions.

In 2023 the median hourly correlation is 0.984 and the median shape error is 3.4% of mean load. The demand profiles that the ReEDS model uses,
from Evolved Energy Research (EER), score 0.987 and 3.2% once a one-hour error in their time stamps is corrected, and 0.957 and 5.5% as published. EER's profiles
appear to be fitted to the test year's own load; this model was fitted to the year before.
In 2024 the median correlation is 0.985 and the shape error 3.8%. The finished model was then frozen and scored once on 2025: 0.988 and 3.4%, but with national sales 3.0% too low. The average daily swing of national load is 1% too large in 2023 and 3% too large in 2024.
Heating and cooling energy stay close to the building simulations: nationally the corrections change home heating and cooling by 7%, business heating by 15% and business cooling by −4%.
With AEO2025's assumptions, demand grows from 4,093 TWh in 2025 to 6,015 TWh in 2050, and the summer peak from 718 to
999 GW. Load becomes flatter, and vehicle charging moves the winter peak from morning to evening. When nine main assumptions vary together over ranges chosen partly from EIA's own cases, the middle 90% of 2050 results is 5,700 to
6,340 TWh, with a summer peak of 930 to 1,050 GW. Vehicle adoption, data centers and cooling growth matter more than the fitted shape settings.

**Contents:** [1 Introduction](#1-introduction) · [2 Scope](#2-scope-and-definitions) · [3 Data](#3-data) · [4 Method](#4-method) ·
[5 Calibration and testing](#5-calibration-and-testing) · [6 Accuracy](#6-accuracy-in-2023-and-2024) · [7 Projections](#7-projections-to-2050) ·
[8 Uncertainty](#8-uncertainty-in-2050) · [9 Limitations](#9-limitations) · [10 Conclusions](#10-conclusions-and-recommended-use) ·
[Appendix A](#appendix-a-reproducing-the-results) · [References](#references)

## 1 Introduction

Metered load alone cannot supply demand for planning models, for three reasons:

- **The mix of end uses is changing.** Vehicles and data centers have hourly patterns unlike today's total, so scaling today's
  load gives the wrong shape.
- **Planning models need the same future year under many weather years.** Metered load has only one weather outcome for each year's equipment.
- **Metered load is not always demand.** It falls when storms cut customers off, and it is net of rooftop solar.

EER's profiles, which the ReEDS capacity expansion model uses [1], address the first two. They are published as totals by state, so
users cannot see or change the end uses inside them. EER describes its method in an annex to Princeton's Net-Zero America study [2], in the documentation of its 2024
Annual Decarbonization Perspective [23] and, in most detail, in the paper on its newer Sup3rLoad data [22].

This model has three aims: to use public inputs, to let users change stock and efficiency assumptions in simple tables, and to represent demand as it
would be without outages. This paper describes the method, tests it, and gives results to 2050 with a range.

Each sector has its own document with full equations, settings and limits: [homes](docs/homes.md), [businesses](docs/businesses.md), [data centers](docs/data_centers.md), [industry](docs/industry.md) and [transport](docs/transport.md).
[Model or correction](docs/corrections.md) measures how much of the result is simulated and how much is fitted. [METHODS.md](METHODS.md) is the overview, and the [README](README.md) covers operation and scenario tables.

## 2 Scope and definitions

| Item | Definition |
|---|---|
| Area | 48 contiguous states and DC. EER's files have no DC row, but its Maryland load includes DC: in 2023 it is 1.23 times Maryland's sales and 1.04 times those of both. Comparisons therefore add DC to Maryland |
| Quantity | Demand at the customer's meter, MW, by hour beginning in UTC |
| Rooftop solar | Not subtracted. PowerGenome models it as a separate resource |
| Losses | Transmission and distribution losses are not included |
| Outages | Not included. Demand is what customers would have used |
| Planning years | 2025, 2030, 2035, 2040, 2045 and 2050 |
| Weather years | 2007 to 2023 (2024 is used only for testing). Comparisons with EER use the 15 years that both have |
| Projection case | AEO2025 Reference for all energy, including data centers (scenario `aeo_data_centers`) |

The code can also take a data center forecast supplied by the user. No result in this paper uses one.

**Error measures.** *Correlation* is between hourly modeled and metered load. *Shape error* is the root mean square hourly error as a
share of mean load, after scaling the model to the metered annual total. The *top 100 hours* measure is the difference in average load over the 100 highest metered
hours, also after scaling. It shows whether peaks are right relative to the year's energy, and errors in single hours can cancel in it. Section 6.1 also gives peak errors in MW terms, without scaling, and hour by hour.

## 3 Data

| Purpose | Source |
|---|---|
| Annual energy by end use, growth to 2050 | AEO2025 Reference [3] |
| Home and business hourly shapes | NREL ResStock 2025 R1 and ComStock 2025 R3 simulations by state, on 2018 weather [4] |
| Industrial, rail, water system and street lighting shapes | NREL dsgrid, 2012 [5] |
| Car charging | NREL TEMPO charging profiles [6]; vehicle registrations from AFDC [7] |
| Truck and bus charging | NREL depot telematics [8]; New York and Oregon highway counts [9, 10] |
| Data centers | EPRI state loads [11]; LBNL national total, 176 TWh in 2023 [12]; projects under way from DOE's Speed to Power data [13] |
| Commercial refrigeration by equipment | Navigant for DOE [14] |
| Weather | ERA5 reanalysis, hourly [15] |
| Calibration | EIA-861M monthly sales by state and sector [16] |
| Test load, and the hourly correction | EIA-930 hourly demand [17]; California ISO load [18]; FERC Form 714 for Colorado [19] |
| Outages | ORNL EAGLE-I customers without power, by county [20] |

**Weather.** Each state has 2 to 8 points, placed by grouping its counties into population clusters. State weather is the population-weighted mean of
ERA5 at those points.

**Test load needed repair in two states.** EIA-930 demand for California is stamped an hour late from mid-May 2022 and counts batteries
charging as demand. For Colorado's largest utility it is only net interchange for a week of early 2023, and it gains unexplained midday load from
June 2023. The test therefore uses California ISO's own load and the utility's FERC filing. Readings frozen at one value for six hours or more are dropped everywhere: SPP's meter
reads 26,285 MW for a week of March 2024. [Calibration and testing](docs/calibration.md#metered-load-used-for-tests) has the evidence.

## 4 Method

### 4.1 Structure

Load for state $s$, end use $u$ and hour $t$ is an annual energy spread by an hourly shape:

```math
L_{s,u,t} = E_u \;\cdot\; \sigma_{s,u} \;\cdot\; h_{s,u,t} \;\cdot\; f_{s,u} \;\cdot\; g_{s,u,y}
```

| Term | Meaning | Source |
|---|---|---|
| $E_u$ | National energy, 2023 | Building heating and cooling: ResStock and ComStock simulations. Other uses: AEO2025, moved from 2024 with customer counts |
| $\sigma_{s,u}$ | State share | Simulations, dsgrid, employment, registrations or EPRI |
| $h_{s,u,t}$ | Hourly shape | Weather response or schedule |
| $f_{s,u}$ | Calibration multiplier | Monthly EIA sales |
| $g_{s,u,y}$ | Growth to planning year $y$ | AEO2025 or a scenario table |

Shapes are of two kinds. *Weather-driven* shapes are functions of the hour's weather. *Schedule-driven* shapes are averages by month, day
type and clock hour. In 2023, weather-driven end uses are 37% of energy but 56% of load in the 50 highest summer hours.

![Average weekday in January and July by sector and end use](figures/method_daily_profiles.png)

*Figure 1. Average weekday in 2023, 48 states and DC, by local hour. Colored end uses respond to temperature; gray ones do not.*

### 4.2 Buildings

**Weather response.** For heating, cooling, fans, ventilation and home water heating, the model fits simulated load to weather. Each state and end use has 48
regressions, one for each clock hour on weekdays and on days off. Each has the form

```math
r_t = c_k + \sum_{K} a_{k,K}\,[K-T_t]_+ + \sum_{K} b_{k,K}\,[T_t-K]_+ + \text{(6- and 24-hour smoothed temperature, wind, sun, humidity)}
```

The [full equations](docs/weather_response.md#equations) list every term. Here $k$ is the clock hour and day type, $T$ is temperature, $K$ are fixed breakpoints and $[x]_+$ is $x$ when positive and otherwise zero. Coefficients cannot be negative,
so colder weather never lowers heating. Heating uses only the cold side and cooling only the hot side. Beyond the training weather the last slope continues in a straight line.

Fitted on 2018 and tested against simulations of the same building stocks on 2012 weather, the hourly correlations for heating and cooling are 0.93 to 1.00 in the
three states tested (Minnesota, Florida and New York). This shows that the regressions reproduce the simulations. It does not show that the simulations match real buildings.

**Three corrections** make simulated load behave more like metered load. All were fitted to 2022:

- *Heating levels off in extreme cold.* Heating is raised to the power 0.7 around its mean, at the same energy as simulated for 2018.
- *Cooling lags the weather.* Cooling is smoothed over the preceding hours, with a half-life of 1.5 hours in homes and 0.5 in businesses.
- *Building load other than cooling swings less within each day.* It keeps 85% of its difference from the mean of the 24 hours around it. This covers heating, water heating, ventilation, lighting,
  appliances and plug loads. The simulations swing more than metered load does nearly everywhere. Regional load cannot show which of these uses is at fault, so they share one value.

**Other uses** follow the simulations' average schedules. Supermarket systems and walk-in coolers, which release heat outdoors, respond to
temperature; refrigeration equipment that releases heat indoors is flat. The simulated schedule of commercial equipment is cut to 20% of its swing, except in California.

![Daily load against daily mean temperature for eight building end uses](figures/method_temperature_response.png)

*Figure 2. Daily load against daily mean temperature, 17 weather years, 2023 stock. Vertical scales differ.*

### 4.3 Data centers

Computing load is flat. Cooling and power losses are the computing load times (PUE − 1), where PUE is facility power divided by computing power. PUE is calculated each hour
from dry-bulb temperature for air-cooled plant (60% of load) and wet-bulb temperature [21] for evaporative plant (40%). The parameters are engineering estimates that
give a national average of 1.42 in 2023, near LBNL's 1.4. No correction is applied to them. New efficient sites, with a national average of 1.14, enter through growth and as today's plant is replaced over 25 years: 27% of new plant to 2030,
which matches LBNL's projected national average of 1.36 in 2030 [24], rising to all of it by 2040, which is an assumption. Growth follows AEO2025 nationally. It is placed by state and county according to projects under
construction (90% of capacity counted) and planned (20%).

### 4.4 Vehicles

Cars follow TEMPO's charging profiles by clock hour. Vans, trucks and buses charge while parked at depots, and half of long-haul energy is charged on the road.
Weekend activity follows highway counts for trucks and fleet records for buses. Energy per mile depends on the mean temperature of the last 24 hours: 30% higher at 0 °C and 10% higher at 32 °C than
in mild weather. Charging is unmanaged: it does not respond to prices or grid conditions.

### 4.5 Industry and rail

The 18 industrial groups use dsgrid's profiles at 20% of their swing, because metered load does not show the strong weekday schedules those profiles assume. Each state's
seasonal pattern comes from five years of EIA industrial sales, which brings in irrigation. Industry and rail do not respond to an individual hour's weather.

Projections start industry in Texas and New Mexico from EIA's 2025 sales, because oil and gas electrification and crypto mining there outran both the 2023 calibration and AEO. Data centers that a scenario adds beyond AEO2025's count toward that gap, so
they are not counted twice. [The industry document](docs/industry.md#texas-and-new-mexico-start-from-2025-sales) has the evidence and the test.

### 4.6 Planning years

The calibrated 2023 model is run on every weather year, and each end use then grows as in AEO2025, with AEO's differences between Census divisions. AEO's
assumed warming is divided out using its own degree days, so results have historical weather only. Homes that switch to heat pumps use a separate response, fitted to
simulations of cold climate heat pumps. Insulated homes and heat pump water heaters have their own responses for cooling and water heating, for as many homes as AEO2025's efficiency gains imply ([homes](docs/homes.md#building-stock-and-efficiency)).

### 4.7 Hourly correction

The sum of end uses still misses parts of metered load that no single end use explains. A last step corrects today's loads hour by hour. For each of 26 regions, boosted regression trees learn the
ratio of metered to modeled load from temperature, humidity, 6- and 24-hour smoothed temperature, clock hour, day type and month. EER corrects its bottom-up load in the same way [22].

- **Demand that an event held down is never learned from** (section 5.2). Wind speed is not an input, because it would mark storms.
- **Rooftop solar is added back to metered load first,** so the correction applies to demand. Sunshine is not an input, and hours count for less the more solar there is.
- **Vehicles and data centers are neither fitted nor corrected.**
- **Each state's energy over the fitted years taken together does not change.** Single years can move. In other weather years it moves by about 1% from the lowest to the highest year.
- **Only as much of a load as exists today is corrected.** If industry doubles by 2050, half of it is. The share is worked out separately for each of the output's loads, such as home cooling or industry, from its energy over all weather years.

In tests the correction is fitted on 2022 alone. Projections use 2022 to 2024. Ninety-eight percent of the hourly multipliers lie between 0.90 and 1.10.

The correction is a statement about the total, not about end uses. It multiplies today's part of every corrected load in a state by the same factor, so scheduled loads such as lighting now vary a little with the weather.

## 5 Calibration and testing

### 5.1 Calibration

Heating and cooling start from the energy that ResStock and ComStock simulate, scaled by customer growth. Other building uses start from AEO2025's national totals. Each state's residential and commercial sales then have three multipliers: heating, cooling and everything else. Industry has one. They are
fitted to monthly EIA sales and limited to between 0.4 and 2.5 (0.05 to 10 for industry). Heating and cooling multipliers are pulled toward 1, the others toward each sector's overall factor. Rooftop solar and energy lost to outages are first added back to
sales. Benchmarks use multipliers fitted on 2022. Projections use multipliers fitted on 2023.

In the 2022 fit the median multipliers are 0.93 for home heating, 1.17 for home cooling, 0.96 for business heating and 1.00 for business cooling. States differ more: the 10th to 90th percentile is 0.81 to 1.27 for home heating and 1.00 to 1.50 for home cooling.
Other home uses need 0.77 times AEO's energy. Section 6.3 tests the cooling level separately, and [model or correction](docs/corrections.md) follows heating and cooling through every step.

**AEO's own heating and cooling totals are not used for 2023.** They are about a third below the simulations for home heating, home cooling and business cooling. Earlier versions of this model started from them and needed multipliers of 1.6 and 1.7 for homes, which mostly undid AEO's scaling. Starting from the simulations is as accurate.

**Some multipliers are at their limits.** In the 2023 fit, 4 of the 294 building multipliers sit at the minimum or maximum: all three commercial multipliers in Iowa, and commercial heating in Rhode Island. A multiplier at a limit
means that the inputs for that state cannot be reconciled with its sales within a plausible range.

**Commercial heating and cooling are not stable between years in every state.** The change from the 2022 fit to the 2023 fit:

| Multiplier | Median change | 90th percentile |
|---|---|---|
| Home heating | 3% | 8% |
| Home cooling | 3% | 8% |
| Other home uses | 2% | 4% |
| Commercial heating | 8% | 26% |
| Commercial cooling | 2% | 14% |
| Other commercial uses | 2% | 11% |
| Industry | 3% | 10% |

Commercial heating is small (66 TWh in 2023), and monthly sales identify it poorly. Its state values deserve little confidence.

### 5.2 Outages

Matching metered load in a severe storm would teach the model that storms reduce demand. Any hour with more than 2% of a state's customers without power is
excluded from scoring, along with the 6 hours on each side. Load shedding in Winter Storm Elliott (December 2022) is excluded by hand. A region's hour is left out when the affected states
together have 5% or more of its load, and every model is scored on the same hours.

**The hourly correction uses the same rule with a wider screen,** so it learns from no hour that scoring leaves out. Metered load already falls about 1% short in hours with 1% to 2% of customers out, and it is still 1% short 6 to 12 hours after a large outage. The correction therefore does not learn from:

- any hour with more than 0.5% of customers out
- the 24 hours before and 72 hours after any hour with more than 2% out
- emergencies in which few customers were out but operators asked for or paid for lower use: Winter Storm Elliott from the Southeast to the northern Plains, California's Flex Alerts of 2022, and conservation requests in Texas

The result is an estimate of demand without these known events. Events that no source records are still in the data. This leaves out 4% of state-hours, against 1% for scoring. Smaller losses are added back. The screen costs no measurable accuracy in ordinary hours, and it matters in the events themselves:

| Event | State | With the screen | Without it |
|---|---|---|---|
| Winter Storm Elliott | Tennessee | +2.5% | −1.1% |
| Winter Storm Elliott | Kentucky | +0.9% | −1.9% |
| Winter Storm Elliott | North Carolina | +2.3% | +0.4% |
| Winter Storm Elliott | Pennsylvania | +1.1% | −1.9% |
| Hurricane Ian | Florida | −0.6% | −0.9% |
| Hurricane Beryl | Texas | −1.0% | −1.4% |
| Hurricane Helene | South Carolina | +1.3% | +1.4% |
| Hurricane Milton | Florida | +0.2% | −0.2% |
| Michigan ice storm | Michigan | −3.0% | −2.6% |
| Maine windstorm | Maine | +0.1% | +2.7% |
| Winter Storm Uri (not fitted) | Texas | −0.3% | −0.9% |
| Winter Storm Uri (not fitted) | Oklahoma | −2.2% | −3.7% |

*The correction's average effect on load during each event, fitted on 2022 to 2024 with and without the screen. The gap is depressed demand that the correction would have learned.*

![A Maine storm: metered load falls, modeled demand does not](figures/storm_maine.png)

*Figure 3. Maine, December 2023. The gap between model and meter in the gray period is demand that was not served.*

### 5.3 What the 2023 test does and does not show

The six national shape settings, California's exception and the hourly correction in the test were fitted on 2022 hourly load, and the multipliers on 2022 sales. The model's 2023 load was therefore not fitted
to 2023 hourly load. Three qualifications apply:

- **2023 was not untouched.** Errors in both years were examined while developing the model, and that work led to corrections in how each region is matched to its meters: its mix of sectors, its solar and
  the choice of load data. The corrections rest on outside evidence and apply equally to EER's profiles, but a year never examined is a stricter test. Section 6.5 adds 2024.
- **Some inputs describe 2023,** including employment, customer counts and vehicle registrations.
- **Regions overlap.** New Jersey is inside PJM, and Michigan and Wisconsin are inside MISO. Without the two smaller regions the medians are 0.985 and 3.4%.

The 26 regions cover 98% of electricity sales in the 48 states and DC. Coverage is weakest in Wyoming (56%), Colorado (70%) and South Dakota (76%).

## 6 Accuracy in 2023 and 2024

### 6.1 Hourly load

| 26 regions | Median correlation | Median shape error | Mean absolute miss, top 100 hours |
|---|---|---|---|
| This model before calibration | 0.940 | 6.9% | 8.8% |
| This model after calibration to sales | 0.960 | 4.8% | 3.7% |
| This model with the hourly correction | 0.984 | 3.4% | 1.2% |
| EER profiles from ReEDS, clock corrected | 0.987 | 3.2% | 1.7% |
| EER profiles from ReEDS, as published | 0.957 | 5.5% | 1.8% |

**The hourly correction closes most of the gap to EER.** It lowers the 2023 shape error in every region except Montana. Each of the two models now has the lower shape error in about half of the regions: this one in 12, and EER in 14.
This model is closer in California, Florida, New York, the desert Southwest, Colorado and most of New England. EER is closer in the other large regions: PJM, MISO, Texas, SPP, the Southeast and the Northwest.

**The two are not tested on equal terms.** EER's method reconciles its profiles to past metered load [2], and its 2023 weather year appears to be fitted to 2023 itself: it falls with metered load during
storm outages. In the Maine storm of Figure 3, metered load averaged 77% of its level a week earlier and EER's 79%, against 96% for this model. This model was fitted on 2022, the year before the test. A fair test of EER
would need a year outside its fit, and none is published. EER's profiles are used here as the mean of their 2021 and 2025 planning years.

**EER's hours are stamped late.** The data record says that stamps mark the end of the hour in UTC−6. Read that way, weather years 2016 to 2023 run one hour behind metered load. Moving them one hour earlier
raises the median 2023 correlation from 0.957 to 0.987; moving them one hour later lowers it to 0.898. This model's own best match to the meters is with no shift. The same offset appears in all three EER cases and in the 2021, 2025 and 2050 planning
years. This paper therefore moves 2016 to 2023 one hour earlier in every comparison. Weather years 2007 to 2013 have no hourly meter data here to test them. Against this model they range by state from about two hours late to two hours early, and they are left
as published. Both findings are the author's inference; the data's publishers have not confirmed them.

![Correlation and shape error by region for this model and EER](figures/accuracy_2023.png)

*Figure 4. 2023 scores by region, largest load first. EER's clock is corrected.*

| Region | Mean load, GW | Annual energy, model against metered | Correlation, model / EER | Shape error: model uncorrected / corrected / EER | Top 100 hours, model / EER |
|---|---|---|---|---|---|
| PJM | 89.5 | −0.9% | 0.989 / 0.994 | 3.5% / 2.2% / 2.0% | +0.8% / +1.1% |
| MISO | 72.5 | +3.5% | 0.989 / 0.996 | 2.9% / 2.1% / 1.4% | +0.2% / +0.5% |
| Texas (ERCOT) | 51.0 | −1.7% | 0.994 / 0.995 | 3.8% / 2.7% / 2.3% | +0.5% / +2.1% |
| SPP | 31.8 | −6.1% | 0.989 / 0.995 | 3.9% / 2.8% / 1.7% | +1.9% / −0.2% |
| Florida | 30.0 | +1.3% | 0.992 / 0.989 | 4.4% / 3.4% / 4.1% | +2.1% / −1.0% |
| California | 29.5 | −2.8% | 0.983 / 0.818 | 8.7% / 3.6% / 12.8% | +1.1% / −3.5% |
| Southern Company | 26.1 | −1.2% | 0.983 / 0.997 | 4.5% / 3.7% / 1.5% | −0.3% / −0.9% |
| Carolinas | 24.9 | +1.8% | 0.990 / 0.998 | 4.1% / 2.9% / 1.4% | +0.7% / −0.2% |
| Oregon and Washington | 18.7 | +0.5% | 0.985 / 0.998 | 4.4% / 2.7% / 1.1% | −0.1% / −0.0% |
| TVA | 18.0 | +2.2% | 0.986 / 0.997 | 4.5% / 3.2% / 1.6% | +0.3% / −1.8% |
| Michigan and Wisconsin | 17.7 | +4.8% | 0.971 / 0.992 | 5.5% / 3.4% / 1.7% | +0.4% / −1.0% |
| New York | 16.8 | +0.8% | 0.988 / 0.983 | 4.8% / 2.6% / 3.2% | −1.8% / +0.6% |
| Arizona | 9.3 | −0.7% | 0.992 / 0.976 | 7.8% / 4.1% / 6.7% | +0.5% / −0.6% |
| New Jersey | 8.5 | +3.7% | 0.984 / 0.990 | 6.3% / 4.1% / 3.7% | −1.0% / +2.2% |
| Utah, Idaho and Wyoming | 7.9 | −5.0% | 0.965 / 0.985 | 4.7% / 4.1% / 2.8% | +3.0% / −3.6% |
| Massachusetts | 5.9 | +4.4% | 0.984 / 0.958 | 6.6% / 3.4% / 6.1% | −1.1% / +0.6% |
| Colorado | 4.9 | −2.8% | 0.980 / 0.968 | 4.9% / 3.4% / 4.2% | +0.7% / −1.2% |
| Nevada | 4.4 | +5.1% | 0.990 / 0.983 | 4.8% / 3.5% / 4.6% | −0.1% / −0.6% |
| Kentucky (LG&E and KU) | 4.1 | −8.8% | 0.976 / 0.992 | 4.6% / 4.0% / 2.4% | −0.4% / +0.7% |
| Connecticut | 3.0 | +9.7% | 0.985 / 0.982 | 6.5% / 3.7% / 4.3% | −1.5% / +0.6% |
| New Mexico | 1.7 | −10.7% | 0.955 / 0.957 | 8.7% / 5.5% / 5.9% | +1.8% / +2.9% |
| Montana | 1.4 | −3.5% | 0.883 / 0.970 | 4.7% / 6.3% / 3.1% | +0.0% / −0.7% |
| New Hampshire | 1.3 | +0.7% | 0.984 / 0.976 | 6.9% / 3.3% / 4.2% | −2.7% / −0.2% |
| Maine | 1.3 | +4.6% | 0.978 / 0.956 | 6.1% / 3.5% / 5.2% | −2.3% / +2.0% |
| Rhode Island | 0.9 | +9.6% | 0.985 / 0.993 | 8.3% / 3.8% / 2.7% | −2.4% / +1.7% |
| Vermont | 0.5 | +9.6% | 0.948 / 0.929 | 11.3% / 7.4% / 19.5% | −3.3% / +13.3% |

*Annual energy is before scaling. EER's clock is corrected. The other measures are defined in section 2.*

**Peaks in MW are less accurate than the scaled measure suggests,** because errors in annual energy carry over to them:

| This model with the hourly correction, 26 regions | 2023 | 2024 |
|---|---|---|
| Top 100 hours, scaled to the metered annual energy: mean absolute miss | 1.2% | 1.6% |
| Top 100 hours, not scaled: mean absolute miss | 3.5% | 3.6% |
| Top 100 hours one by one, not scaled: mean absolute error | 3.9% | 4.2% |
| Highest hour of the year, not scaled: mean absolute error | 4.9% | 4.0% |
| Metered top 100 hours that are also in the model's top 100: median | 85 | 80.5 |

The largest misses without scaling are New Mexico (9% low in 2023 and 10% low in 2024), Kentucky (9% and 10% low) and, in 2024, the Southwest Power Pool (9% low). In all three the year's energy is low by about as much, so the cause is the level of load and not its response to weather.
The share of a utility area in each state, rooftop solar and line losses are estimates too, and part of the gap may come from them. Vermont's peak hours are the least well placed: 57 and 46 of its top 100 hours are shared.

![Modeled and metered load in the weeks of the 2023 winter and summer peaks](figures/peak_weeks.png)

*Figure 5. Peak weeks in 2023. Gray hours are left out because of outages.*

### 6.2 State sales

Against EIA's 2023 state totals, with multipliers fitted on 2022, the mean absolute error is 1.4% for the year and 3.0% by month. The
largest annual error is North Dakota, at 10%; every other state is within 4%.

### 6.3 Cooling level

The level of cooling was tested with evidence that did not set it: how load differs between hot and mild days in the
same month. This is before the hourly correction. A ratio of 1 means that the model responds to heat as metered load does.

| Response to heat, model / metered | 2022 | 2023 |
|---|---|---|
| Cooling at the simulations' level | 0.97 | 0.98 |
| Calibrated | 1.04 | 1.06 |
| EER profiles | 1.00 | 1.00 |

**ResStock's and ComStock's cooling level is right nationally,** without any fitting to load. Calibration to sales makes load 4% to 6% too sensitive, and the hourly correction brings that down only to 4% in 2023. With cooling at AEO2025's level the ratio was about 0.67. Regions vary: calibrated load is too sensitive in Arizona (1.30 in 2023) and New Mexico (1.27), and not sensitive enough in Massachusetts (0.85) and Utah, Idaho and Wyoming (0.89). "Cooling" here includes
anything else that rises with heat.

### 6.4 Errors that remain

| Region | What is left in 2023 | Possible cause, not confirmed |
|---|---|---|
| Montana | 11% low in December, 5% high in January; the only region the correction makes worse in 2023 | Metered load ran low in November and December 2022, the one autumn fitted. With three years fitted, the correction helps in two of three held-out years |
| New Mexico | 11% below metered energy; 7% low in January, 6% high in June | One weather series for differing climates |
| Vermont | 3% low on winter mornings and in January and February, 5% high in August | Not known |
| New England outside Vermont | Up to 2% low in July, 3% to 5% high in May | Rooftop solar estimates; the correction is not allowed to follow sunshine |
| Kentucky (LG&E and KU) | 9% below metered energy | Not known |

No region was adjusted by hand to remove these.

### 6.5 Load shape against EIA-930

Hourly correlation mixes several things together. This section asks which parts of the shape are right: hours of the day, months, weekends, peaks and ramps.
It uses 2023 and 2024. **2024 is the stricter test:** no setting, multiplier or correction in this test was fitted to it. It is no longer untouched, though: the first version of this check, with 2024 in it,
showed that the daily swing was too large, and that led to the third correction in section 4.2. The size of the correction was then fitted to 2022 alone.

Metered load is EIA-930 demand, except in California and Colorado (section 3). Both series are divided by their own mean, so only shape is compared. The model is
put on the meters' basis by subtracting rooftop solar and adding losses.

| Contiguous U.S. (24 regions that do not overlap) | 2023 metered | 2023 model | 2024 metered | 2024 model |
|---|---|---|---|---|
| Load factor (mean over peak) | 0.64 | 0.63 | 0.67 | 0.67 |
| Average daily swing (highest minus lowest hour, share of mean) | 0.29 | 0.29 | 0.28 | 0.28 |
| Large 3-hour ramps (95th percentile, share of mean) | 0.17 | 0.17 | 0.17 | 0.17 |
| Weekend over weekday load | 0.94 | 0.94 | 0.95 | 0.95 |

| How close the shapes are | U.S. 2023 | U.S. 2024 | Median region 2023 | Median region 2024 |
|---|---|---|---|---|
| Hour-of-day pattern: correlation, average of four seasons | 1.000 | 0.999 | 0.998 | 0.997 |
| Hour-of-day pattern: mean error, share of mean load | 0.2% | 0.4% | 0.6% | 0.7% |
| Monthly pattern: mean error | 0.6% | 0.6% | 1.2% | 1.2% |
| Load duration curve: mean error | 0.2% | 0.2% | 0.4% | 0.5% |
| Days when the peak hour is right within one hour | 92% | 93% | 88% | 88% |

![Average winter and summer days in 2024, modeled and metered, for the U.S. and 11 regions](figures/shape_2024.png)

*Figure 6. Average day by local hour, 2024. The same figure for 2023 is [here](figures/shape_2023.png).*

**The shapes match well, and accuracy holds in 2024.** The median hourly correlation in 2024 is 0.985, against 0.984 in 2023. Median shape error rises from 3.4% to
3.8% and the top 100 hour miss from 1.2% to 1.6%. State sales errors rise from 1.4% to 2.3% a year. Part of the energy miss is growth the model does not know about: it holds data centers at
their 2023 level, and it is 7% low in Texas and 10% low in the Southwest Power Pool (SPP). EER's profiles have no 2024 weather year, so they cannot be compared.
In 2023 EER's national swing is 3% too small, and this model's 1% too large.

**The daily swing was corrected before the hourly correction existed.** The first version of this check found it 8% too large nationally in 2023 and 14% in 2024. The third correction in section 4.2 cut that to nothing in 2023 and 6% in 2024. This table is without the hourly correction, and was made before heating and cooling were moved to the simulations' level:

| | 2023 before | 2023 after | 2024 before | 2024 after |
|---|---|---|---|---|
| National swing, model against metered | +8% | 0% | +14% | +6% |
| National hour-of-day error, share of mean | 1.2% | 0.9% | 1.4% | 1.0% |
| Shape error, load-weighted over regions | 4.5% | 4.3% | 4.9% | 4.6% |
| Regions with a lower shape error | | 16 of 26 | | 17 of 26 |
| Median hourly correlation | 0.961 | 0.960 | 0.963 | 0.961 |
| Top 100 hours, mean absolute miss | 3.0% | 3.2% | 3.9% | 3.9% |

The gain is in the large regions and in the middle of the country. The cost falls on New England outside Vermont, Florida and the Northwest, where the swing was right or already too small and is now 9% to 17% too small in 2023.
The value was fitted without California, and held when each region was left out in turn. Other combinations fit 2022 almost as well: heating, plug loads, lighting, hot water and ventilation can stand in for one another.
So the total is supported by the data, but not the share of each end use. Less cooling swing helped little and was not adopted.

**What remains:**

- **National load is within 7 GW of the meters at every hour of the average day in each season of 2023 and 2024.** National load averages about 460 GW.
- **California's daily swing is 7% too large in 2023 and 14% in 2024,** against 38% and 45% without the hourly correction.
- **2024 swings too much in the sunniest and fastest changing regions:** 8% in Texas and 10% in Arizona. Load there is changing faster than a correction fitted on 2022 can follow.

| Region | Hourly correlation, 2023 / 2024 | Hour-of-day correlation, 2023 / 2024 | Daily swing 2023, metered / model | Daily swing 2024, metered / model | Load factor 2024, metered / model |
|---|---|---|---|---|---|
| PJM | 0.989 / 0.990 | 0.999 / 0.999 | 0.26 / 0.26 | 0.27 / 0.27 | 0.61 / 0.60 |
| MISO | 0.989 / 0.986 | 0.999 / 0.998 | 0.26 / 0.25 | 0.25 / 0.25 | 0.64 / 0.64 |
| Texas (ERCOT) | 0.994 / 0.991 | 0.999 / 0.998 | 0.35 / 0.36 | 0.33 / 0.36 | 0.62 / 0.60 |
| SPP | 0.989 / 0.985 | 0.998 / 0.999 | 0.29 / 0.29 | 0.28 / 0.30 | 0.61 / 0.60 |
| Florida | 0.992 / 0.988 | 0.999 / 0.999 | 0.58 / 0.58 | 0.54 / 0.55 | 0.58 / 0.56 |
| California | 0.983 / 0.979 | 0.994 / 0.979 | 0.37 / 0.40 | 0.39 / 0.45 | 0.50 / 0.49 |
| Southern Company | 0.983 / 0.983 | 0.998 / 0.997 | 0.36 / 0.36 | 0.36 / 0.38 | 0.58 / 0.56 |
| Carolinas | 0.990 / 0.990 | 0.999 / 0.999 | 0.40 / 0.40 | 0.40 / 0.40 | 0.57 / 0.57 |
| Oregon and Washington | 0.985 / 0.988 | 0.999 / 0.999 | 0.32 / 0.32 | 0.31 / 0.32 | 0.61 / 0.62 |
| TVA | 0.986 / 0.989 | 0.997 / 0.996 | 0.37 / 0.36 | 0.37 / 0.38 | 0.55 / 0.50 |
| Michigan and Wisconsin | 0.971 / 0.969 | 0.998 / 0.995 | 0.24 / 0.24 | 0.23 / 0.24 | 0.57 / 0.57 |
| New York | 0.988 / 0.986 | 0.997 / 0.997 | 0.32 / 0.33 | 0.32 / 0.33 | 0.59 / 0.58 |
| Arizona | 0.992 / 0.992 | 0.997 / 0.994 | 0.46 / 0.47 | 0.45 / 0.50 | 0.50 / 0.49 |
| New Jersey | 0.984 / 0.989 | 0.996 / 0.998 | 0.38 / 0.38 | 0.39 / 0.39 | 0.46 / 0.46 |
| Utah, Idaho and Wyoming | 0.965 / 0.979 | 0.996 / 0.997 | 0.27 / 0.27 | 0.28 / 0.28 | 0.60 / 0.58 |
| Massachusetts | 0.984 / 0.987 | 0.995 / 0.996 | 0.38 / 0.38 | 0.37 / 0.39 | 0.52 / 0.53 |
| Colorado | 0.980 / 0.978 | 0.998 / 0.998 | 0.34 / 0.35 | 0.36 / 0.38 | 0.57 / 0.57 |
| Nevada | 0.990 / 0.980 | 0.997 / 0.903 | 0.36 / 0.37 | 0.39 / 0.40 | 0.48 / 0.48 |
| Kentucky (LG&E and KU) | 0.976 / 0.978 | 0.998 / 0.996 | 0.35 / 0.32 | 0.36 / 0.34 | 0.56 / 0.57 |
| Connecticut | 0.985 / 0.987 | 0.999 / 0.998 | 0.43 / 0.44 | 0.43 / 0.43 | 0.51 / 0.52 |
| New Mexico | 0.955 / 0.951 | 0.996 / 0.995 | 0.31 / 0.32 | 0.33 / 0.34 | 0.61 / 0.61 |
| Montana | 0.883 / 0.936 | 0.994 / 0.996 | 0.24 / 0.26 | 0.25 / 0.26 | 0.66 / 0.66 |
| New Hampshire | 0.984 / 0.987 | 0.999 / 0.999 | 0.41 / 0.41 | 0.40 / 0.41 | 0.54 / 0.53 |
| Maine | 0.978 / 0.973 | 0.999 / 0.993 | 0.36 / 0.35 | 0.37 / 0.35 | 0.64 / 0.67 |
| Rhode Island | 0.985 / 0.981 | 0.998 / 0.998 | 0.40 / 0.41 | 0.40 / 0.41 | 0.49 / 0.51 |
| Vermont | 0.948 / 0.957 | 0.993 / 0.997 | 0.51 / 0.52 | 0.54 / 0.54 | 0.60 / 0.63 |

*2023 and 2024 are both outside the fit. Rhode Island's readings for 15 July 2024 are left out: load jumps by 0.6 GW at midnight and drops back at the next midnight, and no other zone of New England changes.*

Against EIA-930 as published, without the repairs, California and Colorado would score much lower; [calibration and testing](docs/calibration.md#metered-load-used-for-tests) has the evidence.

### 6.6 Extreme weather

The correction is fitted on three years but applied to 17, so it will meet weather that it has not seen. To test this, the hottest and coldest 2% of hours, by daily mean temperature, were left out of the fit and then predicted:

| Median shape error of 26 regions | No correction | Corrected, these hours held out | Corrected, these hours fitted |
|---|---|---|---|
| Coldest 2% of hours | 5.2% | 3.4% | 2.5% |
| Hottest 2% of hours | 4.8% | 2.9% | 2.2% |

Even for days outside its experience the correction is better than none in 25 of 26 regions in cold and all 26 in heat. Beyond the most extreme fitted weather it stays constant and does not extrapolate.

**Florida's cold load no longer needs a large correction.** At Christmas 2022, with almost no customers out, metered load there was 30% to 50% above an earlier version of the model overnight, and the correction had to raise load by up to 39%. With heating at the simulated level, metered load in those three days
is within about 13% of the model in every three-hour period, and the correction averages 9% below 5 °C. This still rests on few hours: about 70 below 5 °C from 2022 to 2024, against 245 in 2010 alone.

### 6.7 A single test on 2025

The model used for projections was frozen, and rules, limits and a list of meter faults were published before it was scored on 2025. [The test](docs/test_2025.md) has them and every result.

| 26 regions, 2025 | Finished model | Fitted on 2022 only | AEO2025 projection for 2025 |
|---|---|---|---|
| Median correlation | 0.988 | 0.983 | 0.988 |
| Median shape error | 3.4% | 3.8% | 3.4% |
| Top 100 hours, energy matched | 1.5% | 1.8% | 1.8% |
| National sales against EIA | −3.0% | −3.1% | −2.0% |

**The shape holds up in a year outside every fit, and all four limits set beforehand were met.** The hourly correction lowers the shape error in all 26 regions.

**Energy falls behind growth.** Sales rose 2.6% from 2024 to 2025 and the finished model 1.0%, because it knows only of new customers and vehicles. A third of the gap is in Texas.
Repeating 2024's sales gives a smaller error by state (2.3%) than the model (2.9%) or the projection (2.7%). The AEO2025 projection tested here started about 81 TWh below actual 2025 sales.

**Changed since the test:** projections now start Texas and New Mexico industry from 2025 sales (section 4.5), which closes about 25 TWh of that gap. The table above keeps the results of the frozen model. 2025 can no longer test this step.

## 7 Projections to 2050

### 7.1 Energy and peaks

![Annual energy by end use, 2025 to 2050](figures/end_use_growth.png)

*Figure 7. Annual energy with AEO2025 assumptions, 48 states and DC, average of 17 weather years.*

| TWh, 48 states and DC | 2025 | 2030 | 2035 | 2040 | 2045 | 2050 |
|---|---|---|---|---|---|---|
| Industry and rail | 1,081 | 1,111 | 1,235 | 1,347 | 1,416 | 1,479 |
| Building cooling | 631 | 651 | 653 | 687 | 715 | 744 |
| Building heating | 368 | 375 | 364 | 364 | 355 | 344 |
| Other building uses | 1,804 | 1,829 | 1,853 | 1,924 | 1,992 | 2,069 |
| Data centers | 184 | 235 | 295 | 375 | 474 | 595 |
| Vehicles | 28 | 144 | 370 | 575 | 710 | 788 |
| **Total** | **4,095** | **4,344** | **4,770** | **5,272** | **5,662** | **6,018** |

Vehicles are 40% of growth to 2050 and data centers 21%. Texas and California grow most, by 293 and 188 TWh. The country still peaks in summer in 2050, when seven states peak in winter. Seven do in 2025 as well, but not the same ones: Alabama and North Carolina move to summer, and Maine and Vermont to winter.

**Against the EER profiles in ReEDS** (48 states and DC, averages over 15 weather years):

| | 2025 TWh | 2025 summer / winter peak, GW | 2050 TWh | 2050 summer / winter peak, GW |
|---|---|---|---|---|
| This model, AEO2025 | 4,093 | 718 / 597 | 6,015 | 999 / 836 |
| The same without the hourly correction | 4,092 | 723 / 598 | 6,014 | 1,005 / 826 |
| This model, 60% of homes with heat pumps | 4,093 | 718 / 597 | 6,155 | 1,000 / 897 |
| This model, stock from EER's Current Policy scenario | 4,112 | 720 / 599 | 7,015 | 1,119 / 1,080 |
| EER baseline | 4,056 | 707 / 599 | 5,501 | 904 / 797 |
| EER IRA low (ReEDS default) | 4,094 | 710 / 608 | 6,451 | 1,004 / 992 |
| EER 100% by 2050 | 4,097 | 712 / 608 | 8,037 | 1,202 / 1,244 |

The two agree on 2025 within 1%. In 2050 this model's total lies between EER's baseline and IRA low, but for different reasons: it has 455 TWh more
transport, 370 TWh more industry and 330 TWh less data center load than the EER baseline. Its winter peak is well below IRA low's, mainly
because AEO2025 has much less electric heating. The median state's hourly correlation with IRA low falls from 0.95 in 2025 to 0.86 in 2050. EER's 2007 to 2013
hours, which are uneven by state (section 6.1), lower these correlations.

### 7.2 How the load shape changes

**Demand gets flatter, and the winter peak moves from morning to evening.** The table shows the national shape with AEO2025 assumptions, before rooftop solar, averaged over 17
weather years.

| Contiguous U.S. | 2025 | 2030 | 2035 | 2040 | 2045 | 2050 |
|---|---|---|---|---|---|---|
| Load factor | 0.65 | 0.66 | 0.67 | 0.68 | 0.69 | 0.69 |
| Average daily swing, share of mean | 0.28 | 0.28 | 0.27 | 0.27 | 0.27 | 0.27 |
| Steepest 3-hour rise of the year, share of mean | 0.23 | 0.24 | 0.23 | 0.24 | 0.24 | 0.24 |
| Load from midnight to 5 am, share of mean | 0.87 | 0.87 | 0.89 | 0.89 | 0.90 | 0.90 |
| Winter peak over summer peak | 0.85 | 0.83 | 0.84 | 0.85 | 0.85 | 0.84 |
| Weekend over weekday load | 0.94 | 0.94 | 0.94 | 0.93 | 0.93 | 0.93 |
| Usual hour of the summer peak | 4 pm | 4 pm | 4 pm | 4 pm | 4 pm | 4 pm |
| Usual hour of the winter peak | 8 am | 8 am | 7 pm | 8 pm | 8 pm | 8 pm |

*Hours are the start of the hour in Central time.*

![National load shape by planning year, and growth by end use and hour from 2025 to 2050](figures/shape_future.png)

*Figure 8. Top: average winter and summer days, relative to each year's mean. Bottom: which loads grow, hour by hour.*

**Why the total changes.** Most end uses keep the same hourly shape in every planning year. The total changes mainly because they grow at different rates. Six shapes do change:

| Load | What changes in its shape |
|---|---|
| Home heating | Homes that switch use the response of cold climate heat pumps |
| Home cooling | Insulated homes use a flatter response, for as many homes as AEO's shell index implies |
| Water heating | Heat pump water heaters use their own response, for as many homes as AEO's efficiency implies |
| Data centers | Computing stays flat. Cooling and losses shrink, and vary less with the weather, as efficient sites are added. Growth also moves to other states |
| Cars | Each state's shape is fixed. The national shape moves as adoption spreads to other states |
| Trucks and buses | The mix shifts among vans, depot trucks, long haul and buses |

**What each load does to the shape.** Each row holds one group at its 2025 level while the others grow to 2050. The difference from the first row is that group's effect.

| 2050 | Load factor | Daily swing | Night load, share of mean | Winter peak over summer peak | Winter peak hour |
|---|---|---|---|---|---|
| All growth | 0.69 | 0.27 | 0.90 | 0.84 | 8 pm |
| Without growth in vehicles | 0.67 | 0.25 | 0.88 | 0.79 | 8 am |
| Without growth in data centers | 0.68 | 0.29 | 0.89 | 0.84 | 8 pm |
| Without growth in industry | 0.68 | 0.29 | 0.90 | 0.84 | 8 pm |
| Without growth in building cooling | 0.71 | 0.26 | 0.90 | 0.89 | 8 pm |

- **Vehicles cause the largest change in timing.** Unmanaged charging is highest in the evening and overnight and lowest in the morning. It alone moves the winter peak from morning to evening.
- **Data centers and industry flatten the shape,** because they run nearly around the clock.
- **Cooling works the other way.** It adds to summer afternoons, lowers the load factor and keeps the national peak in summer.

**What makes up the peak.** Average load in the 50 highest summer and winter hours:

| GW | Summer 2025 | Summer 2050 | Winter 2025 | Winter 2050 |
|---|---|---|---|---|
| Industry and rail | 135 | 186 | 124 | 168 |
| Other building uses | 232 | 265 | 242 | 275 |
| Building heating | 4 | 4 | 234 | 185 |
| Building cooling | 331 | 383 | 10 | 14 |
| Data centers | 23 | 72 | 20 | 65 |
| Vehicles | 4 | 102 | 3 | 155 |
| **Total** | **729** | **1,012** | **632** | **862** |

Heating at the winter peak falls partly because the peak moves to the evening, when it is warmer than in the early morning.

**By Census division:**

| 2025 / 2050 | Load factor | Daily swing | Winter peak over summer peak | Winter peak hour, local |
|---|---|---|---|---|
| New England | 0.55 / 0.58 | 0.38 / 0.39 | 0.78 / 0.82 | 5 pm / 7 pm |
| Middle Atlantic | 0.58 / 0.61 | 0.29 / 0.32 | 0.80 / 0.83 | 6 pm / 9 pm |
| East North Central | 0.61 / 0.64 | 0.23 / 0.23 | 0.80 / 0.83 | 6 pm / 9 pm |
| West North Central | 0.63 / 0.65 | 0.25 / 0.26 | 0.89 / 0.89 | 8 am / 9 pm |
| South Atlantic | 0.61 / 0.65 | 0.37 / 0.33 | 0.96 / 0.85 | 7 am / 9 pm |
| East South Central | 0.60 / 0.65 | 0.33 / 0.27 | 1.00 / 0.90 | 7 am / 7 pm |
| West South Central | 0.63 / 0.68 | 0.30 / 0.26 | 0.88 / 0.84 | 7 am / 9 pm |
| Mountain | 0.61 / 0.65 | 0.31 / 0.30 | 0.70 / 0.75 | 9 am / 9 pm |
| Pacific | 0.62 / 0.67 | 0.36 / 0.36 | 0.80 / 0.84 | 9 am / 9 pm |

The load factor rises everywhere. The daily swing grows most in the Middle Atlantic and New England, where evening vehicle charging adds to an evening peak.

**Other cases:**

| | Load factor, 2025 / 2050 | Daily swing, 2025 / 2050 | Winter peak over summer peak, 2025 / 2050 |
|---|---|---|---|
| This model, 60% of homes with heat pumps | 0.65 / 0.71 | 0.28 / 0.25 | 0.85 / 0.91 |
| This model, stock from EER's Current Policy scenario | 0.66 / 0.71 | 0.28 / 0.27 | 0.85 / 0.97 |
| This model, AEO2025, on EER's states and weather years | 0.65 / 0.69 | 0.28 / 0.27 | 0.83 / 0.84 |
| EER baseline | 0.66 / 0.69 | 0.30 / 0.25 | 0.85 / 0.88 |
| EER IRA low | 0.66 / 0.72 | 0.30 / 0.24 | 0.86 / 0.99 |
| EER 100% by 2050 | 0.66 / 0.73 | 0.30 / 0.23 | 0.85 / 1.03 |

EER's profiles flatten more than this model's. One likely reason is vehicle charging. In EER's newer data [22], car charging is spread far more evenly over the day and trucks charge mostly in the afternoon; here both peak in the evening and overnight.

**How to read these changes:**

- **They depend on charging behavior.** Managed charging would change the vehicle results most (section 8.3).
- **Corrections learned today are held constant.** The swing correction applies to all of 2050's building loads, including new heat pumps. The hourly correction applies only to as much of each load as exists today. Neither applies to vehicles or data centers.
- **Metered load will look different.** These shapes are before rooftop solar. Net of solar, midday load will be lower and evening ramps steeper.
- **Behavior inside each end use is fixed.** Changes in work patterns, price response or building design are not represented.

## 8 Uncertainty in 2050

### 8.1 One assumption at a time

Each driver has a low and a high case. Six concern how much electricity is used, and their ranges come from EIA's cases, EER's baseline, a model scenario or, for cooling growth and data center efficiency, the author's judgment. Three concern the model's
own settings. National load is recomputed hour by hour, so peaks can move to other hours.

![Change in 2050 energy and peaks for each driver's low and high case](figures/sensitivity.png)

*Figure 9. Change from the central case in 2050 (6,015 TWh, summer peak 999 GW, winter peak 836 GW).*

| Driver | Low case | High case | Energy, TWh | Summer peak, GW | Winter peak, GW |
|---|---|---|---|---|---|
| Data center energy | AEO2023 Reference | EER baseline's 924 TWh | −236 / +330 | −29 / +40 | −26 / +36 |
| Data center efficiency, same computing | Every site efficient by 2050 | No better than today | −28 / +112 | −4 / +17 | −3 / +10 |
| Electric vehicles | AEO2025 Alternative Transportation | Cars and trucks each at their highest in any AEO2025 side case | −456 / +51 | −59 / +7 | −89 / +10 |
| Industrial energy | AEO2025 Low Economic Growth | AEO2025 High Economic Growth | −131 / +235 | −17 / +30 | −15 / +27 |
| Cooling growth | None after 2023 | Twice AEO2025's | −114 / +114 | −56 / +56 | −2 / +2 |
| Home heat pumps | None below the central case | 60% of homes | 0 / +141 | 0 / +1 | 0 / +62 |
| Heating shape | Exponent 0.65 | Exponent 0.80 | −4 / +9 | +1 / −1 | −11 / +23 |
| Cooling lag | Twice as long | Half as long | +1 / −1 | −27 / +17 | 0 / 0 |
| Calibration year | 2022 multipliers | None (2023 is central) | +2 / 0 | 0 / 0 | +1 / 0 |

- **Vehicles have the largest downside.** EIA's Alternative Transportation case has less than half the car charging of the Reference case.
- **Data centers have the largest upside in energy.** AEO2025's side cases barely vary them, so their range comes from outside AEO2025. It may still be too narrow: published forecasts differ widely.
- **How efficient data centers become matters less than how much computing they do.** The central case holds data center electricity at AEO2025's growth, so better cooling means more computing. This driver instead holds computing at the central case: without any improvement after 2025, it would take 112 TWh more.
- **Cooling growth has the largest upside in the summer peak,** and little effect on annual energy.
- **Home heat pumps have the largest upside in the winter peak.**
- **The model's own settings matter less than the energy assumptions,** although the length of the cooling lag moves the summer peak by up to 27 GW.

### 8.2 All assumptions together

All nine drivers were varied at once in 5,000 random draws. Each is independent:

- Eight are drawn in their own units, such as TWh of vehicles or the share of efficient sites, from a triangular distribution that peaks at the central case and ends at the low and high cases. The longer side is drawn more often. Home heat pumps have no low case, so every draw has more of them than the central case.
- The calibration year is 2022 or 2023, each in half of the draws.
- Between the central case and an end, the hourly change in load is taken as proportional. The changes of the nine drivers are then added, except that efficiency acts on however many data centers there are.

Full runs of the model with several energy drivers at their ends agree closely with this estimate:

| Change in 2050, estimate / full run | Energy, TWh | Summer peak, GW | Winter peak, GW |
|---|---|---|---|
| Data centers large and no better than today | +503 / +503 | +67 / +67 | +52 / +52 |
| All use drivers low | −953 / −953 | −163 / −163 | −134 / −134 |
| All use drivers high | +1,044 / +1,044 | +160 / +161 | +153 / +153 |

*"All use drivers" are the six that concern how much electricity is used. Home heat pumps have no low case.*

| 2050 | 5th percentile | Median | 95th percentile |
|---|---|---|---|
| Energy, TWh | 5,700 | 6,022 | 6,336 |
| Summer peak, GW | 933 | 990 | 1,046 |
| Winter peak, GW | 787 | 843 | 895 |

**This is not a probability forecast.** The ranges and distributions are choices, and the real drivers are related: for example, stronger economic growth would raise several together. The
range also excludes deep electrification, such as EER's 100% case (8,037 TWh). Policy cases should be run as scenarios, not read from this table.

In none of the draws does the average winter peak exceed the average summer peak. In 0.6% of them winter is higher in at least one of the 15 weather years. That conclusion holds only for these ranges: with EER's 100% case the country peaks in winter.

### 8.3 Weather and charging behavior

| Change in 2050 | Energy, TWh | Summer peak, GW | Winter peak, GW |
|---|---|---|---|
| Weather 1 °C warmer | +74 | +36 | −9 |
| Cars charge evenly over the day | 0 | −14 | −25 |

Year-to-year weather is a separate source of spread, and the output includes it directly: over the 15 weather years, 2050 energy ranges from 5,962 to 6,087 TWh and the
annual peak from 965 to 1,034 GW. That 69 GW spread compares with 112 GW between the 5th and 95th percentiles for all nine drivers together.

The warming case applies 1 °C to every hour at constant relative humidity. It covers heating, cooling, ventilation, water heating and data center cooling. The hourly correction is held at its original values, and the case leaves out smaller
responses in home fans, refrigeration and vehicles.

## 9 Limitations

**Buildings**
- The weather response is fitted to simulations of one weather year, 2018. More extreme weather is a straight-line extension.
- One weather series represents each state, which averages over different climates in large states.
- Better insulation changes the shape of home cooling and heat pump water heaters that of water heating. Other efficiency gains lower every hour by the same share, which matches the simulations for heating and ordinary air conditioners. Variable speed air conditioners in homes would lower peaks less than energy, and are not modeled.
- All existing electric heating in a state has one shape. Hybrid heat pumps count as full heat pumps, which overstates load in extreme cold.

**Hourly correction**
- It is learned from three years. Extreme cold is the weakest case, because the coldest storm of those years, Elliott, had to be left out from the Southeast to the northern Plains.
- It is learned from regional totals and shared by all of today's loads, so it says nothing about which end use was wrong.
- Outage records are a lower bound where a utility stopped reporting, and only emergencies named in public sources are screened. Routine demand response, such as large Texas users avoiding the hours that set their transmission charges, is still in the data and
  lowers the profiles slightly.

**Industry and schedules**
- Industrial shapes date from 2012, and the split among states rests partly on employment.
- Response to weather, such as irrigation in a dry year, is missing.

**Vehicles and data centers**
- No case has managed charging, vehicle-to-grid supply or price response.
- Trucks' weekend activity comes from counts in two states.
- Data center cooling is an engineering formula. For new efficient sites its seasonal response matches [16 Google campuses on average](docs/data_centers.md#check-against-measured-sites), but for today's plant it has not been checked against metered facilities. How fast it improves after 2030 is assumed. Growth is placed by today's project pipeline through 2050.
- Crypto mining is not separate. In Texas, where it is large, EIA's industrial sales fell by 13 TWh and commercial sales rose by 12 in the first ten months of 2026, so the split between the two is uncertain there.

**Testing**
- Only 2022 to 2024 have been tested, and only for regional totals. **No end use has been checked against submetered data,** so errors in two end uses could offset each other.
- Accuracy in 2023 says little about 2050, when vehicles and data centers are a much larger share of load.
- For counties, only data center load is produced.

## 10 Conclusions and recommended use

A model built from public end-use data follows recent hourly load closely, with a median correlation of 0.98 in years outside its fit. That is about as close as the profiles ReEDS uses today once their clock is corrected (0.99).
Its advantages are different: it shows its end uses, lets users change them, and represents demand without outages. After calibration, its largest uncertainties for 2050 are how many vehicles, data centers and heat pumps there will be and how fast cooling grows, not how the hourly shapes are fitted.

**Suited to:**
- capacity expansion and resource adequacy studies at state or larger scale that need consistent demand across many weather years
- comparing scenarios of vehicles, data centers, heating or efficiency

**Use with care:**
- the highest hours in New York and New England, where the top 100 hours are 1% to 3% low
- winter peaks in extreme cold, which rest on few fitted hours
- Montana, New Mexico and Vermont, whose seasonal shapes have known errors
- commercial heating by state

**Not suited to:**
- distribution planning, or any use below state level apart from data center load
- short-term load forecasting

The most useful next steps are a check of end uses against submetered data, which would also show which building loads swing too much, and
more years of metered load for the hourly correction.

## Appendix A: Reproducing the results

All results here can be rebuilt from public data with the scripts in this folder. The [README](README.md#run-it) lists the steps in order. Downloads total about
75 GB, mostly streamed building simulations: about 15 GB for today's buildings and 56 GB for the four retrofit packages. The rest is about 4 GB.

| Result | Script |
|---|---|
| Weather | `fetch_weather.py` |
| Hourly correction (section 4.7) | `correct.py` |
| Its tests in storms and extreme weather (sections 5.2 and 6.6) | `correct_check.py` |
| 2023 scores (section 6) | `benchmark.py`, `compare_reeds.py history`, `cooling_check.py` |
| EER's clock (section 6.1) | `compare_reeds.py history` and `compare_reeds.py clock` |
| Projections (section 7) | `project.py --scenario aeo_data_centers`, `compare_reeds.py future aeo_data_centers` |
| Tables and Figures 4 and 7 | `paper_tables.py` |
| How much is model and how much correction | `corrections.py 2023` and `corrections.py 2024` |
| Data center cooling against measured sites | `data_center_check.py` |
| Shape against EIA-930 (section 6.5) and Figure 6 | `shape_check.py 2023 2024`, and `shape_check.py 2023 --eer` for EER |
| Shape changes (section 7.2) and Figure 8 | `shape_future.py` |
| Uncertainty (section 8) and Figure 9 | `sensitivity.py`; `sensitivity.py combined` for the check against full runs |
| Figures 1 and 2 | `method_figures.py` |

Each projection folder has a `run.json` with the code version and a fingerprint of the inputs that change between fits, and the comparisons stop if any has changed since. `test_model.py` checks the published equations against the code. It needs no downloaded data. The full sequence has not been run from an empty folder on another computer.
`fetch_weather.py` was checked on one month (January 2023, all 48 states), where it matches the weather files used here.

## References

1. Murphy, C., et al. (2026). *ReEDS: Electricity demand profiles 2025* [data set, with profiles by Evolved Energy Research]. Zenodo. [doi:10.5281/zenodo.18435264](https://doi.org/10.5281/zenodo.18435264)
2. Evolved Energy Research. *Net-Zero America, Annex A2: Technical appendix to EER report*. Princeton University. [PDF](https://netzeroamerica.princeton.edu/img/NZA%20Annex%20A2%20-%20Technical%20appendix%20to%20EER%20report.pdf)
3. U.S. Energy Information Administration (2025). [*Annual Energy Outlook 2025*](https://www.eia.gov/outlooks/aeo/), including its side cases and the AEO2023 Reference case in the same data file.
4. National Renewable Energy Laboratory. [ResStock 2025 R1 and ComStock 2025 R3](https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=nrel-pds-building-stock%2F). California's businesses use ComStock 2024 R2.
5. National Renewable Energy Laboratory. [dsgrid, Electrification Futures Study data](https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=dsgrid-2018-efs%2F).
6. National Renewable Energy Laboratory. [TEMPO charging profiles on dsgrid](https://data.openei.org/s3_viewer?bucket=nrel-pds-dsgrid&prefix=tempo%2F).
7. Alternative Fuels Data Center. [Vehicle registration counts by state](https://afdc.energy.gov/vehicle-registration).
8. National Renewable Energy Laboratory. [Medium- and heavy-duty depot operations and load curves](https://data.openei.org/submissions/8280) (CC BY 4.0).
9. New York State Department of Transportation. [Continuous vehicle classification counts](https://dot.ny.gov/divisions/engineering/technical-services/data/traffic-data).
10. Oregon weigh-in-motion counts, [Table 7.10](https://rosap.ntl.bts.gov/view/dot/56275).
11. EPRI. [*Powering Intelligence*](https://www.epri.com/research/products/3002028905).
12. Lawrence Berkeley National Laboratory (2024). [*2024 United States Data Center Energy Usage Report*](https://eta-publications.lbl.gov/publications/2024-lbnl-data-center-energy-usage-report).
13. U.S. Department of Energy, Speed to Power viewer, February 2026, [archived by Christopher Dunlap](https://github.com/ctdunlap32/data-center-flexibility-resource-adequacy) (MIT license).
14. Navigant for the U.S. Department of Energy (2009). [Commercial refrigeration equipment study](https://www1.eere.energy.gov/buildings/pdfs/commercial_refrigeration_equipment_research_opportunities.pdf), Table 3-1.
15. Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999–2049. [doi:10.1002/qj.3803](https://doi.org/10.1002/qj.3803). Read from the NSF NCAR mirror on AWS.
16. U.S. Energy Information Administration. [Form EIA-861M](https://www.eia.gov/electricity/data/eia861m/) and [Form EIA-861](https://www.eia.gov/electricity/data/eia861/).
17. U.S. Energy Information Administration. [Form EIA-930, Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/).
18. California ISO. [Daily load files](https://www.caiso.com/todays-outlook).
19. FERC Form 714, from Catalyst Cooperative's [Public Utility Data Liberation project](https://docs.catalyst.coop/pudl/) (CC BY 4.0).
20. Brelsford, C., et al. *EAGLE-I recorded electricity outages* [data set]. Oak Ridge National Laboratory. [doi:10.6084/m9.figshare.24237376](https://doi.org/10.6084/m9.figshare.24237376)
21. Stull, R. (2011). Wet-bulb temperature from relative humidity and air temperature. *Journal of Applied Meteorology and Climatology*, 50(11), 2267–2269. [doi:10.1175/JAMC-D-11-0143.1](https://doi.org/10.1175/JAMC-D-11-0143.1)
22. Jones, R., Buster, G., Haley, B., Murphy, C., and Torn, M. (2026). Hourly electricity load projections for the United States under future weather and electrification scenarios. *Scientific Data*. [Article](https://www.nature.com/articles/s41597-026-08915-4) (open access), with [data](https://data.openei.org/submissions/8750).
23. Evolved Energy Research (2024). *Annual Decarbonization Perspective 2024: Technical documentation*. [PDF](https://media.evolved.energy/downloads/wix/294abc_32a1866a60e14ef7936e8ff514eb0333.pdf)
24. Lawrence Berkeley National Laboratory. [*United States Data Center Energy Usage Report: 2025 Update*](https://www.energy.gov/documents/united-states-data-center-energy-usage-report-2025-update). LBNL-2001758.
25. Google. [Data center efficiency: PUE by campus and quarter](https://www.datacenters.google/efficiency).
26. National Laboratory of the Rockies. [ESIF data center power usage effectiveness](https://data.nlr.gov/submissions/300) [data set]. [doi:10.7799/3015212](https://doi.org/10.7799/3015212) (CC BY).

The [README](README.md#sources) lists further sources used for checks.
