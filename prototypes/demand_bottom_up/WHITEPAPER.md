# Hourly electricity demand by state, 2025 to 2050: a bottom-up model with weather response

Working paper, December 2026. Prototype: nothing here feeds the PowerGenome data release yet.

## Abstract

Capacity expansion and resource adequacy models need hourly electricity demand for future years, under many weather years, with
new loads such as electric vehicles and data centers in it. This paper documents an open model that builds that demand from end
uses for the 48 contiguous states and the District of Columbia. Annual energy comes from the U.S. Energy Information
Administration's Annual Energy Outlook 2025 (AEO2025). Hourly shapes come from building simulations, industrial profiles and
vehicle data, and heating, cooling, vehicle charging and data center cooling respond to each hour's weather. The model is calibrated to monthly state
electricity sales in 2022 and checked against 2023 and 2024 metered load in 26 regions, with hours of widespread outages left out.

The median hourly correlation is 0.960 and the median shape error is 4.9% of mean load. The demand profiles that the ReEDS model uses,
from Evolved Energy Research (EER), are closer: 0.987 and 3.2% once a one-hour error in their time stamps is corrected, and 0.957 and 5.5% as published. EER's profiles
appear to be fitted to the test year's own load; this model was fitted to the year before.
In 2024, a year to which no setting was fitted, the median correlation is 0.961. The average daily pattern matches national metered load with a correlation of 0.99, and its swing is right in 2023 and 6% too large in 2024.
With AEO2025's assumptions, demand grows from 4,055 TWh in 2025 to 5,991 TWh in 2050, and the summer peak from 714 to
1,004 GW. Load becomes flatter, and vehicle charging moves the winter peak from morning to evening. When eight main assumptions vary together over ranges chosen partly from EIA's own cases, the middle 90% of 2050 results is 5,650 to
6,280 TWh, with a summer peak of 940 to 1,050 GW. Vehicle adoption, data centers and cooling growth matter more than the fitted shape settings.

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
users cannot see or change the end uses inside them. The fullest public description of EER's method is an annex to Princeton's Net-Zero America
study [2].

This model has three aims: to use public inputs, to let users change stock and efficiency assumptions in simple tables, and to represent demand as it
would be without outages. This paper describes the method, tests it, and gives results to 2050 with a range.

Each sector has its own document with full equations, settings and limits: [homes](docs/homes.md), [businesses](docs/businesses.md), [data centers](docs/data_centers.md), [industry](docs/industry.md) and [transport](docs/transport.md).
[METHODS.md](METHODS.md) is the overview, and the [README](README.md) covers operation and scenario tables.

## 2 Scope and definitions

| Item | Definition |
|---|---|
| Area | 48 contiguous states and DC. Comparisons with EER leave out DC, which its files do not have |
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
hours, also after scaling.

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
| Test load | EIA-930 hourly demand [17]; California ISO load [18]; FERC Form 714 for Colorado [19] |
| Outages | ORNL EAGLE-I customers without power, by county [20] |

**Weather.** Each state has 2 to 8 points, placed by grouping its counties into population clusters. State weather is the population-weighted mean of
ERA5 at those points.

**Test load needed repair in two states.** EIA-930 demand for California is stamped an hour late from mid-May 2022 and counts batteries
charging as demand. For Colorado's largest utility it is only net interchange for a week of early 2023, and it gains unexplained midday load from
June 2023. The test therefore uses California ISO's own load and the utility's FERC filing. [Calibration and testing](docs/calibration.md#metered-load-used-for-tests) has the evidence.

## 4 Method

### 4.1 Structure

Load for state $s$, end use $u$ and hour $t$ is an annual energy spread by an hourly shape:

```math
L_{s,u,t} = E_u \;\cdot\; \sigma_{s,u} \;\cdot\; h_{s,u,t} \;\cdot\; f_{s,u} \;\cdot\; g_{s,u,y}
```

| Term | Meaning | Source |
|---|---|---|
| $E_u$ | National energy, 2023 | AEO2025, moved from 2024 with customer counts and degree days |
| $\sigma_{s,u}$ | State share | Simulations, dsgrid, employment, registrations or EPRI |
| $h_{s,u,t}$ | Hourly shape | Weather response or schedule |
| $f_{s,u}$ | Calibration multiplier | Monthly EIA sales |
| $g_{s,u,y}$ | Growth to planning year $y$ | AEO2025 or a scenario table |

Shapes are of two kinds. *Weather-driven* shapes are functions of the hour's weather. *Schedule-driven* shapes are averages by month, day
type and clock hour. In 2023, weather-driven end uses are 36% of energy but 55% of load in the 50 highest summer hours.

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

- *Heating levels off in extreme cold.* Heating is raised to the power 0.7 around its mean, at constant energy.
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
give a national average of 1.42 in 2023, near LBNL's 1.4. Growth follows AEO2025 nationally. It is placed by state and county according to projects under
construction (90% of capacity counted) and planned (20%).

### 4.4 Vehicles

Cars follow TEMPO's charging profiles by clock hour. Vans, trucks and buses charge while parked at depots, and half of long-haul energy is charged on the road.
Weekend activity follows highway counts for trucks and fleet records for buses. Energy per mile depends on the mean temperature of the last 24 hours: 30% higher at 0 °C and 10% higher at 32 °C than
in mild weather. Charging is unmanaged: it does not respond to prices or grid conditions.

### 4.5 Industry and rail

The 18 industrial groups use dsgrid's profiles at 20% of their swing, because metered load does not show the strong weekday schedules those profiles assume. Each state's
seasonal pattern comes from five years of EIA industrial sales, which brings in irrigation. Industry and rail do not respond to an individual hour's weather.

### 4.6 Planning years

The calibrated 2023 model is run on every weather year, and each end use then grows as in AEO2025, with AEO's differences between Census divisions. AEO's
assumed warming is divided out using its own degree days, so results have historical weather only. Homes that switch to heat pumps use a separate response, fitted to
simulations of cold climate heat pumps.

## 5 Calibration and testing

### 5.1 Calibration

Each state's residential and commercial sales have three multipliers: heating, cooling and everything else. Industry has one. They are
fitted to monthly EIA sales, pulled toward each sector's overall factor, and limited to between 0.4 and 2.5 (0.05 to 10 for industry). Rooftop solar and energy lost to outages are first added back to
sales. Benchmarks use multipliers fitted on 2022. Projections use multipliers fitted on 2023.

The corrections are large. In the 2022 fit the median state needs 1.6 times the initial home heating and 1.7 times the initial home cooling. Nationally, calibration
raises cooling to 1.46 times AEO's level. Section 6.3 tests that level separately.

**Some multipliers are at their limits.** In the 2023 fit, 22 of the 294 building multipliers sit at the minimum or maximum: 9 for heating, 12 for cooling and one for everything
else. Examples are home heating in Vermont and New Hampshire, and all three commercial multipliers in Iowa. A multiplier at a limit
means that the inputs for that state cannot be reconciled with its sales within a plausible range.

**Some are not stable between years.** The change from the 2022 fit to the 2023 fit:

| Multiplier | Median change | 90th percentile |
|---|---|---|
| Home heating | 12% | 23% |
| Home cooling | 3% | 11% |
| Other home uses | 3% | 6% |
| Commercial heating | 15% | 51% |
| Commercial cooling | 8% | 28% |
| Other commercial uses | 3% | 10% |
| Industry | 2.5% | 10% |

Commercial heating is small (57 TWh in 2023), and monthly sales identify it poorly. Its state values deserve little confidence.

### 5.2 Outages

Matching metered load in a severe storm would teach the model that storms reduce demand. Any hour with more than 2% of a state's customers without power is
excluded from fitting and scoring, along with the 6 hours on each side. Load shedding in Winter Storm Elliott (December 2022) is excluded by hand.

![A Maine storm: metered load falls, modeled demand does not](figures/storm_maine.png)

*Figure 3. Maine, December 2023. The gap between model and meter in the gray period is demand that was not served.*

### 5.3 What the 2023 test does and does not show

The six national shape settings and California's exception were chosen on 2022 hourly load, and the multipliers in the test were fitted on 2022 sales. The model's 2023 load was therefore not fitted
to 2023 hourly load. Three qualifications apply:

- **2023 was not untouched.** Errors in both years were examined while developing the model, and that work led to corrections in how each region is matched to its meters: its mix of sectors, its solar and
  the choice of load data. The corrections rest on outside evidence and apply equally to EER's profiles, but a year never examined is a stricter test. Section 6.5 adds 2024.
- **Some inputs describe 2023,** including employment, customer counts and vehicle registrations.
- **Regions overlap.** New Jersey is inside PJM, and Michigan and Wisconsin are inside MISO. Without the two smaller regions the medians are 0.963 and 4.8%.

The 26 regions cover 98% of electricity sales in the 48 states and DC. Coverage is weakest in Wyoming (56%), Colorado (70%) and South Dakota (76%).

## 6 Accuracy in 2023 and 2024

### 6.1 Hourly load

| 26 regions | Median correlation | Median shape error | Mean absolute miss, top 100 hours |
|---|---|---|---|
| This model before calibration | 0.906 | 8.0% | 14.4% |
| This model | 0.960 | 4.9% | 3.2% |
| EER profiles from ReEDS, clock corrected | 0.987 | 3.2% | 1.6% |
| EER profiles from ReEDS, as published | 0.957 | 5.5% | 1.7% |

**EER's profiles are closer to 2023 load than this model.** With their clock corrected they have the higher correlation in 24 of 26 regions, the lower shape error in 23 and the smaller miss in the top 100 hours in 19.
This model has the lower shape error only in California, Vermont and Arizona. EER is furthest ahead in the correlation for Michigan and Wisconsin.

**The two are not tested on equal terms.** EER's method reconciles its profiles to past metered load [2], and its 2023 weather year appears to be fitted to 2023 itself: it falls with metered load during
storm outages. In the Maine storm of Figure 3, metered load averaged 77% of its level a week earlier and EER's 79%, against 96% for this model. This model was calibrated on 2022, the year before the test. A fair test of EER
would need a year outside its fit, and none is published. EER's profiles are used here as the mean of their 2021 and 2025 planning years.

**EER's hours are stamped late.** The data record says that stamps mark the end of the hour in UTC−6. Read that way, weather years 2016 to 2023 run one hour behind metered load. Moving them one hour earlier
raises the median 2023 correlation from 0.957 to 0.987; moving them one hour later lowers it to 0.898. This model's own best match to the meters is with no shift. The same offset appears in all three EER cases and in the 2021, 2025 and 2050 planning
years. This paper therefore moves 2016 to 2023 one hour earlier in every comparison. Weather years 2007 to 2013 have no hourly meter data here to test them. Against this model they range by state from about two hours late to two hours early, and they are left
as published. Both findings are the author's inference; the data's publishers have not confirmed them.

![Correlation and shape error by region for this model and EER](figures/accuracy_2023.png)

*Figure 4. 2023 scores by region, largest load first. EER's clock is corrected.*

| Region | Mean load, GW | Annual energy, model against metered | Correlation, model / EER | Shape error, model / EER | Top 100 hours, model / EER |
|---|---|---|---|---|---|
| PJM | 89.5 | −0.2% | 0.974 / 0.993 | 3.4% / 2.0% | −1.1% / +0.9% |
| MISO | 72.5 | +3.9% | 0.980 / 0.996 | 2.9% / 1.4% | −1.8% / +0.5% |
| Texas (ERCOT) | 51.0 | −1.7% | 0.986 / 0.995 | 4.0% / 2.3% | −1.0% / +2.0% |
| SPP | 31.9 | −5.9% | 0.983 / 0.995 | 3.3% / 1.8% | +1.5% / −0.1% |
| Florida | 30.0 | +0.9% | 0.985 / 0.989 | 5.1% / 4.1% | −4.3% / −1.0% |
| California | 29.5 | −3.2% | 0.934 / 0.818 | 8.3% / 12.8% | +2.9% / −3.5% |
| Southern Company | 26.1 | −0.4% | 0.980 / 0.997 | 4.1% / 1.5% | +0.5% / −0.8% |
| Carolinas | 24.9 | +2.3% | 0.981 / 0.998 | 4.0% / 1.4% | −0.1% / −0.2% |
| Oregon and Washington | 18.7 | +1.8% | 0.966 / 0.998 | 4.0% / 1.1% | −2.1% / −0.0% |
| TVA | 18.0 | +2.9% | 0.976 / 0.997 | 4.2% / 1.5% | −0.4% / −1.7% |
| Michigan and Wisconsin | 17.7 | +5.0% | 0.926 / 0.992 | 5.6% / 1.7% | −2.9% / −1.0% |
| New York | 16.8 | +0.9% | 0.961 / 0.983 | 4.7% / 3.2% | −3.0% / +0.6% |
| Arizona | 9.3 | −0.4% | 0.981 / 0.976 | 6.4% / 6.7% | +0.8% / −0.7% |
| New Jersey | 8.6 | +3.5% | 0.958 / 0.988 | 6.9% / 3.9% | −2.5% / +1.3% |
| Utah, Idaho and Wyoming | 7.9 | −4.7% | 0.952 / 0.985 | 4.6% / 2.7% | +1.4% / −3.6% |
| Massachusetts | 5.9 | +4.7% | 0.945 / 0.958 | 6.8% / 6.1% | −10.5% / +0.6% |
| Colorado | 4.9 | −3.0% | 0.960 / 0.968 | 4.9% / 4.2% | +2.0% / −1.3% |
| Nevada | 4.4 | +4.7% | 0.982 / 0.983 | 4.8% / 4.6% | −2.8% / −0.6% |
| Kentucky (LG&E and KU) | 4.1 | −8.2% | 0.969 / 0.992 | 4.6% / 2.5% | −1.5% / +0.9% |
| Connecticut | 3.0 | +10.2% | 0.957 / 0.982 | 6.5% / 4.3% | −5.1% / +0.6% |
| New Mexico | 1.7 | −10.6% | 0.928 / 0.958 | 7.7% / 5.7% | +5.6% / +2.4% |
| Montana | 1.4 | −2.8% | 0.937 / 0.970 | 4.9% / 3.1% | +0.7% / −0.7% |
| New Hampshire | 1.3 | +0.7% | 0.934 / 0.976 | 6.8% / 4.2% | −4.8% / −0.2% |
| Maine | 1.3 | +5.0% | 0.926 / 0.956 | 6.1% / 5.2% | −4.2% / +2.0% |
| Rhode Island | 0.9 | +10.1% | 0.939 / 0.993 | 8.0% / 2.7% | −9.6% / +1.7% |
| Vermont | 0.5 | +10.1% | 0.868 / 0.929 | 11.5% / 19.5% | −9.8% / +13.3% |

*Annual energy is before scaling. EER's clock is corrected. The other measures are defined in section 2.*

![Modeled and metered load in the weeks of the 2023 winter and summer peaks](figures/peak_weeks.png)

*Figure 5. Peak weeks in 2023. Gray hours are left out because of outages.*

### 6.2 State sales

Against EIA's 2023 state totals, with multipliers fitted on 2022, the mean absolute error is 1.5% for the year and 3.1% by month. The
largest annual error is North Dakota, at 10%; every other state is within 4%.

### 6.3 Cooling level

Calibration raises cooling well above AEO's estimate, so it was tested with evidence that did not set it: how load differs between hot and mild days in the
same month. A ratio of 1 means that the model responds to heat as metered load does.

| Response to heat, model / metered | 2022 | 2023 |
|---|---|---|
| Cooling at AEO's level | 0.68 | 0.67 |
| Calibrated | 1.01 | 1.00 |
| EER profiles | 1.00 | 1.00 |

The calibrated level is supported nationally. Regions vary: Arizona is too sensitive (1.19 in 2023), while Massachusetts (0.79) and Utah, Idaho and Wyoming (0.87) are not sensitive enough. "Cooling" here includes
anything else that rises with heat.

### 6.4 Errors that remain

| Region | What is left | Possible cause, not confirmed |
|---|---|---|
| Vermont | 5% to 9% low in December to February; 13% to 15% high in May | Small hydro that lowers metered load in spring |
| Michigan and Wisconsin | 4% to 6% low from midnight to 4 am | Pumping at the Ludington storage plant |
| New Mexico | 11% below metered energy; high on summer evenings | One weather series for differing climates |
| Maine, New Hampshire, Rhode Island, Massachusetts | 2% to 12% low on summer mornings | Not known |
| California | 6% to 8% high from 5 to 9 pm | Not known |
| Montana | 2% to 7% low in July and August | Not known |

These were left in place. Adjusting each region's daily shape would shrink them, but only by fitting the model to its own test.

### 6.5 Load shape against EIA-930

Hourly correlation mixes several things together. This section asks which parts of the shape are right: hours of the day, months, weekends, peaks and ramps.
It uses 2023 and 2024. **2024 is the stricter test:** no setting or multiplier was fitted to it. It is no longer untouched, though: the first version of this check, with 2024 in it,
showed that the daily swing was too large, and that led to the third correction in section 4.2. The size of the correction was then fitted to 2022 alone.

Metered load is EIA-930 demand, except in California and Colorado (section 3). Both series are divided by their own mean, so only shape is compared. The model is
put on the meters' basis by subtracting rooftop solar and adding losses.

| Contiguous U.S. (24 regions that do not overlap) | 2023 metered | 2023 model | 2024 metered | 2024 model |
|---|---|---|---|---|
| Load factor (mean over peak) | 0.64 | 0.64 | 0.67 | 0.65 |
| Average daily swing (highest minus lowest hour, share of mean) | 0.29 | 0.29 | 0.27 | 0.29 |
| Large 3-hour ramps (95th percentile, share of mean) | 0.17 | 0.18 | 0.17 | 0.18 |
| Weekend over weekday load | 0.94 | 0.94 | 0.96 | 0.96 |

| How close the shapes are | U.S. 2023 | U.S. 2024 | Median region 2023 | Median region 2024 |
|---|---|---|---|---|
| Hour-of-day pattern: correlation, average of four seasons | 0.990 | 0.989 | 0.977 | 0.976 |
| Hour-of-day pattern: mean error, share of mean load | 0.9% | 1.0% | 2.1% | 2.1% |
| Monthly pattern: mean error | 0.8% | 1.0% | 1.6% | 1.9% |
| Load duration curve: mean error | 0.2% | 0.4% | 1.1% | 1.2% |
| Days when the peak hour is right within one hour | 82% | 88% | 80% | 81% |

![Average winter and summer days in 2024, modeled and metered, for the U.S. and 11 regions](figures/shape_2024.png)

*Figure 6. Average day by local hour, 2024. The same figure for 2023 is [here](figures/shape_2023.png).*

**The shapes match well, and accuracy holds in 2024.** The median hourly correlation in 2024 is 0.961, against 0.960 in 2023. Median shape error rises from 4.9% to
5.5% and the top 100 hour miss from 3.2% to 3.9%. State sales errors rise from 1.5% to 2.6% a year. Part of the energy miss is growth the model does not know about: it holds data centers at
their 2023 level, and it is 6% low in Texas and 9% low in the Southwest Power Pool (SPP). EER's profiles have no 2024 weather year, so they cannot be compared.
In 2023 EER's national swing is 3% too small, and this model's is right.

**The daily swing was corrected.** The first version of this check found it 8% too large nationally in 2023 and 14% in 2024. The third correction in section 4.2 cuts that to nothing in 2023 and 6% in 2024:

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

- **Load still falls too early on winter nights.** The model is 12 GW low around midnight in winter 2023 and 17 GW in 2024, against 15 to 24 GW before. On summer evenings it is up to 11 GW high in 2023 and 23 GW in 2024. National load averages about
  460 GW.
- **California's daily shape is the weakest.** Its swing is 36% too large in 2023 and 46% in 2024: too low at midday and too high in the evening. A comparison of sunny and cloudy days
  suggests that meters there see about 20% less rooftop solar than is subtracted here. The same method gives implausible answers in other states, so this is a lead, not a finding.
- **Michigan and Wisconsin** still swing 24% too much in 2023 and 34% in 2024.

| Region | Hourly correlation, 2023 / 2024 | Hour-of-day correlation, 2023 / 2024 | Daily swing 2023, metered / model | Daily swing 2024, metered / model | Load factor 2024, metered / model |
|---|---|---|---|---|---|
| PJM | 0.976 / 0.980 | 0.985 / 0.988 | 0.26 / 0.28 | 0.27 / 0.30 | 0.61 / 0.58 |
| MISO | 0.980 / 0.976 | 0.989 / 0.988 | 0.26 / 0.27 | 0.25 / 0.28 | 0.64 / 0.64 |
| Texas (ERCOT) | 0.986 / 0.984 | 0.983 / 0.983 | 0.35 / 0.33 | 0.33 / 0.33 | 0.62 / 0.60 |
| SPP | 0.983 / 0.969 | 0.983 / 0.984 | 0.28 / 0.31 | 0.27 / 0.31 | 0.60 / 0.57 |
| Florida | 0.985 / 0.985 | 0.992 / 0.989 | 0.58 / 0.49 | 0.54 / 0.48 | 0.58 / 0.59 |
| California | 0.934 / 0.939 | 0.916 / 0.903 | 0.37 / 0.51 | 0.39 / 0.57 | 0.50 / 0.46 |
| Southern Company | 0.980 / 0.978 | 0.986 / 0.986 | 0.36 / 0.38 | 0.36 / 0.41 | 0.58 / 0.55 |
| Carolinas | 0.981 / 0.982 | 0.981 / 0.984 | 0.40 / 0.39 | 0.40 / 0.40 | 0.57 / 0.54 |
| TVA | 0.976 / 0.977 | 0.959 / 0.953 | 0.37 / 0.37 | 0.37 / 0.40 | 0.55 / 0.53 |
| Oregon and Washington | 0.966 / 0.960 | 0.980 / 0.978 | 0.32 / 0.29 | 0.31 / 0.29 | 0.61 / 0.63 |
| Michigan and Wisconsin | 0.926 / 0.918 | 0.980 / 0.977 | 0.24 / 0.30 | 0.23 / 0.31 | 0.57 / 0.60 |
| New York | 0.961 / 0.958 | 0.979 / 0.976 | 0.32 / 0.30 | 0.32 / 0.32 | 0.59 / 0.56 |
| Arizona | 0.981 / 0.984 | 0.966 / 0.967 | 0.46 / 0.48 | 0.45 / 0.52 | 0.50 / 0.45 |
| New Jersey | 0.958 / 0.972 | 0.967 / 0.972 | 0.40 / 0.37 | 0.40 / 0.38 | 0.45 / 0.44 |
| Utah, Idaho and Wyoming | 0.952 / 0.961 | 0.948 / 0.955 | 0.27 / 0.26 | 0.28 / 0.28 | 0.60 / 0.56 |
| Massachusetts | 0.945 / 0.954 | 0.954 / 0.955 | 0.38 / 0.34 | 0.37 / 0.36 | 0.52 / 0.57 |
| Colorado | 0.960 / 0.948 | 0.984 / 0.987 | 0.34 / 0.35 | 0.36 / 0.39 | 0.57 / 0.52 |
| Nevada | 0.982 / 0.971 | 0.975 / 0.890 | 0.36 / 0.34 | 0.39 / 0.38 | 0.48 / 0.47 |
| Kentucky (LG&E and KU) | 0.969 / 0.971 | 0.983 / 0.982 | 0.35 / 0.34 | 0.36 / 0.36 | 0.56 / 0.55 |
| Connecticut | 0.957 / 0.961 | 0.975 / 0.978 | 0.43 / 0.36 | 0.43 / 0.37 | 0.51 / 0.52 |
| New Mexico | 0.928 / 0.909 | 0.954 / 0.950 | 0.31 / 0.35 | 0.33 / 0.37 | 0.61 / 0.57 |
| Montana | 0.937 / 0.938 | 0.988 / 0.987 | 0.24 / 0.26 | 0.25 / 0.27 | 0.66 / 0.64 |
| New Hampshire | 0.934 / 0.941 | 0.952 / 0.950 | 0.41 / 0.36 | 0.40 / 0.38 | 0.54 / 0.52 |
| Maine | 0.926 / 0.940 | 0.962 / 0.967 | 0.36 / 0.30 | 0.37 / 0.32 | 0.64 / 0.65 |
| Rhode Island | 0.939 / 0.930 | 0.948 / 0.944 | 0.40 / 0.35 | 0.40 / 0.36 | 0.36 / 0.53 |
| Vermont | 0.868 / 0.882 | 0.929 / 0.946 | 0.51 / 0.54 | 0.54 / 0.56 | 0.60 / 0.64 |

*Rhode Island's 2024 metered load factor is low because its meter reads 2.4 GW on 15 July. No other day passes 1.8 GW, so this is probably a data error.*

Against EIA-930 as published, without the repairs, the hour-of-day correlation in 2024 is 0.64 for California instead of 0.92 and 0.96 for Colorado instead of 0.99. For the U.S. it is 0.985 instead of 0.987.

## 7 Projections to 2050

### 7.1 Energy and peaks

![Annual energy by end use, 2025 to 2050](figures/end_use_growth.png)

*Figure 7. Annual energy with AEO2025 assumptions, 48 states and DC, average of 17 weather years.*

| TWh, 48 states and DC | 2025 | 2030 | 2035 | 2040 | 2045 | 2050 |
|---|---|---|---|---|---|---|
| Industry and rail | 1,054 | 1,084 | 1,205 | 1,314 | 1,382 | 1,444 |
| Building cooling | 602 | 621 | 623 | 655 | 682 | 709 |
| Building heating | 327 | 333 | 324 | 323 | 315 | 305 |
| Other building uses | 1,872 | 1,898 | 1,922 | 1,997 | 2,067 | 2,147 |
| Data centers | 184 | 235 | 296 | 377 | 476 | 598 |
| Vehicles | 28 | 147 | 377 | 586 | 724 | 803 |
| **Total** | **4,067** | **4,318** | **4,747** | **5,252** | **5,646** | **6,006** |

Vehicles are 40% of growth to 2050 and data centers 21%. Texas and California grow most, by 286 and 192 TWh. The country still peaks in summer in 2050; six states peak in winter,
against five in 2025.

**Against the EER profiles in ReEDS** (48 states, averages over 15 weather years):

| | 2025 TWh | 2050 TWh | 2050 summer peak, GW | 2050 winter peak, GW |
|---|---|---|---|---|
| This model, AEO2025 | 4,055 | 5,991 | 1,004 | 816 |
| This model, 60% of homes with heat pumps | 4,055 | 6,119 | 1,005 | 872 |
| This model, stock from EER's Current Policy scenario | 4,074 | 6,991 | 1,126 | 1,056 |
| EER baseline | 4,056 | 5,501 | 904 | 797 |
| EER IRA low (ReEDS default) | 4,094 | 6,451 | 1,004 | 992 |
| EER 100% by 2050 | 4,097 | 8,037 | 1,202 | 1,244 |

The two agree on 2025 within 1%. In 2050 this model's total lies between EER's baseline and IRA low, but for different reasons: it has 468 TWh more
transport, 336 TWh more industry and 326 TWh less data center load than the EER baseline. Its winter peak is well below IRA low's, mainly
because AEO2025 has much less electric heating. The median state's hourly correlation with IRA low falls from 0.94 in 2025 to 0.84 in 2050. EER's 2007 to 2013
hours, which are uneven by state (section 6.1), lower these correlations.

### 7.2 How the load shape changes

**Demand gets flatter, and the winter peak moves from morning to evening.** The table shows the national shape with AEO2025 assumptions, before rooftop solar, averaged over 17
weather years.

| Contiguous U.S. | 2025 | 2030 | 2035 | 2040 | 2045 | 2050 |
|---|---|---|---|---|---|---|
| Load factor | 0.65 | 0.66 | 0.67 | 0.68 | 0.68 | 0.68 |
| Average daily swing, share of mean | 0.29 | 0.28 | 0.27 | 0.27 | 0.27 | 0.27 |
| Steepest 3-hour rise of the year, share of mean | 0.23 | 0.24 | 0.23 | 0.24 | 0.24 | 0.24 |
| Load from midnight to 5 am, share of mean | 0.86 | 0.87 | 0.88 | 0.89 | 0.90 | 0.90 |
| Winter peak over summer peak | 0.83 | 0.81 | 0.82 | 0.82 | 0.83 | 0.82 |
| Weekend over weekday load | 0.94 | 0.94 | 0.94 | 0.93 | 0.93 | 0.93 |
| Usual hour of the summer peak | 4 pm | 4 pm | 4 pm | 4 pm | 4 pm | 4 pm |
| Usual hour of the winter peak | 8 am | 8 am | 7 pm | 8 pm | 8 pm | 8 pm |

*Hours are the start of the hour in Central time.*

![National load shape by planning year, and growth by end use and hour from 2025 to 2050](figures/shape_future.png)

*Figure 8. Top: average winter and summer days, relative to each year's mean. Bottom: which loads grow, hour by hour.*

**Why the total changes.** Most end uses keep the same hourly shape in every planning year. The total changes mainly because they grow at different rates. Four shapes do change:

| Load | What changes in its shape |
|---|---|
| Home heating | Homes that switch use the response of cold climate heat pumps |
| Data centers | Computing stays flat. Cooling changes only if a scenario changes cooling type or efficiency, or as growth moves to other states |
| Cars | Each state's shape is fixed. The national shape moves as adoption spreads to other states |
| Trucks and buses | The mix shifts among vans, depot trucks, long haul and buses |

**What each load does to the shape.** Each row holds one group at its 2025 level while the others grow to 2050. The difference from the first row is that group's effect.

| 2050 | Load factor | Daily swing | Night load, share of mean | Winter peak over summer peak | Winter peak hour |
|---|---|---|---|---|---|
| All growth | 0.68 | 0.27 | 0.90 | 0.82 | 8 pm |
| Without growth in vehicles | 0.66 | 0.26 | 0.88 | 0.77 | 8 am |
| Without growth in data centers | 0.67 | 0.29 | 0.89 | 0.82 | 8 pm |
| Without growth in industry | 0.67 | 0.29 | 0.89 | 0.82 | 8 pm |
| Without growth in building cooling | 0.71 | 0.26 | 0.90 | 0.86 | 8 pm |

- **Vehicles cause the largest change in timing.** Unmanaged charging is highest in the evening and overnight and lowest in the morning. It alone moves the winter peak from morning to evening.
- **Data centers and industry flatten the shape,** because they run nearly around the clock.
- **Cooling works the other way.** It adds to summer afternoons, lowers the load factor and keeps the national peak in summer.

**What makes up the peak.** Average load in the 50 highest summer and winter hours:

| GW | Summer 2025 | Summer 2050 | Winter 2025 | Winter 2050 |
|---|---|---|---|---|
| Industry and rail | 133 | 182 | 121 | 163 |
| Other building uses | 243 | 277 | 250 | 285 |
| Building heating | 4 | 3 | 208 | 161 |
| Building cooling | 324 | 379 | 9 | 14 |
| Data centers | 23 | 76 | 20 | 64 |
| Vehicles | 4 | 105 | 3 | 155 |
| **Total** | **730** | **1,022** | **610** | **841** |

Heating at the winter peak falls partly because the peak moves to the evening, when it is warmer than in the early morning.

**By Census division:**

| 2025 / 2050 | Load factor | Daily swing | Winter peak over summer peak | Winter peak hour, local |
|---|---|---|---|---|
| New England | 0.53 / 0.56 | 0.35 / 0.39 | 0.69 / 0.76 | 6 pm / 9 pm |
| Middle Atlantic | 0.56 / 0.59 | 0.29 / 0.33 | 0.75 / 0.79 | 9 am / 9 pm |
| East North Central | 0.61 / 0.64 | 0.27 / 0.26 | 0.80 / 0.82 | 9 am / 9 pm |
| West North Central | 0.63 / 0.65 | 0.27 / 0.27 | 0.86 / 0.86 | 8 am / 9 pm |
| South Atlantic | 0.61 / 0.64 | 0.37 / 0.33 | 0.86 / 0.79 | 7 am / 9 pm |
| East South Central | 0.59 / 0.63 | 0.35 / 0.29 | 0.93 / 0.83 | 7 am / 7 pm |
| West South Central | 0.63 / 0.67 | 0.30 / 0.26 | 0.87 / 0.81 | 7 am / 9 pm |
| Mountain | 0.59 / 0.64 | 0.33 / 0.31 | 0.68 / 0.72 | 8 am / 9 pm |
| Pacific | 0.64 / 0.67 | 0.32 / 0.36 | 0.76 / 0.82 | 9 am / 9 pm |

The load factor rises everywhere. The daily swing grows in New England, the Middle Atlantic and the Pacific, where evening vehicle charging adds to an evening peak.

**Other cases:**

| | Load factor, 2025 / 2050 | Daily swing, 2025 / 2050 | Winter peak over summer peak, 2025 / 2050 |
|---|---|---|---|
| This model, 60% of homes with heat pumps | 0.65 / 0.70 | 0.29 / 0.26 | 0.83 / 0.88 |
| This model, stock from EER's Current Policy scenario | 0.65 / 0.71 | 0.29 / 0.28 | 0.82 / 0.95 |
| This model, AEO2025, on EER's states and weather years | 0.65 / 0.68 | 0.29 / 0.27 | 0.81 / 0.81 |
| EER baseline | 0.66 / 0.70 | 0.30 / 0.25 | 0.85 / 0.88 |
| EER IRA low | 0.66 / 0.72 | 0.30 / 0.24 | 0.86 / 0.99 |
| EER 100% by 2050 | 0.66 / 0.73 | 0.30 / 0.23 | 0.85 / 1.04 |

EER's profiles flatten more than this model's. One known reason is that EER charges trucks evenly around the clock.

**How to read these changes:**

- **They depend on charging behavior.** Managed charging would change the vehicle results most (section 8.3).
- **The swing correction is held constant.** It was fitted to today's building loads and is applied to 2050's, including new heat pumps. It is not applied to vehicles or data centers.
- **Metered load will look different.** These shapes are before rooftop solar. Net of solar, midday load will be lower and evening ramps steeper.
- **Behavior inside each end use is fixed.** Changes in work patterns, price response or building design are not represented.

## 8 Uncertainty in 2050

### 8.1 One assumption at a time

Each driver has a low and a high case. Five concern how much electricity is used, and their ranges come from EIA's cases, EER's baseline, a model scenario or, for cooling growth, the author's judgment. Three concern the model's
own settings. National load is recomputed hour by hour, so peaks can move to other hours.

![Change in 2050 energy and peaks for each driver's low and high case](figures/sensitivity.png)

*Figure 9. Change from the central case in 2050 (5,991 TWh, summer peak 1,004 GW, winter peak 816 GW).*

| Driver | Low case | High case | Energy, TWh | Summer peak, GW | Winter peak, GW |
|---|---|---|---|---|---|
| Data center energy | AEO2023 Reference | EER baseline's extra 326 TWh | −237 / +326 | −30 / +41 | −25 / +35 |
| Electric vehicles | AEO2025 Alternative Transportation | Highest AEO2025 side case | −464 / +52 | −60 / +7 | −88 / +10 |
| Industrial energy | AEO2025 Low Economic Growth | AEO2025 High Economic Growth | −128 / +229 | −16 / +29 | −14 / +26 |
| Cooling growth | None after 2023 | Twice AEO2025's | −108 / +108 | −55 / +55 | −2 / +2 |
| Home heat pumps | None below the central case | 60% of homes | 0 / +128 | 0 / 0 | 0 / +57 |
| Heating shape | Exponent 0.65 | Exponent 0.80 | −4 / +8 | +1 / −1 | −9 / +19 |
| Cooling lag | Twice as long | Half as long | 0 / 0 | −27 / +15 | 0 / 0 |
| Calibration year | 2022 multipliers | None (2023 is central) | +16 / 0 | −10 / 0 | +16 / 0 |

- **Vehicles have the largest downside.** EIA's Alternative Transportation case has less than half the car charging of the Reference case.
- **Data centers have the largest upside in energy.** AEO2025's side cases barely vary them, so their range comes from outside AEO2025. It may still be too narrow: published forecasts differ widely.
- **Cooling growth has the largest effect on the summer peak,** and little effect on annual energy.
- **Home heat pumps have the largest upside in the winter peak.**
- **The model's own settings matter less than the energy assumptions,** although the length of the cooling lag moves the summer peak by up to 27 GW.

### 8.2 All assumptions together

All eight drivers were varied at once in 5,000 random draws. Each is independent, with a triangular distribution that peaks at the central case and ends at the low and high cases.

| 2050 | 5th percentile | Median | 95th percentile |
|---|---|---|---|
| Energy, TWh | 5,654 | 5,983 | 6,276 |
| Summer peak, GW | 938 | 996 | 1,050 |
| Winter peak, GW | 762 | 822 | 867 |

**This is not a probability forecast.** The ranges and distributions are choices, and the real drivers are related: for example, stronger economic growth would raise several together. The
range also excludes deep electrification, such as EER's 100% case (8,037 TWh). Policy cases should be run as scenarios, not read from this table.

In none of the draws does the winter peak exceed the summer peak. That conclusion holds only for these ranges: with EER's 100% case the country peaks in winter.

### 8.3 Weather and charging behavior

| Change in 2050 | Energy, TWh | Summer peak, GW | Winter peak, GW |
|---|---|---|---|
| Weather 1 °C warmer | +75 | +35 | −8 |
| Cars charge evenly over the day | 0 | −14 | −21 |

Year-to-year weather is a separate source of spread, and the output includes it directly: over the 15 weather years, 2050 energy ranges from 5,932 to 6,059 TWh and the
annual peak from 965 to 1,042 GW. That 77 GW spread compares with 112 GW between the 5th and 95th percentiles for all eight drivers together.

The warming case applies 1 °C to every hour at constant relative humidity. It covers heating, cooling, ventilation, water heating and data center cooling, but leaves out smaller
responses in home fans, refrigeration and vehicles.

## 9 Limitations

**Buildings**
- The weather response is fitted to simulations of one weather year, 2018. More extreme weather is a straight-line extension.
- One weather series represents each state, which averages over different climates in large states.
- All existing electric heating in a state has one shape. Hybrid heat pumps count as full heat pumps, which overstates load in extreme cold.

**Industry and schedules**
- Industrial shapes date from 2012, and the split among states rests partly on employment.
- Response to weather, such as irrigation in a dry year, is missing.

**Vehicles and data centers**
- Car charging is about 2% above AEO2025's energy because of a known error in how its profiles are averaged: 16 TWh too high in 2050, 0.3% of the total.
- No case has managed charging, vehicle-to-grid supply or price response.
- Trucks' weekend activity comes from counts in two states.
- Data center cooling is an engineering formula that has not been checked against metered facilities. Growth is placed by today's project pipeline through 2050.
- Crypto mining is not separate.

**Testing**
- Only 2022 to 2024 have been tested, and only for regional totals. **No end use has been checked against submetered data,** so errors in two end uses could offset each other.
- Accuracy in 2023 says little about 2050, when vehicles and data centers are a much larger share of load.
- For counties, only data center load is produced.

## 10 Conclusions and recommended use

A model built from public end-use data follows recent hourly load closely, with a median correlation of 0.96, but not as closely as the profiles ReEDS uses today once their clock is corrected (0.99).
Its advantages are different: it shows its end uses, lets users change them, and represents demand without outages. After calibration, its largest uncertainties for 2050 are how many vehicles, data centers and heat pumps there will be and how fast cooling grows, not how the hourly shapes are fitted.

**Suited to:**
- capacity expansion and resource adequacy studies at state or larger scale that need consistent demand across many weather years
- comparing scenarios of vehicles, data centers, heating or efficiency

**Use with care:**
- the highest hours in New England and New Mexico, where the top 100 hours miss by 4% to 10%
- ramps and overnight load in single regions: the daily swing is right nationally to within 6%, but too large in California and in Michigan and Wisconsin, and too small in New England and Florida
- California, Vermont, Michigan and Wisconsin, whose daily or seasonal shapes have known errors
- commercial heating by state

**Not suited to:**
- distribution planning, or any use below state level apart from data center load
- short-term load forecasting

The most useful next steps are a check of end uses against submetered data, which would also show which building loads swing too much, a fix for California's daily shape, and hourly data for the Ludington plant to test the
explanation for Michigan and Wisconsin.

## Appendix A: Reproducing the results

All results here can be rebuilt from public data with the scripts in this folder. The [README](README.md#run-it) lists the steps in order. Downloads total about
40 GB, mostly streamed building simulations.

| Result | Script |
|---|---|
| Weather | `fetch_weather.py` |
| 2023 scores (section 6) | `benchmark.py`, `compare_reeds.py history`, `cooling_check.py` |
| EER's clock (section 6.1) | `compare_reeds.py history` and `compare_reeds.py clock` |
| Projections (section 7) | `project.py --scenario aeo_data_centers`, `compare_reeds.py future aeo_data_centers` |
| Tables and Figures 4 and 7 | `paper_tables.py` |
| Shape against EIA-930 (section 6.5) and Figure 6 | `shape_check.py 2023 2024`, and `shape_check.py 2023 --eer` for EER |
| Shape changes (section 7.2) and Figure 8 | `shape_future.py` |
| Uncertainty (section 8) and Figure 9 | `sensitivity.py` |
| Figures 1 and 2 | `method_figures.py` |

`test_model.py` checks the published equations against the code. It needs no downloaded data. The full sequence has not been run from an empty folder on another computer.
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

The [README](README.md#sources) lists further sources used for checks.
