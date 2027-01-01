# Industry

[Overview](../METHODS.md) · [Weather response](weather_response.md) · [Homes](homes.md) · [Businesses](businesses.md) · [Data centers](data_centers.md) · **Industry** · [Transport](transport.md) · [Calibration and testing](calibration.md) · [Model or correction](corrections.md)

Industry used 1,019 TWh in 2023 in the calibrated model. **None of it depends on temperature.** It varies by season, day and hour, and repeats every year apart from the dates of weekends and holidays.

![Industry's average week before and after damping, and the season in four states](../figures/industry_shape.png)

*Left: national industrial load in 2023 by local hour of the week, before the season and calibration. Right: average load by month in EIA sales, mean of 2019 to 2023.*

## What is included

| Group | 2023 TWh | Growth from 2023 to 2050 in AEO2025 |
|---|---|---|
| Other manufacturing | 142 | 1.23 |
| Bulk chemicals | 122 | 2.36 |
| Mining, including oil and gas production | 109 | 1.05 |
| Food | 84 | 1.55 |
| Construction | 77 | 1.29 |
| Agriculture, including irrigation | 69 | 1.26 |
| Steel | 64 | 1.35 |
| Transport equipment | 60 | 1.57 |
| Refining | 55 | 0.88 |
| Paper | 49 | 0.96 |
| Computers and electronics | 44 | 2.14 |
| Fabricated metal | 38 | 1.30 |
| Light chemicals | 26 | 1.83 |
| Machinery | 23 | 1.32 |
| Aluminum | 19 | 1.03 |
| Glass | 15 | 0.82 |
| Cement | 14 | 0.95 |
| Electrical equipment | 9 | 1.25 |

Energy is after calibration, so it differs from AEO2025's own split. Outputs hold one `industrial` column; `build.py` writes the groups.

## How a profile is built

1. **National energy** is AEO2025's purchased electricity for each group. Other manufacturing is the remainder. AEO's 2024 values are used for 2023 without a change, and hydrogen production is left out.
2. **State share** is the average of two splits: dsgrid's 2012 electricity and 2023 employment (QCEW). Where employment is suppressed for confidentiality, the number of establishments stands in.
3. **Hour and day** follow dsgrid's 2012 profile for that group and state, averaged by month × day type × clock hour.
4. **Damping** cuts the swing around each month's mean to 20% (`build.DAMPING`). dsgrid assumes work schedules that metered load does not show. For example, it has steel using six times as much on weekdays as on weekends and holidays.
   Damping reduces the national week from a range of 0.56 to 1.35 times the mean to 0.91 to 1.07.
5. **Season.** The month-to-month pattern of a state's total is replaced by the state's own, averaged over five years of EIA industrial sales. It carries irrigation: Idaho's July is 1.6 times its average month.
6. **Calibration** applies one multiplier per state. The median is 1.03 in the 2022 fit and 1.00 in the 2023 fit, but in both, 10% of states are below 0.5 and 10% above 1.6, because the state split is weak.

## Equation

For state $s$, group $i$ and hour $t$ in month $m$:

```math
d_{s,i,t} = 0.2\,D_{s,i,t} + 0.8\,\bar D_{s,i,m}
\qquad
L_{s,i,t} = f_s\; d_{s,i,t}\;\frac{S_{s,m}}{\bar d_{s,m}\,/\,\bar d_{s}}
```

$D$ is the dsgrid profile scaled to the group's energy, $\bar D_{s,i,m}$ its mean in the month, and $d$ the damped load. $\bar d_{s,m}$ and $\bar d_s$ are the month's and the year's mean of the state's damped total over all groups. $S_{s,m}$ is the state's seasonal pattern in
EIA sales, with mean 1, and $f_s$ the calibration multiplier. There is no temperature term.

## 2025 to 2050

Each group grows as in AEO2025, with AEO's differences between Census divisions. With AEO2025's data centers the total rises from 1,074 TWh in 2025 to 1,470 TWh in 2050. Hourly shapes do not change, but the mix of groups does.

### Texas and New Mexico start from 2025 sales

AEO's growth by Census division missed what happened in and around the Permian Basin. In these two states all industry is multiplied by one factor in every planning year, so that 2025 equals EIA's industrial sales. AEO's growth follows from there.

```math
k_s = 1 + \frac{\max\left(0,\; E_s - L_s - \max(0,\, D_s - D_s^{\text{AEO}})\right)}{L_s}
```

$E_s$ is EIA's 2025 industrial sales, $L_s$ the model's 2025 industry before this step, $D_s$ the scenario's 2025 data center energy and $D_s^{\text{AEO}}$ that of `aeo_data_centers`. With AEO2025's data centers $k$ is 1.14 in Texas and 1.22 in New Mexico, or 25 TWh together.

**What was missing:**

| EIA sales, TWh | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|
| Texas, industry | 143.9 | 158.2 | 176.1 | 188.1 |
| Texas, commerce | 160.7 | 165.8 | 164.2 | 174.7 |

- Texas industry grew by 30 TWh from 2023 to 2025, nearly three quarters of the nation's 41. The model had it rise by 8 TWh.
- **The growth is round the clock and in the west.** From 2023 to 2025 ERCOT's Far West zone added 1.8 GW on average (30%) and its North zone 0.6 GW (41%). The lowest hours of Far West grew about as much as the average.
- ERCOT [describes Far West load](https://www.ercot.com/files/docs/2026/02/04/13-Far-West-Load-Growth-and-Transmission-Timing-Issues.pdf) as oil and gas, crypto mining and data centers, besides homes and businesses. EIA's sales do not separate them.

**Why data centers count toward the gap.** DOE's list of operating data centers includes crypto mines, which may be billed as industry. A scenario that starts from that list already has part of this load, and adding all of it again would count it twice.
EIA's classes are not stable either: in the first ten months of 2026 Texas industry fell by 13 TWh and commerce rose by 12.

**Why only two states.** Scored on 2025 with the AEO2025 projection:

| Industry set to 2025 sales in | ERCOT hourly error, not scaled | New Mexico | Median of 26 regions | State sales, mean error |
|---|---|---|---|---|
| No state | 4.9% | 10.4% | 4.9% | 2.7% |
| Texas | 2.5% | 10.4% | 4.9% | 2.6% |
| **Texas and New Mexico** | **2.5%** | **5.6%** | **4.9%** | **2.4%** |
| Every state | 2.5% | 5.6% | 5.7% | 2.5% |

In several other states, such as Virginia, Oregon and Pennsylvania, industry fell while commerce rose, which looks like customers changing class. Following EIA's industrial sales there would remove load that still exists.

**Limits.** 2025 was used to choose this step, so it cannot test it. The factor is held to 2050, and price-responsive cuts by miners are not modeled.

**Change it** with `end_uses.csv`: stock and efficiency for any group, or `all`, by state or nationally. The [README](../README.md#planning-years-and-scenarios) shows how.

## Limits

- **Real irrigation and some process loads respond to weather.** Here they follow the average season, so a dry year has no extra irrigation.
- **Schedules date from 2012,** and employment is a weak guide to where electricity is used.
- **One season for all groups in a state.** Irrigation's summer peak is spread over the state's other industries, so the state total is right but single groups are not.
- **Oil and gas electrification and crypto mining have no profile of their own.** They take the state's average industrial shape.
- **Damping is one national value,** fitted to regional load. It says nothing about any single industry.
- **On-site generation is not included.** AEO's purchased electricity and EIA's sales both leave it out.

## Code and sources

`project.py` (`industry_start`), `stock.py` (energy and group definitions), `dsgrid.py` (profiles), `build.py` (state split and damping), `calibrate.py` (season and multiplier). Data: AEO2025, dsgrid, QCEW, EIA-861M; links are in the [README](../README.md#sources).
