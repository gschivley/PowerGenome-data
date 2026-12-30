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

Each group grows as in AEO2025, with AEO's differences between Census divisions. The total rises from 1,047 TWh in 2025 to 1,435 TWh in 2050. Hourly shapes do not change, but the mix of groups does.

**Change it** with `end_uses.csv`: stock and efficiency for any group, or `all`, by state or nationally. The [README](../README.md#planning-years-and-scenarios) shows how.

## Limits

- **Real irrigation and some process loads respond to weather.** Here they follow the average season, so a dry year has no extra irrigation.
- **Schedules date from 2012,** and employment is a weak guide to where electricity is used.
- **One season for all groups in a state.** Irrigation's summer peak is spread over the state's other industries, so the state total is right but single groups are not.
- **Damping is one national value,** fitted to regional load. It says nothing about any single industry.
- **On-site generation is not included.** AEO's purchased electricity and EIA's sales both leave it out.

## Code and sources

`stock.py` (energy and group definitions), `dsgrid.py` (profiles), `build.py` (state split and damping), `calibrate.py` (season and multiplier). Data: AEO2025, dsgrid, QCEW, EIA-861M; links are in the [README](../README.md#sources).
