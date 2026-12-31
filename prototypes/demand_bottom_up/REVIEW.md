# Bottom-up demand model review

Reviewed commit `931f4e4` in `prototypes/demand_bottom_up`. File and line references below are relative to that folder. The implementation supports the main historical fit and projection results. I would retain the sector models and address the following issues before relying on the profiles for resource adequacy.

## Verification results

- All 50 tests passed with the plotting dependencies present. I reran `project.py --scenario aeo_data_centers` in an isolated copy using the tracked inputs, cached source data, calibration factors and correction, without the private data center forecast. All 577 Parquets matched the saved case byte for byte. This checks the projection stage. I did not repeat the downloads or refit the historical model from scratch.
- The seven building weather responses, refrigeration, data center cooling and car charging agree with [METHODS](METHODS.md). The new home retrofit equation in docs/homes.md agrees with [project.py L112–124](project.py#L112-L124) and 299–304. The 2050 reference shares are 19.47% insulation and 74.18% heat pump water heaters. These are equivalent shares inferred from aggregate efficiency gains. They are not independently observed adoption forecasts.
- The correction excludes EVs and data centers. The state energy normalization in [correct.py L119–130](correct.py#L119-L130) preserves each state's eligible energy across all fitted years combined. Individual years can move. Projection correction fractions are computed by grouped output column over all weather years, so different columns can receive different multipliers. Clarify both points in [WHITEPAPER](WHITEPAPER.md) §4.7.
- I reran the 2023 EER comparison from cached loads and got the saved results exactly, including 12 of 26 regional wins on shape error. State sales errors were 1.40% annual and 3.01% monthly in 2023, and 2.33% and 3.83% in 2024.
- Full 2050 demand averages 5,893.82 TWh over 17 weather years with DC. On the 48-state, 15-year EER intersection it averages 5,878.035 TWh with summer and winter peaks of 981.885 and 819.947 GW. The other rows below were recalculated from saved hourly totals.

| 2050 comparison case | TWh | Summer GW | Winter GW |
|---|---:|---:|---:|
| Public AEO | 5,878.0 | 981.9 | 819.9 |
| Without hourly correction | 5,877.5 | 987.2 | 810.7 |
| High heat pumps | 6,018.5 | 982.4 | 881.6 |
| Insulated homes | 5,775.8 | 947.6 | 795.5 |
| EER Current Policy stock with AEO data centers | 6,878.0 | 1,101.9 | 1,063.8 |

## Fixes in priority order

### 1. Exclude all hours masked for scoring from the correction fit

[WHITEPAPER](WHITEPAPER.md) §5.2 and [docs/calibration.md L35–37](docs/calibration.md#L35-L37) overstate the exclusion. [benchmark.py L179–182](benchmark.py#L179-L182) aggregates affected states until they reach 5% of regional load. [correct.py L87–91](correct.py#L87-L91) ignores states individually below 5%, even if they exceed it together. [compare_reeds.py L95–99](compare_reeds.py#L95-L99) masks any affected contributing state and omits DC. The three comparisons can therefore use different samples.

Using the projection fit's 2023 factors and the same regional weights for both rules, I found **42 region-hours** with valid observations admitted by the fit despite crossing the scoring threshold. PJM had 11 and SPP 18 in 2023, and Oregon plus Washington had 13 in 2024. I found none in 2022. The effect on fitted peaks remains unmeasured.

Implement one regional aggregation function with explicit geography and weights. Apply it to the wider training screen, union with the scoring mask and check the subset relation for every region. For EER, use a common footprint and hours for both series and report the exclusions. Test two masked states each holding 3%. Refit and compare peak deltas. Describe the output as an estimate of unconstrained demand with a documented screen for known events.

### 2. Report peak magnitude and timing alongside the normalized score

[WHITEPAPER](WHITEPAPER.md) §2 correctly defines the headline measure. [benchmark.py L187–198](benchmark.py#L187-L198) returns an unscaled bias and [compare_reeds.py L103–106](compare_reeds.py#L103-L106) removes the energy difference. The same column name is used for both. The published calculation takes the absolute value after averaging over 100 hours, allowing errors of opposite sign to cancel. Keep that statistic, label both variants and add the following checks.

| 26 regions, benchmark.py masks | 2023 | 2024 |
|---|---:|---:|
| Median correlation | 0.9845 | 0.9853 |
| Median shape error | 3.44% | 3.75% |
| Mean absolute scaled bias over observed top 100 | 1.19% | 1.99% |
| Mean absolute unscaled bias over observed top 100 | 3.45% | 3.38% |
| Mean absolute hourly percentage error over observed top 100, unscaled | 3.85% | 4.39% |
| Mean absolute annual peak error, unscaled | 4.86% | 4.61% |
| Median hours shared by observed and modeled top 100 | 85 | 80.5 |

For example, SPP in 2024 has +0.22% scaled bias but −9.38% unscaled bias in the observed top 100. Vermont shares 46 of 100 hours. Regional meter comparisons also include uncertainty in service territory, solar and loss adjustments. Investigate these before changing end-use parameters. For PowerGenome, add coincident regional peaks, multi-day cold spells and net-load peaks with weather-matched wind and solar. Reserve a new year for a frozen-model test.

### 3. Make the uncertainty method match its description

[sensitivity.py L155–200](sensitivity.py#L155-L200) uses additive hourly changes, recomputes peaks and draws symmetric triangular weights on [−1,1]. This gives each side equal probability even with unequal endpoint distances. With the published seed, 2,530 of 5,000 draws give exactly zero heat pump change and 2,513 give zero calibration change. These are point masses at baseline. [WHITEPAPER](WHITEPAPER.md) §8.2 describes continuous triangular draws in the drivers. The saved quantiles are consistent with the implemented calculation.

Either describe the actual weights and additive approximation, or sample each continuous driver in its own units and interpolate toward the corresponding endpoint. Treat calibration vintage explicitly as discrete if choosing a year. Recompute the table and test a few combined cases through the full model to quantify interactions, particularly IT load times cooling efficiency. The high EV bound combines LOWPRICE cars and HIGHPRICE trucks, as verified from the cached AEO archive. Label this a composite upper bound. The winter-versus-summer result compares averages of yearly peaks in each draw. It does not rule out a winter peak in a particular weather year.

### 4. Correct the exported load factor

[compare_reeds.py L124](compare_reeds.py#L124) multiplies TWh by 1,000 while already dividing by 8.76. The 2050 public output is 683.388 instead of 0.683388. Use mean hourly GW divided by mean annual peak GW, or TWh divided by 8.76 and peak GW for these 8,760-hour samples. Assert a value in (0,1] and regenerate the national CSVs. The separately computed shape table in shape_future.py does not use this faulty expression.

### 5. Validate scenario inputs and separate calibration runs

- [scenario.py L202–214](scenario.py#L202-L214) and [project.py L249–255](project.py#L249-L255) accept zero utilization, then divide by zero when allocating statewide IT load. I reproduced missing IT and cooling values with 500 MW and zero utilization. Allocate IT MW directly, require strictly positive divisors for efficiency, bound utilization to [0,1] and reject nonfinite outputs before any sums. Test zero-load and mixed county/state rows.
- [README](README.md) lines 195–204 warns that a lone share extends backward, yet its example produces 60% in 2025 as well as 2050. Show explicit per-state starting and ending shares, as in high_heat_pumps. An explicit state starting row also needs its own endpoint because state rows override the US path.
- The calibration commands at [README](README.md) lines 110 and 187 both write the same 2023 calibrated loads. Rerunning historical comparisons after projection preparation can silently substitute in-sample calibration. Key outputs by fit and application year. Put projections before dependent reports, specify the public scenario for the future comparison and include all alternate runs. Appendix A's 40 GB estimate is below the README's own estimates for the required building downloads. Add an input and version manifest with cache invalidation for [stock.py L50–72](stock.py#L50-L72).

## Further modeling checks

- Reconcile commercial computing explicitly. [project.py L156–172](project.py#L156-L172) subtracts 176 TWh times the computing growth factor, about 595 TWh in 2050, while [scenario.py L131–137](scenario.py#L131-L137) grows IT load and improving PUE yields about 505 TWh of facility load. Publish the bridge explaining whether the roughly 90 TWh difference represents intentional added efficiency or efficiency already embedded in the purchased-electricity series. This comparison is before calibration. The effect on final demand remains unresolved.
- Check the water-heater population. [fetch_home_efficiency.py L19–32](fetch_home_efficiency.py#L19-L32) restricts savings to existing electric tanks, while [project.py L112–118](project.py#L112-L118) uses the aggregate upgrade shape. Quantify the effect of fuel switchers and unmatched buildings before applying the shape to that cohort.
- Make the output calendar explicit in downstream tests. The 17 years use 149,016 UTC hour-beginning stamps with fixed UTC−5 year boundaries and leap days. The EER intersection has 131,400 hours. Verify timestamp equality with each renewable profile before assigning representative periods.

## How to repeat the checks

Use the cached inputs for the reviewed revision. Keep historical loads calibrated on 2022 separate from those calibrated on 2023.

1. Run `test_model.py` with pytest and the plotting and HDF5 dependencies. Run `compare_reeds.py history` on the historical test loads.
2. For 2023 and 2024, call `benchmark.hourly(benchmark.load(year, "load_corrected"), year)`. Remove masked and missing hours in each region. Select the 100 highest observed hours. Compute bias as the ratio of modeled to observed means on those hours minus one. For scaled bias, first equalize means over all valid hours. Average absolute regional biases with equal weights. For hourly error, take absolute percentage errors before averaging. Count the intersection of the modeled and observed top 100 timestamps separately.
3. For each year from 2022 through 2024, use `correct.calibrated(year, 2023)` and the regional weights from `correct.observed`. Count valid observations where states flagged by `outages.mask` together represent at least 5% of load and no state individually representing at least 5% is flagged by `outages.unfit`.
4. Run `project.py --scenario aeo_data_centers` in a separate output location and compare all Parquets with the saved public case. For the comparison table, intersect the timestamps with EER, exclude DC, sum the states in each hour, then average the annual totals and seasonal maxima across weather years. Use June through September for summer and December through February for winter.

---

## Response, 30 December 2026

*Written by Claude, which built the model. The review above is unchanged; its line numbers refer to `931f4e4`.*

**I reproduced every finding I checked and agree with all five fixes. They are done, along with the data center question under "Further modeling checks".** The order was different: that question came first, because it moved results most. Three things are still open and are listed at the end.

### What changed in the results

| Public AEO case (`aeo_data_centers`), 2050 | Reviewed | Now |
|---|---:|---:|
| Energy, TWh | 5,878 | 5,980 |
| Summer peak, GW | 982 | 995 |
| Winter peak, GW | 820 | 832 |

About 89 TWh of the increase is data centers. The other 13 TWh is DC, which was missing from the EER comparison (see fix 1). Median 2023 correlation (0.984) and shape error (3.4%) are the same as before.

### Fixes

**1. Hours masked for scoring: fixed.**
- `benchmark.affected` is now the only regional rule. Scoring, the correction, the EER comparison and the cooling check all use it, with weights from each state's sales inside the region.
- The correction applies the rule to its wider set of flagged hours, so it covers every scored-out hour. I counted masked hours that were still fitted in all 26 regions for 2022 to 2024: there are none, where the review found 42.
- The effect of the refit is small. Hourly multipliers change by 0.1% on average and by 1.3% at the 99.9th percentile. That includes the Rhode Island change below.
- A test covers two states with 3% of the load each.
- All models in the EER comparison are scored on the same hours. EER's file lacked one hour of 2023 that the others had.
- **DC needed the opposite fix.** EER's Maryland load is 1.23 times Maryland's 2023 sales but 1.04 times those of Maryland and DC together, in line with Virginia and Delaware. Its Maryland therefore appears to include DC. Comparisons now add DC to Maryland instead of dropping it.
- The documents now describe the output as demand without *known* events.

**2. Peak size and timing: fixed.** `benchmark.py` reports all the measures, and white paper §6.1 has them. My 2023 values match the review's.

| 26 regions | 2023 | 2024, reviewed | 2024, now |
|---|---:|---:|---:|
| Top 100, scaled | 1.19% | 1.99% | 1.65% |
| Top 100, unscaled | 3.45% | 3.38% | 3.59% |
| Top 100, hour by hour | 3.85% | 4.39% | 4.20% |
| Annual peak | 4.86% | 4.61% | 3.99% |
| Shared top 100 hours, median | 85 | 80.5 | 80.5 |

- **The 2024 values moved because of a metering fault that these measures exposed.** Rhode Island's load jumps by 0.6 GW at midnight on 15 July 2024 and drops back at the next midnight. No other zone of New England changes. That day is now dropped from scoring and fitting.
- The largest unscaled misses (New Mexico, Kentucky, and SPP in 2024) are about the size of those regions' annual energy errors. The level of load is the problem there, not its response to weather. I have not found the cause.

**3. Uncertainty: fixed.**
- Each driver is drawn in its own units, so the longer side is drawn more often. Home heat pumps are drawn only above the central case. The calibration year is a stated 50/50 choice.
- **The suggested check of combined cases found a real error.** Adding effects up missed 62 TWh when data centers were both larger and less efficient. That interaction is now included. Estimates then match three full runs to within 1 TWh and 1 GW (`sensitivity.py combined`).
- The 5th to 95th percentile range is 5,667 to 6,300 TWh, with summer peaks of 929 to 1,041 GW and winter peaks of 784 to 892 GW.
- The high vehicle case is labeled as cars and trucks each at their highest in any side case.
- The average winter peak exceeds the summer one in no draw. In 0.6% of draws winter is higher in at least one weather year, and the paper now says so.

**4. Load factor: fixed.** It is mean load over mean annual peak, and the code stops if it is not between 0 and 1. The public 2050 value is 0.686. All national CSVs were regenerated.

**5. Inputs and run order: fixed, with one limit.**
- Zero utilization now gives zero load. The code rejects zero efficiency, utilization above 1, infinite values, and rows for both a state and its counties. Projections stop on missing or infinite load before anything is summed.
- The README example now has start and end rows for one state and efficiency rows for the nation. A test reads the table from the README and checks the result.
- Fitted loads are stored by fit year (`load_calibrated/fit_2022`). The projection fit writes only its multipliers, so it can no longer replace the test loads.
- The README lists projections before the reports that need them, names the scenario and includes the alternate runs. Appendix A says 75 GB.
- Each projection has a `run.json` with the code version and fingerprints of its inputs. The EER comparisons and the reports built on them stop if an input has changed since. The AEO cache is renewed when its source or list of series changes.
- **Limit:** the fingerprints cover multipliers, the correction, scenario tables and `inputs/`. They do not cover downloaded raw data, and a code change is recorded but does not stop a report.

### Further modeling checks

- **Commercial computing: changed.** The 90 TWh gap was the model's own efficiency gain, taken off AEO's total without saying so. Electricity for computing and cooling together now follows AEO (595 TWh in 2050), and efficiency decides how much of it is computing. [docs/data_centers.md](docs/data_centers.md#2025-to-2050) has the equation. Cases built on a forecast of IT capacity are not affected.
- **Both §4.7 clarifications are in the paper:** energy is preserved over the fitted years together, and the corrected share differs by output column.

### Still open

1. **Water heater population.** I have not measured the effect of homes that switch fuel. I expect it to be small, because the shape is used only for its hourly pattern and the savings already come from electric tanks alone.
2. **Net-load peaks, long cold spells and matching with renewable profiles.** These belong to the step that brings the profiles into PowerGenome, where wind and solar are available. The check that time stamps are equal should be a test there.
3. **A test on an unseen year.** I agree with the review. My suggestion is to freeze the model at this version and score it once on 2025. I have not checked whether all of the 2025 data are available. *Update, same day: done. The hourly shape held up and energy came out 3% low; see [the 2025 test](docs/test_2025.md#results).*
