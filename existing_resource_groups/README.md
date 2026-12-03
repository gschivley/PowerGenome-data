# Existing Renewable Resource Groups

Resource group files for existing renewable generators, used by PowerGenome via `RESOURCE_GROUPS`. These describe existing hydro, onshore wind, offshore wind, and solar resources aggregated to ReEDS balancing areas (BA).

## Method

Generation profiles for existing wind and solar resources were generated with NREL's **reV** framework and the **SAM** (System Advisor Model) engine, using the Wind Integration National Dataset Toolkit (WTK) for wind and the National Solar Radiation Database (NSRDB) for solar. For each existing facility the nearest NREL weather site was used, and hourly weather data were retrieved for weather years 2007–2013. The site-specific SAM technology configurations used were:

- **Existing solar** — PVWatts v8, single-axis tracking, standard modules, DC/AC ratio 1.34, 2 MW per site, inverter efficiency 96%, total system losses ≈16%.
- **Existing onshore wind** — Vestas V82-1.65 MW turbine (rotor diameter 82 m, hub height 80 m), representative of the older existing onshore fleet, modeled as a 32-turbine, 52.8 MW farm.
- **Existing offshore wind** — NREL Reference 12 MW turbine (rotor diameter 214 m, hub height 137 m) modeled as a 32-turbine, 384 MW farm.

### Hydro by ReEDS zone set

Run `uv run python scripts/build_hydro_profiles.py` to rebuild hydro for every zone
set in `data/plant_region_map.csv`. Use `--metadata-only` to rebuild the CSVs and
resource group descriptors from local fleet data.

Both zone sets share one pair of descriptors (`regional_hydro_True.json` and
`regional_small_hydro_True.json`), metadata CSVs and profile Parquets. Each metadata
CSV has one row per `zone_set` and `region`. Its `id`, the profile `site_id`, is the
region's ReEDS county-footprint hash from `data/reeds_zone_geography.csv`. Regions
with the same counties in different zone sets (e.g. z134 `p12` and z90 `NV_N`)
share one profile. If their profiles would differ, which happens only when a site
borrows donor data, the first zone set's is kept and the builder warns.

PowerGenome selects existing sites by region name. Current zone sets never reuse a
name, so its region filter picks only the model's zone set. If a future zone set
reuses a name, the builder warns, and PowerGenome must filter the metadata on
`zone_set`. When reading the files directly, filter metadata on `zone_set` so
capacity is not counted twice. The metadata totals come from the modeled generator
fleet, assigned using each zone set's map.

Monthly capacity factors use the pinned PUDL v2026.11.0 EIA generator data.
Only conventional hydro prime movers with reported generation contribute.
At mixed-type plants, the builder matches monthly rows by generator ID to
assign generation to the correct hydro type. It fills missing historical
months using the same region's monthly averages, 2014–2025 data, or same-type
donors in the state or nationally. It then repeats monthly values hourly,
applies a one-week smoothing window, and checks that each metadata site
has 8,760 hours for each of weather years 2007–2013 and 2015–2023. 2014 is
left out, matching the gap in the ReEDS weather-year profiles. Each of the two
periods is filled and smoothed separately, so smoothing never spans the gap.
The file names keep their original `2007_2013` suffix so existing resource
group settings still resolve.

Generated profile Parquets are local build outputs, published with this
collection on Zenodo. Existing wind and solar groups are z134 only.

## Files

**Resource metadata (per technology)** — `existing_<tech>_reeds_ba_metadata.csv`: existing capacity by ReEDS balancing area, one row per site, with columns `region`, `capacity_mw` and `id` (the profile `site_id`; offshore wind also has `notes`, and hydro has `zone_set`).

**Hourly generation profiles (per technology)** — `existing_<tech>_reeds_ba_profiles_20250513_tidy.parquet` and `existing_osw_profiles_tidy.parquet`: hourly generation profiles for existing renewables by ReEDS balancing area, generated as described in *Method* above.

**Hydro profiles** — `hydro_conventional_2007_2013.parquet` and `hydro_run_of_river_2007_2013.parquet`: hourly conventional and run-of-river hydro generation profiles by ReEDS balancing area for weather years 2007–2013 and 2015–2023.

**Resource group definitions** — `regional_<tech>_True.json`: PowerGenome resource group files. Each names the technology, its metadata CSV and its profile parquet; `regional_hydro_True.json` (conventional) and `regional_small_hydro_True.json` (run of river, `small: true`) each point at their matching metadata CSV and profile Parquet.

## Notes

- All resources are keyed by ReEDS balancing area; join to PowerGenome model regions through the balancing-area hierarchy.
- The wind and solar weather years span 2007–2013; profile vintage is 2025-05-13.
