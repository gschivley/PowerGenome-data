# Existing Renewable Resource Groups

Resource group files for existing renewable generators, used by PowerGenome via `RESOURCE_GROUPS`. These describe existing hydro, onshore wind, offshore wind, and solar resources aggregated to ReEDS balancing areas (BA).

## Method

Generation profiles for existing wind and solar resources were generated with NREL's **reV** framework and the **SAM** (System Advisor Model) engine, using the Wind Integration National Dataset Toolkit (WTK) for wind and the National Solar Radiation Database (NSRDB) for solar. For each existing facility the nearest NREL weather site was used, and hourly weather data were retrieved for weather years 2007–2013. The site-specific SAM technology configurations used were:

- **Existing solar** — PVWatts v8, single-axis tracking, standard modules, DC/AC ratio 1.34, 2 MW per site, inverter efficiency 96%, total system losses ≈16%.
- **Existing onshore wind** — Vestas V82-1.65 MW turbine (rotor diameter 82 m, hub height 80 m), representative of the older existing onshore fleet, modeled as a 32-turbine, 52.8 MW farm.
- **Existing offshore wind** — NREL Reference 12 MW turbine (rotor diameter 214 m, hub height 137 m) modeled as a 32-turbine, 384 MW farm.

### Hydro by ReEDS zone set

Run `uv run python scripts/build_hydro_profiles.py --all-zone-sets` to rebuild
hydro for every zone set in `data/plant_region_map.csv`. Use `--zone-set z90` or
`--zone-set z134` to select one. The default is z134. Use `--metadata-only` to
rebuild the CSVs and resource group descriptors from local fleet data.

The builder writes z134 hydro to `existing_resource_groups/` and z90 hydro to
`existing_resource_groups_z90/`. Use the matching hydro directory in PowerGenome’s `RESOURCE_GROUPS` and
`RESOURCE_GROUP_PROFILES` settings. Each directory has separate conventional and
run-of-river metadata, descriptors and profile Parquets. The metadata totals
come from the modeled generator fleet, assigned using the selected zone map.

Monthly capacity factors use the pinned PUDL v2026.11.0 EIA generator data.
Only conventional hydro prime movers with reported generation contribute.
At mixed-type plants, the builder matches monthly rows by generator ID to
assign generation to the correct hydro type. It fills missing historical
months using the same region's monthly averages, 2014–2025 data, or same-type
donors in the state or nationally. It then repeats monthly values hourly,
applies a one-week smoothing window, and checks that each metadata site
has 8,760 hours for each of weather years 2007–2013.

Generated profile Parquets are local build outputs. The z90 directory is a
hydro-only resource group and is outside the existing z134 Zenodo collection.

## Files

**Resource metadata (per technology)** — `existing_<tech>_reeds_ba_metadata.csv`: existing capacity by ReEDS balancing area, one row per site, with columns `region`, `capacity_mw` and `id` (the profile `site_id`; offshore wind also has `notes`).

**Hourly generation profiles (per technology)** — `existing_<tech>_reeds_ba_profiles_20250513_tidy.parquet` and `existing_osw_profiles_tidy.parquet`: hourly generation profiles for existing renewables by ReEDS balancing area, generated as described in *Method* above.

**Hydro profiles** — `hydro_conventional_2007_2013.parquet` and `hydro_run_of_river_2007_2013.parquet`: hourly conventional and run-of-river hydro generation profiles by ReEDS balancing area for weather years 2007–2013.

**Resource group definitions** — `regional_<tech>_True.json`: PowerGenome resource group files. Each names the technology, its metadata CSV and its profile parquet; `regional_hydro_True.json` (conventional) and `regional_small_hydro_True.json` (run of river, `small: true`) each point at their matching metadata CSV and profile Parquet.

## Notes

- All resources are keyed by ReEDS balancing area; join to PowerGenome model regions through the balancing-area hierarchy.
- The wind and solar weather years span 2007–2013; profile vintage is 2025-05-13.
