# Existing Renewable Resource Groups

Resource group files for existing renewable generators, used by PowerGenome via `RESOURCE_GROUPS`. These describe existing hydro, onshore wind, offshore wind, and solar resources aggregated to ReEDS balancing areas (BA).

## Method

### Wind and solar by ReEDS zone set

Run `uv run python scripts/build_wind_solar_profiles.py --plant-profile-dir <folder>`
to rebuild existing onshore wind, solar and offshore wind for every zone set in
`data/plant_region_map.csv`. Use `--metadata-only` to rebuild only the metadata
CSVs and resource group descriptors from local fleet data.

As for hydro, each technology has one descriptor, metadata CSV and profile
Parquet shared by both zone sets. Metadata has one row per `zone_set` and
`region`, and its `id` (the profile `site_id`) is the region's ReEDS
county-footprint hash, so regions with the same counties (e.g. z134 `p12` and
z90 `NV_N`) share one profile. Capacity is every modeled unit in
`data/reeds_generators_transformed.csv`, including units under construction, so
each zone set adds up to the same fleet total.

Onshore wind and solar profiles are built from per-plant hourly profiles. Each
EIA plant was modeled with NREL's **reV** and **SAM** using its own EIA-860
characteristics and the nearest WTK/HRRR (wind) or NSRDB (solar) weather site,
then calibrated to EIA-923 generation, with age degradation set to 2035 and no
curtailment. Solar values are AC output divided by AC nameplate. A region's
profile is the capacity-weighted mean of its plants' profiles. Plants without a
per-plant profile use the profile of the nearest plant of the same technology
that has one, by distance between pinned PUDL EIA-860M plant coordinates. Every
operating or testing plant has its own profile; the plants that borrow one are
under construction or planned (about 8 GW of wind and 36 GW of solar). Profiles cover weather years 2007–2013 and
2016–2023 in UTC; 2014 and 2015 are missing, as in the hydro and ReEDS
weather-year profiles.

Offshore wind profiles come from reV/SAM profiles of each offshore weather cell,
in the same weather years. They are not calibrated, because EIA has too little
offshore generation data. Offshore wind counts every modeled unit (about 6.1 GW),
like onshore wind and solar. The operating plants (Vineyard Wind 1, South Fork, the
Coastal Virginia pilot and Block Island) use the cell each was modeled in. The
other projects, under construction or planned, use the cell nearest to their
pinned PUDL EIA-860M coordinates, all within about 2 km.

Every weather year has 8,760 hours from January 1 00:00 UTC. As in the hydro and
load profiles, leap years keep February 29 and omit December 31.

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
has 8,760 hours for each of weather years 2007–2013 and 2016–2023. 2014 and
2015 are left out, matching the ReEDS weather-year profiles. Each of the two
periods is filled and smoothed separately, so smoothing never spans the gap.

Generated profile Parquets are local build outputs, published with this
collection on Zenodo.

## Files

**Resource metadata (per technology)** — `existing_<tech>_reeds_ba_metadata.csv`: existing capacity by ReEDS zone set and region, with columns `zone_set`, `region`, `capacity_mw` and `id` (the profile `site_id`, the region's county-footprint hash). Filter on `zone_set` when reading the files directly so capacity is not counted twice.

**Wind and solar profiles** — `onshore_wind.parquet`, `solar_photovoltaic.parquet` and `offshore_wind.parquet`: hourly capacity factors (`site_id`, `weather_year`, `time_index`, `value`), one site per county footprint, built as described in *Method* above.

**Hydro profiles** — `hydro_conventional.parquet` and `hydro_run_of_river.parquet`: hourly conventional and run-of-river hydro generation profiles by ReEDS balancing area for weather years 2007–2013 and 2016–2023.

**Resource group definitions** — `regional_<tech>_True.json`: PowerGenome resource group files. Each names the technology, its metadata CSV and its profile parquet; `regional_hydro_True.json` (conventional) and `regional_small_hydro_True.json` (run of river, `small: true`) each point at their matching metadata CSV and profile Parquet.

Builders write their provenance receipts (`*.sources.json`) to the sibling
`existing_resource_groups.receipts/` folder, because PowerGenome reads every JSON
file in this folder as a resource group.

## Notes

- All resources are keyed by ReEDS county footprint; PowerGenome selects existing sites by region name within the model's zone set.
- Onshore wind, solar and offshore wind cover weather years 2007–2013 and 2016–2023.
