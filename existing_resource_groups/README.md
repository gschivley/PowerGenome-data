# Existing Renewable Resource Groups

Resource group files for existing renewable generators, used by PowerGenome via `RESOURCE_GROUPS`. These describe existing hydro, onshore wind, offshore wind, and solar resources aggregated to ReEDS balancing areas (BA).

## Method

Generation profiles for existing wind and solar resources were generated with NREL's **reV** framework and the **SAM** (System Advisor Model) engine, using the Wind Integration National Dataset Toolkit (WTK) for wind and the National Solar Radiation Database (NSRDB) for solar. For each existing facility the nearest NREL weather site was used, and hourly weather data were retrieved for weather years 2007–2013. The site-specific SAM technology configurations used were:

- **Existing solar** — PVWatts v8, single-axis tracking, standard modules, DC/AC ratio 1.34, 2 MW per site, inverter efficiency 96%, total system losses ≈16%.
- **Existing onshore wind** — Vestas V82-1.65 MW turbine (rotor diameter 82 m, hub height 80 m), representative of the older existing onshore fleet, modeled as a 32-turbine, 52.8 MW farm.
- **Existing offshore wind** — NREL Reference 12 MW turbine (rotor diameter 214 m, hub height 137 m) modeled as a 32-turbine, 384 MW farm.

**Hydro (conventional and run-of-river)** was not simulated with reV: hourly profiles are based on monthly generation within each balancing area, with resources categorized by ReEDS hydro technology (see `scripts/transform_reeds_generators.py`), interpolated to hourly and smoothed with a 1-week window.

Monthly capacity factors are derived from PUDL `out_eia__monthly_generators.parquet`. Only generators with `prime_mover_code = 'HY'` are used (pumped-storage `'PS'` and co-located thermal generators are excluded, since they report negative or non-hydro net generation that would corrupt the hydro profile). The hours-in-month divisor is computed as the true calendar-month length, so December (and every month) gets a valid non-zero capacity factor.

Generators with no reported generation in a month (NULL in PUDL) are left out of that month's capacity factor, instead of counting their capacity as zero output. Every site gets all 84 months of 2007–2013:

- **Reported** (most sites): the site's own 2007–2013 data. If at least 75% of months are reported, a missing month uses the site's mean for that calendar month.
- **Later years**: if a site's plants came online or started reporting after 2007–2013, each calendar month uses the same plants' mean capacity factor for 2014–2025, repeated in every weather year. These sites have no year-to-year variation. Run-of-river **p32** and **p108** use this method.
- **Donor**: if a site has no usable data at all, it uses the capacity-weighted monthly capacity factor of same-type sites in the same state (or nationally if there are none). No current site needs this.

The build fails if any site in the metadata is missing a full, non-zero 8,760-hour series for each weather year. PowerGenome runs the same coverage check.

Because the profiles are built from the PUDL `nightly` parquet, the exact numbers depend on the snapshot fetched at build time; the 2026.11.24 profiles were built from the nightly available on 2026-11-24.

All resulting hourly profiles are aggregated to ReEDS balancing areas. Existing resource capacity by ReEDS BA is carried in the `existing_<tech>_reeds_ba_metadata.csv` files.

## Files

**Resource metadata (per technology)** — `existing_<tech>_reeds_ba_metadata.csv`: existing capacity by ReEDS balancing area, one row per site, with columns `region`, `capacity_mw` and `id` (the profile `site_id`; offshore wind also has `notes`).

**Hydro metadata (per hydro type)** — `existing_hydro_conventional_reeds_ba_metadata.csv` and `existing_hydro_run_of_river_reeds_ba_metadata.csv`: operating capacity of each hydro type by ReEDS balancing area, summed from `data/reeds_generators_transformed.csv` (technologies `Conventional Hydroelectric` and `Run of River Hydroelectric`) and mapped with `data/plant_region_map.csv` by `scripts/build_hydro_profiles.py`. Each file lists exactly the regions (`id`) that have a profile in the matching hydro profile parquet. These replace the earlier shared `existing_hydro_reeds_ba_metadata.csv`, which listed every hydro region for both groups with combined capacities that did not match either type.

**Hourly generation profiles (per technology)** — `existing_<tech>_reeds_ba_profiles_20250513_tidy.parquet` and `existing_osw_profiles_tidy.parquet`: hourly generation profiles for existing renewables by ReEDS balancing area, generated as described in *Method* above.

**Hydro profiles** — `hydro_conventional_2007_2013.parquet` and `hydro_run_of_river_2007_2013.parquet`: hourly conventional and run-of-river hydro generation profiles by ReEDS balancing area for weather years 2007–2013.

**Resource group definitions** — `regional_<tech>_True.json`: PowerGenome resource group files. Each names the technology, its metadata CSV and its profile parquet; `regional_hydro_True.json` (conventional) and `regional_small_hydro_True.json` (run of river, `small: true`) share `existing_hydro_reeds_ba_metadata.csv` and point at the matching hydro profile parquet.

## Notes

- All resources are keyed by ReEDS balancing area; join to PowerGenome model regions through the balancing-area hierarchy.
- The wind and solar weather years span 2007–2013; profile vintage is 2025-05-13.
