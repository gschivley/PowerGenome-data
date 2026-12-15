# Renewable Resource Profiles

Hourly generation profiles for new-build renewable resources, used by PowerGenome via `RESOURCE_GROUP_PROFILES`. This folder holds one parquet per technology plus the site-mapping files that join profiles to Princeton capacity areas.

## Method

Profiles were generated with NREL's **reV** framework and the **SAM** (System Advisor Model) engine.

**Site selection.** A 10 km × 10 km grid was generated over the contiguous United States. Princeton solar capacity areas (CPAs) were assigned to the nearest grid point, and each grid point was matched to the nearest NSRDB weather site (GID). For wind, each wind CPA was matched to the nearest weather site (GID). Hourly weather data were retrieved for those sites.

**Weather years.** 2007–2013 and 2016–2023, the 15 weather years of the ReEDS load and profiles. 2014 and 2015 are not included.

| Technology | 2007–2013 weather | 2016–2023 weather |
| --- | --- | --- |
| Utility-scale solar | NSRDB v4 | NSRDB v4 |
| Onshore wind | WTK-CONUS | BC-HRRR (NOAA HRRR bias-corrected to WTK) |
| Offshore wind | WTK-CONUS | BC-HRRR |

Each technology uses the same SAM settings for every weather year. The 2016–2023 onshore wind and all solar and offshore profiles were run with reV 0.17.1 and PySAM 7.0.0; the 2007–2013 onshore wind profiles are the original July 2024 runs (reV 0.9.2, PySAM 4.1.0).

**Simulation.** For each weather year and site, reV executed SAM's PVWatts v8 model (solar) or wind power model (wind) to produce an hourly capacity-factor profile per site:

- **Utility-scale solar** — PVWatts v8, single-axis tracking with bifacial modules (bifaciality 0.7), DC/AC ratio 1.34, 5 MW per site, total system losses 14.08%. NSRDB 30-minute data are averaged to hourly.
- **Onshore wind** — NREL Reference 5.5 MW turbine (rotor diameter 175 m, hub height 115 m) modeled as a 32-turbine, 176 MW farm.
- **Offshore wind** — NREL ATB 15 MW offshore reference turbine with about 11% total losses.

Every weather year has 8,760 hours from January 1 00:00 UTC. Leap years (2008, 2012, 2016, 2020) keep February 29 and drop December 31.

## Files

| File | Contents |
| --- | --- |
| `<tech>_rev_profiles_tidy.parquet` | Hourly capacity-factor profiles in tidy form. One row per (`site_id`, `weather_year`, `time_index`) with column `value` (capacity factor 0–1, float32). Rows are sorted by weather year, site and hour. |
| `<tech>_site_mapping.parquet` | Site mapping with one row per grid point: `CPA_ID` (the Princeton capacity area the grid point was assigned to), `Site` (the NREL resource site used to generate the profile), and `profile_dist` (the great-circle distance between the grid point and that site, in km). |

`<tech>` is `solar`, `onshorewind` or `offshorewind`. File names carry no date: the manifest's `version` and `changes` record when and how each file changed. Before December 2026 the files were named `<tech>_rev_profiles_20240801_tidy.parquet` and `<tech>_site_mapping_20240801.parquet` and covered 2007–2013 only.

Profile records are keyed by `site_id`, so a site map joins the hourly profiles to the Princeton capacity areas they represent.
