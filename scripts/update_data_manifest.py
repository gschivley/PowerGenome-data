#!/usr/bin/env python3
"""Build or update the versioned provenance manifest for the ``data/`` directory.

The manifest (``data/manifest.json``) records, for every file in ``data/``:

* ``sources`` -- a list of ``{source, source_url}`` objects describing where the data
  came from. A file may rely on one or many upstream sources (e.g. the ReEDS generator
  database *and* ``county2zone.csv``). Human-maintained; the tool preserves edits made
  here across runs.
* ``scripts`` -- repo-relative paths of the repository scripts that build the file
  (e.g. ``scripts/build_atb_data.py``). Optional; declare it alongside ``sources`` so
  ``scripts/publish_zenodo.py`` can pin the data to the code version that produced it.
* ``md5`` -- content hash of the file.
* ``version`` and ``last_updated`` -- ISO date (``YYYY-MM-DD``) of the last change.
* ``changes`` -- the change note for this version: what changed, why, and what users
  need to do differently (see ``scripts/change_notes.py``). Read from ``--notes``.
* ``history`` -- append-only record of prior ``{version, last_updated, md5}`` entries,
  each with its ``changes`` note when it had one.

It also tracks two top-level versions:

* ``manifest_version`` -- schema version of the manifest itself; fixed at 1.
* ``data_version`` -- the overall dataset version in calendar-versioning (CalVer)
  format ``YYYY.MM.DD``; advances whenever any file is added or changes.

Run from the repo root:

    uv run python scripts/update_data_manifest.py
    uv run python scripts/update_data_manifest.py --dry-run
    uv run python scripts/update_data_manifest.py --date 2026-08-11
    uv run python scripts/update_data_manifest.py --notes changes.yml

Every file the run adds or changes needs a change note in the ``--notes`` YAML file;
without one the run stops and writes nothing (``--dry-run`` lists what is missing).
A note with a ``version`` documents an earlier version that has none. The first run
for a collection, which creates its manifest, needs no notes.

Each Zenodo collection (see scripts/publish_zenodo.py) keeps its own manifest at the
top of its folder, so update collections independently:

    uv run python scripts/update_data_manifest.py --data-dir resource_profiles --manifest resource_profiles/manifest.json
    uv run python scripts/update_data_manifest.py --data-dir existing_resource_groups --manifest existing_resource_groups/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from build_reeds_geography import COUNTIES_FILE, GEOGRAPHY_FILE, ZONE_SETS
from change_notes import ChangeNoteError, load_notes, stored_note
from locked_sources import RECEIPT_SUFFIX, read_output_pins

MANIFEST_VERSION = 1
REEDS_ZONE_INPUTS = (
    "https://raw.githubusercontent.com/ReEDS-Model/ReEDS/"
    "5bdbb89b31727c7f6eb55b93a56d14f8c3132890/inputs/"
)

# Collection documentation, rendered into the Zenodo description by
# scripts/publish_zenodo.py rather than released as a data element.
COLLECTION_README = "README.md"

# Seed provenance for files that have never been seen before. Each file maps to a list of
# {source, source_url} objects (one per upstream). The tool preserves any edits made in
# data/manifest.json on later runs. Source values marked "Unknown - document me" are
# placeholders the maintainer should fill in. A source_url is optional per source.
SOURCES: dict[str, list[dict[str, str]]] = {
    "cpi_data.csv": [
        {
            "source": (
                "U.S. CPI-U (All Urban Consumers, All Items, NSA), annual averages via "
                "FRED with BLS public API fallback (superseded by "
                "dollar_year_adjustment.csv)."
            ),
            "source_url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS",
        },
    ],
    "dollar_year_adjustment.csv": [
        {
            "source": (
                "U.S. Implicit Price Deflator for Gross Domestic Product (GDP-IPD, index "
                "2017=100), annual, from FRED with BEA NIPA API fallback."
            ),
            "source_url": (
                "https://fred.stlouisfed.org/graph/fredgraph.csv?id=A191RD3A086NBEA"
            ),
        },
    ],
    "distributed_capacity.parquet": [
        {
            "source": (
                "ReEDS distributed PV capacity by county (stscen2023_mid_case scenario), "
                "aggregated to each zone set's regions (zone_set column) and converted from "
                "MW DC to MW AC with ReEDS' distributed PV inverter loading ratio "
                "(ilr_dist, 1.21, in inputs/scalars.csv) by scripts/build_new_pg_dg_inputs.py."
            ),
            "source_url": (
                REEDS_ZONE_INPUTS
                + "dgen_model_inputs/stscen2023_mid_case/distpvcap_stscen2023_mid_case.csv"
            ),
        },
        *[
            {
                "source": f"{zone_set}: Pinned ReEDS county-to-zone mapping used to aggregate capacity.",
                "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/county2zone.csv",
            }
            for zone_set in ZONE_SETS
        ],
    ],
    "distributed_profiles.parquet": [
        {
            "source": (
                "ReEDS hourly county distributed PV capacity factors (cf_distpv_county.h5), "
                "resolved via ReEDS inputs/remote_files.csv and aggregated to each zone set's "
                "regions (zone_set column) by scripts/build_new_pg_dg_inputs.py; fixed UTC−06:00 "
                "values shifted six hours later within each weather year and labeled on the "
                "cyclic 8,760-hour UTC calendar."
            ),
            "source_url": "https://zenodo.org/records/18636038/files/cf_distpv_county.h5",
        },
        {
            "source": (
                "ReEDS stscen2023_mid_case county PV capacity weights, using 2036 "
                "because 2035 is not available in the source table."
            ),
            "source_url": (
                REEDS_ZONE_INPUTS
                + "dgen_model_inputs/stscen2023_mid_case/distpvcap_stscen2023_mid_case.csv"
            ),
        },
        *[
            {
                "source": f"{zone_set}: Pinned ReEDS county-to-zone mapping used to aggregate profiles.",
                "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/county2zone.csv",
            }
            for zone_set in ZONE_SETS
        ],
    ],
    "fuel_prices.parquet": [
        {
            "source": (
                "EIA Annual Energy Outlook (AEO) bulk data: 'Energy Prices : Electric "
                "Power' series by census division / scenario / fuel, mapped to the regions "
                "of each ReEDS zone set (zone_set column) by .github/skills/eia-fuel-prices "
                "using each region's census division in reeds_zone_geography.csv."
            ),
            "source_url": "https://www.eia.gov/opendata/bulk/AEO2026.zip",
        },
    ],
    "nerc_reserve_margins.csv": [
        {
            "source": (
                "NERC Long-Term Reliability Assessment (LTRA) 'Reference Margin Level "
                "(%)' by assessment area, extracted by .github/skills/nerc-reserve-margins "
                "and carried forward through 2050."
            ),
            "source_url": (
                "https://www.nerc.com/globalassets/our-work/assessments/nerc_ltra_2025.pdf"
            ),
        },
    ],
    "operational_constraints_reeds.csv": [
        {
            "source": (
                "ReEDS plant characterization module (PCM) defaults (pcm_defaults.json), "
                "transformed by scripts/build_operational_constraints_reeds.py into PowerGenome"
                " operational constraints."
            ),
            "source_url": (
                "https://github.com/ReEDS-Model/ReEDS/blob/main/inputs/"
                "plant_characteristics/pcm_defaults.json"
            ),
        },
    ],
    "plant_region_map.csv": [
        {
            "source": "ReEDS fleet and z134/z90 county mappings, extended to plants from PUDL EIA-860M.",
            "source_url": "https://github.com/ReEDS-Model/ReEDS/tree/main/inputs/zones",
        },
        {
            "source": "PUDL EIA-860M generator state and county for new plant locations.",
            "source_url": "https://docs.catalyst.coop/pudl/en/stable/data_sources/eia860.html",
        },
    ],
    "reeds_generators_transformed.csv": [
        {
            "source": "ReEDS EIA–NEMS fleet with engineering characteristics and modeled vintages.",
            "source_url": "https://github.com/ReEDS-Model/ReEDS/tree/main/inputs/capacity_exogenous",
        },
        {
            "source": "PUDL EIA-860M generator status, dates and capacity, plus yearly technology lookup.",
            "source_url": "https://docs.catalyst.coop/pudl/en/stable/data_sources/eia860.html",
        },
        {
            "source": "ReEDS county pumped-storage power and energy for existing unit durations.",
            "source_url": "https://github.com/ReEDS-Model/ReEDS/blob/main/inputs/storage/cap_existing_psh.csv",
        },
    ],
    "generator_project_inventory.csv": [
        {
            "source": "ReEDS and PUDL EIA-860M generator proposals and fleet records requiring review.",
            "source_url": "https://docs.catalyst.coop/pudl/en/stable/data_sources/eia860.html",
        },
    ],
    "reeds_load_transformed.parquet": [
        {
            "source": (
                "ReEDS EER2025 IRA-low hourly state end-use load, model years "
                "2021/2025/2030/2035/2040/2045/2050 and weather years 2007–2013 and 2016–2023. "
                "Fixed UTC−06:00 values shifted six hours later independently within "
                "each model/weather-year block; datetime_utc labels interval starts "
                "on the cyclic 8,760-hour UTC calendar. load_mw rounded to 0.1 MW, "
                "stored as float32."
            ),
            "source_url": "https://zenodo.org/records/18435264/files/demand_EER2025_IRAlow.h5",
        },
        *[
            {
                "source": f"{zone_set}: Pinned ReEDS county-to-zone mapping used to allocate state load.",
                "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/county2zone.csv",
            }
            for zone_set in ("z134", "z90")
        ],
        {
            "source": "Pinned ReEDS county-to-state mapping.",
            "source_url": REEDS_ZONE_INPUTS + "zones/county_state.csv",
        },
        {
            "source": "ReEDS county population weights from 2021 Census estimates.",
            "source_url": REEDS_ZONE_INPUTS + "disaggregation/county_population.csv",
        },
    ],
    "regional_cost_multipliers.csv": [
        {
            "source": (
                "EIA capital cost AEO2025 PDF tables mapped to PowerGenome "
                "technologies/regions by scripts/extract_location_variation.py."
            ),
            "source_url": (
                "https://www.eia.gov/analysis/studies/powerplants/capitalcost/pdf/"
                "capital_cost_AEO2025.pdf"
            ),
        },
        {
            "source": (
                "z134 region polygons from the ReEDS US_PCA shapefile, used to match each "
                "region to an EIA city by scripts/match_reeds_regions_to_cities.py."
            ),
            "source_url": REEDS_ZONE_INPUTS + "shapefiles/US_PCA/US_PCA.shp",
        },
        {
            "source": (
                "Other zone sets: 2022 Census TIGER county boundaries dissolved by "
                "reeds_zone_counties.csv; regions with the same county footprint as a "
                "z134 region reuse its city."
            ),
            "source_url": "https://www2.census.gov/geo/tiger/TIGER2022/COUNTY/tl_2022_us_county.zip",
        },
    ],
    GEOGRAPHY_FILE: [
        {
            "source": f"{zone_set}: {name}",
            "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/{filename}",
        }
        for zone_set in ZONE_SETS
        for filename, name in (
            ("county2zone.csv", "ReEDS county membership used to verify each region hash."),
            ("zonehash.csv", "Official ReEDS MD5 hashes of sorted county FIPS codes."),
            ("hierarchy.csv", "ReEDS region hierarchy (state, NERC region, transmission groups)."),
        )
    ]
    + [
        {
            "source": "ReEDS state groups (census division, USDA region, H2 PTC and gas regions), joined on state.",
            "source_url": REEDS_ZONE_INPUTS + "zones/state_groups.csv",
        },
    ],
    COUNTIES_FILE: [
        {
            "source": f"{zone_set}: ReEDS county membership by region.",
            "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/county2zone.csv",
        }
        for zone_set in ZONE_SETS
    ],
    "technology_costs_atb.parquet": [
        {
            "source": (
                "NREL ATB electricity tidy data for 2023, 2024 (v4.0.0), and 2025 (v2.0.0), "
                "OEDI data lake (rebuilt by scripts/build_atb_data.py)"
            ),
            "source_url": (
                "https://data.openei.org/s3_viewer?bucket=oedi-data-lake&"
                "prefix=ATB%2Felectricity%2Fparquet%2F&limit=50"
            ),
        },
        {
            "source": (
                "NREL ATB Excel workbooks (utility-scale battery power and energy capital costs). "
                "The 2025 utility-scale battery costs still come from the v1 workbook because "
                "NREL has not published a v2 workbook (as of 2026-11-17); the v2 tidy data "
                "leaves battery values unchanged."
            ),
            "source_url": "https://atb.nrel.gov/electricity/2025/data",
        },
    ],
    "technology_heat_rates_nrelatb.csv": [
        {
            "source": (
                "NREL ATB electricity tidy data for 2023, 2024 (v4.0.0), and 2025 (v2.0.0), "
                "OEDI data lake (rebuilt by scripts/build_atb_data.py)"
            ),
            "source_url": (
                "https://data.openei.org/s3_viewer?bucket=oedi-data-lake&"
                "prefix=ATB%2Felectricity%2Fparquet%2F&limit=50"
            ),
        },
        {
            "source": "NREL Annual Technology Baseline 2025 release page and data documentation",
            "source_url": "https://atb.nrel.gov/electricity/2025/data",
        },
    ],
    "transmission_capacity_reeds.csv": [
        {
            "source": "Native ReEDS forward and reverse AC interface transfer limits (MW), averaged before combining with existing non-AC capacity.",
            "source_url": REEDS_ZONE_INPUTS + "transmission/itl_NARIS.csv",
        },
        *[
            {
                "source": f"{zone_set}: ReEDS zone-level AC interface list and corresponding zone hashes.",
                "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/interfaces_r.csv",
            }
            for zone_set in ("z134", "z90")
        ],
        *[
            {
                "source": f"{zone_set}: ReEDS zone hashes used to join the AC transfer-limit database.",
                "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/zonehash.csv",
            }
            for zone_set in ("z134", "z90")
        ],
        {
            "source": "ReEDS existing HVDC projects and endpoint coordinates.",
            "source_url": REEDS_ZONE_INPUTS + "transmission/hvdc_existing.csv",
        },
        *[
            {
                "source": f"{zone_set}: ReEDS back-to-back converter capacities (MW).",
                "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/b2b.csv",
            }
            for zone_set in ("z134", "z90")
        ],
        *[
            {
                "source": f"{zone_set}: ReEDS county-to-zone mapping for HVDC endpoints.",
                "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/county2zone.csv",
            }
            for zone_set in ("z134", "z90")
        ],
        {
            "source": "2022 Census TIGER/Line county boundaries for HVDC endpoint assignment.",
            "source_url": "https://www2.census.gov/geo/tiger/TIGER2022/COUNTY/tl_2022_us_county.zip",
        },
    ],
    "transmission_expansion_cost_reeds.csv": [
        {
            "source": "ReEDS representative greenfield interzonal route costs and distances from reVRt.",
            "source_url": REEDS_ZONE_INPUTS + "transmission/transmission_cost_distance.csv",
        },
        *[
            {
                "source": f"{zone_set}: ReEDS zone hashes used to identify the representative route endpoints.",
                "source_url": REEDS_ZONE_INPUTS + f"zones/{zone_set}/zonehash.csv",
            }
            for zone_set in ("z134", "z90")
        ],
        {
            "source": "ReEDS source cost dollar year (2024 US dollars).",
            "source_url": REEDS_ZONE_INPUTS + "transmission/dollaryear.csv",
        },
    ],
    # Renewable resource profiles (resource_profiles/) ---------------------------------
    **{
        f"{tech}_site_mapping.parquet": [
            {
                "source": (
                    "Maps each Princeton capacity area (CPA_ID) to the NREL resource site (Site) "
                    "used for its profile and the great-circle distance (profile_dist) between "
                    "them, from a 10 km CONUS grid with nearest-site selection."
                ),
                "source_url": "https://zenodo.org/records/5021146",
            },
        ]
        for tech in ("offshorewind", "onshorewind", "solar")
    },
    "offshorewind_rev_profiles_tidy.parquet": [
        {
            "source": (
                "Hourly offshore wind capacity-factor profiles generated with NREL reV/SAM "
                "(NREL ATB 15 MW offshore reference turbine, about 11% total losses, reV 0.17.1, "
                "PySAM 7.0.0) for each offshore site in the site mapping. Weather years "
                "2007-2013 from WTK-CONUS."
            ),
            "source_url": "https://www.nrel.gov/grid/wind-toolkit.html",
        },
        {
            "source": (
                "Weather years 2016-2023 from NOAA HRRR bias-corrected to WTK (BC-HRRR) at "
                "80, 100 and 120 m, same turbine and settings."
            ),
        },
    ],
    "onshorewind_rev_profiles_tidy.parquet": [
        {
            "source": (
                "Hourly onshore wind capacity-factor profiles generated with NREL reV/SAM "
                "(NREL Reference 5.5 MW turbine, 115 m hub height, 32-turbine farm) at the "
                "nearest site to each 10 km CONUS grid point (Princeton CPA assignment). "
                "Weather years 2007-2013 from WTK-CONUS (July 2024 runs, reV 0.9.2, PySAM 4.1.0)."
            ),
            "source_url": "https://www.nrel.gov/grid/wind-toolkit.html",
        },
        {
            "source": (
                "Weather years 2016-2023 from NOAA HRRR bias-corrected to WTK (BC-HRRR) at "
                "80, 100 and 120 m, with the same turbine, layout and losses (reV 0.17.1, "
                "PySAM 7.0.0)."
            ),
        },
    ],
    "solar_rev_profiles_tidy.parquet": [
        {
            "source": (
                "Hourly solar AC capacity-factor profiles generated with NREL reV/SAM PVWatts v8 "
                "(single-axis tracking, bifacial with bifaciality 0.7, DC/AC ratio 1.34, 14.08% "
                "losses; reV 0.17.1, PySAM 7.0.0) at the nearest site to each 10 km CONUS grid "
                "point (Princeton CPA assignment), from NSRDB v4 30-minute data averaged to "
                "hourly, for weather years 2007-2013 and 2016-2023."
            ),
            "source_url": "https://nsrdb.nrel.gov/",
        },
    ],
}


# Seed generating-script paths for files that have never been seen before, keyed by
# filename like :data:`SOURCES`. Paths are repo-relative so ``scripts/publish_zenodo.py`` can
# compare each script against the release's git tag. Omit a file when no repository
# script builds it (manual or externally generated data).
SCRIPTS: dict[str, list[str]] = {
    "distributed_capacity.parquet": ["scripts/build_new_pg_dg_inputs.py"],
    "distributed_profiles.parquet": ["scripts/build_new_pg_dg_inputs.py"],
    "fuel_prices.parquet": [
        ".github/skills/eia-fuel-prices/scripts/fetch_eia_fuel_prices.py",
        "scripts/build_reeds_geography.py",
    ],
    "nerc_reserve_margins.csv": [
        ".github/skills/nerc-reserve-margins/scripts/extract_nerc_reserve_margins.py"
    ],
    "operational_constraints_reeds.csv": ["scripts/build_operational_constraints_reeds.py"],
    "plant_region_map.csv": ["scripts/transform_reeds_generators.py"],
    "generator_project_inventory.csv": ["scripts/transform_reeds_generators.py"],
    "reeds_generators_transformed.csv": ["scripts/transform_reeds_generators.py"],
    "reeds_load_transformed.parquet": ["scripts/build_reeds_load.py"],
    "regional_cost_multipliers.csv": [
        "scripts/extract_location_variation.py",
        "scripts/match_reeds_regions_to_cities.py",
    ],
    GEOGRAPHY_FILE: ["scripts/build_reeds_geography.py"],
    COUNTIES_FILE: ["scripts/build_reeds_geography.py"],
    "technology_costs_atb.parquet": ["scripts/build_atb_data.py"],
    "technology_heat_rates_nrelatb.csv": ["scripts/build_atb_data.py"],
    "transmission_capacity_reeds.csv": ["scripts/build_reeds_transmission.py"],
    "transmission_expansion_cost_reeds.csv": ["scripts/build_reeds_transmission.py"],
    # Existing resource groups (existing_resource_groups/) ---------------------------
    "hydro_conventional.parquet": [
        "scripts/build_hydro_profiles.py",
        "scripts/build_reeds_geography.py",
        "scripts/transform_reeds_generators.py",
    ],
    "hydro_run_of_river.parquet": [
        "scripts/build_hydro_profiles.py",
        "scripts/build_reeds_geography.py",
        "scripts/transform_reeds_generators.py",
    ],
}


for hydro_type, descriptor in {
    "conventional": "regional_hydro_True.json",
    "run_of_river": "regional_small_hydro_True.json",
}.items():
    SOURCES[descriptor] = [
        {
            "source": f"PowerGenome group definition linking the {hydro_type} hydro metadata "
            "and hourly profiles, shared by every ReEDS zone set."
        }
    ]
    SCRIPTS[descriptor] = ["scripts/build_hydro_profiles.py"]
    SOURCES[f"hydro_{hydro_type}.parquet"] = [
        {
            "source": f"Hourly {hydro_type} hydro capacity factors for weather years 2007–2013 "
            "and 2016–2023, "
            "from pinned PUDL EIA monthly generation and capacity, one site per ReEDS county "
            "footprint (hash from reeds_zone_geography.csv) across every zone set."
        }
    ]
    metadata_name = f"existing_hydro_{hydro_type}_reeds_ba_metadata.csv"
    SOURCES[metadata_name] = [
        {
            "source": f"Modeled {hydro_type.replace('_', '-')} hydro capacity from "
            "reeds_generators_transformed.csv, assigned to each ReEDS zone set "
            "(zone_set column) using plant_region_map.csv; id is the region's county-footprint "
            "hash from reeds_zone_geography.csv."
        }
    ]
    SCRIPTS[metadata_name] = [
        "scripts/build_hydro_profiles.py",
        "scripts/build_reeds_geography.py",
        "scripts/transform_reeds_generators.py",
    ]


WIND_SOLAR_SCRIPTS = [
    "scripts/build_wind_solar_profiles.py",
    "scripts/build_reeds_geography.py",
    "scripts/transform_reeds_generators.py",
]
for label, metadata_name, profile_name, descriptor, profile_source in (
    (
        "onshore wind",
        "existing_onshorewind_reeds_ba_metadata.csv",
        "onshore_wind.parquet",
        "regional_wind_True.json",
        "Hourly onshore wind capacity factors for weather years 2007–2013 and 2016–2023: "
        "capacity-weighted means of per-plant reV/SAM profiles calibrated to EIA-923 "
        "(plants without one use the nearest profiled plant, by pinned PUDL EIA-860M "
        "coordinates), one site per ReEDS county footprint across every zone set.",
    ),
    (
        "solar",
        "existing_solar_reeds_ba_metadata.csv",
        "solar_photovoltaic.parquet",
        "regional_solar_photovoltaic_True.json",
        "Hourly utility-scale solar AC capacity factors for weather years 2007–2013 and "
        "2016–2023: capacity-weighted means of per-plant reV/SAM profiles calibrated to "
        "EIA-923 (plants without one use the nearest profiled plant, by pinned PUDL "
        "EIA-860M coordinates), one site per ReEDS county footprint across every zone set.",
    ),
    (
        "offshore wind",
        "existing_offshorewind_reeds_ba_metadata.csv",
        "offshore_wind.parquet",
        "regional_offshorewind_True.json",
        "Hourly offshore wind capacity factors for weather years 2007–2013 and 2016–2023: "
        "capacity-weighted means of uncalibrated reV/SAM offshore weather-cell profiles "
        "(operating plants use their modeled cell; other plants the nearest cell to pinned "
        "PUDL EIA-860M coordinates), one site per ReEDS county footprint across every zone set.",
    ),
):
    SOURCES[descriptor] = [
        {
            "source": f"PowerGenome group definition linking the existing {label} metadata "
            "and hourly profiles, shared by every ReEDS zone set."
        }
    ]
    SCRIPTS[descriptor] = ["scripts/build_wind_solar_profiles.py"]
    SOURCES[profile_name] = [{"source": profile_source}]
    SCRIPTS[profile_name] = WIND_SOLAR_SCRIPTS
    SOURCES[metadata_name] = [
        {
            "source": f"Modeled existing {label} capacity (every modeled unit) from "
            "reeds_generators_transformed.csv, assigned to each ReEDS zone set "
            "(zone_set column) using plant_region_map.csv; id is the region's county-footprint "
            "hash from reeds_zone_geography.csv."
        }
    ]
    SCRIPTS[metadata_name] = WIND_SOLAR_SCRIPTS


def md5_of(path: Path) -> str:
    """Return the lowercase hex MD5 of a file's contents."""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def calver(date_str: str) -> str:
    """Convert an ISO date (YYYY-MM-DD) to CalVer (YYYY.MM.DD)."""
    return date_str.replace("-", ".")


def git_tracked_filenames(data_dir: Path) -> set[str] | None:
    """Return files tracked in this collection, or None outside a git worktree."""
    try:
        output = subprocess.check_output(
            ["git", "ls-files", "--", "."],
            cwd=data_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return {Path(line).name for line in output.splitlines() if line.strip()}


def is_git_ignored(path: Path) -> bool:
    try:
        result = subprocess.run(
            ["git", "check-ignore", "--quiet", "--", path.name],
            cwd=path.parent,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return False
    return result.returncode == 0


def _normalize_sources(raw_sources: list[dict]) -> list[dict]:
    """Return a clean list of {source[, source_url]} objects.

    ``source`` is always a non-empty string: explicit null/empty values are
    coerced to the ``"Unknown - document me"`` placeholder instead of being
    emitted as-is (which would violate the manifest schema).
    """
    out = []
    for s in raw_sources:
        source = s.get("source")
        if source is None or not str(source).strip():
            source = "Unknown - document me"
        item: dict = {"source": str(source).strip()}
        if s.get("source_url"):
            item["source_url"] = str(s["source_url"]).strip()
        out.append(item)
    return out


def _prior_sources(prior: dict) -> list[dict]:
    """Extract sources from a prior entry, migrating the old single-field format."""
    if "sources" in prior:
        return _normalize_sources(prior["sources"])
    # Old (pre-2) format: a single ``source`` str plus an optional ``source_url`` str.
    item: dict = {"source": prior.get("source")}
    if prior.get("source_url"):
        item["source_url"] = prior["source_url"]
    return _normalize_sources([item])


def _normalize_scripts(raw_scripts: list) -> list[str]:
    """Return a clean, de-duplicated list of repo-relative script paths."""
    out: list[str] = []
    for script in raw_scripts or []:
        text = str(script).strip()
        if text.startswith("./"):
            text = text[2:]
        if text and text not in out:
            out.append(text)
    return out


def _resolve_scripts(filename: str, prior: dict) -> list[str]:
    """Declared scripts to keep for an entry, backfilling from :data:`SCRIPTS`.

    A human-maintained ``scripts`` list is preserved verbatim; an absent or empty
    one is seeded so reruns converge on the declared provenance.
    """
    scripts = _normalize_scripts(prior.get("scripts") or [])
    if not scripts:
        scripts = _normalize_scripts(SCRIPTS.get(filename) or [])
    return scripts


def build_new_entry(filename: str, md5: str, date_str: str) -> dict:
    """Create a fresh manifest entry for a file never seen before."""
    seed = SOURCES.get(filename)
    if seed is None:
        seed = [{"source": "Unknown - document me"}]
    entry = {
        "sources": _normalize_sources(seed),
        "last_updated": date_str,
        "version": date_str,
        "md5": md5,
        "history": [],
    }
    scripts = _resolve_scripts(filename, {})
    if scripts:
        entry["scripts"] = scripts
    return entry


def advance_entry(prior: dict, md5: str, date_str: str) -> dict:
    """Push the prior entry onto history and create a new current entry for a changed file."""
    history = list(prior.get("history", []))
    previous = {key: prior[key] for key in ("version", "last_updated", "md5")}
    for key in ("input_pins", "changes"):
        if key in prior:
            previous[key] = prior[key]
    history.append(previous)
    entry = {
        "sources": _prior_sources(prior),
        "last_updated": date_str,
        "version": date_str,
        "md5": md5,
        "history": history,
    }
    # The human-maintained license attribution is not a content hash and must
    # survive a data update, unlike version/last_updated/md5.
    if prior.get("license"):
        entry["license"] = prior["license"]
    if prior.get("scripts"):
        entry["scripts"] = _normalize_scripts(prior["scripts"])
    return entry


def _advance_entry(filename: str, prior: dict, md5: str, date_str: str) -> dict:
    """Like :func:`advance_entry` but applies placeholder source and script backfill."""
    entry = advance_entry(prior, md5, date_str)
    entry["sources"] = _resolve_sources(filename, prior)
    scripts = _resolve_scripts(filename, prior)
    if scripts:
        entry["scripts"] = scripts
    return entry


def _migrate_entry(prior: dict) -> dict:
    """Migrate an entry from the old ``source``/``source_url`` format to ``sources``."""
    if "sources" in prior:
        return prior
    entry = dict(prior)
    entry["sources"] = _prior_sources(prior)
    entry.pop("source", None)
    entry.pop("source_url", None)
    return entry


def _with_declared_scripts(filename: str, entry: dict) -> dict:
    """Attach the declared ``scripts`` list to an entry, backfilling from the seed."""
    scripts = _resolve_scripts(filename, entry)
    if scripts:
        entry["scripts"] = scripts
    else:
        entry.pop("scripts", None)
    return entry


def _is_placeholder_sources(sources: list[dict]) -> bool:
    """True when every source is the ``"Unknown - document me"`` placeholder.

    Used to backfill provenance: a placeholder is a stand-in for metadata that
    has since been documented, not a deliberate human edit.
    """
    if not sources:
        return True
    return all(
        not str(s.get("source", "")).strip()
        or str(s.get("source", "")).strip() == "Unknown - document me"
        for s in sources
    )


def _resolve_sources(filename: str, prior: dict) -> list[dict]:
    """Sources to keep for an existing entry, backfilling placeholders from seed.

    Human-provided sources are preserved verbatim, but if the entry still carries
    the ``"Unknown - document me"`` placeholder and a real seed now exists in
    :data:`SOURCES`, the placeholder is upgraded so reruns converge on the seed.
    """
    sources = _prior_sources(prior)
    seed = SOURCES.get(filename)
    if _is_placeholder_sources(sources) and seed:
        return _normalize_sources(seed)
    return sources


def load_existing(manifest_path: Path) -> dict:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    return {}


def write_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


class MissingChangeNotes(SystemExit):
    """Raised when added or changed files have no change note; nothing is written."""


def _apply_notes(files: dict[str, dict], notes: dict[str, list[dict]]) -> None:
    """Attach each note to the manifest version it documents.

    A note without ``version`` documents the file's current version, which for a
    file this run changed is its new version. A note with ``version`` documents
    that version. Every entry with that version gets the note, since changes
    recorded on the same day share a version. A note given again for a version
    that already has one replaces it.
    """
    unknown = sorted(set(notes) - set(files))
    if unknown:
        raise ChangeNoteError(
            "notes name files that are not in this collection: " + ", ".join(unknown)
        )
    for filename, file_notes in notes.items():
        entry = files[filename]
        entries = [*entry.get("history", []), entry]
        for note in file_notes:
            version = note.get("version") or entry.get("version")
            targets = [e for e in entries if e.get("version") == version]
            if not targets:
                raise ChangeNoteError(
                    f"{filename}: no manifest version {version}; versions are "
                    + ", ".join(str(e.get("version")) for e in entries)
                )
            new = stored_note(note)
            replacing = any(t.get("changes") not in (None, new) for t in targets)
            for target in targets:
                target["changes"] = new
            label = f"version {targets[-1].get('version')}"
            if len(targets) > 1:
                label += f", {len(targets)} entries"
            print(f"[{'replaced' if replacing else 'noted'}]    {filename} ({label})")


def update_manifest(
    data_dir: Path,
    manifest_path: Path,
    date_str: str,
    dry_run: bool = False,
    include_untracked: bool = False,
    notes: dict[str, list[dict]] | None = None,
    require_notes: bool = False,
) -> None:
    """Rescan ``data_dir`` and write the manifest.

    ``notes`` (from :func:`change_notes.load_notes`) are attached to the versions
    they document. With ``require_notes``, every file this run adds or changes
    must have a note, except on the run that creates the manifest; otherwise
    nothing is written and :class:`MissingChangeNotes` is raised (a dry run only
    reports it).
    """
    existing = load_existing(manifest_path)
    old_files = existing.get("files", {})
    tracked = None if include_untracked else git_tracked_filenames(data_dir)

    files: dict[str, dict] = {}
    recorded: set[str] = set()
    changed_any = False
    for path in sorted(data_dir.iterdir()):
        if (
            not path.is_file()
            or path.name in (manifest_path.name, COLLECTION_README)
            or path.name.endswith(RECEIPT_SUFFIX)
        ):
            continue
        filename = path.name
        if tracked is not None and filename not in tracked and filename not in old_files:
            print(
                f"[skipped]  {filename} (not tracked by git; commit it first or "
                "pass --include-untracked)"
            )
            continue
        md5 = md5_of(path)
        prior = old_files.get(filename)
        pins = read_output_pins(path, md5)

        if prior is None:
            files[filename] = build_new_entry(filename, md5, date_str)
            print(f"[added]    {filename}")
            recorded.add(filename)
            changed_any = True
        elif prior.get("md5") == md5 and (
            pins is None or prior.get("input_pins") in (None, pins)
        ):
            entry = _migrate_entry(prior)
            entry["sources"] = _resolve_sources(filename, prior)
            entry = _with_declared_scripts(filename, entry)
            files[filename] = entry
            print(f"[unchanged] {filename}")
        else:
            files[filename] = _advance_entry(filename, prior, md5, date_str)
            print(f"[changed]  {filename}")
            recorded.add(filename)
            changed_any = True
        if pins is not None:
            files[filename]["input_pins"] = pins
        if not files[filename].get("license"):
            print(f"[warn]     {filename}: no 'license' set (add one manually)")

    for filename in sorted(set(old_files) - set(files)):
        if filename.endswith(".parquet") and is_git_ignored(data_dir / filename):
            files[filename] = old_files[filename]
            print(f"[retained] {filename} (Git-ignored release artifact, not on disk)")
            continue
        print(f"[removed]  {filename} (no longer in {data_dir.name}/)")
        changed_any = True

    _apply_notes(files, notes or {})
    if require_notes and existing:
        missing = sorted(name for name in recorded if not files[name].get("changes"))
        if missing:
            message = (
                "These files are new or changed but have no change note: "
                + ", ".join(missing)
                + ". Add a note for each to a YAML file and pass it with --notes, e.g.\n\n"
                f"{missing[0]}:\n"
                "  what: <what changed in the data: columns, rows, coverage, values>\n"
                "  why: <the reason for the change>\n"
                "  action: <optional: what users need to do differently>\n"
            )
            if dry_run:
                print(f"\n[needs note] {message}")
            else:
                raise MissingChangeNotes(f"{message}\nNothing was written.")

    if changed_any:
        data_version = calver(date_str)
    else:
        data_version = existing.get("data_version", calver(date_str))

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "data_version": data_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files,
    }

    if dry_run:
        print(f"\n[dry-run]  would write {manifest_path} (data_version={data_version})")
        return
    write_manifest(manifest_path, manifest)
    print(f"\nWrote {manifest_path} (data_version={data_version})")


def _validated_iso_date(value: str) -> str:
    """Argparse type: require a real ``YYYY-MM-DD`` date."""
    if not isinstance(value, str):
        raise argparse.ArgumentTypeError(f"date must be YYYY-MM-DD, got {value!r}")
    try:
        datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid date {value!r}: must be YYYY-MM-DD"
        ) from None
    return value


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build/update data/manifest.json provenance + version history."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory to scan (default: data/)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifest.json"),
        help="Path to the manifest file (default: data/manifest.json)",
    )
    parser.add_argument(
        "--date",
        type=_validated_iso_date,
        default=datetime.now(timezone.utc).date().isoformat(),
        help="Change date as YYYY-MM-DD (default: UTC today)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would change without writing the manifest",
    )
    parser.add_argument(
        "--include-untracked",
        action="store_true",
        help="Include newly discovered files that git does not track.",
    )
    parser.add_argument(
        "--notes",
        type=Path,
        help=(
            "YAML file of change notes (what, why, optional action and version) "
            "keyed by file name. Required for every file the run adds or changes."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        notes = load_notes(args.notes) if args.notes else {}
        update_manifest(
            args.data_dir,
            args.manifest,
            args.date,
            dry_run=args.dry_run,
            include_untracked=args.include_untracked,
            notes=notes,
            require_notes=True,
        )
    except ChangeNoteError as exc:
        raise SystemExit(f"Change notes: {exc}\nNothing was written.") from None


if __name__ == "__main__":
    main()
