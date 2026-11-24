#!/usr/bin/env python3
"""Build the ReEDS zone catalog and county membership table for every zone set.

``data/reeds_zone_geography.csv`` has one row per (zone_set, region). It records
the official ReEDS hash of the region's sorted county FIPS codes (so regions can
be compared across zone sets) and the region's ReEDS hierarchy: the zone's own
``hierarchy.csv`` columns plus the state groups ReEDS joins on ``st``
(``cendiv``, ``usda_region``, ``h2ptcreg``, ``gasreg``, ``country``).

``data/reeds_zone_counties.csv`` lists the county FIPS codes in each region.

Every hash is recomputed from the county map and must match ``zonehash.csv``.
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from locked_sources import SourceLock, add_source_options

ZONE_SETS = {"z134": 134, "z90": 90}
STATE_GROUPS_SOURCE = "zones/state_groups.csv"
GEOGRAPHY_FILE = "reeds_zone_geography.csv"
COUNTIES_FILE = "reeds_zone_counties.csv"
HIERARCHY_COLUMNS = ["st", "interconnect", "nercr", "transreg", "transgrp", "hurdlereg"]
STATE_GROUP_COLUMNS = ["cendiv", "usda_region", "h2ptcreg", "gasreg", "country"]
GEOGRAPHY_COLUMNS = ["zone_set", "region", "county_fips_md5", *HIERARCHY_COLUMNS, *STATE_GROUP_COLUMNS]


def zone_sources(zone_set):
    prefix = f"zones/{zone_set}"
    return {
        "counties": f"{prefix}/county2zone.csv",
        "hashes": f"{prefix}/zonehash.csv",
        "hierarchy": f"{prefix}/hierarchy.csv",
    }


def county_fips_md5(fips_codes):
    """ReEDS zone hash: MD5 of the sorted, comma-joined five-digit county FIPS."""
    return hashlib.md5(",".join(sorted(fips_codes)).encode("ascii")).hexdigest()


def zone_geography(zone_set, counties, hashes, hierarchy, state_groups, expected_zones):
    """Validate one zone set's county map against its official hashes and hierarchy.

    Returns ``(geography, county_membership)`` DataFrames for that zone set.
    """
    counties = counties.rename(columns={"FIPS": "county_fips", "r": "region"})
    counties = counties[["region", "county_fips"]].astype("string")
    if counties.isna().any().any() or not counties["county_fips"].str.fullmatch(r"[0-9]{5}").all():
        raise ValueError(f"{zone_set}: invalid county mapping")
    if counties["county_fips"].duplicated().any():
        raise ValueError(f"{zone_set}: duplicate county FIPS")

    hashes = hashes.rename(columns={"r": "region", "md5": "county_fips_md5"})
    hierarchy = hierarchy.rename(columns={"r": "region"})
    regions = set(counties["region"])
    for name, table in (("zonehash.csv", hashes), ("hierarchy.csv", hierarchy)):
        if table["region"].duplicated().any():
            raise ValueError(f"{zone_set}: duplicate regions in {name}")
        if set(table["region"]) != regions:
            raise ValueError(f"{zone_set}: {name} regions do not match county2zone.csv")
    if len(regions) != expected_zones:
        raise ValueError(f"{zone_set}: expected {expected_zones} regions, found {len(regions)}")
    if hashes["county_fips_md5"].duplicated().any():
        raise ValueError(f"{zone_set}: official hashes must be unique within a zone set")

    computed = counties.groupby("region")["county_fips"].agg(county_fips_md5)
    official = hashes.set_index("region")["county_fips_md5"]
    mismatched = sorted(computed.index[computed != official.reindex(computed.index)])
    if mismatched:
        raise ValueError(f"{zone_set}: county membership does not match the official hash for {mismatched}")

    geography = hashes.merge(hierarchy[["region", *HIERARCHY_COLUMNS]], on="region", validate="1:1")
    geography = geography.merge(
        state_groups[["st", *STATE_GROUP_COLUMNS]], on="st", how="left", validate="m:1"
    )
    if geography[STATE_GROUP_COLUMNS].isna().any().any():
        raise ValueError(f"{zone_set}: states missing from state_groups.csv")
    geography.insert(0, "zone_set", zone_set)
    counties.insert(0, "zone_set", zone_set)
    return geography[GEOGRAPHY_COLUMNS], counties


def build_geography(sources, zone_sets=ZONE_SETS):
    state_groups = pd.read_csv(sources.fetch(STATE_GROUPS_SOURCE))
    geographies, memberships = [], []
    for zone_set, expected_zones in zone_sets.items():
        tables = {
            name: pd.read_csv(sources.fetch(source_id), dtype=str)
            for name, source_id in zone_sources(zone_set).items()
        }
        geography, counties = zone_geography(zone_set, **tables, state_groups=state_groups,
                                              expected_zones=expected_zones)
        geographies.append(geography)
        memberships.append(counties)
    geography = pd.concat(geographies, ignore_index=True).sort_values(["zone_set", "region"])
    counties = pd.concat(memberships, ignore_index=True).sort_values(["zone_set", "region", "county_fips"])
    return geography.reset_index(drop=True), counties.reset_index(drop=True)


def load_zone_geography(path=Path("data") / GEOGRAPHY_FILE, zone_set=None):
    """Read the published catalog, optionally for one zone set."""
    geography = pd.read_csv(path, dtype=str)
    if zone_set is not None:
        geography = geography.loc[geography["zone_set"].eq(zone_set)]
        if geography.empty:
            raise ValueError(f"No regions for zone set {zone_set!r} in {path}")
    return geography


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    add_source_options(parser)
    args = parser.parse_args()
    sources = SourceLock(args.cache_dir, args.sources_lock)
    geography, counties = build_geography(sources)
    source_ids = [STATE_GROUPS_SOURCE, *(s for z in ZONE_SETS for s in zone_sources(z).values())]
    for filename, table in ((GEOGRAPHY_FILE, geography), (COUNTIES_FILE, counties)):
        with sources.output(args.data_dir / filename, source_ids) as output:
            table.to_csv(output, index=False, lineterminator="\n")
        print(f"Wrote {len(table):,} rows to {args.data_dir / filename}")


if __name__ == "__main__":
    main()
