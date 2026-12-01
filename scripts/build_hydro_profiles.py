"""
Generate hourly hydroelectric generation profiles by region from 2007-13.

This script:
1. Merges plant-region mappings with generator data to identify hydro plants
2. Queries PUDL monthly EIA data from S3 to calculate monthly capacity factors
3. Fills every month of 2007-13 for each region/type (see below)
4. Interpolates to hourly values and applies 1-week moving average smoothing
5. Checks that every site has a full 8760-hour series for every year and a nonzero multiyear profile
6. Outputs tidy parquet files with site_id, weather_year, time_index, value
7. Writes one resource-group metadata CSV per hydro type (region, capacity_mw, id)

Months come from, in order of preference:

* ``reported``: the region's own 2007-13 data. Generators with no reported
  generation in a month are left out of that month's capacity factor rather than
  counted as zero output. If at least ``MIN_WEATHER_MONTH_SHARE`` of the months
  are reported, gaps are filled with the region's mean for that calendar month.
* ``later_years``: the region has too little 2007-13 data (e.g. its plants came
  online or began reporting later). Each calendar month uses the mean capacity
  factor of the same plants in FALLBACK_START_YEAR-FALLBACK_END_YEAR, repeated in
  every weather year.
* ``donor_state`` / ``donor_national``: no usable data at all. The capacity-weighted
  monthly capacity factor of regions of the same type with reported data, in
  the same state if there are any, otherwise nationally.

Conventional and run-of-river hydro are separate PowerGenome resource groups, so
each needs its own metadata. Sharing one file makes each group request sites that
only exist in the other group's profiles, and overstates each group's capacity.

Pass ``--metadata-only`` to rebuild just the metadata from local files (no PUDL).

Profiles are built for one ReEDS zone set at a time (``--zone-set``, default z134,
or ``--all-zone-sets``); zone sets are discovered from ``data/plant_region_map.csv``.
z134 writes the published ``existing_resource_groups/`` files. Every other zone set
writes profiles, metadata and PowerGenome group descriptors to
``existing_resource_groups_<zone_set>/``.
"""

import argparse
import json
import logging
import re
from pathlib import Path

import duckdb
import pandas as pd
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

PUDL_MONTHLY_SOURCE = "pudl/out_eia__monthly_generators.parquet"
START_YEAR = 2007
END_YEAR = 2013
HOURS_PER_WEEK = 168
HOURS_PER_YEAR = 8760

# Years used to build a monthly shape for regions without usable 2007-13 data.
# Keep the fallback years fixed across PUDL releases.
FALLBACK_START_YEAR = 2014
FALLBACK_END_YEAR = 2025
# Share of the 2007-13 months a region must report to use its own data.
MIN_WEATHER_MONTH_SHARE = 0.75

PLANT_REGION_MAP = Path("data/plant_region_map.csv")
GENERATORS_PATH = Path("data/reeds_generators_transformed.csv")
# Zone set of the published resource group, which keeps its original paths.
LEGACY_ZONE_SET = "z134"

# Hydro generator types to include
HYDRO_TYPES = {
    "run_of_river": "Run of River Hydroelectric",
    "conventional": "Conventional Hydroelectric",
}


METADATA_FILENAME = "existing_hydro_{hydro_type}_reeds_ba_metadata.csv"
ZONE_SET_METADATA_FILENAME = "existing_hydro_{hydro_type}_{zone_set}_metadata.csv"
PROFILE_FILENAME = "hydro_{hydro_type}_2007_2013.parquet"
DESCRIPTOR_FILENAMES = {
    "conventional": "regional_hydro_True.json",
    "run_of_river": "regional_small_hydro_True.json",
}


def hours_in_month(report_date) -> float:
    """Number of real calendar hours in the month of ``report_date``.

    December must return 744/736 hours like any other month. The original
    inline lambda built December's "next month" as Jan 1 of the *same* year,
    producing a negative divisor that flipped the capacity factor's sign and
    zeroed out every December after the 0-1 clip.
    """
    ts = pd.Timestamp(report_date)
    month_start = pd.Timestamp(ts.year, ts.month, 1)
    next_month_start = month_start + pd.DateOffset(months=1)
    return (next_month_start - month_start).total_seconds() / 3600


def validate_zone_set_name(zone_set: str) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", zone_set):
        raise ValueError(f"Invalid zone set name for output paths: {zone_set!r}")


def available_zone_sets() -> list[str]:
    """Zone sets with plant assignments in the plant-region map."""
    rows = pd.read_csv(
        PLANT_REGION_MAP,
        usecols=lambda column: column == "zone_set",
        dtype={"zone_set": "string"},
    )
    if "zone_set" not in rows:
        return [LEGACY_ZONE_SET]
    zones = sorted(rows["zone_set"].dropna().unique())
    if not zones:
        raise ValueError(f"No zone sets found in {PLANT_REGION_MAP}")
    for zone_set in zones:
        validate_zone_set_name(zone_set)
    return zones


def output_dir_for(zone_set: str) -> Path:
    if zone_set == LEGACY_ZONE_SET:
        return Path("existing_resource_groups")
    return Path(f"existing_resource_groups_{zone_set}")


def metadata_filename(hydro_type: str, zone_set: str) -> str:
    if zone_set == LEGACY_ZONE_SET:
        return METADATA_FILENAME.format(hydro_type=hydro_type)
    return ZONE_SET_METADATA_FILENAME.format(hydro_type=hydro_type, zone_set=zone_set)


def load_plant_region_data(zone_set: str = LEGACY_ZONE_SET) -> pd.DataFrame:
    """Load one zone set's plant-to-region mapping."""
    validate_zone_set_name(zone_set)
    logger.info("Loading %s plant-region mappings...", zone_set)
    plant_regions = pd.read_csv(PLANT_REGION_MAP, dtype={"zone_set": "string"})
    if "zone_set" not in plant_regions:
        plant_regions["zone_set"] = LEGACY_ZONE_SET
    selected = plant_regions.loc[
        plant_regions["zone_set"].eq(zone_set), ["plant_id", "region"]
    ]
    if selected.empty:
        raise ValueError(f"No plant-region mappings found for {zone_set}")
    if selected["plant_id"].duplicated().any():
        raise ValueError(f"Duplicate plant-region mappings found for {zone_set}")
    return selected


def load_region_states(zone_set, sources) -> dict[str, str]:
    """Use the pinned ReEDS hierarchy, when available, to select donor regions."""
    source_id = f"zones/{zone_set}/hierarchy.csv"
    if source_id not in sources.sources:
        return {}
    hierarchy = pd.read_csv(sources.fetch(source_id), usecols=["r", "st"], dtype=str)
    return hierarchy.dropna(subset=["st"]).set_index("r")["st"].to_dict()


def load_generator_data() -> pd.DataFrame:
    """Load transformed REEDS generators and filter for hydroelectric plants."""
    logger.info("Loading generator data...")
    generators = pd.read_csv(
        GENERATORS_PATH, dtype={"generator_id": str, "eia_generator_id": str}
    )

    # Filter for hydroelectric plants only
    hydro_mask = generators["technology"].isin(HYDRO_TYPES.values())
    generators = generators[hydro_mask].copy()

    # Classify by hydro type
    generators["hydro_type"] = generators["technology"].map(
        {v: k for k, v in HYDRO_TYPES.items()}
    )

    logger.info(f"Found {len(generators)} hydroelectric generators")
    if "eia_generator_id" in generators:
        generators["generator_id"] = generators["eia_generator_id"]
    if "generator_id" not in generators:
        return generators[["plant_id", "hydro_type"]].drop_duplicates()
    generators["generator_id"] = normalized_ids(generators["generator_id"])
    return generators[["plant_id", "generator_id", "hydro_type"]].drop_duplicates()


def normalized_ids(ids):
    return ids.astype("string").str.upper().str.replace(r"\s+", "", regex=True)


def build_hydro_metadata(
    generators: pd.DataFrame, plant_region: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Modeled hydro capacity by region for each hydro type.

    Returns ``{hydro_type: DataFrame[region, capacity_mw, id]}`` where ``id`` is the
    profile ``site_id`` (the region). Regions with no capacity of a type are left
    out, matching the regions that get a profile for that type.
    """
    hydro = generators.loc[
        generators["technology"].isin(HYDRO_TYPES.values()),
        ["plant_id", "technology", "capacity_mw"],
    ].merge(
        plant_region[["plant_id", "region"]],
        on="plant_id",
        how="left",
        validate="many_to_one",
    )
    unmapped = hydro["region"].isna()
    if unmapped.any():
        raise ValueError(
            "Hydro plants missing from plant_region_map: "
            f"{sorted(hydro.loc[unmapped, 'plant_id'].unique())}"
        )

    metadata = {}
    for hydro_type, technology in HYDRO_TYPES.items():
        cap = (
            hydro.loc[hydro["technology"] == technology]
            .groupby("region", as_index=False)["capacity_mw"]
            .sum()
        )
        cap = cap.loc[cap["capacity_mw"] > 0].copy()
        cap["capacity_mw"] = cap["capacity_mw"].round(1)
        cap["id"] = cap["region"]
        cap["_n"] = cap["region"].str.extract(r"(\d+)$", expand=False).astype(float)
        metadata[hydro_type] = (
            cap.sort_values(["_n", "region"]).drop(columns="_n").reset_index(drop=True)
        )
    return metadata


def write_resource_group_descriptors(output_dir: Path, zone_set: str) -> None:
    """Write PowerGenome descriptors pointing at this zone set's files."""
    for hydro_type, descriptor_name in DESCRIPTOR_FILENAMES.items():
        descriptor = {
            "technology": "hydro",
            "existing": True,
            "metadata": metadata_filename(hydro_type, zone_set),
            "profiles": PROFILE_FILENAME.format(hydro_type=hydro_type),
            "small": hydro_type == "run_of_river",
        }
        (output_dir / descriptor_name).write_text(
            json.dumps(descriptor, indent=4) + "\n"
        )


def write_hydro_metadata(zone_set: str = LEGACY_ZONE_SET) -> None:
    """Build and save one metadata CSV per hydro type from local inputs."""
    output_dir = output_dir_for(zone_set)
    output_dir.mkdir(exist_ok=True)
    generators = pd.read_csv(GENERATORS_PATH)
    metadata = build_hydro_metadata(generators, load_plant_region_data(zone_set))
    for hydro_type, df in metadata.items():
        output_file = output_dir / metadata_filename(hydro_type, zone_set)
        df.to_csv(output_file, index=False)
        logger.info(
            f"Saved {hydro_type} metadata to {output_file} "
            f"({len(df)} regions, {df['capacity_mw'].sum():,.1f} MW)"
        )


def merge_plant_region_hydro_data(zone_set: str = LEGACY_ZONE_SET) -> pd.DataFrame:
    """Merge plant-region and generator data."""
    logger.info("Merging plant-region and generator data...")

    plant_region = load_plant_region_data(zone_set)
    generators = load_generator_data()

    # Merge on plant_id
    merged = plant_region.merge(generators, on="plant_id", how="inner")

    logger.info(f"Merged data has {len(merged)} plant-region-hydro_type combinations")
    return merged.drop_duplicates()


def query_pudl_monthly_capacity_factors(
    parquet_url: str,
    s3_settings: list[str] | None = None,
    *,
    zone_set: str = LEGACY_ZONE_SET,
) -> pd.DataFrame:
    """
    Query PUDL EIA monthly generators data to calculate regional monthly capacity factors.

    Args:
        parquet_url: Path to the verified PUDL monthly generators Parquet.
        s3_settings: DuckDB statements to run before the query (httpfs setup
            for S3). ``None`` uses ``PUDL_S3_SETTINGS``; an empty list skips
            them for local files.
        zone_set: Plant-region mapping to aggregate into.

    Returns:
        DataFrame with columns: region, hydro_type, report_date, capacity_factor,
        capacity_mw for START_YEAR through FALLBACK_END_YEAR. ``capacity_mw`` is the
        capacity of the generators that reported generation that month.
    """
    logger.info(
        f"Querying PUDL parquet from {parquet_url} for "
        f"{START_YEAR}-{FALLBACK_END_YEAR}..."
    )

    # Get plant-region mappings
    plant_hydro_map = merge_plant_region_hydro_data(zone_set)

    # Use DuckDB to query parquet with filtering
    conn = duckdb.connect()
    for setting in s3_settings or []:
        conn.execute(setting)

    # Read PUDL data and join with region mapping in DuckDB.
    #
    # Hydro profiles should reflect only hydroelectric generation, so we
    # restrict to generators with prime_mover_code = 'HY'. Some hydro plants
    # share a plant_id with co-located pumped-storage ('PS', which reports
    # negative net generation) or thermal ('GT'/'IC'/'ST') generators. Since
    # net_generation_mwh is summed across the whole plant, including those
    # generators corrupts the hydro capacity factor and (for pumped storage)
    # can even drive it to zero via the clip below.
    #
    # Generators that did not report generation for a month (NULL) are dropped
    # so their capacity does not count as zero output in that month.
    pudl_data = conn.execute(
        f"""
        SELECT 
            pg.plant_id_eia,
            pg.generator_id,
            pg.report_date,
            pg.net_generation_mwh,
            pg.capacity_mw
        FROM 
            read_parquet(?) pg
        WHERE 
            EXTRACT(YEAR FROM pg.report_date) >= {START_YEAR}
            AND EXTRACT(YEAR FROM pg.report_date) <= {FALLBACK_END_YEAR}
            AND pg.capacity_mw > 0
            AND pg.prime_mover_code = 'HY'
            AND pg.net_generation_mwh IS NOT NULL
    """,
        [str(parquet_url)],
    ).df()
    conn.close()

    logger.info(f"Retrieved {len(pudl_data)} records from PUDL")

    # Convert plant_id to match our mapping
    pudl_data["plant_id"] = pudl_data["plant_id_eia"].astype(int)

    # A plant can contain both hydro types. In that case use the EIA generator ID
    # to assign each reported unit once, skipping units with ambiguous identities.
    types = plant_hydro_map.groupby("plant_id")["hydro_type"].nunique()
    mixed_plants = types.index[types.gt(1)]
    single = plant_hydro_map.loc[
        ~plant_hydro_map["plant_id"].isin(mixed_plants),
        ["plant_id", "region", "hydro_type"],
    ].drop_duplicates()
    merged = pudl_data.merge(single, on="plant_id", how="inner", validate="many_to_one")
    if len(mixed_plants):
        keys = ["plant_id", "generator_id"]
        mixed = plant_hydro_map.loc[
            plant_hydro_map["plant_id"].isin(mixed_plants)
        ].dropna(subset=keys)
        mixed = mixed.loc[~mixed.duplicated(keys, keep=False)]
        pudl_data["generator_id"] = normalized_ids(pudl_data["generator_id"])
        matched = pudl_data.merge(mixed, on=keys, how="inner", validate="many_to_one")
        merged = pd.concat([merged, matched], ignore_index=True)

    logger.info(f"Matched {len(merged)} records to regions")

    # Calculate monthly capacity factors by region and hydro type
    monthly_cf = (
        merged.groupby(["region", "hydro_type", "report_date"])
        .agg({"net_generation_mwh": "sum", "capacity_mw": "sum"})
        .reset_index()
    )

    # Capacity factor = monthly generation / (capacity * hours in month),
    # using true calendar-month hours (see hours_in_month for the December
    # regression this guards against).
    monthly_cf["hours_in_month"] = monthly_cf["report_date"].apply(hours_in_month)

    monthly_cf["capacity_factor"] = (
        monthly_cf["net_generation_mwh"]
        / (monthly_cf["capacity_mw"] * monthly_cf["hours_in_month"])
    ).clip(
        0, 1
    )  # Ensure 0-1 range

    monthly_cf = monthly_cf[
        ["region", "hydro_type", "report_date", "capacity_factor", "capacity_mw"]
    ]

    logger.info(f"Calculated {len(monthly_cf)} monthly capacity factors")
    return monthly_cf


def _calendar_month_means(cf: pd.DataFrame) -> pd.Series:
    """Mean capacity factor by calendar month (1-12)."""
    return cf.groupby(cf["report_date"].dt.month)["capacity_factor"].mean()


def _weighted_monthly_cf(cf: pd.DataFrame) -> pd.Series:
    """Capacity-weighted capacity factor by report_date across regions."""
    weighted = cf["capacity_factor"] * cf["capacity_mw"]
    grouped = pd.DataFrame(
        {"report_date": cf["report_date"], "w": weighted, "cap": cf["capacity_mw"]}
    ).groupby("report_date")
    return grouped["w"].sum() / grouped["cap"].sum()


def complete_weather_year_months(
    monthly_cf: pd.DataFrame,
    sites: pd.DataFrame,
    region_state: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a capacity factor for every 2007-13 month of every site.

    Args:
        monthly_cf: Output of :func:`query_pudl_monthly_capacity_factors`.
        sites: One row per (region, hydro_type) that needs a profile.
        region_state: Region -> state, used to pick donor regions.

    Returns:
        ``(completed, methods)``. ``completed`` has columns region, hydro_type,
        report_date, capacity_factor with 12 * (END_YEAR - START_YEAR + 1) rows per
        site. ``methods`` has one row per site with the ``method`` used (see the
        module docstring) and ``reported_months``.
    """
    region_state = region_state or {}
    weather_months = pd.date_range(
        f"{START_YEAR}-01-01", f"{END_YEAR}-12-01", freq="MS"
    )
    in_window = monthly_cf["report_date"].dt.year.between(START_YEAR, END_YEAR)
    window = monthly_cf.loc[in_window]
    later = monthly_cf.loc[
        monthly_cf["report_date"].dt.year.between(
            FALLBACK_START_YEAR, FALLBACK_END_YEAR
        )
    ]

    def usable(cf: pd.DataFrame) -> bool:
        return (
            len(cf) >= MIN_WEATHER_MONTH_SHARE * len(weather_months)
            and cf["capacity_factor"].mean() > 0
        )

    own = {key: cf for key, cf in window.groupby(["region", "hydro_type"])}
    usable_keys = {key for key, cf in own.items() if usable(cf)}

    completed, methods = [], []
    for region, hydro_type in (
        sites[["region", "hydro_type"]].drop_duplicates().itertuples(index=False)
    ):
        key = (region, hydro_type)
        reported = own.get(key, window.iloc[0:0])
        later_cf = later.loc[
            (later["region"] == region) & (later["hydro_type"] == hydro_type)
        ]
        later_means = _calendar_month_means(later_cf)

        if key in usable_keys:
            values = reported.set_index("report_date")["capacity_factor"].reindex(
                weather_months
            )
            fill = (
                weather_months.month.map(_calendar_month_means(reported))
                .to_series(index=weather_months)
                .fillna(
                    pd.Series(
                        weather_months.month.map(later_means), index=weather_months
                    )
                )
                .fillna(reported["capacity_factor"].mean())
            )
            values = values.fillna(fill)
            method = "reported"
        elif len(later_means) == 12 and later_means.mean() > 0:
            values = pd.Series(
                weather_months.month.map(later_means).to_numpy(), index=weather_months
            )
            method = "later_years"
        else:
            state = region_state.get(region)
            donors = [
                k
                for k in usable_keys
                if k[1] == hydro_type
                and k[0] != region
                and state is not None
                and region_state.get(k[0]) == state
            ]
            method = "donor_state"
            if not donors:
                donors = [
                    k for k in usable_keys if k[1] == hydro_type and k[0] != region
                ]
                method = "donor_national"
            if not donors:
                raise ValueError(f"No data or donor regions for {region}/{hydro_type}")
            donor_cf = pd.concat([own[k] for k in sorted(donors)])
            values = (
                _weighted_monthly_cf(donor_cf)
                .reindex(weather_months)
                .fillna(
                    pd.Series(
                        weather_months.month.map(_calendar_month_means(donor_cf)),
                        index=weather_months,
                    )
                )
            )

        if values.isna().any():
            raise ValueError(f"Could not fill every month for {region}/{hydro_type}")
        if method != "reported":
            logger.info(f"{region}/{hydro_type}: using {method} capacity factors")
        completed.append(
            pd.DataFrame(
                {
                    "region": region,
                    "hydro_type": hydro_type,
                    "report_date": weather_months,
                    "capacity_factor": values.to_numpy(),
                }
            )
        )
        methods.append(
            {
                "region": region,
                "hydro_type": hydro_type,
                "method": method,
                "reported_months": len(reported),
            }
        )

    return pd.concat(completed, ignore_index=True), pd.DataFrame(methods)


def check_profile_coverage(profiles: pd.DataFrame, site_ids) -> None:
    """Require complete 8760-hour years and reject an entirely zero site profile.

    Mirrors PowerGenome's resource-group coverage check, so gaps fail the build
    instead of a model run.
    """
    years = range(START_YEAR, END_YEAR + 1)
    expected_index = set(range(1, HOURS_PER_YEAR + 1))
    problems = []
    for site in site_ids:
        site_rows = profiles.loc[profiles["site_id"] == site]
        if site_rows.empty:
            problems.append(f"{site}: no profile")
            continue
        for year in years:
            year_rows = site_rows.loc[site_rows["weather_year"] == year, "time_index"]
            if len(year_rows) != HOURS_PER_YEAR or set(year_rows) != expected_index:
                problems.append(f"{site}/{year}: {len(year_rows)} hours")
        if not site_rows["value"].between(0, 1).all():
            problems.append(f"{site}: values outside 0-1")
        if site_rows["value"].mean() <= 0:
            problems.append(f"{site}: all-zero profile")
    if problems:
        raise ValueError("Incomplete hydro profiles: " + "; ".join(problems))


def interpolate_monthly_to_hourly(
    monthly_cf: pd.DataFrame, region: str, hydro_type: str
) -> pd.DataFrame:
    """
    Convert monthly capacity factors to hourly values.

    Repeats each monthly value for all hours in that month, then applies
    1-week moving average smoothing. Removes Dec 31 from leap years to ensure
    8760 hours per year.
    """
    region_data = (
        monthly_cf[
            (monthly_cf["region"] == region) & (monthly_cf["hydro_type"] == hydro_type)
        ]
        .sort_values("report_date")
        .copy()
    )

    if len(region_data) == 0:
        return None

    # Create date range covering all months
    date_range = pd.date_range(
        start=region_data["report_date"].min(),
        end=region_data["report_date"].max(),
        freq="MS",  # Month start
    )

    segments = []
    values = region_data.set_index("report_date")["capacity_factor"]
    for month_start in date_range:
        if month_start not in values:
            logger.warning(
                "%s/%s: no capacity factor for %s",
                region,
                hydro_type,
                month_start.strftime("%Y-%m"),
            )
            continue
        hours = month_start.days_in_month * 24
        if month_start.month == 12 and month_start.is_leap_year:
            hours -= 24
        segments.append(
            pd.DataFrame(
                {
                    "report_date": pd.date_range(month_start, periods=hours, freq="h"),
                    "capacity_factor": values.loc[month_start],
                }
            )
        )
    hourly_df = pd.concat(segments, ignore_index=True)

    # Apply 1-week (168-hour) moving average
    hourly_df["capacity_factor"] = (
        hourly_df["capacity_factor"]
        .rolling(window=HOURS_PER_WEEK, center=True, min_periods=1)
        .mean()
    )

    # Forward fill first 84 hours (half week), backward fill last 84 hours
    hourly_df["capacity_factor"] = hourly_df["capacity_factor"].ffill().bfill()

    return hourly_df


def extract_weather_years_and_time_indices(
    hourly_data: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Extract weather_year and time_index (1-8760) from hourly timestamps."""
    weather_year = hourly_data["report_date"].dt.year

    # Calculate day of year and hour
    day_of_year = hourly_data["report_date"].dt.dayofyear
    hour_of_day = hourly_data["report_date"].dt.hour + 1  # 1-24

    # Time index: (day - 1) * 24 + hour
    time_index = (day_of_year - 1) * 24 + hour_of_day

    return weather_year, time_index


def build_hydro_profiles(zone_set, parquet_path, sources) -> None:
    """Build and save hydroelectric generation profiles for one zone set."""

    try:
        # Query monthly capacity factors
        monthly_cf = query_pudl_monthly_capacity_factors(
            parquet_path, zone_set=zone_set
        )

        if len(monthly_cf) == 0:
            raise ValueError(f"No PUDL hydro data matched the {zone_set} plant map")

        # Every site in the metadata needs a profile, whether or not it has
        # usable PUDL data for 2007-13.
        metadata = build_hydro_metadata(
            pd.read_csv(GENERATORS_PATH), load_plant_region_data(zone_set)
        )
        sites = pd.concat(
            [df.assign(hydro_type=t) for t, df in metadata.items()],
            ignore_index=True,
        )
        monthly_cf, methods = complete_weather_year_months(
            monthly_cf, sites, load_region_states(zone_set, sources)
        )
        filled = methods.loc[methods["method"] != "reported"]
        if not filled.empty:
            logger.info(
                "Sites without usable 2007-13 data:\n" + filled.to_string(index=False)
            )

        regions = monthly_cf["region"].unique()
        hydro_types = ["run_of_river", "conventional"]

        # Ensure output directory exists
        output_dir = output_dir_for(zone_set)
        output_dir.mkdir(exist_ok=True)

        # Build profiles for each hydro type
        for hydro_type in hydro_types:
            logger.info(f"\nBuilding {hydro_type} hydroelectric profiles...")

            all_hourly_data = []

            for region in tqdm(regions, desc=f"Processing {hydro_type} regions"):
                hourly_data = interpolate_monthly_to_hourly(
                    monthly_cf, region, hydro_type
                )

                if hourly_data is None or len(hourly_data) == 0:
                    continue

                # Extract weather_year and time_index
                weather_year, time_index = extract_weather_years_and_time_indices(
                    hourly_data
                )

                hourly_data["site_id"] = region
                hourly_data["weather_year"] = weather_year
                hourly_data["time_index"] = time_index
                hourly_data["value"] = hourly_data["capacity_factor"]

                # Select final columns
                hourly_data = hourly_data[
                    ["site_id", "weather_year", "time_index", "value"]
                ]

                all_hourly_data.append(hourly_data)

            if not all_hourly_data:
                logger.warning(f"No data for {hydro_type}. Skipping.")
                continue

            # Combine all regions
            output_df = pd.concat(all_hourly_data, ignore_index=True)

            # Validate: no nulls, time_index 1-8760, groups by site_id/weather_year
            null_count = output_df.isnull().sum().sum()
            if null_count > 0:
                logger.warning(f"{hydro_type}: Found {null_count} null values")
            check_profile_coverage(output_df, metadata[hydro_type]["id"])

            # Save as parquet
            output_file = output_dir / PROFILE_FILENAME.format(hydro_type=hydro_type)
            input_ids = [PUDL_MONTHLY_SOURCE]
            hierarchy_id = f"zones/{zone_set}/hierarchy.csv"
            if hierarchy_id in sources.used:
                input_ids.append(hierarchy_id)
            with sources.output(output_file, input_ids) as staged:
                output_df.to_parquet(staged, compression="zstd", index=False)

            logger.info(f"\nSaved {hydro_type} profiles to {output_file}")
            logger.info(f"  Rows: {len(output_df)}")
            logger.info(f"  Regions: {output_df['site_id'].nunique()}")
            logger.info(f"  Years: {sorted(output_df['weather_year'].unique())}")
            logger.info(f"  Nulls: {null_count}")
            logger.info(
                f"  Value range: {output_df['value'].min():.3f} - {output_df['value'].max():.3f}"
            )

    except Exception as e:
        logger.error(f"Error building hydro profiles: {e}", exc_info=True)
        raise


def main(argv: list[str] | None = None) -> None:
    from locked_sources import SourceLock, add_source_options

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    add_source_options(parser)
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Only rebuild the per-type metadata CSVs from local files.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--zone-set",
        help=f"Zone set from {PLANT_REGION_MAP} (default: {LEGACY_ZONE_SET})",
    )
    selection.add_argument(
        "--all-zone-sets",
        action="store_true",
        help=f"Build every zone set in {PLANT_REGION_MAP}",
    )
    args = parser.parse_args(argv)
    try:
        zones = available_zone_sets()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    zone_set = args.zone_set if args.zone_set is not None else LEGACY_ZONE_SET
    if not args.all_zone_sets and zone_set not in zones:
        parser.error(f"Unknown zone set {zone_set!r}; available: {', '.join(zones)}")
    if not args.metadata_only:
        sources = SourceLock(args.cache_dir, args.sources_lock)
        parquet_path = sources.fetch(PUDL_MONTHLY_SOURCE)
    for selected in zones if args.all_zone_sets else [zone_set]:
        if not args.metadata_only:
            build_hydro_profiles(selected, parquet_path, sources)
        write_hydro_metadata(selected)
        write_resource_group_descriptors(output_dir_for(selected), selected)


if __name__ == "__main__":
    main()
