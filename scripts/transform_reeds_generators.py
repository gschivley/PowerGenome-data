#!/usr/bin/env python3
"""Build the PowerGenome generator fleet and project inventory from ReEDS and PUDL."""

import argparse

import numpy as np
import pandas as pd

from locked_sources import SourceLock, add_source_options

GENERATOR_SOURCE = "capacity_exogenous/ReEDS_generator_database_final_EIA-NEMS.csv"
FLEET_ZONE_SET = "z134"
COUNTY2ZONE_SOURCES = {
    zone_set: f"zones/{zone_set}/county2zone.csv" for zone_set in ("z134", "z90")
}
COUNTY_NAMES_SOURCE = "zones/county_state.csv"
PSH_SOURCE = "storage/cap_existing_psh.csv"
EIA_YEARLY_SOURCE = "pudl/out_eia__yearly_generators.parquet"
EIA_MONTHLY_SOURCE = "pudl/core_eia860m__changelog_generators.parquet"
GENERATOR_KEY = ["plant_id", "generator_id"]
EXISTING_CODES = {"OP", "SB", "OA"}
LATE_PROPOSAL_CODES = {"U", "V", "TS"}
PROPOSAL_CODES = LATE_PROPOSAL_CODES | {"P", "L", "T", "OT", "CN", "IP"}
MODEL_CODES = EXISTING_CODES | LATE_PROPOSAL_CODES
ELECTRIC_POWER_SECTORS = {1, 2, 3}
NON_FUEL_TECHNOLOGIES = {
    "Batteries",
    "Conventional Hydroelectric",
    "Small Hydroelectric",
    "Run of River Hydroelectric",
    "Hydroelectric Pumped Storage",
    "Onshore Wind Turbine",
    "Offshore Wind Turbine",
    "Solar Photovoltaic",
    "Solar Thermal with Energy Storage",
    "Solar Thermal without Energy Storage",
}
MODEL_COLUMNS = [
    "technology",
    "plant_id",
    "generator_id",
    "capacity_mw",
    "capacity_mwh",
    "nameplate_capacity_mw",
    "winter_capacity_mw",
    "operating_year",
    "retirement_year",
    "historical_capacity_factor",
    "heat_rate_mmbtu_mwh",
    "vom_per_mwh",
    "fom_per_mwyr",
    "status_code",
    "actual_operating_date",
    "planned_operating_date",
    "eia_report_month",
    "eia_generator_id",
    "fleet_source",
    "storage_energy_source",
    "engineering_source",
]


def county_fips(values):
    return values.astype("string").str.removeprefix("p").str.zfill(5)


def reverse_excel_date_conversion(value, zero_pad=False, uppercase_format=False):
    """
    Reverse Excel's auto-conversion of strings like "1-2" to "2-Jan".

    Excel converts patterns like:
    - "1-2" -> "2-Jan" (original: month-day, Excel: day-month name)
    - "1-02" -> "2-Jan" (original with zero-padding)
    - "1-98" -> "Jan-98" (original: month-year)
    - "MAR1" -> "1-Mar" (original: uppercase month + day, no dash)

    Args:
        value: The Excel-converted string to reverse
        zero_pad: If True, pad numeric parts to 2 digits (e.g., "1-2" -> "01-02")
        uppercase_format: If True, return uppercase month+day format (e.g., "MAR1")
    """
    if pd.isna(value) or not isinstance(value, str):
        return value

    # Month name to number mapping
    month_map = {
        "jan": "1",
        "feb": "2",
        "mar": "3",
        "apr": "4",
        "may": "5",
        "jun": "6",
        "jul": "7",
        "aug": "8",
        "sep": "9",
        "oct": "10",
        "nov": "11",
        "dec": "12",
    }

    value_lower = value.lower().strip()

    # Pattern 1: "2-Jan" -> "1-2" or "1-02" or "MAR1" (day-month name -> various formats)
    for month_name, month_num in month_map.items():
        if f"-{month_name}" in value_lower:
            parts = value_lower.split("-")
            if len(parts) == 2 and parts[1] == month_name:
                day = parts[0]
                if uppercase_format:
                    # Return uppercase month + day with no dash (e.g., "MAR1")
                    return f"{month_name.upper()}{day}"
                elif zero_pad:
                    return f"{month_num.zfill(2)}-{day.zfill(2)}"
                else:
                    return f"{month_num}-{day}"

    # Pattern 2: "Jan-98" -> "1-98" (month name-year -> month-year)
    for month_name, month_num in month_map.items():
        if month_name in value_lower and "-" in value_lower:
            parts = value_lower.split("-")
            if len(parts) == 2 and parts[0] == month_name:
                year = parts[1]
                if zero_pad:
                    return f"{month_num.zfill(2)}-{year.zfill(2)}"
                else:
                    return f"{month_num}-{year}"

    return value


def fetch_reeds_data(sources):
    """Fetch ReEDS generator database from GitHub."""
    print("Fetching ReEDS data...")
    # Force T_UID to be read as string to prevent further Excel date conversion
    df = pd.read_csv(sources.fetch(GENERATOR_SOURCE), dtype={"T_UID": str})
    print(f"  Loaded {len(df):,} rows from ReEDS")
    return df


def fetch_eia_technology_names(sources):
    """Fetch and process EIA technology names from PUDL."""
    print("Fetching EIA technology names...")
    df = pd.read_parquet(
        sources.fetch(EIA_YEARLY_SOURCE),
        columns=[
            "plant_id_eia",
            "generator_id",
            "technology_description",
            "report_date",
        ],
    )
    print(f"  Loaded {len(df):,} rows from PUDL")

    df["generator_id"] = normalize_generator_id(df["generator_id"])
    df = df.dropna(subset=["generator_id", "technology_description"])
    df = df.sort_values("report_date", ascending=False, kind="stable")
    df = df.drop_duplicates(subset=["plant_id_eia", "generator_id"], keep="first")

    print(f"  Deduplicated to {len(df):,} unique plant/generator combinations")
    return df[["plant_id_eia", "generator_id", "technology_description"]]


def fetch_county_to_zone_mapping(sources, zone_set):
    """Fetch county to BA zone mapping from ReEDS."""
    print(f"Fetching {zone_set} county to zone mapping...")
    df = pd.read_csv(sources.fetch(COUNTY2ZONE_SOURCES[zone_set]))
    print(f"  Loaded {len(df):,} county mappings")

    # New ReEDS county2zone.csv uses column name "r" for the BA
    df = df.rename(columns={"r": "ba"})
    # Keep only FIPS and ba columns
    df = df[["FIPS", "ba"]].copy()

    # Convert FIPS to string with leading zeros (5 digits)
    df["FIPS"] = county_fips(df["FIPS"])

    return df


def map_reeds_tech_to_technology(tech):
    """
    Map ReEDS tech codes to technology names.
    Used as fallback when EIA match is not found.
    """
    # Common mappings
    tech_map = {
        "gas-cc": "Natural Gas Fired Combined Cycle",
        "gas-ct": "Natural Gas Fired Combustion Turbine",
        "coaloldscr": "Conventional Steam Coal",
        "coalolduns": "Conventional Steam Coal",
        "coal-new": "Conventional Steam Coal",
        "nuclear": "Nuclear",
        "pumped-hydro": "Hydroelectric Pumped Storage",
        "o-g-s": "Natural Gas Steam Turbine",
        "biopower": "Wood/Wood Waste Biomass",
        "lfill-gas": "Landfill Gas",
        "wind-ons": "Onshore Wind Turbine",
        "wind-ofs": "Offshore Wind Turbine",
        "upv": "Solar Photovoltaic",
        "dupv": "Solar Photovoltaic",
        "csp": "Solar Thermal with Energy Storage",
        "geothermal": "Geothermal",
    }

    # Check for battery
    if "battery" in tech.lower():
        return "Batteries"

    # Check for run-of-river hydro (tech contains "ND")
    if "ND" in tech and "hyd" in tech.lower():
        return "Run of River Hydroelectric"

    # Check for conventional hydro
    if "hyd" in tech.lower() and "pumped" not in tech.lower():
        return "Conventional Hydroelectric"

    # Use mapping or return as-is
    return tech_map.get(tech, tech)


def transform_reeds_data(reeds_df, eia_tech_df):
    """Transform ReEDS data to target format."""
    print("\nTransforming data...")

    status = reeds_df["status"].str.extract(r"^\(([^)]+)\)", expand=False)
    retired = status.isin(["R", "RE"]) | reeds_df["status"].eq("Retired")
    reeds_df = reeds_df.loc[~retired].copy()
    print(f"  Filtered out {retired.sum():,} retired ReEDS records")

    # Create base dataframe with column mapping
    transformed = pd.DataFrame()

    # Map columns
    transformed["plant_id"] = reeds_df["T_PID"]
    # Strip whitespace from generator_id to ensure clean merge with EIA data
    transformed["generator_id"] = normalize_generator_id(reeds_df["T_UID"])
    transformed["county_fips"] = county_fips(reeds_df["FIPS"])
    transformed["status_code"] = status.loc[reeds_df.index]
    transformed["reeds_row_id"] = reeds_df["Unique ID"]
    transformed["capacity_mw"] = reeds_df["summer_power_capacity_MW"]
    transformed["nameplate_capacity_mw"] = reeds_df["TC_NP"]
    transformed["winter_capacity_mw"] = reeds_df["TC_WIN"]
    transformed["capacity_mwh"] = reeds_df.get("energy_capacity_MWh", np.nan)
    transformed["operating_year"] = reeds_df["StartYear"]
    transformed["retirement_year"] = reeds_df["RetireYear"]
    transformed["historical_capacity_factor"] = reeds_df.get("T_CF", np.nan)

    # Convert heat rate from BTU/kWh to MMBtu/MWh
    if "HeatRate" in reeds_df.columns:
        transformed["heat_rate_mmbtu_mwh"] = reeds_df["HeatRate"] / 1000
    else:
        transformed["heat_rate_mmbtu_mwh"] = np.nan

    # Map O&M costs from ReEDS columns
    if "T_VOM" in reeds_df.columns:
        transformed["vom_per_mwh"] = pd.to_numeric(reeds_df["T_VOM"], errors="coerce")
    else:
        transformed["vom_per_mwh"] = np.nan

    if "T_FOM" in reeds_df.columns:
        # ReEDS FOM is in $/kW-yr, convert to $/MW-yr
        transformed["fom_per_mwyr"] = (
            pd.to_numeric(reeds_df["T_FOM"], errors="coerce") * 1000
        )
    else:
        transformed["fom_per_mwyr"] = np.nan

    # Store ReEDS tech for fallback
    transformed["reeds_tech"] = reeds_df["tech"]

    # Merge with EIA technology names
    print("  Joining with EIA technology names...")
    transformed = transformed.merge(
        eia_tech_df,
        left_on=["plant_id", "generator_id"],
        right_on=["plant_id_eia", "generator_id"],
        how="left",
        suffixes=("", "_eia"),
        validate="many_to_one",
    )

    # For unmatched rows, try reversing Excel date conversion and re-merge
    unmatched_mask = (
        transformed["technology_description"].isna()
        & transformed["generator_id"].notna()
    )
    unmatched_count_initial = unmatched_mask.sum()

    if unmatched_count_initial > 0:
        print(
            f"  Attempting Excel date reversal for {unmatched_count_initial:,} unmatched generators..."
        )

        # For each unmatched row, try reversing Excel date conversion with various padding combinations
        matched_count = 0
        for idx in transformed[unmatched_mask].index:
            original_id = str(transformed.at[idx, "generator_id"])
            plant_id = int(transformed.at[idx, "plant_id"])

            # Generate all possible reversed formats
            candidate_ids = []

            # Try base reversal (no padding)
            base_reversed = reverse_excel_date_conversion(original_id, zero_pad=False)
            if base_reversed != original_id:
                candidate_ids.append(base_reversed)

                # If it's a month-day pattern (e.g., "1-2"), try partial padding variants
                if "-" in base_reversed:
                    parts = base_reversed.split("-")
                    if len(parts) == 2:
                        month, day = parts
                        # Try: month-day (no pad), month-dayPadded, monthPadded-day, monthPadded-dayPadded
                        candidate_ids.extend(
                            [
                                f"{month}-{day}",  # Already added as base_reversed
                                f"{month}-{day.zfill(2)}",  # Pad day only
                                f"{month.zfill(2)}-{day}",  # Pad month only
                                f"{month.zfill(2)}-{day.zfill(2)}",  # Pad both
                            ]
                        )

                # Also try uppercase month+day format (e.g., "1-Mar" -> "MAR1")
                uppercase_variant = reverse_excel_date_conversion(
                    original_id, zero_pad=False, uppercase_format=True
                )
                if (
                    uppercase_variant != original_id
                    and uppercase_variant not in candidate_ids
                ):
                    candidate_ids.append(uppercase_variant)

            # Remove duplicates while preserving order
            seen = set()
            unique_candidates = []
            for cand in candidate_ids:
                if cand not in seen:
                    seen.add(cand)
                    unique_candidates.append(cand)

            # Try each candidate ID
            for candidate_id in unique_candidates:
                match = eia_tech_df[
                    (eia_tech_df["plant_id_eia"] == plant_id)
                    & (eia_tech_df["generator_id"] == candidate_id)
                ]

                if not match.empty:
                    transformed.at[idx, "technology_description"] = match.iloc[0][
                        "technology_description"
                    ]
                    transformed.at[idx, "generator_id"] = candidate_id
                    matched_count += 1
                    break  # Stop after first match

        if matched_count > 0:
            print(
                f"    - Matched {matched_count:,} additional generators after correction"
            )

    # Handle run-of-river hydro special case
    # If ReEDS tech contains "ND", override EIA technology name
    run_of_river_mask = transformed["reeds_tech"].str.contains(
        "ND", na=False
    ) & transformed["reeds_tech"].str.contains("hyd", case=False, na=False)

    # Apply technology mapping
    def get_technology(row):
        # First check for run-of-river override
        if "ND" in str(row["reeds_tech"]) and "hyd" in str(row["reeds_tech"]).lower():
            return "Run of River Hydroelectric"
        # Then use EIA technology if available
        elif pd.notna(row["technology_description"]):
            return row["technology_description"]
        # Fall back to mapped ReEDS tech
        else:
            return map_reeds_tech_to_technology(row["reeds_tech"])

    transformed["technology"] = transformed.apply(get_technology, axis=1)

    # Give unidentified ReEDS aggregates stable model IDs without treating them as EIA IDs.
    transformed["generator_id"] = transformed["generator_id"].fillna(
        "reeds-row-" + transformed["reeds_row_id"].astype("string")
    )
    return (
        transformed.drop(
            columns=[
                "plant_id_eia",
                "technology_description",
                "reeds_tech",
                "reeds_row_id",
            ]
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )


def normalize_generator_id(ids):
    """Normalize EIA IDs without coercing numeric-looking strings to numbers."""
    return (
        ids.astype("string")
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
        .replace("", pd.NA)
    )


def read_eia_snapshot(sources):
    path = sources.fetch(EIA_MONTHLY_SOURCE)
    month = sources.used[EIA_MONTHLY_SOURCE]["report_month"]
    as_of = pd.Period(month, freq="M").start_time
    changelog = pd.read_parquet(
        path,
        columns=[
            "plant_id_eia",
            "generator_id",
            "report_date",
            "valid_until_date",
            "operational_status_code",
            "generator_operating_date",
            "generator_retirement_date",
            "current_planned_generator_operating_date",
            "planned_generator_retirement_date",
            "technology_description",
            "capacity_mw",
            "summer_capacity_mw",
            "winter_capacity_mw",
            "energy_storage_capacity_mwh",
            "state",
            "county",
            "sector_id_eia",
            "plant_name_eia",
        ],
    ).rename(
        columns={
            "plant_id_eia": "plant_id",
            "operational_status_code": "status_code",
            "generator_operating_date": "actual_operating_date",
            "current_planned_generator_operating_date": "planned_operating_date",
            "technology_description": "technology",
            "capacity_mw": "nameplate_capacity_mw",
            "summer_capacity_mw": "capacity_mw",
            "energy_storage_capacity_mwh": "capacity_mwh",
        }
    )
    for column in [
        "report_date",
        "valid_until_date",
        "actual_operating_date",
        "planned_operating_date",
        "generator_retirement_date",
        "planned_generator_retirement_date",
    ]:
        changelog[column] = pd.to_datetime(changelog[column])
    if changelog["report_date"].max().to_period("M") != as_of.to_period("M"):
        raise ValueError(
            f"Pinned EIA-860M table does not end in reporting month {month}"
        )
    changelog["generator_id"] = normalize_generator_id(changelog["generator_id"])
    latest = changelog.loc[
        changelog["report_date"].le(as_of) & changelog["valid_until_date"].gt(as_of)
    ].copy()
    if (
        latest.duplicated(GENERATOR_KEY).any()
        or latest[GENERATOR_KEY].isna().any().any()
    ):
        raise ValueError(
            "EIA-860M snapshot must have one record per plant and generator ID"
        )
    latest["reported_storage_mwh"] = latest["capacity_mwh"].where(
        latest["capacity_mwh"].gt(0)
    )
    latest["eia_report_month"] = month
    latest["operating_year"] = latest["actual_operating_date"].dt.year.where(
        ~latest["status_code"].isin(PROPOSAL_CODES),
        latest["planned_operating_date"].dt.year,
    )
    latest["retirement_year"] = (
        latest["generator_retirement_date"]
        .combine_first(latest["planned_generator_retirement_date"])
        .dt.year
    )
    history = pd.MultiIndex.from_frame(changelog[GENERATOR_KEY])
    print(f"EIA-860M snapshot {month}: {len(latest):,} generators")
    return latest, history, as_of


def county_keys(frame, county_column):
    county = (
        frame[county_column]
        .astype("string")
        .str.lower()
        .str.replace(r"[^a-z0-9]", "", regex=True)
    )
    return frame["state"].astype("string").str.upper() + "|" + county


def map_eia_geography(eia, reeds, counties, county_zones):
    """Resolve a county FIPS and, where possible, a region in the given zone set."""
    known_plants = reeds[["T_PID", "FIPS"]].drop_duplicates()
    known_plants = known_plants.loc[~known_plants["T_PID"].duplicated(keep=False)]
    known_fips = known_plants.set_index("T_PID")["FIPS"]
    county_lookup = counties.assign(county_key=county_keys(counties, "county_name"))
    county_lookup = county_lookup.loc[
        ~county_lookup["county_key"].duplicated(keep=False)
    ]
    eia_county_key = county_keys(eia, "county")
    eia_fips = eia_county_key.map(county_lookup.set_index("county_key")["FIPS"])

    # The ReEDS crosswalk omits "City" from names of some independent cities.
    cities = county_lookup.loc[county_lookup["FIPS"].str[-3:].astype(int).ge(500)]
    city_fips = eia_county_key.str.extract(r"^(.+)city$", expand=False).map(
        cities.set_index("county_key")["FIPS"]
    )
    fips = county_fips(
        eia["plant_id"].map(known_fips).combine_first(eia_fips).combine_first(city_fips)
    )
    locations = pd.DataFrame({"plant_id": eia["plant_id"], "fips": fips}).dropna()
    conflicts = locations.groupby("plant_id")["fips"].nunique().gt(1)
    conflicting_plant = eia["plant_id"].isin(conflicts.index[conflicts])

    # EIA can use a superseded county name (for example, in Connecticut).
    # A fully mapped state wholly inside one zone still gives an exact region.
    zone_lookup = county_zones.set_index("FIPS")["ba"]
    state_regions = counties.assign(
        region=county_fips(counties["FIPS"]).map(zone_lookup)
    )
    one_region = state_regions.groupby("state")["region"].nunique(dropna=False).eq(1)
    state_lookup = (
        state_regions.loc[state_regions["state"].isin(one_region.index[one_region])]
        .drop_duplicates("state")
        .set_index("state")["region"]
    )
    region = fips.map(zone_lookup).combine_first(
        eia["state"].map(state_lookup).where(fips.isna())
    )
    return fips.mask(conflicting_plant), region.mask(conflicting_plant)


def formatted_generator_id(ids):
    """Generator IDs with ReEDS/EIA formatting differences removed."""
    return ids.str.replace(r"^QNO\.", "Q#", regex=True).str.replace(
        r"^0+(?=\d+$)", "", regex=True
    )


def check_no_duplicate_units(model):
    """Fail if an EIA-860M addition repeats a modeled unit under another ID format."""
    keys = model[["plant_id"]].assign(
        formatted_id=formatted_generator_id(model["generator_id"].astype("string"))
    )
    addition = model["fleet_source"].eq("EIA-860M addition")
    added = pd.MultiIndex.from_frame(keys.loc[addition])
    existing = pd.MultiIndex.from_frame(keys.loc[~addition])
    repeated = model.loc[addition].loc[added.isin(existing)]
    if not repeated.empty:
        units = ", ".join(
            f"{row.plant_id}/{row.generator_id}" for row in repeated.head(10).itertuples()
        )
        raise ValueError(
            f"{len(repeated)} EIA-860M additions repeat a modeled unit "
            f"({repeated['capacity_mw'].sum():,.1f} MW), e.g. {units}"
        )


def match_formatted_ids(base, eia):
    """Match unambiguous formatting variants after reserving exact ID matches.

    Variants are matched on plant and ID only, like exact matches. ReEDS and EIA
    often name a unit's technology differently (ReEDS splits hydro into run-of-river
    and conventional, for example), and requiring the same technology left the unit
    unmatched, so it entered the fleet twice: once from ReEDS and again as an
    EIA-860M addition.
    """
    base = base.copy()
    base["reeds_generator_id"] = base["generator_id"]
    base_keys = pd.MultiIndex.from_frame(base[GENERATOR_KEY])
    eia_keys = pd.MultiIndex.from_frame(eia[GENERATOR_KEY])
    unmatched_base = base.loc[~base_keys.isin(eia_keys)].copy()
    unmatched_eia = eia.loc[~eia_keys.isin(base_keys)].copy()
    match_cols = ["plant_id", "formatted_id"]
    for frame in [unmatched_base, unmatched_eia]:
        frame["formatted_id"] = formatted_generator_id(frame["generator_id"])
    left = unmatched_base.loc[~unmatched_base.duplicated(match_cols, keep=False)]
    right = unmatched_eia.loc[~unmatched_eia.duplicated(match_cols, keep=False)]
    matched = left.reset_index(names="base_row").merge(
        right[match_cols + ["generator_id"]],
        on=match_cols,
        suffixes=("_reeds", "_eia"),
        validate="one_to_one",
    )
    base.loc[matched["base_row"], "generator_id"] = matched[
        "generator_id_eia"
    ].to_numpy()
    return base


def reconcile_fleet(base, eia, history, as_of, county_zones):
    """Overlay uniquely matched units and retain unmatched proposals for review."""
    base = match_formatted_ids(base, eia)
    eia = eia.copy()
    base["region"] = pd.NA
    base[["actual_operating_date", "planned_operating_date"]] = pd.NaT
    base["eia_report_month"] = pd.NA
    base["fleet_source"] = "ReEDS"
    base["reported_storage_mwh"] = np.nan
    base[["plant_name_eia", "state", "county"]] = pd.NA
    base["sector_id_eia"] = np.nan
    base["review_reason"] = pd.NA
    base["reeds_status_code"] = base["status_code"]
    eia["review_reason"] = pd.NA
    eia["reeds_status_code"] = pd.NA
    eia["fleet_source"] = "EIA-860M addition"
    base_keys = pd.MultiIndex.from_frame(base[GENERATOR_KEY])
    eia_keys = pd.MultiIndex.from_frame(eia[GENERATOR_KEY])
    has_match = base_keys.isin(eia_keys)
    missing_proposal = (
        base["status_code"].isin(PROPOSAL_CODES) & base_keys.isin(history) & ~has_match
    )
    base.loc[missing_proposal, "review_reason"] = (
        "proposal absent from EIA-860M snapshot"
    )

    # Shared ReEDS IDs may label sequential repowerings rather than the same vintage.
    repeated_key = base.duplicated(GENERATOR_KEY, keep=False)
    base.loc[repeated_key & has_match, "review_reason"] = (
        "multiple ReEDS vintages for EIA ID"
    )
    pairs = base.loc[has_match & ~repeated_key, GENERATOR_KEY].merge(
        eia, on=GENERATOR_KEY, how="left", validate="one_to_one"
    )
    pairs.index = base.index[has_match & ~repeated_key]
    start_year = base.loc[pairs.index, "operating_year"]
    # A retired historical EIA record may share the ID of a later ReEDS vintage.
    retired_prior_vintage = pairs["status_code"].eq("RE") & pairs["retirement_year"].lt(
        start_year
    )
    # ReEDS also contains explicit future conversions of currently operating units.
    future_conversion = (
        start_year.gt(as_of.year)
        & pairs["actual_operating_date"].dt.year.lt(start_year)
        & pairs["status_code"].isin(EXISTING_CODES)
        & base.loc[pairs.index, "technology"].ne(pairs["technology"])
    )
    pairs = pairs.loc[~(retired_prior_vintage | future_conversion)]
    attrs = [
        "status_code",
        "eia_report_month",
        "actual_operating_date",
        "planned_operating_date",
        "operating_year",
        "retirement_year",
        "capacity_mw",
        "nameplate_capacity_mw",
        "winter_capacity_mw",
        "capacity_mwh",
        "reported_storage_mwh",
        "plant_name_eia",
        "state",
        "county",
        "sector_id_eia",
    ]
    for col in (
        "capacity_mw",
        "nameplate_capacity_mw",
        "winter_capacity_mw",
        "capacity_mwh",
    ):
        pairs[col] = pairs[col].where(pairs[col].gt(0))
    base.update(pairs[attrs])
    # A proposal must earn a model year from its actual EIA planned date.
    without_date = (
        pairs["status_code"].isin(PROPOSAL_CODES) & pairs["operating_year"].isna()
    )
    base.loc[pairs.index[without_date], "operating_year"] = np.nan
    base.loc[pairs.index, "fleet_source"] = "ReEDS + EIA-860M"

    additions = eia.loc[~eia_keys.isin(base_keys) & ~eia["status_code"].eq("RE")].copy()
    additions["capacity_mw"] = (
        additions["capacity_mw"]
        .where(additions["capacity_mw"].gt(0))
        .combine_first(additions["nameplate_capacity_mw"])
    )
    # ReEDS may aggregate a plant/technology under a different unit ID. Keep both
    # records visible, but withhold the unmatched EIA row until it can be reconciled.
    aliases = base.loc[
        ~has_match
        & ~missing_proposal
        & (base["retirement_year"].isna() | base["retirement_year"].ge(as_of.year)),
        ["plant_id", "technology"],
    ]
    possible_alias = pd.MultiIndex.from_frame(
        additions[["plant_id", "technology"]]
    ).isin(pd.MultiIndex.from_frame(aliases))
    additions.loc[possible_alias, "review_reason"] = (
        "possible ReEDS plant/technology alias"
    )
    outside_sector = ~additions["sector_id_eia"].isin(ELECTRIC_POWER_SECTORS)
    additions.loc[outside_sector & ~possible_alias, "review_reason"] = (
        "outside ReEDS electric-power sectors"
    )
    if additions.empty:
        fleet = base
    else:
        fleet = pd.concat([base, additions], ignore_index=True)
    proposed = fleet["status_code"].isin(LATE_PROPOSAL_CODES)
    past_year = proposed & fleet["operating_year"].lt(as_of.year)
    fleet.loc[past_year, "operating_year"] = as_of.year
    fleet.loc[past_year & fleet["review_reason"].isna(), "review_reason"] = (
        "reported start year already past"
    )
    fleet["region"] = (
        fleet["county_fips"]
        .map(county_zones.set_index("FIPS")["ba"])
        .combine_first(fleet["region"])
    )
    fleet["model_included"] = (
        fleet["status_code"].isin(MODEL_CODES)
        & fleet["operating_year"].notna()
        & fleet["capacity_mw"].gt(0)
        & fleet["technology"].notna()
        & fleet["region"].notna()
        & (
            fleet["retirement_year"].isna()
            | fleet["retirement_year"].gt(fleet["operating_year"])
        )
        & ~fleet["review_reason"].isin(
            [
                "proposal absent from EIA-860M snapshot",
                "possible ReEDS plant/technology alias",
                "outside ReEDS electric-power sectors",
            ]
        )
    )
    for condition, reason in [
        (fleet["region"].isna(), "unmapped county"),
        (fleet["technology"].isna(), "missing technology"),
        (
            fleet["operating_year"].isna() & fleet["status_code"].isin(MODEL_CODES),
            "missing in-service year",
        ),
        (
            fleet["capacity_mw"].le(0) | fleet["capacity_mw"].isna(),
            "missing or nonpositive MW",
        ),
        (
            fleet["retirement_year"].le(fleet["operating_year"]),
            "retirement at or before start",
        ),
    ]:
        fleet.loc[condition & fleet["review_reason"].isna(), "review_reason"] = reason

    # Keep successive, non-overlapping vintages. A flag keeps rejected rows auditable.
    fleet["eia_generator_id"] = fleet["generator_id"].mask(
        fleet["generator_id"].str.startswith("reeds-row-")
    )
    eligible = fleet.loc[fleet["model_included"]]
    for _, vintages in eligible.loc[
        eligible.duplicated(GENERATOR_KEY, keep=False)
    ].groupby(GENERATOR_KEY):
        previous_end = -np.inf
        for idx, unit in vintages.sort_values(
            "operating_year", kind="stable"
        ).iterrows():
            if unit["operating_year"] < previous_end:
                fleet.loc[idx, ["model_included", "review_reason"]] = [
                    False,
                    "overlapping ReEDS vintage",
                ]
                continue
            if previous_end > -np.inf:
                fleet.at[idx, "generator_id"] = (
                    f"{unit['generator_id']}-reeds-{int(unit['operating_year'])}"
                )
            previous_end = (
                unit["retirement_year"] if pd.notna(unit["retirement_year"]) else np.inf
            )

    # EIA does not report these engineering attributes. Use modeled ReEDS peers
    # so that newly represented units also work in PowerGenome's clustering.
    donor_data = fleet.loc[
        fleet["model_included"] & fleet["fleet_source"].ne("EIA-860M addition")
    ]
    recipients = fleet["model_included"] & fleet["fleet_source"].eq("EIA-860M addition")
    for column in ("heat_rate_mmbtu_mwh", "vom_per_mwh", "fom_per_mwyr"):
        donors = donor_data.loc[donor_data[column].notna()]
        weighted = (
            donors[column]
            .mul(donors["capacity_mw"])
            .groupby(donors["technology"])
            .sum()
        )
        weights = donors.groupby("technology")["capacity_mw"].sum()
        fleet.loc[recipients, column] = fleet.loc[recipients, "technology"].map(
            weighted / weights
        )
    fleet["engineering_source"] = "ReEDS"
    fleet.loc[fleet["fleet_source"].eq("EIA-860M addition"), "engineering_source"] = (
        pd.NA
    )
    has_proxy = recipients & fleet[
        ["heat_rate_mmbtu_mwh", "fom_per_mwyr", "vom_per_mwh"]
    ].notna().any(axis=1)
    fleet.loc[has_proxy, "engineering_source"] = (
        "ReEDS capacity-weighted technology average"
    )
    # A non-fuel unit has a zero fuel heat rate, including in retirement-only
    # clusters where PowerGenome still needs a numerical clustering input.
    non_fuel = fleet["technology"].isin(NON_FUEL_TECHNOLOGIES)
    fleet.loc[non_fuel & fleet["heat_rate_mmbtu_mwh"].isna(), "heat_rate_mmbtu_mwh"] = (
        0.0
    )
    return fleet


def apply_storage_energy(fleet, psh):
    fleet = fleet.copy()
    fleet["storage_energy_source"] = pd.NA
    positive_energy = fleet["capacity_mwh"].gt(0)
    fleet.loc[positive_energy, "storage_energy_source"] = "ReEDS fleet unit MWh"
    reported = fleet["reported_storage_mwh"].gt(0)
    fleet.loc[reported, "storage_energy_source"] = "EIA-860M reported unit MWh"
    duration = psh["max_energy_MWh"].div(
        psh["operational_capacity_MW"].where(psh["operational_capacity_MW"].gt(0))
    )
    county_duration = fleet["county_fips"].map(
        pd.Series(duration.to_numpy(), index=county_fips(psh["r"]))
    )
    pumped = fleet["technology"].str.contains("pumped", case=False, na=False)
    existing = fleet["status_code"].isin(EXISTING_CODES)
    mapped = pumped & existing & county_duration.gt(0) & np.isfinite(county_duration)
    fleet.loc[mapped, "capacity_mwh"] = (
        fleet.loc[mapped, "capacity_mw"] * county_duration[mapped]
    )
    fleet.loc[mapped, "storage_energy_source"] = "ReEDS county pumped-storage duration"
    # The ReEDS fleet table can impute missing pumped-storage energy using
    # battery duration. Use explicit EIA unit MWh when the county has no value.
    fallback = pumped & ~mapped & ~reported
    fleet.loc[fallback, "capacity_mwh"] = fleet.loc[fallback, "capacity_mw"] * 15.5
    fleet.loc[fallback, "storage_energy_source"] = "15.5-hour pumped-storage fallback"
    battery = fleet["technology"].str.contains("batter", case=False, na=False)
    fallback = battery & ~positive_energy
    fleet.loc[fallback, "capacity_mwh"] = fleet.loc[fallback, "capacity_mw"] * 4
    fleet.loc[fallback, "storage_energy_source"] = "4-hour battery fallback"
    return fleet


def create_plant_region_map(reeds, county_zones, additional_regions, zone_set):
    """Combine ReEDS plant counties and resolved EIA assignments for one zone set."""
    plant_fips = reeds[["T_PID", "FIPS"]].rename(columns={"T_PID": "plant_id"})
    plant_fips = plant_fips.assign(FIPS=county_fips(plant_fips["FIPS"]))
    plant_fips = plant_fips.dropna(subset=["FIPS"]).drop_duplicates()
    conflicts = plant_fips["plant_id"].duplicated(keep=False)
    if conflicts.any():
        print(
            f"  Excluding {plant_fips.loc[conflicts, 'plant_id'].nunique():,} plants with conflicting FIPS"
        )
    plant_fips = plant_fips.loc[~conflicts]

    regions = plant_fips.merge(
        county_zones, on="FIPS", how="inner", validate="many_to_one"
    )
    regions = regions[["plant_id", "ba"]].rename(columns={"ba": "region"})
    regions = pd.concat([regions, additional_regions], ignore_index=True)
    regions = regions.dropna(subset=["region"]).drop_duplicates()
    if regions["plant_id"].duplicated().any():
        raise ValueError(f"A plant was assigned to more than one {zone_set} region")
    print(
        f"{zone_set}: mapped {len(regions):,} plants to {regions['region'].nunique():,} regions"
    )
    return regions.assign(zone_set=zone_set)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_options(parser)
    args = parser.parse_args()
    sources = SourceLock(args.cache_dir, args.sources_lock)

    reeds = fetch_reeds_data(sources)
    eia_tech = fetch_eia_technology_names(sources)
    zones_by_set = {
        zone_set: fetch_county_to_zone_mapping(sources, zone_set)
        for zone_set in COUNTY2ZONE_SOURCES
    }
    county_zones = zones_by_set[FLEET_ZONE_SET]
    counties = pd.read_csv(sources.fetch(COUNTY_NAMES_SOURCE), dtype={"FIPS": str})
    psh = pd.read_csv(sources.fetch(PSH_SOURCE), dtype={"r": str})
    eia, history, as_of = read_eia_snapshot(sources)
    if (
        sources.used[EIA_YEARLY_SOURCE]["release_version"]
        != sources.used[EIA_MONTHLY_SOURCE]["release_version"]
    ):
        raise ValueError("PUDL generator tables must be pinned to the same release")
    eia["county_fips"], eia["region"] = map_eia_geography(
        eia, reeds, counties, county_zones
    )
    base = transform_reeds_data(reeds, eia_tech)
    fleet = apply_storage_energy(
        reconcile_fleet(base, eia, history, as_of, county_zones), psh
    )
    fleet = fleet.astype(
        {
            "operating_year": "Int64",
            "retirement_year": "Int64",
            "sector_id_eia": "Int64",
        }
    )
    model = fleet.loc[fleet["model_included"], MODEL_COLUMNS].copy()
    proposal_rows = fleet["status_code"].isin(PROPOSAL_CODES) | fleet[
        "reeds_status_code"
    ].isin(PROPOSAL_CODES)
    map_rows = fleet["model_included"] | proposal_rows

    fleet_regions = fleet.loc[map_rows, ["plant_id", "region"]]
    mapped_eia = eia.loc[eia["plant_id"].isin(fleet_regions["plant_id"])]
    maps = []
    for zone_set, crosswalk in zones_by_set.items():
        additional_regions = fleet_regions
        if zone_set != FLEET_ZONE_SET:
            _, region = map_eia_geography(mapped_eia, reeds, counties, crosswalk)
            additional_regions = mapped_eia[["plant_id"]].assign(region=region)
        plant_map = create_plant_region_map(
            reeds, crosswalk, additional_regions, zone_set
        )
        missing_regions = ~model["plant_id"].isin(plant_map["plant_id"])
        if missing_regions.any():
            raise ValueError(
                f"{model.loc[missing_regions, 'plant_id'].nunique()} modeled plants lack a {zone_set} assignment"
            )
        maps.append(plant_map)
    plant_regions = pd.concat(maps, ignore_index=True)
    if model.duplicated(GENERATOR_KEY).any():
        raise ValueError("The model generator IDs must be unique")
    check_no_duplicate_units(model)

    needs_review = fleet["review_reason"].notna() & fleet["review_reason"].ne(
        "outside ReEDS electric-power sectors"
    )
    projects = fleet.loc[
        proposal_rows | needs_review,
        MODEL_COLUMNS
        + [
            "plant_name_eia",
            "state",
            "county",
            "county_fips",
            "region",
            "reeds_status_code",
            "reeds_generator_id",
            "sector_id_eia",
            "model_included",
            "review_reason",
        ],
    ].copy()
    fleet_sources = (
        GENERATOR_SOURCE,
        COUNTY2ZONE_SOURCES[FLEET_ZONE_SET],
        COUNTY_NAMES_SOURCE,
        EIA_MONTHLY_SOURCE,
        EIA_YEARLY_SOURCE,
        PSH_SOURCE,
    )
    region_sources = (
        GENERATOR_SOURCE,
        *COUNTY2ZONE_SOURCES.values(),
        COUNTY_NAMES_SOURCE,
        EIA_MONTHLY_SOURCE,
    )
    for filename, data, pins in [
        ("reeds_generators_transformed.csv", model, fleet_sources),
        ("plant_region_map.csv", plant_regions, region_sources),
        ("generator_project_inventory.csv", projects, fleet_sources),
    ]:
        with sources.output(f"data/{filename}", pins) as output:
            data = data.sort_values(
                [key for key in ["zone_set", *GENERATOR_KEY] if key in data],
                kind="stable",
            )
            data.to_csv(output, index=False)
        print(f"Exported {len(data):,} rows to data/{filename}")

    print("\nModeled capacity by source and status (MW):")
    print(
        model.groupby(["fleet_source", "status_code"])["capacity_mw"]
        .agg(["size", "sum"])
        .round(1)
    )
    print("\nProject review flags:")
    print(projects["review_reason"].value_counts())
    print("\nModeled pumped-storage energy by source (MWh):")
    pumped = model["technology"].str.contains("pumped", case=False, na=False)
    print(
        model.loc[pumped]
        .groupby("storage_energy_source")["capacity_mwh"]
        .agg(["size", "sum"])
        .round(1)
    )


if __name__ == "__main__":
    main()
