"""
Build existing onshore wind, solar and offshore wind resource groups for every zone set.

Each technology gets one metadata CSV (``zone_set, region, capacity_mw, id``), one
tidy profile Parquet (``site_id, weather_year, time_index, value``) and one
PowerGenome descriptor in ``existing_resource_groups/``, shared by every ReEDS zone
set in ``data/plant_region_map.csv``. As for hydro, ``id`` (the profile ``site_id``)
is the region's ReEDS county-footprint hash from ``data/reeds_zone_geography.csv``,
so regions with the same counties in different zone sets share one profile.

Capacity is every modeled unit of the technology in
``data/reeds_generators_transformed.csv``, as for hydro, so each zone set's
capacity adds up to the same fleet total.

Onshore wind and solar profiles come from per-plant hourly capacity factors
(``--plant-profile-dir``): one HDF5 file per technology and weather year,
``wind_{YEAR}.h5`` (dataset ``cf_profile``) and ``solar_{YEAR}.h5`` (dataset
``cf_profile_ac``), 8760 UTC hours by plants, stored as integers in thousandths,
with the plant IDs in ``plant_id_eia``. A region's profile is the capacity-weighted
mean of its plants' profiles. A plant without a profile (e.g. not yet operating)
uses the profile of the nearest plant of the same technology that has one, by
great-circle distance. Plants with profiles are located by the coordinates in the
matching ``{tech}_{YEAR}_plants.csv``; the others by pinned PUDL EIA-860M
coordinates.
Offshore plants in ``wind_{YEAR}.h5`` are modeled as onshore plants, so they are
never used.

Offshore wind profiles come from the per-cell files in ``offshore/`` under the same
folder: ``generation/wind_{YEAR}.h5`` (dataset ``cf_profile``, one column per offshore
grid cell, same format), with columns listed in ``wind/*_{YEAR}_site_mapping.csv``
(``CPA_ID`` to ``output_col``). Existing plants use their cell from
``existing_offshore_map.csv``; other plants, such as projects under construction or
planned, use the nearest cell in ``offshore_sites.csv`` to their pinned PUDL
EIA-860M coordinates. A region's profile is the capacity-weighted mean of its
plants' cell profiles.

Pass ``--metadata-only`` to rebuild just the metadata CSVs and descriptors.
"""

import argparse
import json
import logging
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PLANT_REGION_MAP = Path("data/plant_region_map.csv")
GEOGRAPHY_PATH = Path("data/reeds_zone_geography.csv")
GENERATORS_PATH = Path("data/reeds_generators_transformed.csv")
OUTPUT_DIR = Path("existing_resource_groups")

PUDL_COORDINATES_SOURCE = "pudl/core_eia860m__changelog_generators.parquet"

# Weather years of the per-plant and per-cell profiles. 2014 and 2015 are missing, as in the
# ReEDS weather-year profiles and the hydro profiles. Each year has 8760 hours from
# Jan 1 00:00 UTC; leap years keep Feb 29 and omit Dec 31.
WEATHER_PERIODS = ((2007, 2013), (2016, 2023))
WEATHER_YEARS = [year for first, last in WEATHER_PERIODS for year in range(first, last + 1)]
HOURS_PER_YEAR = 8760
PROFILE_SCALE = 1000

OFFSHORE_DIR = "offshore"
OFFSHORE_CELLS = "offshore_sites.csv"
OFFSHORE_PLANT_CELLS = "existing_offshore_map.csv"
# A plant farther than this from every offshore cell has suspect coordinates.
MAX_OFFSHORE_CELL_KM = 25.0
EARTH_RADIUS_KM = 6371.0

METADATA_COLUMNS = ["zone_set", "region", "capacity_mw", "id"]
PROFILE_COLUMNS = ["site_id", "weather_year", "time_index", "value"]

TECHNOLOGIES = {
    "onshore_wind": {
        "technology": "Onshore Wind Turbine",
        "pg_technology": "landbasedwind",
        "metadata": "existing_onshorewind_reeds_ba_metadata.csv",
        "profiles": "onshore_wind.parquet",
        "descriptor": "regional_wind_True.json",
        "file_prefix": "wind",
        "dataset": "cf_profile",
    },
    "solar": {
        "technology": "Solar Photovoltaic",
        "pg_technology": "utilitypv",
        "metadata": "existing_solar_reeds_ba_metadata.csv",
        "profiles": "solar_photovoltaic.parquet",
        "descriptor": "regional_solar_photovoltaic_True.json",
        "file_prefix": "solar",
        "dataset": "cf_profile_ac",
    },
    "offshore_wind": {
        "technology": "Offshore Wind Turbine",
        "pg_technology": "offshorewind",
        "metadata": "existing_offshorewind_reeds_ba_metadata.csv",
        "profiles": "offshore_wind.parquet",
        "descriptor": "regional_offshorewind_True.json",
        "dataset": "cf_profile",
    },
}


def validate_zone_set_name(zone_set: str) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", zone_set):
        raise ValueError(f"Invalid zone set name: {zone_set!r}")


def load_plant_regions() -> pd.DataFrame:
    """Plant-to-region map with one row per (zone_set, plant_id)."""
    regions = pd.read_csv(PLANT_REGION_MAP, dtype={"zone_set": "string", "region": "string"})
    if "zone_set" not in regions:
        raise ValueError(f"{PLANT_REGION_MAP} needs a zone_set column")
    for zone_set in regions["zone_set"].dropna().unique():
        validate_zone_set_name(zone_set)
    if regions.duplicated(["zone_set", "plant_id"]).any():
        raise ValueError(f"Duplicate plant-region mappings in {PLANT_REGION_MAP}")
    return regions[["zone_set", "plant_id", "region"]]


def load_footprint_ids() -> pd.DataFrame:
    geography = pd.read_csv(GEOGRAPHY_PATH, dtype=str)
    return geography[["zone_set", "region", "county_fips_md5"]].rename(
        columns={"county_fips_md5": "id"}
    )


def fleet_capacity(generators: pd.DataFrame, tech: str) -> pd.Series:
    """Modeled capacity (MW) per plant for one technology, every unit included."""
    technology = TECHNOLOGIES[tech]["technology"]
    rows = generators.loc[generators["technology"].eq(technology)]
    capacity = rows.groupby("plant_id")["capacity_mw"].sum()
    capacity = capacity.loc[capacity > 0]
    if capacity.empty:
        raise ValueError(f"No {technology} capacity in the generator fleet")
    return capacity.rename("capacity_mw")


def plant_sites(capacity: pd.Series, plant_regions: pd.DataFrame, footprints: pd.DataFrame) -> pd.DataFrame:
    """Each plant's region and footprint id in every zone set."""
    plants = capacity.rename_axis("plant_id").reset_index()
    rows = []
    for zone_set, regions in plant_regions.groupby("zone_set"):
        merged = plants.merge(regions[["plant_id", "region"]], on="plant_id", how="left")
        unmapped = merged["region"].isna()
        if unmapped.any():
            raise ValueError(
                f"{zone_set}: plants missing from {PLANT_REGION_MAP}: "
                f"{sorted(merged.loc[unmapped, 'plant_id'])}"
            )
        rows.append(merged.assign(zone_set=zone_set))
    sites = pd.concat(rows, ignore_index=True).merge(
        footprints, on=["zone_set", "region"], how="left"
    )
    missing = sites.loc[sites["id"].isna(), ["zone_set", "region"]].drop_duplicates()
    if not missing.empty:
        raise ValueError(f"Regions missing from {GEOGRAPHY_PATH}: {missing.to_dict('records')}")
    return sites


def build_metadata(sites: pd.DataFrame) -> pd.DataFrame:
    metadata = sites.groupby(["zone_set", "region", "id"], as_index=False)["capacity_mw"].sum()
    metadata["capacity_mw"] = metadata["capacity_mw"].round(1)
    metadata["_n"] = metadata["region"].str.extract(r"(\d+)$", expand=False).astype(float)
    metadata = metadata.sort_values(["zone_set", "_n", "region"]).drop(columns="_n")
    totals = sites.groupby("zone_set")["capacity_mw"].sum()
    if not np.allclose(totals, totals.iloc[0]):
        raise ValueError(f"Zone set capacity totals differ: {totals.to_dict()}")
    shared = metadata.groupby("region")["zone_set"].nunique()
    if (shared > 1).any():
        logger.warning(
            "Region names used by several zone sets: %s. PowerGenome must filter this "
            "metadata on zone_set.", sorted(shared[shared > 1].index),
        )
    return metadata[METADATA_COLUMNS].reset_index(drop=True)


def unit_vectors(points: pd.DataFrame) -> np.ndarray:
    lat = np.radians(points["latitude"].to_numpy(float))
    lon = np.radians(points["longitude"].to_numpy(float))
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def nearest(points: pd.DataFrame, targets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Index into ``targets`` of the nearest target to each point, and its distance in km."""
    # Chord distance between unit vectors orders points like great-circle distance.
    chord, index = cKDTree(unit_vectors(targets)).query(unit_vectors(points))
    return index, 2 * EARTH_RADIUS_KM * np.arcsin(np.minimum(chord / 2, 1.0))


def nearest_donors(missing: list[int], donors: list[int], coordinates: pd.DataFrame) -> dict[int, int]:
    """Map each plant in ``missing`` to the nearest plant in ``donors``."""
    if not missing:
        return {}
    if not donors:
        raise ValueError("No plants with profiles to borrow from")
    absent = sorted(set(missing + donors) - set(coordinates.index))
    if absent:
        raise ValueError(f"Plants without coordinates: {absent}")
    index, _ = nearest(coordinates.loc[missing], coordinates.loc[donors])
    return dict(zip(missing, np.asarray(donors)[index].tolist()))


def profile_weights(
    sites: pd.DataFrame, profile_plants: list[int], coordinates: pd.DataFrame | None, label: str
) -> pd.DataFrame:
    """Plants-by-sites matrix of capacity shares; each site's column sums to 1.

    Rows are ``profile_plants`` (the plants with profiles). Zone sets that share a
    footprint id share plants, so their columns are identical; one is kept.
    """
    fleet = sites.drop_duplicates("plant_id").set_index("plant_id")["capacity_mw"]
    have = set(profile_plants)
    missing = sorted(set(fleet.index) - have)
    donors = sorted(have)
    donor = nearest_donors(missing, donors, coordinates) if missing else {}
    if missing:
        logger.info(
            "%s: %d plants (%.1f MW) without profiles use the nearest profiled plant",
            label, len(missing), fleet.loc[missing].sum(),
        )
    sites = sites.assign(profile_plant=sites["plant_id"].map(lambda p: p if p in have else donor[p]))
    by_zone = {}
    for zone_set, rows in sites.groupby("zone_set"):
        table = rows.pivot_table(
            index="profile_plant", columns="id", values="capacity_mw", aggfunc="sum", fill_value=0.0
        )
        by_zone[zone_set] = table / table.sum()
    index = pd.Index(profile_plants, name="profile_plant")
    columns = {}
    for zone_set, table in by_zone.items():
        table = table.reindex(index=index, fill_value=0.0)
        for site_id in table.columns:
            if site_id in columns:
                if not np.allclose(columns[site_id], table[site_id]):
                    raise ValueError(f"{label}: footprint {site_id} has different plants by zone set")
                continue
            columns[site_id] = table[site_id]
    weights = pd.DataFrame(columns, index=index)
    return weights.loc[weights.sum(axis=1) > 0]


def tidy_profiles(hourly: np.ndarray, site_ids, weather_year: int) -> pd.DataFrame:
    hours, n_sites = hourly.shape
    if hours != HOURS_PER_YEAR:
        raise ValueError(f"{weather_year}: expected {HOURS_PER_YEAR} hours, got {hours}")
    return pd.DataFrame(
        {
            "site_id": np.repeat(np.asarray(site_ids, dtype=object), hours),
            "weather_year": np.int16(weather_year),
            "time_index": np.tile(np.arange(1, hours + 1, dtype=np.int16), n_sites),
            "value": np.clip(hourly.T.reshape(-1), 0.0, 1.0).astype(np.float32),
        }
    )


def plant_profile_path(profile_dir: Path, tech: str, year: int) -> Path:
    return Path(profile_dir) / f"{TECHNOLOGIES[tech]['file_prefix']}_{year}.h5"


def read_plant_locations(path: Path) -> pd.DataFrame:
    """Latitude and longitude of each plant in the ``{tech}_{YEAR}_plants.csv`` beside ``path``."""
    table = pd.read_csv(path.with_name(f"{path.stem}_plants.csv"),
                        usecols=["plant_id_eia", "latitude", "longitude"])
    table = table.dropna().drop_duplicates("plant_id_eia")
    return table.set_index(table["plant_id_eia"].astype(np.int64).rename("plant_id"))[
        ["latitude", "longitude"]
    ]


def read_plant_ids(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        return h5["plant_id_eia"][:].astype(np.int64)


def read_plant_profiles(path: Path, dataset: str, plants: list[int]) -> np.ndarray:
    """Hours-by-plants capacity factors for ``plants``, in the order given."""
    with h5py.File(path, "r") as h5:
        ids = h5["plant_id_eia"][:].astype(np.int64)
        values = h5[dataset]
        if values.shape != (HOURS_PER_YEAR, len(ids)):
            raise ValueError(
                f"{path}: {dataset} has shape {values.shape}, expected ({HOURS_PER_YEAR}, {len(ids)})"
            )
        position = pd.Index(ids)
        if position.has_duplicates:
            raise ValueError(f"{path}: duplicate plant IDs")
        columns = position.get_indexer(plants)
        if (columns < 0).any():
            raise ValueError(f"{path}: missing plants {np.asarray(plants)[columns < 0].tolist()}")
        data = values[()]
    return data[:, columns].astype(np.float32) / PROFILE_SCALE


def build_plant_profile_group(tech, sites, profile_dir, coordinates, offshore_plants) -> pd.DataFrame:
    """Onshore wind or solar profiles from the per-plant HDF5 files."""
    config = TECHNOLOGIES[tech]
    paths = {year: plant_profile_path(profile_dir, tech, year) for year in WEATHER_YEARS}
    absent = [str(path) for path in paths.values() if not path.exists()]
    if absent:
        raise FileNotFoundError(f"Missing per-plant profiles: {absent}")
    common = None
    for path in paths.values():
        ids = set(read_plant_ids(path).tolist())
        common = ids if common is None else common & ids
    profile_plants = sorted(common - set(offshore_plants))
    # Profiled plants are located where their profiles were modeled; PUDL locates the rest.
    modeled = read_plant_locations(paths[WEATHER_YEARS[0]])
    coordinates = modeled.combine_first(coordinates)
    weights = profile_weights(sites, profile_plants, coordinates, tech)
    plants, matrix = weights.index.tolist(), weights.to_numpy(np.float32)
    frames = []
    for year, path in paths.items():
        hourly = read_plant_profiles(path, config["dataset"], plants) @ matrix
        frames.append(tidy_profiles(hourly, weights.columns, year))
        logger.info("%s %d: %d sites", tech, year, weights.shape[1])
    return pd.concat(frames, ignore_index=True)


def offshore_paths(profile_dir: Path, year: int) -> tuple[Path, Path]:
    """The offshore cell profile file for ``year`` and its column mapping."""
    offshore = Path(profile_dir) / OFFSHORE_DIR
    mappings = sorted((offshore / "wind").glob(f"*_{year}_site_mapping.csv"))
    if len(mappings) != 1:
        raise FileNotFoundError(
            f"Expected one {offshore / 'wind'}/*_{year}_site_mapping.csv, found {len(mappings)}"
        )
    return offshore / "generation" / f"wind_{year}.h5", mappings[0]


def assign_offshore_cells(plants: list[int], profile_dir: Path, coordinates: pd.DataFrame) -> pd.Series:
    """Offshore grid cell (``CPA_ID``) of each plant.

    Plants in ``existing_offshore_map.csv`` use its cell; the others use the cell
    nearest to their coordinates.
    """
    offshore = Path(profile_dir) / OFFSHORE_DIR
    mapped = pd.read_csv(offshore / OFFSHORE_PLANT_CELLS, usecols=["plant_id_eia", "CPA_ID"])
    mapped = mapped.set_index(mapped["plant_id_eia"].astype(np.int64).rename("plant_id"))["CPA_ID"]
    cells = pd.read_csv(offshore / OFFSHORE_CELLS, usecols=["CPA_ID", "latitude", "longitude"])
    unknown = sorted(set(mapped) - set(cells["CPA_ID"]))
    if unknown:
        raise ValueError(f"{OFFSHORE_PLANT_CELLS}: cells missing from {OFFSHORE_CELLS}: {unknown}")
    others = [plant for plant in plants if plant not in mapped.index]
    absent = sorted(set(others) - set(coordinates.index))
    if absent:
        raise ValueError(f"Offshore plants without coordinates: {absent}")
    assigned = mapped.loc[mapped.index.isin(plants)]
    if others:
        index, km = nearest(coordinates.loc[others], cells)
        far = [plant for plant, distance in zip(others, km) if distance > MAX_OFFSHORE_CELL_KM]
        if far:
            raise ValueError(
                f"Offshore plants more than {MAX_OFFSHORE_CELL_KM:g} km from any cell: {far}"
            )
        logger.info(
            "offshore_wind: %d plants use their nearest cell (at most %.1f km away)",
            len(others), km.max(),
        )
        assigned = pd.concat([assigned, pd.Series(cells["CPA_ID"].to_numpy()[index], index=others)])
    return assigned.astype(np.int64).loc[plants]


def read_cell_profiles(path: Path, mapping_path: Path, cells) -> np.ndarray:
    """Hours-by-cells capacity factors for ``cells`` (``CPA_ID`` values), in the order given."""
    mapping = pd.read_csv(mapping_path, usecols=["CPA_ID", "output_col"])
    if mapping["CPA_ID"].duplicated().any():
        raise ValueError(f"{mapping_path}: duplicate cells")
    column = mapping.set_index("CPA_ID")["output_col"].reindex(cells)
    if column.isna().any():
        raise ValueError(f"{mapping_path}: missing cells {column.index[column.isna()].tolist()}")
    unique = np.unique(column.to_numpy(np.int64))
    with h5py.File(path, "r") as h5:
        values = h5["cf_profile"]
        if values.shape != (HOURS_PER_YEAR, len(mapping)):
            raise ValueError(
                f"{path}: cf_profile has shape {values.shape}, expected ({HOURS_PER_YEAR}, {len(mapping)})"
            )
        data = values[:, unique]
    return data[:, np.searchsorted(unique, column.to_numpy(np.int64))].astype(np.float32) / PROFILE_SCALE


def build_offshore_profiles(sites, profile_dir, coordinates) -> pd.DataFrame:
    """Offshore wind profiles from the per-cell offshore files."""
    paths = {year: offshore_paths(profile_dir, year) for year in WEATHER_YEARS}
    absent = [str(h5) for h5, _ in paths.values() if not h5.exists()]
    if absent:
        raise FileNotFoundError(f"Missing offshore profiles: {absent}")
    plants = sorted(sites["plant_id"].unique().tolist())
    weights = profile_weights(sites, plants, None, "offshore_wind")
    cells = assign_offshore_cells(weights.index.tolist(), profile_dir, coordinates)
    matrix = weights.to_numpy(np.float32)
    frames = []
    for year, (h5, mapping) in paths.items():
        hourly = read_cell_profiles(h5, mapping, cells.to_numpy()) @ matrix
        frames.append(tidy_profiles(hourly, weights.columns, year))
        logger.info("offshore_wind %d: %d sites", year, weights.shape[1])
    return pd.concat(frames, ignore_index=True)


def load_plant_coordinates(path: Path) -> pd.DataFrame:
    """Latest reported EIA-860M latitude and longitude for each plant."""
    rows = pd.read_parquet(path, columns=["plant_id_eia", "report_date", "latitude", "longitude"])
    rows = rows.dropna(subset=["latitude", "longitude"]).sort_values("report_date")
    latest = rows.groupby("plant_id_eia")[["latitude", "longitude"]].last()
    latest.index = latest.index.astype(np.int64)
    return latest.rename_axis("plant_id")


def check_profiles(profiles: pd.DataFrame, metadata: pd.DataFrame, years, tech: str) -> None:
    if profiles.isna().any().any():
        raise ValueError(f"{tech}: profiles contain null values")
    expected = set(metadata["id"])
    if set(profiles["site_id"]) != expected:
        raise ValueError(f"{tech}: profile sites do not match metadata ids")
    counts = profiles.groupby(["site_id", "weather_year"]).size()
    if len(counts) != len(expected) * len(years) or (counts != HOURS_PER_YEAR).any():
        raise ValueError(f"{tech}: every site needs {HOURS_PER_YEAR} hours in each of {years}")
    means = profiles.groupby("site_id")["value"].mean()
    if (means <= 0).any():
        raise ValueError(f"{tech}: sites with all-zero profiles: {sorted(means[means <= 0].index)}")


def write_descriptors(output_dir: Path = OUTPUT_DIR) -> None:
    for config in TECHNOLOGIES.values():
        descriptor = {
            "technology": config["pg_technology"],
            "existing": True,
            "metadata": config["metadata"],
            "profiles": config["profiles"],
        }
        (output_dir / config["descriptor"]).write_text(json.dumps(descriptor, indent=4) + "\n")


def build_all_metadata() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    generators = pd.read_csv(GENERATORS_PATH, low_memory=False)
    plant_regions, footprints = load_plant_regions(), load_footprint_ids()
    result = {}
    for tech in TECHNOLOGIES:
        sites = plant_sites(fleet_capacity(generators, tech), plant_regions, footprints)
        result[tech] = (sites, build_metadata(sites))
    return result


def write_metadata(tech: str, metadata: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> None:
    output = output_dir / TECHNOLOGIES[tech]["metadata"]
    metadata.to_csv(output, index=False)
    totals = metadata.groupby("zone_set")["capacity_mw"].agg(regions="size", mw="sum")
    summary = ", ".join(f"{row.Index}: {row.regions} regions, {row.mw:,.1f} MW" for row in totals.itertuples())
    logger.info("Saved %s metadata to %s (%s)", tech, output, summary)


def main(argv: list[str] | None = None) -> None:
    from locked_sources import SourceLock, add_source_options

    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    add_source_options(parser)
    parser.add_argument(
        "--plant-profile-dir", type=Path,
        help="Folder with the per-plant wind_{YEAR}.h5 and solar_{YEAR}.h5 files and the offshore/ cell files",
    )
    parser.add_argument(
        "--metadata-only", action="store_true",
        help="Only rebuild the metadata CSVs and descriptors from local files.",
    )
    args = parser.parse_args(argv)
    if not args.metadata_only and args.plant_profile_dir is None:
        parser.error("--plant-profile-dir is required unless --metadata-only is given")

    OUTPUT_DIR.mkdir(exist_ok=True)
    groups = build_all_metadata()
    if not args.metadata_only:
        sources = SourceLock(args.cache_dir, args.sources_lock)
        coordinates = load_plant_coordinates(sources.fetch(PUDL_COORDINATES_SOURCE))
        generators = pd.read_csv(GENERATORS_PATH, low_memory=False)
        offshore_plants = set(
            generators.loc[generators["technology"].eq(TECHNOLOGIES["offshore_wind"]["technology"]), "plant_id"]
        )
        for tech, (sites, metadata) in groups.items():
            if tech == "offshore_wind":
                profiles = build_offshore_profiles(sites, args.plant_profile_dir, coordinates)
            else:
                profiles = build_plant_profile_group(
                    tech, sites, args.plant_profile_dir, coordinates, offshore_plants
                )
            check_profiles(profiles, metadata, WEATHER_YEARS, tech)
            output = OUTPUT_DIR / TECHNOLOGIES[tech]["profiles"]
            with sources.output(output, [PUDL_COORDINATES_SOURCE], outside_receipt=True) as staged:
                profiles.to_parquet(
                    staged,
                    compression="zstd",
                    compression_level=9,
                    index=False,
                    # time_index counts 1-8760 for every site, so delta encoding stores it in
                    # almost nothing; a dictionary would not. Capacity-weighted values are
                    # nearly all distinct, so a dictionary does not help them either.
                    use_dictionary=["site_id", "weather_year"],
                    column_encoding={"time_index": "DELTA_BINARY_PACKED"},
                )
            logger.info(
                "Saved %s profiles to %s: %d sites, mean CF %.3f",
                tech, output, profiles["site_id"].nunique(), profiles["value"].mean(),
            )
    for tech, (_, metadata) in groups.items():
        write_metadata(tech, metadata)
    write_descriptors()


if __name__ == "__main__":
    main()
