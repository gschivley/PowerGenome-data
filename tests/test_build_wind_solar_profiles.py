"""Offline tests for build_wind_solar_profiles.py using small synthetic inputs."""

import json

import h5py
import numpy as np
import pandas as pd
import pytest

import build_wind_solar_profiles as MODULE

HOURS = MODULE.HOURS_PER_YEAR

# Plant -> (technology, capacity, z134 region, z90 region, latitude, longitude)
PLANTS = {
    1: ("Onshore Wind Turbine", 10.0, "p1", "A", 40.0, -100.0),
    2: ("Onshore Wind Turbine", 30.0, "p1", "A", 40.5, -100.0),
    3: ("Onshore Wind Turbine", 20.0, "p2", "B", 35.0, -90.0),
    4: ("Onshore Wind Turbine", 20.0, "p2", "B", 35.1, -90.1),  # no profile
    5: ("Onshore Wind Turbine", 5.0, "p3", "B", 41.0, -100.0),  # region p3 has no profiled plant
    8: ("Solar Photovoltaic", 15.0, "p2", "B", 35.0, -90.0),
    9: ("Offshore Wind Turbine", 50.0, "p1", "A", 41.0, -70.0),
}
# z134 p1 and z90 A share counties; z90 B spans z134 p2 and p3.
FOOTPRINTS = {("z134", "p1"): "f1", ("z134", "p2"): "f2", ("z134", "p3"): "f4",
              ("z90", "A"): "f1", ("z90", "B"): "f3"}
CF = {1: 0.1, 2: 0.5, 3: 0.3, 9: 0.9}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    generators = [
        {"technology": tech, "plant_id": plant, "capacity_mw": cap / 2}
        for plant, (tech, cap, *_rest) in PLANTS.items()
        for _ in range(2)  # two units per plant
    ]
    pd.DataFrame(generators).to_csv(data / "reeds_generators_transformed.csv", index=False)
    regions = [
        {"plant_id": plant, "region": region, "zone_set": zone_set}
        for plant, (_, _, z134, z90, *_rest) in PLANTS.items()
        for zone_set, region in (("z134", z134), ("z90", z90))
    ]
    pd.DataFrame(regions).to_csv(data / "plant_region_map.csv", index=False)
    pd.DataFrame(
        [{"zone_set": z, "region": r, "county_fips_md5": f} for (z, r), f in FOOTPRINTS.items()]
    ).to_csv(data / "reeds_zone_geography.csv", index=False)
    (tmp_path / "existing_resource_groups").mkdir()
    monkeypatch.setattr(MODULE, "WEATHER_YEARS", [2007, 2015])
    return tmp_path


def coordinates():
    return pd.DataFrame(
        {"latitude": [p[4] for p in PLANTS.values()], "longitude": [p[5] for p in PLANTS.values()]},
        index=pd.Index(list(PLANTS), name="plant_id"),
    )


def write_h5(path, plants, dataset="cf_profile"):
    values = np.column_stack([np.full(HOURS, CF[p] * 1000) for p in plants]).astype(np.uint16)
    with h5py.File(path, "w") as h5:
        h5[dataset] = values
        h5["plant_id_eia"] = np.asarray(plants, dtype=np.int64)
    pd.DataFrame(
        {"plant_id_eia": plants, "latitude": [PLANTS[p][4] for p in plants],
         "longitude": [PLANTS[p][5] for p in plants]}
    ).to_csv(path.with_name(f"{path.stem}_plants.csv"), index=False)


def test_profiled_plants_without_pudl_coordinates_can_donate(repo):
    for year in MODULE.WEATHER_YEARS:
        write_h5(repo / f"wind_{year}.h5", [3, 1, 2])
    pudl = coordinates().drop(index=[1, 2, 3])  # only the plants without profiles
    profiles = MODULE.build_plant_profile_group("onshore_wind", wind_sites(), repo, pudl, set())
    assert profiles.groupby("site_id")["value"].mean()["f2"] == pytest.approx(0.3)


def wind_sites():
    generators = pd.read_csv(MODULE.GENERATORS_PATH)
    capacity = MODULE.fleet_capacity(generators, "onshore_wind")
    return MODULE.plant_sites(capacity, MODULE.load_plant_regions(), MODULE.load_footprint_ids())


def test_metadata_has_both_zone_sets_with_equal_totals(repo):
    metadata = MODULE.build_metadata(wind_sites())
    assert list(metadata.columns) == ["zone_set", "region", "capacity_mw", "id"]
    assert metadata.groupby("zone_set")["capacity_mw"].sum().to_dict() == {"z134": 85.0, "z90": 85.0}
    rows = {(r.zone_set, r.region): (r.capacity_mw, r.id) for r in metadata.itertuples()}
    assert rows[("z134", "p1")] == (40.0, "f1")
    assert rows[("z90", "A")] == (40.0, "f1")
    assert rows[("z90", "B")] == (45.0, "f3")


def test_profiles_weight_plants_by_capacity_and_borrow_nearest(repo):
    for year in MODULE.WEATHER_YEARS:
        # Plant 9 is offshore and must be ignored even though it is in the wind file.
        write_h5(repo / f"wind_{year}.h5", [9, 3, 1, 2])
    profiles = MODULE.build_plant_profile_group("onshore_wind", wind_sites(), repo, coordinates(), {9})

    metadata = MODULE.build_metadata(wind_sites())
    MODULE.check_profiles(profiles, metadata, MODULE.WEATHER_YEARS, "onshore_wind")
    means = profiles.groupby("site_id")["value"].mean()
    assert means["f1"] == pytest.approx((10 * 0.1 + 30 * 0.5) / 40)  # shared by p1 and A
    assert means["f2"] == pytest.approx(0.3)  # plant 4 borrows plant 3
    # Plant 5 is nearest to plant 2 (0.5): B = (20*0.3 + 20*0.3 + 5*0.5) / 45.
    assert means["f3"] == pytest.approx((40 * 0.3 + 5 * 0.5) / 45)
    assert means["f4"] == pytest.approx(0.5)
    assert sorted(profiles["weather_year"].unique()) == [2007, 2015]
    assert profiles["time_index"].min() == 1 and profiles["time_index"].max() == HOURS


def test_plant_missing_from_one_year_borrows_in_every_year(repo):
    write_h5(repo / "wind_2007.h5", [1, 2, 3])
    write_h5(repo / "wind_2015.h5", [1, 3])
    profiles = MODULE.build_plant_profile_group("onshore_wind", wind_sites(), repo, coordinates(), set())
    first = profiles.loc[profiles["site_id"].eq("f1")].groupby("weather_year")["value"].mean()
    # Plant 2 borrows plant 1 (nearest) in both years, so f1 is 0.1 throughout.
    assert first.to_dict() == pytest.approx({2007: 0.1, 2015: 0.1})


def test_missing_weather_year_file_is_an_error(repo):
    write_h5(repo / "wind_2007.h5", [1, 2, 3])
    with pytest.raises(FileNotFoundError, match="wind_2015.h5"):
        MODULE.build_plant_profile_group("onshore_wind", wind_sites(), repo, coordinates(), set())


def test_offshore_keeps_only_plants_with_legacy_profiles(repo):
    generators = pd.DataFrame(
        [{"technology": "Offshore Wind Turbine", "plant_id": p, "capacity_mw": 10.0}
         for p in [*MODULE.LEGACY_OFFSHORE_SITES.values(), 99999]]
    )
    capacity = MODULE.fleet_capacity(generators, "offshore_wind")
    assert set(capacity.index) == set(MODULE.LEGACY_OFFSHORE_SITES.values())

    regions = pd.DataFrame(
        [{"zone_set": z, "plant_id": p, "region": r}
         for p in capacity.index for z, r in (("z134", "p1"), ("z90", "A"))]
    )
    sites = MODULE.plant_sites(capacity, regions, MODULE.load_footprint_ids())
    legacy = pd.DataFrame(
        [{"site_id": site, "weather_year": year, "time_index": hour, "value": value}
         for value, site in enumerate(MODULE.LEGACY_OFFSHORE_SITES, start=1)
         for year in MODULE.OFFSHORE_WEATHER_YEARS for hour in range(1, HOURS + 1)]
    )
    legacy["value"] /= 10
    legacy.to_parquet(repo / "legacy.parquet")
    profiles = MODULE.build_offshore_profiles(sites, repo / "legacy.parquet")
    assert profiles["site_id"].unique().tolist() == ["f1"]
    assert profiles["value"].mean() == pytest.approx(0.25)  # equal-capacity mean of 0.1-0.4


def test_metadata_only_writes_descriptors_without_dates(repo, monkeypatch):
    monkeypatch.setattr(MODULE, "LEGACY_OFFSHORE_SITES", {"p1": 9})
    MODULE.main(["--metadata-only"])
    folder = repo / "existing_resource_groups"
    wind = json.loads((folder / "regional_wind_True.json").read_text())
    assert wind == {
        "technology": "landbasedwind",
        "existing": True,
        "metadata": "existing_onshorewind_reeds_ba_metadata.csv",
        "profiles": "onshore_wind.parquet",
    }
    offshore = pd.read_csv(folder / "existing_offshorewind_reeds_ba_metadata.csv")
    assert offshore.to_dict("records") == [
        {"zone_set": "z134", "region": "p1", "capacity_mw": 50.0, "id": "f1"},
        {"zone_set": "z90", "region": "A", "capacity_mw": 50.0, "id": "f1"},
    ]
    assert not list(folder.glob("*.sources.json"))


def test_profiles_require_plant_profile_dir():
    with pytest.raises(SystemExit):
        MODULE.main([])
