from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from transform_reeds_generators import (
    EIA_MONTHLY_SOURCE,
    apply_storage_energy,
    check_no_duplicate_units,
    create_plant_region_map,
    map_eia_geography,
    match_formatted_ids,
    read_eia_snapshot,
    reconcile_fleet,
)


def test_eia_snapshot_keeps_unchanged_units(tmp_path):
    table = pd.DataFrame(
        {
            "plant_id_eia": [1, 1, 2, 3],
            "generator_id": ["001", "001", " A ", "1"],
            "report_date": pd.to_datetime(
                ["2026-07-01", "2026-09-01", "2026-08-01", "2026-07-01"]
            ),
            "valid_until_date": pd.to_datetime(
                ["2026-09-01", "2026-10-01", "2026-10-01", "2026-09-01"]
            ),
            "operational_status_code": ["P", "U", "OP", "P"],
            "current_planned_generator_operating_date": pd.to_datetime(
                ["2027-01-01"] * 4
            ),
            "generator_operating_date": pd.to_datetime(
                [None, None, "2026-08-01", None]
            ),
            "generator_retirement_date": pd.NaT,
            "planned_generator_retirement_date": pd.NaT,
            "technology_description": "Batteries",
            "capacity_mw": 50,
            "summer_capacity_mw": 45,
            "winter_capacity_mw": 45,
            "energy_storage_capacity_mwh": 200,
            "state": "TX",
            "county": "Travis",
            "sector_id_eia": 2,
            "plant_name_eia": "Example",
        }
    )
    path = tmp_path / "generators.parquet"
    table.to_parquet(path, index=False)
    sources = SimpleNamespace(
        fetch=lambda _: path, used={EIA_MONTHLY_SOURCE: {"report_month": "2026-09"}}
    )
    latest, history, month = read_eia_snapshot(sources)

    assert month == pd.Timestamp("2026-09-01")
    assert list(latest["generator_id"]) == ["001", "A"]
    assert list(latest["status_code"]) == ["U", "OP"]
    assert list(latest["operating_year"]) == [2027, 2026]
    assert (3, "1") in history


def test_reconciliation_withholds_uncertain_additions_and_keeps_reported_dates():
    base = pd.DataFrame(
        {
            "plant_id": [1, 2, 3],
            "generator_id": ["1", "1", "1"],
            "status_code": ["U", "V", "OP"],
            "operating_year": [2027, 2027, 2020],
            "retirement_year": 2050,
            "capacity_mw": 40.0,
            "nameplate_capacity_mw": 50.0,
            "winter_capacity_mw": 45.0,
            "capacity_mwh": 160.0,
            "technology": "Batteries",
            "county_fips": "48453",
            "fom_per_mwyr": 12.0,
            "vom_per_mwh": 2.0,
            "heat_rate_mmbtu_mwh": np.nan,
        }
    )
    eia = pd.DataFrame(
        {
            "plant_id": [1, 3, 4, 5, 6],
            "generator_id": ["1", "2", "1", "1", "1"],
            "status_code": ["V", "U", "TS", "P", "U"],
            "actual_operating_date": pd.NaT,
            "planned_operating_date": pd.Timestamp("2028-04-01"),
            "operating_year": 2028,
            "retirement_year": np.nan,
            "capacity_mw": [45.0, 50.0, np.nan, 60.0, 70.0],
            "nameplate_capacity_mw": 65.0,
            "winter_capacity_mw": 50.0,
            "capacity_mwh": np.nan,
            "reported_storage_mwh": np.nan,
            "technology": "Batteries",
            "county_fips": "48453",
            "eia_report_month": "2026-09",
            "plant_name_eia": "Example",
            "state": "TX",
            "county": "Travis",
            "sector_id_eia": [2, 2, 2, 2, 4],
        }
    )
    history = pd.MultiIndex.from_tuples([(2, "1")])
    zones = pd.DataFrame({"FIPS": ["48453"], "ba": ["p1"]})

    fleet = reconcile_fleet(base, eia, history, pd.Timestamp("2026-09-01"), zones)
    modeled = fleet.loc[fleet["model_included"]].set_index("plant_id")
    assert set(modeled.index) == {1, 3, 4}
    assert modeled.loc[1, "operating_year"] == 2028
    assert modeled.loc[1, "capacity_mw"] == 45
    assert modeled.loc[4, "capacity_mw"] == 65
    assert modeled.loc[4, "fom_per_mwyr"] == 12
    excluded = fleet.loc[~fleet["model_included"]]
    assert set(excluded["review_reason"].dropna()) == {
        "proposal absent from EIA-860M snapshot",
        "possible ReEDS plant/technology alias",
        "outside ReEDS electric-power sectors",
    }


def test_pumped_hydro_uses_county_duration_only_for_existing_units():
    fleet = pd.DataFrame(
        {
            "technology": "Hydroelectric Pumped Storage",
            "status_code": ["OP", "OP", "OP", "U", "U"],
            "reeds_status_code": ["OP", "OP", "OP", "U", "U"],
            "county_fips": ["48453", "48453", "48455", "48453", "48453"],
            "capacity_mw": [100, 50, 20, 40, 30],
            "capacity_mwh": [15.0, 12.0, 55.6, 80.0, np.nan],
            "reported_storage_mwh": [np.nan, np.nan, np.nan, 80.0, np.nan],
        }
    )
    county_psh = pd.DataFrame(
        {
            "r": ["p48453", "p48455"],
            "operational_capacity_MW": [200, 0],
            "max_energy_MWh": [2000, 150],
        }
    )

    result = apply_storage_energy(fleet, county_psh)

    assert list(result["capacity_mwh"]) == pytest.approx([1000, 500, 310, 80, 465])
    assert list(result["storage_energy_source"]) == [
        "ReEDS county pumped-storage duration",
        "ReEDS county pumped-storage duration",
        "15.5-hour pumped-storage fallback",
        "EIA-860M reported unit MWh",
        "15.5-hour pumped-storage fallback",
    ]


def test_generator_id_aliases_require_unique_matches_and_reserve_exact_ids():
    base = pd.DataFrame(
        {
            "plant_id": [1, 2, 3, 3, 4, 4],
            "generator_id": ["QNO.828", "06", "001", "01", "5", "05"],
            "technology": "Solar Photovoltaic",
        }
    )
    eia = pd.DataFrame(
        {
            "plant_id": [1, 2, 3, 4],
            "generator_id": ["Q#828", "6", "1", "5"],
            "technology": "Solar Photovoltaic",
        }
    )

    matched = match_formatted_ids(base, eia)

    assert list(matched["generator_id"]) == ["Q#828", "6", "001", "01", "5", "05"]
    assert list(matched["reeds_generator_id"]) == list(base["generator_id"])


def test_eia_geography_uses_independent_city_and_single_zone_state():
    eia = pd.DataFrame(
        {
            "plant_id": [1, 2, 3, 4],
            "state": ["VA", "CT", "VA", "HI"],
            "county": ["Salem City", "New London", "Unknown", "Honolulu"],
        }
    )
    reeds = pd.DataFrame({"T_PID": [3], "FIPS": ["p51001"]})
    counties = pd.DataFrame(
        {
            "FIPS": ["51775", "51001", "09180", "09190"],
            "state": ["VA", "VA", "CT", "CT"],
            "county_name": [
                "Salem",
                "Accomack",
                "Southeastern Connecticut",
                "Western Connecticut",
            ],
        }
    )
    zones = pd.DataFrame(
        {"FIPS": counties["FIPS"], "ba": ["p118", "p119", "p132", "p132"]}
    )

    fips, region = map_eia_geography(eia, reeds, counties, zones)

    assert list(fips.fillna("")) == ["51775", "", "51001", ""]
    assert list(region.fillna("")) == ["p118", "p132", "p119", ""]


def test_plant_regions_are_unique_within_each_zone_set():
    reeds = pd.DataFrame({"T_PID": [1, 1, 2], "FIPS": ["p01001", "p01001", "p12001"]})
    z134 = pd.DataFrame({"FIPS": ["01001", "12001"], "ba": ["p101", "p107"]})
    z90 = pd.DataFrame({"FIPS": ["01001", "12001"], "ba": ["AL", "FL_N"]})
    extra_z134 = pd.DataFrame({"plant_id": [1, 3], "region": ["p101", "p107"]})
    extra_z90 = pd.DataFrame({"plant_id": [1, 3], "region": ["AL", "FL_N"]})

    result = pd.concat(
        [
            create_plant_region_map(reeds, z134, extra_z134, "z134"),
            create_plant_region_map(reeds, z90, extra_z90, "z90"),
        ]
    )

    assert not result.duplicated(["zone_set", "plant_id"]).any()
    assert result.set_index(["zone_set", "plant_id"])["region"].to_dict() == {
        ("z134", 1): "p101",
        ("z134", 2): "p107",
        ("z134", 3): "p107",
        ("z90", 1): "AL",
        ("z90", 2): "FL_N",
        ("z90", 3): "FL_N",
    }
    with pytest.raises(ValueError, match="more than one z90 region"):
        create_plant_region_map(reeds, z90, extra_z134, "z90")


def test_generator_id_aliases_match_across_technology_names():
    # ReEDS calls the plant run-of-river; EIA has only conventional hydro.
    base = pd.DataFrame(
        {
            "plant_id": [54678, 54678, 7146],
            "generator_id": ["01", "02", "02"],
            "technology": [
                "Run of River Hydroelectric",
                "Run of River Hydroelectric",
                "Natural Gas Steam Turbine",
            ],
        }
    )
    eia = pd.DataFrame(
        {
            "plant_id": [54678, 54678, 7146],
            "generator_id": ["1", "2", "2"],
            "technology": [
                "Conventional Hydroelectric",
                "Conventional Hydroelectric",
                "Petroleum Liquids",
            ],
        }
    )

    matched = match_formatted_ids(base, eia)

    assert list(matched["generator_id"]) == ["1", "2", "2"]
    assert list(matched["technology"]) == list(base["technology"])


def test_duplicate_unit_check_catches_reformatted_additions():
    model = pd.DataFrame(
        {
            "plant_id": [1, 1, 2],
            "generator_id": ["01", "1", "A"],
            "fleet_source": ["ReEDS", "EIA-860M addition", "EIA-860M addition"],
            "capacity_mw": [24.0, 24.0, 5.0],
        }
    )

    with pytest.raises(ValueError, match="1 EIA-860M additions repeat"):
        check_no_duplicate_units(model)
    check_no_duplicate_units(model.iloc[[0, 2]])
