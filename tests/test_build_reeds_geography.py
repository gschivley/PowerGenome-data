import hashlib
from pathlib import Path

import pandas as pd
import pytest

import build_reeds_geography as geography

DATA = Path(__file__).resolve().parents[1] / "data"


def test_published_catalog_matches_counties_and_zone_set_data():
    catalog = pd.read_csv(DATA / geography.GEOGRAPHY_FILE, dtype=str)
    counties = pd.read_csv(DATA / geography.COUNTIES_FILE, dtype=str)
    assert catalog.columns.tolist() == geography.GEOGRAPHY_COLUMNS
    assert catalog.groupby("zone_set").size().to_dict() == geography.ZONE_SETS
    assert not catalog.isna().any().any()
    assert counties["county_fips"].str.fullmatch(r"[0-9]{5}").all()
    assert not counties.duplicated(["zone_set", "county_fips"]).any()

    computed = counties.groupby(["zone_set", "region"])["county_fips"].agg(geography.county_fips_md5)
    official = catalog.set_index(["zone_set", "region"])["county_fips_md5"]
    pd.testing.assert_series_equal(computed.sort_index(), official.sort_index(), check_names=False)
    # Identical footprints share a hash across zone sets.
    assert official["z134", "p12"] == official["z90", "NV_N"]

    keys = set(official.index)
    for filename in ("transmission_capacity_reeds.csv", "transmission_expansion_cost_reeds.csv"):
        rows = pd.read_csv(DATA / filename, dtype=str)
        for column in ("region_from", "region_to"):
            assert set(zip(rows["zone_set"], rows[column])) <= keys


def test_census_divisions_follow_state_groups():
    catalog = pd.read_csv(DATA / geography.GEOGRAPHY_FILE, dtype=str)
    assert (catalog.groupby("st")["cendiv"].nunique() == 1).all()
    z90 = catalog.loc[catalog["zone_set"].eq("z90")].set_index("region")
    assert z90.loc["WA_W", ["st", "cendiv"]].tolist() == ["WA", "Pacific"]


def frames(county_rows, md5=None, hierarchy_regions=("p1",)):
    counties = pd.DataFrame(county_rows, columns=["FIPS", "r"], dtype=str)
    hashes = pd.DataFrame({"r": ["p1"], "md5": [md5 or hashlib.md5(b"01001,01003").hexdigest()]})
    hierarchy = pd.DataFrame(
        {"r": list(hierarchy_regions), **{c: "x" for c in geography.HIERARCHY_COLUMNS}}
    ).assign(st="AL")
    state_groups = pd.DataFrame({"st": ["AL"], **{c: ["y"] for c in geography.STATE_GROUP_COLUMNS}})
    return counties, hashes, hierarchy, state_groups


@pytest.mark.parametrize(
    "county_rows, hierarchy_regions, expected_error",
    [
        ([("01001", "p1"), ("01001", "p1")], ("p1",), "duplicate county FIPS"),
        ([("1001", "p1")], ("p1",), "invalid county mapping"),
        ([("01003", "p1")], ("p1",), "does not match the official hash"),
        ([("01001", "p2")], ("p1",), "zonehash.csv regions"),
        ([("01003", "p1"), ("01001", "p1")], ("p2",), "hierarchy.csv regions"),
        ([("01003", "p1"), ("01001", "p1")], ("p1",), None),
    ],
)
def test_zone_geography_validates_official_sources(county_rows, hierarchy_regions, expected_error):
    counties, hashes, hierarchy, state_groups = frames(county_rows, hierarchy_regions=hierarchy_regions)
    args = dict(counties=counties, hashes=hashes, hierarchy=hierarchy,
                state_groups=state_groups, expected_zones=1)
    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            geography.zone_geography("example", **args)
        return
    catalog, membership = geography.zone_geography("example", **args)
    assert catalog.to_dict("records") == [{
        "zone_set": "example", "region": "p1", "county_fips_md5": hashes["md5"][0],
        **{c: "x" for c in geography.HIERARCHY_COLUMNS}, "st": "AL",
        **{c: "y" for c in geography.STATE_GROUP_COLUMNS},
    }]
    assert membership["county_fips"].tolist() == ["01003", "01001"]
