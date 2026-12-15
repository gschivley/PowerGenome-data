import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import match_reeds_regions_to_cities as matcher


def test_geocoding_builds_geometry_from_cached_and_live_coordinates(tmp_path, monkeypatch):
    cache = tmp_path / "cities.json"
    cache.write_text(json.dumps({"Richmond, Virginia": {"latitude": 37.5, "longitude": -77.5}}))
    monkeypatch.setattr(matcher, "GEOCODE_CACHE_FILE", cache)
    geocoder = Mock()
    geocoder.geocode.return_value = SimpleNamespace(latitude=35.8, longitude=-78.6)
    monkeypatch.setattr(matcher, "Nominatim", Mock(return_value=geocoder))
    cities = pd.DataFrame({"city": ["Richmond", "Raleigh"], "state": ["Virginia", "North Carolina"]})

    result = matcher.geocode_cities(cities, delay=0)

    assert list(result.geometry.x) == [-77.5, -78.6]
    assert list(result.geometry.y) == [37.5, 35.8]
    assert result.crs.to_epsg() == 4326
    geocoder.geocode.assert_called_once_with("Raleigh, North Carolina, USA")


def test_identical_footprints_reuse_shapefile_matches():
    geography = pd.DataFrame(
        {
            "zone_set": ["z134", "z134", "z90", "z90"],
            "region": ["p12", "p13", "NV_N", "NV_S"],
            "county_fips_md5": ["same", "other", "same", "new"],
        }
    )
    shapefile_matches = pd.DataFrame(
        {
            "region": ["p12", "p13"], "city": ["Sacramento", "Reno"],
            "state": ["California", "Nevada"], "match_method": ["nearest_same_state", "within"],
            "distance_km": [402.9, 0.0],
        }
    )
    reused, remaining = matcher.reuse_shapefile_matches("z90", geography, shapefile_matches)
    assert reused.to_dict("records") == [
        {"region": "NV_N", "city": "Sacramento", "state": "California",
         "match_method": "nearest_same_state", "distance_km": 402.9}
    ]
    assert remaining == {"NV_S"}


def test_county_membership_dissolves_into_projected_regions():
    import geopandas as gpd
    from shapely.geometry import box

    counties = gpd.GeoDataFrame(
        {"GEOID": ["01001", "01003", "01005"]},
        geometry=[box(-87, 32, -86, 33), box(-86, 32, -85, 33), box(-85, 32, -84, 33)],
        crs="EPSG:4326",
    )
    membership = pd.DataFrame(
        {"region": ["A", "A", "B"], "county_fips": ["01001", "01003", "01005"]}
    )
    regions = matcher.dissolve_county_regions(counties, membership)
    assert regions["rb"].tolist() == ["A", "B"]
    assert str(regions.crs) == matcher.PROJECTED_CRS
    assert regions.area.iloc[0] > regions.area.iloc[1]

    with pytest.raises(ValueError, match="County boundaries missing"):
        matcher.dissolve_county_regions(counties, pd.DataFrame({"region": ["C"], "county_fips": ["99999"]}))
