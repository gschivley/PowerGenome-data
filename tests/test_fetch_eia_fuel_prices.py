import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).parents[1] / ".github/skills/eia-fuel-prices/scripts/fetch_eia_fuel_prices.py"
SPEC = importlib.util.spec_from_file_location("fetch_eia_fuel_prices", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_census_division_prices_expand_to_every_zone_set():
    bulk = pd.DataFrame(
        {
            "name": [
                "Energy Prices : Electric Power : Steam Coal, Pacific, Reference, AEO2026",
                "Energy Prices : Electric Power : Steam Coal, United States, Reference, AEO2026",
            ],
            "data": [[["2030", "2.5"], ["2031", "2.6"]], [["2030", "9"]]],
        }
    )
    regions = pd.DataFrame(
        {
            "zone_set": ["z134", "z134", "z90", "z90"],
            "region": ["p1", "p20", "WA_W", "CO_E"],
            "cendiv": ["Pacific", "Mountain", "Pacific", "Mountain"],
        }
    )
    prices = MODULE.extract_prices_from_bulk(bulk, 2026, regions)
    assert prices.columns.tolist() == MODULE.OUTPUT_COLUMNS
    assert sorted(set(zip(prices.zone_set, prices.region))) == [("z134", "p1"), ("z90", "WA_W")]
    assert prices.groupby("region").price.apply(list).to_dict() == {"WA_W": [2.5, 2.6], "p1": [2.5, 2.6]}
    assert set(prices.dollar_year) == {2025} and set(prices.scenario) == {"reference"}


def test_published_prices_cover_every_catalogued_region():
    root = Path(__file__).parents[1]
    prices = pd.read_parquet(root / "data/fuel_prices.parquet", columns=["zone_set", "region"])
    catalog = MODULE.load_zone_regions(root / "data/reeds_zone_geography.csv")
    assert set(prices.drop_duplicates().itertuples(index=False)) == set(
        catalog[["zone_set", "region"]].itertuples(index=False)
    )
