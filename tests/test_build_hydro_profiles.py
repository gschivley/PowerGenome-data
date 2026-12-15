"""Offline regression tests for build_hydro_profiles.py.

Covers the two bugs behind the "missing December" report on the
existing-renewables Zenodo release (2026.08.31):

1. A broken hours-in-month divisor made every December capacity factor
   negative, so the 0-1 clip zeroed all hydro output for December.
2. Summing plant-level PUDL net generation without restricting to
   prime_mover_code = 'HY' pulled in pumped storage (negative generation)
   and co-located thermal units, corrupting regional profiles.

The PUDL query test runs the same DuckDB SQL against a synthetic local
parquet, so no network access is required.
"""

import importlib.util
import json
import hashlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_hydro_profiles.py"
sys.path.insert(0, str(SCRIPT.parent))
from locked_sources import SourceLock

SPEC = importlib.util.spec_from_file_location("build_hydro_profiles", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

PUDL_COLUMNS = [
    "plant_id_eia",
    "generator_id",
    "report_date",
    "prime_mover_code",
    "net_generation_mwh",
    "capacity_mw",
]


def test_hydro_uses_only_z134_plant_regions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "plant_region_map.csv").write_text(
        "plant_id,region,zone_set\n1,WA_W,z90\n1,p1,z134\n"
    )
    (data / "reeds_generators_transformed.csv").write_text(
        "plant_id,technology\n1,Conventional Hydroelectric\n"
    )

    assert MODULE.merge_plant_region_hydro_data().to_dict("records") == [
        {"plant_id": 1, "region": "p1", "hydro_type": "conventional"}
    ]


def weather_months(*periods) -> pd.DatetimeIndex:
    """Month starts covering ``periods`` (default: every weather-year period)."""
    periods = periods or MODULE.WEATHER_PERIODS
    return pd.DatetimeIndex(
        [
            month
            for first, last in periods
            for month in pd.date_range(f"{first}-01-01", f"{last}-12-01", freq="MS")
        ]
    )


def monthly_pudl(plants: dict[int, tuple[float, float]]) -> pd.DataFrame:
    """Every weather-year month for each plant_id -> (capacity_mw, capacity_factor)."""
    months = weather_months()
    rows = []
    for plant_id, (capacity, cf) in plants.items():
        for month in months:
            hours = MODULE.hours_in_month(month)
            rows.append((plant_id, "1", month, "HY", capacity * cf * hours, capacity))
    return pd.DataFrame(rows, columns=PUDL_COLUMNS)


@pytest.mark.parametrize("zone_set", ["z90", "future-zones"])
def test_build_aggregates_plants_and_writes_matching_resource_groups(
    tmp_path, monkeypatch, zone_set
):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "plant_region_map.csv").write_text(
        "plant_id,region,zone_set\n"
        "1,p1,z134\n2,p2,z134\n3,p2,z134\n"
        f"1,WA_W,{zone_set}\n2,WA_W,{zone_set}\n3,WA_W,{zone_set}\n"
    )
    (data / "reeds_generators_transformed.csv").write_text(
        "plant_id,technology,capacity_mw\n"
        "1,Conventional Hydroelectric,15\n1,Conventional Hydroelectric,85\n"
        "2,Conventional Hydroelectric,50\n3,Run of River Hydroelectric,200\n"
        "3,Hydroelectric Pumped Storage,800\n"
    )
    footprints = {"p1": "hash-p1", "p2": "hash-p2", "WA_W": "hash-wa"}
    (data / "reeds_zone_geography.csv").write_text(
        "zone_set,region,county_fips_md5\n"
        "z134,p1,hash-p1\nz134,p2,hash-p2\n"
        f"{zone_set},WA_W,hash-wa\n"
    )
    source = tmp_path / "monthly.parquet"
    monthly_pudl({1: (25, 0.5), 2: (75, 0.5), 3: (25, 0.8)}).to_parquet(source)
    lock = tmp_path / "sources.lock.json"
    lock.write_text(
        json.dumps(
            {
                "lock_version": 1,
                "sources": {
                    MODULE.PUDL_MONTHLY_SOURCE: {
                        "kind": "https",
                        "url": "https://example.com/v1/monthly.parquet",
                        "checksum": "sha256:"
                        + hashlib.sha256(source.read_bytes()).hexdigest(),
                    }
                },
            }
        )
    )
    cache = tmp_path / "cache"
    local = SourceLock(cache, lock).cache_path(MODULE.PUDL_MONTHLY_SOURCE)
    local.parent.mkdir(parents=True)
    local.write_bytes(source.read_bytes())
    source_args = ["--cache-dir", str(cache), "--sources-lock", str(lock)]

    MODULE.main(source_args)
    output_dir = tmp_path / "existing_resource_groups"
    assert not list(tmp_path.glob("existing_resource_groups_*"))
    cases = [
        ("regional_hydro_True.json", False, "conventional", 0.5,
         [("z134", "p1", 100.0), ("z134", "p2", 50.0), (zone_set, "WA_W", 150.0)]),
        ("regional_small_hydro_True.json", True, "run_of_river", 0.8,
         [("z134", "p2", 200.0), (zone_set, "WA_W", 200.0)]),
    ]
    for filename, small, hydro_type, cf, expected in cases:
        descriptor = json.loads((output_dir / filename).read_text())
        assert descriptor["small"] is small
        assert descriptor["metadata"] == MODULE.METADATA_FILENAME.format(hydro_type=hydro_type)
        metadata = pd.read_csv(output_dir / descriptor["metadata"])
        assert metadata.columns.tolist() == MODULE.METADATA_COLUMNS
        rows = list(metadata[["zone_set", "region", "capacity_mw"]].itertuples(index=False, name=None))
        assert rows == sorted(expected, key=lambda row: row[0])
        assert metadata["id"].tolist() == metadata["region"].map(footprints).tolist()
        profiles = pd.read_parquet(output_dir / descriptor["profiles"])
        assert profiles.columns.tolist() == ["site_id", "weather_year", "time_index", "value"]
        assert set(profiles["site_id"]) == set(metadata["id"])
        assert profiles["value"].sub(cf).abs().max() < 1e-12


def test_shared_region_names_warn_and_keep_each_zone_sets_footprint(
    tmp_path, monkeypatch, caplog
):
    mapping = tmp_path / "plant_region_map.csv"
    mapping.write_text("plant_id,region,zone_set\n1,p1,z134\n1,p1,other\n")
    geography = tmp_path / "reeds_zone_geography.csv"
    geography.write_text("zone_set,region,county_fips_md5\nz134,p1,aaa\nother,p1,bbb\n")
    monkeypatch.setattr(MODULE, "PLANT_REGION_MAP", mapping)
    monkeypatch.setattr(MODULE, "GEOGRAPHY_PATH", geography)
    generators = pd.DataFrame(
        {"plant_id": [1], "technology": ["Conventional Hydroelectric"], "capacity_mw": [10.0]}
    )
    metadata = MODULE.build_combined_metadata(generators, ["other", "z134"])["conventional"]
    assert metadata.to_dict("records") == [
        {"zone_set": "other", "region": "p1", "capacity_mw": 10.0, "id": "bbb"},
        {"zone_set": "z134", "region": "p1", "capacity_mw": 10.0, "id": "aaa"},
    ]
    assert "region names used by several zone sets: ['p1']" in caplog.text


def test_regions_with_the_same_footprint_share_one_profile(tmp_path, monkeypatch, caplog):
    geography = tmp_path / "reeds_zone_geography.csv"
    geography.write_text(
        "zone_set,region,county_fips_md5\nz134,p12,same\nz134,p13,only134\nz90,NV_N,same\n"
    )
    monkeypatch.setattr(MODULE, "GEOGRAPHY_PATH", geography)

    def profile(site_id, value):
        return pd.DataFrame(
            {"site_id": site_id, "weather_year": 2007, "time_index": [1, 2], "value": value}
        )

    combined = MODULE.combine_profiles(
        {
            "z134": pd.concat([profile("p12", 0.5), profile("p13", 0.2)]),
            "z90": profile("NV_N", 0.5),
        },
        "conventional",
    )
    assert combined.groupby("site_id")["value"].first().to_dict() == {
        "same": 0.5, "only134": 0.2,
    }
    assert "differs" not in caplog.text

    combined = MODULE.combine_profiles(
        {"z134": profile("p12", 0.5), "z90": profile("NV_N", 0.7)}, "conventional"
    )
    assert combined["value"].tolist() == [0.5, 0.5]
    assert "z90 profile for footprint same differs from z134's; using z134" in caplog.text


def test_regions_missing_from_the_catalog_are_rejected(tmp_path, monkeypatch):
    geography = tmp_path / "reeds_zone_geography.csv"
    geography.write_text("zone_set,region,county_fips_md5\nz134,p1,aaa\n")
    monkeypatch.setattr(MODULE, "GEOGRAPHY_PATH", geography)
    frame = pd.DataFrame({"id": ["p1", "p2"]})
    with pytest.raises(ValueError, match=r"z134 regions missing from .*: \['p2'\]"):
        MODULE.assign_footprint_ids(frame, "z134", "id")
    with pytest.raises(ValueError, match="'z90' is not in"):
        MODULE.assign_footprint_ids(frame, "z90", "id")


def test_cli_builds_every_discovered_zone_set_together(tmp_path, monkeypatch):
    mapping = tmp_path / "plant_region_map.csv"
    mapping.write_text(
        "plant_id,region,zone_set\n1,NEW_A,future-zones\n2,NEW_B,future-zones\n1,WA_W,z90\n"
    )
    monkeypatch.setattr(MODULE, "PLANT_REGION_MAP", mapping)
    build = mock.Mock()
    write_metadata = mock.Mock()
    monkeypatch.setattr(MODULE, "build_hydro_profiles", build)
    monkeypatch.setattr(MODULE, "write_hydro_metadata", write_metadata)
    monkeypatch.setattr(MODULE, "write_resource_group_descriptors", mock.Mock())

    sources = mock.Mock()
    with mock.patch("locked_sources.SourceLock", return_value=sources):
        MODULE.main([])
    build.assert_called_once_with(["future-zones", "z90"], sources.fetch.return_value, sources)
    write_metadata.assert_called_once_with(["future-zones", "z90"])

    build.reset_mock()
    MODULE.main(["--metadata-only"])
    build.assert_not_called()


def test_legacy_plant_map_is_treated_as_z134(tmp_path, monkeypatch):
    mapping = tmp_path / "plant_region_map.csv"
    mapping.write_text("plant_id,region\n1,p1\n")
    monkeypatch.setattr(MODULE, "PLANT_REGION_MAP", mapping)
    assert MODULE.available_zone_sets() == ["z134"]
    assert MODULE.load_plant_region_data().to_dict("records") == [
        {"plant_id": 1, "region": "p1"}
    ]


def test_mixed_hydro_plant_assigns_pudl_generation_by_unit(tmp_path, monkeypatch):
    mapping = pd.DataFrame(
        {
            "plant_id": [1, 1],
            "generator_id": ["A", "B"],
            "region": "p1",
            "hydro_type": ["conventional", "run_of_river"],
        }
    )
    data = pd.DataFrame(
        {
            "plant_id_eia": [1, 1, 1],
            "generator_id": ["A", "B", "UNKNOWN"],
            "report_date": pd.Timestamp("2012-06-01"),
            "prime_mover_code": "HY",
            "net_generation_mwh": [18000, 36000, 72000],
            "capacity_mw": [100, 100, 100],
        }
    )
    path = tmp_path / "hydro.parquet"
    data.to_parquet(path)
    monkeypatch.setattr(
        MODULE, "merge_plant_region_hydro_data", lambda zone_set: mapping
    )
    cf = MODULE.query_pudl_monthly_capacity_factors(path).set_index("hydro_type")
    assert cf["capacity_mw"].to_dict() == {"conventional": 100, "run_of_river": 100}
    assert cf["capacity_factor"].to_dict() == {
        "conventional": 0.25,
        "run_of_river": 0.5,
    }


def test_renumbered_plant_keeps_generation_reported_under_its_old_id(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(MODULE, "PLANT_ID_SUCCESSORS", {955: 68750})
    mapping = pd.DataFrame(
        {
            "plant_id": [68750],
            "generator_id": ["HC1"],
            "region": "p80",
            "hydro_type": ["run_of_river"],
        }
    )
    data = pd.DataFrame(
        {
            "plant_id_eia": [955, 68750],
            "generator_id": ["HC1", "HC1"],
            "report_date": pd.to_datetime(["2012-06-01", "2024-06-01"]),
            "prime_mover_code": "HY",
            "net_generation_mwh": [36000, 18000],
            "capacity_mw": [100, 100],
        }
    )
    path = tmp_path / "hydro.parquet"
    data.to_parquet(path)
    monkeypatch.setattr(
        MODULE, "merge_plant_region_hydro_data", lambda zone_set: mapping
    )
    cf = MODULE.query_pudl_monthly_capacity_factors(path).set_index("report_date")
    assert cf["capacity_factor"].round(3).to_dict() == {
        pd.Timestamp("2012-06-01"): 0.5,
        pd.Timestamp("2024-06-01"): 0.25,
    }

    data.loc[1, "report_date"] = pd.Timestamp("2012-06-01")
    data.to_parquet(path)
    with pytest.raises(ValueError, match="old and new plant ID"):
        MODULE.query_pudl_monthly_capacity_factors(path)


class TestHoursInMonth(unittest.TestCase):
    """December (and every month) must get a positive calendar-hour divisor."""

    def test_true_calendar_hours(self):
        cases = {
            "2012-12-01": 744,  # the regression: old code produced -8040
            "2013-12-01": 744,
            "2007-11-01": 720,
            "2012-01-01": 744,
            "2012-02-01": 696,  # leap February
            "2013-02-01": 672,
            "2013-07-01": 744,
        }
        for date_str, expected in cases.items():
            with self.subTest(date_str):
                self.assertEqual(
                    MODULE.hours_in_month(pd.Timestamp(date_str)), expected
                )

    def test_december_cf_is_not_zeroed(self):
        pudl = pd.DataFrame(
            {
                "plant_id_eia": [1, 1],
                "report_date": pd.to_datetime(["2012-11-01", "2012-12-01"]),
                "prime_mover_code": ["HY", "HY"],
                "net_generation_mwh": [36000.0, 40000.0],
                "capacity_mw": [100.0, 100.0],
            }
        )
        region_map = pd.DataFrame(
            {"plant_id": [1], "region": ["p3"], "hydro_type": ["conventional"]}
        )
        with mock.patch.object(
            MODULE, "merge_plant_region_hydro_data", return_value=region_map
        ):
            cf = MODULE.query_pudl_monthly_capacity_factors(
                parquet_url=self._write(pudl), s3_settings=[]
            )
        dec = cf[cf["report_date"] == "2012-12-01"]["capacity_factor"].iloc[0]
        self.assertAlmostEqual(dec, 40000.0 / (100 * 744))
        self.assertGreater(dec, 0.0)
        nov = cf[cf["report_date"] == "2012-11-01"]["capacity_factor"].iloc[0]
        self.assertAlmostEqual(nov, 36000.0 / (100 * 720))

    @staticmethod
    def _write(pudl: pd.DataFrame) -> str:
        import tempfile

        tmp = tempfile.mkdtemp()
        path = Path(tmp) / "monthly.parquet"
        pudl.assign(generator_id="1").to_parquet(path)
        return str(path)


class TestPrimeMoverFilter(unittest.TestCase):
    """Only HY generators may contribute to hydro capacity factors."""

    def test_excludes_pumped_storage_and_thermal(self):
        pudl = pd.DataFrame(
            {
                "plant_id_eia": [1, 1, 1, 2],
                "report_date": pd.to_datetime(
                    ["2012-06-01", "2012-06-01", "2012-06-01", "2012-06-01"]
                ),
                # Same plant as the HY unit: pumped storage reports negative
                # net generation (it is a load); thermal inflates output.
                "prime_mover_code": ["HY", "PS", "ST", "HY"],
                "net_generation_mwh": [30000.0, -20000.0, 500000.0, 60000.0],
                "capacity_mw": [100.0, 100.0, 1900.0, 100.0],
            }
        )
        region_map = pd.DataFrame(
            {
                "plant_id": [1, 2],
                "region": ["p3", "p3"],
                "hydro_type": ["conventional", "conventional"],
            }
        )
        with mock.patch.object(
            MODULE, "merge_plant_region_hydro_data", return_value=region_map
        ):
            cf = MODULE.query_pudl_monthly_capacity_factors(
                parquet_url=TestHoursInMonth._write(pudl), s3_settings=[]
            )
        expected = (30000.0 + 60000.0) / ((100.0 + 100.0) * 720)
        self.assertAlmostEqual(cf["capacity_factor"].iloc[0], expected)
        self.assertEqual(len(cf), 1)

    def test_unreported_generation_is_not_zero_output(self):
        # Plant 2 has capacity but no reported generation (NULL). Counting it
        # as zero output would halve the capacity factor.
        pudl = pd.DataFrame(
            {
                "plant_id_eia": [1, 2],
                "report_date": pd.to_datetime(["2012-06-01", "2012-06-01"]),
                "prime_mover_code": ["HY", "HY"],
                "net_generation_mwh": [36000.0, None],
                "capacity_mw": [100.0, 100.0],
            }
        )
        region_map = pd.DataFrame(
            {
                "plant_id": [1, 2],
                "region": ["p3", "p3"],
                "hydro_type": ["conventional"] * 2,
            }
        )
        with mock.patch.object(
            MODULE, "merge_plant_region_hydro_data", return_value=region_map
        ):
            cf = MODULE.query_pudl_monthly_capacity_factors(
                parquet_url=TestHoursInMonth._write(pudl), s3_settings=[]
            )
        self.assertAlmostEqual(cf["capacity_factor"].iloc[0], 36000.0 / (100 * 720))
        self.assertEqual(cf["capacity_mw"].iloc[0], 100.0)


class TestInterpolateMonthlyToHourly(unittest.TestCase):
    def _monthly(self, rows):
        return pd.DataFrame(
            {
                "region": "p3",
                "hydro_type": "conventional",
                "report_date": pd.to_datetime([d for d, _ in rows]),
                "capacity_factor": [v for _, v in rows],
            }
        )

    def test_december_is_not_zero_after_smoothing(self):
        months = pd.date_range("2007-01-01", "2007-12-01", freq="MS")
        rows = [(m, 0.1) for m in months]
        rows[-1] = ("2007-12-01", 0.4)
        hourly = MODULE.interpolate_monthly_to_hourly(
            self._monthly(rows), "p3", "conventional"
        )
        dec = hourly[hourly["report_date"].dt.month == 12]["capacity_factor"]
        self.assertGreater(dec.min(), 0.0)
        # Raw December is flat 0.4; the 168h centered window drags the very
        # start of December toward November's 0.1 (floor ~0.25), the rest of
        # the month stays near 0.4.
        self.assertGreater(dec.min(), 0.2)
        self.assertGreater(dec.mean(), 0.35)
        self.assertLess(dec.mean(), 0.4 + 1e-9)

    def test_leap_year_keeps_8760_hours_dropping_dec31(self):
        months = pd.date_range("2012-01-01", "2012-12-01", freq="MS")
        hourly = MODULE.interpolate_monthly_to_hourly(
            self._monthly([(m, 0.5) for m in months]), "p3", "conventional"
        )
        self.assertEqual(len(hourly), 8760)
        self.assertEqual(hourly["report_date"].min(), pd.Timestamp("2012-01-01"))
        self.assertEqual(hourly["report_date"].max(), pd.Timestamp("2012-12-30 23:00"))
        _, time_index = MODULE.extract_weather_years_and_time_indices(hourly)
        self.assertEqual(sorted(time_index.unique().tolist()), list(range(1, 8761)))

    def test_missing_month_warns(self):
        rows = [
            ("2007-01-01", 0.2),
            ("2007-02-01", 0.2),
            ("2007-04-01", 0.2),
        ]
        with self.assertLogs(MODULE.logger, level="WARNING") as ctx:
            MODULE.interpolate_monthly_to_hourly(
                self._monthly(rows), "p3", "conventional"
            )
        self.assertTrue(any("2007-03" in msg for msg in ctx.output))

    def test_periods_are_smoothed_separately(self):
        rows = [(m, 0.1) for m in weather_months((2013, 2013))]
        rows += [(m, 0.9) for m in weather_months((2016, 2016))]
        with self.assertNoLogs(MODULE.logger, level="WARNING"):
            hourly = MODULE.interpolate_monthly_to_hourly(
                self._monthly(rows), "p3", "conventional"
            )
        years, _ = MODULE.extract_weather_years_and_time_indices(hourly)
        self.assertEqual(years.value_counts().sort_index().to_dict(), {2013: 8760, 2016: 8760})
        # Without the split, the weekly window would blend Dec 2013 with Jan 2016.
        self.assertTrue(hourly.loc[years == 2013, "capacity_factor"].sub(0.1).abs().lt(1e-12).all())
        self.assertTrue(hourly.loc[years == 2016, "capacity_factor"].sub(0.9).abs().lt(1e-12).all())


class TestCompleteWeatherYearMonths(unittest.TestCase):
    """Every site gets every weather-year month, even without data in a period."""

    FIRST = weather_months((2007, 2013))
    WEATHER = weather_months()
    MONTHS = 12 * len(MODULE.WEATHER_YEARS)
    LATER = pd.date_range("2014-01-01", "2025-12-01", freq="MS")

    @staticmethod
    def _cf(region, dates, values, capacity=100.0, hydro_type="run_of_river"):
        return pd.DataFrame(
            {
                "region": region,
                "hydro_type": hydro_type,
                "report_date": dates,
                "capacity_factor": values,
                "capacity_mw": capacity,
            }
        )

    def _sites(self, *regions):
        return pd.DataFrame({"region": list(regions), "hydro_type": "run_of_river"})

    def test_reported_gaps_filled_with_calendar_month_mean(self):
        values = [0.1 * d.month / 12 + 0.01 * (d.year - 2007) for d in self.WEATHER]
        cf = self._cf("p1", self.WEATHER, values)
        cf = cf.loc[cf["report_date"] != "2010-03-01"]
        out, methods = MODULE.complete_weather_year_months(cf, self._sites("p1"))
        self.assertEqual(len(out), self.MONTHS)
        self.assertEqual(methods["method"].tolist(), ["reported", "reported"])
        self.assertEqual(methods["weather_years"].tolist(), ["2007-2013", "2016-2023"])
        # Gaps are filled from the same period's calendar-month mean.
        first = cf.loc[cf["report_date"].dt.year.le(2013)]
        march = first.loc[first["report_date"].dt.month == 3, "capacity_factor"].mean()
        filled = out.loc[out["report_date"] == "2010-03-01", "capacity_factor"].iloc[0]
        self.assertAlmostEqual(filled, march)

    def test_late_reporting_site_uses_later_years(self):
        # Like p108: one zero month per weather year, real data from 2016 on.
        jan = self.FIRST[self.FIRST.month == 1][3:]
        later = self.LATER[self.LATER.year >= 2016]
        cf = pd.concat(
            [
                self._cf("p108", jan, 0.0),
                self._cf("p108", later, [0.3 + 0.02 * d.month for d in later]),
            ]
        )
        out, methods = MODULE.complete_weather_year_months(cf, self._sites("p108"))
        # 2007-13 borrows the later-year shape; 2016-23 is reported directly.
        self.assertEqual(methods["method"].tolist(), ["later_years", "reported"])
        self.assertEqual(len(out), self.MONTHS)
        july = out.loc[out["report_date"].dt.month == 7, "capacity_factor"]
        self.assertTrue((july - 0.44).abs().lt(1e-9).all())

    def test_site_without_data_uses_capacity_weighted_state_donor(self):
        cf = pd.concat(
            [
                self._cf("p1", self.WEATHER, 0.2, capacity=100.0),
                self._cf("p2", self.WEATHER, 0.5, capacity=300.0),
                self._cf("p9", self.WEATHER, 0.9, capacity=100.0),
            ]
        )
        state = {"p1": "WA", "p2": "WA", "p3": "WA", "p9": "TX"}
        out, methods = MODULE.complete_weather_year_months(cf, self._sites("p3"), state)
        self.assertEqual(methods["method"].tolist(), ["donor_state"] * 2)
        self.assertTrue((out["capacity_factor"] - 0.425).abs().lt(1e-9).all())

    def test_site_without_data_or_state_donor_uses_national(self):
        cf = self._cf("p9", self.WEATHER, 0.9)
        out, methods = MODULE.complete_weather_year_months(
            cf, self._sites("p3"), {"p3": "WA", "p9": "TX"}
        )
        self.assertEqual(methods["method"].tolist(), ["donor_national"] * 2)
        self.assertTrue((out["capacity_factor"] - 0.9).abs().lt(1e-9).all())


    def test_adding_later_period_leaves_first_period_unchanged(self):
        values = [0.2 + 0.01 * d.month + 0.001 * (d.year - 2007) for d in self.WEATHER]
        cf = self._cf("p1", self.WEATHER, values)
        cf = cf.loc[cf["report_date"] != "2010-03-01"]
        full, _ = MODULE.complete_weather_year_months(cf, self._sites("p1"))
        with mock.patch.object(MODULE, "WEATHER_PERIODS", ((2007, 2013),)):
            first_only, _ = MODULE.complete_weather_year_months(cf, self._sites("p1"))
        pd.testing.assert_frame_equal(
            full.loc[full["report_date"].dt.year.le(2013)].reset_index(drop=True),
            first_only,
        )
        self.assertFalse(full["report_date"].dt.year.eq(2014).any())


class TestCheckProfileCoverage(unittest.TestCase):
    @staticmethod
    def _profile(site, years, value=0.5, hours=8760):
        return pd.concat(
            pd.DataFrame(
                {
                    "site_id": site,
                    "weather_year": y,
                    "time_index": range(1, hours + 1),
                    "value": value,
                }
            )
            for y in years
        )

    def test_complete_profile_passes(self):
        MODULE.check_profile_coverage(self._profile("p1", MODULE.WEATHER_YEARS), ["p1"])

    def test_later_period_is_required_and_2014_2015_are_not(self):
        self.assertNotIn(2014, MODULE.WEATHER_YEARS)
        self.assertNotIn(2015, MODULE.WEATHER_YEARS)
        self.assertEqual(MODULE.WEATHER_YEARS[-8:], list(range(2016, 2024)))
        with self.assertRaisesRegex(ValueError, "p1/2016"):
            MODULE.check_profile_coverage(self._profile("p1", range(2007, 2014)), ["p1"])

    def test_missing_years_short_years_zero_and_missing_sites_fail(self):
        cases = {
            "missing years": (self._profile("p32", [2012, 2013]), "p32/2007"),
            "short years": (
                self._profile("p108", MODULE.WEATHER_YEARS, hours=744),
                "p108/2007: 744",
            ),
            "all zero": (
                self._profile("p1", MODULE.WEATHER_YEARS, value=0.0),
                "all-zero",
            ),
            "missing site": (self._profile("p1", MODULE.WEATHER_YEARS), "p2: no profile"),
        }
        for name, (profile, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                MODULE.check_profile_coverage(
                    profile,
                    (
                        ["p1", "p2"]
                        if name == "missing site"
                        else profile["site_id"].unique()
                    ),
                )


class TestBuildHydroMetadata(unittest.TestCase):
    """Conventional and run-of-river groups need separate metadata.

    A shared file made the conventional group request run-of-river-only sites
    (e.g. p133), which PowerGenome reports as missing profile coverage.
    """

    def test_capacity_split_by_hydro_type(self):
        generators = pd.DataFrame(
            {
                "plant_id": [1, 1, 2, 3, 4, 5],
                "technology": [
                    "Conventional Hydroelectric",
                    "Conventional Hydroelectric",
                    "Run of River Hydroelectric",
                    "Run of River Hydroelectric",
                    "Hydroelectric Pumped Storage",
                    "Conventional Hydroelectric",
                ],
                "capacity_mw": [100.0, 50.0, 20.0, 5.0, 900.0, 0.0],
            }
        )
        plant_region = pd.DataFrame(
            {"plant_id": [1, 2, 3, 4, 5], "region": ["p10", "p10", "p9", "p10", "p2"]}
        )
        meta = MODULE.build_hydro_metadata(generators, plant_region)

        conv = meta["conventional"]
        self.assertEqual(conv["region"].tolist(), ["p10"])
        self.assertEqual(conv["capacity_mw"].tolist(), [150.0])
        self.assertEqual(conv["id"].tolist(), conv["region"].tolist())

        ror = meta["run_of_river"]
        self.assertEqual(ror["region"].tolist(), ["p9", "p10"])
        self.assertEqual(ror["capacity_mw"].tolist(), [5.0, 20.0])

    def test_unmapped_plant_raises(self):
        generators = pd.DataFrame(
            {
                "plant_id": [1],
                "technology": ["Run of River Hydroelectric"],
                "capacity_mw": [10.0],
            }
        )
        plant_region = pd.DataFrame({"plant_id": [2], "region": ["p1"]})
        with self.assertRaisesRegex(ValueError, "plant_region_map"):
            MODULE.build_hydro_metadata(generators, plant_region)

    def test_committed_metadata_matches_inputs(self):
        root = Path(__file__).parents[1]
        generators = pd.read_csv(root / "data" / "reeds_generators_transformed.csv")
        plant_region = pd.read_csv(root / "data" / "plant_region_map.csv")
        zone_sets = sorted(plant_region["zone_set"].unique())
        with mock.patch.object(
            MODULE, "PLANT_REGION_MAP", root / "data" / "plant_region_map.csv"
        ), mock.patch.object(MODULE, "GEOGRAPHY_PATH", root / "data" / "reeds_zone_geography.csv"):
            metadata = MODULE.build_combined_metadata(generators, zone_sets)
        for hydro_type, expected in metadata.items():
            name = MODULE.METADATA_FILENAME.format(hydro_type=hydro_type)
            with self.subTest(hydro_type=hydro_type):
                committed = pd.read_csv(root / "existing_resource_groups" / name)
                self.assertEqual(sorted(committed["zone_set"].unique()), zone_sets)
                pd.testing.assert_frame_equal(committed, expected)


if __name__ == "__main__":
    unittest.main()
