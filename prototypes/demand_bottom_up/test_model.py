"""uv run --with pytest pytest -q test_model.py  (no downloaded data needed)"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import benchmark
import build
import correct
import data_centers
import eia930
import ferc714
import ev
import outages
import refrigeration
import shapes


def test_rare_hinge_is_ignored():
    """A temperature reached in a handful of training hours must not set a slope."""
    rng = np.random.default_rng(0)
    t = np.r_[rng.uniform(10, 30, 995), np.full(5, 32.05)]
    x = np.column_stack([np.ones(1000), np.clip(t - 16, 0, None), np.clip(t - 32, 0, None)])
    y = 5 + 2 * x[:, 1]
    y[-5:] += 40  # noise in the hottest hours
    coef = shapes.fit_cells(x, y, np.zeros(1000, dtype=int))[0]
    assert coef[2] == 0
    assert abs(coef[1] - 2) < 0.1


def test_mask_pads_outage_hours(monkeypatch):
    index = pd.date_range("2023-01-01", periods=100, freq="h", tz="UTC")
    share = pd.DataFrame(0.0, index, outages.c.STATES)
    share.loc[index[50], "ME"] = 0.3
    monkeypatch.setattr(outages, "share", lambda year: share)
    mask = outages.mask(2023)
    assert mask["ME"].sum() == 2 * outages.PAD + 1 and mask["ME"].iloc[50]
    assert not mask.drop(columns="ME").to_numpy().any()


def test_score_ignores_masked_hours():
    index = pd.date_range("2023-01-01", periods=1000, freq="h", tz="UTC")
    model = pd.Series(100 + 20 * np.sin(np.arange(1000) / 4), index)
    d = pd.DataFrame({"obs": model, "model": model, "masked": False})
    d.iloc[100:150, 0] = 10.0
    d.iloc[100:150, 2] = True
    assert abs(benchmark.score(d)["energy_%"]) < 1e-9


def test_clean_drops_spikes_only():
    index = pd.date_range("2023-01-01", periods=500, freq="h", tz="UTC")
    s = pd.Series(100 + 30 * np.sin(np.arange(500) * 2 * np.pi / 24), index)
    s.iloc[[40, 200]] = [9000, 0]
    assert eia930.clean(s).isna().sum() == 2


def test_busbar_adds_average_loss():
    mw = pd.Series([50.0, 100, 150])
    added = 1 - mw.sum() / benchmark.busbar(mw).sum()
    assert abs(added - benchmark.LOSS) < 0.01


def test_cooling_and_ev_energy_rise_in_heat():
    w = pd.DataFrame({"t": [0.0, 20, 38], "twb": [-1.0, 15, 25]})
    assert data_centers.pue(w).is_monotonic_increasing
    p = ev.efficiency_penalty(np.array([-10, 20, 38]))
    assert p[0] > p[2] > p[1] == 1


def test_car_charging_keeps_its_energy(monkeypatch):
    """With no effect of temperature, a year's charging averages 1, although weekdays have more than days off."""
    index = ev.c.hours(2023)
    monkeypatch.setattr("common.weather", lambda state: pd.DataFrame({"t": 21.0}, index))
    profile = pd.DataFrame({"TX": np.repeat([1.1, 0.9], 24) / 24}, pd.MultiIndex.from_product([[0, 1], range(24)]))
    monkeypatch.setattr(ev, "tempo_profiles", lambda: profile)
    charge, _ = ev.shape("TX", index)
    assert np.isclose(charge.mean(), 1) and np.isclose(charge.max() / charge.min(), 1.1 / 0.9)


def test_growth_table_keeps_national_growth(monkeypatch):
    import project
    annual = pd.DataFrame({"residential|cooling": [10.0, 30], "industrial|food": [5.0, 5]},
                          index=["TX", "OH"])
    monkeypatch.setattr(project, "use_growth", lambda y: pd.Series(
        {("residential", "cooling"): 1.2, ("industrial", "food"): 0.9}))
    monkeypatch.setattr(project, "division_growth", lambda y: pd.DataFrame(
        {"residential": {3: 0.8, 7: 1.5}, "industrial": {3: 1.0, 7: 1.0}}))
    total = (annual * project.growth_table(2050, annual)).sum() / annual.sum()
    assert np.allclose(total, [1.2, 0.9])



@pytest.fixture
def case(tmp_path, monkeypatch):
    """Write scenario tables, load them; the reference is a small stand-in."""
    import scenario
    years = scenario.PLANNING_YEARS
    rows = pd.MultiIndex.from_product([years, outages.c.STATES], names=["planning_year", "state"])
    values = {"heating": (0.2, 0.5, 1.0), "evs": (100.0, 3000.0),
              "trucks": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5),
              "commercial_heating": (0.0, 0.0), "home_upgrades": (0.1, 0.5),
              "data_centers": (100.0, 0.5, 0.4, 1.0, np.nan)}
    ref = {k: pd.DataFrame([v] * len(rows), rows, scenario.VALUES[k]).reset_index()
           for k, v in values.items()}
    ref["data_centers"]["county"] = ""
    monkeypatch.setattr(scenario, "reference", lambda: ref)
    monkeypatch.setattr(scenario, "FOLDER", tmp_path)

    def load(**tables):
        (tmp_path / "x").mkdir()
        for name, text in tables.items():
            (tmp_path / "x" / f"{name}.csv").write_text(text)
        return scenario.load("x")
    return load


def test_scenario_state_row_beats_us_row_and_years_interpolate(case):
    h = case(heating="planning_year,state,heat_pump_share,heat_pump_efficiency\n"
                     "2030,US,0.3,\n2050,US,0.7,\n2025,TX,0.9,1.2\n")["heating"]
    assert np.isclose(h.loc[("OH", 2040), "heat_pump_share"], 0.5)
    assert h.loc[("OH", 2040), "heat_pump_efficiency"] == 1.0
    assert (h.loc["TX", "heat_pump_share"] == 0.9).all()


def test_scenario_counties_replace_the_state(case):
    d = case(data_centers="planning_year,state,county,capacity_mw,evaporative_share\n"
                          "2025,VA,51107,1000,0.4\n2050,VA,51107,6000,0\n2025,VA,51153,500,\n")
    d = d["data_centers"]
    assert list(d.loc[("VA", 2030)].index) == ["51107", "51153"]
    assert np.isclose(d.loc[("VA", 2030, "51107"), "capacity_mw"], 2000)
    assert np.isclose(d.loc[("VA", 2030, "51107"), "evaporative_share"], 0.32)
    assert d.loc[("VA", 2030, "51153"), "utilization"] == 0.5
    assert d.loc[("OH", 2030, ""), "capacity_mw"] == 100


def test_scenario_end_use_row_beats_all(case):
    e = case(end_uses="planning_year,state,sector,end_use,stock,efficiency\n"
                      "2025,US,residential,all,1.1,1\n2025,US,residential,cooling,1.2,1.5\n")["end_uses"]
    row = e.loc[("TX", 2050)]
    assert np.isclose(row["residential|cooling"], 0.8) and np.isclose(row["residential|water"], 1.1)
    assert row["commercial|cooling"] == 1


def test_scenario_rejects_typos(case):
    with pytest.raises(ValueError, match="unknown end uses"):
        case(end_uses="planning_year,state,sector,end_use,stock\n2025,US,residential,coolng,2\n")


@pytest.mark.parametrize("table, text", [
    ("data_centers", "planning_year,state,capacity_mw,utilization\n2025,TX,10,1.2\n"),
    ("data_centers", "planning_year,state,capacity_mw,cooling_efficiency\n2025,TX,10,0\n"),
    ("data_centers", "planning_year,state,capacity_mw\n2025,TX,inf\n"),
    ("data_centers", "planning_year,state,county,capacity_mw\n2025,TX,,10\n2025,TX,48001,5\n"),
    ("data_centers", "planning_year,state,county,capacity_mw\n2025,US,48001,5\n"),
    ("heating", "planning_year,state,heat_pump_efficiency\n2025,US,0\n"),
    ("end_uses", "planning_year,state,sector,end_use,efficiency\n2025,US,residential,cooling,0\n")])
def test_scenario_rejects_impossible_values(case, table, text):
    with pytest.raises(ValueError, match="out of range|not both"):
        case(**{table: text})


def test_example_in_the_readme(case):
    """The heat pump table in README.md: a ramp in Ohio, better heat pumps everywhere, nothing else."""
    text = (Path(__file__).parent / "README.md").read_text()
    rows = text[text.index("| planning_year | state | heat_pump_share |"):].split("\n\n")[0].split("\n")
    h = case(heating="\n".join(",".join(x.strip() for x in r.strip("|").split("|")) for r in rows if "---" not in r))["heating"]
    assert h.loc[("OH", 2025), "heat_pump_share"] < 0.1 and h.loc[("OH", 2050), "heat_pump_share"] == 0.6
    assert (h.loc["TX", "heat_pump_share"] == 0.2).all()  # the reference's
    assert h.loc[("OH", 2025), "heat_pump_efficiency"] == 1 and h.loc[("OH", 2050), "heat_pump_efficiency"] == 1.25


def test_heat_pumps_add_load_in_gas_states_and_save_in_resistance_states():
    import scenario
    row = {"heat_pump_efficiency": 1.0}
    def energy(state, share):
        homes = scenario.heating_stock()["homes"].loc[state]
        rest = homes["resistance"] / (homes["resistance"] + homes["other"])
        return sum(scenario.heating_energy(row | {"heat_pump_share": share, "from_resistance": rest}, state))
    assert energy("MN", 0.8) > 2 * energy("MN", 0.1)
    assert energy("FL", 0.8) < energy("FL", 0.5)


def test_refit_keeps_reference_energy_and_saves_beyond_it():
    import project
    load, shape = pd.Series([10.0, 30.0]), np.array([1.2, 0.8])
    same = project.refit(load, shape, 0.5, 0.4, 0.4)
    assert np.isclose(same.sum(), 40) and same[0] > 10  # energy stays, shape moves toward the refitted homes
    assert np.allclose(project.refit(load, shape, 0.5, 0, 0), load)
    assert np.allclose(project.refit(load, shape, 0.5, 1, 0), 10 * shape)  # all homes: half of 20, new shape
    assert project.refit(load, shape, 0.5, 0.8, 0.4).sum() < 40 < project.refit(load, shape, 0.5, 0.1, 0.4).sum()


def test_upgrade_shares_reproduce_national_saving(monkeypatch):
    import scenario
    t = pd.DataFrame({"water": [0.2, 0.4], "water_twh": [1.0, 3.0]}, ["TX", "OH"])
    monkeypatch.setattr(scenario, "home_savings", lambda: t)
    share = scenario.upgrade_share("water", 0.72)
    after = ((1 - share * (1 - t["water"])) * t["water_twh"]).sum()
    assert np.isclose(after / 4, 0.72)
    assert scenario.upgrade_share("water", 1.1) == 0 and scenario.upgrade_share("water", 0.1) == 1


def test_scenario_sets_home_upgrades(case):
    h = case(home_upgrades="planning_year,state,insulated_share\n2050,US,0.6\n")["home_upgrades"]
    assert (h["insulated_share"] == 0.6).all() and (h["heat_pump_water_heater_share"] == 0.5).all()


def test_solar_seen_changes_only_the_solar_part(monkeypatch):
    monkeypatch.setattr(benchmark, "solar_seen", lambda year, state: {"VT": 2.5}.get(state, 1))
    monkeypatch.setattr(benchmark, "winter_solar", lambda year, state: pd.Series(1.0, range(1, 13)))
    d = pd.DataFrame({"residential|other": [10.0, 10], "ev|light_duty": 0.0, "solar|small_scale": [0.0, -2]},
                     index=outages.c.hours(2023)[:2])
    assert benchmark.metered(d, "VT", 2023).tolist() == [10, 5]
    assert benchmark.metered(d, "NY", 2023).tolist() == [10, 8]


def test_region_takes_each_sector_and_solar_by_its_own_share():
    d = pd.DataFrame({"residential|other": [10.0], "industrial|steel": [20.0], "ev|light_duty": 0.0,
                      "solar|small_scale": [-4.0]}, index=outages.c.hours(2023)[:1])
    share = pd.Series({"residential": 0.5, "commercial": 1, "industrial": 0.25, "transportation": 0, "solar": 0.75})
    assert benchmark.metered(d, "NM", 2023, share).tolist() == [5 + 5 - 3]
    assert benchmark.metered_total(pd.Series([60.0], d.index), d, "NM", 2023, share).tolist() == pytest.approx([20 - 3])


def test_industry_season_moves_energy_between_months_only(monkeypatch):
    import calibrate
    index = outages.c.hours(2023)
    d = pd.DataFrame({"industrial|food": 5.0, "residential|other": 1.0}, index=index)
    season = pd.Series(1.0, range(1, 13))
    season[7] = 2.0
    season /= season.reindex(index.tz_convert("America/Denver").month).mean()
    monkeypatch.setattr(calibrate, "industry_season", lambda s, y: season)
    out = calibrate.add_season(d, "ID", 2023)
    july = index.tz_convert("America/Denver").month == 7
    assert np.isclose(out["industrial|food"].sum(), d["industrial|food"].sum())
    assert np.isclose(out["industrial|food"][july].mean() / out["industrial|food"][~july].mean(), 2)
    assert (out["residential|other"] == 1).all()


def test_cooling_lag_delays_but_keeps_energy():
    x = pd.Series(np.clip(np.sin(np.arange(24 * 30) * 2 * np.pi / 24), 0, None))
    y = x.ewm(halflife=shapes.COOLING_LAG["res"]).mean()
    assert abs(y.sum() / x.sum() - 1) < 0.02
    assert 1 <= (y[240:264].idxmax() - x[240:264].idxmax()) <= 3


def test_commercial_heating_uses_the_heat_pump_simulation(monkeypatch):
    import project
    index = pd.date_range("2023-01-01", periods=100, freq="h", tz="UTC")
    monkeypatch.setattr(project, "weather_index", lambda: index)

    class Response:
        def __init__(self, sector, state, folder=None, uses=None):
            self.peak = 9.0 if folder == project.COMMERCIAL_HEAT_PUMPS else 4.0

        def predict(self, i):
            return pd.DataFrame({"heating": np.r_[self.peak, np.ones(99)]}, index=i)
    monkeypatch.setattr(project.shapes, "Response", Response)
    hp, res = project.commercial_heating("OH")
    assert np.isclose(hp.mean(), 1) and np.isclose(res.mean(), 1)
    assert hp[0] > res[0] > 1


def test_eer_technologies_are_sorted_by_kind():
    from adp_stock import kind
    assert kind("ASHP Hybrid - Reference Natural Gas Furnace") == "heat_pump"
    assert kind("Reference Natural Gas Heat Pump  - Heating") == "other"
    assert kind("Commercial Electric Boiler") == kind("Reference Electric Furnace") == "resistance"
    assert kind("Electric Hybrid Commercial Gas Boiler") == "other"


@pytest.fixture
def depot(monkeypatch):
    """Depot charging only at 2 am local time; Saturdays use half the energy, Sundays a quarter."""
    import trucks
    night = pd.DataFrame({k: np.eye(24)[2] for k in trucks.TYPES})
    days = pd.DataFrame({k: [1.0, 0.5, 0.25] for k in trucks.TYPES})
    monkeypatch.setattr(trucks, "profiles", lambda: (night, days))
    return trucks


def test_truck_charging_before_noon_belongs_to_the_previous_day(depot):
    index = outages.c.hours(2023)
    s = depot.shapes("OH", index)["regional"]
    s = s[s > 0]
    local = s.index.tz_convert("America/New_York")
    june = local.month == 6
    by_day = s[june & (local.day != 20)].groupby(local[june & (local.day != 20)].dayofweek).mean()
    assert np.allclose(by_day / by_day.max(), [0.25, 1, 1, 1, 1, 1, 0.5])


def test_truck_load_keeps_energy_and_moves_long_haul_to_daytime(depot):
    index = outages.c.hours(2023)
    s = depot.shapes("TX", index)
    row = pd.Series(1.0, depot.COLUMNS)
    noon = s.index.tz_convert("America/Chicago").hour == 12
    for share in (0.0, 1.0):
        load = depot.load(s, pd.concat([row, pd.Series({"long_haul_en_route_share": share})]))
        assert np.isclose(load.sum() / 1e6, 6 * 8760 / 8766)
        assert (load[noon].mean() > 0) == (share > 0)
    assert np.allclose(depot.road().sum(axis=0), 1, atol=1e-3)


def test_truck_counts_compare_weekends_with_the_same_stations_weekdays():
    import truck_counts
    days = pd.date_range("2019-04-01", "2019-04-28")
    d = pd.DataFrame([(s, fc, "1", day, h, 1.0, n * (0.4 if day.dayofweek == 5 else 0.2 if day.dayofweek == 6 else 1))
                      for s, fc, n in (("a", 1, 100), ("b", 14, 10)) for day in days for h in range(24)],
                     columns=[*truck_counts.KEY, "date", "hour", "single", "combination"])
    d = d[~((d["RCSTA"] == "a") & (d["date"] == days[5]) & (d["hour"] > 3))]  # a day cut short is dropped
    table, hours = truck_counts.summarize(d)
    assert np.allclose(table.loc[("combination", "interstate"), ["saturday", "sunday"]].astype(float), [0.4, 0.2])
    assert list(hours.columns) == ["weekday", "saturday", "sunday"] and np.allclose(hours.sum(), 1)


@pytest.fixture
def pipeline(monkeypatch):
    p = pd.DataFrame({"state": ["TX", "TX", "OH", "WV"], "county": ["48001", "48003", "39001", "54001"],
                      "operating": [100.0, 0, 50, 0], "added": [0.0, 300, 100, 0]}).set_index(["state", "county"])
    monkeypatch.setattr(data_centers, "pipeline", lambda: p)


def test_data_center_growth_follows_the_pipeline_and_keeps_the_national_total(pipeline):
    it = pd.Series({"TX": 10.0, "OH": 20, "VT": 10})
    out = data_centers.site_growth(it, 2.0)
    assert np.allclose(out, [40, 30, 10]) and np.isclose(out.sum(), 80)
    assert np.allclose(data_centers.site_growth(it, 0.5), it / 2)


def test_data_center_electricity_follows_the_forecast_while_plant_improves(pipeline):
    it, years = pd.Series({"TX": 10.0, "OH": 20, "VT": 10}), [2025, 2030, 2040, 2050]
    old, new = pd.Series({"TX": 1.5, "OH": 1.4, "VT": 1.3}), pd.Series({"TX": 1.2, "OH": 1.1, "VT": 1.1})
    growth = [1.0, 1.3, 2.0, 3.4]
    path = data_centers.grow_energy(it, growth, years, old, new)
    energy = [sum(path.loc[s, y] * (e * new[s] + (1 - e) * old[s])
                  for s in it.index for e in [data_centers.efficient_share(path.loc[s], years)[i]]) for i, y in enumerate(years)]
    assert np.allclose(energy, np.array(growth) * (it * old).sum(), rtol=1e-6)
    assert np.allclose(path[2025], it) and path[2050].sum() > 3.4 * it.sum()  # more computing for the same electricity


def test_counties_add_up_to_the_state(pipeline):
    assert data_centers.by_county("TX", 40, 10).to_dict() == {"48001": 10, "48003": 30}
    assert data_centers.by_county("TX", 5, 10).to_dict() == {"48001": 5}  # shrinking
    for state in ("VT", "WV"):  # not in the county data; nothing there
        assert data_centers.by_county(state, 7, 7).to_dict() == {"": 7}


def test_state_sites_are_split_without_changing_the_load(pipeline):
    import project
    w = pd.DataFrame({"t": [0.0, 35], "twb": [-1.0, 25]})
    row = {"capacity_mw": 80.0, "utilization": 0.5, "evaporative_share": 0.4, "cooling_efficiency": 1.0,
           "efficient_share": 0.0}
    it, cooling = project.data_center_load("TX", pd.DataFrame([row], [""]), w, 10)
    assert it.to_dict() == {"48001": 10, "48003": 30}
    assert np.allclose(cooling.sum(axis=1), 40 * (data_centers.pue(w) - 1))
    _, none = project.data_center_load("TX", pd.DataFrame([row | {"capacity_mw": 0.0}], [""]), w, 0)
    assert (none.sum(axis=1) == 0).all() and len(none) == len(w)
    mine, _ = project.data_center_load("TX", pd.DataFrame([row], ["48301"]), w, 10)
    assert mine.to_dict() == {"48301": 40}


def test_idle_data_centers_have_no_load(pipeline):
    import project
    w = pd.DataFrame({"t": [0.0, 35], "twb": [-1.0, 25]})
    row = {"capacity_mw": 500.0, "utilization": 0.0, "evaporative_share": 0.4, "cooling_efficiency": 1.0, "efficient_share": 0.0}
    for county in ("", "48001"):
        it, cooling = project.data_center_load("TX", pd.DataFrame([row], [county]), w, 10)
        assert it.sum() == 0 and (cooling.sum(axis=1) == 0).all() and cooling.notna().all().all()


def test_old_projections_are_refused(tmp_path, monkeypatch):
    import json
    import project
    monkeypatch.setattr(project.c, "HERE", tmp_path)
    (tmp_path / "factors.csv").write_text("1")
    runs = [tmp_path / x for x in "abc"]
    for r in runs:
        r.mkdir()
    for r in runs[:2]:
        (r / project.RECORD).write_text(json.dumps({"inputs": {"factors.csv": project.digest(tmp_path / "factors.csv")}}))
    project.check(runs[0])
    (tmp_path / "factors.csv").write_text("2")
    with pytest.raises(ValueError, match="factors.csv"):
        project.check(runs[1])
    with pytest.raises(FileNotFoundError):
        project.check(runs[2])


def test_efficient_sites_come_with_growth_and_replacement(case):
    years = (2025, 2030, 2050)
    share = data_centers.efficient_share
    always = {2025: 1.0}
    assert np.allclose(share([10, 10, 10], years, always), [0, 5 / 25, 1])  # replacement alone
    assert np.allclose(share([10, 20, 20], years, always), [0, 12 / 20, 1])
    assert np.allclose(share([10, 20, 20], years, {2025: 0.0}), 0)
    assert np.allclose(share([0, 10, 10], years, always), [0, 1, 1])
    assert np.allclose(share([0, 0, 0], years), 0)
    half = share([20, 10, 10], years, always)
    assert (np.diff(half) >= 0).all() and half[-1] <= 1
    grows = share([10, 30, 60], years)
    assert (np.diff(grows) > 0).all() and grows[-1] < 1
    d = case(data_centers="planning_year,state,capacity_mw,efficient_share\n2025,US,10,\n2025,TX,10,0\n")["data_centers"]
    assert (d.loc["TX", "efficient_share"] == 0).all() and d.loc[("OH", 2050, ""), "efficient_share"] > 0.5


def test_efficient_sites_use_less_but_still_follow_the_weather():
    w = pd.DataFrame({"t": np.arange(-10, 41.0), "twb": np.arange(-10, 41.0) - 5})
    new = data_centers.pue(w, efficient=1.0)
    assert (new < data_centers.pue(w)).all() and new.is_monotonic_increasing and new.iloc[-1] - new.iloc[0] > 0.05


def test_scenarios_combine_and_the_last_table_counts(case, tmp_path):
    import scenario
    case(heating="planning_year,state,heat_pump_share\n2025,US,0.3\n",
         data_centers="planning_year,state,capacity_mw\n2025,US,10\n")
    (tmp_path / "y").mkdir()
    (tmp_path / "y/data_centers.csv").write_text("planning_year,state,capacity_mw\n2025,US,70\n")
    both = scenario.load("x+y")
    assert (both["heating"]["heat_pump_share"] == 0.3).all()
    assert (both["data_centers"]["capacity_mw"] == 70).all()
    with pytest.raises(FileNotFoundError):
        scenario.load("x+typo")


def test_missing_data_center_baseline_stops_unless_the_scenario_has_its_own(case, tmp_path, monkeypatch):
    import scenario
    monkeypatch.setattr(scenario, "BASELINE", tmp_path / "none.csv")
    scenario.reference()["data_centers"] = scenario._reference_data_centers()
    with pytest.raises(FileNotFoundError, match="siting_case"):
        scenario.load()
    assert scenario.load(need_data_centers=False)["heating"].notna().all().all()
    d = case(data_centers="planning_year,state,capacity_mw\n2025,US,10\n")["data_centers"]
    assert (d["capacity_mw"] == 10).all() and (d["utilization"] == scenario.UTILIZATION).all()


def test_forecast_starts_from_operating_capacity_and_grows_after_2030(pipeline):
    import siting_case
    years = pd.MultiIndex.from_product([[2025, 2030], ["TX", "OH"]], names=["planning_year", "state"])
    aeo = pd.DataFrame({"capacity_mw": 60.0, "utilization": 0.5}, years)
    today = siting_case.capacity_2025(aeo)  # 100 MW operating in Texas; Ohio's 50 MW is below its load today
    assert np.isclose(today["TX"], 100 / 1.2) and today["OH"] == 60
    t = siting_case.table(pd.Series({"TX": 2.0, "OH": 1.0}).rename_axis("state"), today)
    mw = t["capacity_mw"]
    assert np.isclose((mw * t["utilization"])[2025, "OH"], 30) and np.isclose(mw[2030, "TX"], 2000)
    assert np.isclose(mw[2035, "TX"] / mw[2030, "TX"], 1.0507 ** 5)
    assert np.isclose(mw[2050, "TX"] / mw[2035, "TX"], 1.023 ** 15)
    # Five equal additions, of which the last four still have 80, 60, 40 and 20% to fill.
    assert np.isclose(t.loc[(2030, "TX"), "utilization"], 0.7 * (1 - 2 * (2000 - 100 / 1.2) / 5 / 2000))
    assert (t["utilization"] <= 0.7).all() and t.loc[(2050, "TX"), "utilization"] > t.loc[(2030, "TX"), "utilization"]


def test_new_data_centers_fill_up_over_five_years():
    import siting_case
    years = range(2025, 2032)
    mw = pd.DataFrame([[100.0, 200, 200, 200, 200, 200, 200], [100.0, 90, 80, 70, 60, 50, 40], [0.0] * 7], ["grows", "shrinks", "none"], years)
    use = siting_case.active_share(mw)
    assert np.allclose(use.loc["grows"] * mw.loc["grows"], [100, 120, 140, 160, 180, 200, 200])
    assert (use.loc[["shrinks", "none"]] == 1).all().all()


def test_cooling_check_recovers_a_known_cooling_error():
    import common as c
    import cooling_check
    index = c.hours(2023)
    rng = np.random.default_rng(0)
    day = np.arange(len(index)) // 24
    t = 28 - 14 * np.cos(2 * np.pi * day / 365) - 4 + rng.normal(0, 4, 366)[day] + 5 * np.sin(2 * np.pi * index.hour / 24)
    w = pd.DataFrame({"t": t, "hr": 5 + 0.3 * t + rng.normal(0, 2, 366)[day]}, index=index)
    cooling = 100 * (w["t"] - 18).clip(lower=0)
    season = 500 * index.month.isin([7, 8])  # summer load that is not cooling must not count
    d = pd.DataFrame({"obs": 5000 + 1.5 * cooling + season + rng.normal(0, 50, len(index)), "cooling": cooling})
    x, z = cooling_check.by_day(d, w, c.TZ["TX"])
    assert abs(cooling_check.slope(x["obs"].to_numpy(), x["cooling"].to_numpy(), z) - 1.5) < 0.03


def test_california_keeps_its_commercial_schedule():
    index = pd.date_range("2023-03-01 08:00", periods=24 * 30, freq="h", tz="UTC")
    d = pd.DataFrame({"commercial|equipment": 10.0 + index.hour, "industrial|food": 10.0 + index.hour}, index=index)
    ca, ny = build.damp(d, "CA"), build.damp(d, "NY")
    swing = np.ptp(d["commercial|equipment"])
    assert np.isclose(np.ptp(ca["commercial|equipment"]), swing)
    assert np.isclose(np.ptp(ca["industrial|food"]), 0.2 * swing) and np.isclose(np.ptp(ny["commercial|equipment"]), 0.2 * swing)
    assert np.isclose(ca.to_numpy().sum(), d.to_numpy().sum())


def test_day_swing_keeps_energy_and_leaves_cooling():
    index = pd.date_range("2023-03-01", periods=24 * 31, freq="h", tz="UTC")
    wave = 10 + 3 * np.sin(2 * np.pi * index.hour / 24)
    cols = ["residential|heating", "residential|cooling", "commercial|ventilation", "commercial|data_center_it"]
    d = pd.DataFrame({k: wave for k in cols}, index=index)
    out, inner = build.damp(d, "NY"), slice(24, -24)  # the first and last half day have fewer hours to average
    assert np.allclose(out[cols[1]], wave) and np.allclose(out[cols[3]], wave)
    for k in (cols[0], cols[2]):
        assert np.allclose(out[k][inner] - 10, build.DAY_SWING * (wave[inner] - 10))
        assert np.isclose(out[k].sum(), d[k].sum(), rtol=1e-3)


def test_california_iso_days_are_hour_beginning_utc(tmp_path, monkeypatch):
    import caiso
    monkeypatch.setattr(caiso, "FOLDER", tmp_path)
    (tmp_path / "days").mkdir()
    (tmp_path / "days/demand_20230816.csv").write_text("Time,Current demand\n00:00,100\n17:55,200\nbad,1\n")
    v = caiso.day("20230816", "demand")
    assert list(v) == [100, 200] and v.index[1] == pd.Timestamp("2023-08-17 00:55", tz="UTC")
    assert caiso.day("20230817", "demand") is None


@pytest.fixture
def made_up_weather(monkeypatch):
    index = pd.date_range("2023-01-01", periods=24 * 365, freq="h", tz="UTC")
    n, rng = np.arange(len(index)), np.random.default_rng(1)
    t = 12 - 18 * np.cos(2 * np.pi * n / 8766) - 6 * np.cos(2 * np.pi * (n - 9) / 24) + rng.normal(0, 3, len(n))
    w = pd.DataFrame({"t": t, "twb": t - 4, "hr": np.clip(t / 2, 1, None), "ws": rng.uniform(0, 9, len(n)),
                      "ghi": np.clip(900 * np.sin(2 * np.pi * (n - 12) / 24), 0, None)}, index)
    monkeypatch.setattr("common.weather", lambda state: w)
    return w


def test_equations_in_methods_match_the_code(made_up_weather):
    """The equations in docs/, written out again without the model's own functions."""
    w = made_up_weather
    t, tw, q, sun, wind = (w[k].to_numpy() for k in ("t", "twb", "hr", "ghi", "ws"))

    def pos(x):
        return np.maximum(x, 0)

    def smooth(half_life):
        out, keep = [t[0]], 0.5 ** (1 / half_life)
        for x in t[1:]:
            out.append(keep * out[-1] + (1 - keep) * x)
        return np.array(out)
    t6, t24 = smooth(6), smooth(24)
    settled = slice(1500, None)  # the code starts the smoothing slightly differently
    cold = [pos(k - t) for k in (18, 13, 8, 2, -5, -12)] + [pos(k - t6) for k in (15, 0)] + [pos(k - t24) for k in (16, 2)]
    cold += [wind * pos(15 - t) / 10, pos(800 - sun) / 800 * pos(15 - t) / 10]
    hot = [pos(t - k) for k in (12, 16, 20, 24, 28, 32)] + [pos(t6 - k) for k in (18, 26)] + [pos(t24 - k) for k in (16, 24)]
    hot += [pos(q - 9) * (t > 16), sun / 100 * np.clip(t - 14, 0, 10) / 10]
    terms = np.column_stack([np.ones(len(t)), *cold, *hot])
    np.testing.assert_allclose(shapes.design(w, w.index, "both").to_numpy()[settled], terms[settled], atol=1e-8)

    market = 1 + 0.0037 * pos(t6) + 0.0058 * pos(t6 - 10) + 0.0029 * pos(t6 - 15)
    walk_in = 1 + 0.0010 * pos(t) + 0.0152 * pos(t - 15) + 0.0088 * pos(t - 20)
    for kind, mine in (("supermarket", market), ("walk_in", walk_in), ("indoor", 1.0)):
        code = refrigeration.relative(kind, refrigeration.temperature(kind, "TX", w.index)) * np.ones(len(t))
        np.testing.assert_allclose(code[settled], (mine * np.ones(len(t)))[settled], rtol=1e-9)

    for v, eta in ((0.4, 1.0), (0.0, 1.25)):
        air = 1.24 + (0.08 + 1.224 * (0.5 + 0.5 * np.clip((t - 5) / 15, 0, 1)) / np.clip(7 - 0.12 * t, 2.2, 7)) / eta
        evap = 1.14 + (0.05 + 0.16 * np.clip((tw - 8) / 14, 0, 1.2)) / eta
        np.testing.assert_allclose(data_centers.pue(w, v, eta), (1 - v) * air + v * evap, rtol=1e-9)
        new = 1.07 + (0.03 + 0.35 * ((1 - v) * 1.072 * np.clip((t - 5) / 15, 0, 1) / np.clip(7 - 0.12 * t, 2.2, 7)
                                     + v * 0.16 * np.clip((tw - 8) / 14, 0, 1.2))) / eta
        np.testing.assert_allclose(data_centers.pue(w, v, eta, 0.3),
                                   0.7 * ((1 - v) * air + v * evap) + 0.3 * new, rtol=1e-9)

    knots = dict(zip((-25, -20, -10, 0, 10, 18, 24, 32, 38), (1.65, 1.60, 1.45, 1.30, 1.12, 1.0, 1.0, 1.10, 1.17)))
    np.testing.assert_allclose(ev.efficiency_penalty(np.array(list(knots))), list(knots.values()))
    np.testing.assert_allclose(ev.efficiency_penalty(np.array([-40, -5, 45])), [1.65, 1.375, 1.17])
    assert (shapes.HEATING_POWER, shapes.COOLING_LAG) == (0.7, {"res": 1.5, "com": 0.5})
    assert refrigeration.SHARE == {"supermarket": 0.56, "walk_in": 0.12, "indoor": 0.32}


def test_only_outdoor_refrigeration_follows_temperature(made_up_weather, monkeypatch):
    one = pd.DataFrame(1 / 49, refrigeration.c.STATES, list(refrigeration.SHARE))
    monkeypatch.setattr(refrigeration, "split", lambda: one)
    before = refrigeration.load("TX", made_up_weather.index)
    made_up_weather["t"] += 5
    rise = refrigeration.load("TX", made_up_weather.index) / before
    assert (rise >= 1).all() and 1.03 < rise[made_up_weather["t"] > 30].mean() < 1.08
    assert refrigeration.relative("indoor", 40.0) == refrigeration.relative("indoor", -10.0) == 1


def test_ferc_hours_are_moved_by_season():
    """PSCO files hours 1 h late in standard time and 2 h late in daylight time."""
    s = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2023-01-10 08:00", "2023-07-10 08:00"], tz="UTC"))
    moved = ferc714.on_time(s, "America/Denver")
    assert [str(t)[5:16] for t in moved.index] == ["01-10 07:00", "07-10 06:00"]


def test_sensitivity_changes_shape_at_equal_energy():
    pytest.importorskip("matplotlib")
    import sensitivity
    sim = pd.Series([1.0, 2.0, 5.0, 0.5])
    h = sim.to_numpy()
    for power in sensitivity.POWERS.values():
        assert np.isclose(sensitivity.level(h, sim, power).sum(), sim.sum())
    year = np.array([True, True, True, False])
    r = sensitivity.ratio(np.array([2.0, 2.0, 2.0, 9.0]), h, year)
    assert np.isclose((r * h)[year].sum(), h[year].sum())


def test_draws_follow_each_drivers_own_range():
    pytest.importorskip("matplotlib")
    import sensitivity
    d = sensitivity.Driver
    drivers = {"even": d(None, None, "", "", 1, 1), "long high side": d(None, None, "", "", 1, 3),
               "no low case": d(None, None, "", "", 0, 5), "Calibration year": d(None, None, "", "", 1, 0)}
    a = sensitivity.amounts(drivers, 40000, np.random.default_rng(0))
    assert a.min() >= 0 and a.max() <= 1
    assert (a[:, 0::2] * a[:, 1::2] == 0).all()  # a draw goes one way
    assert np.allclose((a[:, 1::2][:, :3] > 0).mean(axis=0), [0.5, 0.75, 1.0], atol=0.01)
    assert set(a[:, 6]) == {0, 1} and abs(a[:, 6].mean() - 0.5) < 0.01


def test_efficiency_acts_on_all_data_centers():
    """Data centers half as large again, with cooling and losses doubled from 20 to 40 MW."""
    pytest.importorskip("matplotlib")
    import sensitivity
    d = sensitivity.Driver
    x = np.ones(3)
    drivers = {"Data center energy": d(-60 * x, 60 * x, "", "", 0.5, 0.5), "Data center efficiency": d(-10 * x, 20 * x, "", "", 0.5, 0.5)}
    out = sensitivity.moved(120 * x, drivers, np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 0]]))
    assert np.allclose(out, [[1.5 * 140, 0.5 * 110, 180]])


def test_load_factor_is_a_fraction():
    import compare_reeds as r
    index = pd.date_range("2016-01-01 07:00", periods=8760, freq="h", tz="UTC")
    load = pd.DataFrame({"TX": np.where(np.arange(8760) % 2, 1000.0, 3000.0)}, index)
    year = r.year_of
    r.year_of = lambda i: np.full(len(i), 2016)
    try:
        assert np.isclose(r.describe(load, "x", 2050)[0]["load_factor"], 2 / 3)
    finally:
        r.year_of = year


def test_eer_clock(tmp_path, monkeypatch):
    """Weather years from 2016 move one hour more than the record says; every year keeps all its hours."""
    h5py = pytest.importorskip("h5py")
    import compare_reeds as r
    stamps = [t for y in [*range(2007, 2014), *range(2016, 2024)]
              for t in pd.date_range(f"{y}-01-01", f"{y}-12-31 23:00", freq="h", tz="Etc/GMT+6")]
    (tmp_path / "reeds").mkdir()
    with h5py.File(tmp_path / "reeds/demand_EER2025_test.h5", "w") as f:
        g = f.create_group("2025")
        g["datetime"] = [t.isoformat().encode() for t in stamps]
        for s in r.STATES:
            g[s] = np.arange(len(stamps), dtype="float32")
    monkeypatch.setattr(r.c, "RAW", tmp_path)
    r.eer.cache_clear()
    new, old = r.eer("test", 2025).index, r.eer("test", 2025, as_published=True).index
    r.eer.cache_clear()
    late = np.array([t.year >= 2015 for t in stamps])
    assert set((old - new)[late]) == {pd.Timedelta(hours=1)} and set((old - new)[~late]) == {pd.Timedelta(0)}
    years = r.year_of(new)
    assert list(years) == [t.year for t in stamps] and years[0] == 2007 and years[-1] == 2023


def test_shape_measures():
    pytest.importorskip("matplotlib")
    import shape_check
    import shape_future
    t = pd.date_range("2023-01-01 06:00", periods=8760, freq="h", tz="UTC").tz_convert("America/Chicago")
    load = pd.Series(100 + 20 * np.cos(2 * np.pi * (t.hour - 17) / 24) + 10 * t.month.isin([7]), t)
    d = pd.DataFrame({"obs": load, "model": 3 * load, "masked": False})  # energy must not count
    m = shape_check.measures(d)
    assert np.isclose(m["day_corr"], 1) and np.isclose(m["day_err_%"], 0) and m["peak_hour_within_1h_%"] == 100
    f = shape_future.measures(load.tz_convert("UTC"))
    assert f["summer_peak_hour"] == 17 and f["winter_peak_hour"] == 17
    assert np.isclose(f["load_factor"], load.mean() / load.max(), rtol=1e-3)  # the repeated autumn hour is dropped
    assert f["winter_over_summer"] < 1


def test_document_links():
    """Every relative link in the documents points to a file, and to a heading in it."""
    import re
    here = Path(__file__).parent
    docs = [*here.glob("*.md"), *(here / "docs").glob("*.md")]

    def anchors(path):
        text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
        heads = re.findall(r"^#+ (.+)$", text, re.M)
        return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}
    assert len(docs) >= 10
    for doc in docs:
        for link in re.findall(r"\]\(([^)\s]+)\)", doc.read_text()):
            if link.startswith("http"):
                continue
            file, _, anchor = link.partition("#")
            target = (doc.parent / file).resolve() if file else doc
            assert target.exists(), f"{doc.name}: {link}"
            assert not anchor or re.fullmatch(r"L\d+(-L\d+)?", anchor) or anchor in anchors(target), f"{doc.name}: {link}"


@pytest.fixture
def one_outage(monkeypatch):
    index = outages.c.hours(2023)
    share = pd.DataFrame(0.0, index, outages.c.STATES)
    share.loc[index[4000:4010], "ME"] = 0.3
    share.loc[index[6000], "OH"] = 0.01
    monkeypatch.setattr(outages, "share", lambda year: share)
    return index


def test_correction_skips_more_than_the_score(one_outage):
    skip, mask = outages.unfit(2023), outages.mask(2023)
    assert (skip | ~mask).all().all()
    me = np.flatnonzero(skip["ME"])
    assert me[0] == 4000 - outages.BEFORE and me[-1] == 4009 + outages.AFTER and len(me) == me[-1] - me[0] + 1
    assert skip["OH"].sum() == 1 and not mask["OH"].any()  # 1% out is scored but not learned from
    assert skip["TX"].any() and skip.loc[pd.Timestamp("2023-09-06 23:00", tz="UTC"), "TX"]  # ERCOT's emergency


def test_small_states_out_together_affect_a_region(monkeypatch):
    """Two states with 3% of the load each: neither reaches 5% alone, both together do, for scoring and for the correction."""
    index = outages.c.hours(2023)[:4]
    share = pd.DataFrame({"total": 1.0}, ["ME", "NH", "MA"])
    sales = pd.DataFrame({"residential": [3.0, 3.0, 94.0]}, share.index)
    monkeypatch.setattr(benchmark.c, "annual_sales", lambda year: sales)
    flags = pd.DataFrame({"ME": [True, True, False, False], "NH": [True, False, False, False],
                          "MA": [False, False, True, False], "TX": True}, index)
    assert benchmark.affected(flags, share, 2023).tolist() == [True, False, True, False]
    sales.loc["NH"] = 2.0  # exactly 5% together
    sales.loc["MA"] = 95.0
    assert benchmark.affected(flags, share, 2023).tolist() == [True, False, True, False]


def test_peak_measures():
    index = pd.date_range("2023-01-01", periods=1000, freq="h", tz="UTC")
    obs = pd.Series(np.arange(1000.0) + 1000, index)
    s = benchmark.score(pd.DataFrame({"obs": obs, "model": 0.9 * obs, "masked": False}))
    assert np.isclose(s["top100_%"], -10) and np.isclose(s["top100_hourly_%"], 10) and np.isclose(s["peak_%"], -10)
    assert abs(s["top100_scaled_%"]) < 1e-9 and s["top100_shared"] == 100
    s = benchmark.score(pd.DataFrame({"obs": obs, "model": obs.to_numpy()[::-1], "masked": False}, index))
    assert s["top100_shared"] == 0


def test_correction_does_not_learn_an_outage(monkeypatch):
    """Metered load 30% low in an event and 10% high in every other cold hour: the event must leave no trace."""
    index = outages.c.hours(2023)
    rng = np.random.default_rng(0)
    w = pd.DataFrame({"t": 10 + 15 * np.sin(np.arange(len(index)) / 1400) + rng.normal(0, 2, len(index)), "hr": 5.0}, index)
    event = slice(200, 300)
    w.iloc[event, 0] = -20.0
    monkeypatch.setattr(correct.c, "weather", lambda state: w)
    monkeypatch.setattr(correct, "index", lambda: index)
    ratio = pd.Series(np.where(w["t"] < 0, 1.1, 1.0), index)
    ratio.iloc[event] = 0.7
    d = pd.DataFrame({"base": 100.0, "solar": 0.0, "ratio": ratio, "skip": False})
    size = pd.Series({"ME": 1.0})
    seen = correct.fit_region(("ME", [d], size))[1].iloc[event].mean()
    d.iloc[event, 3] = True
    unseen = correct.fit_region(("ME", [d], size))[1].iloc[event].mean()
    assert seen < 0.9 and abs(unseen - 1.1) < 0.01


def test_correction_leaves_vehicles_and_data_centers_alone():
    index = pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC")
    d = pd.DataFrame({"residential|heating": 1.0, "ev|light_duty": 1.0, "commercial|data_center_it": 1.0, correct.b.SOLAR: -1.0}, index)
    out = correct.apply(d, pd.Series(1.2, index))
    assert out.iloc[0].tolist() == [1.2, 1.0, 1.0, -1.0]


def test_industry_starts_from_sales_without_counting_data_centers_twice():
    import project
    now, sold = pd.Series({"TX": 160.0, "NM": 12.0}), pd.Series({"TX": 184.0, "NM": 15.0})
    def start(tx, nm=0.0):
        return project.industry_start(now, sold, pd.Series({"TX": tx, "NM": nm})).tolist()
    assert np.allclose(start(0), [1.15, 1.25])
    assert np.allclose(start(8), [1.10, 1.25])  # 8 TWh of the 24 are already there as data centers
    assert np.allclose(start(30), [1.0, 1.25])  # never below the fit
    assert np.allclose(start(-5), [1.15, 1.25])  # fewer data centers than AEO do not add industry


def test_only_todays_share_of_a_load_is_corrected():
    import project
    factor = pd.Series([1.1, 0.9])
    today = pd.DataFrame({"industrial": [10.0, 10.0], "commercial_heating": [10.0, 10.0]})
    out = pd.DataFrame({"industrial": [40.0, 40.0], "commercial_heating": [5.0, 5.0], "ev_light_duty": [7.0, 7.0]})
    got = project.correct_today(out, today, factor)
    assert np.allclose(got["industrial"], [41, 39])  # today's 10 MW moves by 10%
    assert np.allclose(got["commercial_heating"], [5.5, 4.5]) and np.allclose(got["ev_light_duty"], 7)


def test_clean_drops_a_frozen_meter():
    index = pd.date_range("2023-01-01", periods=500, freq="h", tz="UTC")
    s = pd.Series(100 + 30 * np.sin(np.arange(500) * 2 * np.pi / 24), index)
    s.iloc[100:120] = 104.0
    gone = np.flatnonzero(eia930.clean(s).isna())
    assert gone.min() == 100 and gone.max() == 119 and len(gone) == 20


def test_calibration_holds_heating_and_cooling_near_the_simulations(monkeypatch):
    """Sales that the simulated heating and cooling explain leave them alone; a real shortfall in one month moves them part of the way."""
    import calibrate
    months = pd.Index(range(1, 13), name="month")
    heating = pd.Series([5.0, 4, 2, 0, 0, 0, 0, 0, 0, 1, 3, 5], months)
    cooling = pd.Series([0.0, 0, 0, 1, 2, 4, 6, 6, 3, 1, 0, 0], months)
    parts = pd.DataFrame({"heating": heating, "cooling": cooling, "base": 10.0, "fixed": 0.0, "lost": 0.0})
    monkeypatch.setattr(calibrate, "monthly_parts", lambda *a: parts)
    monkeypatch.setattr(calibrate, "add_season", lambda d, *a: d)

    def fit(sales):
        rows = pd.concat([pd.DataFrame({"year": 2022, "state": "ID", "sector": k, "month": months, "mwh": sales.to_numpy() * 1e6})
                          for k in ("residential", "commercial", "industrial")])
        monkeypatch.setattr(calibrate.c, "eia_sales", lambda: rows)
        return calibrate.fit({"ID": None}, 2022, 0)[0]["ID", "residential"]
    same = fit(heating + cooling + 20)  # everything else is twice as large as modeled
    assert same["heating"] == pytest.approx(1, abs=0.1) and same["cooling"] == pytest.approx(1, abs=0.1)
    assert same["base"] == pytest.approx(2, abs=0.05)
    more = fit(heating + 2 * cooling + 10)
    assert 1.3 < more["cooling"] < 2 and more["heating"] == pytest.approx(1, abs=0.25)


def test_known_meter_faults_fall_in_known_zones():
    zones = {a for parts, _, _ in eia930.REGIONS.values() for a in parts}
    for area, windows in eia930.FAULTS.items():
        assert area in zones and all(pd.Timestamp(a) < pd.Timestamp(z) for a, z in windows)
