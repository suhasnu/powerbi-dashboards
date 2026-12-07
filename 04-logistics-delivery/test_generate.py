"""Checks that the committed data is reproducible and has the properties README.md promises.

    python -m pytest 04-logistics-delivery
"""
from pathlib import Path

import pandas as pd
import pytest

import generate

TABLES = ["dim_date", "dim_warehouse", "dim_carrier", "dim_destination", "fct_shipment"]
DATE_COLS = ["order_date", "ship_date", "promised_date", "delivery_date"]


@pytest.fixture(scope="module")
def t() -> dict[str, pd.DataFrame]:
    return generate.build(generate.SEED)


@pytest.fixture(scope="module")
def ship(t) -> pd.DataFrame:
    df = t["fct_shipment"].copy()
    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c])
    return df


def test_all_tables_present(t):
    assert set(t) == set(TABLES)
    for name in TABLES:
        assert len(t[name]) > 0, name


def test_same_seed_same_data(t):
    again = generate.build(generate.SEED)
    for name in TABLES:
        pd.testing.assert_frame_equal(t[name], again[name])


def test_keys_resolve(t, ship):
    assert set(ship["warehouse_id"]) <= set(t["dim_warehouse"]["warehouse_id"])
    assert set(ship["carrier_id"]) <= set(t["dim_carrier"]["carrier_id"])
    assert set(ship["destination_id"]) <= set(t["dim_destination"]["destination_id"])
    assert set(ship["order_date"].dt.date) <= set(t["dim_date"]["date"])


def test_shipment_ids_are_unique(ship):
    assert ship["shipment_id"].is_unique


def test_dates_run_in_order(ship):
    assert (ship["ship_date"] >= ship["order_date"]).all()
    assert (ship["delivery_date"] >= ship["ship_date"]).all()
    assert (ship["promised_date"] > ship["order_date"]).all()


def test_day_counts_agree_with_the_dates(ship):
    assert (ship["handling_days"] == (ship["ship_date"] - ship["order_date"]).dt.days).all()
    assert (ship["transit_days"] == (ship["delivery_date"] - ship["ship_date"]).dt.days).all()
    assert (ship["total_days"] == ship["handling_days"] + ship["transit_days"]).all()


def test_on_time_matches_the_delay(ship):
    assert (ship["on_time"] == (ship["delay_days"] <= 0)).all()
    assert (ship["delay_days"] == (ship["delivery_date"] - ship["promised_date"]).dt.days).all()


def test_nothing_ships_on_a_weekend(ship):
    for c in ("order_date", "ship_date", "delivery_date", "promised_date"):
        assert (ship[c].dt.dayofweek < 5).all(), c


def test_the_new_site_has_no_history(t, ship):
    wid, _name, _site, opened, _share = next(w for w in generate.WAREHOUSES if w[0] == "W04")
    rows = ship[ship["warehouse_id"] == wid]
    assert len(rows) > 0
    assert rows["order_date"].min() >= pd.Timestamp(opened)


def test_sea_and_air_only_run_on_the_long_lanes(t, ship):
    modes = t["dim_carrier"].set_index("carrier_id")["mode"]
    bands = t["dim_destination"].set_index("destination_id")["distance_band"]
    j = ship.assign(mode=ship["carrier_id"].map(modes), band=ship["destination_id"].map(bands))
    assert set(j.loc[j["mode"].isin(["See", "Luft"]), "band"]) == {"EU fern"}


def test_the_strike_week_shows_up(ship):
    start, end, carrier, _extra = generate.RAIL_STRIKE
    rows = ship[(ship["carrier_id"] == carrier)
                & (ship["order_date"] >= pd.Timestamp(start))
                & (ship["order_date"] <= pd.Timestamp(end))]
    rest = ship[(ship["carrier_id"] == carrier) & (ship["order_date"] > pd.Timestamp(end))]
    assert len(rows) > 0
    assert rows["on_time"].mean() < 0.5 * rest["on_time"].mean()


def test_one_carrier_declines_and_another_is_simply_variable(ship):
    carrier, start, _end, _extra = generate.CARRIER_DECLINE
    declining = ship[ship["carrier_id"] == carrier]
    before = declining[declining["order_date"] < pd.Timestamp(start)]["on_time"].mean()
    after = declining[declining["order_date"] >= pd.Timestamp(start)]["on_time"].mean()
    assert before - after > 0.20

    steady = ship[ship["carrier_id"] == "C05"]
    by_year = steady.groupby(steady["order_date"].dt.year)["on_time"].mean()
    assert by_year.max() - by_year.min() < 0.15


def test_distance_bands_have_a_sort_order(t):
    d = t["dim_destination"]
    assert set(d["band_sort"]) == set(generate.BAND_SORT.values())
    pairs = d[["distance_band", "band_sort"]].drop_duplicates()
    assert len(pairs) == len(generate.BAND_SORT)


def test_freight_cost_tracks_weight(ship):
    """Not a tight fit: the rate per kg and the distance both move the price too."""
    assert (ship["freight_cost"] > 0).all()
    assert ship[["weight_kg", "freight_cost"]].corr().iloc[0, 1] > 0.75


def test_a_longer_promise_is_always_met_at_least_as_often(ship):
    """The what-if slider depends on this being monotonic."""
    rates = [(ship["total_days"] <= n).mean() for n in range(2, 15)]
    assert rates == sorted(rates)
    assert rates[0] < 0.5 < rates[-1]


def test_written_files_round_trip(t, tmp_path: Path):
    generate.write(t, tmp_path)
    for name in TABLES:
        assert len(pd.read_csv(tmp_path / f"{name}.csv")) == len(t[name]), name
