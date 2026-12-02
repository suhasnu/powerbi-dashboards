"""Checks that the committed data is reproducible and has the properties README.md promises.

    python -m pytest 02-budget-vs-actual
"""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import generate

TABLES = ["dim_date", "dim_account", "dim_cost_center", "fct_postings"]


@pytest.fixture(scope="module")
def t() -> dict[str, pd.DataFrame]:
    return generate.build(generate.SEED)


@pytest.fixture(scope="module")
def postings(t) -> pd.DataFrame:
    df = t["fct_postings"].copy()
    df["posting_date"] = pd.to_datetime(df["posting_date"])
    return df


def test_all_tables_present(t):
    assert set(t) == set(TABLES)
    for name in TABLES:
        assert len(t[name]) > 0, name


def test_same_seed_same_data(t):
    again = generate.build(generate.SEED)
    for name in TABLES:
        pd.testing.assert_frame_equal(t[name], again[name])


def test_keys_resolve(t, postings):
    assert set(postings["cost_center_id"]) <= set(t["dim_cost_center"]["cost_center_id"])
    assert set(postings["account_id"]) <= set(t["dim_account"]["account_id"])
    assert set(postings["posting_date"].dt.date) <= set(t["dim_date"]["date"])


def test_scenarios(postings):
    assert set(postings["scenario"]) == {"Actual", "Budget", "Forecast"}


def test_plan_rows_sit_on_month_starts(postings):
    plan = postings[postings["scenario"] != "Actual"]
    assert (plan["posting_date"].dt.day == 1).all()


def test_document_numbers(postings):
    actual = postings[postings["scenario"] == "Actual"]
    plan = postings[postings["scenario"] != "Actual"]
    assert actual["document_no"].is_unique
    assert (actual["document_no"] != "").all()
    assert (plan["document_no"] == "").all()


def test_new_cost_centre_has_no_history(postings):
    cc, opened = generate.NEW_COST_CENTRE
    rows = postings[postings["cost_center_id"] == cc]
    assert len(rows) > 0
    assert rows["posting_date"].min() >= pd.Timestamp(opened)


def test_closed_cost_centre_stops(postings):
    cc, closed = generate.CLOSED_COST_CENTRE
    rows = postings[postings["cost_center_id"] == cc]
    assert len(rows) > 0
    assert rows["posting_date"].max() <= pd.Timestamp(closed)


def test_unplanned_account_has_actuals_but_no_budget_in_2023(postings):
    account = generate.UNPLANNED_ACCOUNT_2023
    first_year = postings[(postings["account_id"] == account) & (postings["posting_date"].dt.year == 2023)]
    assert len(first_year) > 0
    assert (first_year["scenario"] == "Actual").all()
    later = postings[(postings["account_id"] == account) & (postings["posting_date"].dt.year == 2024)]
    assert (later["scenario"] == "Budget").any()


def test_forecast_covers_only_the_last_year(postings):
    years = postings.loc[postings["scenario"] == "Forecast", "posting_date"].dt.year.unique()
    assert set(years) == {generate.FORECAST_YEAR}


def test_corrections_are_negative_and_year_end(postings):
    corr = postings[postings["posting_type"] == "Correction"]
    assert len(corr) > 0
    assert (corr["amount"] < 0).all()
    assert (corr["posting_date"].dt.year == generate.CORRECTION_MONTH.year).all()
    assert (corr["posting_date"].dt.month == generate.CORRECTION_MONTH.month).all()


def test_travel_overrun_is_visible(postings):
    cc, accounts, start, _end, _mult = generate.OVERRUNS[0]
    rows = postings[
        (postings["cost_center_id"] == cc)
        & (postings["account_id"].isin(accounts))
        & (postings["posting_date"].dt.year == start.year)
    ]
    actual = rows.loc[rows["scenario"] == "Actual", "amount"].sum()
    budget = rows.loc[rows["scenario"] == "Budget", "amount"].sum()
    assert actual / budget > 1.25


def test_revenue_beats_budget_in_the_last_year(t, postings):
    ids = set(t["dim_account"].loc[t["dim_account"]["account_type"] == "Revenue", "account_id"])
    rows = postings[(postings["account_id"].isin(ids)) & (postings["posting_date"].dt.year == generate.FORECAST_YEAR)]
    actual = rows.loc[rows["scenario"] == "Actual", "amount"].sum()
    budget = rows.loc[rows["scenario"] == "Budget", "amount"].sum()
    assert actual > budget


def test_cost_centres_are_spread_over_divisions(t):
    centres = t["dim_cost_center"]
    assert len(centres) == sum(d[3] for d in generate.DIVISIONS)
    assert centres["cost_center_id"].is_unique
    assert centres["division"].nunique() == len(generate.DIVISIONS)


def test_written_files_round_trip(t, tmp_path: Path):
    generate.write(t, tmp_path)
    for name in TABLES:
        back = pd.read_csv(tmp_path / f"{name}.csv")
        assert len(back) == len(t[name]), name
