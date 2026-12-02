"""Checks that the committed data is reproducible and has the properties README.md promises.

    python -m pytest 03-workforce-attrition
"""
from pathlib import Path

import pandas as pd
import pytest

import generate

TABLES = ["dim_date", "dim_tenure_band", "dim_age_band", "dim_employee", "dim_department",
          "dim_security", "fct_headcount"]


@pytest.fixture(scope="module")
def t() -> dict[str, pd.DataFrame]:
    return generate.build(generate.SEED)


@pytest.fixture(scope="module")
def staff(t) -> pd.DataFrame:
    e = t["dim_employee"].copy()
    e["hire_date"] = pd.to_datetime(e["hire_date"])
    e["termination_date"] = pd.to_datetime(e["termination_date"])
    return e


@pytest.fixture(scope="module")
def snap(t) -> pd.DataFrame:
    f = t["fct_headcount"].copy()
    f["month_start"] = pd.to_datetime(f["month_start"])
    return f


def test_all_tables_present(t):
    assert set(t) == set(TABLES)
    for name in TABLES:
        assert len(t[name]) > 0, name


def test_same_seed_same_data(t):
    again = generate.build(generate.SEED)
    for name in TABLES:
        pd.testing.assert_frame_equal(t[name], again[name])


def test_keys_resolve(t, staff, snap):
    assert set(snap["employee_id"]) <= set(staff["employee_id"])
    assert set(staff["department"]) <= set(t["dim_department"]["department"])
    assert set(snap["month_start"].dt.date) <= set(t["dim_date"]["date"])


def test_band_keys_resolve(t, snap):
    assert set(snap["tenure_band"]) <= set(t["dim_tenure_band"]["tenure_band"])
    assert set(snap["age_band"]) <= set(t["dim_age_band"]["age_band"])
    assert set(t["dim_tenure_band"]["tenure_band_sort"]) == set(range(1, len(generate.TENURE_BANDS) + 1))
    assert set(t["dim_age_band"]["age_band_sort"]) == set(range(1, len(generate.AGE_BANDS) + 1))


def test_bands_are_measured_at_the_snapshot_not_today(staff, snap):
    """Tenure must grow month by month, otherwise the band is the employee's tenure now."""
    j = snap.merge(staff[["employee_id", "hire_date"]], on="employee_id")
    long_serving = j[j["hire_date"] < pd.Timestamp("2000-01-01")]
    assert len(long_serving) > 0
    assert (long_serving["tenure_band"] == "über 20 Jahre").all()
    first_year = j[j["hire_date"] >= pd.Timestamp("2025-07-01")]
    assert (first_year["tenure_band"] == "unter 1 Jahr").all()


def test_people_leave_most_in_their_first_years(snap):
    def rate(df):
        return df["is_leaver"].sum() / df.groupby("month_start").size().mean()

    early = rate(snap[snap["tenure_band"] == "unter 1 Jahr"])
    settled = rate(snap[snap["tenure_band"] == "10 bis 20 Jahre"])
    assert early > 2 * settled


def test_one_row_per_employee_per_month(snap):
    assert not snap.duplicated(["month_start", "employee_id"]).any()


def test_nobody_appears_before_hire_or_after_leaving(staff, snap):
    j = snap.merge(staff[["employee_id", "hire_date", "termination_date"]], on="employee_id")
    assert (j["month_start"] >= j["hire_date"].dt.to_period("M").dt.to_timestamp()).all()
    left = j[j["termination_date"].notna()]
    assert (left["month_start"] <= left["termination_date"]).all()


def test_joiner_flag_matches_the_hire_month(staff, snap):
    j = snap[snap["is_joiner"]].merge(staff[["employee_id", "hire_date"]], on="employee_id")
    assert (j["month_start"] == j["hire_date"].dt.to_period("M").dt.to_timestamp()).all()


def test_leaver_flag_matches_the_termination_month(staff, snap):
    j = snap[snap["is_leaver"]].merge(staff[["employee_id", "termination_date"]], on="employee_id")
    assert j["termination_date"].notna().all()
    assert (j["month_start"] == j["termination_date"].dt.to_period("M").dt.to_timestamp()).all()
    # every termination is flagged exactly once
    assert len(j) == staff["termination_date"].notna().sum()


def test_only_leavers_carry_a_reason(staff):
    assert (staff.loc[staff["termination_date"].notna(), "leaver_reason"] != "").all()
    assert (staff.loc[staff["termination_date"].isna(), "leaver_reason"] == "").all()


def test_retirement_only_for_people_old_enough(staff):
    retired = staff[staff["leaver_reason"] == generate.REASON_RETIREMENT]
    assert len(retired) > 0
    age = retired["termination_date"].dt.year - retired["birth_year"]
    assert (age >= generate.RETIREMENT_AGE).all()


def test_the_new_site_has_no_history(staff, snap):
    name, opened, _share = next(l for l in generate.LOCATIONS if l[0] == "Hamburg")
    j = snap.merge(staff[["employee_id", "location"]], on="employee_id")
    rows = j[j["location"] == name]
    assert len(rows) > 0
    assert rows["month_start"].min() >= pd.Timestamp(opened)


def test_restructuring_shows_up_as_higher_attrition(staff, snap):
    dept, start, end, _mult = generate.RESTRUCTURING
    j = snap.merge(staff[["employee_id", "department"]], on="employee_id")
    window = j[(j["month_start"] >= pd.Timestamp(start)) & (j["month_start"] <= pd.Timestamp(end))]

    def rate(df):
        return df["is_leaver"].sum() / df.groupby("month_start").size().mean()

    assert rate(window[window["department"] == dept]) > 1.6 * rate(window[window["department"] != dept])


def test_part_time_really_is_part_time(staff):
    expected = {c: f for c, _s, f in generate.CONTRACTS}
    for contract, fte in expected.items():
        assert (staff.loc[staff["contract_type"] == contract, "fte"] == fte).all()


def test_security_table_covers_every_department(t):
    depts = set(t["dim_department"]["department"])
    sec = t["dim_security"]
    assert set(sec["department"]) == depts
    per_email = sec.groupby("email")["department"].nunique()
    assert (per_email == 1).sum() == len(depts)      # one head per department
    assert (per_email == len(depts)).sum() == 1      # one account that sees everything


def test_written_files_round_trip(t, tmp_path: Path):
    generate.write(t, tmp_path)
    for name in TABLES:
        assert len(pd.read_csv(tmp_path / f"{name}.csv")) == len(t[name]), name
