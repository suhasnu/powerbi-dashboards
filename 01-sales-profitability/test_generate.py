"""Checks that the committed data is reproducible and has the properties README.md promises.

    python -m pytest 01-sales-profitability
"""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import generate

TABLES = ["dim_date", "dim_product", "dim_customer", "dim_channel", "fct_sales"]
GROWTH_BAND = (0.08, 0.12)


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("data")
    generate.write(generate.build(generate.SEED), out)
    return out


@pytest.fixture(scope="module")
def t(out_dir) -> dict[str, pd.DataFrame]:
    """The regenerated CSVs, read back the way a consumer would see them."""
    dates = {"dim_date": ["date"], "dim_product": ["launch_date", "discontinued_date"],
             "dim_customer": ["first_order_date"], "fct_sales": ["order_date"]}
    return {name: pd.read_csv(out_dir / f"{name}.csv", parse_dates=dates.get(name, False)) for name in TABLES}


@pytest.mark.parametrize("name", TABLES)
def test_regeneration_matches_committed_data(out_dir, name):
    committed = generate.DATA_DIR / f"{name}.csv"
    assert committed.exists(), f"{committed} missing; run generate.py"
    # Git on Windows may check the files out with CRLF endings.
    assert (out_dir / f"{name}.csv").read_bytes() == committed.read_bytes().replace(b"\r\n", b"\n")


def test_row_counts(t):
    assert len(t["dim_date"]) == (date(2025, 12, 31) - date(2023, 1, 1)).days + 1 == 1096
    assert len(t["dim_product"]) == 300
    assert len(t["dim_customer"]) == 400
    assert len(t["dim_channel"]) == 3
    assert 145_000 <= len(t["fct_sales"]) <= 155_000


def test_primary_keys_unique(t):
    for name, key in [("dim_date", "date"), ("dim_product", "product_id"), ("dim_customer", "customer_id"),
                      ("dim_channel", "channel_id"), ("fct_sales", "order_line_id")]:
        assert t[name][key].is_unique, name
    assert not t["fct_sales"].duplicated(["order_id", "line_number"]).any()
    assert not t["fct_sales"].duplicated(["order_id", "product_id"]).any()


def test_referential_integrity(t):
    f = t["fct_sales"]
    assert f.product_id.isin(t["dim_product"].product_id).all()
    assert f.customer_id.isin(t["dim_customer"].customer_id).all()
    assert f.channel_id.isin(t["dim_channel"].channel_id).all()
    assert f.order_date.isin(t["dim_date"].date).all()
    # One customer and one channel per order.
    assert (f.groupby("order_id")[["customer_id", "channel_id", "order_date"]].nunique() == 1).all().all()


def test_facts_inside_date_dimension(t):
    f, d = t["fct_sales"], t["dim_date"]
    assert f.order_date.min() >= d.date.min()
    assert f.order_date.max() <= d.date.max()
    assert f.order_date.notna().all()


def test_yearly_growth_in_band(t):
    f = t["fct_sales"]
    revenue = f[~f.is_returned].groupby(f.order_date.dt.year).net_revenue.sum()
    for year in (2024, 2025):
        growth = revenue[year] / revenue[year - 1] - 1
        assert GROWTH_BAND[0] <= growth <= GROWTH_BAND[1], f"{year}: {growth:.1%}"


def test_amounts_are_consistent(t):
    f = t["fct_sales"]
    assert (f.quantity >= 1).all()
    assert f.discount_pct.between(0, 0.30).all()
    assert (f.net_revenue - f.quantity * f.unit_price).abs().max() < 0.01
    assert (f.unit_price <= f.unit_list_price).all()
    prices = f.merge(t["dim_product"], on="product_id")
    assert (prices.unit_list_price == prices.list_price).all()
    assert (prices.cost_amount - prices.quantity * prices.unit_cost).abs().max() < 0.01


def test_german_holidays():
    h = generate.german_holidays(2024)
    assert h[date(2024, 3, 29)] == "Karfreitag"
    assert h[date(2024, 4, 1)] == "Ostermontag"
    assert h[date(2024, 5, 9)] == "Christi Himmelfahrt"
    assert h[date(2024, 5, 20)] == "Pfingstmontag"
    assert generate.easter_sunday(2025) == date(2025, 4, 20)


def test_products_sold_only_while_listed(t):
    f = t["fct_sales"].merge(t["dim_product"], on="product_id")
    assert (f.order_date >= f.launch_date).all()
    assert (f.discontinued_date.isna() | (f.order_date < f.discontinued_date)).all()


def test_customer_first_order_date(t):
    c = t["dim_customer"]
    first_seen = t["fct_sales"].groupby("customer_id").order_date.min()
    c = c.join(first_seen.rename("first_seen"), on="customer_id")
    new = c[c.first_order_date >= pd.Timestamp(generate.START)]
    assert len(new) > 0
    assert (new.first_order_date == new.first_seen).all()
    assert (c.first_seen.isna() | (c.first_seen >= c.first_order_date)).all()


def test_poland_enters_mid_2024(t):
    f = t["fct_sales"].merge(t["dim_customer"], on="customer_id")
    pl = f[f.country_code == "PL"]
    assert pl.order_date.min() >= pd.Timestamp(generate.NEW_COUNTRY_ENTRY)
    assert (t["dim_customer"].country_code == "PL").sum() > 0


def test_returns_rate_and_concentration(t):
    f = t["fct_sales"].merge(t["dim_product"], on="product_id")
    assert 0.015 <= f.is_returned.mean() <= 0.025
    by_category = f[f.is_returned].category.value_counts(normalize=True)
    assert by_category.iloc[:2].sum() >= 0.75
    assert set(by_category.index[:2]) == {"Small Electricals", "Kitchenware"}


def test_some_products_lose_money(t):
    f = t["fct_sales"]
    margin = f.groupby("product_id").net_revenue.sum() - f.groupby("product_id").cost_amount.sum()
    assert 3 <= (margin < 0).sum() <= 15


def test_discount_rises_with_order_size_and_distributor(t):
    f = t["fct_sales"]
    orders = f.groupby("order_id").agg(value=("net_revenue", "sum"), discount=("discount_pct", "mean"),
                                       channel=("channel_id", "first"))
    assert orders.value.corr(orders.discount, method="spearman") > 0.3
    by_channel = f.groupby("channel_id").discount_pct.mean()
    assert by_channel[2] > by_channel[1] > by_channel[3]


def test_seasonality(t):
    f = t["fct_sales"]
    by_month = f.groupby(f.order_date.dt.month).net_revenue.sum()
    assert by_month[[10, 11, 12]].mean() > 1.15 * by_month.mean()
    assert by_month[[7, 8]].mean() < by_month.mean()
    by_weekday = f.groupby(f.order_date.dt.dayofweek).order_id.nunique()
    assert by_weekday[[5, 6]].sum() < 0.1 * by_weekday.sum()
