# Sales and profitability

Two-page Power BI report for a fictional European wholesaler: where the revenue is,
and where the margin leaks.

![Overview](docs/overview.png)

![Product profitability](docs/products.png)

**The data is simulated.** Real transactional data is not public, so `generate.py`
produces it: a star schema of 150,205 order lines over 2023 to 2025, seeded and
reproducible. It carries deliberate awkwardness, Q4 seasonality, returns left inside
the revenue column, eight products that lose money after discount, and one country
that opens mid-2024 so year-on-year comparisons have a partial history to handle.

```bash
python 01-sales-profitability/generate.py     # rewrites data/
python -m pytest 01-sales-profitability       # 19 tests
```

Open `sales.pbip` in Power BI Desktop. The `DataFolder` parameter in Power Query is
the only thing to change if the repo sits elsewhere.

## Worth a look

- `Revenue` excludes returned lines once, in the base measure, so nothing downstream
  has to remember.
- `Revenue YoY` is blank where there is no prior-year period, so the new country does
  not appear as infinite growth.
- The Pareto runs at subcategory level, because a cumulative share is only honest when
  measured against the whole population rather than a filtered top 20.
