# Budget versus actual

Two-page Power BI report for a fictional German manufacturer: how the year ran
against plan, and what moved it.

![Overview](docs/overview.png)

![Where the gap comes from](docs/gap.png)

**The data is simulated.** `generate.py` writes 82,842 postings over 2023 to 2025
across 30 cost centres and a German chart of accounts, seeded and reproducible.
Actuals are daily documents; budget and forecast sit on the first of each month, so
the report works at month grain or coarser. The awkward cases are there on purpose:
a cost centre opened in April 2024, one closed in June 2025, December corrections
that reverse earlier postings, and an account posted to but never planned in 2023.

```bash
python 02-budget-vs-actual/generate.py     # rewrites data/
python -m pytest 02-budget-vs-actual       # 15 tests
```

Open `budget.pbip` in Power BI Desktop. The `DataFolder` parameter in Power Query is
the only thing to change if the repo sits elsewhere.

## Worth a look

- One fact table with a `scenario` column, so a single `Amount` measure and a
  Scenario calculation group, built in Tabular Editor, cover Actual, Budget,
  Forecast and both variances. No measure is written twice.
- `Variance` is blank where there is no budget, rather than reporting the whole
  actual as an overrun. `Accounts without Budget` counts those cases, so a missing
  plan shows up instead of passing as a 110% overspend.
- `Variance (fav.)` flips the sign on cost accounts, so positive always means good
  whether the row is revenue or cost. The raw variance adds revenue above plan to
  cost above plan and cannot be coloured red or green at all.
- Numeric parsing is pinned to `en-US`. The model culture is `de-DE`, where a full
  stop is a thousands separator, and the first load read every amount as ten or a
  hundred times too large.
