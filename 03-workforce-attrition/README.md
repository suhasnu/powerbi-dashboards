# Workforce and attrition

Two-page Power BI report for a fictional German manufacturer: how many people
there are, who is leaving, and which of that is actually a problem.

![Overview](docs/overview.png)

![Who is leaving](docs/leavers.png)

**The data is simulated.** `generate.py` writes a monthly snapshot of every
employee over 2023 to 2025: 24,239 rows covering 980 people, eight departments
and four sites, seeded and reproducible. The awkward cases are deliberate: a
restructuring in Produktion through 2024, a site that opens mid 2024, fixed term
contracts that simply end, and an age structure old enough to produce real
retirements.

```bash
python 03-workforce-attrition/generate.py     # rewrites data/
python -m pytest 03-workforce-attrition       # 17 tests
```

Open `workforce.pbip` in Power BI Desktop. The `DataFolder` parameter in Power
Query is the only thing to change if the repo sits elsewhere.

## Row level security

One role, `Abteilungsleitung`, filters `dim_department` against a lookup table
keyed on the signed in user, so all eight department heads share a single rule
and a ninth department costs one row in a CSV. Try it with **Modelling → View
as**, ticking the role and entering `jonas.schaefer@example.de`: the report
collapses to Produktion, 218 people. An address that is not in the table sees
nothing at all, rather than everything.

## Worth a look

- **The grain is a monthly snapshot**, not one row per employee. Headcount
  becomes a row count and attrition needs no date arithmetic.
- **Headcount takes the last month in view and is never summed.** It is a stock,
  not a flow; adding twelve months together gives 8,000 employees.
- **Both rates are annualised**, so a quarter, a year and the whole period stay
  comparable instead of the total quietly reporting three years of leaving.
- **Voluntary attrition leaves out expiring contracts and redundancies.** In
  2024 that is the difference between a 17.4% crisis and an 8.9% normal year.
- **Tenure and age bands sit on the snapshot, not on the employee**, because
  tenure grows every month. Stored against the person they would mean tenure as
  of today applied to the whole history.
