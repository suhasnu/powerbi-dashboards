# On-time delivery

Two-page Power BI report for a fictional German manufacturer: how often shipments
arrive when promised, who is late, and what a different promise would buy.

![Overview](docs/overview.png)

![The promise](docs/promise.png)

**The data is simulated.** `generate.py` writes 67,341 shipments over 2023 to 2025
across four sites, six carriers and fourteen destinations, seeded and reproducible.
On-time delivery runs 88.9%, 87.7% and 81.9% by year, with a rail strike week, a new
site that struggles for its first four months, and two carriers that fail in
different ways.

```bash
python 04-logistics-delivery/generate.py     # rewrites data/
python -m pytest 04-logistics-delivery       # 16 tests
```

Open `logistics.pbip` in Power BI Desktop. The `DataFolder` parameter in Power
Query is the only thing to change if the repo sits elsewhere.

## Worth a look

- **The fact stores elapsed days, not only dates.** Without `total_days` as a
  number, the second page could not ask what on-time would have been under a
  different promise.
- **`Promise Days for Target` inverts the question.** Instead of the rate at a given
  promise, it returns the shortest promise that would reach the goal, by building a
  21 row table in memory and testing each.
- **The curve sits on a disconnected table.** It has no relationship to anything, so
  the chart shows every promise from 2 to 14 days at once while the slicer drives
  the cards. Related, the slicer would filter the chart to a single point.
- **Two carriers fail differently.** Nordlinie goes from 89.7% to 61.4% and the drop
  has a date, April 2025. Elbe See sits near 63% every year because it ships by sea.
  One needs a conversation, the other needs a longer promise.
