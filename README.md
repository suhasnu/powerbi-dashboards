# Power BI Dashboards

Four dashboards, each a folder with its data, the script that generated it, and a
short README. One shared theme in `theme/`.

| # | Project | What it exercises |
|---|---|---|
| 01 | [Sales and profitability](01-sales-profitability/) | Star schema, time intelligence, Pareto |
| 02 | [Budget versus actual](02-budget-vs-actual/) | Variance, calculation groups |
| 03 | [Workforce and attrition](03-workforce-attrition/) | Snapshots, annualised rates, row level security |
| 04 | [On-time delivery](04-logistics-delivery/) | What-if parameters, disconnected tables |

All data is simulated by the scripts in each folder, and each README says so. Real
business data is not public, and a generator is more honest than passing off a
well-known sample file as real.

Built with Power BI Desktop in `.pbip` format, so the model and report are plain text
and show up in diffs.
