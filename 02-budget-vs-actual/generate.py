"""Generate the simulated postings behind the budget vs actual dashboard.

    python generate.py                 # seed 42, writes ./data
    python generate.py --seed 7 --out /tmp/alt

Every number here is invented. See README.md for the assumptions.
"""
from __future__ import annotations

import argparse
import calendar
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = date(2023, 1, 1)
END = date(2025, 12, 31)
FORECAST_YEAR = 2025
DATA_DIR = Path(__file__).resolve().parent / "data"

MONTHS_DE = ["Jan", "Feb", "Mrz", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]

# id, name, group, type, euro per size unit per month, volatility, months it is booked in
ACCOUNTS = [
    ("8400", "Umsatzerlöse Inland", "Umsatzerlöse", "Revenue", 62000, 0.10, None),
    ("8120", "Umsatzerlöse EU", "Umsatzerlöse", "Revenue", 28000, 0.14, None),
    ("8300", "Erlöse Dienstleistungen", "Umsatzerlöse", "Revenue", 9000, 0.18, None),
    ("6020", "Gehälter", "Personalkosten", "Cost", 21000, 0.02, None),
    ("6030", "Löhne", "Personalkosten", "Cost", 9000, 0.04, None),
    ("6110", "Sozialabgaben", "Personalkosten", "Cost", 5600, 0.02, None),
    ("6180", "Weiterbildung", "Personalkosten", "Cost", 900, 0.35, None),
    ("3400", "Rohstoffe", "Materialkosten", "Cost", 14000, 0.12, None),
    ("3800", "Hilfsstoffe", "Materialkosten", "Cost", 3200, 0.15, None),
    ("3960", "Verpackungsmaterial", "Materialkosten", "Cost", 2400, 0.14, None),
    ("6300", "Fremdleistungen", "Fremdleistungen", "Cost", 6500, 0.25, None),
    ("6815", "Beratungskosten", "Fremdleistungen", "Cost", 3800, 0.40, None),
    ("6827", "Abschluss- und Prüfungskosten", "Fremdleistungen", "Cost", 2200, 0.30, (2, 3, 4)),
    ("6310", "Miete", "Raumkosten", "Cost", 4800, 0.01, None),
    ("6325", "Heizung, Strom, Wasser", "Raumkosten", "Cost", 1500, 0.22, None),
    ("6335", "Reinigung", "Raumkosten", "Cost", 700, 0.08, None),
    ("6837", "EDV-Kosten", "IT und Lizenzen", "Cost", 1800, 0.20, None),
    ("6840", "Softwarelizenzen", "IT und Lizenzen", "Cost", 2600, 0.18, None),
    ("6845", "Telekommunikation", "IT und Lizenzen", "Cost", 600, 0.10, None),
    ("6650", "Reisekosten", "Reisekosten", "Cost", 2100, 0.30, None),
    ("6663", "Bewirtungskosten", "Reisekosten", "Cost", 700, 0.45, None),
    ("6600", "Werbekosten", "Marketing", "Cost", 5200, 0.28, None),
    ("6610", "Messekosten", "Marketing", "Cost", 9000, 0.20, (3, 9)),
    ("6400", "Versicherungen", "Sonstige Kosten", "Cost", 1200, 0.05, (1,)),
    ("6855", "Bürobedarf", "Sonstige Kosten", "Cost", 500, 0.25, None),
    ("6950", "Sonstige betriebliche Aufwendungen", "Sonstige Kosten", "Cost", 1100, 0.35, None),
]

GROUP_ORDER = [
    "Umsatzerlöse",
    "Personalkosten",
    "Materialkosten",
    "Fremdleistungen",
    "Raumkosten",
    "IT und Lizenzen",
    "Reisekosten",
    "Marketing",
    "Sonstige Kosten",
]

# code, name, account groups it books, number of cost centres
DIVISIONS = [
    ("1000", "Produktion", ["Personalkosten", "Materialkosten", "Fremdleistungen", "Raumkosten", "IT und Lizenzen", "Sonstige Kosten"], 8),
    ("2000", "Vertrieb", ["Umsatzerlöse", "Personalkosten", "Raumkosten", "IT und Lizenzen", "Reisekosten", "Marketing", "Sonstige Kosten"], 6),
    ("3000", "Logistik", ["Personalkosten", "Materialkosten", "Fremdleistungen", "Raumkosten", "IT und Lizenzen", "Sonstige Kosten"], 5),
    ("4000", "Forschung und Entwicklung", ["Personalkosten", "Fremdleistungen", "Raumkosten", "IT und Lizenzen", "Reisekosten", "Sonstige Kosten"], 4),
    ("5000", "IT", ["Personalkosten", "Fremdleistungen", "Raumkosten", "IT und Lizenzen", "Sonstige Kosten"], 3),
    ("6000", "Verwaltung", ["Personalkosten", "Fremdleistungen", "Raumkosten", "IT und Lizenzen", "Reisekosten", "Sonstige Kosten"], 4),
]

# accounts a division never books even though it books the group
DIVISION_EXCLUDES = {
    "3000": {"3400", "3800"},          # the depots only buy packaging
    "6000": {"6300"},                  # administration books consulting, not contract work
}

COST_CENTRE_NAMES = {
    "1000": ["Zerspanung", "Montage 1", "Montage 2", "Lackiererei", "Werkzeugbau", "Qualitätssicherung", "Instandhaltung", "Fertigungsplanung"],
    "2000": ["Vertrieb Nord", "Vertrieb Süd", "Vertrieb West", "Key Account", "Vertriebsinnendienst", "Produktmanagement"],
    "3000": ["Wareneingang", "Kommissionierung", "Versand", "Fuhrpark", "Lager Außenstelle"],
    "4000": ["Konstruktion", "Versuch und Erprobung", "Werkstoffprüfung", "Vorentwicklung"],
    "5000": ["IT Betrieb", "IT Anwendungen", "IT Sicherheit"],
    "6000": ["Finanzen", "Personal", "Einkauf", "Geschäftsführung"],
}

RESPONSIBLE = [
    "Bauer", "Brandt", "Dietrich", "Engel", "Fischer", "Franke", "Geiger", "Haas",
    "Hofmann", "Jung", "Keller", "Kraus", "Lang", "Lehmann", "Mayer", "Möller",
    "Nowak", "Peters", "Reinhardt", "Sauer", "Schäfer", "Seidel", "Sommer", "Stein",
    "Thiel", "Vogel", "Walter", "Weiß", "Winkler", "Ziegler",
]

NEW_COST_CENTRE = ("4040", date(2024, 4, 1))      # opened mid period
CLOSED_COST_CENTRE = ("3050", date(2025, 6, 30))  # depot given up
UNPLANNED_ACCOUNT_2023 = "6840"                   # licences were planned centrally in 2023, so no budget per cost centre

# cost centre -> (account ids, from, to, factor) stories the dashboard should be able to find
OVERRUNS = [
    ("2030", {"6650", "6663"}, date(2025, 1, 1), END, 1.50),
    ("5010", {"6840"}, date(2024, 7, 1), END, 1.35),
    ("1040", {"3400", "3800"}, START, date(2023, 12, 31), 0.82),
    ("1040", {"3400", "3800"}, date(2024, 1, 1), date(2024, 12, 31), 1.12),
]
REVENUE_SWINGS = [
    (date(2024, 7, 1), date(2024, 12, 31), 0.93),
    (date(2025, 1, 1), END, 1.06),
]

GROUP_GROWTH = {  # year on year, applied to the budget
    "Umsatzerlöse": {2023: 1.00, 2024: 1.06, 2025: 1.11},
    "Personalkosten": {2023: 1.00, 2024: 1.05, 2025: 1.09},
    "Materialkosten": {2023: 1.00, 2024: 1.08, 2025: 1.10},
    "Fremdleistungen": {2023: 1.00, 2024: 1.03, 2025: 1.04},
    "Raumkosten": {2023: 1.00, 2024: 1.07, 2025: 1.10},
    "IT und Lizenzen": {2023: 1.00, 2024: 1.12, 2025: 1.20},
    "Reisekosten": {2023: 1.00, 2024: 1.10, 2025: 1.12},
    "Marketing": {2023: 1.00, 2024: 1.02, 2025: 1.05},
    "Sonstige Kosten": {2023: 1.00, 2024: 1.04, 2025: 1.05},
}

GROUP_PRESSURE = {  # how the actuals ran against the budget company wide
    "Umsatzerlöse": {2023: 1.00, 2024: 1.00, 2025: 1.00},  # revenue uses REVENUE_SWINGS instead
    "Personalkosten": {2023: 1.00, 2024: 0.985, 2025: 0.970},
    "Materialkosten": {2023: 0.99, 2024: 1.070, 2025: 1.050},
    "Fremdleistungen": {2023: 1.02, 2024: 1.040, 2025: 1.090},
    "Raumkosten": {2023: 1.03, 2024: 1.050, 2025: 1.040},
    "IT und Lizenzen": {2023: 1.00, 2024: 1.030, 2025: 1.060},
    "Reisekosten": {2023: 0.95, 2024: 1.030, 2025: 1.080},
    "Marketing": {2023: 1.01, 2024: 0.960, 2025: 1.020},
    "Sonstige Kosten": {2023: 1.00, 2024: 1.000, 2025: 1.010},
}

SEASON = {  # month factor, 1-indexed
    "Umsatzerlöse": [0.88, 0.92, 1.03, 1.00, 1.02, 1.05, 0.90, 0.82, 1.06, 1.08, 1.12, 1.12],
    "Personalkosten": [1.00, 1.00, 1.00, 1.00, 1.00, 1.04, 1.00, 1.00, 1.00, 1.00, 1.08, 1.00],
    "Materialkosten": [0.95, 0.98, 1.05, 1.02, 1.03, 1.04, 0.92, 0.80, 1.06, 1.08, 1.05, 1.02],
    "Raumkosten": [1.18, 1.14, 1.05, 0.95, 0.88, 0.84, 0.84, 0.86, 0.92, 1.02, 1.12, 1.20],
}
DEFAULT_SEASON = [1.00, 0.98, 1.04, 1.00, 1.00, 1.02, 0.90, 0.82, 1.06, 1.06, 1.08, 1.14]

SINGLE_POSTING = {"6310", "6020", "6110", "6400"}
MONTH_END_ACCOUNTS = {"6020", "6030", "6110"}
MONTH_START_ACCOUNTS = {"6310"}
CORRECTION_MONTH = date(2024, 12, 1)
CORRECTION_SHARE = 0.03


def month_starts() -> list[date]:
    out, y, m = [], START.year, START.month
    while date(y, m, 1) <= END:
        out.append(date(y, m, 1))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def build_dim_date() -> pd.DataFrame:
    days = pd.date_range(START, END, freq="D")
    df = pd.DataFrame({"date": days})
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter
    df["quarter_label"] = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)
    df["month"] = df["date"].dt.month
    df["month_label"] = df["month"].map(lambda m: MONTHS_DE[m - 1])
    df["year_month"] = df["date"].dt.strftime("%Y-%m")
    df["month_start"] = df["date"].values.astype("datetime64[M]")
    df["day_of_month"] = df["date"].dt.day
    df["is_weekend"] = df["date"].dt.dayofweek >= 5
    df["date"] = df["date"].dt.date
    df["month_start"] = pd.to_datetime(df["month_start"]).dt.date
    return df


def build_dim_account() -> pd.DataFrame:
    rows = []
    for account_id, name, group, pl_type, _base, _vol, _months in ACCOUNTS:
        rows.append({
            "account_id": account_id,
            "account_name": name,
            "account_group": group,
            "account_type": pl_type,
            "favourable_when": "higher" if pl_type == "Revenue" else "lower",
            "group_sort": GROUP_ORDER.index(group) + 1,
        })
    return pd.DataFrame(rows)


def build_dim_cost_centre(rng: np.random.Generator) -> pd.DataFrame:
    rows, responsible = [], list(RESPONSIBLE)
    rng.shuffle(responsible)
    for div_code, div_name, _groups, count in DIVISIONS:
        for i in range(count):
            cc_id = str(int(div_code) + (i + 1) * 10)
            rows.append({
                "cost_center_id": cc_id,
                "cost_center_name": COST_CENTRE_NAMES[div_code][i],
                "division_code": div_code,
                "division": div_name,
                "responsible": responsible[len(rows)],
                "size": round(float(np.clip(rng.lognormal(0.0, 0.33), 0.45, 2.3)), 3),
                "bias": round(float(rng.normal(0.0, 0.08)), 4),
                "opened_on": NEW_COST_CENTRE[1] if cc_id == NEW_COST_CENTRE[0] else START,
                "closed_on": CLOSED_COST_CENTRE[1] if cc_id == CLOSED_COST_CENTRE[0] else None,
            })
    return pd.DataFrame(rows)


def accounts_for(div_code: str) -> list[tuple]:
    groups = next(d[2] for d in DIVISIONS if d[0] == div_code)
    excluded = DIVISION_EXCLUDES.get(div_code, set())
    return [a for a in ACCOUNTS if a[2] in groups and a[0] not in excluded]


def season_factor(group: str, month: int) -> float:
    return SEASON.get(group, DEFAULT_SEASON)[month - 1]


def overrun_factor(cc_id: str, account_id: str, day: date) -> float:
    factor = 1.0
    for cc, accounts, start, end, mult in OVERRUNS:
        if cc == cc_id and account_id in accounts and start <= day <= end:
            factor *= mult
    return factor


def revenue_factor(account_type: str, day: date) -> float:
    if account_type != "Revenue":
        return 1.0
    for start, end, mult in REVENUE_SWINGS:
        if start <= day <= end:
            return mult
    return 1.0


def active(cc: pd.Series, day: date) -> bool:
    if day < cc["opened_on"]:
        return False
    return not (cc["closed_on"] is not None and day > cc["closed_on"])


def build_budget(centres: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for _, cc in centres.iterrows():
        for account_id, _name, group, _pl, base, _vol, only_months in accounts_for(cc["division_code"]):
            for ms in month_starts():
                if only_months and ms.month not in only_months:
                    continue
                if not active(cc, ms):
                    continue
                if account_id == UNPLANNED_ACCOUNT_2023 and ms.year == 2023:
                    continue
                amount = base * cc["size"] * GROUP_GROWTH[group][ms.year] * season_factor(group, ms.month)
                amount *= 1.0 + rng.normal(0.0, 0.03)
                rows.append({
                    "posting_date": ms,
                    "scenario": "Budget",
                    "cost_center_id": cc["cost_center_id"],
                    "account_id": account_id,
                    "amount": round(amount / 50.0) * 50.0,
                })
    return pd.DataFrame(rows)


def build_actual(centres: pd.DataFrame, budget: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    account_meta = {a[0]: a for a in ACCOUNTS}
    centre_meta = centres.set_index("cost_center_id")
    weekday_cache: dict[tuple[int, int], list[int]] = {}
    records = []

    for row in budget.itertuples(index=False):
        ms: date = row.posting_date
        meta = account_meta[row.account_id]
        group, pl_type, volatility = meta[2], meta[3], meta[5]
        cc = centre_meta.loc[row.cost_center_id]

        planned = row.amount
        total = planned * (1.0 + cc["bias"]) * (1.0 + rng.normal(0.0, volatility))
        total *= GROUP_PRESSURE[group][ms.year]
        total *= overrun_factor(row.cost_center_id, row.account_id, ms)
        total *= revenue_factor(pl_type, ms)
        total = max(total, planned * 0.25)

        n = 1 if row.account_id in SINGLE_POSTING else int(rng.integers(2, 7))
        shares = rng.dirichlet(np.full(n, 3.0)) if n > 1 else np.array([1.0])

        key = (ms.year, ms.month)
        if key not in weekday_cache:
            last = calendar.monthrange(ms.year, ms.month)[1]
            weekday_cache[key] = [d for d in range(1, last + 1) if date(ms.year, ms.month, d).weekday() < 5]
        weekdays = weekday_cache[key]

        for share in shares:
            if row.account_id in MONTH_START_ACCOUNTS:
                day = weekdays[0]
            elif row.account_id in MONTH_END_ACCOUNTS:
                day = weekdays[-1]
            else:
                day = int(rng.choice(weekdays))
            records.append((
                date(ms.year, ms.month, day),
                row.cost_center_id,
                row.account_id,
                round(total * float(share), 2),
            ))

    df = pd.DataFrame(records, columns=["posting_date", "cost_center_id", "account_id", "amount"])
    df["scenario"] = "Actual"
    df["posting_type"] = "Normal"
    return df


def build_unplanned_2023(centres: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Actuals for the account that had no per-cost-centre budget in 2023."""
    meta = next(a for a in ACCOUNTS if a[0] == UNPLANNED_ACCOUNT_2023)
    group, base, volatility = meta[2], meta[4], meta[5]
    records = []
    for _, cc in centres.iterrows():
        if group not in next(d[2] for d in DIVISIONS if d[0] == cc["division_code"]):
            continue
        for ms in [m for m in month_starts() if m.year == 2023]:
            if not active(cc, ms):
                continue
            total = base * cc["size"] * season_factor(group, ms.month)
            total *= (1.0 + cc["bias"]) * (1.0 + rng.normal(0.0, volatility))
            last = calendar.monthrange(ms.year, ms.month)[1]
            weekdays = [d for d in range(1, last + 1) if date(ms.year, ms.month, d).weekday() < 5]
            n = int(rng.integers(2, 5))
            for share in rng.dirichlet(np.full(n, 3.0)):
                records.append((
                    date(ms.year, ms.month, int(rng.choice(weekdays))),
                    cc["cost_center_id"],
                    UNPLANNED_ACCOUNT_2023,
                    round(total * float(share), 2),
                ))
    df = pd.DataFrame(records, columns=["posting_date", "cost_center_id", "account_id", "amount"])
    df["scenario"] = "Actual"
    df["posting_type"] = "Normal"
    return df


def add_corrections(actual: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """A December clean-up that reverses part of some earlier cost postings."""
    cost_ids = {a[0] for a in ACCOUNTS if a[3] == "Cost"}
    candidates = actual[
        (pd.to_datetime(actual["posting_date"]).dt.year == CORRECTION_MONTH.year)
        & (actual["account_id"].isin(cost_ids))
        & (actual["amount"] > 500)
    ]
    if candidates.empty:
        return actual
    picked = candidates.sample(frac=CORRECTION_SHARE, random_state=int(rng.integers(0, 2**31)))
    last = calendar.monthrange(CORRECTION_MONTH.year, CORRECTION_MONTH.month)[1]
    weekdays = [d for d in range(1, last + 1) if date(CORRECTION_MONTH.year, CORRECTION_MONTH.month, d).weekday() < 5]
    corr = picked.copy()
    corr["posting_date"] = [date(CORRECTION_MONTH.year, CORRECTION_MONTH.month, int(rng.choice(weekdays[-8:]))) for _ in range(len(corr))]
    corr["amount"] = (-corr["amount"] * rng.uniform(0.2, 0.6, len(corr))).round(2)
    corr["posting_type"] = "Correction"
    return pd.concat([actual, corr], ignore_index=True)


def build_forecast(budget: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Forecast for the last year: the budget pulled 60% of the way towards how the year is running."""
    bud = budget[pd.to_datetime(budget["posting_date"]).dt.year == FORECAST_YEAR]
    act = actual[pd.to_datetime(actual["posting_date"]).dt.year == FORECAST_YEAR]
    act_sum = act.groupby(["cost_center_id", "account_id"], as_index=False)["amount"].sum().rename(columns={"amount": "act"})
    bud_sum = bud.groupby(["cost_center_id", "account_id"], as_index=False)["amount"].sum().rename(columns={"amount": "bud"})
    ratio = bud_sum.merge(act_sum, on=["cost_center_id", "account_id"], how="left")
    ratio["act"] = ratio["act"].fillna(ratio["bud"])
    ratio["factor"] = 1.0 + 0.6 * (ratio["act"] / ratio["bud"] - 1.0)
    out = bud.merge(ratio[["cost_center_id", "account_id", "factor"]], on=["cost_center_id", "account_id"], how="left")
    out["amount"] = (out["amount"] * out["factor"].fillna(1.0) / 50.0).round() * 50.0
    out["scenario"] = "Forecast"
    return out[["posting_date", "scenario", "cost_center_id", "account_id", "amount"]]


def build(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    centres = build_dim_cost_centre(rng)
    accounts = build_dim_account()
    dates = build_dim_date()

    budget = build_budget(centres, rng)
    actual = build_actual(centres, budget, rng)
    actual = pd.concat([actual, build_unplanned_2023(centres, rng)], ignore_index=True)
    actual = add_corrections(actual, rng)
    forecast = build_forecast(budget, actual)

    for frame in (budget, forecast):
        frame["posting_type"] = "Plan"
    postings = pd.concat([actual, budget, forecast], ignore_index=True)
    postings = postings.sort_values(["posting_date", "cost_center_id", "account_id", "scenario"]).reset_index(drop=True)
    postings.insert(0, "document_no", [
        f"BL-{d.year}-{i + 1:06d}" if t == "Normal" or t == "Correction" else ""
        for i, (d, t) in enumerate(zip(postings["posting_date"], postings["posting_type"]))
    ])
    postings = postings[["document_no", "posting_date", "scenario", "posting_type", "cost_center_id", "account_id", "amount"]]

    return {
        "dim_date": dates,
        "dim_account": accounts,
        "dim_cost_center": centres.drop(columns=["bias"]),
        "fct_postings": postings,
    }


def write(tables: dict[str, pd.DataFrame], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    tables = build(args.seed)
    write(tables, args.out)
    for name, df in tables.items():
        print(f"{name:18} {len(df):>8,} rows")


if __name__ == "__main__":
    main()
