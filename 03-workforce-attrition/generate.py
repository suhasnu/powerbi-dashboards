"""Generate the simulated workforce behind the attrition dashboard.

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
OPENING_HEADCOUNT = 640
DATA_DIR = Path(__file__).resolve().parent / "data"

MONTHS_DE = ["Jan", "Feb", "Mrz", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]

# department, division, share of headcount
DEPARTMENTS = [
    ("Produktion", "Operations", 0.30),
    ("Logistik", "Operations", 0.12),
    ("Qualitätssicherung", "Operations", 0.07),
    ("Vertrieb", "Markt", 0.14),
    ("Entwicklung", "Technik", 0.15),
    ("IT", "Technik", 0.08),
    ("Finanzen", "Verwaltung", 0.08),
    ("Personal", "Verwaltung", 0.06),
]

# name, open since
LOCATIONS = [
    ("Fulda", date(1985, 1, 1), 0.46),
    ("Kassel", date(1995, 1, 1), 0.26),
    ("Erfurt", date(2014, 1, 1), 0.20),
    ("Hamburg", date(2024, 7, 1), 0.08),
]

LEVELS = [
    ("Einstieg", 0.26),
    ("Professional", 0.40),
    ("Senior", 0.21),
    ("Teamleitung", 0.10),
    ("Bereichsleitung", 0.03),
]

CONTRACTS = [
    ("Vollzeit", 0.70, 1.0),
    ("Teilzeit", 0.18, 0.6),
    ("Befristet", 0.07, 1.0),
    ("Werkstudent", 0.05, 0.5),
]

FIRST_NAMES = [
    "Anna", "Lukas", "Mia", "Jonas", "Emma", "Leon", "Hannah", "Felix", "Sophie", "Paul",
    "Laura", "Max", "Lena", "Tim", "Julia", "Niklas", "Sarah", "David", "Lisa", "Jan",
    "Marie", "Simon", "Nele", "Tobias", "Katharina", "Florian", "Johanna", "Daniel",
    "Christina", "Sebastian", "Melanie", "Andreas", "Nadine", "Thomas", "Claudia",
    "Michael", "Petra", "Stefan", "Sandra", "Markus", "Ayse", "Mehmet", "Elena", "Piotr",
]
LAST_NAMES = [
    "Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker",
    "Schulz", "Hoffmann", "Schäfer", "Koch", "Bauer", "Richter", "Klein", "Wolf",
    "Schröder", "Neumann", "Braun", "Werner", "Hofmann", "Lange", "Schmitt", "Krause",
    "Meier", "Lehmann", "Schmid", "Schulze", "Maier", "Köhler", "Herrmann", "Walter",
    "Yilmaz", "Nowak", "Kowalski", "Popescu", "Horvath", "Dimitrov",
]

REASONS_VOLUNTARY = ["Kündigung Arbeitnehmer", "Aufhebungsvertrag"]
REASON_END_OF_TERM = "Befristung ausgelaufen"
REASON_EMPLOYER = "Kündigung Arbeitgeber"
REASON_RETIREMENT = "Ruhestand"

# low bound in months, high bound exclusive, label, sort
TENURE_BANDS = [
    (0, 12, "unter 1 Jahr", 1),
    (12, 24, "1 bis 2 Jahre", 2),
    (24, 60, "2 bis 5 Jahre", 3),
    (60, 120, "5 bis 10 Jahre", 4),
    (120, 240, "10 bis 20 Jahre", 5),
    (240, 10 ** 6, "über 20 Jahre", 6),
]
AGE_BANDS = [
    (0, 30, "unter 30", 1),
    (30, 40, "30 bis 39", 2),
    (40, 50, "40 bis 49", 3),
    (50, 60, "50 bis 59", 4),
    (60, 200, "60 und älter", 5),
]

RETIREMENT_AGE = 64
RETIREMENT_HAZARD = 0.10
BASE_MONTHLY_HAZARD = 0.0085
RESTRUCTURING = ("Produktion", date(2024, 3, 1), date(2024, 11, 30), 2.4)
MONTH_HAZARD = [1.45, 1.30, 1.05, 0.95, 0.90, 0.95, 1.00, 0.95, 1.20, 1.00, 0.85, 0.55]
GROWTH_PER_YEAR = 0.025


def month_starts() -> list[date]:
    out, y, m = [], START.year, START.month
    while date(y, m, 1) <= END:
        out.append(date(y, m, 1))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def pick(rng, options):
    names = [o[0] for o in options]
    weights = np.array([o[1] for o in options], dtype=float)
    return names[int(rng.choice(len(names), p=weights / weights.sum()))]


def months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


def band(value: int, bands) -> str:
    return next(label for lo, hi, label, _sort in bands if lo <= value < hi)


def hazard(emp: dict, ms: date) -> float:
    tenure = months_between(emp["hire_date"], ms)
    h = BASE_MONTHLY_HAZARD
    if tenure < 6:
        h *= 2.2
    elif tenure < 24:
        h *= 1.3
    elif tenure > 120:
        h *= 0.45
    if emp["contract_type"] == "Werkstudent":
        h *= 3.6
    elif emp["contract_type"] == "Befristet":
        h *= 2.6
    if emp["job_level"] in ("Teamleitung", "Bereichsleitung"):
        h *= 0.55
    dept, start, end, mult = RESTRUCTURING
    if emp["department"] == dept and start <= ms <= end:
        h *= mult
    return h * MONTH_HAZARD[ms.month - 1]


def leaver_reason(rng, emp: dict, ms: date) -> str:
    if emp["contract_type"] in ("Werkstudent", "Befristet") and rng.random() < 0.75:
        return REASON_END_OF_TERM
    dept, start, end, _ = RESTRUCTURING
    if emp["department"] == dept and start <= ms <= end and rng.random() < 0.55:
        return REASON_EMPLOYER
    if rng.random() < 0.12:
        return REASON_EMPLOYER
    return REASONS_VOLUNTARY[0] if rng.random() < 0.8 else REASONS_VOLUNTARY[1]


def new_employee(rng, emp_id: int, hire: date, location: str | None = None) -> dict:
    dept = pick(rng, [(d, s) for d, _div, s in DEPARTMENTS])
    division = next(div for d, div, _ in DEPARTMENTS if d == dept)
    if location is None:
        open_locs = [(n, s) for n, since, s in LOCATIONS if since <= hire]
        location = pick(rng, open_locs)
    contract = pick(rng, [(c, s, _f) for c, s, _f in CONTRACTS])
    fte = next(f for c, _s, f in CONTRACTS if c == contract)
    level = "Einstieg" if contract == "Werkstudent" else pick(rng, LEVELS)
    if contract == "Werkstudent":
        age_at_hire = float(np.clip(rng.normal(23, 2), 19, 30))
    else:
        bump = {"Einstieg": -3, "Professional": 0, "Senior": 6, "Teamleitung": 9,
                "Bereichsleitung": 13}[level]
        age_at_hire = float(np.clip(rng.normal(29 + bump, 6), 18, 58))
    return {
        "employee_id": f"E{emp_id:05d}",
        "employee_name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
        "department": dept,
        "division": division,
        "location": location,
        "job_level": level,
        "contract_type": contract,
        "fte": fte,
        "birth_year": hire.year - int(round(age_at_hire)),
        "hire_date": hire,
        "termination_date": None,
        "leaver_reason": "",
    }


def build(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    months = month_starts()
    staff: list[dict] = []
    next_id = 1

    for _ in range(OPENING_HEADCOUNT):
        # a real workforce is a mixture: a churning recent intake and a long serving core
        if rng.random() < 0.55:
            years_back = float(np.clip(rng.exponential(3.5), 0.08, 12.0))
        else:
            years_back = float(np.clip(rng.normal(16.0, 7.0), 6.0, 34.0))
        hire = (pd.Timestamp(START) - pd.Timedelta(days=int(years_back * 365.25))).date()
        hire = hire.replace(day=min(hire.day, 28))
        open_locs = [(n, s) for n, since, s in LOCATIONS if since <= hire]
        emp = new_employee(rng, next_id, hire, pick(rng, open_locs))
        staff.append(emp)
        next_id += 1

    snapshots = []
    for i, ms in enumerate(months):
        last_day = date(ms.year, ms.month, calendar.monthrange(ms.year, ms.month)[1])
        target = OPENING_HEADCOUNT * (1 + GROWTH_PER_YEAR) ** (i / 12)

        leavers_this_month = []
        for emp in staff:
            if emp["termination_date"] is not None:
                continue
            if emp["hire_date"] > ms:
                continue
            age = ms.year - emp["birth_year"]
            retiring = age >= RETIREMENT_AGE and rng.random() < RETIREMENT_HAZARD
            if retiring or rng.random() < hazard(emp, ms):
                emp["termination_date"] = last_day
                emp["leaver_reason"] = (REASON_RETIREMENT if retiring
                                        else leaver_reason(rng, emp, ms))
                leavers_this_month.append(emp["employee_id"])

        active = [e for e in staff if e["hire_date"] <= last_day
                  and (e["termination_date"] is None or e["termination_date"] >= ms)]
        shortfall = int(round(target - len([e for e in active if e["termination_date"] is None])))
        hires = max(0, shortfall) + int(rng.integers(0, 4))
        joiners = []
        for _ in range(hires):
            day = int(rng.choice([1, 1, 1, 15]))
            hire = date(ms.year, ms.month, day)
            loc = None
            if ms >= date(2024, 7, 1) and rng.random() < 0.22:
                loc = "Hamburg"
            emp = new_employee(rng, next_id, hire, loc)
            staff.append(emp)
            joiners.append(emp["employee_id"])
            next_id += 1

        for emp in staff:
            if emp["hire_date"] > last_day:
                continue
            if emp["termination_date"] is not None and emp["termination_date"] < ms:
                continue
            snapshots.append({
                "month_start": ms,
                "employee_id": emp["employee_id"],
                "tenure_band": band(max(0, months_between(emp["hire_date"], ms)), TENURE_BANDS),
                "age_band": band(max(0, ms.year - emp["birth_year"]), AGE_BANDS),
                "fte": emp["fte"],
                "is_joiner": emp["employee_id"] in joiners,
                "is_leaver": emp["employee_id"] in leavers_this_month,
            })

    employees = pd.DataFrame(staff)[[
        "employee_id", "employee_name", "department", "location", "job_level",
        "contract_type", "fte", "birth_year", "hire_date", "termination_date",
        "leaver_reason",
    ]]
    departments = pd.DataFrame([
        {"department": d, "division": div} for d, div, _ in DEPARTMENTS
    ])
    heads = {}
    for d in departments["department"]:
        heads[d] = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    departments["head_of_department"] = departments["department"].map(heads)
    departments["head_email"] = [
        f"{n.split()[0]}.{n.split()[1]}@example.de"
        .lower().replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
        for n in departments["head_of_department"]
    ]

    security = departments[["head_email", "department"]].rename(columns={"head_email": "email"})
    security = pd.concat([
        security,
        pd.DataFrame([{"email": "hr.leitung@example.de", "department": d}
                      for d in departments["department"]]),
    ], ignore_index=True)

    fct = pd.DataFrame(snapshots)
    tenure_band_dim = pd.DataFrame(
        [{"tenure_band": label, "tenure_band_sort": sort} for _lo, _hi, label, sort in TENURE_BANDS])
    age_band_dim = pd.DataFrame(
        [{"age_band": label, "age_band_sort": sort} for _lo, _hi, label, sort in AGE_BANDS])

    return {
        "dim_date": build_dim_date(),
        "dim_tenure_band": tenure_band_dim,
        "dim_age_band": age_band_dim,
        "dim_employee": employees,
        "dim_department": departments,
        "dim_security": security,
        "fct_headcount": fct,
    }


def build_dim_date() -> pd.DataFrame:
    days = pd.date_range(START, END, freq="D")
    df = pd.DataFrame({"date": days})
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter
    df["quarter_label"] = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)
    df["month"] = df["date"].dt.month
    df["month_label"] = df["month"].map(lambda m: MONTHS_DE[m - 1])
    df["year_month"] = df["date"].dt.strftime("%Y-%m")
    df["month_start"] = pd.to_datetime(df["date"].values.astype("datetime64[M]")).date
    df["date"] = df["date"].dt.date
    return df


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
