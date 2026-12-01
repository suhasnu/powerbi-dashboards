"""Generate the simulated star schema behind the sales & profitability dashboard.

    python generate.py                 # seed 42, writes ./data
    python generate.py --seed 7 --out /tmp/alt

Every number here is invented. See README.md for the assumptions.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START = date(2023, 1, 1)
END = date(2025, 12, 31)
TARGET_LINES = 150_000
DATA_DIR = Path(__file__).resolve().parent / "data"

# code, name, customers, share of 2023 demand, growth 2024, growth 2025
CORE_COUNTRIES = [
    ("DE", "Germany", 110, 0.34, 0.050, 0.045),
    ("FR", "France", 80, 0.24, 0.080, 0.060),
    ("NL", "Netherlands", 60, 0.16, 0.120, 0.090),
    ("BE", "Belgium", 40, 0.11, 0.070, 0.050),
    ("AT", "Austria", 55, 0.15, 0.090, 0.070),
]
NEW_COUNTRY = ("PL", "Poland", 55)
NEW_COUNTRY_ENTRY = date(2024, 7, 1)
# Poland's demand relative to 2023 core demand (= 1.0), ramping after entry.
NEW_COUNTRY_RAMP = [(NEW_COUNTRY_ENTRY, 0.040), (date(2025, 6, 30), 0.075), (END, 0.080)]

CITIES = {
    "DE": ["Berlin", "Hamburg", "München", "Köln", "Frankfurt am Main", "Stuttgart", "Düsseldorf", "Leipzig"],
    "FR": ["Paris", "Lyon", "Marseille", "Toulouse", "Lille", "Bordeaux", "Nantes"],
    "NL": ["Amsterdam", "Rotterdam", "Den Haag", "Utrecht", "Eindhoven", "Groningen"],
    "BE": ["Brussel", "Antwerpen", "Gent", "Liège", "Charleroi"],
    "AT": ["Wien", "Graz", "Linz", "Salzburg", "Innsbruck"],
    "PL": ["Warszawa", "Kraków", "Wrocław", "Poznań", "Gdańsk", "Łódź"],
}
SURNAMES = {
    "DE": ["Becker", "Wagner", "Hoffmann", "Schulz", "Koch", "Richter", "Wolf", "Neumann", "Schwarz", "Braun", "Krüger", "Hartmann"],
    "FR": ["Martin", "Bernard", "Dubois", "Moreau", "Laurent", "Girard", "Roux", "Fournier", "Lambert", "Fontaine"],
    "NL": ["de Vries", "Jansen", "Bakker", "Visser", "Smit", "Mulder", "de Boer", "Bos", "Vos", "Peters"],
    "BE": ["Peeters", "Janssens", "Maes", "Claes", "Goossens", "Wouters", "Dupont", "Lemaire"],
    "AT": ["Gruber", "Huber", "Bauer", "Pichler", "Steiner", "Moser", "Mayer", "Hofer", "Leitner"],
    "PL": ["Nowak", "Kowalski", "Wiśniewski", "Wójcik", "Kamiński", "Lewandowski", "Zieliński", "Szymański"],
}
SHOP_WORDS = {
    "DE": ["Markt", "Handel", "Warenhaus", "Frischmarkt", "Kaufhaus"],
    "FR": ["Marché", "Distribution", "Épicerie", "Commerce", "Magasins"],
    "NL": ["Markt", "Winkels", "Handel", "Supermarkt", "Groothandel"],
    "BE": ["Markt", "Distribution", "Winkels", "Handel", "Marché"],
    "AT": ["Markt", "Handel", "Kaufhaus", "Nahversorger", "Warenhaus"],
    "PL": ["Market", "Handel", "Sklepy", "Hurt", "Dom Handlowy"],
}

SEGMENTS = ["Large chain", "Regional chain", "Independent", "Online retailer"]
SEGMENT_SHARE = [0.08, 0.22, 0.50, 0.20]
SEGMENT_FREQ = [4.0, 2.0, 0.6, 1.2]           # relative order frequency
SEGMENT_LINES = [9.0, 6.0, 2.5, 4.0]          # mean lines per order
SEGMENT_QTY_LOG = [3.6, 2.9, 1.6, 2.3]        # log of typical units per line
QTY_SIGMA = 0.45
OVERSUPPLY = 1.25
SEGMENT_DISCOUNT = [0.030, 0.015, 0.000, 0.010]

CHANNELS = [
    (1, "Direct sales", "Owned", "Key-account managers selling straight to the retailer"),
    (2, "Distributor", "Partner", "Third-party distributors who resell to smaller retailers"),
    (3, "Online", "Owned", "Self-service B2B web shop"),
]
# P(direct, distributor, online) for each segment.
CHANNEL_MIX = np.array([
    [0.85, 0.10, 0.05],
    [0.60, 0.30, 0.10],
    [0.15, 0.55, 0.30],
    [0.10, 0.20, 0.70],
])
NEW_COUNTRY_CHANNEL_MIX = np.array([0.10, 0.80, 0.10])
CHANNEL_DISCOUNT = [0.025, 0.085, 0.000]

# category: (subcategories, product count, unit cost range EUR, markup range, return probability)
CATEGORIES = {
    "Beverages": (["Soft Drinks", "Juices", "Coffee & Tea", "Water"], 60, (0.6, 4.0), (1.25, 1.45), 0.0035),
    "Snacks & Confectionery": (["Chips & Crisps", "Chocolate", "Biscuits", "Nuts"], 55, (0.5, 3.5), (1.30, 1.50), 0.0035),
    "Household Cleaning": (["Detergents", "Surface Cleaners", "Paper Goods"], 45, (1.0, 6.0), (1.35, 1.60), 0.0035),
    "Personal Care": (["Hair Care", "Oral Care", "Skin Care", "Body Wash"], 50, (1.5, 8.0), (1.40, 1.75), 0.0035),
    "Small Electricals": (["Kettles", "Toasters", "Blenders", "Coffee Makers"], 40, (12.0, 60.0), (1.30, 1.55), 0.060),
    "Kitchenware": (["Cookware", "Utensils", "Storage", "Tableware"], 50, (3.0, 30.0), (1.45, 1.80), 0.043),
}
LOSS_LEADER_CATEGORIES = ["Beverages", "Snacks & Confectionery", "Household Cleaning"]
N_LOSS_LEADERS = 8
LOSS_LEADER_MARKUP = (1.02, 1.07)
LOSS_LEADER_DISCOUNT = 0.06
N_DISCONTINUED = 24
N_LAUNCHED = 30
ONLINE_RETURN_UPLIFT = 1.5
BRANDS = ["Nordhaven", "Alpenfeld", "Brightwell", "Casa Lumo", "Verano", "Kestrel",
          "Maison Brune", "Oakmere", "Polaris Home", "Rivora", "Sundale", "Tidewater"]

MONTH_SEASON = [0.85, 0.88, 0.98, 1.00, 1.00, 0.95, 0.82, 0.78, 1.02, 1.12, 1.25, 1.20]
WEEKDAY_FACTOR = [1.15, 1.20, 1.15, 1.10, 0.95, 0.25, 0.05]   # Mon..Sun
# Category tilt by month on top of overall seasonality (log scale).
CATEGORY_SEASON = {
    "Beverages": [-0.10, -0.10, 0.00, 0.05, 0.15, 0.25, 0.30, 0.30, 0.10, -0.05, -0.10, 0.00],
    "Small Electricals": [-0.15, -0.15, -0.10, -0.10, -0.10, -0.10, -0.10, -0.10, 0.00, 0.10, 0.35, 0.40],
    "Kitchenware": [-0.05, -0.05, 0.00, 0.00, 0.00, -0.05, -0.05, -0.05, 0.00, 0.05, 0.20, 0.25],
}
HOLIDAY_FACTOR = 0.08
SHARED_HOLIDAYS = {"Neujahr", "Ostermontag", "1. Weihnachtstag", "2. Weihnachtstag"}
Q4_PROMO_DISCOUNT = 0.015
SIZE_DISCOUNT_FROM = 250.0   # order list value (EUR) above which volume discount starts


def easter_sunday(year: int) -> date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def german_holidays(year: int) -> dict[date, str]:
    """Nationwide German public holidays; state-only holidays are left out."""
    e = easter_sunday(year)
    return {
        date(year, 1, 1): "Neujahr",
        e - timedelta(days=2): "Karfreitag",
        e + timedelta(days=1): "Ostermontag",
        date(year, 5, 1): "Tag der Arbeit",
        e + timedelta(days=39): "Christi Himmelfahrt",
        e + timedelta(days=50): "Pfingstmontag",
        date(year, 10, 3): "Tag der Deutschen Einheit",
        date(year, 12, 25): "1. Weihnachtstag",
        date(year, 12, 26): "2. Weihnachtstag",
    }


def day_index(d: date) -> int:
    return (d - START).days


def build_dim_date() -> pd.DataFrame:
    days = pd.date_range(START, END, freq="D")
    holidays: dict[date, str] = {}
    for year in range(START.year, END.year + 1):
        holidays.update(german_holidays(year))
    iso = days.isocalendar()
    names = [holidays.get(d, "") for d in days.date]
    return pd.DataFrame({
        "date": days.date,
        "date_key": days.strftime("%Y%m%d").astype(int),
        "year": days.year,
        "quarter": days.quarter,
        "year_quarter": days.year.astype(str) + "-Q" + days.quarter.astype(str),
        "month": days.month,
        "month_name": days.month_name(),
        "month_short": days.strftime("%b"),
        "year_month": days.strftime("%Y-%m"),
        "iso_year": iso["year"].to_numpy(),
        "iso_week": iso["week"].to_numpy(),
        "weekday": days.dayofweek + 1,
        "weekday_name": days.day_name(),
        "is_weekend": days.dayofweek >= 5,
        "is_holiday": [n != "" for n in names],
        "holiday_name": names,
    })


def build_dim_product(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for category, (subcats, n, cost_range, markup_range, _) in CATEGORIES.items():
        for i in range(n):
            subcat = subcats[i % len(subcats)]
            cost = float(np.exp(rng.uniform(*np.log(cost_range))))
            rows.append({
                "category": category,
                "subcategory": subcat,
                "brand": BRANDS[rng.integers(len(BRANDS))],
                "unit_cost": cost,
                "markup": rng.uniform(*markup_range),
            })
    df = pd.DataFrame(rows)
    df.insert(0, "product_id", np.arange(1, len(df) + 1))
    df.insert(1, "sku", [f"SKU-{10000 + i * 7}" for i in df.product_id])
    df["popularity"] = rng.lognormal(0.0, 1.0, len(df))

    leader_pool = df.index[df.category.isin(LOSS_LEADER_CATEGORIES)]
    leaders = rng.choice(leader_pool, N_LOSS_LEADERS, replace=False)
    df["is_loss_leader"] = df.index.isin(leaders)
    df.loc[leaders, "markup"] = rng.uniform(*LOSS_LEADER_MARKUP, N_LOSS_LEADERS)
    # Promoted lines sell well, which is what makes the margin leak worth finding.
    df.loc[leaders, "popularity"] = np.maximum(df.loc[leaders, "popularity"], 1.0) * 2.0

    df["unit_cost"] = df.unit_cost.round(2)
    df["list_price"] = (df.unit_cost * df.markup).round(2)

    span = (date(2022, 12, 31) - date(2016, 1, 1)).days
    df["launch_date"] = [date(2016, 1, 1) + timedelta(days=int(x)) for x in rng.integers(0, span, len(df))]
    others = df.index[~df.is_loss_leader]
    picked = rng.choice(others, N_LAUNCHED + N_DISCONTINUED, replace=False)
    launched, discontinued = picked[:N_LAUNCHED], picked[N_LAUNCHED:]
    launch_lo, launch_hi = day_index(date(2023, 3, 1)), day_index(date(2025, 6, 30))
    df.loc[launched, "launch_date"] = [START + timedelta(days=int(x)) for x in rng.integers(launch_lo, launch_hi, N_LAUNCHED)]
    disc_lo, disc_hi = day_index(date(2023, 10, 1)), day_index(date(2025, 9, 30))
    df["discontinued_date"] = pd.Series([None] * len(df), dtype=object)
    df.loc[discontinued, "discontinued_date"] = [START + timedelta(days=int(x)) for x in rng.integers(disc_lo, disc_hi, N_DISCONTINUED)]
    df["is_discontinued"] = df.discontinued_date.notna()

    df["product_name"] = [
        f"{b} {s} {chr(65 + (pid * 7) % 26)}{100 + (pid * 37) % 900}"
        for b, s, pid in zip(df.brand, df.subcategory, df.product_id)
    ]
    return df


def next_business_day(d: date, holidays: set[date]) -> date:
    while d.weekday() >= 5 or d in holidays:
        d += timedelta(days=1)
    return d


def build_dim_customer(rng: np.random.Generator, holidays: set[date]) -> pd.DataFrame:
    countries = [(c, n, k) for c, n, k, *_ in CORE_COUNTRIES] + [NEW_COUNTRY]
    rows = []
    for code, name, n in countries:
        cities = CITIES[code]
        city_w = 1.0 / np.arange(1, len(cities) + 1)
        for _ in range(n):
            rows.append({
                "country_code": code,
                "country": name,
                "city": cities[rng.choice(len(cities), p=city_w / city_w.sum())],
                "segment_idx": rng.choice(len(SEGMENTS), p=SEGMENT_SHARE),
            })
    df = pd.DataFrame(rows)
    df.insert(0, "customer_id", np.arange(1, len(df) + 1))
    df.insert(1, "customer_code", [f"R-{i:04d}" for i in df.customer_id])
    df["segment"] = [SEGMENTS[i] for i in df.segment_idx]
    df["order_weight"] = np.array(SEGMENT_FREQ)[df.segment_idx] * np.exp(np.clip(rng.normal(0, 0.7, len(df)), -1.5, 1.5))

    used: set[str] = set()
    names = []
    for code, city in zip(df.country_code, df.city):
        base = f"{SURNAMES[code][rng.integers(len(SURNAMES[code]))]} {SHOP_WORDS[code][rng.integers(len(SHOP_WORDS[code]))]}"
        candidate, n = base, 1
        if candidate in used:
            candidate = f"{base} {city}"
        while candidate in used:
            n += 1
            candidate = f"{base} {city} {n}"
        used.add(candidate)
        names.append(candidate)
    df.insert(2, "customer_name", names)

    # Existing accounts predate the window; their first order is historical.
    # New accounts get an onboarding order on their first business day.
    hist_span = (date(2022, 12, 31) - date(2012, 1, 1)).days
    first, active = [], []
    is_new = np.zeros(len(df), dtype=bool)
    for i, code in enumerate(df.country_code):
        if code == NEW_COUNTRY[0]:
            lo = day_index(NEW_COUNTRY_ENTRY)
            hi = day_index(date(2024, 9, 30)) if rng.random() < 0.4 else day_index(date(2025, 9, 30))
            d = next_business_day(START + timedelta(days=int(rng.integers(lo, hi))), holidays)
            is_new[i] = True
        elif rng.random() < 0.22:
            d = next_business_day(START + timedelta(days=int(rng.integers(day_index(date(2023, 2, 1)), day_index(date(2025, 9, 30))))), holidays)
            is_new[i] = True
        else:
            d = date(2012, 1, 1) + timedelta(days=int(rng.integers(0, hist_span)))
        first.append(d)
        active.append(max(day_index(d), 0))
    df["first_order_date"] = first
    df["active_from_idx"] = active
    df["is_new"] = is_new
    return df


def build_dim_channel() -> pd.DataFrame:
    return pd.DataFrame(CHANNELS, columns=["channel_id", "channel_name", "channel_type", "description"])


def demand_intensity(rng: np.random.Generator, dim_date: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Relative revenue demand per day (rows) and country (columns)."""
    n_days = len(dim_date)
    t = np.arange(n_days)
    month_idx = ((dim_date.year - START.year) * 12 + dim_date.month - 1).to_numpy()
    year_of_month = START.year + np.arange(month_idx.max() + 1) // 12
    base = np.array(MONTH_SEASON)[dim_date.month.to_numpy() - 1] * np.array(WEEKDAY_FACTOR)[dim_date.weekday.to_numpy() - 1]
    holiday_names = dim_date.holiday_name.to_numpy()
    is_xmas_eve = ((dim_date.month == 12) & dim_date.date.map(lambda d: d.day in (24, 31))).to_numpy()
    mids = [day_index(date(y, 7, 2)) for y in range(START.year - 1, END.year + 2)]

    codes, columns = [], []
    for code, _, _, share, g1, g2 in CORE_COUNTRIES:
        log_levels = [-np.log1p(g1), 0.0, np.log1p(g1), np.log1p(g1) + np.log1p(g2), np.log1p(g1) + 2 * np.log1p(g2)]
        level = share * np.exp(np.interp(t, mids, log_levels))
        codes.append(code)
        columns.append(level)
    ramp_x = [day_index(d) for d, _ in NEW_COUNTRY_RAMP]
    ramp_y = np.log([v for _, v in NEW_COUNTRY_RAMP])
    pl = np.where(t >= ramp_x[0], np.exp(np.interp(t, ramp_x, ramp_y)), 0.0)
    codes.append(NEW_COUNTRY[0])
    columns.append(pl)

    lam = np.column_stack(columns) * base[:, None]
    # Month-to-month wobble: AR(1), demeaned within each year so annual growth stays on target.
    for j in range(lam.shape[1]):
        shock = np.zeros(len(year_of_month))
        for m in range(1, len(shock)):
            shock[m] = 0.6 * shock[m - 1] + rng.normal(0, 0.035)
        for y in np.unique(year_of_month):
            shock[year_of_month == y] -= shock[year_of_month == y].mean()
        lam[:, j] *= np.exp(shock[month_idx])
        hol = np.array([n != "" if codes[j] == "DE" else n in SHARED_HOLIDAYS for n in holiday_names])
        lam[hol, j] *= HOLIDAY_FACTOR
    lam[is_xmas_eve] *= 0.4
    return lam, codes


def qty_log_mean(seg_idx, list_price, products: pd.DataFrame):
    """Cheaper items sell in larger quantities; bigger customers buy more per line."""
    return np.array(SEGMENT_QTY_LOG)[seg_idx] - 0.5 * np.log(list_price / products.list_price.median())


def expected_quantity(log_mean: np.ndarray) -> np.ndarray:
    """E[max(1, round(exp(log_mean + N(0, QTY_SIGMA))))] by Gauss-Hermite quadrature."""
    x, w = np.polynomial.hermite.hermgauss(40)
    q = np.maximum(1, np.round(np.exp(log_mean[..., None] + QTY_SIGMA * np.sqrt(2) * x)))
    return (q * w).sum(-1) / np.sqrt(np.pi)


def build_fct_sales(rng, dim_date, products, customers) -> pd.DataFrame:
    n_days = len(dim_date)
    demand, codes = demand_intensity(rng, dim_date)
    month = dim_date.month.to_numpy()
    cat_names = list(CATEGORIES)
    cat_idx = products.category.map(cat_names.index).to_numpy()
    cat_season = np.zeros((12, len(cat_names)))
    for c, tilt in CATEGORY_SEASON.items():
        cat_season[:, cat_names.index(c)] = tilt
    log_pop = np.log(products.popularity.to_numpy())
    launch = np.array([day_index(d) for d in products.launch_date])
    disc = np.array([day_index(d) if d is not None else n_days for d in products.discontinued_date])

    # Convert revenue demand into expected order counts, using the expected value of an
    # order on that day given which customers and products are active.
    t = np.arange(n_days)
    available = (launch[None, :] <= t[:, None]) & (t[:, None] < disc[None, :])
    pick = np.exp(log_pop[None, :] + cat_season[month - 1][:, cat_idx]) * available
    pick /= pick.sum(1, keepdims=True)
    list_prices = products.list_price.to_numpy()
    seg_ids = np.arange(len(SEGMENTS))
    line_value = expected_quantity(qty_log_mean(seg_ids[:, None], list_prices[None, :], products)) * list_prices
    seg_order_value = (pick @ line_value.T) * np.array(SEGMENT_LINES)  # day x segment
    cust_seg = customers.segment_idx.to_numpy()
    seg_onehot = np.eye(len(SEGMENTS))[cust_seg] * customers.order_weight.to_numpy()[:, None]
    order_value = np.zeros_like(demand)
    order_lines = np.zeros_like(demand)
    for j, code in enumerate(codes):
        active = (customers.country_code.to_numpy() == code)[None, :] & (customers.active_from_idx.to_numpy()[None, :] <= t[:, None])
        seg_weight = active @ seg_onehot
        tot = np.maximum(seg_weight.sum(1), 1e-12)
        order_value[:, j] = (seg_weight * seg_order_value).sum(1) / tot
        order_lines[:, j] = seg_weight @ np.array(SEGMENT_LINES) / tot
    lam = np.where(order_value > 0, demand / np.where(order_value > 0, order_value, 1), 0.0)
    lam *= OVERSUPPLY * TARGET_LINES / (lam * order_lines).sum()
    counts = rng.poisson(lam)

    order_day, order_cust = [], []
    for j, code in enumerate(codes):
        members = customers.index[customers.country_code == code].to_numpy()
        active_from = customers.active_from_idx.to_numpy()[members]
        weight = customers.order_weight.to_numpy()[members]
        for d in np.nonzero(counts[:, j])[0]:
            ok = active_from <= d
            if not ok.any():
                continue
            w = weight[ok] / weight[ok].sum()
            order_day.append(np.full(counts[d, j], d))
            order_cust.append(rng.choice(members[ok], counts[d, j], p=w))
    new = customers.index[customers.is_new].to_numpy()
    order_day.append(customers.active_from_idx.to_numpy()[new])
    order_cust.append(new)
    onboarding = np.r_[np.zeros(sum(map(len, order_cust[:-1])), dtype=bool), np.ones(len(new), dtype=bool)]
    order_day = np.concatenate(order_day)
    order_cust = np.concatenate(order_cust)
    sort = np.lexsort((order_cust, order_day))
    order_day, order_cust, onboarding = order_day[sort], order_cust[sort], onboarding[sort]
    n_orders = len(order_day)

    seg = customers.segment_idx.to_numpy()[order_cust]
    is_new_country = (customers.country_code.to_numpy()[order_cust] == NEW_COUNTRY[0])
    mix = CHANNEL_MIX[seg]
    mix[is_new_country] = 0.5 * mix[is_new_country] + 0.5 * NEW_COUNTRY_CHANNEL_MIX
    channel = (rng.random(n_orders)[:, None] > mix.cumsum(axis=1)).sum(axis=1)
    channel = np.minimum(channel, len(CHANNELS) - 1)
    n_lines = np.clip(1 + rng.poisson(np.array(SEGMENT_LINES)[seg] - 1), 1, 25)

    line_order, line_product = [], []
    for lo in range(0, n_orders, 4000):
        idx = np.arange(lo, min(lo + 4000, n_orders))
        d = order_day[idx]
        keys = log_pop[None, :] + cat_season[month[d] - 1][:, cat_idx] + rng.gumbel(size=(len(idx), len(products)))
        keys[(launch[None, :] > d[:, None]) | (d[:, None] >= disc[None, :])] = -np.inf
        k = n_lines[idx].max()
        top = np.argpartition(-keys, k - 1, axis=1)[:, :k]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(keys, top, 1), axis=1), 1)
        take = np.arange(k)[None, :] < n_lines[idx][:, None]
        line_product.append(top[take])
        line_order.append(np.repeat(idx, n_lines[idx]))
    line_order = np.concatenate(line_order)
    line_product = np.concatenate(line_product)
    n = len(line_order)

    list_price = products.list_price.to_numpy()[line_product]
    unit_cost = products.unit_cost.to_numpy()[line_product]
    line_seg = seg[line_order]
    qty = np.maximum(1, np.round(np.exp(qty_log_mean(line_seg, list_price, products) + rng.normal(0, QTY_SIGMA, n)))).astype(int)

    order_value = np.bincount(line_order, weights=qty * list_price, minlength=n_orders)
    size_component = np.clip(0.02 * np.log2(np.maximum(order_value, 1) / SIZE_DISCOUNT_FROM), 0, 0.08)
    line_month = month[order_day[line_order]]
    discount = (
        np.array(CHANNEL_DISCOUNT)[channel[line_order]]
        + np.array(SEGMENT_DISCOUNT)[line_seg]
        + size_component[line_order]
        + np.where(line_month >= 11, Q4_PROMO_DISCOUNT, 0.0)
        + np.where(products.is_loss_leader.to_numpy()[line_product], LOSS_LEADER_DISCOUNT, 0.0)
        + rng.normal(0, 0.012, n)
    )
    discount = np.round(np.clip(discount, 0, 0.30) / 0.005) * 0.005
    unit_price = np.round(list_price * (1 - discount), 2)

    return_p = np.array([CATEGORIES[c][4] for c in cat_names])[cat_idx[line_product]]
    return_p = return_p * np.where(channel[line_order] == 2, ONLINE_RETURN_UPLIFT, 1.0)
    returned = rng.random(n) < return_p

    # Candidates were drawn with headroom. Keep a random subset per country and month
    # until that month's share of revenue is spent, so annual growth follows the design
    # rather than a heavy-tailed draw of order values. Onboarding orders always stay.
    order_revenue = np.bincount(line_order, weights=qty * unit_price, minlength=n_orders)
    month_idx = ((dim_date.year - START.year) * 12 + dim_date.month - 1).to_numpy()
    n_months = month_idx.max() + 1
    cell_group = np.arange(len(codes))[None, :] * n_months + month_idx[:, None]
    budget = np.bincount(cell_group.ravel(), weights=demand.ravel(), minlength=len(codes) * n_months)
    budget *= order_revenue.sum() / OVERSUPPLY / demand.sum()
    country_pos = customers.country_code.map({c: j for j, c in enumerate(codes)}).to_numpy()
    group = country_pos[order_cust] * n_months + month_idx[order_day]
    priority = np.where(onboarding, -1.0, rng.random(n_orders))
    by_group = np.lexsort((priority, group))
    rev, grp = order_revenue[by_group], group[by_group]
    cum = np.cumsum(rev)
    group_start = np.r_[True, grp[1:] != grp[:-1]]
    spent = cum - rev - np.maximum.accumulate(np.where(group_start, cum - rev, 0.0))
    keep_order = np.zeros(n_orders, dtype=bool)
    keep_order[by_group] = (spent + rev / 2 < budget[grp]) | (priority[by_group] < 0)

    keep = keep_order[line_order]
    new_order_id = np.cumsum(keep_order)
    line_order, line_product, qty = line_order[keep], line_product[keep], qty[keep]
    list_price, unit_cost, unit_price = list_price[keep], unit_cost[keep], unit_price[keep]
    discount, returned = discount[keep], returned[keep]
    n = len(line_order)

    line_number = np.arange(n) - np.searchsorted(line_order, line_order) + 1
    dates = dim_date.date.to_numpy()
    return pd.DataFrame({
        "order_line_id": np.arange(1, n + 1),
        "order_id": new_order_id[line_order],
        "line_number": line_number,
        "order_date": dates[order_day[line_order]],
        "customer_id": customers.customer_id.to_numpy()[order_cust[line_order]],
        "product_id": products.product_id.to_numpy()[line_product],
        "channel_id": channel[line_order] + 1,
        "quantity": qty,
        "unit_list_price": list_price,
        "discount_pct": np.round(discount, 3),
        "unit_price": unit_price,
        "net_revenue": np.round(qty * unit_price, 2),
        "discount_amount": np.round(qty * (list_price - unit_price), 2),
        "cost_amount": np.round(qty * unit_cost, 2),
        "is_returned": returned,
    })


def build(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dim_date = build_dim_date()
    holidays = set(dim_date.date[dim_date.is_holiday])
    products = build_dim_product(rng)
    customers = build_dim_customer(rng, holidays)
    fct = build_fct_sales(rng, dim_date, products, customers)
    return {
        "dim_date": dim_date,
        "dim_product": products[["product_id", "sku", "product_name", "brand", "category", "subcategory",
                                 "unit_cost", "list_price", "launch_date", "discontinued_date", "is_discontinued"]],
        "dim_customer": customers[["customer_id", "customer_code", "customer_name", "segment", "country_code",
                                   "country", "city", "first_order_date"]],
        "dim_channel": build_dim_channel(),
        "fct_sales": fct,
    }


def write(tables: dict[str, pd.DataFrame], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    tables = build(args.seed)
    write(tables, args.out)
    for name, df in tables.items():
        print(f"{name:<14}{len(df):>9,} rows")


if __name__ == "__main__":
    main()
