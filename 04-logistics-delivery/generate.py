"""Generate the simulated shipments behind the on-time delivery dashboard.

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
SHIPMENTS_PER_WEEKDAY = 78
DATA_DIR = Path(__file__).resolve().parent / "data"

MONTHS_DE = ["Jan", "Feb", "Mrz", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]

# id, name, site, open from, share of volume
WAREHOUSES = [
    ("W01", "Zentrallager Fulda", "Fulda", date(2015, 1, 1), 0.42),
    ("W02", "Lager Kassel", "Kassel", date(2015, 1, 1), 0.26),
    ("W03", "Lager Erfurt", "Erfurt", date(2018, 1, 1), 0.20),
    ("W04", "Lager Hamburg", "Hamburg", date(2024, 7, 1), 0.12),
]

# id, name, mode, reliability (sd of transit in days), cost per kg, share
CARRIERS = [
    ("C01", "Rheinfracht Spedition", "Straße", 0.70, 0.42, 0.30),
    ("C02", "Nordlinie Logistik", "Straße", 0.85, 0.38, 0.22),
    ("C03", "Südwest Transporte", "Straße", 0.65, 0.40, 0.18),
    ("C04", "BahnCargo Mitte", "Schiene", 1.10, 0.26, 0.15),
    ("C05", "Elbe See-Spedition", "See", 1.60, 0.14, 0.09),
    ("C06", "AeroExpress Frankfurt", "Luft", 0.45, 2.10, 0.06),
]

# id, country, region, distance band, base transit days, share
DESTINATIONS = [
    ("D01", "Deutschland", "Mitte", "Inland kurz", 1.2, 0.17),
    ("D02", "Deutschland", "Süd", "Inland lang", 1.9, 0.14),
    ("D03", "Deutschland", "West", "Inland kurz", 1.4, 0.13),
    ("D04", "Deutschland", "Nord", "Inland lang", 2.0, 0.10),
    ("D05", "Deutschland", "Ost", "Inland lang", 2.1, 0.08),
    ("D06", "Niederlande", "Benelux", "EU nah", 2.6, 0.07),
    ("D07", "Belgien", "Benelux", "EU nah", 2.7, 0.04),
    ("D08", "Frankreich", "Westeuropa", "EU nah", 3.1, 0.07),
    ("D09", "Österreich", "Alpenraum", "EU nah", 2.9, 0.05),
    ("D10", "Tschechien", "Mitteleuropa", "EU nah", 2.8, 0.04),
    ("D11", "Polen", "Mitteleuropa", "EU fern", 3.6, 0.05),
    ("D12", "Italien", "Südeuropa", "EU fern", 4.2, 0.03),
    ("D13", "Spanien", "Südeuropa", "EU fern", 5.1, 0.02),
    ("D14", "Schweden", "Nordeuropa", "EU fern", 4.6, 0.01),
]

BAND_SORT = {"Inland kurz": 1, "Inland lang": 2, "EU nah": 3, "EU fern": 4}

MODE_TRANSIT_FACTOR = {"Straße": 1.00, "Schiene": 1.35, "See": 1.90, "Luft": 0.45}
MODE_HANDLING = {"Straße": 1.0, "Schiene": 1.4, "See": 2.0, "Luft": 0.8}

# the promise given to the customer: handling plus expected transit, rounded, with a
# half day of slack. Tight enough that the dashboard has something to look at.
PROMISE_BUFFER = 1.0

RAIL_STRIKE = (date(2024, 3, 4), date(2024, 3, 10), "C04", 4.0)
NEW_SITE_TEETHING = ("W04", date(2024, 7, 1), date(2024, 10, 31), 1.0)
CARRIER_DECLINE = ("C02", date(2025, 4, 1), END, 1.3)
DECEMBER_PRESSURE = 0.6


def weekdays() -> list[date]:
    d, out = START, []
    while d <= END:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def pick(rng, names, weights):
    w = np.asarray(weights, dtype=float)
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def add_working_days(start: date, days: int) -> date:
    d, left = start, days
    while left > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            left -= 1
    return d


def build(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    carriers = {c[0]: c for c in CARRIERS}
    destinations = {d[0]: d for d in DESTINATIONS}

    rows = []
    shipment_no = 0
    for order_date in weekdays():
        open_wh = [w for w in WAREHOUSES if w[3] <= order_date]
        n = int(rng.poisson(SHIPMENTS_PER_WEEKDAY * (1.0 + 0.10 * (order_date.year - 2023))))
        for _ in range(n):
            shipment_no += 1
            wh = pick(rng, [w[0] for w in open_wh], [w[4] for w in open_wh])
            dest = pick(rng, [d[0] for d in DESTINATIONS], [d[5] for d in DESTINATIONS])
            band = destinations[dest][3]

            # sea and air only make sense on the longer lanes
            eligible = [c for c in CARRIERS if c[2] not in ("See", "Luft") or band == "EU fern"]
            carrier = pick(rng, [c[0] for c in eligible], [c[5] for c in eligible])
            mode = carriers[carrier][2]

            base_transit = destinations[dest][4] * MODE_TRANSIT_FACTOR[mode]
            handling_plan = MODE_HANDLING[mode]
            promised_days = max(2, int(round(handling_plan + base_transit + PROMISE_BUFFER)))

            handling = max(0, int(round(rng.normal(handling_plan, 0.45))))
            delay = 0.0
            s, e, c_id, extra = RAIL_STRIKE
            if carrier == c_id and s <= order_date <= e:
                delay += extra
            w_id, s, e, extra = NEW_SITE_TEETHING
            if wh == w_id and s <= order_date <= e:
                delay += extra
            c_id, s, e, extra = CARRIER_DECLINE
            if carrier == c_id and s <= order_date <= e:
                delay += extra
            if order_date.month == 12:
                delay += DECEMBER_PRESSURE

            spread = carriers[carrier][3] * (0.6 + base_transit / 3.5)
            transit = max(1, int(round(rng.normal(base_transit + delay, spread))))

            ship_date = add_working_days(order_date, handling)
            delivery_date = add_working_days(ship_date, transit)
            promised_date = add_working_days(order_date, promised_days)

            units = int(np.clip(rng.lognormal(3.0, 0.8), 1, 900))
            weight = round(float(units * np.clip(rng.normal(7.5, 2.4), 0.6, 30.0)), 1)
            cost = round(weight * carriers[carrier][4] * (0.8 + destinations[dest][4] / 4.0), 2)

            rows.append({
                "shipment_id": f"S{shipment_no:06d}",
                "order_date": order_date,
                "ship_date": ship_date,
                "promised_date": promised_date,
                "delivery_date": delivery_date,
                "warehouse_id": wh,
                "carrier_id": carrier,
                "destination_id": dest,
                "units": units,
                "weight_kg": weight,
                "freight_cost": cost,
                "handling_days": (ship_date - order_date).days,
                "transit_days": (delivery_date - ship_date).days,
                "total_days": (delivery_date - order_date).days,
                "promised_days": (promised_date - order_date).days,
            })

    fct = pd.DataFrame(rows)
    fct["delay_days"] = (pd.to_datetime(fct["delivery_date"]) - pd.to_datetime(fct["promised_date"])).dt.days
    fct["on_time"] = fct["delay_days"] <= 0

    return {
        "dim_date": build_dim_date(),
        "dim_warehouse": pd.DataFrame(
            [{"warehouse_id": w, "warehouse_name": n, "site": s, "opened_on": o}
             for w, n, s, o, _share in WAREHOUSES]),
        "dim_carrier": pd.DataFrame(
            [{"carrier_id": c, "carrier_name": n, "mode": m, "cost_per_kg": k}
             for c, n, m, _sd, k, _share in CARRIERS]),
        "dim_destination": pd.DataFrame(
            [{"destination_id": i, "country": c, "region": r, "distance_band": b,
              "band_sort": BAND_SORT[b], "base_transit_days": t}
             for i, c, r, b, t, _share in DESTINATIONS]),
        "fct_shipment": fct,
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
