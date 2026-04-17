"""
conftest.py
===========
Shared fixtures. All tests run against a deterministic
synthetic DataFrame — no network calls, no OpenAI API needed.
"""
import datetime
import io

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    """800-row synthetic sales DataFrame mirroring sample_data/sales.csv."""
    rng = np.random.default_rng(42)
    n   = 800

    regions   = ["North", "South", "East", "West"]
    products  = ["Laptop", "Monitor", "Keyboard", "Mouse"]
    reps      = ["Alice", "Bob", "Carlos", "Diana"]
    cats      = {"Laptop": "Electronics", "Monitor": "Electronics",
                 "Keyboard": "Accessories", "Mouse": "Accessories"}
    prices    = {"Laptop": 999, "Monitor": 399, "Keyboard": 79, "Mouse": 39}

    base = datetime.date(2023, 1, 1)
    rows = []
    for _ in range(n):
        product  = rng.choice(products)
        qty      = int(rng.integers(1, 20))
        price    = round(float(prices[product] * rng.uniform(0.85, 1.15)), 2)
        discount = float(rng.choice([0.0, 0.0, 0.0, 0.05, 0.10, 0.15]))
        revenue  = round(qty * price * (1 - discount), 2)
        date     = base + datetime.timedelta(days=int(rng.integers(0, 364)))
        rows.append({
            "date":       pd.Timestamp(date),
            "region":     rng.choice(regions),
            "sales_rep":  rng.choice(reps),
            "product":    product,
            "category":   cats[product],
            "quantity":   qty,
            "unit_price": price,
            "discount":   discount,
            "revenue":    revenue,
            "returned":   bool(rng.random() < 0.06),
        })

    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def sample_csv_bytes(sample_df) -> bytes:
    """The same DataFrame serialised to CSV bytes (for upload simulation)."""
    buf = io.BytesIO()
    sample_df.to_csv(buf, index=False)
    return buf.getvalue()
