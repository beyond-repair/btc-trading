"""Claim-capped inventory of the on-disk BTC-USD.csv. No model. No exchange call."""

from __future__ import annotations

import csv
from pathlib import Path

REQUIRED_COLUMNS = (
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
)
HISTORICAL_SCRIPT_CSV = "btc_prices.csv"
ON_DISK_CSV = "BTC-USD.csv"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        return list(reader)


def inventory(path: Path) -> dict[str, object]:
    rows = load_rows(path)
    if not rows:
        raise ValueError("csv has no data rows")
    closes = [float(row["Close"]) for row in rows]
    return {
        "path": path.name,
        "rows": len(rows),
        "first_date": rows[0]["Date"],
        "last_date": rows[-1]["Date"],
        "close_min": min(closes),
        "close_max": max(closes),
        "columns": list(REQUIRED_COLUMNS),
        "historical_script_csv_present": (path.parent / HISTORICAL_SCRIPT_CSV).is_file(),
        "claim": "file inventory only; not a price forecast or trading result",
    }
