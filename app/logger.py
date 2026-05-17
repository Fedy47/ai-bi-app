"""Append-only action logger for the AI-BI app.

Writes one row per logged action to `logs/predictions.csv` with three columns:
    timestamp     ISO-8601 UTC timestamp (seconds)
    action_type   short slug, e.g. 'single_prediction', 'gemini_query'
    details       JSON-encoded payload (free-form)
"""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "predictions.csv"

COLUMNS = ["timestamp", "action_type", "details"]


def _ensure_header() -> None:
    if not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0:
        with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNS)


def log_action(action_type: str, details: Any) -> None:
    """Append a single action row to predictions.csv."""
    _ensure_header()
    payload = json.dumps(details, default=str, ensure_ascii=False)
    row = [datetime.utcnow().isoformat(timespec="seconds"), action_type, payload]
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f, quoting=csv.QUOTE_MINIMAL).writerow(row)


def read_log() -> "list[dict]":
    """Read all logged actions, with `details` decoded back to objects."""
    if not LOG_FILE.exists():
        return []
    rows = []
    with LOG_FILE.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                r["details"] = json.loads(r["details"])
            except (json.JSONDecodeError, TypeError):
                pass
            rows.append(r)
    return rows


def count_actions(action_type: str | None = None) -> int:
    if not LOG_FILE.exists():
        return 0
    with LOG_FILE.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if action_type is None:
            return sum(1 for _ in reader)
        return sum(1 for r in reader if r.get("action_type") == action_type)
