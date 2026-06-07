"""Project-wide paths and constants."""
from __future__ import annotations

from pathlib import Path

# Repo root = three levels up from this file (src/alpha/config.py).
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

DATA_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Trading-day annualization factor.
TRADING_DAYS = 252
