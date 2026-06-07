"""Low-volatility signal (the low-vol anomaly).

Lower trailing volatility -> higher score, so the top-ranked basket tilts toward
calmer names. Strong risk-adjusted edge historically, and well suited to a
long-only book.
"""
from __future__ import annotations

import pandas as pd

from alpha.signals.base import Signal, register


class LowVolatility(Signal):
    name = "lowvol"

    def __init__(self, window: int = 63):
        self.window = window

    def compute(self, close: pd.DataFrame) -> pd.DataFrame:
        vol = close.pct_change().rolling(self.window).std()
        return -vol  # negate: low vol -> high score


register(LowVolatility())
