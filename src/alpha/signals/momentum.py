"""Cross-sectional price momentum (the classic 12-1)."""
from __future__ import annotations

import pandas as pd

from alpha.signals.base import Signal, register


class Momentum(Signal):
    """12-month return skipping the most recent month.

    score_t = price_{t-skip} / price_{t-lookback} - 1

    Skipping the last month avoids contaminating momentum with short-term
    reversal. Uses only past prices, so it is causal.
    """

    name = "momentum"

    def __init__(self, lookback: int = 252, skip: int = 21):
        self.lookback = lookback
        self.skip = skip

    def compute(self, close: pd.DataFrame) -> pd.DataFrame:
        return close.shift(self.skip) / close.shift(self.lookback) - 1.0


register(Momentum())
