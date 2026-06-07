"""Short-term reversal: fade the last month's move."""
from __future__ import annotations

import pandas as pd

from alpha.signals.base import Signal, register


class ShortTermReversal(Signal):
    name = "reversal"

    def __init__(self, window: int = 21):
        self.window = window

    def compute(self, close: pd.DataFrame) -> pd.DataFrame:
        recent = close / close.shift(self.window) - 1.0
        return -recent  # negate: recent losers -> high score


register(ShortTermReversal())
