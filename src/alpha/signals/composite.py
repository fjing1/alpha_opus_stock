"""Composite signal: blend several signals by cross-sectional rank.

Raw signal values live on different scales (a momentum return vs a negative
volatility), so we can't average them directly. Instead we convert each to a
cross-sectional percentile rank in [0, 1] per day, then take a weighted average.
A name is scored from whatever components are available, so partial history
doesn't drop it entirely.

For *adaptive* (IC-weighted, walk-forward) blending see ``eval/walkforward.py``;
this class is the static-weight building block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.signals.base import Signal, register
from alpha.signals.lowvol import LowVolatility
from alpha.signals.momentum import Momentum


def xs_rank(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank per row, in [0, 1]; NaNs preserved."""
    return panel.rank(axis=1, pct=True)


class CompositeSignal(Signal):
    name = "composite"

    def __init__(self, signals: list[Signal], weights: list[float] | None = None):
        if not signals:
            raise ValueError("CompositeSignal needs at least one signal")
        self.signals = list(signals)
        w = [1.0] * len(self.signals) if weights is None else list(weights)
        if len(w) != len(self.signals) or any(x < 0 for x in w):
            raise ValueError("weights must be non-negative and match signals")
        self.weights = w

    def compute(self, close: pd.DataFrame) -> pd.DataFrame:
        num = None  # weighted sum of ranks
        den = None  # weighted count of available components
        for weight, sig in zip(self.weights, self.signals):
            r = xs_rank(sig.compute(close))
            num = (r * weight) if num is None else num.add(r * weight, fill_value=0.0)
            avail = r.notna().astype(float) * weight
            den = avail if den is None else den.add(avail, fill_value=0.0)
        return num / den.replace(0.0, np.nan)


# Default registered composite: the two long-only-friendly positive anomalies.
register(CompositeSignal([Momentum(), LowVolatility()]))
