"""Transaction-cost model.

We charge a simple linear cost: ``turnover * cost_bps``, where turnover is the
one-sided sum of absolute weight changes at a rebalance. ``cost_bps`` should
bundle commission + slippage + half-spread; 5-15 bps is a sane default for
liquid US large caps, more for small caps.
"""
from __future__ import annotations

import numpy as np


def turnover_cost(prev_w: np.ndarray, new_w: np.ndarray, cost_bps: float) -> tuple[float, float]:
    """Return (cost_fraction, turnover) for moving from prev_w to new_w."""
    turnover = float(np.abs(new_w - prev_w).sum())
    return turnover * cost_bps / 1e4, turnover
