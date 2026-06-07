"""Signal-honesty tests: signals must be causal (no lookahead)."""
from __future__ import annotations

import numpy as np

from alpha.data.synthetic import synthetic_prices
from alpha.signals import LowVolatility, Momentum, ShortTermReversal


def test_signals_are_causal():
    """The score at date t must not change if future prices are removed.

    We compute each signal on the full panel and on a panel truncated at a cut
    date, and require the scores up to the cut to be identical. Any leakage from
    future data would break this.
    """
    close, _ = synthetic_prices(n_days=900, n_assets=30, seed=11)
    cut = 600
    for sig in (Momentum(), LowVolatility(), ShortTermReversal()):
        full = sig.compute(close)
        truncated = sig.compute(close.iloc[: cut + 1])
        a = full.iloc[: cut + 1]
        b = truncated
        # Compare where both are finite (warmup NaNs excluded).
        mask = a.notna() & b.notna()
        diff = (a[mask] - b[mask]).abs().to_numpy()
        max_diff = np.nanmax(diff) if diff.size else 0.0
        assert max_diff < 1e-12, f"{sig.name} leaks future data (max diff {max_diff})"


def test_momentum_shape_and_warmup():
    close, _ = synthetic_prices(n_days=400, n_assets=20, seed=12)
    scores = Momentum(lookback=252, skip=21).compute(close)
    assert scores.shape == close.shape
    # Before `lookback` days there is no history, so the row is all-NaN.
    assert scores.iloc[100].isna().all()
    assert scores.iloc[300].notna().any()
